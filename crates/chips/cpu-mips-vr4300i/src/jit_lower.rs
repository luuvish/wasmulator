// SPDX-License-Identifier: MIT
//! Shared NEC VR4300i `DecodedBlock` -> `wasmulator_jit_wasm::JitIrBlock`
//! lowerer and linear guest-context ABI shared by BOTH Stage 2A
//! ([`crate::wasm_jit::Vr4300WasmJitBackend`]) and Stage 2B
//! ([`crate::native_jit::Vr4300NativeJitBackend`]).
//!
//! Lowers hot 32-bit and 64-bit VR4300i integer ALU, shift, multiply/divide
//! (`MULT`/`MULTU`/`DIV`/`DIVU`/`DMULT`/`DMULTU`/`DDIV`/`DDIVU`),
//! KSEG0/KSEG1 load/store (with exact runtime TLB/alignment fallback exit),
//! and branch/branch-likely/jump + delay-slot basic blocks into `JitIrBlock`,
//! guaranteeing 100% bit-exact parity across Stage 1 IR, Stage 2A WASM-JIT,
//! and Stage 2B Cranelift Native JIT.

#![cfg(feature = "jit-wasm")]

use wasmulator_jit_wasm::{JitContextLayout, JitIrBlock, JitMemoryBus, JitOp, VReg};

use crate::cache::{BlockExecutor, DecodedBlock, DecodedBlockCache, PAGE_MASK, PAGE_SHIFT};
use crate::ir::{DecodedOp, OpKind};
use crate::mips::sext32;
use crate::{BusVr4300, Vr4300State};

/// Linear byte offsets within the 296-byte VR4300i JIT guest context buffer.
pub mod jit_ctx_off {
    /// `gpr[0..32]` (`32 × u64` = 256 bytes at offsets `0..256`).
    pub const GPR_BASE: u32 = 0;
    /// 64-bit `HI` multiply/divide register (`u64` at offset `256`).
    pub const HI: u32 = 256;
    /// 64-bit `LO` multiply/divide register (`u64` at offset `264`).
    pub const LO: u32 = 264;
    /// Low 32 bits of canonical sign-extended guest `PC` (`u32` at offset `272`).
    pub const PC: u32 = 272;
    /// Store / bailout bitflags (`u32` at offset `276`).
    pub const STORE_FLAG: u32 = 276;
    /// Lowest inclusive physical guest byte address written (`u32` at offset `280`).
    pub const STORE_MIN: u32 = 280;
    /// Highest inclusive physical guest byte address written (`u32` at offset `284`).
    pub const STORE_MAX: u32 = 284;
    /// Physical 4 KiB page base (and bailout reason scratch) (`u32` at offset `288`).
    pub const BLOCK_PAGE: u32 = 288;
    /// Total byte size of the guest context buffer (`296` bytes, 8-byte aligned).
    pub const SIZE: usize = 296;
}

/// Shared [`JitContextLayout`] describing [`jit_ctx_off`] for both
/// `wasmulator-jit-wasm` (Stage 2A) and `wasmulator-jit-native` (Stage 2B).
pub const VR4300_JIT_LAYOUT: JitContextLayout = JitContextLayout {
    ctx_size: jit_ctx_off::SIZE,
    pc_off: jit_ctx_off::PC,
    store_flag_off: jit_ctx_off::STORE_FLAG,
    store_min_off: jit_ctx_off::STORE_MIN,
    store_max_off: jit_ctx_off::STORE_MAX,
    block_page_off: jit_ctx_off::BLOCK_PAGE,
};

/// Scratch virtual registers (`VReg(0..=5)` — independent `i32` & `i64` lanes).
const T0: VReg = VReg(0);
const T1: VReg = VReg(1);
const T2: VReg = VReg(2);
const T3: VReg = VReg(3);
const T4: VReg = VReg(4);
const T5: VReg = VReg(5);
/// Reserved 32-bit virtual register holding resolved branch target PC across delay slots.
const V_NEXT_PC: VReg = VReg(6);
/// Block-local 64-bit MIPS GPR cache (`VReg(7..=14)` = 8 slots).
const GPR_CACHE_BASE: u8 = 7;
const GPR_CACHE_SLOTS: usize = 8;
/// Permanently zero-initialized virtual register representing MIPS `$zero` (`0u32` & `0u64`).
const V_ZERO: VReg = VReg(15);

#[inline(always)]
const fn gpr_off(reg: u8) -> u32 {
    jit_ctx_off::GPR_BASE + (reg as u32) * 8
}

/// True if `pc` lies in 32-bit Kernel direct-mapped KSEG0 or KSEG1 (`0xFFFF_FFFF_8000_0000..=0xFFFF_FFFF_BFFF_FFFF`).
#[inline(always)]
pub(crate) const fn is_kseg01_pc(pc: u64) -> bool {
    (pc & 0xFFFF_FFFF_C000_0000) == 0xFFFF_FFFF_8000_0000 && (pc & 3) == 0
}

/// Returns `true` if `op` can be lowered directly to `wasmulator_jit_wasm::JitOp`
/// with 100% bit-exact parity against [`crate::execute_op`].
#[inline]
pub(crate) const fn is_jit_op_supported(op: DecodedOp) -> bool {
    matches!(
        op.kind,
        OpKind::Nop
            | OpKind::Sync
            | OpKind::Addiu
            | OpKind::Daddiu
            | OpKind::Slti
            | OpKind::Sltiu
            | OpKind::Andi
            | OpKind::Ori
            | OpKind::Xori
            | OpKind::Lui
            | OpKind::Addu
            | OpKind::Subu
            | OpKind::Daddu
            | OpKind::Dsubu
            | OpKind::And
            | OpKind::Or
            | OpKind::Xor
            | OpKind::Nor
            | OpKind::Slt
            | OpKind::Sltu
            | OpKind::Sll
            | OpKind::Srl
            | OpKind::Sra
            | OpKind::Sllv
            | OpKind::Srlv
            | OpKind::Srav
            | OpKind::Dsll
            | OpKind::Dsrl
            | OpKind::Dsra
            | OpKind::Dsll32
            | OpKind::Dsrl32
            | OpKind::Dsra32
            | OpKind::Dsllv
            | OpKind::Dsrlv
            | OpKind::Dsrav
            | OpKind::Mfhi
            | OpKind::Mthi
            | OpKind::Mflo
            | OpKind::Mtlo
            | OpKind::Mult
            | OpKind::Multu
            | OpKind::Div
            | OpKind::Divu
            | OpKind::Dmult
            | OpKind::Dmultu
            | OpKind::Ddiv
            | OpKind::Ddivu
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
            | OpKind::Lwu
            | OpKind::Ld
            | OpKind::Sb
            | OpKind::Sh
            | OpKind::Sw
            | OpKind::Sd
    )
}

/// Block-local 64-bit register cache mapping hot MIPS III GPRs (`$1..=$31`)
/// into `VReg(7..=14)` `i64` lanes to minimize context load/store traffic.
struct GprCache64 {
    slots: [Option<u8>; GPR_CACHE_SLOTS],
    dirty: [bool; GPR_CACHE_SLOTS],
    next_evict: usize,
}

impl GprCache64 {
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
        for s in 0..GPR_CACHE_SLOTS {
            if self.slots[s].is_none() {
                return s;
            }
        }
        loop {
            let s = self.next_evict;
            self.next_evict = (self.next_evict + 1) % GPR_CACHE_SLOTS;
            let vr = VReg(GPR_CACHE_BASE + s as u8);
            if avoid_a == Some(vr) || avoid_b == Some(vr) {
                continue;
            }
            if self.dirty[s] {
                if let Some(old_reg) = self.slots[s] {
                    ir.push(JitOp::StoreCtx64 {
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
        ir.push(JitOp::LoadCtx64 {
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
            ir.push(JitOp::Mov64 { dst, src });
        }
        self.dirty[s] = true;
    }

    fn write_const64(&mut self, ir: &mut JitIrBlock, reg: u8, value: u64) {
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
        ir.push(JitOp::Const64 { dst, value });
        self.dirty[s] = true;
    }

    fn flush_dirty(&mut self, ir: &mut JitIrBlock) {
        for s in 0..GPR_CACHE_SLOTS {
            if self.dirty[s] {
                if let Some(reg) = self.slots[s] {
                    ir.push(JitOp::StoreCtx64 {
                        offset: gpr_off(reg),
                        src: VReg(GPR_CACHE_BASE + s as u8),
                    });
                }
                self.dirty[s] = false;
            }
        }
    }
}

/// Branchless 64-bit select: `dst(i64) = (cond(i32) != 0) ? if_true(i64) : if_false(i64)`.
/// Clobbers `tmp_mask(i64)` and `tmp_diff(i64)` (must be distinct from `if_true`/`if_false`).
#[inline]
fn emit_select64(
    ir: &mut JitIrBlock,
    dst: VReg,
    cond32: VReg,
    if_true: VReg,
    if_false: VReg,
    tmp_mask: VReg,
    tmp_diff: VReg,
) {
    ir.push(JitOp::ExtendU32To64 {
        dst: tmp_mask,
        src: cond32,
    });
    ir.push(JitOp::Sub64 {
        dst: tmp_mask,
        lhs: V_ZERO,
        rhs: tmp_mask,
    });
    ir.push(JitOp::Xor64 {
        dst: tmp_diff,
        lhs: if_true,
        rhs: if_false,
    });
    ir.push(JitOp::And64 {
        dst: tmp_diff,
        lhs: tmp_diff,
        rhs: tmp_mask,
    });
    ir.push(JitOp::Xor64 {
        dst,
        lhs: if_false,
        rhs: tmp_diff,
    });
}

/// Lowers a pre-decoded KSEG0/KSEG1 VR4300i [`DecodedBlock`] into a shared
/// [`wasmulator_jit_wasm::JitIrBlock`] consumable by BOTH Stage 2A `jit-wasm`
/// and Stage 2B `jit-native` (Cranelift).
///
/// Returns `None` if the block is empty, is outside KSEG0/KSEG1, is a pure idle
/// spin loop (handled in O(1) directly), or starts with an unsupported instruction.
pub fn lower_vr4300_block_to_ir(block: &DecodedBlock) -> Option<JitIrBlock> {
    if block.is_empty() || block.is_idle_loop() || !is_kseg01_pc(block.start_pc()) {
        return None;
    }

    let ops = block.ops();
    let len = ops.len();
    let straight_end = if block.has_branch_pair() {
        len - 2
    } else {
        len
    };

    let mut ir = JitIrBlock::new(block.start_pc() as u32);
    // Tag SMC invalidation page with the 4 KiB PHYSICAL page so KSEG0 & KSEG1 aliases
    // invalidate together whenever physical memory is written!
    ir.block_page = block.phys_page();

    let mut gprs = GprCache64::new();
    let mut emitted_insns = 0u32;
    let mut cycles_accounted = 0u32;

    // 1. Lower straight-line prefix instructions.
    for (idx, &insn) in ops.iter().enumerate().take(straight_end) {
        if insn.is_branch() || !is_jit_op_supported(insn) {
            break;
        }

        let insn_pc32 = (block.start_pc() as u32).wrapping_add((idx as u32) * 4);
        if insn.is_mem_op() {
            lower_mem_op(
                &mut ir,
                &mut gprs,
                insn,
                insn_pc32,
                emitted_insns,
                &mut cycles_accounted,
            );
        } else {
            lower_non_mem_op(&mut ir, &mut gprs, insn);
        }
        emitted_insns += 1;

        if insn.is_store() {
            // End immediately after any guest store so host runs SMC/yield/IRQ checks.
            let next_pc = (block.start_pc() as u32).wrapping_add((idx as u32 + 1) * 4);
            gprs.flush_dirty(&mut ir);
            let rem_cyc = emitted_insns - cycles_accounted;
            if rem_cyc > 0 {
                ir.push(JitOp::AddCycles(rem_cyc));
            }
            ir.push(JitOp::Exit { next_pc });
            ir.guest_cycles = emitted_insns;
            ir.guest_insns = emitted_insns;
            return Some(ir);
        }
    }

    // Stopped early in straight-line prefix?
    if (emitted_insns as usize) < straight_end {
        if emitted_insns == 0 {
            return None;
        }
        let next_pc = (block.start_pc() as u32).wrapping_add(emitted_insns * 4);
        gprs.flush_dirty(&mut ir);
        let rem_cyc = emitted_insns - cycles_accounted;
        if rem_cyc > 0 {
            ir.push(JitOp::AddCycles(rem_cyc));
        }
        ir.push(JitOp::Exit { next_pc });
        ir.guest_cycles = emitted_insns;
        ir.guest_insns = emitted_insns;
        return Some(ir);
    }

    // 2. Straight block without bundled branch pair.
    if !block.has_branch_pair() {
        if emitted_insns == 0 {
            return None;
        }
        let next_pc = (block.start_pc() as u32).wrapping_add(emitted_insns * 4);
        gprs.flush_dirty(&mut ir);
        let rem_cyc = emitted_insns - cycles_accounted;
        if rem_cyc > 0 {
            ir.push(JitOp::AddCycles(rem_cyc));
        }
        ir.push(JitOp::Exit { next_pc });
        ir.guest_cycles = emitted_insns;
        ir.guest_insns = emitted_insns;
        return Some(ir);
    }

    // 3. Bundled `(branch, delay_slot)` pair.
    let branch_idx = len - 2;
    let branch_op = ops[branch_idx];
    let delay_op = ops[len - 1];

    // Delay slot must be non-branch and non-memory (so it cannot fault/bail mid-delay-slot).
    if !is_jit_op_supported(branch_op)
        || !is_jit_op_supported(delay_op)
        || delay_op.is_branch()
        || delay_op.is_mem_op()
    {
        if emitted_insns == 0 {
            return None;
        }
        let branch_pc = (block.start_pc() as u32).wrapping_add((branch_idx as u32) * 4);
        gprs.flush_dirty(&mut ir);
        let rem_cyc = emitted_insns - cycles_accounted;
        if rem_cyc > 0 {
            ir.push(JitOp::AddCycles(rem_cyc));
        }
        ir.push(JitOp::Exit { next_pc: branch_pc });
        ir.guest_cycles = emitted_insns;
        ir.guest_insns = emitted_insns;
        return Some(ir);
    }

    let branch_pc64 = block.start_pc().wrapping_add((branch_idx as u64) * 4);
    let branch_pc32 = branch_pc64 as u32;
    let delay_pc32 = branch_pc32.wrapping_add(4);
    let fallthrough32 = branch_pc32.wrapping_add(8);

    // For `JR`/`JALR`, guard that 64-bit target is canonical sign-extended 32-bit;
    // otherwise exit cleanly BEFORE executing the jump so Stage 1 handles full 64-bit target.
    if matches!(branch_op.kind, OpKind::Jr | OpKind::Jalr) {
        let va = gprs.read(&mut ir, branch_op.a, None);
        ir.push(JitOp::Wrap64To32 { dst: T0, src: va });
        ir.push(JitOp::ExtendS32To64 { dst: T1, src: T0 });
        ir.push(JitOp::Ne64 {
            dst: T2,
            lhs: va,
            rhs: T1,
        });
        gprs.flush_dirty(&mut ir);
        let delta = emitted_insns - cycles_accounted;
        if delta > 0 {
            ir.push(JitOp::AddCycles(delta));
            cycles_accounted = emitted_insns;
        }
        ir.push(JitOp::ExitIfNonZero {
            cond: T2,
            next_pc: branch_pc32,
        });
        ir.push(JitOp::Mov32 {
            dst: V_NEXT_PC,
            src: T0,
        });
        if branch_op.kind == OpKind::Jalr {
            gprs.write_const64(&mut ir, branch_op.c, branch_pc64.wrapping_add(8));
        }
        lower_non_mem_op(&mut ir, &mut gprs, delay_op);
        gprs.flush_dirty(&mut ir);
        let total = emitted_insns + 2;
        ir.push(JitOp::AddCycles(total - cycles_accounted));
        ir.push(JitOp::ExitIndirect { target: V_NEXT_PC });
        ir.guest_cycles = total;
        ir.guest_insns = total;
        return Some(ir);
    }

    if branch_op.is_branch_likely() {
        let target32 = lower_branch_likely_cond(&mut ir, &mut gprs, branch_op, branch_pc64);
        let branch_cycles = emitted_insns + 1;
        gprs.flush_dirty(&mut ir);
        let delta = branch_cycles - cycles_accounted;
        if delta > 0 {
            ir.push(JitOp::AddCycles(delta));
        }
        ir.push(JitOp::ExitIfZero {
            cond: T0,
            next_pc: fallthrough32,
        });
        // Taken path: execute delay slot, flush dirty GPRs, add 1 cycle, exit to target.
        lower_non_mem_op(&mut ir, &mut gprs, delay_op);
        gprs.flush_dirty(&mut ir);
        ir.push(JitOp::AddCycles(1));
        ir.push(JitOp::Exit { next_pc: target32 });

        let total = branch_cycles + 1;
        ir.guest_cycles = total;
        ir.guest_insns = total;
        return Some(ir);
    }

    // Standard non-likely branch / jump (`J`, `JAL`, `BEQ`, `BNE`, `BLEZ`, `BGTZ`, `BLTZ*`, `BGEZ*`).
    let static_target = lower_branch_target(&mut ir, &mut gprs, branch_op, branch_pc64, delay_pc32, fallthrough32);
    lower_non_mem_op(&mut ir, &mut gprs, delay_op);
    gprs.flush_dirty(&mut ir);

    let total = emitted_insns + 2;
    ir.push(JitOp::AddCycles(total - cycles_accounted));
    match static_target {
        Some(target32) => ir.push(JitOp::Exit { next_pc: target32 }),
        None => ir.push(JitOp::ExitIndirect { target: V_NEXT_PC }),
    }
    ir.guest_cycles = total;
    ir.guest_insns = total;
    Some(ir)
}

/// Evaluate a branch-likely 64-bit condition into `T0(i32)` (0 or 1), write `$ra`
/// for `BLTZALL`/`BGEZALL`, and return the static 32-bit target PC.
fn lower_branch_likely_cond(
    ir: &mut JitIrBlock,
    gprs: &mut GprCache64,
    op: DecodedOp,
    branch_pc64: u64,
) -> u32 {
    let delay_pc32 = (branch_pc64 as u32).wrapping_add(4);
    let target32 = delay_pc32.wrapping_add(op.imm);
    match op.kind {
        OpKind::Beql => {
            let (va, vb) = gprs.read_pair(ir, op.a, op.b);
            ir.push(JitOp::Eq64 {
                dst: T0,
                lhs: va,
                rhs: vb,
            });
        }
        OpKind::Bnel => {
            let (va, vb) = gprs.read_pair(ir, op.a, op.b);
            ir.push(JitOp::Ne64 {
                dst: T0,
                lhs: va,
                rhs: vb,
            });
        }
        OpKind::Blezl => {
            // a <=s 0  <=>  !(0 <s a)
            let va = gprs.read(ir, op.a, None);
            ir.push(JitOp::LtS64 {
                dst: T0,
                lhs: V_ZERO,
                rhs: va,
            });
            ir.push(JitOp::Eq32 {
                dst: T0,
                lhs: T0,
                rhs: V_ZERO,
            });
        }
        OpKind::Bgtzl => {
            // a >s 0  <=>  0 <s a
            let va = gprs.read(ir, op.a, None);
            ir.push(JitOp::LtS64 {
                dst: T0,
                lhs: V_ZERO,
                rhs: va,
            });
        }
        OpKind::Bltzl => {
            let va = gprs.read(ir, op.a, None);
            ir.push(JitOp::LtS64 {
                dst: T0,
                lhs: va,
                rhs: V_ZERO,
            });
        }
        OpKind::Bgezl => {
            let va = gprs.read(ir, op.a, None);
            ir.push(JitOp::LtS64 {
                dst: T0,
                lhs: va,
                rhs: V_ZERO,
            });
            ir.push(JitOp::Eq32 {
                dst: T0,
                lhs: T0,
                rhs: V_ZERO,
            });
        }
        OpKind::Bltzall => {
            let va = gprs.read(ir, op.a, None);
            ir.push(JitOp::LtS64 {
                dst: T0,
                lhs: va,
                rhs: V_ZERO,
            });
            gprs.write_const64(ir, 31, branch_pc64.wrapping_add(8));
        }
        OpKind::Bgezall => {
            let va = gprs.read(ir, op.a, None);
            ir.push(JitOp::LtS64 {
                dst: T0,
                lhs: va,
                rhs: V_ZERO,
            });
            ir.push(JitOp::Eq32 {
                dst: T0,
                lhs: T0,
                rhs: V_ZERO,
            });
            gprs.write_const64(ir, 31, branch_pc64.wrapping_add(8));
        }
        _ => unreachable!(),
    }
    target32
}

/// Evaluate a non-likely branch/jump target. Returns `Some(static_target)` for `J`/`JAL`,
/// or `None` after storing resolved target in `V_NEXT_PC(i32)` for conditional branches.
fn lower_branch_target(
    ir: &mut JitIrBlock,
    gprs: &mut GprCache64,
    op: DecodedOp,
    branch_pc64: u64,
    delay_pc32: u32,
    fallthrough32: u32,
) -> Option<u32> {
    match op.kind {
        OpKind::J => Some((delay_pc32 & 0xF000_0000) | op.imm),
        OpKind::Jal => {
            gprs.write_const64(ir, 31, branch_pc64.wrapping_add(8));
            Some((delay_pc32 & 0xF000_0000) | op.imm)
        }
        OpKind::Beq
        | OpKind::Bne
        | OpKind::Blez
        | OpKind::Bgtz
        | OpKind::Bltz
        | OpKind::Bgez
        | OpKind::Bltzal
        | OpKind::Bgezal => {
            let target32 = delay_pc32.wrapping_add(op.imm);
            match op.kind {
                OpKind::Beq => {
                    let (va, vb) = gprs.read_pair(ir, op.a, op.b);
                    ir.push(JitOp::Eq64 {
                        dst: T0,
                        lhs: va,
                        rhs: vb,
                    });
                }
                OpKind::Bne => {
                    let (va, vb) = gprs.read_pair(ir, op.a, op.b);
                    ir.push(JitOp::Ne64 {
                        dst: T0,
                        lhs: va,
                        rhs: vb,
                    });
                }
                OpKind::Blez => {
                    let va = gprs.read(ir, op.a, None);
                    ir.push(JitOp::LtS64 {
                        dst: T0,
                        lhs: V_ZERO,
                        rhs: va,
                    });
                    ir.push(JitOp::Eq32 {
                        dst: T0,
                        lhs: T0,
                        rhs: V_ZERO,
                    });
                }
                OpKind::Bgtz => {
                    let va = gprs.read(ir, op.a, None);
                    ir.push(JitOp::LtS64 {
                        dst: T0,
                        lhs: V_ZERO,
                        rhs: va,
                    });
                }
                OpKind::Bltz => {
                    let va = gprs.read(ir, op.a, None);
                    ir.push(JitOp::LtS64 {
                        dst: T0,
                        lhs: va,
                        rhs: V_ZERO,
                    });
                }
                OpKind::Bgez => {
                    let va = gprs.read(ir, op.a, None);
                    ir.push(JitOp::LtS64 {
                        dst: T0,
                        lhs: va,
                        rhs: V_ZERO,
                    });
                    ir.push(JitOp::Eq32 {
                        dst: T0,
                        lhs: T0,
                        rhs: V_ZERO,
                    });
                }
                OpKind::Bltzal => {
                    let va = gprs.read(ir, op.a, None);
                    ir.push(JitOp::LtS64 {
                        dst: T0,
                        lhs: va,
                        rhs: V_ZERO,
                    });
                    gprs.write_const64(ir, 31, branch_pc64.wrapping_add(8));
                }
                OpKind::Bgezal => {
                    let va = gprs.read(ir, op.a, None);
                    ir.push(JitOp::LtS64 {
                        dst: T0,
                        lhs: va,
                        rhs: V_ZERO,
                    });
                    ir.push(JitOp::Eq32 {
                        dst: T0,
                        lhs: T0,
                        rhs: V_ZERO,
                    });
                    gprs.write_const64(ir, 31, branch_pc64.wrapping_add(8));
                }
                _ => unreachable!(),
            }
            ir.push(JitOp::Const32 {
                dst: T1,
                value: target32,
            });
            ir.push(JitOp::Const32 {
                dst: T2,
                value: fallthrough32,
            });
            ir.push(JitOp::Select32 {
                dst: V_NEXT_PC,
                cond: T0,
                if_true: T1,
                if_false: T2,
            });
            None
        }
        _ => unreachable!(),
    }
}

/// Lower a guarded KSEG0/KSEG1 aligned memory load or store operation.
///
/// Emits an exact runtime check verifying that `vaddr` is a properly aligned
/// KSEG0/KSEG1 address; if not (e.g., TLB-mapped KUSEG/KSEG3 or misaligned
/// access), flushes GPRs + prior cycles and exits cleanly at `insn_pc32` so
/// Stage 1 executes the instruction with full TLB/exception handling.
fn lower_mem_op(
    ir: &mut JitIrBlock,
    gprs: &mut GprCache64,
    op: DecodedOp,
    insn_pc32: u32,
    emitted_before: u32,
    cycles_accounted: &mut u32,
) {
    let align_mask: u64 = match op.kind {
        OpKind::Lb | OpKind::Lbu | OpKind::Sb => 0,
        OpKind::Lh | OpKind::Lhu | OpKind::Sh => 1,
        OpKind::Lw | OpKind::Lwu | OpKind::Sw => 3,
        OpKind::Ld | OpKind::Sd => 7,
        _ => unreachable!(),
    };

    let va = gprs.read(ir, op.a, None);
    if op.imm != 0 {
        ir.push(JitOp::Const64 {
            dst: T1,
            value: sext32(op.imm),
        });
        ir.push(JitOp::Add64 {
            dst: T0,
            lhs: va,
            rhs: T1,
        });
    } else {
        ir.push(JitOp::Mov64 { dst: T0, src: va });
    }

    // Verify `(vaddr & (0xFFFF_FFFF_C000_0000 | align_mask)) == 0xFFFF_FFFF_8000_0000`.
    ir.push(JitOp::Const64 {
        dst: T1,
        value: 0xFFFF_FFFF_C000_0000 | align_mask,
    });
    ir.push(JitOp::And64 {
        dst: T1,
        lhs: T0,
        rhs: T1,
    });
    ir.push(JitOp::Const64 {
        dst: T2,
        value: 0xFFFF_FFFF_8000_0000,
    });
    ir.push(JitOp::Ne64 {
        dst: T3,
        lhs: T1,
        rhs: T2,
    });

    // Commit prior instructions before conditional early exit on TLB/misaligned address.
    gprs.flush_dirty(ir);
    let delta = emitted_before - *cycles_accounted;
    if delta > 0 {
        ir.push(JitOp::AddCycles(delta));
        *cycles_accounted = emitted_before;
    }
    ir.push(JitOp::ExitIfNonZero {
        cond: T3,
        next_pc: insn_pc32,
    });

    // Compute physical address: `paddr32 = (vaddr as u32) & 0x1FFF_FFFF`.
    ir.push(JitOp::Wrap64To32 { dst: T0, src: T0 });
    ir.push(JitOp::Const32 {
        dst: T1,
        value: 0x1FFF_FFFF,
    });
    ir.push(JitOp::And32 {
        dst: T0,
        lhs: T0,
        rhs: T1,
    });

    match op.kind {
        OpKind::Lb => {
            ir.push(JitOp::GuestRead8 { dst: T1, addr: T0 });
            ir.push(JitOp::SignExt8To32 { dst: T1, src: T1 });
            ir.push(JitOp::ExtendS32To64 { dst: T1, src: T1 });
            gprs.write(ir, op.b, T1);
        }
        OpKind::Lbu => {
            ir.push(JitOp::GuestRead8 { dst: T1, addr: T0 });
            ir.push(JitOp::ExtendU32To64 { dst: T1, src: T1 });
            gprs.write(ir, op.b, T1);
        }
        OpKind::Lh => {
            ir.push(JitOp::GuestRead16 { dst: T1, addr: T0 });
            ir.push(JitOp::SignExt16To32 { dst: T1, src: T1 });
            ir.push(JitOp::ExtendS32To64 { dst: T1, src: T1 });
            gprs.write(ir, op.b, T1);
        }
        OpKind::Lhu => {
            ir.push(JitOp::GuestRead16 { dst: T1, addr: T0 });
            ir.push(JitOp::ExtendU32To64 { dst: T1, src: T1 });
            gprs.write(ir, op.b, T1);
        }
        OpKind::Lw => {
            ir.push(JitOp::GuestRead32 { dst: T1, addr: T0 });
            ir.push(JitOp::ExtendS32To64 { dst: T1, src: T1 });
            gprs.write(ir, op.b, T1);
        }
        OpKind::Lwu => {
            ir.push(JitOp::GuestRead32 { dst: T1, addr: T0 });
            ir.push(JitOp::ExtendU32To64 { dst: T1, src: T1 });
            gprs.write(ir, op.b, T1);
        }
        OpKind::Ld => {
            // Big-Endian 64-bit load: high word at `paddr`, low word at `paddr + 4`.
            ir.push(JitOp::GuestRead32 { dst: T1, addr: T0 });
            ir.push(JitOp::Const32 { dst: T2, value: 4 });
            ir.push(JitOp::Add32 {
                dst: T2,
                lhs: T0,
                rhs: T2,
            });
            ir.push(JitOp::GuestRead32 { dst: T2, addr: T2 });
            ir.push(JitOp::ExtendU32To64 { dst: T1, src: T1 });
            ir.push(JitOp::Const64 { dst: T3, value: 32 });
            ir.push(JitOp::Shl64 {
                dst: T1,
                lhs: T1,
                rhs: T3,
            });
            ir.push(JitOp::ExtendU32To64 { dst: T2, src: T2 });
            ir.push(JitOp::Or64 {
                dst: T1,
                lhs: T1,
                rhs: T2,
            });
            gprs.write(ir, op.b, T1);
        }
        OpKind::Sb => {
            let vb = gprs.read(ir, op.b, None);
            ir.push(JitOp::Wrap64To32 { dst: T1, src: vb });
            ir.push(JitOp::GuestWrite8 { addr: T0, val: T1 });
        }
        OpKind::Sh => {
            let vb = gprs.read(ir, op.b, None);
            ir.push(JitOp::Wrap64To32 { dst: T1, src: vb });
            ir.push(JitOp::GuestWrite16 { addr: T0, val: T1 });
        }
        OpKind::Sw => {
            let vb = gprs.read(ir, op.b, None);
            ir.push(JitOp::Wrap64To32 { dst: T1, src: vb });
            ir.push(JitOp::GuestWrite32 { addr: T0, val: T1 });
        }
        OpKind::Sd => {
            // Big-Endian 64-bit store: high word at `paddr`, low word at `paddr + 4`.
            let vb = gprs.read(ir, op.b, None);
            ir.push(JitOp::Const64 { dst: T2, value: 32 });
            ir.push(JitOp::ShrU64 {
                dst: T1,
                lhs: vb,
                rhs: T2,
            });
            ir.push(JitOp::Wrap64To32 { dst: T1, src: T1 });
            ir.push(JitOp::GuestWrite32 { addr: T0, val: T1 });
            ir.push(JitOp::Const32 { dst: T2, value: 4 });
            ir.push(JitOp::Add32 {
                dst: T0,
                lhs: T0,
                rhs: T2,
            });
            ir.push(JitOp::Wrap64To32 { dst: T1, src: vb });
            ir.push(JitOp::GuestWrite32 { addr: T0, val: T1 });
        }
        _ => unreachable!(),
    }
}

/// Lower a non-memory, non-branch VR4300i micro-op into `ir`.
fn lower_non_mem_op(ir: &mut JitIrBlock, gprs: &mut GprCache64, op: DecodedOp) {
    match op.kind {
        OpKind::Nop | OpKind::Sync => {}

        // ---- 32-bit Immediate ALU ----
        OpKind::Addiu => {
            if op.b != 0 {
                let va = gprs.read(ir, op.a, None);
                ir.push(JitOp::Wrap64To32 { dst: T0, src: va });
                if op.imm != 0 {
                    ir.push(JitOp::Const32 {
                        dst: T1,
                        value: op.imm,
                    });
                    ir.push(JitOp::Add32 {
                        dst: T0,
                        lhs: T0,
                        rhs: T1,
                    });
                }
                ir.push(JitOp::ExtendS32To64 { dst: T0, src: T0 });
                gprs.write(ir, op.b, T0);
            }
        }
        OpKind::Daddiu => {
            if op.b != 0 {
                let va = gprs.read(ir, op.a, None);
                if op.imm != 0 {
                    ir.push(JitOp::Const64 {
                        dst: T1,
                        value: sext32(op.imm),
                    });
                    ir.push(JitOp::Add64 {
                        dst: T0,
                        lhs: va,
                        rhs: T1,
                    });
                    gprs.write(ir, op.b, T0);
                } else {
                    gprs.write(ir, op.b, va);
                }
            }
        }
        OpKind::Slti => {
            if op.b != 0 {
                let va = gprs.read(ir, op.a, None);
                ir.push(JitOp::Const64 {
                    dst: T1,
                    value: sext32(op.imm),
                });
                ir.push(JitOp::LtS64 {
                    dst: T0,
                    lhs: va,
                    rhs: T1,
                });
                ir.push(JitOp::ExtendU32To64 { dst: T0, src: T0 });
                gprs.write(ir, op.b, T0);
            }
        }
        OpKind::Sltiu => {
            if op.b != 0 {
                let va = gprs.read(ir, op.a, None);
                ir.push(JitOp::Const64 {
                    dst: T1,
                    value: sext32(op.imm),
                });
                ir.push(JitOp::LtU64 {
                    dst: T0,
                    lhs: va,
                    rhs: T1,
                });
                ir.push(JitOp::ExtendU32To64 { dst: T0, src: T0 });
                gprs.write(ir, op.b, T0);
            }
        }
        OpKind::Andi => {
            if op.b != 0 {
                let va = gprs.read(ir, op.a, None);
                ir.push(JitOp::Const64 {
                    dst: T1,
                    value: u64::from(op.imm),
                });
                ir.push(JitOp::And64 {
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
                ir.push(JitOp::Const64 {
                    dst: T1,
                    value: u64::from(op.imm),
                });
                ir.push(JitOp::Or64 {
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
                ir.push(JitOp::Const64 {
                    dst: T1,
                    value: u64::from(op.imm),
                });
                ir.push(JitOp::Xor64 {
                    dst: T0,
                    lhs: va,
                    rhs: T1,
                });
                gprs.write(ir, op.b, T0);
            }
        }
        OpKind::Lui => {
            if op.b != 0 {
                gprs.write_const64(ir, op.b, sext32(op.imm));
            }
        }

        // ---- Register ALU ----
        OpKind::Addu => {
            if op.c != 0 {
                let (va, vb) = gprs.read_pair(ir, op.a, op.b);
                ir.push(JitOp::Wrap64To32 { dst: T0, src: va });
                ir.push(JitOp::Wrap64To32 { dst: T1, src: vb });
                ir.push(JitOp::Add32 {
                    dst: T0,
                    lhs: T0,
                    rhs: T1,
                });
                ir.push(JitOp::ExtendS32To64 { dst: T0, src: T0 });
                gprs.write(ir, op.c, T0);
            }
        }
        OpKind::Subu => {
            if op.c != 0 {
                let (va, vb) = gprs.read_pair(ir, op.a, op.b);
                ir.push(JitOp::Wrap64To32 { dst: T0, src: va });
                ir.push(JitOp::Wrap64To32 { dst: T1, src: vb });
                ir.push(JitOp::Sub32 {
                    dst: T0,
                    lhs: T0,
                    rhs: T1,
                });
                ir.push(JitOp::ExtendS32To64 { dst: T0, src: T0 });
                gprs.write(ir, op.c, T0);
            }
        }
        OpKind::Daddu => {
            if op.c != 0 {
                let (va, vb) = gprs.read_pair(ir, op.a, op.b);
                ir.push(JitOp::Add64 {
                    dst: T0,
                    lhs: va,
                    rhs: vb,
                });
                gprs.write(ir, op.c, T0);
            }
        }
        OpKind::Dsubu => {
            if op.c != 0 {
                let (va, vb) = gprs.read_pair(ir, op.a, op.b);
                ir.push(JitOp::Sub64 {
                    dst: T0,
                    lhs: va,
                    rhs: vb,
                });
                gprs.write(ir, op.c, T0);
            }
        }
        OpKind::And => {
            if op.c != 0 {
                let (va, vb) = gprs.read_pair(ir, op.a, op.b);
                ir.push(JitOp::And64 {
                    dst: T0,
                    lhs: va,
                    rhs: vb,
                });
                gprs.write(ir, op.c, T0);
            }
        }
        OpKind::Or => {
            if op.c != 0 {
                let (va, vb) = gprs.read_pair(ir, op.a, op.b);
                ir.push(JitOp::Or64 {
                    dst: T0,
                    lhs: va,
                    rhs: vb,
                });
                gprs.write(ir, op.c, T0);
            }
        }
        OpKind::Xor => {
            if op.c != 0 {
                let (va, vb) = gprs.read_pair(ir, op.a, op.b);
                ir.push(JitOp::Xor64 {
                    dst: T0,
                    lhs: va,
                    rhs: vb,
                });
                gprs.write(ir, op.c, T0);
            }
        }
        OpKind::Nor => {
            if op.c != 0 {
                let (va, vb) = gprs.read_pair(ir, op.a, op.b);
                ir.push(JitOp::Or64 {
                    dst: T0,
                    lhs: va,
                    rhs: vb,
                });
                ir.push(JitOp::Const64 {
                    dst: T1,
                    value: u64::MAX,
                });
                ir.push(JitOp::Xor64 {
                    dst: T0,
                    lhs: T0,
                    rhs: T1,
                });
                gprs.write(ir, op.c, T0);
            }
        }
        OpKind::Slt => {
            if op.c != 0 {
                let (va, vb) = gprs.read_pair(ir, op.a, op.b);
                ir.push(JitOp::LtS64 {
                    dst: T0,
                    lhs: va,
                    rhs: vb,
                });
                ir.push(JitOp::ExtendU32To64 { dst: T0, src: T0 });
                gprs.write(ir, op.c, T0);
            }
        }
        OpKind::Sltu => {
            if op.c != 0 {
                let (va, vb) = gprs.read_pair(ir, op.a, op.b);
                ir.push(JitOp::LtU64 {
                    dst: T0,
                    lhs: va,
                    rhs: vb,
                });
                ir.push(JitOp::ExtendU32To64 { dst: T0, src: T0 });
                gprs.write(ir, op.c, T0);
            }
        }

        // ---- 32-bit Shifts (sign-extend 32-bit result to 64-bit) ----
        OpKind::Sll | OpKind::Srl | OpKind::Sra => {
            if op.c != 0 {
                let vb = gprs.read(ir, op.b, None);
                ir.push(JitOp::Wrap64To32 { dst: T0, src: vb });
                ir.push(JitOp::Const32 {
                    dst: T1,
                    value: u32::from(op.sub),
                });
                match op.kind {
                    OpKind::Sll => ir.push(JitOp::Shl32 {
                        dst: T0,
                        lhs: T0,
                        rhs: T1,
                    }),
                    OpKind::Srl => ir.push(JitOp::ShrU32 {
                        dst: T0,
                        lhs: T0,
                        rhs: T1,
                    }),
                    OpKind::Sra => ir.push(JitOp::ShrS32 {
                        dst: T0,
                        lhs: T0,
                        rhs: T1,
                    }),
                    _ => unreachable!(),
                }
                ir.push(JitOp::ExtendS32To64 { dst: T0, src: T0 });
                gprs.write(ir, op.c, T0);
            }
        }
        OpKind::Sllv | OpKind::Srlv | OpKind::Srav => {
            if op.c != 0 {
                let (va, vb) = gprs.read_pair(ir, op.a, op.b);
                ir.push(JitOp::Wrap64To32 { dst: T0, src: vb });
                ir.push(JitOp::Wrap64To32 { dst: T1, src: va });
                match op.kind {
                    OpKind::Sllv => ir.push(JitOp::Shl32 {
                        dst: T0,
                        lhs: T0,
                        rhs: T1,
                    }),
                    OpKind::Srlv => ir.push(JitOp::ShrU32 {
                        dst: T0,
                        lhs: T0,
                        rhs: T1,
                    }),
                    OpKind::Srav => ir.push(JitOp::ShrS32 {
                        dst: T0,
                        lhs: T0,
                        rhs: T1,
                    }),
                    _ => unreachable!(),
                }
                ir.push(JitOp::ExtendS32To64 { dst: T0, src: T0 });
                gprs.write(ir, op.c, T0);
            }
        }

        // ---- 64-bit Shifts ----
        OpKind::Dsll | OpKind::Dsrl | OpKind::Dsra | OpKind::Dsll32 | OpKind::Dsrl32 | OpKind::Dsra32 => {
            if op.c != 0 {
                let vb = gprs.read(ir, op.b, None);
                let sh = u64::from(op.sub)
                    + if matches!(op.kind, OpKind::Dsll32 | OpKind::Dsrl32 | OpKind::Dsra32) {
                        32
                    } else {
                        0
                    };
                ir.push(JitOp::Const64 { dst: T1, value: sh });
                match op.kind {
                    OpKind::Dsll | OpKind::Dsll32 => ir.push(JitOp::Shl64 {
                        dst: T0,
                        lhs: vb,
                        rhs: T1,
                    }),
                    OpKind::Dsrl | OpKind::Dsrl32 => ir.push(JitOp::ShrU64 {
                        dst: T0,
                        lhs: vb,
                        rhs: T1,
                    }),
                    OpKind::Dsra | OpKind::Dsra32 => ir.push(JitOp::ShrS64 {
                        dst: T0,
                        lhs: vb,
                        rhs: T1,
                    }),
                    _ => unreachable!(),
                }
                gprs.write(ir, op.c, T0);
            }
        }
        OpKind::Dsllv | OpKind::Dsrlv | OpKind::Dsrav => {
            if op.c != 0 {
                let (va, vb) = gprs.read_pair(ir, op.a, op.b);
                match op.kind {
                    OpKind::Dsllv => ir.push(JitOp::Shl64 {
                        dst: T0,
                        lhs: vb,
                        rhs: va,
                    }),
                    OpKind::Dsrlv => ir.push(JitOp::ShrU64 {
                        dst: T0,
                        lhs: vb,
                        rhs: va,
                    }),
                    OpKind::Dsrav => ir.push(JitOp::ShrS64 {
                        dst: T0,
                        lhs: vb,
                        rhs: va,
                    }),
                    _ => unreachable!(),
                }
                gprs.write(ir, op.c, T0);
            }
        }

        // ---- HI / LO & 32-bit / 64-bit Multiply / Divide ----
        OpKind::Mfhi => {
            if op.c != 0 {
                ir.push(JitOp::LoadCtx64 {
                    dst: T0,
                    offset: jit_ctx_off::HI,
                });
                gprs.write(ir, op.c, T0);
            }
        }
        OpKind::Mflo => {
            if op.c != 0 {
                ir.push(JitOp::LoadCtx64 {
                    dst: T0,
                    offset: jit_ctx_off::LO,
                });
                gprs.write(ir, op.c, T0);
            }
        }
        OpKind::Mthi => {
            let va = gprs.read(ir, op.a, None);
            ir.push(JitOp::StoreCtx64 {
                offset: jit_ctx_off::HI,
                src: va,
            });
        }
        OpKind::Mtlo => {
            let va = gprs.read(ir, op.a, None);
            ir.push(JitOp::StoreCtx64 {
                offset: jit_ctx_off::LO,
                src: va,
            });
        }
        OpKind::Mult | OpKind::Multu => {
            let (va, vb) = gprs.read_pair(ir, op.a, op.b);
            ir.push(JitOp::Wrap64To32 { dst: T0, src: va });
            ir.push(JitOp::Wrap64To32 { dst: T1, src: vb });
            if op.kind == OpKind::Mult {
                ir.push(JitOp::ExtendS32To64 { dst: T0, src: T0 });
                ir.push(JitOp::ExtendS32To64 { dst: T1, src: T1 });
            } else {
                ir.push(JitOp::ExtendU32To64 { dst: T0, src: T0 });
                ir.push(JitOp::ExtendU32To64 { dst: T1, src: T1 });
            }
            ir.push(JitOp::Mul64 {
                dst: T0,
                lhs: T0,
                rhs: T1,
            });
            // LO = sign_extend(prod[31:0]), HI = sign_extend(prod[63:32])
            ir.push(JitOp::Wrap64To32 { dst: T1, src: T0 });
            ir.push(JitOp::ExtendS32To64 { dst: T1, src: T1 });
            ir.push(JitOp::StoreCtx64 {
                offset: jit_ctx_off::LO,
                src: T1,
            });
            ir.push(JitOp::Const64 { dst: T2, value: 32 });
            ir.push(JitOp::ShrS64 {
                dst: T0,
                lhs: T0,
                rhs: T2,
            });
            ir.push(JitOp::StoreCtx64 {
                offset: jit_ctx_off::HI,
                src: T0,
            });
        }
        OpKind::Div => {
            let (va, vb) = gprs.read_pair(ir, op.a, op.b);
            ir.push(JitOp::Wrap64To32 { dst: T4, src: va });
            ir.push(JitOp::Wrap64To32 { dst: T5, src: vb });
            ir.push(JitOp::DivS32 {
                dst: T0,
                lhs: T4,
                rhs: T5,
            });
            ir.push(JitOp::RemS32 {
                dst: T1,
                lhs: T4,
                rhs: T5,
            });
            // Div-by-zero: LO = (num < 0) ? 1 : -1; HI = num.
            ir.push(JitOp::LtS32 {
                dst: T2,
                lhs: T4,
                rhs: V_ZERO,
            });
            ir.push(JitOp::Add32 {
                dst: T2,
                lhs: T2,
                rhs: T2,
            });
            ir.push(JitOp::Const32 {
                dst: T3,
                value: u32::MAX,
            });
            ir.push(JitOp::Add32 {
                dst: T2,
                lhs: T3,
                rhs: T2,
            });
            ir.push(JitOp::Eq32 {
                dst: T3,
                lhs: T5,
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
                if_true: T4,
                if_false: T1,
            });
            ir.push(JitOp::ExtendS32To64 { dst: T0, src: T0 });
            ir.push(JitOp::ExtendS32To64 { dst: T1, src: T1 });
            ir.push(JitOp::StoreCtx64 {
                offset: jit_ctx_off::LO,
                src: T0,
            });
            ir.push(JitOp::StoreCtx64 {
                offset: jit_ctx_off::HI,
                src: T1,
            });
        }
        OpKind::Divu => {
            let (va, vb) = gprs.read_pair(ir, op.a, op.b);
            ir.push(JitOp::Wrap64To32 { dst: T4, src: va });
            ir.push(JitOp::Wrap64To32 { dst: T5, src: vb });
            ir.push(JitOp::DivU32 {
                dst: T0,
                lhs: T4,
                rhs: T5,
            });
            ir.push(JitOp::RemU32 {
                dst: T1,
                lhs: T4,
                rhs: T5,
            });
            ir.push(JitOp::Eq32 {
                dst: T2,
                lhs: T5,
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
                if_true: T4,
                if_false: T1,
            });
            ir.push(JitOp::ExtendS32To64 { dst: T0, src: T0 });
            ir.push(JitOp::ExtendS32To64 { dst: T1, src: T1 });
            ir.push(JitOp::StoreCtx64 {
                offset: jit_ctx_off::LO,
                src: T0,
            });
            ir.push(JitOp::StoreCtx64 {
                offset: jit_ctx_off::HI,
                src: T1,
            });
        }
        OpKind::Dmult | OpKind::Dmultu => {
            let (va, vb) = gprs.read_pair(ir, op.a, op.b);
            // LO = va.wrapping_mul(vb)
            ir.push(JitOp::Mul64 {
                dst: T0,
                lhs: va,
                rhs: vb,
            });
            ir.push(JitOp::StoreCtx64 {
                offset: jit_ctx_off::LO,
                src: T0,
            });
            // Unsigned high 64 bits via exact 32-bit partial products:
            // T0 = a_lo, T1 = b_lo, T2 = p0 >> 32, T3 = p1, T4 = p2, T5 = consts/scratch
            ir.push(JitOp::Const64 {
                dst: T5,
                value: 0xFFFF_FFFF,
            });
            ir.push(JitOp::And64 {
                dst: T0,
                lhs: va,
                rhs: T5,
            }); // a_lo
            ir.push(JitOp::And64 {
                dst: T1,
                lhs: vb,
                rhs: T5,
            }); // b_lo
            ir.push(JitOp::Mul64 {
                dst: T2,
                lhs: T0,
                rhs: T1,
            }); // p0 = a_lo * b_lo
            ir.push(JitOp::Const64 { dst: T5, value: 32 });
            ir.push(JitOp::ShrU64 {
                dst: T2,
                lhs: T2,
                rhs: T5,
            }); // p0 >> 32
            ir.push(JitOp::ShrU64 {
                dst: T3,
                lhs: vb,
                rhs: T5,
            }); // b_hi
            ir.push(JitOp::Mul64 {
                dst: T3,
                lhs: T0,
                rhs: T3,
            }); // p1 = a_lo * b_hi
            ir.push(JitOp::ShrU64 {
                dst: T0,
                lhs: va,
                rhs: T5,
            }); // a_hi
            ir.push(JitOp::Mul64 {
                dst: T4,
                lhs: T0,
                rhs: T1,
            }); // p2 = a_hi * b_lo
            ir.push(JitOp::ShrU64 {
                dst: T1,
                lhs: vb,
                rhs: T5,
            }); // b_hi
            ir.push(JitOp::Mul64 {
                dst: T0,
                lhs: T0,
                rhs: T1,
            }); // p3 = a_hi * b_hi

            // mid = (p0 >> 32) + (p1 & 0xFFFF_FFFF) + (p2 & 0xFFFF_FFFF)
            ir.push(JitOp::Const64 {
                dst: T5,
                value: 0xFFFF_FFFF,
            });
            ir.push(JitOp::And64 {
                dst: T1,
                lhs: T3,
                rhs: T5,
            });
            ir.push(JitOp::Add64 {
                dst: T2,
                lhs: T2,
                rhs: T1,
            });
            ir.push(JitOp::And64 {
                dst: T1,
                lhs: T4,
                rhs: T5,
            });
            ir.push(JitOp::Add64 {
                dst: T2,
                lhs: T2,
                rhs: T1,
            });
            // hi_u = p3 + (p1 >> 32) + (p2 >> 32) + (mid >> 32)
            ir.push(JitOp::Const64 { dst: T5, value: 32 });
            ir.push(JitOp::ShrU64 {
                dst: T2,
                lhs: T2,
                rhs: T5,
            });
            ir.push(JitOp::Add64 {
                dst: T0,
                lhs: T0,
                rhs: T2,
            });
            ir.push(JitOp::ShrU64 {
                dst: T3,
                lhs: T3,
                rhs: T5,
            });
            ir.push(JitOp::Add64 {
                dst: T0,
                lhs: T0,
                rhs: T3,
            });
            ir.push(JitOp::ShrU64 {
                dst: T4,
                lhs: T4,
                rhs: T5,
            });
            ir.push(JitOp::Add64 {
                dst: T0,
                lhs: T0,
                rhs: T4,
            });

            if op.kind == OpKind::Dmult {
                // hi_s = hi_u - ((va <s 0) ? vb : 0) - ((vb <s 0) ? va : 0)
                ir.push(JitOp::Const64 { dst: T5, value: 63 });
                ir.push(JitOp::ShrS64 {
                    dst: T1,
                    lhs: va,
                    rhs: T5,
                }); // all-1s if va < 0 else 0
                ir.push(JitOp::And64 {
                    dst: T1,
                    lhs: T1,
                    rhs: vb,
                });
                ir.push(JitOp::Sub64 {
                    dst: T0,
                    lhs: T0,
                    rhs: T1,
                });
                ir.push(JitOp::ShrS64 {
                    dst: T1,
                    lhs: vb,
                    rhs: T5,
                });
                ir.push(JitOp::And64 {
                    dst: T1,
                    lhs: T1,
                    rhs: va,
                });
                ir.push(JitOp::Sub64 {
                    dst: T0,
                    lhs: T0,
                    rhs: T1,
                });
            }

            ir.push(JitOp::StoreCtx64 {
                offset: jit_ctx_off::HI,
                src: T0,
            });
        }
        OpKind::Ddiv => {
            let (va, vb) = gprs.read_pair(ir, op.a, op.b);
            ir.push(JitOp::DivS64 {
                dst: T0,
                lhs: va,
                rhs: vb,
            });
            ir.push(JitOp::RemS64 {
                dst: T1,
                lhs: va,
                rhs: vb,
            });
            // T2(i64) = (va <s 0) ? 1 : u64::MAX
            ir.push(JitOp::LtS64 {
                dst: T2,
                lhs: va,
                rhs: V_ZERO,
            });
            ir.push(JitOp::ExtendU32To64 { dst: T2, src: T2 });
            ir.push(JitOp::Add64 {
                dst: T2,
                lhs: T2,
                rhs: T2,
            });
            ir.push(JitOp::Const64 {
                dst: T3,
                value: u64::MAX,
            });
            ir.push(JitOp::Add64 {
                dst: T2,
                lhs: T3,
                rhs: T2,
            });
            // T3(i32) = (vb == 0)
            ir.push(JitOp::Eq64 {
                dst: T3,
                lhs: vb,
                rhs: V_ZERO,
            });
            emit_select64(ir, T0, T3, T2, T0, T4, T5);
            emit_select64(ir, T1, T3, va, T1, T4, T5);
            ir.push(JitOp::StoreCtx64 {
                offset: jit_ctx_off::LO,
                src: T0,
            });
            ir.push(JitOp::StoreCtx64 {
                offset: jit_ctx_off::HI,
                src: T1,
            });
        }
        OpKind::Ddivu => {
            let (va, vb) = gprs.read_pair(ir, op.a, op.b);
            ir.push(JitOp::DivU64 {
                dst: T0,
                lhs: va,
                rhs: vb,
            });
            ir.push(JitOp::RemU64 {
                dst: T1,
                lhs: va,
                rhs: vb,
            });
            ir.push(JitOp::Const64 {
                dst: T2,
                value: u64::MAX,
            });
            ir.push(JitOp::Eq64 {
                dst: T3,
                lhs: vb,
                rhs: V_ZERO,
            });
            emit_select64(ir, T0, T3, T2, T0, T4, T5);
            emit_select64(ir, T1, T3, va, T1, T4, T5);
            ir.push(JitOp::StoreCtx64 {
                offset: jit_ctx_off::LO,
                src: T0,
            });
            ir.push(JitOp::StoreCtx64 {
                offset: jit_ctx_off::HI,
                src: T1,
            });
        }

        other => unreachable!("unsupported non-mem op in VR4300i JIT lowerer: {other:?}"),
    }
}

// ============================================================================
// `BusVr4300` -> `JitMemoryBus` Adapter & Guest Context Pack/Unpack
// ============================================================================

/// Static-dispatch adapter bridging [`BusVr4300`] (physical-address Big-Endian)
/// to [`JitMemoryBus`].
pub(crate) struct Vr4300BusAdapter<'a, B: BusVr4300> {
    pub(crate) bus: &'a mut B,
}

impl<B: BusVr4300> JitMemoryBus for Vr4300BusAdapter<'_, B> {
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

#[inline(always)]
fn read_ctx_u64(ctx: &[u8; jit_ctx_off::SIZE], offset: u32) -> u64 {
    let o = offset as usize;
    u64::from_le_bytes([
        ctx[o],
        ctx[o + 1],
        ctx[o + 2],
        ctx[o + 3],
        ctx[o + 4],
        ctx[o + 5],
        ctx[o + 6],
        ctx[o + 7],
    ])
}

#[inline(always)]
fn write_ctx_u64(ctx: &mut [u8; jit_ctx_off::SIZE], offset: u32, val: u64) {
    let o = offset as usize;
    ctx[o..o + 8].copy_from_slice(&val.to_le_bytes());
}

/// Pack `Vr4300State` GPRs, `HI`, `LO`, and canonical 32-bit `PC` into `ctx`.
#[inline]
pub(crate) fn pack_state_to_ctx(state: &Vr4300State, ctx: &mut [u8; jit_ctx_off::SIZE]) {
    write_ctx_u64(ctx, 0, 0);
    for r in 1..32 {
        write_ctx_u64(ctx, (r as u32) * 8, state.gpr[r]);
    }
    write_ctx_u64(ctx, jit_ctx_off::HI, state.hi);
    write_ctx_u64(ctx, jit_ctx_off::LO, state.lo);
    write_ctx_u32(ctx, jit_ctx_off::PC, state.pc as u32);
}

/// Unpack GPRs, `HI`, `LO`, and sign-extended `PC` from `ctx` back into `Vr4300State`.
#[inline]
pub(crate) fn unpack_ctx_to_state(ctx: &[u8; jit_ctx_off::SIZE], state: &mut Vr4300State) {
    state.gpr[0] = 0;
    for r in 1..32 {
        state.gpr[r] = read_ctx_u64(ctx, (r as u32) * 8);
    }
    state.hi = read_ctx_u64(ctx, jit_ctx_off::HI);
    state.lo = read_ctx_u64(ctx, jit_ctx_off::LO);
    state.pc = sext32(read_ctx_u32(ctx, jit_ctx_off::PC));
}

/// Invalidate Stage 1 IR cache pages covering physical byte span `[min, max]`.
pub(crate) fn invalidate_ir_range(ir_cache: &mut DecodedBlockCache, min: u32, max: u32) {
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
