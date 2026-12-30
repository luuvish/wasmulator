// SPDX-License-Identifier: MIT
//! Shared NEC VR4300i `DecodedBlock` -> `wasmulator_jit_wasm::JitIrBlock`
//! lowerer and linear guest-context ABI shared by BOTH Stage 2A
//! ([`crate::wasm_jit::Vr4300WasmJitBackend`]) and Stage 2B
//! ([`crate::native_jit::Vr4300NativeJitBackend`]).
//!
//! Lowers hot 32-bit and 64-bit VR4300i integer ALU (including overflow-trapping
//! `ADD`/`ADDI`/`SUB`/`DADD`/`DADDI`/`DSUB`), conditional traps (`TEQ`/`TNE`/
//! `TLT`/`TGE`*`), shifts, multiply/divide (`MULT`/`MULTU`/`DIV`/`DIVU`/
//! `DMULT`/`DMULTU`/`DDIV`/`DDIVU`), KSEG0/KSEG1 aligned & unaligned load/store
//! (`LB`..`SD`, `LWL`/`LWR`/`SWL`/`SWR`, `LDL`/`LDR`/`SDL`/`SDR`) with
//! base-register guard coalescing and multi-store bursts, branch/branch-likely/
//! jump + delay-slot (including memory & trapping delay slots), and tight
//! self-loop unrolling (`2×`/`4×`) into `JitIrBlock` — guaranteeing 100%
//! bit-exact parity across Interpreter, Stage 1 IR, Stage 2A WASM-JIT, and
//! Stage 2B Cranelift Native JIT.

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

/// Upper exclusive physical address of plain N64 RDRAM (`0x0000_0000..0x03EF_FFFF`).
/// Any store at `paddr >= RDRAM_LIMIT` targets MMIO/Cart/PIF and exits right after the store.
const RDRAM_LIMIT: u32 = 0x03F0_0000;

/// Maximum byte offset span between stores in a single JIT block (`32 KiB`, at most
/// 9 physical 4 KiB pages — strictly below `NativeBlockCodeCache`'s 16-page threshold
/// so `invalidate_range` never escalates to an arena-resetting `invalidate_all`).
const MAX_MULTI_STORE_SPAN: i64 = 32_768;

/// Maximum byte span for coalesced base-register load/store guards (`4 KiB`, touching
/// at most 2 physical 4 KiB pages so SMC self-page checks only inspect endpoints).
const MAX_COALESCED_GUARD_SPAN: i64 = 4_096;

/// Scratch virtual registers (`VReg(0..=5)` — independent `i32` & `i64` lanes).
const T0: VReg = VReg(0);
const T1: VReg = VReg(1);
const T2: VReg = VReg(2);
const T3: VReg = VReg(3);
const T4: VReg = VReg(4);
const T5: VReg = VReg(5);
/// Reserved 32-bit virtual register holding resolved branch target PC (or loop cond) across delay slots.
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

/// True if `pc` lies in 32-bit Kernel direct-mapped KSEG0 or KSEG1
/// (`0xFFFF_FFFF_8000_0000..=0xFFFF_FFFF_BFFF_FFFF`) and is 4-byte aligned.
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
            | OpKind::Addi
            | OpKind::Addiu
            | OpKind::Daddi
            | OpKind::Daddiu
            | OpKind::Slti
            | OpKind::Sltiu
            | OpKind::Andi
            | OpKind::Ori
            | OpKind::Xori
            | OpKind::Lui
            | OpKind::Add
            | OpKind::Addu
            | OpKind::Sub
            | OpKind::Subu
            | OpKind::Dadd
            | OpKind::Daddu
            | OpKind::Dsub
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
            | OpKind::TrapReg
            | OpKind::TrapImm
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
            | OpKind::Lwl
            | OpKind::Lwr
            | OpKind::Ldl
            | OpKind::Ldr
            | OpKind::Sb
            | OpKind::Sh
            | OpKind::Sw
            | OpKind::Sd
            | OpKind::Swl
            | OpKind::Swr
            | OpKind::Sdl
            | OpKind::Sdr
    )
}

/// Returns `true` if `op` is a non-memory op that may raise an architectural trap/overflow.
#[inline]
const fn is_trapping_non_mem_op(op: DecodedOp) -> bool {
    matches!(
        op.kind,
        OpKind::Add
            | OpKind::Addi
            | OpKind::Sub
            | OpKind::Dadd
            | OpKind::Daddi
            | OpKind::Dsub
            | OpKind::TrapReg
            | OpKind::TrapImm
    )
}

/// Returns the non-zero destination GPR written by `op`, if any.
#[inline]
const fn dest_gpr(op: DecodedOp) -> Option<u8> {
    let r = match op.kind {
        OpKind::Addi
        | OpKind::Addiu
        | OpKind::Daddi
        | OpKind::Daddiu
        | OpKind::Slti
        | OpKind::Sltiu
        | OpKind::Andi
        | OpKind::Ori
        | OpKind::Xori
        | OpKind::Lui
        | OpKind::Lb
        | OpKind::Lbu
        | OpKind::Lh
        | OpKind::Lhu
        | OpKind::Lw
        | OpKind::Lwu
        | OpKind::Ld
        | OpKind::Lwl
        | OpKind::Lwr
        | OpKind::Ldl
        | OpKind::Ldr => op.b,
        OpKind::Add
        | OpKind::Addu
        | OpKind::Sub
        | OpKind::Subu
        | OpKind::Dadd
        | OpKind::Daddu
        | OpKind::Dsub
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
        | OpKind::Mflo
        | OpKind::Jalr => op.c,
        OpKind::Jal
        | OpKind::Bltzal
        | OpKind::Bgezal
        | OpKind::Bltzall
        | OpKind::Bgezall => 31,
        _ => 0,
    };
    if r != 0 {
        Some(r)
    } else {
        None
    }
}

/// Returns the non-zero link register written by a branch/jump instruction, if any.
#[inline]
const fn branch_link_reg(op: DecodedOp) -> Option<u8> {
    match op.kind {
        OpKind::Jal | OpKind::Bltzal | OpKind::Bgezal | OpKind::Bltzall | OpKind::Bgezall => {
            Some(31)
        }
        OpKind::Jalr if op.c != 0 => Some(op.c),
        _ => None,
    }
}

/// Alignment mask (`align - 1`) and byte width for aligned memory ops; `None` for unaligned ops.
#[inline]
const fn aligned_mem_props(kind: OpKind) -> Option<(u64, i64)> {
    match kind {
        OpKind::Lb | OpKind::Lbu | OpKind::Sb => Some((0, 1)),
        OpKind::Lh | OpKind::Lhu | OpKind::Sh => Some((1, 2)),
        OpKind::Lw | OpKind::Lwu | OpKind::Sw => Some((3, 4)),
        OpKind::Ld | OpKind::Sd => Some((7, 8)),
        _ => None,
    }
}

/// Alignment mask (`0` for unaligned/byte ops, `1/3/7` for half/word/doubleword).
#[inline]
const fn mem_align_mask(kind: OpKind) -> u64 {
    match kind {
        OpKind::Lh | OpKind::Lhu | OpKind::Sh => 1,
        OpKind::Lw | OpKind::Lwu | OpKind::Sw => 3,
        OpKind::Ld | OpKind::Sd => 7,
        _ => 0,
    }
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

/// Proven-safe KSEG0/KSEG1 base-register window tracked across an unmodified base
/// register within one lowering pass to eliminate redundant mid-block memory guards.
#[derive(Copy, Clone, Default)]
struct ProvenBase {
    valid: bool,
    min_off: i64,
    max_end: i64,
    align_mask: u64,
    rdram_non_smc: bool,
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

/// Static lowering plan for a [`DecodedBlock`] ensuring bounded store-page spans.
struct BlockPlan {
    straight_count: usize,
    include_branch: bool,
    unroll_factor: u32,
}

/// Analyze `block` to determine how many straight-line ops fit without exceeding
/// the single-base store-span bound, whether the bundled `(branch, delay_slot)`
/// can be lowered, and whether a tight conditional self-loop can be unrolled.
fn plan_block(block: &DecodedBlock) -> BlockPlan {
    let ops = block.ops();
    let len = ops.len();
    let straight_limit = if block.has_branch_pair() {
        len - 2
    } else {
        len
    };

    let mut store_base: Option<(u8, i64, i64)> = None;
    let mut store_base_clobbered = false;
    let mut straight_count = 0usize;

    for &insn in ops.iter().take(straight_limit) {
        if insn.is_branch() || !is_jit_op_supported(insn) {
            break;
        }
        if insn.is_store() {
            let imm = (insn.imm as i32) as i64;
            match store_base {
                None => {
                    store_base = Some((insn.a, imm, imm));
                }
                Some((base, min_imm, max_imm)) => {
                    if store_base_clobbered || insn.a != base {
                        break;
                    }
                    let new_min = min_imm.min(imm);
                    let new_max = max_imm.max(imm);
                    if (new_max - new_min) > MAX_MULTI_STORE_SPAN {
                        break;
                    }
                    store_base = Some((base, new_min, new_max));
                }
            }
        }
        straight_count += 1;
        if let Some((base, _, _)) = store_base {
            if dest_gpr(insn) == Some(base) {
                store_base_clobbered = true;
            }
        }
    }

    let mut include_branch = false;
    if straight_count == straight_limit && block.has_branch_pair() {
        let branch_op = ops[len - 2];
        let delay_op = ops[len - 1];
        if is_jit_op_supported(branch_op)
            && is_jit_op_supported(delay_op)
            && !delay_op.is_branch()
        {
            let delay_store_ok = if delay_op.is_store() {
                match store_base {
                    None => true,
                    Some((base, min_imm, max_imm)) => {
                        let imm = (delay_op.imm as i32) as i64;
                        !store_base_clobbered
                            && delay_op.a == base
                            && branch_link_reg(branch_op) != Some(base)
                            && (max_imm.max(imm) - min_imm.min(imm)) <= MAX_MULTI_STORE_SPAN
                    }
                }
            } else {
                true
            };
            include_branch = delay_store_ok;
        }
    }

    let mut unroll_factor = 1u32;
    if include_branch && len <= 16 {
        let branch_op = ops[len - 2];
        let is_self_cond = matches!(
            branch_op.kind,
            OpKind::Beq
                | OpKind::Bne
                | OpKind::Blez
                | OpKind::Bgtz
                | OpKind::Bltz
                | OpKind::Bgez
                | OpKind::Beql
                | OpKind::Bnel
                | OpKind::Blezl
                | OpKind::Bgtzl
                | OpKind::Bltzl
                | OpKind::Bgezl
        );
        if is_self_cond {
            let start_pc32 = block.start_pc() as u32;
            let delay_pc32 = start_pc32.wrapping_add(((len - 1) as u32) * 4);
            let target32 = delay_pc32.wrapping_add(branch_op.imm);
            if target32 == start_pc32 {
                let candidate = if len <= 8 { 4 } else { 2 };
                // Ensure multi-iteration stores (if any) stay within a bounded page window
                // (`<= 16` pages) by requiring either zero stores or a single base register
                // that advances only by small `Addiu`/`Daddiu` constants.
                if self_loop_stores_safe_to_unroll(ops, candidate) {
                    unroll_factor = candidate;
                }
            }
        }
    }

    BlockPlan {
        straight_count,
        include_branch,
        unroll_factor,
    }
}

/// Checks whether unrolling a self-loop `factor` times guarantees `[store_min, store_max]`
/// stays safely within `MAX_MULTI_STORE_SPAN` (at most 9 pages, never triggering an arena reset).
fn self_loop_stores_safe_to_unroll(ops: &[DecodedOp], factor: u32) -> bool {
    let mut store_base: Option<u8> = None;
    let mut min_imm = i64::MAX;
    let mut max_imm = i64::MIN;

    for &op in ops {
        if op.is_store() {
            let imm = (op.imm as i32) as i64;
            match store_base {
                None => store_base = Some(op.a),
                Some(b) if b == op.a => {}
                Some(_) => return false,
            }
            min_imm = min_imm.min(imm);
            max_imm = max_imm.max(imm);
        }
    }

    let Some(base) = store_base else {
        return true;
    };
    if base == 0 {
        return false;
    }

    // Verify `base` is either unmodified or incremented/decremented only by small `Addiu`/`Daddiu`.
    let mut net_delta: i64 = 0;
    for &op in ops {
        if dest_gpr(op) == Some(base) {
            if matches!(op.kind, OpKind::Addiu | OpKind::Daddiu) && op.a == base {
                net_delta += (op.imm as i32) as i64;
            } else {
                return false;
            }
        }
    }
    let total_stride = net_delta.abs() * i64::from(factor.saturating_sub(1));
    let total_span = (max_imm - min_imm) + total_stride;
    total_span <= 4_096
}

/// Lowers a pre-decoded KSEG0/KSEG1 VR4300i [`DecodedBlock`] into a shared
/// [`wasmulator_jit_wasm::JitIrBlock`] consumable by BOTH Stage 2A `jit-wasm`
/// and Stage 2B `jit-native` (Cranelift).
///
/// Returns `None` if the block is empty, is outside KSEG0/KSEG1, is a pure idle
/// spin loop or `COP0 Count` polling spin-wait loop (both handled in O(1) directly),
/// or starts with an unsupported instruction.
pub fn lower_vr4300_block_to_ir(block: &DecodedBlock) -> Option<JitIrBlock> {
    if block.is_empty()
        || block.is_idle_loop()
        || block.is_count_wait_loop()
        || !is_kseg01_pc(block.start_pc())
    {
        return None;
    }

    let plan = plan_block(block);
    if plan.straight_count == 0 && !plan.include_branch {
        return None;
    }

    let ops = block.ops();
    let len = ops.len();
    let start_pc64 = block.start_pc();
    let start_pc32 = start_pc64 as u32;
    let block_phys_page = block.phys_page();

    let mut ir = JitIrBlock::new(start_pc32);
    // Tag SMC invalidation page with the 4 KiB PHYSICAL page so KSEG0 & KSEG1 aliases
    // invalidate together whenever physical memory is written!
    ir.block_page = block_phys_page;

    let mut gprs = GprCache64::new();
    let mut emitted_insns = 0u32;
    let mut cycles_accounted = 0u32;

    if plan.unroll_factor > 1 {
        let branch_idx = len - 2;
        let branch_op = ops[branch_idx];
        let delay_op = ops[len - 1];
        let branch_pc64 = start_pc64.wrapping_add((branch_idx as u64) * 4);
        let branch_pc32 = branch_pc64 as u32;
        let delay_pc32 = branch_pc32.wrapping_add(4);
        let fallthrough32 = branch_pc32.wrapping_add(8);

        for iter in 0..plan.unroll_factor {
            let is_last_iter = iter + 1 == plan.unroll_factor;
            let mut proven = [ProvenBase::default(); 32];

            // Lower straight-line prefix of this iteration.
            lower_straight_slice(
                &mut ir,
                &mut gprs,
                &mut proven,
                &ops[..plan.straight_count],
                start_pc32,
                block_phys_page,
                true, // always followed by branch+delay
                &mut emitted_insns,
                &mut cycles_accounted,
            );

            // Lower conditional self-loop branch + delay slot.
            if !is_last_iter {
                lower_unrolled_self_branch_step(
                    &mut ir,
                    &mut gprs,
                    branch_op,
                    delay_op,
                    branch_pc64,
                    fallthrough32,
                    block_phys_page,
                    &mut emitted_insns,
                    &mut cycles_accounted,
                );
            } else {
                lower_final_branch_pair(
                    &mut ir,
                    &mut gprs,
                    branch_op,
                    delay_op,
                    branch_pc64,
                    delay_pc32,
                    fallthrough32,
                    &mut emitted_insns,
                    &mut cycles_accounted,
                );
            }
        }

        ir.guest_cycles = emitted_insns;
        ir.guest_insns = emitted_insns;
        return Some(ir);
    }

    // Standard single-pass block lowering.
    let mut proven = [ProvenBase::default(); 32];
    lower_straight_slice(
        &mut ir,
        &mut gprs,
        &mut proven,
        &ops[..plan.straight_count],
        start_pc32,
        block_phys_page,
        plan.include_branch,
        &mut emitted_insns,
        &mut cycles_accounted,
    );

    if !plan.include_branch {
        let next_pc = start_pc32.wrapping_add((plan.straight_count as u32) * 4);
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

    let branch_idx = len - 2;
    let branch_op = ops[branch_idx];
    let delay_op = ops[len - 1];
    let branch_pc64 = start_pc64.wrapping_add((branch_idx as u64) * 4);
    let branch_pc32 = branch_pc64 as u32;
    let delay_pc32 = branch_pc32.wrapping_add(4);
    let fallthrough32 = branch_pc32.wrapping_add(8);

    lower_final_branch_pair(
        &mut ir,
        &mut gprs,
        branch_op,
        delay_op,
        branch_pc64,
        delay_pc32,
        fallthrough32,
        &mut emitted_insns,
        &mut cycles_accounted,
    );

    ir.guest_cycles = emitted_insns;
    ir.guest_insns = emitted_insns;
    Some(ir)
}

/// Lowers a straight-line slice of supported ops with base-register guard coalescing
/// and safe multi-store continuation.
#[allow(clippy::too_many_arguments)]
fn lower_straight_slice(
    ir: &mut JitIrBlock,
    gprs: &mut GprCache64,
    proven: &mut [ProvenBase; 32],
    ops: &[DecodedOp],
    start_pc32: u32,
    block_phys_page: u32,
    followed_by_branch: bool,
    emitted_insns: &mut u32,
    cycles_accounted: &mut u32,
) {
    let slice_len = ops.len();
    for (idx, &insn) in ops.iter().enumerate() {
        let insn_pc32 = start_pc32.wrapping_add((idx as u32) * 4);
        let has_more_after = (idx + 1 < slice_len) || followed_by_branch;

        if insn.is_mem_op() {
            lower_straight_mem_op(
                ir,
                gprs,
                proven,
                ops,
                idx,
                insn_pc32,
                block_phys_page,
                has_more_after,
                *emitted_insns,
                cycles_accounted,
            );
            *emitted_insns += 1;
        } else if is_trapping_non_mem_op(insn) {
            emit_trapping_op_guard(ir, gprs, insn, None);
            gprs.flush_dirty(ir);
            let delta = *emitted_insns - *cycles_accounted;
            if delta > 0 {
                ir.push(JitOp::AddCycles(delta));
                *cycles_accounted = *emitted_insns;
            }
            ir.push(JitOp::ExitIfNonZero {
                cond: T3,
                next_pc: insn_pc32,
            });
            if let Some(dst) = dest_gpr(insn) {
                gprs.write(ir, dst, T0);
            }
            *emitted_insns += 1;
        } else {
            lower_non_mem_op(ir, gprs, insn);
            *emitted_insns += 1;
        }

        if let Some(dst) = dest_gpr(insn) {
            proven[dst as usize].valid = false;
        }
    }
}

/// Lowers one straight-line memory op, coalescing base-register guards across
/// consecutive aligned accesses on the same unmodified base register.
#[allow(clippy::too_many_arguments)]
fn lower_straight_mem_op(
    ir: &mut JitIrBlock,
    gprs: &mut GprCache64,
    proven: &mut [ProvenBase; 32],
    ops: &[DecodedOp],
    idx: usize,
    insn_pc32: u32,
    block_phys_page: u32,
    has_more_after: bool,
    emitted_before: u32,
    cycles_accounted: &mut u32,
) {
    let op = ops[idx];
    let base = op.a;
    let imm = (op.imm as i32) as i64;

    // Fast-path: check if `base` already has a coalesced proof covering this exact access!
    if let Some((align_mask, width)) = aligned_mem_props(op.kind) {
        let pb = proven[base as usize];
        let need_rdram_non_smc = op.is_store() && has_more_after;
        if pb.valid
            && (imm as u64 & align_mask) == 0
            && align_mask <= pb.align_mask
            && imm >= pb.min_off
            && (imm + width) <= pb.max_end
            && (!need_rdram_non_smc || pb.rdram_non_smc)
        {
            emit_unchecked_paddr32(ir, gprs, base, op.imm);
            emit_mem_access_body(ir, gprs, op);
            return;
        }

        // Look ahead to coalesce >= 2 aligned accesses on the same unmodified base register!
        if base != 0 && (imm as u64 & align_mask) == 0 {
            if let Some(group) =
                scan_coalesced_base_group(ops, idx, base, has_more_after || idx + 1 < ops.len())
            {
                emit_coalesced_base_guard(
                    ir,
                    gprs,
                    base,
                    group.min_off,
                    group.max_end,
                    group.align_mask,
                    group.need_rdram_non_smc,
                    block_phys_page,
                    insn_pc32,
                    emitted_before,
                    cycles_accounted,
                );
                proven[base as usize] = ProvenBase {
                    valid: true,
                    min_off: group.min_off,
                    max_end: group.max_end,
                    align_mask: group.align_mask,
                    rdram_non_smc: group.need_rdram_non_smc,
                };
                emit_unchecked_paddr32(ir, gprs, base, op.imm);
                emit_mem_access_body(ir, gprs, op);
                return;
            }
        }
    }

    // Standard single-op guard: verify KSEG0/KSEG1 + alignment -> compute `T0(i32) = paddr32`.
    emit_single_mem_guard(ir, gprs, op, None);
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

    emit_mem_access_body(ir, gprs, op);

    // If this was a store AND more instructions follow in this block, exit immediately
    // after the store if it targeted MMIO (`>= 0x03F0_0000`) or our own 4 KiB code page (SMC).
    if op.is_store() && has_more_after {
        emit_post_store_mmio_or_smc_check(ir, block_phys_page);
        gprs.flush_dirty(ir);
        let after_insns = emitted_before + 1;
        let delta_after = after_insns - *cycles_accounted;
        if delta_after > 0 {
            ir.push(JitOp::AddCycles(delta_after));
            *cycles_accounted = after_insns;
        }
        ir.push(JitOp::ExitIfNonZero {
            cond: T3,
            next_pc: insn_pc32.wrapping_add(4),
        });
    }
}

struct CoalescedBaseGroup {
    min_off: i64,
    max_end: i64,
    align_mask: u64,
    need_rdram_non_smc: bool,
}

/// Scans forward from `start_idx` for `>= 2` aligned loads/stores off the same
/// unmodified `base` register fitting within a `4 KiB` window.
fn scan_coalesced_base_group(
    ops: &[DecodedOp],
    start_idx: usize,
    base: u8,
    block_continues_past_slice: bool,
) -> Option<CoalescedBaseGroup> {
    let mut min_off = i64::MAX;
    let mut max_end = i64::MIN;
    let mut align_mask = 0u64;
    let mut need_rdram_non_smc = false;
    let mut count = 0usize;

    for (j, &op) in ops.iter().enumerate().skip(start_idx) {
        if op.is_mem_op() && op.a == base {
            if let Some((am, width)) = aligned_mem_props(op.kind) {
                let imm = (op.imm as i32) as i64;
                if (imm as u64 & am) == 0 {
                    let cand_min = min_off.min(imm);
                    let cand_end = max_end.max(imm + width);
                    if (cand_end - cand_min) <= MAX_COALESCED_GUARD_SPAN {
                        min_off = cand_min;
                        max_end = cand_end;
                        align_mask |= am;
                        if op.is_store() && (j + 1 < ops.len() || block_continues_past_slice) {
                            need_rdram_non_smc = true;
                        }
                        count += 1;
                    }
                }
            }
        }
        if dest_gpr(op) == Some(base) {
            break;
        }
    }

    if count >= 2 {
        Some(CoalescedBaseGroup {
            min_off,
            max_end,
            align_mask,
            need_rdram_non_smc,
        })
    } else {
        None
    }
}

/// Emits ONE coalesced guard proving that `[base + min_off, base + max_end)` lies
/// strictly inside a single KSEG0 or KSEG1 region, satisfies `align_mask`, and
/// (when `need_rdram_non_smc`) stays inside RDRAM `< 0x03F0_0000` without touching
/// `block_phys_page`. Exits cleanly at `insn_pc32` on failure.
#[allow(clippy::too_many_arguments)]
fn emit_coalesced_base_guard(
    ir: &mut JitIrBlock,
    gprs: &mut GprCache64,
    base: u8,
    min_off: i64,
    max_end: i64,
    align_mask: u64,
    need_rdram_non_smc: bool,
    block_phys_page: u32,
    insn_pc32: u32,
    emitted_before: u32,
    cycles_accounted: &mut u32,
) {
    let span = (max_end - min_off) as u32;
    let vbase = gprs.read(ir, base, None);

    // T0(i64) = base + min_off
    if min_off != 0 {
        ir.push(JitOp::Const64 {
            dst: T1,
            value: min_off as u64,
        });
        ir.push(JitOp::Add64 {
            dst: T0,
            lhs: vbase,
            rhs: T1,
        });
    } else {
        ir.push(JitOp::Mov64 { dst: T0, src: vbase });
    }

    // 1. Check KSEG0/KSEG1 upper bits + alignment on `vbase`.
    ir.push(JitOp::Const64 {
        dst: T1,
        value: 0xFFFF_FFFF_C000_0000,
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

    if align_mask != 0 {
        ir.push(JitOp::Const64 {
            dst: T1,
            value: align_mask,
        });
        ir.push(JitOp::And64 {
            dst: T1,
            lhs: vbase,
            rhs: T1,
        });
        ir.push(JitOp::Ne64 {
            dst: T1,
            lhs: T1,
            rhs: V_ZERO,
        });
        ir.push(JitOp::Or32 {
            dst: T3,
            lhs: T3,
            rhs: T1,
        });
    }

    // 2. Compute `paddr_min = (T0 as u32) & 0x1FFF_FFFF` and check upper bound (no wrap / RDRAM).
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

    let upper_limit = if need_rdram_non_smc {
        RDRAM_LIMIT - span
    } else {
        0x2000_0000 - span
    };
    ir.push(JitOp::Const32 {
        dst: T1,
        value: upper_limit,
    });
    ir.push(JitOp::GtU32 {
        dst: T1,
        lhs: T0,
        rhs: T1,
    });
    ir.push(JitOp::Or32 {
        dst: T3,
        lhs: T3,
        rhs: T1,
    });

    // 3. When stores are in the coalesced group (span <= 4096 -> at most 2 pages),
    //    ensure neither start page nor end page equals `block_phys_page`.
    if need_rdram_non_smc {
        ir.push(JitOp::Const32 {
            dst: T2,
            value: PAGE_MASK,
        });
        ir.push(JitOp::And32 {
            dst: T1,
            lhs: T0,
            rhs: T2,
        });
        ir.push(JitOp::Const32 {
            dst: T4,
            value: block_phys_page,
        });
        ir.push(JitOp::Eq32 {
            dst: T1,
            lhs: T1,
            rhs: T4,
        });
        ir.push(JitOp::Or32 {
            dst: T3,
            lhs: T3,
            rhs: T1,
        });

        if span > 1 {
            ir.push(JitOp::Const32 {
                dst: T1,
                value: span - 1,
            });
            ir.push(JitOp::Add32 {
                dst: T1,
                lhs: T0,
                rhs: T1,
            });
            ir.push(JitOp::And32 {
                dst: T1,
                lhs: T1,
                rhs: T2,
            });
            ir.push(JitOp::Eq32 {
                dst: T1,
                lhs: T1,
                rhs: T4,
            });
            ir.push(JitOp::Or32 {
                dst: T3,
                lhs: T3,
                rhs: T1,
            });
        }
    }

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
}

/// Computes `T0(i32) = ((base as u32) + imm) & 0x1FFF_FFFF` without a runtime guard
/// (caller has already proven the access lies in KSEG0/KSEG1 and is aligned).
#[inline]
fn emit_unchecked_paddr32(ir: &mut JitIrBlock, gprs: &mut GprCache64, base: u8, imm: u32) {
    let vbase = gprs.read(ir, base, None);
    ir.push(JitOp::Wrap64To32 { dst: T0, src: vbase });
    if imm != 0 {
        ir.push(JitOp::Const32 {
            dst: T1,
            value: imm,
        });
        ir.push(JitOp::Add32 {
            dst: T0,
            lhs: T0,
            rhs: T1,
        });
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

/// Computes `vaddr` for a single memory op (honoring optional `link_override` for
/// delay slots reading a link register written by `JAL`/`JALR`/`*AL`), sets
/// `T3(i32) = 1` if out of KSEG0/KSEG1 or misaligned (`0` if safe), and places
/// `paddr32 = (vaddr as u32) & 0x1FFF_FFFF` into `T0(i32)`.
///
/// Only uses `T0..T3` (never touches `T4`, `T5`, or `V_NEXT_PC`).
fn emit_single_mem_guard(
    ir: &mut JitIrBlock,
    gprs: &mut GprCache64,
    op: DecodedOp,
    link_override: Option<(u8, u64)>,
) {
    let align_mask = mem_align_mask(op.kind);

    if let Some((link_reg, link_val)) = link_override {
        if op.a == link_reg {
            let vaddr = link_val.wrapping_add(sext32(op.imm));
            let ok = (vaddr & (0xFFFF_FFFF_C000_0000 | align_mask)) == 0xFFFF_FFFF_8000_0000;
            ir.push(JitOp::Const32 {
                dst: T3,
                value: u32::from(!ok),
            });
            ir.push(JitOp::Const32 {
                dst: T0,
                value: (vaddr as u32) & 0x1FFF_FFFF,
            });
            return;
        }
    }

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

    // Compute `paddr32 = (vaddr as u32) & 0x1FFF_FFFF` into `T0(i32)`.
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
}

/// Sets `T3(i32) = 1` if `T0(i32)` (`paddr`) is MMIO (`>= RDRAM_LIMIT`) or resides on
/// `block_phys_page` (SMC self-modification), else `0`. Preserves `T0`.
#[inline]
fn emit_post_store_mmio_or_smc_check(ir: &mut JitIrBlock, block_phys_page: u32) {
    ir.push(JitOp::Const32 {
        dst: T1,
        value: RDRAM_LIMIT,
    });
    ir.push(JitOp::GeU32 {
        dst: T3,
        lhs: T0,
        rhs: T1,
    });
    ir.push(JitOp::Const32 {
        dst: T1,
        value: PAGE_MASK,
    });
    ir.push(JitOp::And32 {
        dst: T1,
        lhs: T0,
        rhs: T1,
    });
    ir.push(JitOp::Const32 {
        dst: T2,
        value: block_phys_page,
    });
    ir.push(JitOp::Eq32 {
        dst: T1,
        lhs: T1,
        rhs: T2,
    });
    ir.push(JitOp::Or32 {
        dst: T3,
        lhs: T3,
        rhs: T1,
    });
}

/// Lowers one non-final iteration of an unrolled conditional self-loop (`branch_op` + `delay_op`).
///
/// On taken: executes `delay_op` and continues into the next unrolled iteration with GPRs cached.
/// On not-taken: exits cleanly to `fallthrough32` with exact cycle count.
#[allow(clippy::too_many_arguments)]
fn lower_unrolled_self_branch_step(
    ir: &mut JitIrBlock,
    gprs: &mut GprCache64,
    branch_op: DecodedOp,
    delay_op: DecodedOp,
    branch_pc64: u64,
    fallthrough32: u32,
    block_phys_page: u32,
    emitted_insns: &mut u32,
    cycles_accounted: &mut u32,
) {
    let branch_pc32 = branch_pc64 as u32;

    if branch_op.is_branch_likely() {
        // 1. Evaluate taken condition into `V_NEXT_PC(i32)` (`1` = taken, `0` = not taken).
        eval_cond_branch_flag(ir, gprs, branch_op, V_NEXT_PC);

        // 2. If delay slot can fault or store to MMIO/SMC, guard it gated by `taken`.
        if delay_op.is_mem_op() || is_trapping_non_mem_op(delay_op) {
            if delay_op.is_mem_op() {
                emit_single_mem_guard(ir, gprs, delay_op, None);
                if delay_op.is_store() {
                    // Preserve `T3` (KSEG/align fail) in `T4`, also fail on MMIO/SMC so we exit cleanly.
                    ir.push(JitOp::Mov32 { dst: T4, src: T3 });
                    emit_post_store_mmio_or_smc_check(ir, block_phys_page);
                    ir.push(JitOp::Or32 {
                        dst: T3,
                        lhs: T4,
                        rhs: T3,
                    });
                }
            } else {
                emit_trapping_op_guard(ir, gprs, delay_op, None);
            }
            ir.push(JitOp::And32 {
                dst: T3,
                lhs: T3,
                rhs: V_NEXT_PC,
            });
            gprs.flush_dirty(ir);
            let delta = *emitted_insns - *cycles_accounted;
            if delta > 0 {
                ir.push(JitOp::AddCycles(delta));
                *cycles_accounted = *emitted_insns;
            }
            ir.push(JitOp::ExitIfNonZero {
                cond: T3,
                next_pc: branch_pc32,
            });
        } else {
            gprs.flush_dirty(ir);
            let delta = *emitted_insns - *cycles_accounted;
            if delta > 0 {
                ir.push(JitOp::AddCycles(delta));
                *cycles_accounted = *emitted_insns;
            }
        }

        // 3. Account branch cycle and exit if NOT taken (nullifying delay slot!).
        ir.push(JitOp::AddCycles(1));
        *emitted_insns += 1;
        *cycles_accounted = *emitted_insns;
        ir.push(JitOp::ExitIfZero {
            cond: V_NEXT_PC,
            next_pc: fallthrough32,
        });

        // 4. Taken path: execute delay slot and roll straight into next iteration!
        emit_guarded_delay_body(ir, gprs, delay_op);
        *emitted_insns += 1;
        return;
    }

    // Standard non-likely conditional self-loop branch: delay slot ALWAYS executes.
    // 1. Evaluate taken condition into `V_NEXT_PC(i32)`.
    eval_cond_branch_flag(ir, gprs, branch_op, V_NEXT_PC);

    // 2. Guard delay slot before committing branch (exits at `branch_pc32` on fault or MMIO/SMC store).
    if delay_op.is_mem_op() || is_trapping_non_mem_op(delay_op) {
        if delay_op.is_mem_op() {
            emit_single_mem_guard(ir, gprs, delay_op, None);
            if delay_op.is_store() {
                ir.push(JitOp::Mov32 { dst: T4, src: T3 });
                emit_post_store_mmio_or_smc_check(ir, block_phys_page);
                ir.push(JitOp::Or32 {
                    dst: T3,
                    lhs: T4,
                    rhs: T3,
                });
            }
        } else {
            emit_trapping_op_guard(ir, gprs, delay_op, None);
        }
        gprs.flush_dirty(ir);
        let delta = *emitted_insns - *cycles_accounted;
        if delta > 0 {
            ir.push(JitOp::AddCycles(delta));
            *cycles_accounted = *emitted_insns;
        }
        ir.push(JitOp::ExitIfNonZero {
            cond: T3,
            next_pc: branch_pc32,
        });
    }

    // 3. Execute delay slot, flush dirty GPRs, add branch+delay cycles, exit if NOT taken.
    emit_guarded_delay_body(ir, gprs, delay_op);
    *emitted_insns += 2;
    gprs.flush_dirty(ir);
    let delta = *emitted_insns - *cycles_accounted;
    if delta > 0 {
        ir.push(JitOp::AddCycles(delta));
        *cycles_accounted = *emitted_insns;
    }
    ir.push(JitOp::ExitIfZero {
        cond: V_NEXT_PC,
        next_pc: fallthrough32,
    });
}

/// Lowers the final `(branch_op, delay_op)` pair of a block (supporting ALU, memory,
/// and trapping instructions in the delay slot with 100% bit-exact guard semantics).
#[allow(clippy::too_many_arguments)]
fn lower_final_branch_pair(
    ir: &mut JitIrBlock,
    gprs: &mut GprCache64,
    branch_op: DecodedOp,
    delay_op: DecodedOp,
    branch_pc64: u64,
    delay_pc32: u32,
    fallthrough32: u32,
    emitted_insns: &mut u32,
    cycles_accounted: &mut u32,
) {
    let branch_pc32 = branch_pc64 as u32;
    let link_val = branch_pc64.wrapping_add(8);
    let link_override = branch_link_reg(branch_op).map(|r| (r, link_val));
    let delay_needs_guard = delay_op.is_mem_op() || is_trapping_non_mem_op(delay_op);

    // ---- 1. `JR` / `JALR` ----
    if matches!(branch_op.kind, OpKind::Jr | OpKind::Jalr) {
        let va = gprs.read(ir, branch_op.a, None);
        ir.push(JitOp::Wrap64To32 {
            dst: V_NEXT_PC,
            src: va,
        });
        ir.push(JitOp::ExtendS32To64 {
            dst: T1,
            src: V_NEXT_PC,
        });
        ir.push(JitOp::Ne64 {
            dst: T5,
            lhs: va,
            rhs: T1,
        });

        if delay_needs_guard {
            if delay_op.is_mem_op() {
                emit_single_mem_guard(ir, gprs, delay_op, link_override);
            } else {
                emit_trapping_op_guard(ir, gprs, delay_op, link_override);
            }
            ir.push(JitOp::Or32 {
                dst: T5,
                lhs: T5,
                rhs: T3,
            });
        }

        gprs.flush_dirty(ir);
        let delta = *emitted_insns - *cycles_accounted;
        if delta > 0 {
            ir.push(JitOp::AddCycles(delta));
            *cycles_accounted = *emitted_insns;
        }
        ir.push(JitOp::ExitIfNonZero {
            cond: T5,
            next_pc: branch_pc32,
        });

        if let Some((link_reg, val)) = link_override {
            gprs.write_const64(ir, link_reg, val);
        }
        emit_guarded_delay_body(ir, gprs, delay_op);
        gprs.flush_dirty(ir);
        *emitted_insns += 2;
        ir.push(JitOp::AddCycles(*emitted_insns - *cycles_accounted));
        ir.push(JitOp::ExitIndirect { target: V_NEXT_PC });
        return;
    }

    // ---- 2. Branch-Likely (`BEQL`..`BGEZALL`) ----
    if branch_op.is_branch_likely() {
        let target32 = delay_pc32.wrapping_add(branch_op.imm);
        eval_cond_branch_flag(ir, gprs, branch_op, V_NEXT_PC);

        if delay_needs_guard {
            if delay_op.is_mem_op() {
                emit_single_mem_guard(ir, gprs, delay_op, link_override);
            } else {
                emit_trapping_op_guard(ir, gprs, delay_op, link_override);
            }
            // Only fail guard if branch IS taken (when not taken, delay slot is nullified!).
            ir.push(JitOp::And32 {
                dst: T3,
                lhs: T3,
                rhs: V_NEXT_PC,
            });
            gprs.flush_dirty(ir);
            let delta = *emitted_insns - *cycles_accounted;
            if delta > 0 {
                ir.push(JitOp::AddCycles(delta));
                *cycles_accounted = *emitted_insns;
            }
            ir.push(JitOp::ExitIfNonZero {
                cond: T3,
                next_pc: branch_pc32,
            });
        }

        // Write link register (`BLTZALL`/`BGEZALL`) AFTER confirming delay slot won't fault,
        // and BEFORE branching on not-taken (architecturally `$ra` is always written).
        if let Some((link_reg, val)) = link_override {
            gprs.write_const64(ir, link_reg, val);
        }
        gprs.flush_dirty(ir);
        *emitted_insns += 1;
        let delta = *emitted_insns - *cycles_accounted;
        if delta > 0 {
            ir.push(JitOp::AddCycles(delta));
            *cycles_accounted = *emitted_insns;
        }
        ir.push(JitOp::ExitIfZero {
            cond: V_NEXT_PC,
            next_pc: fallthrough32,
        });

        // Taken path: execute delay slot, flush dirty GPRs, add 1 cycle, exit to `target32`.
        emit_guarded_delay_body(ir, gprs, delay_op);
        gprs.flush_dirty(ir);
        *emitted_insns += 1;
        ir.push(JitOp::AddCycles(1));
        ir.push(JitOp::Exit { next_pc: target32 });
        return;
    }

    // ---- 3. Standard Non-Likely Branch / Jump (`J`, `JAL`, `BEQ`..`BGEZAL`) ----
    let static_target = match branch_op.kind {
        OpKind::J | OpKind::Jal => Some((delay_pc32 & 0xF000_0000) | branch_op.imm),
        _ => {
            let target32 = delay_pc32.wrapping_add(branch_op.imm);
            eval_cond_branch_flag(ir, gprs, branch_op, T0);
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
    };

    if delay_needs_guard {
        if delay_op.is_mem_op() {
            emit_single_mem_guard(ir, gprs, delay_op, link_override);
        } else {
            emit_trapping_op_guard(ir, gprs, delay_op, link_override);
        }
        gprs.flush_dirty(ir);
        let delta = *emitted_insns - *cycles_accounted;
        if delta > 0 {
            ir.push(JitOp::AddCycles(delta));
            *cycles_accounted = *emitted_insns;
        }
        ir.push(JitOp::ExitIfNonZero {
            cond: T3,
            next_pc: branch_pc32,
        });
    }

    if let Some((link_reg, val)) = link_override {
        gprs.write_const64(ir, link_reg, val);
    }
    emit_guarded_delay_body(ir, gprs, delay_op);
    gprs.flush_dirty(ir);

    *emitted_insns += 2;
    ir.push(JitOp::AddCycles(*emitted_insns - *cycles_accounted));
    match static_target {
        Some(target32) => ir.push(JitOp::Exit { next_pc: target32 }),
        None => ir.push(JitOp::ExitIndirect { target: V_NEXT_PC }),
    }
}

/// Executes the body of a delay-slot instruction whose guard (if memory or trapping)
/// has already been validated (`T0(i32)` holds `paddr` for mem ops; `T0(i64)` holds
/// the result for trapping ALU ops).
#[inline]
fn emit_guarded_delay_body(ir: &mut JitIrBlock, gprs: &mut GprCache64, delay_op: DecodedOp) {
    if delay_op.is_mem_op() {
        emit_mem_access_body(ir, gprs, delay_op);
    } else if is_trapping_non_mem_op(delay_op) {
        if let Some(dst) = dest_gpr(delay_op) {
            gprs.write(ir, dst, T0);
        }
    } else {
        lower_non_mem_op(ir, gprs, delay_op);
    }
}

/// Evaluates any conditional branch (`BEQ`..`BGEZALL`) 64-bit predicate into `dst(i32)`
/// (`1` = taken, `0` = not taken) without mutating any GPR or link register.
fn eval_cond_branch_flag(
    ir: &mut JitIrBlock,
    gprs: &mut GprCache64,
    op: DecodedOp,
    dst: VReg,
) {
    match op.kind {
        OpKind::Beq | OpKind::Beql => {
            let (va, vb) = gprs.read_pair(ir, op.a, op.b);
            ir.push(JitOp::Eq64 {
                dst,
                lhs: va,
                rhs: vb,
            });
        }
        OpKind::Bne | OpKind::Bnel => {
            let (va, vb) = gprs.read_pair(ir, op.a, op.b);
            ir.push(JitOp::Ne64 {
                dst,
                lhs: va,
                rhs: vb,
            });
        }
        OpKind::Blez | OpKind::Blezl => {
            // a <=s 0  <=>  !(0 <s a)
            let va = gprs.read(ir, op.a, None);
            ir.push(JitOp::LtS64 {
                dst,
                lhs: V_ZERO,
                rhs: va,
            });
            ir.push(JitOp::Eq32 {
                dst,
                lhs: dst,
                rhs: V_ZERO,
            });
        }
        OpKind::Bgtz | OpKind::Bgtzl => {
            // a >s 0  <=>  0 <s a
            let va = gprs.read(ir, op.a, None);
            ir.push(JitOp::LtS64 {
                dst,
                lhs: V_ZERO,
                rhs: va,
            });
        }
        OpKind::Bltz | OpKind::Bltzl | OpKind::Bltzal | OpKind::Bltzall => {
            let va = gprs.read(ir, op.a, None);
            ir.push(JitOp::LtS64 {
                dst,
                lhs: va,
                rhs: V_ZERO,
            });
        }
        OpKind::Bgez | OpKind::Bgezl | OpKind::Bgezal | OpKind::Bgezall => {
            let va = gprs.read(ir, op.a, None);
            ir.push(JitOp::LtS64 {
                dst,
                lhs: va,
                rhs: V_ZERO,
            });
            ir.push(JitOp::Eq32 {
                dst,
                lhs: dst,
                rhs: V_ZERO,
            });
        }
        other => unreachable!("unexpected conditional branch op: {other:?}"),
    }
}

/// Evaluates an overflow-trapping ALU (`Add`/`Addi`/`Sub`/`Dadd`/`Daddi`/`Dsub`)
/// or conditional trap (`TrapReg`/`TrapImm`) WITHOUT modifying any GPR.
///
/// Outputs:
/// - `T3(i32)`: `1` if trap/overflow fires, `0` otherwise.
/// - `T0(i64)`: computed result for `Add`/`Addi`/`Sub`/`Dadd`/`Daddi`/`Dsub`.
///
/// Only touches `T0..T3` (never touches `T4`, `T5`, or `V_NEXT_PC`).
fn emit_trapping_op_guard(
    ir: &mut JitIrBlock,
    gprs: &mut GprCache64,
    op: DecodedOp,
    link_override: Option<(u8, u64)>,
) {
    let read_or_override =
        |ir: &mut JitIrBlock, gprs: &mut GprCache64, r: u8, scratch: VReg, avoid: Option<VReg>| {
            if let Some((lr, lval)) = link_override {
                if r == lr {
                    ir.push(JitOp::Const64 {
                        dst: scratch,
                        value: lval,
                    });
                    return scratch;
                }
            }
            gprs.read(ir, r, avoid)
        };

    match op.kind {
        OpKind::Add => {
            let va = read_or_override(ir, gprs, op.a, T4, None);
            let vb = read_or_override(ir, gprs, op.b, T5, Some(va));
            ir.push(JitOp::Wrap64To32 { dst: T1, src: va });
            ir.push(JitOp::Wrap64To32 { dst: T2, src: vb });
            ir.push(JitOp::Add32 {
                dst: T0,
                lhs: T1,
                rhs: T2,
            });
            ir.push(JitOp::Xor32 {
                dst: T1,
                lhs: T1,
                rhs: T0,
            });
            ir.push(JitOp::Xor32 {
                dst: T2,
                lhs: T2,
                rhs: T0,
            });
            ir.push(JitOp::And32 {
                dst: T1,
                lhs: T1,
                rhs: T2,
            });
            ir.push(JitOp::LtS32 {
                dst: T3,
                lhs: T1,
                rhs: V_ZERO,
            });
            ir.push(JitOp::ExtendS32To64 { dst: T0, src: T0 });
        }
        OpKind::Addi => {
            let va = read_or_override(ir, gprs, op.a, T4, None);
            ir.push(JitOp::Wrap64To32 { dst: T1, src: va });
            ir.push(JitOp::Const32 {
                dst: T2,
                value: op.imm,
            });
            ir.push(JitOp::Add32 {
                dst: T0,
                lhs: T1,
                rhs: T2,
            });
            ir.push(JitOp::Xor32 {
                dst: T1,
                lhs: T1,
                rhs: T0,
            });
            ir.push(JitOp::Xor32 {
                dst: T2,
                lhs: T2,
                rhs: T0,
            });
            ir.push(JitOp::And32 {
                dst: T1,
                lhs: T1,
                rhs: T2,
            });
            ir.push(JitOp::LtS32 {
                dst: T3,
                lhs: T1,
                rhs: V_ZERO,
            });
            ir.push(JitOp::ExtendS32To64 { dst: T0, src: T0 });
        }
        OpKind::Sub => {
            let va = read_or_override(ir, gprs, op.a, T4, None);
            let vb = read_or_override(ir, gprs, op.b, T5, Some(va));
            ir.push(JitOp::Wrap64To32 { dst: T1, src: va });
            ir.push(JitOp::Wrap64To32 { dst: T2, src: vb });
            ir.push(JitOp::Sub32 {
                dst: T0,
                lhs: T1,
                rhs: T2,
            });
            ir.push(JitOp::Xor32 {
                dst: T2,
                lhs: T1,
                rhs: T2,
            });
            ir.push(JitOp::Xor32 {
                dst: T1,
                lhs: T1,
                rhs: T0,
            });
            ir.push(JitOp::And32 {
                dst: T1,
                lhs: T2,
                rhs: T1,
            });
            ir.push(JitOp::LtS32 {
                dst: T3,
                lhs: T1,
                rhs: V_ZERO,
            });
            ir.push(JitOp::ExtendS32To64 { dst: T0, src: T0 });
        }
        OpKind::Dadd => {
            let va = read_or_override(ir, gprs, op.a, T4, None);
            let vb = read_or_override(ir, gprs, op.b, T5, Some(va));
            ir.push(JitOp::Add64 {
                dst: T0,
                lhs: va,
                rhs: vb,
            });
            ir.push(JitOp::Xor64 {
                dst: T1,
                lhs: va,
                rhs: T0,
            });
            ir.push(JitOp::Xor64 {
                dst: T2,
                lhs: vb,
                rhs: T0,
            });
            ir.push(JitOp::And64 {
                dst: T1,
                lhs: T1,
                rhs: T2,
            });
            ir.push(JitOp::LtS64 {
                dst: T3,
                lhs: T1,
                rhs: V_ZERO,
            });
        }
        OpKind::Daddi => {
            let va = read_or_override(ir, gprs, op.a, T4, None);
            ir.push(JitOp::Const64 {
                dst: T2,
                value: sext32(op.imm),
            });
            ir.push(JitOp::Add64 {
                dst: T0,
                lhs: va,
                rhs: T2,
            });
            ir.push(JitOp::Xor64 {
                dst: T1,
                lhs: va,
                rhs: T0,
            });
            ir.push(JitOp::Xor64 {
                dst: T2,
                lhs: T2,
                rhs: T0,
            });
            ir.push(JitOp::And64 {
                dst: T1,
                lhs: T1,
                rhs: T2,
            });
            ir.push(JitOp::LtS64 {
                dst: T3,
                lhs: T1,
                rhs: V_ZERO,
            });
        }
        OpKind::Dsub => {
            let va = read_or_override(ir, gprs, op.a, T4, None);
            let vb = read_or_override(ir, gprs, op.b, T5, Some(va));
            ir.push(JitOp::Sub64 {
                dst: T0,
                lhs: va,
                rhs: vb,
            });
            ir.push(JitOp::Xor64 {
                dst: T1,
                lhs: va,
                rhs: vb,
            });
            ir.push(JitOp::Xor64 {
                dst: T2,
                lhs: va,
                rhs: T0,
            });
            ir.push(JitOp::And64 {
                dst: T1,
                lhs: T1,
                rhs: T2,
            });
            ir.push(JitOp::LtS64 {
                dst: T3,
                lhs: T1,
                rhs: V_ZERO,
            });
        }
        OpKind::TrapReg => {
            let va = read_or_override(ir, gprs, op.a, T4, None);
            let vb = read_or_override(ir, gprs, op.b, T5, Some(va));
            match op.sub {
                0x30 => {
                    // TGE: a >=s b  <=>  !(a <s b)
                    ir.push(JitOp::LtS64 {
                        dst: T3,
                        lhs: va,
                        rhs: vb,
                    });
                    ir.push(JitOp::Eq32 {
                        dst: T3,
                        lhs: T3,
                        rhs: V_ZERO,
                    });
                }
                0x31 => {
                    // TGEU: a >=u b  <=>  !(a <u b)
                    ir.push(JitOp::LtU64 {
                        dst: T3,
                        lhs: va,
                        rhs: vb,
                    });
                    ir.push(JitOp::Eq32 {
                        dst: T3,
                        lhs: T3,
                        rhs: V_ZERO,
                    });
                }
                0x32 => {
                    ir.push(JitOp::LtS64 {
                        dst: T3,
                        lhs: va,
                        rhs: vb,
                    });
                }
                0x33 => {
                    ir.push(JitOp::LtU64 {
                        dst: T3,
                        lhs: va,
                        rhs: vb,
                    });
                }
                0x34 => {
                    ir.push(JitOp::Eq64 {
                        dst: T3,
                        lhs: va,
                        rhs: vb,
                    });
                }
                0x36 => {
                    ir.push(JitOp::Ne64 {
                        dst: T3,
                        lhs: va,
                        rhs: vb,
                    });
                }
                _ => {
                    ir.push(JitOp::Const32 { dst: T3, value: 0 });
                }
            }
        }
        OpKind::TrapImm => {
            let va = read_or_override(ir, gprs, op.a, T1, None);
            ir.push(JitOp::Const64 {
                dst: T2,
                value: sext32(op.imm),
            });
            match op.sub {
                0x08 => {
                    ir.push(JitOp::LtS64 {
                        dst: T3,
                        lhs: va,
                        rhs: T2,
                    });
                    ir.push(JitOp::Eq32 {
                        dst: T3,
                        lhs: T3,
                        rhs: V_ZERO,
                    });
                }
                0x09 => {
                    ir.push(JitOp::LtU64 {
                        dst: T3,
                        lhs: va,
                        rhs: T2,
                    });
                    ir.push(JitOp::Eq32 {
                        dst: T3,
                        lhs: T3,
                        rhs: V_ZERO,
                    });
                }
                0x0A => {
                    ir.push(JitOp::LtS64 {
                        dst: T3,
                        lhs: va,
                        rhs: T2,
                    });
                }
                0x0B => {
                    ir.push(JitOp::LtU64 {
                        dst: T3,
                        lhs: va,
                        rhs: T2,
                    });
                }
                0x0C => {
                    ir.push(JitOp::Eq64 {
                        dst: T3,
                        lhs: va,
                        rhs: T2,
                    });
                }
                0x0E => {
                    ir.push(JitOp::Ne64 {
                        dst: T3,
                        lhs: va,
                        rhs: T2,
                    });
                }
                _ => {
                    ir.push(JitOp::Const32 { dst: T3, value: 0 });
                }
            }
        }
        other => unreachable!("unexpected trapping op: {other:?}"),
    }
}

/// Helper: reads Big-Endian 64-bit value at aligned `paddr` (`T0(i32)`) into `T1(i64)`.
/// Clobbers `T1`, `T3`. Preserves `T0`, `T2`, `T4`, `T5`.
#[inline]
fn emit_read_be64_t0_into_t1(ir: &mut JitIrBlock) {
    ir.push(JitOp::GuestRead32 { dst: T1, addr: T0 });
    ir.push(JitOp::Const32 { dst: T3, value: 4 });
    ir.push(JitOp::Add32 {
        dst: T3,
        lhs: T0,
        rhs: T3,
    });
    ir.push(JitOp::GuestRead32 { dst: T3, addr: T3 });
    ir.push(JitOp::ExtendU32To64 { dst: T1, src: T1 });
    ir.push(JitOp::Const64 { dst: T5, value: 32 });
    ir.push(JitOp::Shl64 {
        dst: T1,
        lhs: T1,
        rhs: T5,
    });
    ir.push(JitOp::ExtendU32To64 { dst: T3, src: T3 });
    ir.push(JitOp::Or64 {
        dst: T1,
        lhs: T1,
        rhs: T3,
    });
}

/// Helper: writes Big-Endian 64-bit value `val64` to aligned `paddr` (`T0(i32)`).
/// Advances `T0` by `+4` (still on the exact same 4 KiB page for 8-byte aligned `T0`).
/// Clobbers `T1`, `T2`, `T3`.
#[inline]
fn emit_write_be64_t0(ir: &mut JitIrBlock, val64: VReg) {
    ir.push(JitOp::Const64 { dst: T2, value: 32 });
    ir.push(JitOp::ShrU64 {
        dst: T3,
        lhs: val64,
        rhs: T2,
    });
    ir.push(JitOp::Wrap64To32 { dst: T3, src: T3 });
    ir.push(JitOp::GuestWrite32 { addr: T0, val: T3 });
    ir.push(JitOp::Const32 { dst: T2, value: 4 });
    ir.push(JitOp::Add32 {
        dst: T0,
        lhs: T0,
        rhs: T2,
    });
    ir.push(JitOp::Wrap64To32 {
        dst: T3,
        src: val64,
    });
    ir.push(JitOp::GuestWrite32 { addr: T0, val: T3 });
}

/// Performs the already-guarded bus read/write for `op` using `T0(i32) = paddr32`.
/// On stores, leaves `T0(i32)` pointing to an address on the exact same 4 KiB page
/// and same RDRAM/MMIO region as the store target.
fn emit_mem_access_body(ir: &mut JitIrBlock, gprs: &mut GprCache64, op: DecodedOp) {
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
            emit_read_be64_t0_into_t1(ir);
            gprs.write(ir, op.b, T1);
        }
        OpKind::Lwl => {
            // shift = (paddr & 3) * 8; mask = (1 << shift) - 1; res = (rt & mask) | (word << shift)
            ir.push(JitOp::Const32 { dst: T2, value: 3 });
            ir.push(JitOp::And32 {
                dst: T2,
                lhs: T0,
                rhs: T2,
            });
            ir.push(JitOp::Const32 { dst: T3, value: 3 });
            ir.push(JitOp::Shl32 {
                dst: T2,
                lhs: T2,
                rhs: T3,
            }); // shift
            ir.push(JitOp::Const32 {
                dst: T1,
                value: 0x1FFF_FFFC,
            });
            ir.push(JitOp::And32 {
                dst: T0,
                lhs: T0,
                rhs: T1,
            });
            ir.push(JitOp::GuestRead32 { dst: T1, addr: T0 });
            ir.push(JitOp::Shl32 {
                dst: T1,
                lhs: T1,
                rhs: T2,
            }); // word << shift
            ir.push(JitOp::Const32 { dst: T3, value: 1 });
            ir.push(JitOp::Shl32 {
                dst: T3,
                lhs: T3,
                rhs: T2,
            });
            ir.push(JitOp::Const32 { dst: T4, value: 1 });
            ir.push(JitOp::Sub32 {
                dst: T3,
                lhs: T3,
                rhs: T4,
            }); // mask
            let vrt = gprs.read(ir, op.b, None);
            ir.push(JitOp::Wrap64To32 { dst: T4, src: vrt });
            ir.push(JitOp::And32 {
                dst: T4,
                lhs: T4,
                rhs: T3,
            });
            ir.push(JitOp::Or32 {
                dst: T1,
                lhs: T4,
                rhs: T1,
            });
            ir.push(JitOp::ExtendS32To64 { dst: T1, src: T1 });
            gprs.write(ir, op.b, T1);
        }
        OpKind::Lwr => {
            // off = paddr & 3; shift = (3 - off) * 8; mask = 0xFFFF_FF00 << (off * 8)
            ir.push(JitOp::Const32 { dst: T2, value: 3 });
            ir.push(JitOp::And32 {
                dst: T4,
                lhs: T0,
                rhs: T2,
            }); // off
            ir.push(JitOp::Sub32 {
                dst: T2,
                lhs: T2,
                rhs: T4,
            }); // 3 - off
            ir.push(JitOp::Const32 { dst: T3, value: 3 });
            ir.push(JitOp::Shl32 {
                dst: T2,
                lhs: T2,
                rhs: T3,
            }); // shift
            ir.push(JitOp::Shl32 {
                dst: T4,
                lhs: T4,
                rhs: T3,
            }); // off * 8
            ir.push(JitOp::Const32 {
                dst: T1,
                value: 0x1FFF_FFFC,
            });
            ir.push(JitOp::And32 {
                dst: T0,
                lhs: T0,
                rhs: T1,
            });
            ir.push(JitOp::GuestRead32 { dst: T1, addr: T0 });
            ir.push(JitOp::ShrU32 {
                dst: T1,
                lhs: T1,
                rhs: T2,
            }); // word >> shift
            ir.push(JitOp::Const32 {
                dst: T3,
                value: 0xFFFF_FF00,
            });
            ir.push(JitOp::Shl32 {
                dst: T3,
                lhs: T3,
                rhs: T4,
            }); // mask
            let vrt = gprs.read(ir, op.b, None);
            ir.push(JitOp::Wrap64To32 { dst: T4, src: vrt });
            ir.push(JitOp::And32 {
                dst: T4,
                lhs: T4,
                rhs: T3,
            });
            ir.push(JitOp::Or32 {
                dst: T1,
                lhs: T4,
                rhs: T1,
            });
            ir.push(JitOp::ExtendS32To64 { dst: T1, src: T1 });
            gprs.write(ir, op.b, T1);
        }
        OpKind::Ldl => {
            // shift64 = (paddr & 7) * 8; mask64 = (1u64 << shift64) - 1
            ir.push(JitOp::Const32 { dst: T2, value: 7 });
            ir.push(JitOp::And32 {
                dst: T2,
                lhs: T0,
                rhs: T2,
            });
            ir.push(JitOp::Const32 { dst: T3, value: 3 });
            ir.push(JitOp::Shl32 {
                dst: T2,
                lhs: T2,
                rhs: T3,
            });
            ir.push(JitOp::ExtendU32To64 { dst: T2, src: T2 }); // shift64
            ir.push(JitOp::Const32 {
                dst: T1,
                value: 0x1FFF_FFF8,
            });
            ir.push(JitOp::And32 {
                dst: T0,
                lhs: T0,
                rhs: T1,
            });
            emit_read_be64_t0_into_t1(ir); // T1(i64) = dword
            ir.push(JitOp::Shl64 {
                dst: T1,
                lhs: T1,
                rhs: T2,
            });
            ir.push(JitOp::Const64 { dst: T3, value: 1 });
            ir.push(JitOp::Shl64 {
                dst: T3,
                lhs: T3,
                rhs: T2,
            });
            ir.push(JitOp::Const64 { dst: T4, value: 1 });
            ir.push(JitOp::Sub64 {
                dst: T3,
                lhs: T3,
                rhs: T4,
            }); // mask64
            let vrt = gprs.read(ir, op.b, None);
            ir.push(JitOp::And64 {
                dst: T4,
                lhs: vrt,
                rhs: T3,
            });
            ir.push(JitOp::Or64 {
                dst: T1,
                lhs: T4,
                rhs: T1,
            });
            gprs.write(ir, op.b, T1);
        }
        OpKind::Ldr => {
            // off = paddr & 7; shift64 = (7 - off) * 8; mask64 = 0xFFFF_FFFF_FFFF_FF00 << (off * 8)
            ir.push(JitOp::Const32 { dst: T2, value: 7 });
            ir.push(JitOp::And32 {
                dst: T4,
                lhs: T0,
                rhs: T2,
            }); // off
            ir.push(JitOp::Sub32 {
                dst: T2,
                lhs: T2,
                rhs: T4,
            }); // 7 - off
            ir.push(JitOp::Const32 { dst: T3, value: 3 });
            ir.push(JitOp::Shl32 {
                dst: T2,
                lhs: T2,
                rhs: T3,
            });
            ir.push(JitOp::ExtendU32To64 { dst: T2, src: T2 }); // shift64
            ir.push(JitOp::Shl32 {
                dst: T4,
                lhs: T4,
                rhs: T3,
            });
            ir.push(JitOp::ExtendU32To64 { dst: T4, src: T4 }); // off * 8
            ir.push(JitOp::Const32 {
                dst: T1,
                value: 0x1FFF_FFF8,
            });
            ir.push(JitOp::And32 {
                dst: T0,
                lhs: T0,
                rhs: T1,
            });
            emit_read_be64_t0_into_t1(ir); // T1(i64) = dword
            ir.push(JitOp::ShrU64 {
                dst: T1,
                lhs: T1,
                rhs: T2,
            });
            ir.push(JitOp::Const64 {
                dst: T3,
                value: 0xFFFF_FFFF_FFFF_FF00,
            });
            ir.push(JitOp::Shl64 {
                dst: T3,
                lhs: T3,
                rhs: T4,
            }); // mask64
            let vrt = gprs.read(ir, op.b, None);
            ir.push(JitOp::And64 {
                dst: T4,
                lhs: vrt,
                rhs: T3,
            });
            ir.push(JitOp::Or64 {
                dst: T1,
                lhs: T4,
                rhs: T1,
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
            let vb = gprs.read(ir, op.b, None);
            emit_write_be64_t0(ir, vb);
        }
        OpKind::Swl => {
            // shift = (paddr & 3) * 8; mask = !(u32::MAX >> shift); val = (word & mask) | (rt32 >> shift)
            ir.push(JitOp::Const32 { dst: T2, value: 3 });
            ir.push(JitOp::And32 {
                dst: T2,
                lhs: T0,
                rhs: T2,
            });
            ir.push(JitOp::Const32 { dst: T3, value: 3 });
            ir.push(JitOp::Shl32 {
                dst: T2,
                lhs: T2,
                rhs: T3,
            }); // shift
            ir.push(JitOp::Const32 {
                dst: T1,
                value: 0x1FFF_FFFC,
            });
            ir.push(JitOp::And32 {
                dst: T0,
                lhs: T0,
                rhs: T1,
            });
            ir.push(JitOp::GuestRead32 { dst: T1, addr: T0 });
            ir.push(JitOp::Const32 {
                dst: T3,
                value: u32::MAX,
            });
            ir.push(JitOp::ShrU32 {
                dst: T4,
                lhs: T3,
                rhs: T2,
            });
            ir.push(JitOp::Xor32 {
                dst: T3,
                lhs: T4,
                rhs: T3,
            }); // mask
            ir.push(JitOp::And32 {
                dst: T1,
                lhs: T1,
                rhs: T3,
            });
            let vb = gprs.read(ir, op.b, None);
            ir.push(JitOp::Wrap64To32 { dst: T4, src: vb });
            ir.push(JitOp::ShrU32 {
                dst: T4,
                lhs: T4,
                rhs: T2,
            });
            ir.push(JitOp::Or32 {
                dst: T1,
                lhs: T1,
                rhs: T4,
            });
            ir.push(JitOp::GuestWrite32 { addr: T0, val: T1 });
        }
        OpKind::Swr => {
            // shift = (3 - (paddr & 3)) * 8; mask = (1 << shift) - 1; val = (word & mask) | (rt32 << shift)
            ir.push(JitOp::Const32 { dst: T2, value: 3 });
            ir.push(JitOp::And32 {
                dst: T3,
                lhs: T0,
                rhs: T2,
            });
            ir.push(JitOp::Sub32 {
                dst: T2,
                lhs: T2,
                rhs: T3,
            });
            ir.push(JitOp::Const32 { dst: T3, value: 3 });
            ir.push(JitOp::Shl32 {
                dst: T2,
                lhs: T2,
                rhs: T3,
            }); // shift
            ir.push(JitOp::Const32 {
                dst: T1,
                value: 0x1FFF_FFFC,
            });
            ir.push(JitOp::And32 {
                dst: T0,
                lhs: T0,
                rhs: T1,
            });
            ir.push(JitOp::GuestRead32 { dst: T1, addr: T0 });
            ir.push(JitOp::Const32 { dst: T3, value: 1 });
            ir.push(JitOp::Shl32 {
                dst: T3,
                lhs: T3,
                rhs: T2,
            });
            ir.push(JitOp::Const32 { dst: T4, value: 1 });
            ir.push(JitOp::Sub32 {
                dst: T3,
                lhs: T3,
                rhs: T4,
            }); // mask
            ir.push(JitOp::And32 {
                dst: T1,
                lhs: T1,
                rhs: T3,
            });
            let vb = gprs.read(ir, op.b, None);
            ir.push(JitOp::Wrap64To32 { dst: T4, src: vb });
            ir.push(JitOp::Shl32 {
                dst: T4,
                lhs: T4,
                rhs: T2,
            });
            ir.push(JitOp::Or32 {
                dst: T1,
                lhs: T1,
                rhs: T4,
            });
            ir.push(JitOp::GuestWrite32 { addr: T0, val: T1 });
        }
        OpKind::Sdl => {
            // shift64 = (paddr & 7) * 8; mask64 = !(u64::MAX >> shift64)
            ir.push(JitOp::Const32 { dst: T2, value: 7 });
            ir.push(JitOp::And32 {
                dst: T2,
                lhs: T0,
                rhs: T2,
            });
            ir.push(JitOp::Const32 { dst: T3, value: 3 });
            ir.push(JitOp::Shl32 {
                dst: T2,
                lhs: T2,
                rhs: T3,
            });
            ir.push(JitOp::ExtendU32To64 { dst: T2, src: T2 }); // shift64
            ir.push(JitOp::Const32 {
                dst: T1,
                value: 0x1FFF_FFF8,
            });
            ir.push(JitOp::And32 {
                dst: T0,
                lhs: T0,
                rhs: T1,
            });
            emit_read_be64_t0_into_t1(ir); // T1(i64) = dword
            ir.push(JitOp::Const64 {
                dst: T3,
                value: u64::MAX,
            });
            ir.push(JitOp::ShrU64 {
                dst: T4,
                lhs: T3,
                rhs: T2,
            });
            ir.push(JitOp::Xor64 {
                dst: T3,
                lhs: T4,
                rhs: T3,
            }); // mask64
            ir.push(JitOp::And64 {
                dst: T1,
                lhs: T1,
                rhs: T3,
            });
            let vb = gprs.read(ir, op.b, None);
            ir.push(JitOp::ShrU64 {
                dst: T4,
                lhs: vb,
                rhs: T2,
            });
            ir.push(JitOp::Or64 {
                dst: T1,
                lhs: T1,
                rhs: T4,
            });
            emit_write_be64_t0(ir, T1);
        }
        OpKind::Sdr => {
            // shift64 = (7 - (paddr & 7)) * 8; mask64 = (1u64 << shift64) - 1
            ir.push(JitOp::Const32 { dst: T2, value: 7 });
            ir.push(JitOp::And32 {
                dst: T3,
                lhs: T0,
                rhs: T2,
            });
            ir.push(JitOp::Sub32 {
                dst: T2,
                lhs: T2,
                rhs: T3,
            });
            ir.push(JitOp::Const32 { dst: T3, value: 3 });
            ir.push(JitOp::Shl32 {
                dst: T2,
                lhs: T2,
                rhs: T3,
            });
            ir.push(JitOp::ExtendU32To64 { dst: T2, src: T2 }); // shift64
            ir.push(JitOp::Const32 {
                dst: T1,
                value: 0x1FFF_FFF8,
            });
            ir.push(JitOp::And32 {
                dst: T0,
                lhs: T0,
                rhs: T1,
            });
            emit_read_be64_t0_into_t1(ir); // T1(i64) = dword
            ir.push(JitOp::Const64 { dst: T3, value: 1 });
            ir.push(JitOp::Shl64 {
                dst: T3,
                lhs: T3,
                rhs: T2,
            });
            ir.push(JitOp::Const64 { dst: T4, value: 1 });
            ir.push(JitOp::Sub64 {
                dst: T3,
                lhs: T3,
                rhs: T4,
            }); // mask64
            ir.push(JitOp::And64 {
                dst: T1,
                lhs: T1,
                rhs: T3,
            });
            let vb = gprs.read(ir, op.b, None);
            ir.push(JitOp::Shl64 {
                dst: T4,
                lhs: vb,
                rhs: T2,
            });
            ir.push(JitOp::Or64 {
                dst: T1,
                lhs: T1,
                rhs: T4,
            });
            emit_write_be64_t0(ir, T1);
        }
        other => unreachable!("unsupported mem op in VR4300i JIT lowerer: {other:?}"),
    }
}

/// Lower a non-memory, non-trapping, non-branch VR4300i micro-op into `ir`.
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
        OpKind::Dsll
        | OpKind::Dsrl
        | OpKind::Dsra
        | OpKind::Dsll32
        | OpKind::Dsrl32
        | OpKind::Dsra32 => {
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
                });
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
