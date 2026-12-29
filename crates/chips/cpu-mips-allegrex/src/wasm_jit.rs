// SPDX-License-Identifier: MIT
//! Stage 2 Dynamic WASM-JIT Backend (`WasmJitBackend`, `WasmModuleEmitter`,
//! clean-room WebAssembly 1.0 binary validator, and zero-`unsafe` host runner).
//!
//! Compiles hot MIPS32 integer/ALU/shift/mul/load/store/branch basic blocks
//! into standalone, structurally validated **WebAssembly 1.0 MVP** binary
//! modules (`.wasm` bytes) matching the exact [`AllegrexJitContext`] linear
//! memory ABI.
//!
//! ## Host Instantiation Design
//! Execution of compiled modules is abstracted behind the static-dispatch
//! [`WasmBlockHost`] trait:
//! - [`EmbeddedWasmRunner`] (default): executes the emitted WebAssembly 1.0
//!   bytecode directly on all targets (native CLI & `wasm32`) with zero
//!   `unsafe` code and 100% bit-exact parity with Stage 1 & Interpreter.
//! - [`IrFallbackHost`]: compiles & validates `.wasm` modules for telemetry
//!   and falls back to pre-decoded IR execution.
//! - On `wasm32` browsers (Wave 2+ `wasm-bridge` / `sys-psp`), a concrete JS
//!   host implements [`WasmBlockHost`] via `WebAssembly.Module` +
//!   `WebAssembly.Instance` sharing linear `WebAssembly.Memory` directly —
//!   requiring zero changes to CPU, HLE, bus, or GU code.

#![cfg(feature = "alloc")]

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;

use crate::cache::{
    decode_block_into, BlockExecutor, DecodedBlock, DecodedBlockCache, PAGE_MASK, PAGE_SHIFT,
};
use crate::ir::{DecodedOp, OpKind};
use crate::{AllegrexState, BusMips};

/// Default execution hit count before a basic block is promoted to Stage 2 WASM-JIT.
pub const DEFAULT_HOT_THRESHOLD: u32 = 16;

const JIT_SLOTS: usize = 2048;
const PAGE_GEN_BUCKETS: usize = 4096;

/// Linear-memory byte offsets of [`AllegrexJitContext`] shared between host
/// and compiled WebAssembly 1.0 block modules.
pub mod ctx_off {
    /// `gpr[0..32]` (`32 × u32` = 128 bytes at offsets `0..128`).
    pub const GPR_BASE: u32 = 0;
    /// Current `PC` (`u32` at offset `128`).
    pub const PC: u32 = 128;
    /// Pending `delay_slot_pc` (`u32` at offset `132`).
    pub const DELAY_SLOT_PC: u32 = 132;
    /// `in_delay_slot` flag (`0` or `1`, `u32` at offset `136`).
    pub const IN_DELAY_SLOT: u32 = 136;
    /// `HI` multiplier register (`u32` at offset `140`).
    pub const HI: u32 = 140;
    /// `LO` multiplier register (`u32` at offset `144`).
    pub const LO: u32 = 144;
    /// Non-zero if any guest store occurred during this block invocation (`148`).
    pub const STORE_FLAG: u32 = 148;
    /// Lowest guest address written during this block (`152`).
    pub const STORE_MIN: u32 = 152;
    /// Highest guest address written during this block (`156`).
    pub const STORE_MAX: u32 = 156;
    /// 4 KiB page base of this compiled block for self-modifying code detection (`160`).
    pub const BLOCK_PAGE: u32 = 160;
    /// Total byte size of the context block (`164` bytes).
    pub const SIZE: usize = 164;
}

/// Imported function indices in `"env"` for every compiled WASM block module.
mod import_fn {
    pub const READ8: u32 = 0;
    pub const READ16: u32 = 1;
    pub const READ32: u32 = 2;
    pub const WRITE8: u32 = 3;
    pub const WRITE16: u32 = 4;
    pub const WRITE32: u32 = 5;
    pub const EXEC_BLOCK: u32 = 6;
}

/// Local variable indices inside the exported `"exec_block"` function.
mod local_idx {
    pub const CTX: u32 = 0;
    pub const MAX_CYCLES: u32 = 1;
    pub const ELAPSED: u32 = 2;
    pub const T0: u32 = 3;
    pub const T1: u32 = 4;
    pub const T2: u32 = 5;
    pub const A64: u32 = 6;
}

/// WebAssembly 1.0 value type encodings.
mod valtype {
    pub const I32: u8 = 0x7F;
    pub const I64: u8 = 0x7E;
    pub const F32: u8 = 0x7D;
    pub const F64: u8 = 0x7C;
}

/// WebAssembly 1.0 opcode constants used by [`WasmModuleEmitter`],
/// [`validate_wasm_module`], and [`EmbeddedWasmRunner`].
mod op {
    pub const NOP: u8 = 0x01;
    pub const BLOCK: u8 = 0x02;
    pub const IF: u8 = 0x04;
    pub const ELSE: u8 = 0x05;
    pub const END: u8 = 0x0B;
    pub const BR: u8 = 0x0C;
    pub const BR_IF: u8 = 0x0D;
    pub const CALL: u8 = 0x10;
    pub const DROP: u8 = 0x1A;
    pub const SELECT: u8 = 0x1B;
    pub const LOCAL_GET: u8 = 0x20;
    pub const LOCAL_SET: u8 = 0x21;
    pub const LOCAL_TEE: u8 = 0x22;
    pub const I32_LOAD: u8 = 0x28;
    pub const I32_STORE: u8 = 0x36;
    pub const I32_CONST: u8 = 0x41;
    pub const I64_CONST: u8 = 0x42;
    pub const I32_EQZ: u8 = 0x45;
    pub const I32_EQ: u8 = 0x46;
    pub const I32_NE: u8 = 0x47;
    pub const I32_LT_S: u8 = 0x48;
    pub const I32_LT_U: u8 = 0x49;
    pub const I32_GT_S: u8 = 0x4A;
    pub const I32_GT_U: u8 = 0x4B;
    pub const I32_LE_S: u8 = 0x4C;
    pub const I32_GE_S: u8 = 0x4E;
    pub const I32_GE_U: u8 = 0x4F;
    pub const I32_CLZ: u8 = 0x67;
    pub const I32_ADD: u8 = 0x6A;
    pub const I32_SUB: u8 = 0x6B;
    pub const I32_MUL: u8 = 0x6C;
    pub const I32_AND: u8 = 0x71;
    pub const I32_OR: u8 = 0x72;
    pub const I32_XOR: u8 = 0x73;
    pub const I32_SHL: u8 = 0x74;
    pub const I32_SHR_S: u8 = 0x75;
    pub const I32_SHR_U: u8 = 0x76;
    pub const I32_ROTR: u8 = 0x78;
    pub const I64_ADD: u8 = 0x7C;
    pub const I64_SUB: u8 = 0x7D;
    pub const I64_MUL: u8 = 0x7E;
    pub const I64_OR: u8 = 0x84;
    pub const I64_SHL: u8 = 0x86;
    pub const I64_SHR_U: u8 = 0x88;
    pub const I32_WRAP_I64: u8 = 0xA7;
    pub const I64_EXTEND_I32_S: u8 = 0xAC;
    pub const I64_EXTEND_I32_U: u8 = 0xAD;
}

/// Errors reported by [`validate_wasm_module`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum WasmValidationError {
    UnexpectedEof,
    InvalidMagic,
    InvalidVersion,
    InvalidSectionOrder,
    InvalidSectionLength,
    InvalidLeb128,
    InvalidValType,
    InvalidFuncType,
    InvalidUtf8,
    InvalidImportKind,
    InvalidLimits,
    InvalidExportKind,
    DuplicateExport,
    FunctionCodeCountMismatch,
    InvalidTypeIndex,
    InvalidFunctionIndex,
    InvalidLocalIndex,
    UnsupportedOpcode(u8),
    TypeStackUnderflow,
    TypeMismatch,
    ControlStackUnderflow,
    UnclosedControlBlock,
    InvalidBranchDepth,
    InvalidMemAlign,
    TrailingBytes,
}

/// Summary metadata returned by [`validate_wasm_module`] on valid WebAssembly 1.0 binaries.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ValidatedModuleInfo {
    pub num_types: usize,
    pub num_imports: usize,
    pub num_defined_funcs: usize,
    pub num_exports: usize,
    pub code_body_offset: usize,
    pub code_body_len: usize,
}

// ---- LEB128 Helpers ----

fn push_u32_leb(out: &mut Vec<u8>, mut val: u32) {
    loop {
        let mut byte = (val & 0x7F) as u8;
        val >>= 7;
        if val != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if val == 0 {
            break;
        }
    }
}

fn push_i32_leb(out: &mut Vec<u8>, mut val: i32) {
    loop {
        let byte = (val & 0x7F) as u8;
        val >>= 7;
        let done = (val == 0 && (byte & 0x40) == 0) || (val == -1 && (byte & 0x40) != 0);
        if done {
            out.push(byte);
            break;
        }
        out.push(byte | 0x80);
    }
}

fn push_i64_leb(out: &mut Vec<u8>, mut val: i64) {
    loop {
        let byte = (val & 0x7F) as u8;
        val >>= 7;
        let done = (val == 0 && (byte & 0x40) == 0) || (val == -1 && (byte & 0x40) != 0);
        if done {
            out.push(byte);
            break;
        }
        out.push(byte | 0x80);
    }
}

fn push_str(out: &mut Vec<u8>, s: &str) {
    push_u32_leb(out, s.len() as u32);
    out.extend_from_slice(s.as_bytes());
}

fn push_section(out: &mut Vec<u8>, id: u8, payload: &[u8]) {
    out.push(id);
    push_u32_leb(out, payload.len() as u32);
    out.extend_from_slice(payload);
}

/// Pure-Rust WebAssembly 1.0 MVP bytecode compiler for MIPS32 basic blocks.
#[derive(Clone, Debug, Default)]
pub struct WasmModuleEmitter {
    body: Vec<u8>,
}

impl WasmModuleEmitter {
    /// Construct a reusable [`WasmModuleEmitter`].
    pub fn new() -> Self {
        Self {
            body: Vec::with_capacity(512),
        }
    }

    /// Compile a pre-decoded MIPS32 [`DecodedBlock`] into a complete, standalone
    /// WebAssembly 1.0 binary module (`\0asm\x01\0\0\0...`).
    ///
    /// Returns `None` if the block contains any instruction not supported by the
    /// Stage 2 integer/load/store/branch compiler (e.g., `SYSCALL`, COP0, FPU, VFPU).
    pub fn compile_block(&mut self, block: &DecodedBlock) -> Option<Vec<u8>> {
        if block.is_empty() || !block.all_jit_supported() {
            return None;
        }

        self.body.clear();

        // Local declarations: 4 × i32 ($elapsed, $t0, $t1, $t2), 1 × i64 ($a64).
        push_u32_leb(&mut self.body, 2);
        push_u32_leb(&mut self.body, 4);
        self.body.push(valtype::I32);
        push_u32_leb(&mut self.body, 1);
        self.body.push(valtype::I64);

        // Outer `block $exit` (empty result type `0x40`).
        self.body.push(op::BLOCK);
        self.body.push(0x40);

        let ops = block.ops();
        let len = ops.len();
        let straight_end = if block.has_branch_pair() {
            len - 2
        } else {
            len
        };

        for (i, &insn) in ops.iter().enumerate().take(straight_end) {
            let insn_pc = block.start_pc().wrapping_add((i as u32) * 4);
            if i > 0 {
                self.emit_budget_check(0);
            }
            if !self.emit_straight_op(insn, insn_pc, block.page_addr, false) {
                return None;
            }
        }

        if block.has_branch_pair() {
            let branch_idx = len - 2;
            let branch_pc = block.start_pc().wrapping_add((branch_idx as u32) * 4);
            let branch_op = ops[branch_idx];
            let delay_op = ops[len - 1];

            if branch_idx > 0 {
                self.emit_budget_check(0);
            }

            if !self.emit_branch_eval(branch_op, branch_pc) {
                return None;
            }

            // Increment elapsed for branch instruction.
            self.emit_inc_elapsed();

            if branch_op.is_branch_likely() {
                // if $t2 (taken): enter delay slot; else: nullify delay slot & exit!
                self.local_get(local_idx::T2);
                self.body.push(op::IF);
                self.body.push(0x40);
                self.emit_ctx_store_const(ctx_off::PC, branch_pc.wrapping_add(4));
                self.emit_ctx_store_const(ctx_off::IN_DELAY_SLOT, 1);
                self.emit_ctx_store_local(ctx_off::DELAY_SLOT_PC, local_idx::T1);
                self.body.push(op::ELSE);
                self.emit_ctx_store_const(ctx_off::PC, branch_pc.wrapping_add(8));
                self.emit_ctx_store_const(ctx_off::IN_DELAY_SLOT, 0);
                self.emit_ctx_store_const(ctx_off::DELAY_SLOT_PC, 0);
                // Break out of outer `block $exit` (depth 1 from inside `else`).
                self.body.push(op::BR);
                push_u32_leb(&mut self.body, 1);
                self.body.push(op::END);
            } else {
                self.emit_ctx_store_const(ctx_off::PC, branch_pc.wrapping_add(4));
                self.emit_ctx_store_local(ctx_off::IN_DELAY_SLOT, local_idx::T2);
                self.ctx_store_header();
                self.local_get(local_idx::T1);
                self.i32_const(0);
                self.local_get(local_idx::T2);
                self.body.push(op::SELECT);
                self.ctx_store_commit(ctx_off::DELAY_SLOT_PC);
            }

            // Budget check before delay slot.
            self.emit_budget_check(0);

            // Delay slot execution (with `is_delay_slot = true` so PC resolves via $t2/$t1).
            let delay_pc = branch_pc.wrapping_add(4);
            if !self.emit_straight_op(delay_op, delay_pc, block.page_addr, true) {
                return None;
            }
        }

        // End outer `block $exit`, return `$elapsed`.
        self.body.push(op::END);
        self.local_get(local_idx::ELAPSED);
        self.body.push(op::END);

        Some(self.finish_module())
    }

    /// Assemble full WebAssembly 1.0 module sections wrapping `self.body`.
    fn finish_module(&self) -> Vec<u8> {
        let mut wasm = Vec::with_capacity(self.body.len() + 192);
        // Header: magic `\0asm` + version `1`.
        wasm.extend_from_slice(&[0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00]);

        // Section 1: Type section
        // Type 0: (i32) -> (i32)         [read8/16/32]
        // Type 1: (i32, i32) -> (i32)    [write8/16/32 & exec_block]
        let mut sec_type = Vec::with_capacity(16);
        push_u32_leb(&mut sec_type, 2);
        // Type 0
        sec_type.extend_from_slice(&[0x60, 1, valtype::I32, 1, valtype::I32]);
        // Type 1
        sec_type.extend_from_slice(&[0x60, 2, valtype::I32, valtype::I32, 1, valtype::I32]);
        push_section(&mut wasm, 1, &sec_type);

        // Section 2: Import section (1 memory + 6 bus functions)
        let mut sec_import = Vec::with_capacity(96);
        push_u32_leb(&mut sec_import, 7);
        // ("env", "mem") memory min=1
        push_str(&mut sec_import, "env");
        push_str(&mut sec_import, "mem");
        sec_import.push(0x02); // memory
        sec_import.push(0x00); // limits: min only
        push_u32_leb(&mut sec_import, 1);

        let fn_imports: [(&str, u32); 6] = [
            ("read8", 0),
            ("read16", 0),
            ("read32", 0),
            ("write8", 1),
            ("write16", 1),
            ("write32", 1),
        ];
        for (name, ty) in fn_imports {
            push_str(&mut sec_import, "env");
            push_str(&mut sec_import, name);
            sec_import.push(0x00); // func
            push_u32_leb(&mut sec_import, ty);
        }
        push_section(&mut wasm, 2, &sec_import);

        // Section 3: Function section (1 defined function using Type 1)
        let sec_func = [1u8, 1u8];
        push_section(&mut wasm, 3, &sec_func);

        // Section 7: Export section (exports "exec_block" -> func 6)
        let mut sec_export = Vec::with_capacity(24);
        push_u32_leb(&mut sec_export, 1);
        push_str(&mut sec_export, "exec_block");
        sec_export.push(0x00); // func
        push_u32_leb(&mut sec_export, import_fn::EXEC_BLOCK);
        push_section(&mut wasm, 7, &sec_export);

        // Section 10: Code section (1 body)
        let mut sec_code = Vec::with_capacity(self.body.len() + 8);
        push_u32_leb(&mut sec_code, 1);
        push_u32_leb(&mut sec_code, self.body.len() as u32);
        sec_code.extend_from_slice(&self.body);
        push_section(&mut wasm, 10, &sec_code);

        wasm
    }

    // ---- Low-level WASM emission helpers ----

    #[inline]
    fn local_get(&mut self, idx: u32) {
        self.body.push(op::LOCAL_GET);
        push_u32_leb(&mut self.body, idx);
    }

    #[inline]
    fn local_set(&mut self, idx: u32) {
        self.body.push(op::LOCAL_SET);
        push_u32_leb(&mut self.body, idx);
    }

    #[inline]
    fn local_tee(&mut self, idx: u32) {
        self.body.push(op::LOCAL_TEE);
        push_u32_leb(&mut self.body, idx);
    }

    #[inline]
    fn i32_const(&mut self, val: u32) {
        self.body.push(op::I32_CONST);
        push_i32_leb(&mut self.body, val as i32);
    }

    #[inline]
    fn i64_const(&mut self, val: i64) {
        self.body.push(op::I64_CONST);
        push_i64_leb(&mut self.body, val);
    }

    #[inline]
    fn call(&mut self, fn_idx: u32) {
        self.body.push(op::CALL);
        push_u32_leb(&mut self.body, fn_idx);
    }

    #[inline]
    fn ctx_load(&mut self, offset: u32) {
        self.local_get(local_idx::CTX);
        self.body.push(op::I32_LOAD);
        push_u32_leb(&mut self.body, 2); // align = 4
        push_u32_leb(&mut self.body, offset);
    }

    #[inline]
    fn ctx_store_header(&mut self) {
        self.local_get(local_idx::CTX);
    }

    #[inline]
    fn ctx_store_commit(&mut self, offset: u32) {
        self.body.push(op::I32_STORE);
        push_u32_leb(&mut self.body, 2); // align = 4
        push_u32_leb(&mut self.body, offset);
    }

    #[inline]
    fn emit_ctx_store_const(&mut self, offset: u32, val: u32) {
        self.ctx_store_header();
        self.i32_const(val);
        self.ctx_store_commit(offset);
    }

    #[inline]
    fn emit_ctx_store_local(&mut self, offset: u32, local: u32) {
        self.ctx_store_header();
        self.local_get(local);
        self.ctx_store_commit(offset);
    }

    #[inline]
    fn emit_gpr_get(&mut self, reg: u8) {
        if reg == 0 {
            self.i32_const(0);
        } else {
            self.ctx_load(ctx_off::GPR_BASE + u32::from(reg) * 4);
        }
    }

    /// Emit `if $elapsed >= $max_cycles { br depth }`.
    #[inline]
    fn emit_budget_check(&mut self, depth: u32) {
        self.local_get(local_idx::ELAPSED);
        self.local_get(local_idx::MAX_CYCLES);
        self.body.push(op::I32_GE_U);
        self.body.push(op::BR_IF);
        push_u32_leb(&mut self.body, depth);
    }

    #[inline]
    fn emit_inc_elapsed(&mut self) {
        self.local_get(local_idx::ELAPSED);
        self.i32_const(1);
        self.body.push(op::I32_ADD);
        self.local_set(local_idx::ELAPSED);
    }

    /// Emit PC advance after a non-branch op (handling delay-slot completion if `is_delay_slot`).
    fn emit_advance_pc(&mut self, insn_pc: u32, is_delay_slot: bool) {
        if is_delay_slot {
            self.local_get(local_idx::T2);
            self.body.push(op::IF);
            self.body.push(0x40);
            self.emit_ctx_store_local(ctx_off::PC, local_idx::T1);
            self.body.push(op::ELSE);
            self.emit_ctx_store_const(ctx_off::PC, insn_pc.wrapping_add(4));
            self.body.push(op::END);
            self.emit_ctx_store_const(ctx_off::IN_DELAY_SLOT, 0);
            self.emit_ctx_store_const(ctx_off::DELAY_SLOT_PC, 0);
        } else {
            self.emit_ctx_store_const(ctx_off::PC, insn_pc.wrapping_add(4));
        }
    }

    /// Emit branch condition (`$t2`) and target (`$t1`) + optional link write.
    fn emit_branch_eval(&mut self, insn: DecodedOp, insn_pc: u32) -> bool {
        let next_pc = insn_pc.wrapping_add(4);
        let link_pc = insn_pc.wrapping_add(8);

        match insn.kind {
            OpKind::J => {
                self.i32_const((next_pc & 0xF000_0000) | insn.imm);
                self.local_set(local_idx::T1);
                self.i32_const(1);
                self.local_set(local_idx::T2);
            }
            OpKind::Jal => {
                self.i32_const((next_pc & 0xF000_0000) | insn.imm);
                self.local_set(local_idx::T1);
                self.emit_ctx_store_const(ctx_off::GPR_BASE + 31 * 4, link_pc);
                self.i32_const(1);
                self.local_set(local_idx::T2);
            }
            OpKind::Jr => {
                self.emit_gpr_get(insn.a);
                self.local_set(local_idx::T1);
                self.i32_const(1);
                self.local_set(local_idx::T2);
            }
            OpKind::Jalr => {
                // Read target BEFORE writing link register (handles `jalr $r, $r`).
                self.emit_gpr_get(insn.a);
                self.local_set(local_idx::T1);
                if insn.c != 0 {
                    self.emit_ctx_store_const(ctx_off::GPR_BASE + u32::from(insn.c) * 4, link_pc);
                }
                self.i32_const(1);
                self.local_set(local_idx::T2);
            }
            OpKind::Beq | OpKind::Beql => {
                self.i32_const(next_pc.wrapping_add(insn.imm));
                self.local_set(local_idx::T1);
                self.emit_gpr_get(insn.a);
                self.emit_gpr_get(insn.b);
                self.body.push(op::I32_EQ);
                self.local_set(local_idx::T2);
            }
            OpKind::Bne | OpKind::Bnel => {
                self.i32_const(next_pc.wrapping_add(insn.imm));
                self.local_set(local_idx::T1);
                self.emit_gpr_get(insn.a);
                self.emit_gpr_get(insn.b);
                self.body.push(op::I32_NE);
                self.local_set(local_idx::T2);
            }
            OpKind::Blez | OpKind::Blezl => {
                self.i32_const(next_pc.wrapping_add(insn.imm));
                self.local_set(local_idx::T1);
                self.emit_gpr_get(insn.a);
                self.i32_const(0);
                self.body.push(op::I32_LE_S);
                self.local_set(local_idx::T2);
            }
            OpKind::Bgtz | OpKind::Bgtzl => {
                self.i32_const(next_pc.wrapping_add(insn.imm));
                self.local_set(local_idx::T1);
                self.emit_gpr_get(insn.a);
                self.i32_const(0);
                self.body.push(op::I32_GT_S);
                self.local_set(local_idx::T2);
            }
            OpKind::Bltz | OpKind::Bltzl => {
                self.i32_const(next_pc.wrapping_add(insn.imm));
                self.local_set(local_idx::T1);
                self.emit_gpr_get(insn.a);
                self.i32_const(0);
                self.body.push(op::I32_LT_S);
                self.local_set(local_idx::T2);
            }
            OpKind::Bgez | OpKind::Bgezl => {
                self.i32_const(next_pc.wrapping_add(insn.imm));
                self.local_set(local_idx::T1);
                self.emit_gpr_get(insn.a);
                self.i32_const(0);
                self.body.push(op::I32_GE_S);
                self.local_set(local_idx::T2);
            }
            OpKind::Bltzal | OpKind::Bltzall => {
                self.i32_const(next_pc.wrapping_add(insn.imm));
                self.local_set(local_idx::T1);
                self.emit_gpr_get(insn.a);
                self.i32_const(0);
                self.body.push(op::I32_LT_S);
                self.local_set(local_idx::T2);
                self.emit_ctx_store_const(ctx_off::GPR_BASE + 31 * 4, link_pc);
            }
            OpKind::Bgezal | OpKind::Bgezall => {
                self.i32_const(next_pc.wrapping_add(insn.imm));
                self.local_set(local_idx::T1);
                self.emit_gpr_get(insn.a);
                self.i32_const(0);
                self.body.push(op::I32_GE_S);
                self.local_set(local_idx::T2);
                self.emit_ctx_store_const(ctx_off::GPR_BASE + 31 * 4, link_pc);
            }
            _ => return false,
        }
        true
    }

    /// Emit a single non-branch MIPS32 instruction (including its cycle/PC update
    /// and SMC/yield check on stores).
    fn emit_straight_op(
        &mut self,
        insn: DecodedOp,
        insn_pc: u32,
        block_page: u32,
        is_delay_slot: bool,
    ) -> bool {
        let mut is_store = false;
        let mut store_width = 0u32;

        match insn.kind {
            OpKind::Nop | OpKind::Sync => {}

            // ---- ALU Immediates ----
            OpKind::Addiu => {
                if insn.b != 0 {
                    self.ctx_store_header();
                    self.emit_gpr_get(insn.a);
                    self.i32_const(insn.imm);
                    self.body.push(op::I32_ADD);
                    self.ctx_store_commit(ctx_off::GPR_BASE + u32::from(insn.b) * 4);
                }
            }
            OpKind::Slti => {
                if insn.b != 0 {
                    self.ctx_store_header();
                    self.emit_gpr_get(insn.a);
                    self.i32_const(insn.imm);
                    self.body.push(op::I32_LT_S);
                    self.ctx_store_commit(ctx_off::GPR_BASE + u32::from(insn.b) * 4);
                }
            }
            OpKind::Sltiu => {
                if insn.b != 0 {
                    self.ctx_store_header();
                    self.emit_gpr_get(insn.a);
                    self.i32_const(insn.imm);
                    self.body.push(op::I32_LT_U);
                    self.ctx_store_commit(ctx_off::GPR_BASE + u32::from(insn.b) * 4);
                }
            }
            OpKind::Andi => {
                if insn.b != 0 {
                    self.ctx_store_header();
                    self.emit_gpr_get(insn.a);
                    self.i32_const(insn.imm);
                    self.body.push(op::I32_AND);
                    self.ctx_store_commit(ctx_off::GPR_BASE + u32::from(insn.b) * 4);
                }
            }
            OpKind::Ori => {
                if insn.b != 0 {
                    self.ctx_store_header();
                    self.emit_gpr_get(insn.a);
                    self.i32_const(insn.imm);
                    self.body.push(op::I32_OR);
                    self.ctx_store_commit(ctx_off::GPR_BASE + u32::from(insn.b) * 4);
                }
            }
            OpKind::Xori => {
                if insn.b != 0 {
                    self.ctx_store_header();
                    self.emit_gpr_get(insn.a);
                    self.i32_const(insn.imm);
                    self.body.push(op::I32_XOR);
                    self.ctx_store_commit(ctx_off::GPR_BASE + u32::from(insn.b) * 4);
                }
            }
            OpKind::Lui => {
                if insn.b != 0 {
                    self.emit_ctx_store_const(ctx_off::GPR_BASE + u32::from(insn.b) * 4, insn.imm);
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
                if insn.c != 0 {
                    self.ctx_store_header();
                    self.emit_gpr_get(insn.a);
                    self.emit_gpr_get(insn.b);
                    let wop = match insn.kind {
                        OpKind::Addu => op::I32_ADD,
                        OpKind::Subu => op::I32_SUB,
                        OpKind::And => op::I32_AND,
                        OpKind::Or => op::I32_OR,
                        OpKind::Xor => op::I32_XOR,
                        OpKind::Slt => op::I32_LT_S,
                        OpKind::Sltu => op::I32_LT_U,
                        OpKind::Mul => op::I32_MUL,
                        _ => unreachable!(),
                    };
                    self.body.push(wop);
                    self.ctx_store_commit(ctx_off::GPR_BASE + u32::from(insn.c) * 4);
                }
            }
            OpKind::Nor => {
                if insn.c != 0 {
                    self.ctx_store_header();
                    self.emit_gpr_get(insn.a);
                    self.emit_gpr_get(insn.b);
                    self.body.push(op::I32_OR);
                    self.i32_const(u32::MAX);
                    self.body.push(op::I32_XOR);
                    self.ctx_store_commit(ctx_off::GPR_BASE + u32::from(insn.c) * 4);
                }
            }
            OpKind::Min => {
                if insn.c != 0 {
                    self.ctx_store_header();
                    self.emit_gpr_get(insn.a);
                    self.emit_gpr_get(insn.b);
                    self.emit_gpr_get(insn.a);
                    self.emit_gpr_get(insn.b);
                    self.body.push(op::I32_LT_S);
                    self.body.push(op::SELECT);
                    self.ctx_store_commit(ctx_off::GPR_BASE + u32::from(insn.c) * 4);
                }
            }
            OpKind::Max => {
                if insn.c != 0 {
                    self.ctx_store_header();
                    self.emit_gpr_get(insn.a);
                    self.emit_gpr_get(insn.b);
                    self.emit_gpr_get(insn.a);
                    self.emit_gpr_get(insn.b);
                    self.body.push(op::I32_GT_S);
                    self.body.push(op::SELECT);
                    self.ctx_store_commit(ctx_off::GPR_BASE + u32::from(insn.c) * 4);
                }
            }

            // ---- Shifts & Rotates ----
            OpKind::Sll | OpKind::Srl | OpKind::Sra | OpKind::Rotr => {
                if insn.c != 0 {
                    self.ctx_store_header();
                    self.emit_gpr_get(insn.b);
                    self.i32_const(u32::from(insn.sub));
                    let wop = match insn.kind {
                        OpKind::Sll => op::I32_SHL,
                        OpKind::Srl => op::I32_SHR_U,
                        OpKind::Sra => op::I32_SHR_S,
                        OpKind::Rotr => op::I32_ROTR,
                        _ => unreachable!(),
                    };
                    self.body.push(wop);
                    self.ctx_store_commit(ctx_off::GPR_BASE + u32::from(insn.c) * 4);
                }
            }
            OpKind::Sllv | OpKind::Srlv | OpKind::Srav | OpKind::Rotrv => {
                if insn.c != 0 {
                    self.ctx_store_header();
                    self.emit_gpr_get(insn.b);
                    self.emit_gpr_get(insn.a);
                    let wop = match insn.kind {
                        OpKind::Sllv => op::I32_SHL,
                        OpKind::Srlv => op::I32_SHR_U,
                        OpKind::Srav => op::I32_SHR_S,
                        OpKind::Rotrv => op::I32_ROTR,
                        _ => unreachable!(),
                    };
                    self.body.push(wop);
                    self.ctx_store_commit(ctx_off::GPR_BASE + u32::from(insn.c) * 4);
                }
            }

            // ---- Conditional Moves & Bit Manipulation ----
            OpKind::Movz => {
                if insn.c != 0 {
                    self.ctx_store_header();
                    self.emit_gpr_get(insn.a);
                    self.emit_gpr_get(insn.c);
                    self.emit_gpr_get(insn.b);
                    self.body.push(op::I32_EQZ);
                    self.body.push(op::SELECT);
                    self.ctx_store_commit(ctx_off::GPR_BASE + u32::from(insn.c) * 4);
                }
            }
            OpKind::Movn => {
                if insn.c != 0 {
                    self.ctx_store_header();
                    self.emit_gpr_get(insn.a);
                    self.emit_gpr_get(insn.c);
                    self.emit_gpr_get(insn.b);
                    self.body.push(op::SELECT);
                    self.ctx_store_commit(ctx_off::GPR_BASE + u32::from(insn.c) * 4);
                }
            }
            OpKind::Clz => {
                if insn.c != 0 {
                    self.ctx_store_header();
                    self.emit_gpr_get(insn.a);
                    self.body.push(op::I32_CLZ);
                    self.ctx_store_commit(ctx_off::GPR_BASE + u32::from(insn.c) * 4);
                }
            }
            OpKind::Clo => {
                if insn.c != 0 {
                    self.ctx_store_header();
                    self.emit_gpr_get(insn.a);
                    self.i32_const(u32::MAX);
                    self.body.push(op::I32_XOR);
                    self.body.push(op::I32_CLZ);
                    self.ctx_store_commit(ctx_off::GPR_BASE + u32::from(insn.c) * 4);
                }
            }
            OpKind::Seb => {
                if insn.c != 0 {
                    self.ctx_store_header();
                    self.emit_gpr_get(insn.b);
                    self.i32_const(24);
                    self.body.push(op::I32_SHL);
                    self.i32_const(24);
                    self.body.push(op::I32_SHR_S);
                    self.ctx_store_commit(ctx_off::GPR_BASE + u32::from(insn.c) * 4);
                }
            }
            OpKind::Seh => {
                if insn.c != 0 {
                    self.ctx_store_header();
                    self.emit_gpr_get(insn.b);
                    self.i32_const(16);
                    self.body.push(op::I32_SHL);
                    self.i32_const(16);
                    self.body.push(op::I32_SHR_S);
                    self.ctx_store_commit(ctx_off::GPR_BASE + u32::from(insn.c) * 4);
                }
            }
            OpKind::Wsbh => {
                if insn.c != 0 {
                    self.emit_gpr_get(insn.b);
                    self.local_set(local_idx::T0);
                    self.ctx_store_header();
                    self.local_get(local_idx::T0);
                    self.i32_const(0x00FF_00FF);
                    self.body.push(op::I32_AND);
                    self.i32_const(8);
                    self.body.push(op::I32_SHL);
                    self.local_get(local_idx::T0);
                    self.i32_const(0xFF00_FF00);
                    self.body.push(op::I32_AND);
                    self.i32_const(8);
                    self.body.push(op::I32_SHR_U);
                    self.body.push(op::I32_OR);
                    self.ctx_store_commit(ctx_off::GPR_BASE + u32::from(insn.c) * 4);
                }
            }
            OpKind::Wsbw => {
                if insn.c != 0 {
                    self.emit_gpr_get(insn.b);
                    self.local_set(local_idx::T0);
                    self.ctx_store_header();
                    self.local_get(local_idx::T0);
                    self.i32_const(24);
                    self.body.push(op::I32_SHL);
                    self.local_get(local_idx::T0);
                    self.i32_const(0x0000_FF00);
                    self.body.push(op::I32_AND);
                    self.i32_const(8);
                    self.body.push(op::I32_SHL);
                    self.body.push(op::I32_OR);
                    self.local_get(local_idx::T0);
                    self.i32_const(8);
                    self.body.push(op::I32_SHR_U);
                    self.i32_const(0x0000_FF00);
                    self.body.push(op::I32_AND);
                    self.body.push(op::I32_OR);
                    self.local_get(local_idx::T0);
                    self.i32_const(24);
                    self.body.push(op::I32_SHR_U);
                    self.body.push(op::I32_OR);
                    self.ctx_store_commit(ctx_off::GPR_BASE + u32::from(insn.c) * 4);
                }
            }
            OpKind::Ext => {
                if insn.b != 0 {
                    let pos = u32::from(insn.c);
                    let size = u32::from(insn.sub);
                    let mask = if size >= 32 {
                        u32::MAX
                    } else {
                        (1u32 << size) - 1
                    };
                    self.ctx_store_header();
                    self.emit_gpr_get(insn.a);
                    self.i32_const(pos);
                    self.body.push(op::I32_SHR_U);
                    self.i32_const(mask);
                    self.body.push(op::I32_AND);
                    self.ctx_store_commit(ctx_off::GPR_BASE + u32::from(insn.b) * 4);
                }
            }
            OpKind::Ins => {
                let pos = u32::from(insn.c);
                let msb = u32::from(insn.sub);
                if insn.b != 0 && msb >= pos {
                    let size = msb - pos + 1;
                    let mask = if size >= 32 {
                        u32::MAX
                    } else {
                        ((1u32 << size) - 1) << pos
                    };
                    self.ctx_store_header();
                    self.emit_gpr_get(insn.b);
                    self.i32_const(!mask);
                    self.body.push(op::I32_AND);
                    self.emit_gpr_get(insn.a);
                    self.i32_const(pos);
                    self.body.push(op::I32_SHL);
                    self.i32_const(mask);
                    self.body.push(op::I32_AND);
                    self.body.push(op::I32_OR);
                    self.ctx_store_commit(ctx_off::GPR_BASE + u32::from(insn.b) * 4);
                }
            }

            // ---- HI / LO Multiply ----
            OpKind::Mfhi => {
                if insn.c != 0 {
                    self.ctx_store_header();
                    self.ctx_load(ctx_off::HI);
                    self.ctx_store_commit(ctx_off::GPR_BASE + u32::from(insn.c) * 4);
                }
            }
            OpKind::Mflo => {
                if insn.c != 0 {
                    self.ctx_store_header();
                    self.ctx_load(ctx_off::LO);
                    self.ctx_store_commit(ctx_off::GPR_BASE + u32::from(insn.c) * 4);
                }
            }
            OpKind::Mthi => {
                self.ctx_store_header();
                self.emit_gpr_get(insn.a);
                self.ctx_store_commit(ctx_off::HI);
            }
            OpKind::Mtlo => {
                self.ctx_store_header();
                self.emit_gpr_get(insn.a);
                self.ctx_store_commit(ctx_off::LO);
            }
            OpKind::Mult | OpKind::Multu => {
                let ext = if insn.kind == OpKind::Mult {
                    op::I64_EXTEND_I32_S
                } else {
                    op::I64_EXTEND_I32_U
                };
                self.emit_gpr_get(insn.a);
                self.body.push(ext);
                self.emit_gpr_get(insn.b);
                self.body.push(ext);
                self.body.push(op::I64_MUL);
                self.local_set(local_idx::A64);
                self.emit_store_hilo_from_a64();
            }
            OpKind::Madd | OpKind::Maddu | OpKind::Msub | OpKind::Msubu => {
                let ext = if matches!(insn.kind, OpKind::Madd | OpKind::Msub) {
                    op::I64_EXTEND_I32_S
                } else {
                    op::I64_EXTEND_I32_U
                };
                let comb = if matches!(insn.kind, OpKind::Madd | OpKind::Maddu) {
                    op::I64_ADD
                } else {
                    op::I64_SUB
                };
                // acc = (u64(HI) << 32) | u64(LO)
                self.ctx_load(ctx_off::HI);
                self.body.push(op::I64_EXTEND_I32_U);
                self.i64_const(32);
                self.body.push(op::I64_SHL);
                self.ctx_load(ctx_off::LO);
                self.body.push(op::I64_EXTEND_I32_U);
                self.body.push(op::I64_OR);
                // prod = a * b
                self.emit_gpr_get(insn.a);
                self.body.push(ext);
                self.emit_gpr_get(insn.b);
                self.body.push(ext);
                self.body.push(op::I64_MUL);
                self.body.push(comb);
                self.local_set(local_idx::A64);
                self.emit_store_hilo_from_a64();
            }

            // ---- Loads ----
            OpKind::Lb | OpKind::Lbu | OpKind::Lh | OpKind::Lhu | OpKind::Lw => {
                let (fn_idx, align_mask, sign_shift) = match insn.kind {
                    OpKind::Lb => (import_fn::READ8, u32::MAX, 24u32),
                    OpKind::Lbu => (import_fn::READ8, u32::MAX, 0u32),
                    OpKind::Lh => (import_fn::READ16, !1u32, 16u32),
                    OpKind::Lhu => (import_fn::READ16, !1u32, 0u32),
                    OpKind::Lw => (import_fn::READ32, !3u32, 0u32),
                    _ => unreachable!(),
                };
                if insn.b != 0 {
                    self.ctx_store_header();
                }
                self.emit_gpr_get(insn.a);
                self.i32_const(insn.imm);
                self.body.push(op::I32_ADD);
                if align_mask != u32::MAX {
                    self.i32_const(align_mask);
                    self.body.push(op::I32_AND);
                }
                self.call(fn_idx);
                if insn.b != 0 {
                    if sign_shift != 0 {
                        self.i32_const(sign_shift);
                        self.body.push(op::I32_SHL);
                        self.i32_const(sign_shift);
                        self.body.push(op::I32_SHR_S);
                    }
                    self.ctx_store_commit(ctx_off::GPR_BASE + u32::from(insn.b) * 4);
                } else {
                    self.body.push(op::DROP);
                }
            }

            // ---- Stores ----
            OpKind::Sb | OpKind::Sh | OpKind::Sw => {
                is_store = true;
                let (fn_idx, align_mask, width) = match insn.kind {
                    OpKind::Sb => (import_fn::WRITE8, u32::MAX, 1u32),
                    OpKind::Sh => (import_fn::WRITE16, !1u32, 2u32),
                    OpKind::Sw => (import_fn::WRITE32, !3u32, 4u32),
                    _ => unreachable!(),
                };
                store_width = width;
                // Compute aligned store address into $t0.
                self.emit_gpr_get(insn.a);
                self.i32_const(insn.imm);
                self.body.push(op::I32_ADD);
                if align_mask != u32::MAX {
                    self.i32_const(align_mask);
                    self.body.push(op::I32_AND);
                }
                self.local_tee(local_idx::T0);
                self.emit_gpr_get(insn.b);
                self.call(fn_idx);
                // Store return value (`should_yield`) in `$b64`? Use stack/T0!
                // Wait: save yield flag in `$a64` (i64) or test after PC/elapsed update!
                self.body.push(op::I64_EXTEND_I32_U);
                self.local_set(local_idx::A64);

                // Update `store_flag` / `store_min` / `store_max` in context for SMC tracking.
                self.emit_record_store_span(width);
            }

            // Single branch at end of block without bundled delay slot.
            _ if insn.is_branch() => {
                if !self.emit_branch_eval(insn, insn_pc) {
                    return false;
                }
                self.emit_inc_elapsed();
                if insn.is_branch_likely() {
                    self.local_get(local_idx::T2);
                    self.body.push(op::IF);
                    self.body.push(0x40);
                    self.emit_ctx_store_const(ctx_off::PC, insn_pc.wrapping_add(4));
                    self.emit_ctx_store_const(ctx_off::IN_DELAY_SLOT, 1);
                    self.emit_ctx_store_local(ctx_off::DELAY_SLOT_PC, local_idx::T1);
                    self.body.push(op::ELSE);
                    self.emit_ctx_store_const(ctx_off::PC, insn_pc.wrapping_add(8));
                    self.emit_ctx_store_const(ctx_off::IN_DELAY_SLOT, 0);
                    self.emit_ctx_store_const(ctx_off::DELAY_SLOT_PC, 0);
                    self.body.push(op::END);
                } else {
                    self.emit_ctx_store_const(ctx_off::PC, insn_pc.wrapping_add(4));
                    self.emit_ctx_store_local(ctx_off::IN_DELAY_SLOT, local_idx::T2);
                    self.ctx_store_header();
                    self.local_get(local_idx::T1);
                    self.i32_const(0);
                    self.local_get(local_idx::T2);
                    self.body.push(op::SELECT);
                    self.ctx_store_commit(ctx_off::DELAY_SLOT_PC);
                }
                return true;
            }

            _ => return false,
        }

        self.emit_inc_elapsed();
        self.emit_advance_pc(insn_pc, is_delay_slot);

        if is_store {
            // Exit block early if bus requested yield (`$a64 != 0`) OR if store hit `block_page`!
            self.local_get(local_idx::A64);
            self.body.push(op::I32_WRAP_I64);
            self.local_get(local_idx::T0);
            self.i32_const(PAGE_MASK);
            self.body.push(op::I32_AND);
            self.i32_const(block_page);
            self.body.push(op::I32_EQ);
            self.body.push(op::I32_OR);
            if store_width > 1 {
                self.local_get(local_idx::T0);
                self.i32_const(store_width - 1);
                self.body.push(op::I32_ADD);
                self.i32_const(PAGE_MASK);
                self.body.push(op::I32_AND);
                self.i32_const(block_page);
                self.body.push(op::I32_EQ);
                self.body.push(op::I32_OR);
            }
            self.body.push(op::BR_IF);
            push_u32_leb(&mut self.body, 0);
        }

        true
    }

    fn emit_store_hilo_from_a64(&mut self) {
        self.ctx_store_header();
        self.local_get(local_idx::A64);
        self.body.push(op::I32_WRAP_I64);
        self.ctx_store_commit(ctx_off::LO);

        self.ctx_store_header();
        self.local_get(local_idx::A64);
        self.i64_const(32);
        self.body.push(op::I64_SHR_U);
        self.body.push(op::I32_WRAP_I64);
        self.ctx_store_commit(ctx_off::HI);
    }

    fn emit_record_store_span(&mut self, width: u32) {
        // If `store_flag == 0`, initialize min = T0, max = T0 + width - 1, store_flag = 1;
        // else expand min/max using unsigned comparisons.
        self.ctx_load(ctx_off::STORE_FLAG);
        self.body.push(op::I32_EQZ);
        self.body.push(op::IF);
        self.body.push(0x40);
        self.emit_ctx_store_const(ctx_off::STORE_FLAG, 1);
        self.emit_ctx_store_local(ctx_off::STORE_MIN, local_idx::T0);
        self.ctx_store_header();
        self.local_get(local_idx::T0);
        self.i32_const(width - 1);
        self.body.push(op::I32_ADD);
        self.ctx_store_commit(ctx_off::STORE_MAX);
        self.body.push(op::ELSE);
        // min = (T0 <u cur_min) ? T0 : cur_min
        self.ctx_store_header();
        self.local_get(local_idx::T0);
        self.ctx_load(ctx_off::STORE_MIN);
        self.local_get(local_idx::T0);
        self.ctx_load(ctx_off::STORE_MIN);
        self.body.push(op::I32_LT_U);
        self.body.push(op::SELECT);
        self.ctx_store_commit(ctx_off::STORE_MIN);
        // max = (end >u cur_max) ? end : cur_max
        self.ctx_store_header();
        self.local_get(local_idx::T0);
        self.i32_const(width - 1);
        self.body.push(op::I32_ADD);
        self.ctx_load(ctx_off::STORE_MAX);
        self.local_get(local_idx::T0);
        self.i32_const(width - 1);
        self.body.push(op::I32_ADD);
        self.ctx_load(ctx_off::STORE_MAX);
        self.body.push(op::I32_GT_U);
        self.body.push(op::SELECT);
        self.ctx_store_commit(ctx_off::STORE_MAX);
        self.body.push(op::END);
    }
}

// ============================================================================
// Clean-Room WebAssembly 1.0 Binary Structural & Type-Stack Validator
// ============================================================================

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    const fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }

    fn read_u8(&mut self) -> Result<u8, WasmValidationError> {
        let b = *self
            .bytes
            .get(self.pos)
            .ok_or(WasmValidationError::UnexpectedEof)?;
        self.pos += 1;
        Ok(b)
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], WasmValidationError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or(WasmValidationError::UnexpectedEof)?;
        if end > self.bytes.len() {
            return Err(WasmValidationError::UnexpectedEof);
        }
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u32_leb(&mut self) -> Result<u32, WasmValidationError> {
        let mut result = 0u32;
        let mut shift = 0u32;
        for _ in 0..5 {
            let b = self.read_u8()?;
            if shift == 28 && (b & 0xF0) != 0 {
                return Err(WasmValidationError::InvalidLeb128);
            }
            result |= u32::from(b & 0x7F) << shift;
            if (b & 0x80) == 0 {
                return Ok(result);
            }
            shift += 7;
        }
        Err(WasmValidationError::InvalidLeb128)
    }

    fn read_i32_leb(&mut self) -> Result<i32, WasmValidationError> {
        let mut result = 0i32;
        let mut shift = 0u32;
        for _ in 0..5 {
            let b = self.read_u8()?;
            if shift == 28 {
                let sign_ok = (b & 0x78) == 0 || (b & 0x78) == 0x78;
                if (b & 0x80) != 0 || !sign_ok {
                    return Err(WasmValidationError::InvalidLeb128);
                }
            }
            result |= i32::from(b & 0x7F).wrapping_shl(shift);
            shift += 7;
            if (b & 0x80) == 0 {
                if shift < 32 && (b & 0x40) != 0 {
                    result |= !0i32 << shift;
                }
                return Ok(result);
            }
        }
        Err(WasmValidationError::InvalidLeb128)
    }

    fn read_i64_leb(&mut self) -> Result<i64, WasmValidationError> {
        let mut result = 0i64;
        let mut shift = 0u32;
        for _ in 0..10 {
            let b = self.read_u8()?;
            if shift == 63 {
                let sign_ok = b == 0x00 || b == 0x7F;
                if !sign_ok {
                    return Err(WasmValidationError::InvalidLeb128);
                }
            }
            result |= i64::from(b & 0x7F).wrapping_shl(shift);
            shift += 7;
            if (b & 0x80) == 0 {
                if shift < 64 && (b & 0x40) != 0 {
                    result |= !0i64 << shift;
                }
                return Ok(result);
            }
        }
        Err(WasmValidationError::InvalidLeb128)
    }

    fn read_str(&mut self) -> Result<&'a str, WasmValidationError> {
        let len = self.read_u32_leb()? as usize;
        let bytes = self.read_bytes(len)?;
        core::str::from_utf8(bytes).map_err(|_| WasmValidationError::InvalidUtf8)
    }
}

#[derive(Clone, Debug)]
struct FuncSig {
    params: Vec<u8>,
    results: Vec<u8>,
}

fn check_valtype(b: u8) -> Result<u8, WasmValidationError> {
    match b {
        valtype::I32 | valtype::I64 | valtype::F32 | valtype::F64 => Ok(b),
        _ => Err(WasmValidationError::InvalidValType),
    }
}

/// Structurally and type-stack validate a WebAssembly 1.0 binary module.
///
/// Checks header magic/version, section ordering and lengths, LEB128 encoding,
/// type/import/function/export indices, UTF-8 names, duplicate exports, and
/// full bytecode operand & control-flow stack soundness.
pub fn validate_wasm_module(bytes: &[u8]) -> Result<ValidatedModuleInfo, WasmValidationError> {
    let mut r = Reader::new(bytes);
    let magic = r.read_bytes(4)?;
    if magic != [0x00, 0x61, 0x73, 0x6D] {
        return Err(WasmValidationError::InvalidMagic);
    }
    let version = r.read_bytes(4)?;
    if version != [0x01, 0x00, 0x00, 0x00] {
        return Err(WasmValidationError::InvalidVersion);
    }

    let mut last_sec_id = 0u8;
    let mut types: Vec<FuncSig> = Vec::new();
    let mut func_types: Vec<usize> = Vec::new();
    let mut num_imported_funcs = 0usize;
    let mut num_imports = 0usize;
    let mut num_defined_funcs = 0usize;
    let mut num_exports = 0usize;
    let mut code_body_offset = 0usize;
    let mut code_body_len = 0usize;
    let mut has_memory = false;

    while r.remaining() > 0 {
        let sec_id = r.read_u8()?;
        if sec_id != 0 {
            if sec_id > 12 || sec_id <= last_sec_id {
                return Err(WasmValidationError::InvalidSectionOrder);
            }
            last_sec_id = sec_id;
        }
        let sec_len = r.read_u32_leb()? as usize;
        let sec_start = r.pos;
        let sec_bytes = r.read_bytes(sec_len)?;
        let mut sr = Reader::new(sec_bytes);

        match sec_id {
            // Custom section
            0 => {
                let _name = sr.read_str()?;
            }
            // Type section
            1 => {
                let count = sr.read_u32_leb()? as usize;
                for _ in 0..count {
                    if sr.read_u8()? != 0x60 {
                        return Err(WasmValidationError::InvalidFuncType);
                    }
                    let np = sr.read_u32_leb()? as usize;
                    let mut params = Vec::with_capacity(np);
                    for _ in 0..np {
                        params.push(check_valtype(sr.read_u8()?)?);
                    }
                    let nr = sr.read_u32_leb()? as usize;
                    let mut results = Vec::with_capacity(nr);
                    for _ in 0..nr {
                        results.push(check_valtype(sr.read_u8()?)?);
                    }
                    types.push(FuncSig { params, results });
                }
                if sr.remaining() != 0 {
                    return Err(WasmValidationError::InvalidSectionLength);
                }
            }
            // Import section
            2 => {
                let count = sr.read_u32_leb()? as usize;
                num_imports = count;
                for _ in 0..count {
                    let _module = sr.read_str()?;
                    let _field = sr.read_str()?;
                    let kind = sr.read_u8()?;
                    match kind {
                        // Function import
                        0x00 => {
                            let ty_idx = sr.read_u32_leb()? as usize;
                            if ty_idx >= types.len() {
                                return Err(WasmValidationError::InvalidTypeIndex);
                            }
                            func_types.push(ty_idx);
                            num_imported_funcs += 1;
                        }
                        // Memory import
                        0x02 => {
                            let flags = sr.read_u8()?;
                            let min = sr.read_u32_leb()?;
                            if flags == 0x01 {
                                let max = sr.read_u32_leb()?;
                                if max < min {
                                    return Err(WasmValidationError::InvalidLimits);
                                }
                            } else if flags != 0x00 {
                                return Err(WasmValidationError::InvalidLimits);
                            }
                            has_memory = true;
                        }
                        _ => return Err(WasmValidationError::InvalidImportKind),
                    }
                }
                if sr.remaining() != 0 {
                    return Err(WasmValidationError::InvalidSectionLength);
                }
            }
            // Function section
            3 => {
                let count = sr.read_u32_leb()? as usize;
                num_defined_funcs = count;
                for _ in 0..count {
                    let ty_idx = sr.read_u32_leb()? as usize;
                    if ty_idx >= types.len() {
                        return Err(WasmValidationError::InvalidTypeIndex);
                    }
                    func_types.push(ty_idx);
                }
                if sr.remaining() != 0 {
                    return Err(WasmValidationError::InvalidSectionLength);
                }
            }
            // Memory section
            5 => {
                let count = sr.read_u32_leb()? as usize;
                for _ in 0..count {
                    let flags = sr.read_u8()?;
                    let min = sr.read_u32_leb()?;
                    if flags == 0x01 {
                        let max = sr.read_u32_leb()?;
                        if max < min {
                            return Err(WasmValidationError::InvalidLimits);
                        }
                    } else if flags != 0x00 {
                        return Err(WasmValidationError::InvalidLimits);
                    }
                    has_memory = true;
                }
                if sr.remaining() != 0 {
                    return Err(WasmValidationError::InvalidSectionLength);
                }
            }
            // Export section
            7 => {
                let count = sr.read_u32_leb()? as usize;
                num_exports = count;
                let mut seen: Vec<&str> = Vec::with_capacity(count);
                for _ in 0..count {
                    let name = sr.read_str()?;
                    if seen.contains(&name) {
                        return Err(WasmValidationError::DuplicateExport);
                    }
                    seen.push(name);
                    let kind = sr.read_u8()?;
                    let idx = sr.read_u32_leb()? as usize;
                    match kind {
                        0x00 => {
                            if idx >= func_types.len() {
                                return Err(WasmValidationError::InvalidFunctionIndex);
                            }
                        }
                        0x02 => {
                            if !has_memory || idx != 0 {
                                return Err(WasmValidationError::InvalidExportKind);
                            }
                        }
                        _ => return Err(WasmValidationError::InvalidExportKind),
                    }
                }
                if sr.remaining() != 0 {
                    return Err(WasmValidationError::InvalidSectionLength);
                }
            }
            // Code section
            10 => {
                let count = sr.read_u32_leb()? as usize;
                if count != num_defined_funcs {
                    return Err(WasmValidationError::FunctionCodeCountMismatch);
                }
                for f in 0..count {
                    let body_len = sr.read_u32_leb()? as usize;
                    let body_start = sec_start + sr.pos;
                    let body = sr.read_bytes(body_len)?;
                    if f == 0 {
                        code_body_offset = body_start;
                        code_body_len = body_len;
                    }
                    let sig = &types[func_types[num_imported_funcs + f]];
                    validate_func_body(body, sig, &types, &func_types, has_memory)?;
                }
                if sr.remaining() != 0 {
                    return Err(WasmValidationError::InvalidSectionLength);
                }
            }
            _ => {}
        }
    }

    if num_defined_funcs > 0 && code_body_len == 0 {
        return Err(WasmValidationError::FunctionCodeCountMismatch);
    }

    Ok(ValidatedModuleInfo {
        num_types: types.len(),
        num_imports,
        num_defined_funcs,
        num_exports,
        code_body_offset,
        code_body_len,
    })
}

#[derive(Copy, Clone, Debug)]
struct CtrlFrame {
    stack_height: usize,
    is_if: bool,
    unreachable: bool,
}

fn validate_func_body(
    body: &[u8],
    sig: &FuncSig,
    types: &[FuncSig],
    func_types: &[usize],
    has_memory: bool,
) -> Result<(), WasmValidationError> {
    let mut r = Reader::new(body);

    // Collect local types (params + declared locals).
    let mut locals = sig.params.clone();
    let local_groups = r.read_u32_leb()? as usize;
    for _ in 0..local_groups {
        let n = r.read_u32_leb()? as usize;
        let vt = check_valtype(r.read_u8()?)?;
        for _ in 0..n {
            locals.push(vt);
        }
    }

    let mut stack: Vec<u8> = Vec::with_capacity(32);
    let mut ctrl: Vec<CtrlFrame> = Vec::with_capacity(8);
    // Function-level frame.
    ctrl.push(CtrlFrame {
        stack_height: 0,
        is_if: false,
        unreachable: false,
    });

    let pop_ty = |stack: &mut Vec<u8>,
                  ctrl: &[CtrlFrame],
                  expected: u8|
     -> Result<(), WasmValidationError> {
        let frame = ctrl
            .last()
            .ok_or(WasmValidationError::ControlStackUnderflow)?;
        if stack.len() <= frame.stack_height {
            if frame.unreachable {
                return Ok(());
            }
            return Err(WasmValidationError::TypeStackUnderflow);
        }
        let got = stack.pop().unwrap();
        if got != expected {
            return Err(WasmValidationError::TypeMismatch);
        }
        Ok(())
    };

    while r.remaining() > 0 {
        let opc = r.read_u8()?;
        match opc {
            op::NOP => {}
            op::BLOCK => {
                let bt = r.read_u8()?;
                if bt != 0x40 {
                    check_valtype(bt)?;
                }
                ctrl.push(CtrlFrame {
                    stack_height: stack.len(),
                    is_if: false,
                    unreachable: false,
                });
            }
            op::IF => {
                let bt = r.read_u8()?;
                if bt != 0x40 {
                    check_valtype(bt)?;
                }
                pop_ty(&mut stack, &ctrl, valtype::I32)?;
                ctrl.push(CtrlFrame {
                    stack_height: stack.len(),
                    is_if: true,
                    unreachable: false,
                });
            }
            op::ELSE => {
                let frame = ctrl
                    .last_mut()
                    .ok_or(WasmValidationError::ControlStackUnderflow)?;
                if !frame.is_if {
                    return Err(WasmValidationError::ControlStackUnderflow);
                }
                stack.truncate(frame.stack_height);
                frame.unreachable = false;
            }
            op::END => {
                let frame = ctrl
                    .pop()
                    .ok_or(WasmValidationError::ControlStackUnderflow)?;
                if ctrl.is_empty() {
                    // End of function: stack must match function results.
                    if !frame.unreachable {
                        if stack.len() != sig.results.len() {
                            return Err(WasmValidationError::TypeMismatch);
                        }
                        for (got, &exp) in stack.iter().zip(sig.results.iter()) {
                            if *got != exp {
                                return Err(WasmValidationError::TypeMismatch);
                            }
                        }
                    }
                    if r.remaining() != 0 {
                        return Err(WasmValidationError::TrailingBytes);
                    }
                    return Ok(());
                } else {
                    stack.truncate(frame.stack_height);
                }
            }
            op::BR => {
                let depth = r.read_u32_leb()? as usize;
                if depth >= ctrl.len() {
                    return Err(WasmValidationError::InvalidBranchDepth);
                }
                if let Some(frame) = ctrl.last_mut() {
                    frame.unreachable = true;
                    stack.truncate(frame.stack_height);
                }
            }
            op::BR_IF => {
                let depth = r.read_u32_leb()? as usize;
                if depth >= ctrl.len() {
                    return Err(WasmValidationError::InvalidBranchDepth);
                }
                pop_ty(&mut stack, &ctrl, valtype::I32)?;
            }
            op::CALL => {
                let fidx = r.read_u32_leb()? as usize;
                if fidx >= func_types.len() {
                    return Err(WasmValidationError::InvalidFunctionIndex);
                }
                let callee = &types[func_types[fidx]];
                for &p in callee.params.iter().rev() {
                    pop_ty(&mut stack, &ctrl, p)?;
                }
                for &res in &callee.results {
                    stack.push(res);
                }
            }
            op::DROP => {
                let frame = ctrl
                    .last()
                    .ok_or(WasmValidationError::ControlStackUnderflow)?;
                if stack.len() <= frame.stack_height {
                    if !frame.unreachable {
                        return Err(WasmValidationError::TypeStackUnderflow);
                    }
                } else {
                    stack.pop();
                }
            }
            op::SELECT => {
                pop_ty(&mut stack, &ctrl, valtype::I32)?;
                let frame = ctrl
                    .last()
                    .ok_or(WasmValidationError::ControlStackUnderflow)?;
                if stack.len() >= frame.stack_height + 2 {
                    let t2 = stack.pop().unwrap();
                    let t1 = stack.pop().unwrap();
                    if t1 != t2 {
                        return Err(WasmValidationError::TypeMismatch);
                    }
                    stack.push(t1);
                } else if !frame.unreachable {
                    return Err(WasmValidationError::TypeStackUnderflow);
                }
            }
            op::LOCAL_GET => {
                let idx = r.read_u32_leb()? as usize;
                let vt = *locals
                    .get(idx)
                    .ok_or(WasmValidationError::InvalidLocalIndex)?;
                stack.push(vt);
            }
            op::LOCAL_SET => {
                let idx = r.read_u32_leb()? as usize;
                let vt = *locals
                    .get(idx)
                    .ok_or(WasmValidationError::InvalidLocalIndex)?;
                pop_ty(&mut stack, &ctrl, vt)?;
            }
            op::LOCAL_TEE => {
                let idx = r.read_u32_leb()? as usize;
                let vt = *locals
                    .get(idx)
                    .ok_or(WasmValidationError::InvalidLocalIndex)?;
                pop_ty(&mut stack, &ctrl, vt)?;
                stack.push(vt);
            }
            op::I32_LOAD => {
                if !has_memory {
                    return Err(WasmValidationError::InvalidMemAlign);
                }
                let align = r.read_u32_leb()?;
                let _offset = r.read_u32_leb()?;
                if align > 2 {
                    return Err(WasmValidationError::InvalidMemAlign);
                }
                pop_ty(&mut stack, &ctrl, valtype::I32)?;
                stack.push(valtype::I32);
            }
            op::I32_STORE => {
                if !has_memory {
                    return Err(WasmValidationError::InvalidMemAlign);
                }
                let align = r.read_u32_leb()?;
                let _offset = r.read_u32_leb()?;
                if align > 2 {
                    return Err(WasmValidationError::InvalidMemAlign);
                }
                pop_ty(&mut stack, &ctrl, valtype::I32)?;
                pop_ty(&mut stack, &ctrl, valtype::I32)?;
            }
            op::I32_CONST => {
                let _v = r.read_i32_leb()?;
                stack.push(valtype::I32);
            }
            op::I64_CONST => {
                let _v = r.read_i64_leb()?;
                stack.push(valtype::I64);
            }
            op::I32_EQZ | op::I32_CLZ => {
                pop_ty(&mut stack, &ctrl, valtype::I32)?;
                stack.push(valtype::I32);
            }
            op::I32_EQ
            | op::I32_NE
            | op::I32_LT_S
            | op::I32_LT_U
            | op::I32_GT_S
            | op::I32_GT_U
            | op::I32_LE_S
            | op::I32_GE_S
            | op::I32_GE_U
            | op::I32_ADD
            | op::I32_SUB
            | op::I32_MUL
            | op::I32_AND
            | op::I32_OR
            | op::I32_XOR
            | op::I32_SHL
            | op::I32_SHR_S
            | op::I32_SHR_U
            | op::I32_ROTR => {
                pop_ty(&mut stack, &ctrl, valtype::I32)?;
                pop_ty(&mut stack, &ctrl, valtype::I32)?;
                stack.push(valtype::I32);
            }
            op::I64_ADD | op::I64_SUB | op::I64_MUL | op::I64_OR | op::I64_SHL | op::I64_SHR_U => {
                pop_ty(&mut stack, &ctrl, valtype::I64)?;
                pop_ty(&mut stack, &ctrl, valtype::I64)?;
                stack.push(valtype::I64);
            }
            op::I32_WRAP_I64 => {
                pop_ty(&mut stack, &ctrl, valtype::I64)?;
                stack.push(valtype::I32);
            }
            op::I64_EXTEND_I32_S | op::I64_EXTEND_I32_U => {
                pop_ty(&mut stack, &ctrl, valtype::I32)?;
                stack.push(valtype::I64);
            }
            other => return Err(WasmValidationError::UnsupportedOpcode(other)),
        }
    }

    Err(WasmValidationError::UnclosedControlBlock)
}

// ============================================================================
// Static-Dispatch Host Instantiation Trait + Built-In WASM 1.0 Bytecode Runner
// ============================================================================

/// Outcome returned by [`WasmBlockHost::invoke_block`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct WasmInvokeResult {
    /// Exact cycles executed by the compiled block.
    pub cycles: u32,
    /// Optional guest memory store address range `(min_addr, max_addr)` for SMC invalidation.
    pub store_span: Option<(u32, u32)>,
}

/// Static-dispatch WebAssembly module compilation & invocation host trait.
///
/// On native targets and headless tests, [`EmbeddedWasmRunner`] validates and
/// directly executes the emitted WebAssembly 1.0 bytecode. On `wasm32` Web
/// Workers, `sys-psp` / `wasm-bridge` can supply a `JsWebAssemblyHost` calling
/// `WebAssembly.Module` + `WebAssembly.Instance` over shared linear memory.
pub trait WasmBlockHost: Default {
    /// Compiled module handle stored in each hot JIT cache slot.
    type Handle: Clone;

    /// Validate and compile/instantiate a WebAssembly 1.0 binary module.
    fn compile_module(&mut self, wasm_bytes: &[u8]) -> Option<Self::Handle>;

    /// Invoke a compiled `"exec_block"` module against `state` and `bus`.
    /// Returning `None` requests transparent fallback to Stage 1 IR.
    fn invoke_block<B: BusMips>(
        &mut self,
        handle: &Self::Handle,
        state: &mut AllegrexState,
        bus: &mut B,
        block_page: u32,
        max_cycles: u32,
    ) -> Option<WasmInvokeResult>;
}

/// Validated handle for [`EmbeddedWasmRunner`], holding the complete WebAssembly
/// 1.0 binary module and pre-sliced executable bytecode range.
#[derive(Clone, Debug)]
pub struct CompiledWasmModule {
    wasm_bytes: Box<[u8]>,
    code_start: usize,
    code_end: usize,
}

impl CompiledWasmModule {
    /// Raw WebAssembly 1.0 binary bytes (`\0asm\x01\0\0\0...`).
    #[inline]
    pub fn wasm_bytes(&self) -> &[u8] {
        &self.wasm_bytes
    }
}

/// Built-in zero-`unsafe` WebAssembly 1.0 host that validates every emitted
/// `.wasm` module and directly executes its WebAssembly 1.0 bytecode against
/// linear [`AllegrexJitContext`] memory and `BusMips` imports.
#[derive(Clone, Debug, Default)]
pub struct EmbeddedWasmRunner {
    compiled_count: u64,
    executed_count: u64,
}

impl EmbeddedWasmRunner {
    /// Total WebAssembly 1.0 modules successfully compiled & validated.
    #[inline]
    pub const fn compiled_count(&self) -> u64 {
        self.compiled_count
    }

    /// Total compiled WASM block invocations executed.
    #[inline]
    pub const fn executed_count(&self) -> u64 {
        self.executed_count
    }
}

impl WasmBlockHost for EmbeddedWasmRunner {
    type Handle = CompiledWasmModule;

    fn compile_module(&mut self, wasm_bytes: &[u8]) -> Option<Self::Handle> {
        let info = validate_wasm_module(wasm_bytes).ok()?;
        let body = &wasm_bytes[info.code_body_offset..info.code_body_offset + info.code_body_len];
        // Skip local declaration prefix to locate the start of executable bytecode.
        let mut r = Reader::new(body);
        let groups = r.read_u32_leb().ok()?;
        for _ in 0..groups {
            let _count = r.read_u32_leb().ok()?;
            let _vt = r.read_u8().ok()?;
        }
        let code_start = info.code_body_offset + r.pos;
        let code_end = info.code_body_offset + info.code_body_len;
        self.compiled_count = self.compiled_count.wrapping_add(1);
        Some(CompiledWasmModule {
            wasm_bytes: wasm_bytes.to_vec().into_boxed_slice(),
            code_start,
            code_end,
        })
    }

    fn invoke_block<B: BusMips>(
        &mut self,
        handle: &Self::Handle,
        state: &mut AllegrexState,
        bus: &mut B,
        block_page: u32,
        max_cycles: u32,
    ) -> Option<WasmInvokeResult> {
        // Pack `AllegrexState` into linear WASM memory (`AllegrexJitContext`).
        let mut mem = [0u8; 256];
        for r in 0..32 {
            write_mem_u32(&mut mem, ctx_off::GPR_BASE + (r as u32) * 4, state.gpr[r]);
        }
        write_mem_u32(&mut mem, ctx_off::PC, state.pc);
        write_mem_u32(&mut mem, ctx_off::DELAY_SLOT_PC, state.delay_slot_pc);
        write_mem_u32(
            &mut mem,
            ctx_off::IN_DELAY_SLOT,
            u32::from(state.in_delay_slot),
        );
        write_mem_u32(&mut mem, ctx_off::HI, state.hi);
        write_mem_u32(&mut mem, ctx_off::LO, state.lo);
        write_mem_u32(&mut mem, ctx_off::STORE_FLAG, 0);
        write_mem_u32(&mut mem, ctx_off::STORE_MIN, 0);
        write_mem_u32(&mut mem, ctx_off::STORE_MAX, 0);
        write_mem_u32(&mut mem, ctx_off::BLOCK_PAGE, block_page);

        let code = &handle.wasm_bytes[handle.code_start..handle.code_end];
        let elapsed = run_wasm_bytecode(code, &mut mem, bus, max_cycles)?;

        // Unpack `AllegrexJitContext` back into `AllegrexState`.
        for r in 1..32 {
            state.gpr[r] = read_mem_u32(&mem, ctx_off::GPR_BASE + (r as u32) * 4);
        }
        state.gpr[0] = 0;
        state.pc = read_mem_u32(&mem, ctx_off::PC);
        state.delay_slot_pc = read_mem_u32(&mem, ctx_off::DELAY_SLOT_PC);
        state.in_delay_slot = read_mem_u32(&mem, ctx_off::IN_DELAY_SLOT) != 0;
        state.hi = read_mem_u32(&mem, ctx_off::HI);
        state.lo = read_mem_u32(&mem, ctx_off::LO);
        state.advance_cycles(elapsed);

        let store_span = if read_mem_u32(&mem, ctx_off::STORE_FLAG) != 0 {
            Some((
                read_mem_u32(&mem, ctx_off::STORE_MIN),
                read_mem_u32(&mem, ctx_off::STORE_MAX),
            ))
        } else {
            None
        };

        self.executed_count = self.executed_count.wrapping_add(1);
        Some(WasmInvokeResult {
            cycles: elapsed,
            store_span,
        })
    }
}

/// Lightweight host that compiles & validates `.wasm` modules and transparently
/// delegates execution to Stage 1 IR (useful when benchmarking emission or when
/// dynamic WASM instantiation is disabled).
#[derive(Clone, Debug, Default)]
pub struct IrFallbackHost {
    compiled_count: u64,
}

impl IrFallbackHost {
    #[inline]
    pub const fn compiled_count(&self) -> u64 {
        self.compiled_count
    }
}

impl WasmBlockHost for IrFallbackHost {
    type Handle = Box<[u8]>;

    fn compile_module(&mut self, wasm_bytes: &[u8]) -> Option<Self::Handle> {
        validate_wasm_module(wasm_bytes).ok()?;
        self.compiled_count = self.compiled_count.wrapping_add(1);
        Some(wasm_bytes.to_vec().into_boxed_slice())
    }

    #[inline]
    fn invoke_block<B: BusMips>(
        &mut self,
        _handle: &Self::Handle,
        _state: &mut AllegrexState,
        _bus: &mut B,
        _block_page: u32,
        _max_cycles: u32,
    ) -> Option<WasmInvokeResult> {
        None
    }
}

#[inline(always)]
fn read_mem_u32(mem: &[u8; 256], offset: u32) -> u32 {
    let o = offset as usize;
    u32::from_le_bytes([mem[o], mem[o + 1], mem[o + 2], mem[o + 3]])
}

#[inline(always)]
fn write_mem_u32(mem: &mut [u8; 256], offset: u32, val: u32) {
    let o = offset as usize;
    let b = val.to_le_bytes();
    mem[o] = b[0];
    mem[o + 1] = b[1];
    mem[o + 2] = b[2];
    mem[o + 3] = b[3];
}

/// Execute validated WebAssembly 1.0 MVP bytecode emitted by [`WasmModuleEmitter`].
///
/// Stack-allocated fixed arrays guarantee zero heap allocations per invocation!
fn run_wasm_bytecode<B: BusMips>(
    code: &[u8],
    mem: &mut [u8; 256],
    bus: &mut B,
    max_cycles: u32,
) -> Option<u32> {
    let mut locals_i32 = [0u32; 6];
    locals_i32[local_idx::CTX as usize] = 0;
    locals_i32[local_idx::MAX_CYCLES as usize] = max_cycles;
    let mut locals_i64 = [0u64; 1];

    let mut stack = [0u64; 64];
    let mut sp = 0usize;

    let mut r = Reader::new(code);
    let mut depth = 0usize; // number of open structured blocks inside function

    while r.remaining() > 0 {
        let opc = r.read_u8().ok()?;
        match opc {
            op::NOP => {}
            op::BLOCK => {
                let _bt = r.read_u8().ok()?;
                depth += 1;
            }
            op::IF => {
                let _bt = r.read_u8().ok()?;
                sp = sp.checked_sub(1)?;
                let cond = stack[sp] as u32;
                depth += 1;
                if cond == 0 {
                    // Skip forward to matching `ELSE` or `END`.
                    skip_to_else_or_end(&mut r, &mut depth)?;
                }
            }
            op::ELSE => {
                // Reached `ELSE` after executing `then` branch -> skip to matching `END`.
                skip_to_end(&mut r, 0)?;
                depth = depth.checked_sub(1)?;
            }
            op::END => {
                if depth == 0 {
                    sp = sp.checked_sub(1)?;
                    return Some(stack[sp] as u32);
                }
                depth -= 1;
            }
            op::BR => {
                let target = r.read_u32_leb().ok()? as usize;
                skip_to_end(&mut r, target)?;
                depth = depth.checked_sub(target + 1)?;
            }
            op::BR_IF => {
                let target = r.read_u32_leb().ok()? as usize;
                sp = sp.checked_sub(1)?;
                let cond = stack[sp] as u32;
                if cond != 0 {
                    skip_to_end(&mut r, target)?;
                    depth = depth.checked_sub(target + 1)?;
                }
            }
            op::CALL => {
                let fidx = r.read_u32_leb().ok()?;
                match fidx {
                    import_fn::READ8 => {
                        sp = sp.checked_sub(1)?;
                        let addr = stack[sp] as u32;
                        stack[sp] = u64::from(bus.read8(addr));
                        sp += 1;
                    }
                    import_fn::READ16 => {
                        sp = sp.checked_sub(1)?;
                        let addr = stack[sp] as u32;
                        stack[sp] = u64::from(bus.read16(addr));
                        sp += 1;
                    }
                    import_fn::READ32 => {
                        sp = sp.checked_sub(1)?;
                        let addr = stack[sp] as u32;
                        stack[sp] = u64::from(bus.read32(addr));
                        sp += 1;
                    }
                    import_fn::WRITE8 => {
                        sp = sp.checked_sub(2)?;
                        let addr = stack[sp] as u32;
                        let val = stack[sp + 1] as u8;
                        bus.write8(addr, val);
                        stack[sp] = u64::from(bus.should_yield() || bus.irq_pending());
                        sp += 1;
                    }
                    import_fn::WRITE16 => {
                        sp = sp.checked_sub(2)?;
                        let addr = stack[sp] as u32;
                        let val = stack[sp + 1] as u16;
                        bus.write16(addr, val);
                        stack[sp] = u64::from(bus.should_yield() || bus.irq_pending());
                        sp += 1;
                    }
                    import_fn::WRITE32 => {
                        sp = sp.checked_sub(2)?;
                        let addr = stack[sp] as u32;
                        let val = stack[sp + 1] as u32;
                        bus.write32(addr, val);
                        stack[sp] = u64::from(bus.should_yield() || bus.irq_pending());
                        sp += 1;
                    }
                    _ => return None,
                }
            }
            op::DROP => {
                sp = sp.checked_sub(1)?;
            }
            op::SELECT => {
                sp = sp.checked_sub(3)?;
                let v1 = stack[sp];
                let v2 = stack[sp + 1];
                let c = stack[sp + 2] as u32;
                stack[sp] = if c != 0 { v1 } else { v2 };
                sp += 1;
            }
            op::LOCAL_GET => {
                let idx = r.read_u32_leb().ok()? as usize;
                let v = if idx < 6 {
                    u64::from(locals_i32[idx])
                } else {
                    locals_i64[idx - 6]
                };
                stack[sp] = v;
                sp += 1;
            }
            op::LOCAL_SET => {
                let idx = r.read_u32_leb().ok()? as usize;
                sp = sp.checked_sub(1)?;
                if idx < 6 {
                    locals_i32[idx] = stack[sp] as u32;
                } else {
                    locals_i64[idx - 6] = stack[sp];
                }
            }
            op::LOCAL_TEE => {
                let idx = r.read_u32_leb().ok()? as usize;
                let v = stack[sp.checked_sub(1)?];
                if idx < 6 {
                    locals_i32[idx] = v as u32;
                } else {
                    locals_i64[idx - 6] = v;
                }
            }
            op::I32_LOAD => {
                let _align = r.read_u32_leb().ok()?;
                let offset = r.read_u32_leb().ok()?;
                sp = sp.checked_sub(1)?;
                let base = stack[sp] as u32;
                let addr = base.wrapping_add(offset);
                stack[sp] = u64::from(read_mem_u32(mem, addr));
                sp += 1;
            }
            op::I32_STORE => {
                let _align = r.read_u32_leb().ok()?;
                let offset = r.read_u32_leb().ok()?;
                sp = sp.checked_sub(2)?;
                let base = stack[sp] as u32;
                let val = stack[sp + 1] as u32;
                write_mem_u32(mem, base.wrapping_add(offset), val);
            }
            op::I32_CONST => {
                let v = r.read_i32_leb().ok()? as u32;
                stack[sp] = u64::from(v);
                sp += 1;
            }
            op::I64_CONST => {
                let v = r.read_i64_leb().ok()? as u64;
                stack[sp] = v;
                sp += 1;
            }
            op::I32_EQZ => {
                let a = stack[sp - 1] as u32;
                stack[sp - 1] = u64::from(a == 0);
            }
            op::I32_CLZ => {
                let a = stack[sp - 1] as u32;
                stack[sp - 1] = u64::from(a.leading_zeros());
            }
            op::I32_EQ
            | op::I32_NE
            | op::I32_LT_S
            | op::I32_LT_U
            | op::I32_GT_S
            | op::I32_GT_U
            | op::I32_LE_S
            | op::I32_GE_S
            | op::I32_GE_U
            | op::I32_ADD
            | op::I32_SUB
            | op::I32_MUL
            | op::I32_AND
            | op::I32_OR
            | op::I32_XOR
            | op::I32_SHL
            | op::I32_SHR_S
            | op::I32_SHR_U
            | op::I32_ROTR => {
                sp = sp.checked_sub(2)?;
                let a = stack[sp] as u32;
                let b = stack[sp + 1] as u32;
                let res = match opc {
                    op::I32_EQ => u32::from(a == b),
                    op::I32_NE => u32::from(a != b),
                    op::I32_LT_S => u32::from((a as i32) < (b as i32)),
                    op::I32_LT_U => u32::from(a < b),
                    op::I32_GT_S => u32::from((a as i32) > (b as i32)),
                    op::I32_GT_U => u32::from(a > b),
                    op::I32_LE_S => u32::from((a as i32) <= (b as i32)),
                    op::I32_GE_S => u32::from((a as i32) >= (b as i32)),
                    op::I32_GE_U => u32::from(a >= b),
                    op::I32_ADD => a.wrapping_add(b),
                    op::I32_SUB => a.wrapping_sub(b),
                    op::I32_MUL => a.wrapping_mul(b),
                    op::I32_AND => a & b,
                    op::I32_OR => a | b,
                    op::I32_XOR => a ^ b,
                    op::I32_SHL => a.wrapping_shl(b & 31),
                    op::I32_SHR_S => ((a as i32).wrapping_shr(b & 31)) as u32,
                    op::I32_SHR_U => a.wrapping_shr(b & 31),
                    op::I32_ROTR => a.rotate_right(b & 31),
                    _ => unreachable!(),
                };
                stack[sp] = u64::from(res);
                sp += 1;
            }
            op::I64_ADD | op::I64_SUB | op::I64_MUL | op::I64_OR | op::I64_SHL | op::I64_SHR_U => {
                sp = sp.checked_sub(2)?;
                let a = stack[sp];
                let b = stack[sp + 1];
                let res = match opc {
                    op::I64_ADD => a.wrapping_add(b),
                    op::I64_SUB => a.wrapping_sub(b),
                    op::I64_MUL => a.wrapping_mul(b),
                    op::I64_OR => a | b,
                    op::I64_SHL => a.wrapping_shl((b & 63) as u32),
                    op::I64_SHR_U => a.wrapping_shr((b & 63) as u32),
                    _ => unreachable!(),
                };
                stack[sp] = res;
                sp += 1;
            }
            op::I32_WRAP_I64 => {
                stack[sp - 1] = u64::from(stack[sp - 1] as u32);
            }
            op::I64_EXTEND_I32_S => {
                stack[sp - 1] = (stack[sp - 1] as u32 as i32 as i64) as u64;
            }
            op::I64_EXTEND_I32_U => {
                stack[sp - 1] = u64::from(stack[sp - 1] as u32);
            }
            _ => return None,
        }
    }
    None
}

/// Skip immediate operands of a WASM opcode when scanning forward for `ELSE`/`END`.
fn skip_immediates(r: &mut Reader<'_>, opc: u8) -> Option<()> {
    match opc {
        op::BLOCK | op::IF => {
            let _ = r.read_u8().ok()?;
        }
        op::BR | op::BR_IF | op::CALL | op::LOCAL_GET | op::LOCAL_SET | op::LOCAL_TEE => {
            let _ = r.read_u32_leb().ok()?;
        }
        op::I32_LOAD | op::I32_STORE => {
            let _ = r.read_u32_leb().ok()?;
            let _ = r.read_u32_leb().ok()?;
        }
        op::I32_CONST => {
            let _ = r.read_i32_leb().ok()?;
        }
        op::I64_CONST => {
            let _ = r.read_i64_leb().ok()?;
        }
        _ => {}
    }
    Some(())
}

/// Skip forward past a false `IF` branch to either its matching `ELSE` or `END`.
fn skip_to_else_or_end(r: &mut Reader<'_>, depth: &mut usize) -> Option<()> {
    let mut nest = 0usize;
    while r.remaining() > 0 {
        let opc = r.read_u8().ok()?;
        match opc {
            op::BLOCK | op::IF => {
                let _ = r.read_u8().ok()?;
                nest += 1;
            }
            op::ELSE if nest == 0 => {
                return Some(());
            }
            op::END => {
                if nest == 0 {
                    *depth = depth.checked_sub(1)?;
                    return Some(());
                }
                nest -= 1;
            }
            _ => skip_immediates(r, opc)?,
        }
    }
    None
}

/// Skip forward past `target_depth` enclosing `END` markers (0 = current block's `END`).
fn skip_to_end(r: &mut Reader<'_>, target_depth: usize) -> Option<()> {
    let mut remaining_ends = target_depth + 1;
    while r.remaining() > 0 {
        let opc = r.read_u8().ok()?;
        match opc {
            op::BLOCK | op::IF => {
                let _ = r.read_u8().ok()?;
                remaining_ends += 1;
            }
            op::END => {
                remaining_ends -= 1;
                if remaining_ends == 0 {
                    return Some(());
                }
            }
            _ => skip_immediates(r, opc)?,
        }
    }
    None
}

// ============================================================================
// Stage 2 `WasmJitBackend` implementing `BlockExecutor`
// ============================================================================

#[derive(Clone, Debug)]
struct JitSlot<H: Clone> {
    block: DecodedBlock,
    exec_count: u32,
    compile_attempted: bool,
    compiled: Option<H>,
}

impl<H: Clone> JitSlot<H> {
    fn empty() -> Self {
        Self {
            block: DecodedBlock::empty(),
            exec_count: 0,
            compile_attempted: false,
            compiled: None,
        }
    }
}

/// Stage 2 Dynamic WASM-JIT [`BlockExecutor`].
///
/// Profiles basic-block execution frequency using Stage 1 pre-decoded IR, then
/// compiles hot integer/ALU/load/store/branch blocks once their hit count
/// reaches `hot_threshold` into validated WebAssembly 1.0 binary modules via
/// [`WasmModuleEmitter`]. Blocks containing syscalls, CP0, FPU, VFPU, or
/// uncompiled ops fall back seamlessly to Stage 1 IR with 100% bit-exact parity.
#[derive(Clone, Debug)]
pub struct WasmJitBackend<H: WasmBlockHost = EmbeddedWasmRunner> {
    slots: Box<[JitSlot<H::Handle>]>,
    page_gens: Box<[u32]>,
    ir_fallback: DecodedBlockCache,
    emitter: WasmModuleEmitter,
    host: H,
    hot_threshold: u32,
    global_epoch: u32,
    last_icache_epoch: u32,
    jit_hits: u64,
    ir_hits: u64,
    compilations: u64,
}

impl<H: WasmBlockHost> Default for WasmJitBackend<H> {
    fn default() -> Self {
        Self::new()
    }
}

impl<H: WasmBlockHost> WasmJitBackend<H> {
    /// Construct a new Stage 2 [`WasmJitBackend`] with [`DEFAULT_HOT_THRESHOLD`].
    pub fn new() -> Self {
        Self::with_hot_threshold(DEFAULT_HOT_THRESHOLD)
    }

    /// Construct a Stage 2 [`WasmJitBackend`] with a custom hot-block promotion threshold.
    pub fn with_hot_threshold(hot_threshold: u32) -> Self {
        let mut slots = Vec::with_capacity(JIT_SLOTS);
        for _ in 0..JIT_SLOTS {
            slots.push(JitSlot::empty());
        }
        Self {
            slots: slots.into_boxed_slice(),
            page_gens: vec![1u32; PAGE_GEN_BUCKETS].into_boxed_slice(),
            ir_fallback: DecodedBlockCache::new(),
            emitter: WasmModuleEmitter::new(),
            host: H::default(),
            hot_threshold: hot_threshold.max(1),
            global_epoch: 1,
            last_icache_epoch: 0,
            jit_hits: 0,
            ir_hits: 0,
            compilations: 0,
        }
    }

    /// Number of block executions served by compiled WebAssembly 1.0 modules.
    #[inline]
    pub const fn jit_hits(&self) -> u64 {
        self.jit_hits
    }

    /// Number of block executions served by Stage 1 IR fallback.
    #[inline]
    pub const fn ir_hits(&self) -> u64 {
        self.ir_hits
    }

    /// Total WebAssembly 1.0 block modules compiled.
    #[inline]
    pub const fn compilations(&self) -> u64 {
        self.compilations
    }

    /// Access the underlying [`WasmBlockHost`].
    #[inline]
    pub const fn host(&self) -> &H {
        &self.host
    }

    #[inline(always)]
    const fn slot_index(pc: u32) -> usize {
        (((pc >> 2).wrapping_mul(0x9E37_79B9)) >> 16) as usize & (JIT_SLOTS - 1)
    }

    #[inline(always)]
    const fn page_bucket(addr: u32) -> usize {
        (((addr >> PAGE_SHIFT).wrapping_mul(0x9E37_79B9)) >> 16) as usize & (PAGE_GEN_BUCKETS - 1)
    }

    #[inline(always)]
    fn sync_icache_epoch(&mut self, state: &AllegrexState) {
        if state.icache_epoch != self.last_icache_epoch {
            self.last_icache_epoch = state.icache_epoch;
            self.invalidate_all();
        }
    }
}

impl<H: WasmBlockHost> BlockExecutor for WasmJitBackend<H> {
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

        while elapsed < max_cycles {
            // 1. O(1) halted idle skipping.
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

            // 2. Sync any `CACHE` I-cache invalidation.
            self.sync_icache_epoch(state);

            // 3. Complete pending delay slot if previous quantum stopped mid-pair.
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

            // 4. Service pending interrupts before entering block.
            if state.check_pending_interrupt(bus) {
                elapsed = elapsed.saturating_add(1);
                if bus.should_yield() {
                    break;
                }
                continue;
            }

            // 5. Lookup / decode / profile block.
            let start_pc = state.pc & !3;
            let idx = Self::slot_index(start_pc);
            let pbucket = Self::page_bucket(start_pc);
            let pgen = self.page_gens[pbucket];
            let gepoch = self.global_epoch;

            let hit = {
                let slot = &self.slots[idx];
                slot.block.valid
                    && slot.block.start_pc == start_pc
                    && slot.block.global_epoch == gepoch
                    && slot.block.page_gen == pgen
            };

            if !hit {
                let slot = &mut self.slots[idx];
                decode_block_into(bus, &mut slot.block, start_pc, gepoch, pgen);
                slot.exec_count = 0;
                slot.compile_attempted = false;
                slot.compiled = None;
            }

            // Cap per-block cycle budget if a timer IRQ will fire before `max_cycles`.
            let rem = max_cycles - elapsed;
            let budget = match state.cp0.cycles_until_timer_irq() {
                Some(d) => rem.min(d),
                None => rem,
            };

            // Fast-path: unconditional pure spin loop (`b .; nop` / `j .; nop`).
            if self.slots[idx].block.is_idle_loop && budget >= 2 {
                let even_skip = budget & !1;
                bus.idle_cycles(even_skip);
                state.advance_cycles(even_skip);
                elapsed = elapsed.saturating_add(even_skip);
                if bus.should_yield() {
                    break;
                }
                continue;
            }

            // Promote hot eligible block to compiled WebAssembly 1.0 module.
            {
                let slot = &mut self.slots[idx];
                slot.exec_count = slot.exec_count.saturating_add(1);
                if !slot.compile_attempted
                    && slot.block.all_jit_supported
                    && slot.exec_count >= self.hot_threshold
                {
                    slot.compile_attempted = true;
                    if let Some(wasm_bytes) = self.emitter.compile_block(&slot.block) {
                        if let Some(handle) = self.host.compile_module(&wasm_bytes) {
                            slot.compiled = Some(handle);
                            self.compilations = self.compilations.wrapping_add(1);
                        }
                    }
                }
            }

            // Try Stage 2 compiled WebAssembly execution.
            let block_page = self.slots[idx].block.page_addr;
            let jit_res = if let Some(handle) = self.slots[idx].compiled.as_ref() {
                self.host
                    .invoke_block(handle, state, bus, block_page, budget)
            } else {
                None
            };

            if let Some(res) = jit_res {
                self.jit_hits = self.jit_hits.wrapping_add(1);
                elapsed = elapsed.saturating_add(res.cycles);
                if let Some((first_addr, last_addr)) = res.store_span {
                    let p0 = first_addr & PAGE_MASK;
                    let p1 = last_addr & PAGE_MASK;
                    let span_pages = (p1.wrapping_sub(p0)) >> PAGE_SHIFT;
                    if span_pages <= 16 {
                        let mut p = p0;
                        loop {
                            self.invalidate_page(p);
                            if p == p1 {
                                break;
                            }
                            p = p.wrapping_add(1u32 << PAGE_SHIFT);
                        }
                    } else {
                        self.invalidate_all();
                    }
                }
                if bus.should_yield() {
                    break;
                }
                continue;
            }

            // Stage 1 IR fallback (for cold blocks, syscalls, COP0, FPU, VFPU, etc.).
            self.ir_hits = self.ir_hits.wrapping_add(1);
            let ir_idx = self.ir_fallback.lookup_or_decode(bus, start_pc);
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
                self.invalidate_all();
            } else {
                for &p in dirty_pages.iter().take(dirty_len) {
                    self.invalidate_page(p);
                }
            }
            // Keep JIT page generations coherent with any icache event inside IR.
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
        let bucket = Self::page_bucket(page_addr);
        let next = self.page_gens[bucket].wrapping_add(1);
        if next == 0 {
            self.page_gens[bucket] = 1;
            self.invalidate_all();
        } else {
            self.page_gens[bucket] = next;
        }
    }

    #[inline]
    fn invalidate_all(&mut self) {
        self.ir_fallback.invalidate_all();
        let next = self.global_epoch.wrapping_add(1);
        if next == 0 {
            self.global_epoch = 1;
            for slot in self.slots.iter_mut() {
                slot.block.valid = false;
                slot.compiled = None;
                slot.compile_attempted = false;
            }
        } else {
            self.global_epoch = next;
        }
    }
}
