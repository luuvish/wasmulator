// SPDX-License-Identifier: MIT
//! Clean-room WebAssembly 1.0 MVP binary module emitter.
//!
//! Compiles an ISA-agnostic [`JitIrBlock`] and [`JitContextLayout`] into a
//! standalone, deterministic WebAssembly 1.0 binary module (`\0asm\x01\0\0\0`)
//! with the fixed ABI:
//! - Imports:
//!   - `"env"."memory"`: linear memory (`min >= 1` 64 KiB page)
//!   - `"env"."read8"`: `(i32) -> (i32)`
//!   - `"env"."read16"`: `(i32) -> (i32)`
//!   - `"env"."read32"`: `(i32) -> (i32)`
//!   - `"env"."write8"`: `(i32, i32) -> ()`
//!   - `"env"."write16"`: `(i32, i32) -> ()`
//!   - `"env"."write32"`: `(i32, i32) -> ()`
//! - Export:
//!   - `"exec_block"`: `(ctx: i32, max_cycles: i32) -> (cycles: i32)`

use alloc::vec::Vec;

use crate::ir::{
    JitContextLayout, JitIrBlock, JitOp, VReg, MAX_VREGS, STORE_FLAG_BAILED_OUT,
    STORE_FLAG_WROTE_MEMORY,
};
use crate::wasm_fmt::{
    op, push_i32_leb, push_i64_leb, push_section, push_str, push_u32_leb, valtype, WASM_MAGIC,
    WASM_VERSION,
};

/// Upper bound on emitted function body length (4 MiB) to guard against malformed inputs.
const MAX_EMITTED_BODY_BYTES: usize = 4 * 1024 * 1024;

/// Imported and defined function indices in emitted WASM modules.
mod fn_idx {
    pub const READ8: u32 = 0;
    pub const READ16: u32 = 1;
    pub const READ32: u32 = 2;
    pub const WRITE8: u32 = 3;
    pub const WRITE16: u32 = 4;
    pub const WRITE32: u32 = 5;
    pub const EXEC_BLOCK: u32 = 6;
}

/// Local variable indices inside `"exec_block"(ctx: i32, max_cycles: i32) -> i32`.
///
/// - `0`: `ctx` (`i32`)
/// - `1`: `max_cycles` (`i32`)
/// - `2..18`: `v32[0..16]` (`i32`)
/// - `18`: `elapsed` (`i32`)
/// - `19`: `tmp0` (`i32`)
/// - `20`: `tmp1` (`i32`)
/// - `21`: `tmp2` (`i32`)
/// - `22..38`: `v64[0..16]` (`i64`)
mod local_idx {
    use crate::ir::VReg;

    pub const CTX: u32 = 0;
    pub const MAX_CYCLES: u32 = 1;
    pub const V32_BASE: u32 = 2;
    pub const ELAPSED: u32 = 18;
    pub const TMP0: u32 = 19;
    pub const TMP1: u32 = 20;
    pub const TMP2: u32 = 21;
    pub const V64_BASE: u32 = 22;

    #[inline]
    pub const fn v32(reg: VReg) -> u32 {
        V32_BASE + reg.0 as u32
    }

    #[inline]
    pub const fn v64(reg: VReg) -> u32 {
        V64_BASE + reg.0 as u32
    }
}

/// Compilation errors returned by [`WasmJitCompiler::compile`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum JitCompileError {
    /// Context layout has out-of-bounds or overlapping ABI fields.
    InvalidContextLayout,
    /// An IR instruction referenced a virtual register index `>= MAX_VREGS`.
    InvalidVReg(u8),
    /// A context load/store offset exceeded `layout.ctx_size`.
    CtxOffsetOutOfBounds {
        offset: u32,
        width: u32,
        ctx_size: usize,
    },
    /// Emitted module body exceeded the maximum allowed size.
    BlockTooLarge,
}

/// Compiled WebAssembly 1.0 MVP basic block ready for host instantiation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompiledWasmBlock {
    /// Guest start PC of this compiled block.
    pub guest_pc: u32,
    /// 4 KiB SMC invalidation page base address (`guest_pc & PAGE_MASK`).
    pub block_page: u32,
    /// Nominal static cycle count from the source [`JitIrBlock`].
    pub guest_cycles: u32,
    /// Number of guest instructions in the source [`JitIrBlock`].
    pub guest_insns: u32,
    /// Complete, standalone WebAssembly 1.0 binary module bytes.
    pub wasm_bytes: Vec<u8>,
}

/// Stateless WebAssembly 1.0 MVP JIT compiler lowering [`JitIrBlock`] to `.wasm`.
#[derive(Copy, Clone, Debug, Default)]
pub struct WasmJitCompiler;

impl WasmJitCompiler {
    /// Compiles `block` under `layout` into a standalone WebAssembly 1.0 binary module.
    pub fn compile(
        block: &JitIrBlock,
        layout: &JitContextLayout,
    ) -> Result<CompiledWasmBlock, JitCompileError> {
        if !layout.is_valid() {
            return Err(JitCompileError::InvalidContextLayout);
        }
        validate_ir_block(block, layout)?;

        let mut emitter = FunctionEmitter::new(*layout, block.ops.len());
        emitter.emit_block(block);

        if emitter.body.len() > MAX_EMITTED_BODY_BYTES {
            return Err(JitCompileError::BlockTooLarge);
        }

        let wasm_bytes = emitter.finish_module();
        Ok(CompiledWasmBlock {
            guest_pc: block.guest_pc,
            block_page: block.block_page,
            guest_cycles: block.guest_cycles,
            guest_insns: block.guest_insns,
            wasm_bytes,
        })
    }
}

/// Checks a single [`VReg`] index is within `0..MAX_VREGS`.
#[inline]
const fn check_vreg(reg: VReg) -> Result<(), JitCompileError> {
    if reg.0 < MAX_VREGS {
        Ok(())
    } else {
        Err(JitCompileError::InvalidVReg(reg.0))
    }
}

/// Checks a context access `[offset, offset + width)` fits inside `ctx_size`.
#[inline]
const fn check_ctx_access(offset: u32, width: u32, ctx_size: usize) -> Result<(), JitCompileError> {
    let off = offset as usize;
    let w = width as usize;
    match off.checked_add(w) {
        Some(end) if end <= ctx_size => Ok(()),
        _ => Err(JitCompileError::CtxOffsetOutOfBounds {
            offset,
            width,
            ctx_size,
        }),
    }
}

/// Validates all virtual registers and context offsets in `block` before emission.
pub(crate) fn validate_ir_block(
    block: &JitIrBlock,
    layout: &JitContextLayout,
) -> Result<(), JitCompileError> {
    for &ir_op in &block.ops {
        match ir_op {
            JitOp::LoadCtx8U { dst, offset } | JitOp::LoadCtx8S { dst, offset } => {
                check_vreg(dst)?;
                check_ctx_access(offset, 1, layout.ctx_size)?;
            }
            JitOp::LoadCtx16U { dst, offset } | JitOp::LoadCtx16S { dst, offset } => {
                check_vreg(dst)?;
                check_ctx_access(offset, 2, layout.ctx_size)?;
            }
            JitOp::LoadCtx32 { dst, offset } => {
                check_vreg(dst)?;
                check_ctx_access(offset, 4, layout.ctx_size)?;
            }
            JitOp::LoadCtx64 { dst, offset } => {
                check_vreg(dst)?;
                check_ctx_access(offset, 8, layout.ctx_size)?;
            }
            JitOp::StoreCtx8 { offset, src } => {
                check_vreg(src)?;
                check_ctx_access(offset, 1, layout.ctx_size)?;
            }
            JitOp::StoreCtx16 { offset, src } => {
                check_vreg(src)?;
                check_ctx_access(offset, 2, layout.ctx_size)?;
            }
            JitOp::StoreCtx32 { offset, src } => {
                check_vreg(src)?;
                check_ctx_access(offset, 4, layout.ctx_size)?;
            }
            JitOp::StoreCtx64 { offset, src } => {
                check_vreg(src)?;
                check_ctx_access(offset, 8, layout.ctx_size)?;
            }
            JitOp::Const32 { dst, .. } | JitOp::Const64 { dst, .. } => {
                check_vreg(dst)?;
            }
            JitOp::Mov32 { dst, src }
            | JitOp::Mov64 { dst, src }
            | JitOp::Clz32 { dst, src }
            | JitOp::Ctz32 { dst, src }
            | JitOp::Popcnt32 { dst, src }
            | JitOp::SignExt8To32 { dst, src }
            | JitOp::SignExt16To32 { dst, src }
            | JitOp::ExtendU32To64 { dst, src }
            | JitOp::ExtendS32To64 { dst, src }
            | JitOp::Wrap64To32 { dst, src } => {
                check_vreg(dst)?;
                check_vreg(src)?;
            }
            JitOp::Add32 { dst, lhs, rhs }
            | JitOp::Sub32 { dst, lhs, rhs }
            | JitOp::Mul32 { dst, lhs, rhs }
            | JitOp::DivU32 { dst, lhs, rhs }
            | JitOp::DivS32 { dst, lhs, rhs }
            | JitOp::RemU32 { dst, lhs, rhs }
            | JitOp::RemS32 { dst, lhs, rhs }
            | JitOp::And32 { dst, lhs, rhs }
            | JitOp::Or32 { dst, lhs, rhs }
            | JitOp::Xor32 { dst, lhs, rhs }
            | JitOp::Shl32 { dst, lhs, rhs }
            | JitOp::ShrU32 { dst, lhs, rhs }
            | JitOp::ShrS32 { dst, lhs, rhs }
            | JitOp::Rotl32 { dst, lhs, rhs }
            | JitOp::Rotr32 { dst, lhs, rhs }
            | JitOp::Eq32 { dst, lhs, rhs }
            | JitOp::Ne32 { dst, lhs, rhs }
            | JitOp::LtU32 { dst, lhs, rhs }
            | JitOp::LtS32 { dst, lhs, rhs }
            | JitOp::GtU32 { dst, lhs, rhs }
            | JitOp::GtS32 { dst, lhs, rhs }
            | JitOp::LeU32 { dst, lhs, rhs }
            | JitOp::LeS32 { dst, lhs, rhs }
            | JitOp::GeU32 { dst, lhs, rhs }
            | JitOp::GeS32 { dst, lhs, rhs }
            | JitOp::Add64 { dst, lhs, rhs }
            | JitOp::Sub64 { dst, lhs, rhs }
            | JitOp::Mul64 { dst, lhs, rhs }
            | JitOp::DivU64 { dst, lhs, rhs }
            | JitOp::DivS64 { dst, lhs, rhs }
            | JitOp::RemU64 { dst, lhs, rhs }
            | JitOp::RemS64 { dst, lhs, rhs }
            | JitOp::And64 { dst, lhs, rhs }
            | JitOp::Or64 { dst, lhs, rhs }
            | JitOp::Xor64 { dst, lhs, rhs }
            | JitOp::Shl64 { dst, lhs, rhs }
            | JitOp::ShrU64 { dst, lhs, rhs }
            | JitOp::ShrS64 { dst, lhs, rhs }
            | JitOp::Eq64 { dst, lhs, rhs }
            | JitOp::Ne64 { dst, lhs, rhs }
            | JitOp::LtU64 { dst, lhs, rhs }
            | JitOp::LtS64 { dst, lhs, rhs } => {
                check_vreg(dst)?;
                check_vreg(lhs)?;
                check_vreg(rhs)?;
            }
            JitOp::Select32 {
                dst,
                cond,
                if_true,
                if_false,
            } => {
                check_vreg(dst)?;
                check_vreg(cond)?;
                check_vreg(if_true)?;
                check_vreg(if_false)?;
            }
            JitOp::GuestRead8 { dst, addr }
            | JitOp::GuestRead16 { dst, addr }
            | JitOp::GuestRead32 { dst, addr } => {
                check_vreg(dst)?;
                check_vreg(addr)?;
            }
            JitOp::GuestWrite8 { addr, val }
            | JitOp::GuestWrite16 { addr, val }
            | JitOp::GuestWrite32 { addr, val } => {
                check_vreg(addr)?;
                check_vreg(val)?;
            }
            JitOp::ExitIfZero { cond, .. } | JitOp::ExitIfNonZero { cond, .. } => {
                check_vreg(cond)?;
            }
            JitOp::ExitIndirect { target } => {
                check_vreg(target)?;
            }
            JitOp::AddCycles(_) | JitOp::Exit { .. } | JitOp::Bailout { .. } => {}
        }
    }
    Ok(())
}

/// Computes the largest natural log2 alignment `<= max_align` that divides `offset`.
#[inline]
const fn natural_align(offset: u32, max_align: u32) -> u32 {
    if max_align >= 3 && (offset & 7) == 0 {
        3
    } else if max_align >= 2 && (offset & 3) == 0 {
        2
    } else if max_align >= 1 && (offset & 1) == 0 {
        1
    } else {
        0
    }
}

struct FunctionEmitter {
    layout: JitContextLayout,
    body: Vec<u8>,
}

impl FunctionEmitter {
    fn new(layout: JitContextLayout, op_count: usize) -> Self {
        Self {
            layout,
            body: Vec::with_capacity(op_count.saturating_mul(16).saturating_add(64)),
        }
    }

    fn emit_block(&mut self, block: &JitIrBlock) {
        // Local declarations:
        //   Group 1: 20 x i32 (`v32[0..16]`, `elapsed`, `tmp0`, `tmp1`, `tmp2`)
        //   Group 2: 16 x i64 (`v64[0..16]`)
        push_u32_leb(&mut self.body, 2);
        push_u32_leb(&mut self.body, 20);
        self.body.push(valtype::I32);
        push_u32_leb(&mut self.body, 16);
        self.body.push(valtype::I64);

        // Outer structured `block $exit` (empty result type 0x40).
        self.body.push(op::BLOCK);
        self.body.push(valtype::EMPTY);

        // Honor zero cycle budget immediately on entry without executing side effects.
        self.local_get(local_idx::MAX_CYCLES);
        self.body.push(op::I32_EQZ);
        self.br_if(0);

        for &ir_op in &block.ops {
            let terminated = self.emit_op(ir_op);
            if terminated {
                break;
            }
        }

        // End outer `block $exit`, then return `$elapsed`.
        self.body.push(op::END);
        self.local_get(local_idx::ELAPSED);
        self.body.push(op::END);
    }

    fn emit_op(&mut self, ir_op: JitOp) -> bool {
        match ir_op {
            // ---- Context Loads ----
            JitOp::LoadCtx8U { dst, offset } => {
                self.emit_ctx_load(op::I32_LOAD8_U, 0, offset);
                self.local_set(local_idx::v32(dst));
            }
            JitOp::LoadCtx8S { dst, offset } => {
                self.emit_ctx_load(op::I32_LOAD8_S, 0, offset);
                self.local_set(local_idx::v32(dst));
            }
            JitOp::LoadCtx16U { dst, offset } => {
                self.emit_ctx_load(op::I32_LOAD16_U, natural_align(offset, 1), offset);
                self.local_set(local_idx::v32(dst));
            }
            JitOp::LoadCtx16S { dst, offset } => {
                self.emit_ctx_load(op::I32_LOAD16_S, natural_align(offset, 1), offset);
                self.local_set(local_idx::v32(dst));
            }
            JitOp::LoadCtx32 { dst, offset } => {
                self.emit_ctx_load(op::I32_LOAD, natural_align(offset, 2), offset);
                self.local_set(local_idx::v32(dst));
            }
            JitOp::LoadCtx64 { dst, offset } => {
                self.emit_ctx_load(op::I64_LOAD, natural_align(offset, 3), offset);
                self.local_set(local_idx::v64(dst));
            }

            // ---- Context Stores ----
            JitOp::StoreCtx8 { offset, src } => {
                self.local_get(local_idx::CTX);
                self.local_get(local_idx::v32(src));
                self.mem_op(op::I32_STORE8, 0, offset);
            }
            JitOp::StoreCtx16 { offset, src } => {
                self.local_get(local_idx::CTX);
                self.local_get(local_idx::v32(src));
                self.mem_op(op::I32_STORE16, natural_align(offset, 1), offset);
            }
            JitOp::StoreCtx32 { offset, src } => {
                self.local_get(local_idx::CTX);
                self.local_get(local_idx::v32(src));
                self.mem_op(op::I32_STORE, natural_align(offset, 2), offset);
            }
            JitOp::StoreCtx64 { offset, src } => {
                self.local_get(local_idx::CTX);
                self.local_get(local_idx::v64(src));
                self.mem_op(op::I64_STORE, natural_align(offset, 3), offset);
            }

            // ---- Constants & Moves ----
            JitOp::Const32 { dst, value } => {
                self.i32_const(value);
                self.local_set(local_idx::v32(dst));
            }
            JitOp::Const64 { dst, value } => {
                self.i64_const(value);
                self.local_set(local_idx::v64(dst));
            }
            JitOp::Mov32 { dst, src } => {
                if dst != src {
                    self.local_get(local_idx::v32(src));
                    self.local_set(local_idx::v32(dst));
                }
            }
            JitOp::Mov64 { dst, src } => {
                if dst != src {
                    self.local_get(local_idx::v64(src));
                    self.local_set(local_idx::v64(dst));
                }
            }

            // ---- 32-bit Binary ALU / Bit / Compare ----
            JitOp::Add32 { dst, lhs, rhs } => self.emit_bin32(dst, lhs, rhs, op::I32_ADD),
            JitOp::Sub32 { dst, lhs, rhs } => self.emit_bin32(dst, lhs, rhs, op::I32_SUB),
            JitOp::Mul32 { dst, lhs, rhs } => self.emit_bin32(dst, lhs, rhs, op::I32_MUL),
            JitOp::And32 { dst, lhs, rhs } => self.emit_bin32(dst, lhs, rhs, op::I32_AND),
            JitOp::Or32 { dst, lhs, rhs } => self.emit_bin32(dst, lhs, rhs, op::I32_OR),
            JitOp::Xor32 { dst, lhs, rhs } => self.emit_bin32(dst, lhs, rhs, op::I32_XOR),
            JitOp::Shl32 { dst, lhs, rhs } => self.emit_bin32(dst, lhs, rhs, op::I32_SHL),
            JitOp::ShrU32 { dst, lhs, rhs } => self.emit_bin32(dst, lhs, rhs, op::I32_SHR_U),
            JitOp::ShrS32 { dst, lhs, rhs } => self.emit_bin32(dst, lhs, rhs, op::I32_SHR_S),
            JitOp::Rotl32 { dst, lhs, rhs } => self.emit_bin32(dst, lhs, rhs, op::I32_ROTL),
            JitOp::Rotr32 { dst, lhs, rhs } => self.emit_bin32(dst, lhs, rhs, op::I32_ROTR),
            JitOp::Eq32 { dst, lhs, rhs } => self.emit_bin32(dst, lhs, rhs, op::I32_EQ),
            JitOp::Ne32 { dst, lhs, rhs } => self.emit_bin32(dst, lhs, rhs, op::I32_NE),
            JitOp::LtU32 { dst, lhs, rhs } => self.emit_bin32(dst, lhs, rhs, op::I32_LT_U),
            JitOp::LtS32 { dst, lhs, rhs } => self.emit_bin32(dst, lhs, rhs, op::I32_LT_S),
            JitOp::GtU32 { dst, lhs, rhs } => self.emit_bin32(dst, lhs, rhs, op::I32_GT_U),
            JitOp::GtS32 { dst, lhs, rhs } => self.emit_bin32(dst, lhs, rhs, op::I32_GT_S),
            JitOp::LeU32 { dst, lhs, rhs } => self.emit_bin32(dst, lhs, rhs, op::I32_LE_U),
            JitOp::LeS32 { dst, lhs, rhs } => self.emit_bin32(dst, lhs, rhs, op::I32_LE_S),
            JitOp::GeU32 { dst, lhs, rhs } => self.emit_bin32(dst, lhs, rhs, op::I32_GE_U),
            JitOp::GeS32 { dst, lhs, rhs } => self.emit_bin32(dst, lhs, rhs, op::I32_GE_S),

            // ---- 32-bit Non-Trapping Division & Remainder ----
            JitOp::DivU32 { dst, lhs, rhs } => {
                self.emit_div_rem_u32(dst, lhs, rhs, op::I32_DIV_U);
            }
            JitOp::RemU32 { dst, lhs, rhs } => {
                self.emit_div_rem_u32(dst, lhs, rhs, op::I32_REM_U);
            }
            JitOp::DivS32 { dst, lhs, rhs } => {
                self.emit_div_s32(dst, lhs, rhs);
            }
            JitOp::RemS32 { dst, lhs, rhs } => {
                self.emit_div_rem_u32(dst, lhs, rhs, op::I32_REM_S);
            }

            // ---- 32-bit Unary & Select ----
            JitOp::Clz32 { dst, src } => {
                self.local_get(local_idx::v32(src));
                self.body.push(op::I32_CLZ);
                self.local_set(local_idx::v32(dst));
            }
            JitOp::Ctz32 { dst, src } => {
                self.local_get(local_idx::v32(src));
                self.body.push(op::I32_CTZ);
                self.local_set(local_idx::v32(dst));
            }
            JitOp::Popcnt32 { dst, src } => {
                self.local_get(local_idx::v32(src));
                self.body.push(op::I32_POPCNT);
                self.local_set(local_idx::v32(dst));
            }
            JitOp::Select32 {
                dst,
                cond,
                if_true,
                if_false,
            } => {
                self.local_get(local_idx::v32(if_true));
                self.local_get(local_idx::v32(if_false));
                self.local_get(local_idx::v32(cond));
                self.body.push(op::SELECT);
                self.local_set(local_idx::v32(dst));
            }
            JitOp::SignExt8To32 { dst, src } => {
                self.local_get(local_idx::v32(src));
                self.i32_const(24);
                self.body.push(op::I32_SHL);
                self.i32_const(24);
                self.body.push(op::I32_SHR_S);
                self.local_set(local_idx::v32(dst));
            }
            JitOp::SignExt16To32 { dst, src } => {
                self.local_get(local_idx::v32(src));
                self.i32_const(16);
                self.body.push(op::I32_SHL);
                self.i32_const(16);
                self.body.push(op::I32_SHR_S);
                self.local_set(local_idx::v32(dst));
            }

            // ---- 64-bit Binary ALU / Bit ----
            JitOp::Add64 { dst, lhs, rhs } => self.emit_bin64(dst, lhs, rhs, op::I64_ADD),
            JitOp::Sub64 { dst, lhs, rhs } => self.emit_bin64(dst, lhs, rhs, op::I64_SUB),
            JitOp::Mul64 { dst, lhs, rhs } => self.emit_bin64(dst, lhs, rhs, op::I64_MUL),
            JitOp::And64 { dst, lhs, rhs } => self.emit_bin64(dst, lhs, rhs, op::I64_AND),
            JitOp::Or64 { dst, lhs, rhs } => self.emit_bin64(dst, lhs, rhs, op::I64_OR),
            JitOp::Xor64 { dst, lhs, rhs } => self.emit_bin64(dst, lhs, rhs, op::I64_XOR),
            JitOp::Shl64 { dst, lhs, rhs } => self.emit_bin64(dst, lhs, rhs, op::I64_SHL),
            JitOp::ShrU64 { dst, lhs, rhs } => self.emit_bin64(dst, lhs, rhs, op::I64_SHR_U),
            JitOp::ShrS64 { dst, lhs, rhs } => self.emit_bin64(dst, lhs, rhs, op::I64_SHR_S),

            // ---- 64-bit Non-Trapping Division & Remainder ----
            JitOp::DivU64 { dst, lhs, rhs } => {
                self.emit_div_rem_u64(dst, lhs, rhs, op::I64_DIV_U);
            }
            JitOp::RemU64 { dst, lhs, rhs } => {
                self.emit_div_rem_u64(dst, lhs, rhs, op::I64_REM_U);
            }
            JitOp::DivS64 { dst, lhs, rhs } => {
                self.emit_div_s64(dst, lhs, rhs);
            }
            JitOp::RemS64 { dst, lhs, rhs } => {
                self.emit_div_rem_u64(dst, lhs, rhs, op::I64_REM_S);
            }

            // ---- 32 <-> 64 Conversions & 64-bit Compares ----
            JitOp::ExtendU32To64 { dst, src } => {
                self.local_get(local_idx::v32(src));
                self.body.push(op::I64_EXTEND_I32_U);
                self.local_set(local_idx::v64(dst));
            }
            JitOp::ExtendS32To64 { dst, src } => {
                self.local_get(local_idx::v32(src));
                self.body.push(op::I64_EXTEND_I32_S);
                self.local_set(local_idx::v64(dst));
            }
            JitOp::Wrap64To32 { dst, src } => {
                self.local_get(local_idx::v64(src));
                self.body.push(op::I32_WRAP_I64);
                self.local_set(local_idx::v32(dst));
            }
            JitOp::Eq64 { dst, lhs, rhs } => self.emit_cmp64(dst, lhs, rhs, op::I64_EQ),
            JitOp::Ne64 { dst, lhs, rhs } => self.emit_cmp64(dst, lhs, rhs, op::I64_NE),
            JitOp::LtU64 { dst, lhs, rhs } => self.emit_cmp64(dst, lhs, rhs, op::I64_LT_U),
            JitOp::LtS64 { dst, lhs, rhs } => self.emit_cmp64(dst, lhs, rhs, op::I64_LT_S),

            // ---- Guest Memory Ops ----
            JitOp::GuestRead8 { dst, addr } => {
                self.local_get(local_idx::v32(addr));
                self.call(fn_idx::READ8);
                self.local_set(local_idx::v32(dst));
            }
            JitOp::GuestRead16 { dst, addr } => {
                self.local_get(local_idx::v32(addr));
                self.call(fn_idx::READ16);
                self.local_set(local_idx::v32(dst));
            }
            JitOp::GuestRead32 { dst, addr } => {
                self.local_get(local_idx::v32(addr));
                self.call(fn_idx::READ32);
                self.local_set(local_idx::v32(dst));
            }
            JitOp::GuestWrite8 { addr, val } => {
                self.emit_guest_write(addr, val, fn_idx::WRITE8, 1);
            }
            JitOp::GuestWrite16 { addr, val } => {
                self.emit_guest_write(addr, val, fn_idx::WRITE16, 2);
            }
            JitOp::GuestWrite32 { addr, val } => {
                self.emit_guest_write(addr, val, fn_idx::WRITE32, 4);
            }

            // ---- Control Flow & Cycle Accounting ----
            JitOp::AddCycles(cycles) => {
                if cycles != 0 {
                    self.local_get(local_idx::ELAPSED);
                    self.i32_const(cycles);
                    self.body.push(op::I32_ADD);
                    self.local_set(local_idx::ELAPSED);
                }
            }
            JitOp::ExitIfZero { cond, next_pc } => {
                self.local_get(local_idx::v32(cond));
                self.body.push(op::I32_EQZ);
                self.body.push(op::IF);
                self.body.push(valtype::EMPTY);
                self.emit_ctx_store_u32_const(self.layout.pc_off, next_pc);
                self.br(1);
                self.body.push(op::END);
            }
            JitOp::ExitIfNonZero { cond, next_pc } => {
                self.local_get(local_idx::v32(cond));
                self.body.push(op::IF);
                self.body.push(valtype::EMPTY);
                self.emit_ctx_store_u32_const(self.layout.pc_off, next_pc);
                self.br(1);
                self.body.push(op::END);
            }
            JitOp::Exit { next_pc } => {
                self.emit_ctx_store_u32_const(self.layout.pc_off, next_pc);
                self.br(0);
                return true;
            }
            JitOp::ExitIndirect { target } => {
                self.local_get(local_idx::CTX);
                self.local_get(local_idx::v32(target));
                self.mem_op(
                    op::I32_STORE,
                    natural_align(self.layout.pc_off, 2),
                    self.layout.pc_off,
                );
                self.br(0);
                return true;
            }
            JitOp::Bailout { pc, reason } => {
                self.emit_ctx_store_u32_const(self.layout.pc_off, pc);
                // Preserve STORE_FLAG_WROTE_MEMORY while setting STORE_FLAG_BAILED_OUT.
                self.local_get(local_idx::CTX);
                self.emit_ctx_load(
                    op::I32_LOAD,
                    natural_align(self.layout.store_flag_off, 2),
                    self.layout.store_flag_off,
                );
                self.i32_const(STORE_FLAG_BAILED_OUT);
                self.body.push(op::I32_OR);
                self.mem_op(
                    op::I32_STORE,
                    natural_align(self.layout.store_flag_off, 2),
                    self.layout.store_flag_off,
                );
                // Communicate 32-bit bailout reason through block_page_off before returning.
                self.emit_ctx_store_u32_const(self.layout.block_page_off, reason);
                self.local_get(local_idx::ELAPSED);
                self.body.push(op::RETURN);
                return true;
            }
        }
        false
    }

    fn emit_bin32(&mut self, dst: VReg, lhs: VReg, rhs: VReg, opc: u8) {
        self.local_get(local_idx::v32(lhs));
        self.local_get(local_idx::v32(rhs));
        self.body.push(opc);
        self.local_set(local_idx::v32(dst));
    }

    fn emit_bin64(&mut self, dst: VReg, lhs: VReg, rhs: VReg, opc: u8) {
        self.local_get(local_idx::v64(lhs));
        self.local_get(local_idx::v64(rhs));
        self.body.push(opc);
        self.local_set(local_idx::v64(dst));
    }

    fn emit_cmp64(&mut self, dst: VReg, lhs: VReg, rhs: VReg, opc: u8) {
        self.local_get(local_idx::v64(lhs));
        self.local_get(local_idx::v64(rhs));
        self.body.push(opc);
        self.local_set(local_idx::v32(dst));
    }

    fn emit_div_rem_u32(&mut self, dst: VReg, lhs: VReg, rhs: VReg, opc: u8) {
        self.local_get(local_idx::v32(rhs));
        self.body.push(op::I32_EQZ);
        self.body.push(op::IF);
        self.body.push(valtype::I32);
        self.i32_const(0);
        self.body.push(op::ELSE);
        self.local_get(local_idx::v32(lhs));
        self.local_get(local_idx::v32(rhs));
        self.body.push(opc);
        self.body.push(op::END);
        self.local_set(local_idx::v32(dst));
    }

    fn emit_div_s32(&mut self, dst: VReg, lhs: VReg, rhs: VReg) {
        self.local_get(local_idx::v32(rhs));
        self.body.push(op::I32_EQZ);
        self.body.push(op::IF);
        self.body.push(valtype::I32);
        self.i32_const(0);
        self.body.push(op::ELSE);
        self.local_get(local_idx::v32(lhs));
        self.i32_const(i32::MIN as u32);
        self.body.push(op::I32_EQ);
        self.local_get(local_idx::v32(rhs));
        self.i32_const(u32::MAX);
        self.body.push(op::I32_EQ);
        self.body.push(op::I32_AND);
        self.body.push(op::IF);
        self.body.push(valtype::I32);
        self.i32_const(i32::MIN as u32);
        self.body.push(op::ELSE);
        self.local_get(local_idx::v32(lhs));
        self.local_get(local_idx::v32(rhs));
        self.body.push(op::I32_DIV_S);
        self.body.push(op::END);
        self.body.push(op::END);
        self.local_set(local_idx::v32(dst));
    }

    fn emit_div_rem_u64(&mut self, dst: VReg, lhs: VReg, rhs: VReg, opc: u8) {
        self.local_get(local_idx::v64(rhs));
        self.body.push(op::I64_EQZ);
        self.body.push(op::IF);
        self.body.push(valtype::I64);
        self.i64_const(0);
        self.body.push(op::ELSE);
        self.local_get(local_idx::v64(lhs));
        self.local_get(local_idx::v64(rhs));
        self.body.push(opc);
        self.body.push(op::END);
        self.local_set(local_idx::v64(dst));
    }

    fn emit_div_s64(&mut self, dst: VReg, lhs: VReg, rhs: VReg) {
        self.local_get(local_idx::v64(rhs));
        self.body.push(op::I64_EQZ);
        self.body.push(op::IF);
        self.body.push(valtype::I64);
        self.i64_const(0);
        self.body.push(op::ELSE);
        self.local_get(local_idx::v64(lhs));
        self.i64_const(i64::MIN as u64);
        self.body.push(op::I64_EQ);
        self.local_get(local_idx::v64(rhs));
        self.i64_const(u64::MAX);
        self.body.push(op::I64_EQ);
        self.body.push(op::I32_AND);
        self.body.push(op::IF);
        self.body.push(valtype::I64);
        self.i64_const(i64::MIN as u64);
        self.body.push(op::ELSE);
        self.local_get(local_idx::v64(lhs));
        self.local_get(local_idx::v64(rhs));
        self.body.push(op::I64_DIV_S);
        self.body.push(op::END);
        self.body.push(op::END);
        self.local_set(local_idx::v64(dst));
    }

    fn emit_guest_write(&mut self, addr: VReg, val: VReg, write_fn: u32, width: u32) {
        // Call `env.write{8,16,32}(addr, val)`, saving `addr` in `$tmp0`.
        self.local_get(local_idx::v32(addr));
        self.local_tee(local_idx::TMP0);
        self.local_get(local_idx::v32(val));
        self.call(write_fn);

        // Compute inclusive `end_addr = addr.saturating_add(width - 1)` in `$tmp1`.
        let end_local = if width > 1 {
            self.local_get(local_idx::TMP0);
            self.i32_const(width - 1);
            self.body.push(op::I32_ADD);
            self.local_tee(local_idx::TMP1);
            self.i32_const(u32::MAX);
            self.local_get(local_idx::TMP1);
            self.local_get(local_idx::TMP0);
            self.body.push(op::I32_GE_U);
            self.body.push(op::SELECT);
            self.local_set(local_idx::TMP1);
            local_idx::TMP1
        } else {
            local_idx::TMP0
        };

        let flag_off = self.layout.store_flag_off;
        let min_off = self.layout.store_min_off;
        let max_off = self.layout.store_max_off;
        let flag_align = natural_align(flag_off, 2);
        let min_align = natural_align(min_off, 2);
        let max_align = natural_align(max_off, 2);

        // If `(store_flag & STORE_FLAG_WROTE_MEMORY) == 0`, initialize flag/min/max;
        // otherwise expand `[store_min, store_max]` using unsigned min/max.
        self.emit_ctx_load(op::I32_LOAD, flag_align, flag_off);
        self.i32_const(STORE_FLAG_WROTE_MEMORY);
        self.body.push(op::I32_AND);
        self.body.push(op::I32_EQZ);
        self.body.push(op::IF);
        self.body.push(valtype::EMPTY);

        // store_flag |= STORE_FLAG_WROTE_MEMORY
        self.local_get(local_idx::CTX);
        self.emit_ctx_load(op::I32_LOAD, flag_align, flag_off);
        self.i32_const(STORE_FLAG_WROTE_MEMORY);
        self.body.push(op::I32_OR);
        self.mem_op(op::I32_STORE, flag_align, flag_off);

        // store_min = $tmp0
        self.local_get(local_idx::CTX);
        self.local_get(local_idx::TMP0);
        self.mem_op(op::I32_STORE, min_align, min_off);

        // store_max = $end_local
        self.local_get(local_idx::CTX);
        self.local_get(end_local);
        self.mem_op(op::I32_STORE, max_align, max_off);

        self.body.push(op::ELSE);

        // store_min = min_u($tmp0, store_min)
        self.local_get(local_idx::CTX);
        self.local_get(local_idx::TMP0);
        self.emit_ctx_load(op::I32_LOAD, min_align, min_off);
        self.local_tee(local_idx::TMP2);
        self.local_get(local_idx::TMP0);
        self.local_get(local_idx::TMP2);
        self.body.push(op::I32_LT_U);
        self.body.push(op::SELECT);
        self.mem_op(op::I32_STORE, min_align, min_off);

        // store_max = max_u($end_local, store_max)
        self.local_get(local_idx::CTX);
        self.local_get(end_local);
        self.emit_ctx_load(op::I32_LOAD, max_align, max_off);
        self.local_tee(local_idx::TMP2);
        self.local_get(end_local);
        self.local_get(local_idx::TMP2);
        self.body.push(op::I32_GT_U);
        self.body.push(op::SELECT);
        self.mem_op(op::I32_STORE, max_align, max_off);

        self.body.push(op::END);
    }

    /// Assembles the complete WebAssembly 1.0 binary module wrapping `self.body`.
    fn finish_module(&self) -> Vec<u8> {
        let mut wasm = Vec::with_capacity(self.body.len() + 208);
        wasm.extend_from_slice(&WASM_MAGIC);
        wasm.extend_from_slice(&WASM_VERSION);

        // Section 1: Type section
        //   Type 0: (i32) -> (i32)       [read8/16/32]
        //   Type 1: (i32, i32) -> ()     [write8/16/32]
        //   Type 2: (i32, i32) -> (i32)  [exec_block]
        let mut sec_type = Vec::with_capacity(24);
        push_u32_leb(&mut sec_type, 3);
        sec_type.extend_from_slice(&[0x60, 1, valtype::I32, 1, valtype::I32]);
        sec_type.extend_from_slice(&[0x60, 2, valtype::I32, valtype::I32, 0]);
        sec_type.extend_from_slice(&[0x60, 2, valtype::I32, valtype::I32, 1, valtype::I32]);
        push_section(&mut wasm, 1, &sec_type);

        // Section 2: Import section (1 memory + 6 bus functions)
        let mut sec_import = Vec::with_capacity(112);
        push_u32_leb(&mut sec_import, 7);

        let min_pages = self.layout.ctx_size.max(1).div_ceil(65_536) as u32;
        push_str(&mut sec_import, "env");
        push_str(&mut sec_import, "memory");
        sec_import.push(0x02); // memory import
        sec_import.push(0x00); // limits: min only
        push_u32_leb(&mut sec_import, min_pages);

        let fn_imports: [(&str, u32); 6] = [
            ("read8", 0),
            ("read16", 0),
            ("read32", 0),
            ("write8", 1),
            ("write16", 1),
            ("write32", 1),
        ];
        for (name, ty_idx) in fn_imports {
            push_str(&mut sec_import, "env");
            push_str(&mut sec_import, name);
            sec_import.push(0x00); // func import
            push_u32_leb(&mut sec_import, ty_idx);
        }
        push_section(&mut wasm, 2, &sec_import);

        // Section 3: Function section (1 defined function using Type 2)
        let sec_func = [1u8, 2u8];
        push_section(&mut wasm, 3, &sec_func);

        // Section 7: Export section (`"exec_block"` -> func 6)
        let mut sec_export = Vec::with_capacity(24);
        push_u32_leb(&mut sec_export, 1);
        push_str(&mut sec_export, "exec_block");
        sec_export.push(0x00); // func export
        push_u32_leb(&mut sec_export, fn_idx::EXEC_BLOCK);
        push_section(&mut wasm, 7, &sec_export);

        // Section 10: Code section (1 body)
        let mut sec_code = Vec::with_capacity(self.body.len() + 8);
        push_u32_leb(&mut sec_code, 1);
        push_u32_leb(&mut sec_code, self.body.len() as u32);
        sec_code.extend_from_slice(&self.body);
        push_section(&mut wasm, 10, &sec_code);

        wasm
    }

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
    fn i64_const(&mut self, val: u64) {
        self.body.push(op::I64_CONST);
        push_i64_leb(&mut self.body, val as i64);
    }

    #[inline]
    fn br(&mut self, depth: u32) {
        self.body.push(op::BR);
        push_u32_leb(&mut self.body, depth);
    }

    #[inline]
    fn br_if(&mut self, depth: u32) {
        self.body.push(op::BR_IF);
        push_u32_leb(&mut self.body, depth);
    }

    #[inline]
    fn call(&mut self, idx: u32) {
        self.body.push(op::CALL);
        push_u32_leb(&mut self.body, idx);
    }

    #[inline]
    fn mem_op(&mut self, opc: u8, align: u32, offset: u32) {
        self.body.push(opc);
        push_u32_leb(&mut self.body, align);
        push_u32_leb(&mut self.body, offset);
    }

    #[inline]
    fn emit_ctx_load(&mut self, opc: u8, align: u32, offset: u32) {
        self.local_get(local_idx::CTX);
        self.mem_op(opc, align, offset);
    }

    #[inline]
    fn emit_ctx_store_u32_const(&mut self, offset: u32, value: u32) {
        self.local_get(local_idx::CTX);
        self.i32_const(value);
        self.mem_op(op::I32_STORE, natural_align(offset, 2), offset);
    }
}
