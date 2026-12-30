// SPDX-License-Identifier: MIT
//! Pure-Rust Cranelift IR lowerer and native machine-code compiler for shared
//! [`wasmulator_runtime_jit::JitIrBlock`] basic blocks.

use core::ffi::c_void;
use core::fmt;
use std::sync::Arc;

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{
    types, AbiParam, BlockArg, Endianness, InstBuilder, MachMemFlags, SigRef, Signature, Value,
};
use cranelift_codegen::isa::OwnedTargetIsa;
use cranelift_codegen::settings::{self, Configurable};
use cranelift_codegen::Context as CodegenContext;
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::Module;
use target_lexicon::{Architecture, Triple};
use wasmulator_runtime_jit::{
    JitContextLayout, JitExecOutcome, JitIrBlock, JitMemoryBus, JitOp, VReg, MAX_VREGS,
    STORE_FLAG_BAILED_OUT, STORE_FLAG_WROTE_MEMORY,
};

use crate::bus::{NativeBlockFn, NativeBusVtable};
use crate::error::NativeJitError;

/// Upper bound on IR instructions in a single block to guard against pathological inputs.
pub const MAX_IR_OPS: usize = 65_536;

/// RAII wrapper around a finalized [`JITModule`] that releases executable memory
/// automatically on drop.
pub(crate) struct LiveJitModule {
    module: Option<JITModule>,
}

impl LiveJitModule {
    pub(crate) fn new(isa: OwnedTargetIsa) -> Self {
        let builder = JITBuilder::with_isa(isa, cranelift_module::default_libcall_names());
        Self {
            module: Some(JITModule::new(builder)),
        }
    }

    #[inline]
    pub(crate) fn module_mut(&mut self) -> &mut JITModule {
        self.module
            .as_mut()
            .expect("LiveJitModule is live until Drop")
    }
}

impl Drop for LiveJitModule {
    fn drop(&mut self) {
        if let Some(module) = self.module.take() {
            // SAFETY: Every `CompiledNativeBlock` and arena cache entry pointing into this
            // `JITModule` is owned by the same lifetime guard (`Arc<ImmutableJitModule>` or
            // `NativeBlockCodeCache` slots cleared prior to drop/reset), so no live function
            // pointer or active call remains when `free_memory` executes.
            unsafe {
                module.free_memory();
            }
        }
    }
}

/// Immutable finalized [`JITModule`] backing a standalone [`CompiledNativeBlock`].
///
/// Once wrapped in [`ImmutableJitModule`], the inner `JITModule` is never mutated
/// again (no further `define_function` or `finalize_definitions` calls can occur),
/// so concurrent execution of its finalized RX machine code is sound.
struct ImmutableJitModule {
    _live: LiveJitModule,
}

// SAFETY: `ImmutableJitModule` holds a finalized, never-again-mutated `JITModule` whose
// executable code pages are read-only/execute-only until the final `Arc` reference drops.
// `JITModule` is already `Send`, and immutable RX code may be called concurrently from
// multiple threads safely.
unsafe impl Send for ImmutableJitModule {}
// SAFETY: See above; no `&mut` access to the inner `JITModule` is ever exposed.
unsafe impl Sync for ImmutableJitModule {}

/// Lightweight non-owning entry pointing into a [`NativeBlockCodeCache`] arena's
/// [`LiveJitModule`].
#[derive(Copy, Clone)]
pub(crate) struct ArenaCompiledEntry {
    pub(crate) code_ptr: NativeBlockFn,
    pub(crate) guest_pc: u32,
    pub(crate) block_page: u32,
    pub(crate) guest_cycles: u32,
    pub(crate) guest_insns: u32,
    pub(crate) code_size_bytes: usize,
    pub(crate) layout: JitContextLayout,
}

/// Standalone compiled native Cranelift basic block with reference-counted
/// executable memory ownership.
///
/// Safe to clone and drop in any order relative to the [`CraneliftJitCompiler`]
/// that produced it: executable code pages remain mapped until the last clone
/// of this [`CompiledNativeBlock`] is dropped.
#[derive(Clone)]
pub struct CompiledNativeBlock {
    _backing: Arc<ImmutableJitModule>,
    code_ptr: NativeBlockFn,
    guest_pc: u32,
    block_page: u32,
    guest_cycles: u32,
    guest_insns: u32,
    code_size_bytes: usize,
    layout: JitContextLayout,
}

// SAFETY: `CompiledNativeBlock` holds an immutable `Arc<ImmutableJitModule>` and a plain
// function pointer into that module's finalized read-only/executable pages.
unsafe impl Send for CompiledNativeBlock {}
// SAFETY: Executing the pure C-ABI function with caller-supplied `&mut [u8]` and `&mut B`
// mutates no shared state in the code pages themselves.
unsafe impl Sync for CompiledNativeBlock {}

impl fmt::Debug for CompiledNativeBlock {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CompiledNativeBlock")
            .field("guest_pc", &format_args!("0x{:08X}", self.guest_pc))
            .field("block_page", &format_args!("0x{:08X}", self.block_page))
            .field("guest_cycles", &self.guest_cycles)
            .field("guest_insns", &self.guest_insns)
            .field("code_size_bytes", &self.code_size_bytes)
            .field("layout", &self.layout)
            .finish()
    }
}

impl CompiledNativeBlock {
    /// Guest start PC of this compiled block.
    #[inline]
    #[must_use]
    pub const fn guest_pc(&self) -> u32 {
        self.guest_pc
    }

    /// 4 KiB SMC invalidation page base address (`guest_pc & PAGE_MASK`).
    #[inline]
    #[must_use]
    pub const fn block_page(&self) -> u32 {
        self.block_page
    }

    /// Nominal static cycle count from the source [`JitIrBlock`].
    #[inline]
    #[must_use]
    pub const fn guest_cycles(&self) -> u32 {
        self.guest_cycles
    }

    /// Number of guest instructions from the source [`JitIrBlock`].
    #[inline]
    #[must_use]
    pub const fn guest_insns(&self) -> u32 {
        self.guest_insns
    }

    /// Native machine code size emitted by Cranelift in bytes.
    #[inline]
    #[must_use]
    pub const fn code_size_bytes(&self) -> usize {
        self.code_size_bytes
    }

    /// Context ABI layout validated and baked into this compiled block.
    #[inline]
    #[must_use]
    pub const fn layout(&self) -> JitContextLayout {
        self.layout
    }

    /// Safely executes this compiled native block against guest context `ctx` and
    /// memory bus `bus`.
    ///
    /// Preserves 100% bit-exact ABI parity with [`wasmulator_runtime_jit::IrReferenceRunner`],
    /// including `max_cycles == 0` early exit, `store_flag`/`store_min`/`store_max`
    /// tracking, and `Bailout` reason propagation.
    pub fn execute<B: JitMemoryBus>(
        &self,
        ctx: &mut [u8],
        layout: &JitContextLayout,
        bus: &mut B,
        max_cycles: u32,
    ) -> Result<JitExecOutcome, NativeJitError> {
        execute_checked(
            self.code_ptr,
            self.block_page,
            &self.layout,
            ctx,
            layout,
            bus,
            max_cycles,
        )
    }
}

/// Validates inputs, initializes ABI scratch fields in `ctx`, invokes `code_ptr`,
/// and unpacks [`JitExecOutcome`].
#[inline]
pub(crate) fn execute_checked<B: JitMemoryBus>(
    code_ptr: NativeBlockFn,
    block_page: u32,
    compiled_layout: &JitContextLayout,
    ctx: &mut [u8],
    layout: &JitContextLayout,
    bus: &mut B,
    max_cycles: u32,
) -> Result<JitExecOutcome, NativeJitError> {
    if compiled_layout != layout {
        if !layout.is_valid() {
            return Err(NativeJitError::InvalidContextLayout);
        }
        return Err(NativeJitError::LayoutMismatch {
            expected: *compiled_layout,
            actual: *layout,
        });
    }
    if ctx.len() < layout.ctx_size {
        return Err(NativeJitError::ContextBufferTooSmall {
            actual: ctx.len(),
            required: layout.ctx_size,
        });
    }

    // Match the exact ABI prologue performed by `IrReferenceRunner` and `EmbeddedWasmRunner`.
    write_le_u32(ctx, layout.store_flag_off, 0);
    write_le_u32(ctx, layout.store_min_off, 0);
    write_le_u32(ctx, layout.store_max_off, 0);
    write_le_u32(ctx, layout.block_page_off, block_page);

    if max_cycles == 0 {
        return Ok(unpack_outcome(ctx, layout, 0));
    }

    let vtable = NativeBusVtable::for_bus::<B>();
    let bus_ptr = core::ptr::from_mut(bus).cast::<c_void>();
    let ctx_ptr = ctx.as_mut_ptr();

    // SAFETY:
    // - `code_ptr` was finalized by `JITModule` with the exact C-ABI signature
    //   `NativeBlockFn = extern "C" fn(*mut u8, u32, *mut c_void, *const NativeBusVtable) -> u32`.
    // - Its backing `JITModule` executable memory is kept alive for the entire call.
    // - `ctx_ptr` points to a valid mutable buffer of at least `compiled_layout.ctx_size` bytes,
    //   and all context loads/stores emitted into `code_ptr` were statically validated to stay
    //   within `0..compiled_layout.ctx_size`.
    // - `bus_ptr` and `ctx_ptr` come from distinct `&mut` references and never alias.
    // - `vtable` points to valid monomorphized C-ABI trampolines matching `B`.
    let elapsed = unsafe { code_ptr(ctx_ptr, max_cycles, bus_ptr, &vtable) };

    Ok(unpack_outcome(ctx, layout, elapsed))
}

/// Pure-Rust Cranelift native JIT compiler lowering shared [`JitIrBlock`]s to
/// host `x86_64` or `aarch64` machine code.
pub struct CraneliftJitCompiler {
    isa: OwnedTargetIsa,
    codegen_ctx: CodegenContext,
    func_builder_ctx: FunctionBuilderContext,
}

impl fmt::Debug for CraneliftJitCompiler {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CraneliftJitCompiler")
            .field("triple", &self.isa.triple().to_string())
            .finish()
    }
}

impl CraneliftJitCompiler {
    /// Creates a new [`CraneliftJitCompiler`] targeting the host `x86_64` or
    /// `aarch64` CPU with `opt_level = "speed"`.
    pub fn new() -> Result<Self, NativeJitError> {
        Self::with_opt_level("speed")
    }

    /// Creates a new [`CraneliftJitCompiler`] with an explicit Cranelift `opt_level`
    /// (`"none"`, `"speed"`, or `"speed_and_size"`).
    pub fn with_opt_level(opt_level: &str) -> Result<Self, NativeJitError> {
        let isa = build_host_isa(opt_level)?;
        Ok(Self {
            isa,
            codegen_ctx: CodegenContext::new(),
            func_builder_ctx: FunctionBuilderContext::new(),
        })
    }

    /// Returns a cloned handle to the configured Cranelift [`OwnedTargetIsa`].
    #[inline]
    pub(crate) fn isa(&self) -> OwnedTargetIsa {
        Arc::clone(&self.isa)
    }

    /// Returns the host target triple configured for this compiler.
    #[inline]
    #[must_use]
    pub fn target_triple(&self) -> &Triple {
        self.isa.triple()
    }

    /// Compiles `block` under `layout` into a standalone [`CompiledNativeBlock`]
    /// owning its finalized executable memory pages.
    pub fn compile(
        &mut self,
        block: &JitIrBlock,
        layout: &JitContextLayout,
    ) -> Result<CompiledNativeBlock, NativeJitError> {
        let mut live = LiveJitModule::new(Arc::clone(&self.isa));
        let entry = self.compile_into_module(live.module_mut(), block, layout)?;
        let backing = Arc::new(ImmutableJitModule { _live: live });

        Ok(CompiledNativeBlock {
            _backing: backing,
            code_ptr: entry.code_ptr,
            guest_pc: entry.guest_pc,
            block_page: entry.block_page,
            guest_cycles: entry.guest_cycles,
            guest_insns: entry.guest_insns,
            code_size_bytes: entry.code_size_bytes,
            layout: entry.layout,
        })
    }

    /// Compiles `block` under `layout` into an existing shared [`JITModule`] arena.
    pub(crate) fn compile_into_module(
        &mut self,
        module: &mut JITModule,
        block: &JitIrBlock,
        layout: &JitContextLayout,
    ) -> Result<ArenaCompiledEntry, NativeJitError> {
        validate_ir_block(block, layout)?;

        module.clear_context(&mut self.codegen_ctx);

        let frontend_config = module.target_config();
        let ptr_ty = frontend_config.pointer_type();
        let mut sig = module.make_signature();
        sig.params.push(AbiParam::new(ptr_ty)); // ctx_ptr: *mut u8
        sig.params.push(AbiParam::new(types::I32)); // max_cycles: u32
        sig.params.push(AbiParam::new(ptr_ty)); // bus_ptr: *mut c_void
        sig.params.push(AbiParam::new(ptr_ty)); // vtable: *const NativeBusVtable
        sig.returns.push(AbiParam::new(types::I32)); // elapsed_cycles: u32

        let func_id = module
            .declare_anonymous_function(&sig)
            .map_err(|e| NativeJitError::CraneliftModule(e.to_string()))?;

        self.codegen_ctx.func.signature = sig;

        let read_sig = make_read_sig(module, ptr_ty);
        let write_sig = make_write_sig(module, ptr_ty);

        {
            let mut builder =
                FunctionBuilder::new(&mut self.codegen_ctx.func, &mut self.func_builder_ctx);
            lower_ir_block(&mut builder, block, layout, ptr_ty, read_sig, write_sig);
            builder.finalize(frontend_config);
        }

        #[cfg(debug_assertions)]
        cranelift_codegen::verify_function(&self.codegen_ctx.func, module.isa())
            .map_err(|e| NativeJitError::CraneliftCompile(e.to_string()))?;

        module
            .define_function(func_id, &mut self.codegen_ctx)
            .map_err(|e| NativeJitError::CraneliftCompile(e.to_string()))?;

        let code_size_bytes = self
            .codegen_ctx
            .compiled_code()
            .map_or(0, |cc| cc.buffer.data().len());

        module.clear_context(&mut self.codegen_ctx);

        module
            .finalize_definitions()
            .map_err(|e| NativeJitError::CraneliftModule(e.to_string()))?;

        let raw_ptr = module.get_finalized_function(func_id);

        // SAFETY: `raw_ptr` was finalized by `JITModule` for `func_id` whose Cranelift
        // `Signature` matches `NativeBlockFn` using `module.isa().default_call_conv()`
        // (the host C ABI) and identical `(ptr, i32, ptr, ptr) -> i32` parameter/return types.
        let code_ptr: NativeBlockFn = unsafe { core::mem::transmute::<*const u8, NativeBlockFn>(raw_ptr) };

        Ok(ArenaCompiledEntry {
            code_ptr,
            guest_pc: block.guest_pc,
            block_page: block.block_page,
            guest_cycles: block.guest_cycles,
            guest_insns: block.guest_insns,
            code_size_bytes,
            layout: *layout,
        })
    }
}

fn build_host_isa(opt_level: &str) -> Result<OwnedTargetIsa, NativeJitError> {
    let host = Triple::host();
    match host.architecture {
        Architecture::X86_64 | Architecture::Aarch64(_) => {}
        other => {
            return Err(NativeJitError::UnsupportedTarget(format!(
                "unsupported architecture '{other}' (expected x86_64 or aarch64)"
            )));
        }
    }

    let mut flag_builder = settings::builder();
    flag_builder
        .set("opt_level", opt_level)
        .map_err(|e| NativeJitError::CraneliftSetting(e.to_string()))?;
    flag_builder
        .set("use_colocated_libcalls", "false")
        .map_err(|e| NativeJitError::CraneliftSetting(e.to_string()))?;
    // Match `cranelift_jit::JITBuilder::with_flags`: `is_pic = true` on x86_64, `false` on aarch64.
    let is_pic = if matches!(host.architecture, Architecture::X86_64) {
        "true"
    } else {
        "false"
    };
    flag_builder
        .set("is_pic", is_pic)
        .map_err(|e| NativeJitError::CraneliftSetting(e.to_string()))?;

    let isa_builder = cranelift_native::builder()
        .map_err(|msg| NativeJitError::UnsupportedTarget(msg.to_string()))?;

    isa_builder
        .finish(settings::Flags::new(flag_builder))
        .map_err(|e| NativeJitError::CraneliftSetting(e.to_string()))
}

fn make_read_sig(module: &JITModule, ptr_ty: types::Type) -> Signature {
    let mut sig = module.make_signature();
    sig.params.push(AbiParam::new(ptr_ty)); // bus_ptr
    sig.params.push(AbiParam::new(types::I32)); // addr
    sig.returns.push(AbiParam::new(types::I32)); // val
    sig
}

fn make_write_sig(module: &JITModule, ptr_ty: types::Type) -> Signature {
    let mut sig = module.make_signature();
    sig.params.push(AbiParam::new(ptr_ty)); // bus_ptr
    sig.params.push(AbiParam::new(types::I32)); // addr
    sig.params.push(AbiParam::new(types::I32)); // val
    sig
}

// ============================================================================
// IR Validation (100% matching `wasmulator-runtime-jit`)
// ============================================================================

#[inline]
const fn check_vreg(reg: VReg) -> Result<(), NativeJitError> {
    if reg.0 < MAX_VREGS {
        Ok(())
    } else {
        Err(NativeJitError::InvalidVReg(reg.0))
    }
}

#[inline]
const fn check_ctx_access(offset: u32, width: u32, ctx_size: usize) -> Result<(), NativeJitError> {
    let off = offset as usize;
    let w = width as usize;
    match off.checked_add(w) {
        Some(end) if end <= ctx_size => Ok(()),
        _ => Err(NativeJitError::CtxOffsetOutOfBounds {
            offset,
            width,
            ctx_size,
        }),
    }
}

/// Validates layout, block size, virtual register bounds, and context access
/// bounds prior to Cranelift lowering.
pub(crate) fn validate_ir_block(
    block: &JitIrBlock,
    layout: &JitContextLayout,
) -> Result<(), NativeJitError> {
    if !layout.is_valid() {
        return Err(NativeJitError::InvalidContextLayout);
    }
    if block.ops.len() > MAX_IR_OPS {
        return Err(NativeJitError::BlockTooLarge {
            op_count: block.ops.len(),
            max_ops: MAX_IR_OPS,
        });
    }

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

// ============================================================================
// Cranelift IR Lowerer (Exhaustive 1-to-1 Semantics with `IrReferenceRunner`)
// ============================================================================

/// Context memory flags: non-trapping, little-endian, unaligned-safe (because
/// `JitOp::LoadCtx*`/`StoreCtx*` allow arbitrary byte offsets inside `0..ctx_size`).
#[inline]
fn ctx_mem_flags() -> MachMemFlags {
    MachMemFlags::new()
        .with_notrap()
        .with_endianness(Endianness::Little)
}

#[inline]
fn ctx_addr_off(builder: &mut FunctionBuilder<'_>, ctx_ptr: Value, offset: u32) -> (Value, i32) {
    if offset <= i32::MAX as u32 {
        (ctx_ptr, offset as i32)
    } else {
        let base = builder.ins().iadd_imm_u(ctx_ptr, i64::from(offset));
        (base, 0)
    }
}

#[inline]
fn emit_ctx_load_u32(builder: &mut FunctionBuilder<'_>, ctx_ptr: Value, offset: u32) -> Value {
    let (base, off) = ctx_addr_off(builder, ctx_ptr, offset);
    builder.ins().load(types::I32, ctx_mem_flags(), base, off)
}

#[inline]
fn emit_ctx_store_u32(builder: &mut FunctionBuilder<'_>, ctx_ptr: Value, offset: u32, val: Value) {
    let (base, off) = ctx_addr_off(builder, ctx_ptr, offset);
    builder.ins().store(ctx_mem_flags(), val, base, off);
}

#[inline]
fn emit_ctx_store_u32_const(
    builder: &mut FunctionBuilder<'_>,
    ctx_ptr: Value,
    offset: u32,
    val: u32,
) {
    let c = builder.ins().iconst(types::I32, i64::from(val));
    emit_ctx_store_u32(builder, ctx_ptr, offset, c);
}

fn lower_ir_block(
    builder: &mut FunctionBuilder<'_>,
    block: &JitIrBlock,
    layout: &JitContextLayout,
    ptr_ty: types::Type,
    read_sig_tpl: Signature,
    write_sig_tpl: Signature,
) {
    let entry_block = builder.create_block();
    builder.append_block_params_for_function_params(entry_block);
    builder.switch_to_block(entry_block);
    builder.seal_block(entry_block);

    let params = builder.block_params(entry_block);
    let ctx_ptr = params[0];
    let max_cycles = params[1];
    let bus_ptr = params[2];
    let vtable_ptr = params[3];

    let zero32 = builder.ins().iconst(types::I32, 0);
    let zero64 = builder.ins().iconst(types::I64, 0);

    // Honor `max_cycles == 0` immediately on entry with zero side effects.
    let zero_exit_block = builder.create_block();
    let body_block = builder.create_block();
    let budget_is_zero = builder.ins().icmp_imm_s(IntCC::Equal, max_cycles, 0);
    builder
        .ins()
        .brif(budget_is_zero, zero_exit_block, &[], body_block, &[]);

    builder.seal_block(zero_exit_block);
    builder.switch_to_block(zero_exit_block);
    builder.ins().return_(&[zero32]);

    builder.seal_block(body_block);
    builder.switch_to_block(body_block);

    // All 16 i32 and 16 i64 virtual registers start zero-initialized.
    // Because `JitIrBlock` has no backward branches, every SSA `Value` in `v32`/`v64`
    // and `elapsed` strictly dominates every subsequent IR instruction.
    let mut v32 = [zero32; MAX_VREGS as usize];
    let mut v64 = [zero64; MAX_VREGS as usize];
    let mut elapsed = zero32;

    let mut read_sig_ref: Option<SigRef> = None;
    let mut write_sig_ref: Option<SigRef> = None;
    let mut terminated = false;

    for &ir_op in &block.ops {
        match ir_op {
            // ---- Context Load / Store ----
            JitOp::LoadCtx8U { dst, offset } => {
                let (base, off) = ctx_addr_off(builder, ctx_ptr, offset);
                v32[dst.index()] = builder.ins().uload8(types::I32, ctx_mem_flags(), base, off);
            }
            JitOp::LoadCtx8S { dst, offset } => {
                let (base, off) = ctx_addr_off(builder, ctx_ptr, offset);
                v32[dst.index()] = builder.ins().sload8(types::I32, ctx_mem_flags(), base, off);
            }
            JitOp::LoadCtx16U { dst, offset } => {
                let (base, off) = ctx_addr_off(builder, ctx_ptr, offset);
                v32[dst.index()] = builder
                    .ins()
                    .uload16(types::I32, ctx_mem_flags(), base, off);
            }
            JitOp::LoadCtx16S { dst, offset } => {
                let (base, off) = ctx_addr_off(builder, ctx_ptr, offset);
                v32[dst.index()] = builder
                    .ins()
                    .sload16(types::I32, ctx_mem_flags(), base, off);
            }
            JitOp::LoadCtx32 { dst, offset } => {
                v32[dst.index()] = emit_ctx_load_u32(builder, ctx_ptr, offset);
            }
            JitOp::LoadCtx64 { dst, offset } => {
                let (base, off) = ctx_addr_off(builder, ctx_ptr, offset);
                v64[dst.index()] = builder.ins().load(types::I64, ctx_mem_flags(), base, off);
            }
            JitOp::StoreCtx8 { offset, src } => {
                let (base, off) = ctx_addr_off(builder, ctx_ptr, offset);
                builder
                    .ins()
                    .istore8(ctx_mem_flags(), v32[src.index()], base, off);
            }
            JitOp::StoreCtx16 { offset, src } => {
                let (base, off) = ctx_addr_off(builder, ctx_ptr, offset);
                builder
                    .ins()
                    .istore16(ctx_mem_flags(), v32[src.index()], base, off);
            }
            JitOp::StoreCtx32 { offset, src } => {
                emit_ctx_store_u32(builder, ctx_ptr, offset, v32[src.index()]);
            }
            JitOp::StoreCtx64 { offset, src } => {
                let (base, off) = ctx_addr_off(builder, ctx_ptr, offset);
                builder
                    .ins()
                    .store(ctx_mem_flags(), v64[src.index()], base, off);
            }

            // ---- Constants & Moves ----
            JitOp::Const32 { dst, value } => {
                v32[dst.index()] = builder.ins().iconst(types::I32, i64::from(value));
            }
            JitOp::Const64 { dst, value } => {
                v64[dst.index()] = builder.ins().iconst(types::I64, value as i64);
            }
            JitOp::Mov32 { dst, src } => {
                v32[dst.index()] = v32[src.index()];
            }
            JitOp::Mov64 { dst, src } => {
                v64[dst.index()] = v64[src.index()];
            }

            // ---- 32-bit ALU / Bit / Compare / Select ----
            JitOp::Add32 { dst, lhs, rhs } => {
                v32[dst.index()] = builder.ins().iadd(v32[lhs.index()], v32[rhs.index()]);
            }
            JitOp::Sub32 { dst, lhs, rhs } => {
                v32[dst.index()] = builder.ins().isub(v32[lhs.index()], v32[rhs.index()]);
            }
            JitOp::Mul32 { dst, lhs, rhs } => {
                v32[dst.index()] = builder.ins().imul(v32[lhs.index()], v32[rhs.index()]);
            }
            JitOp::DivU32 { dst, lhs, rhs } => {
                v32[dst.index()] = emit_unsigned_div_rem(
                    builder,
                    types::I32,
                    zero32,
                    v32[lhs.index()],
                    v32[rhs.index()],
                    true,
                );
            }
            JitOp::RemU32 { dst, lhs, rhs } => {
                v32[dst.index()] = emit_unsigned_div_rem(
                    builder,
                    types::I32,
                    zero32,
                    v32[lhs.index()],
                    v32[rhs.index()],
                    false,
                );
            }
            JitOp::DivS32 { dst, lhs, rhs } => {
                v32[dst.index()] = emit_signed_div_rem(
                    builder,
                    types::I32,
                    zero32,
                    i64::from(i32::MIN),
                    v32[lhs.index()],
                    v32[rhs.index()],
                    true,
                );
            }
            JitOp::RemS32 { dst, lhs, rhs } => {
                v32[dst.index()] = emit_signed_div_rem(
                    builder,
                    types::I32,
                    zero32,
                    i64::from(i32::MIN),
                    v32[lhs.index()],
                    v32[rhs.index()],
                    false,
                );
            }
            JitOp::And32 { dst, lhs, rhs } => {
                v32[dst.index()] = builder.ins().band(v32[lhs.index()], v32[rhs.index()]);
            }
            JitOp::Or32 { dst, lhs, rhs } => {
                v32[dst.index()] = builder.ins().bor(v32[lhs.index()], v32[rhs.index()]);
            }
            JitOp::Xor32 { dst, lhs, rhs } => {
                v32[dst.index()] = builder.ins().bxor(v32[lhs.index()], v32[rhs.index()]);
            }
            JitOp::Shl32 { dst, lhs, rhs } => {
                v32[dst.index()] = builder.ins().ishl(v32[lhs.index()], v32[rhs.index()]);
            }
            JitOp::ShrU32 { dst, lhs, rhs } => {
                v32[dst.index()] = builder.ins().ushr(v32[lhs.index()], v32[rhs.index()]);
            }
            JitOp::ShrS32 { dst, lhs, rhs } => {
                v32[dst.index()] = builder.ins().sshr(v32[lhs.index()], v32[rhs.index()]);
            }
            JitOp::Rotl32 { dst, lhs, rhs } => {
                v32[dst.index()] = builder.ins().rotl(v32[lhs.index()], v32[rhs.index()]);
            }
            JitOp::Rotr32 { dst, lhs, rhs } => {
                v32[dst.index()] = builder.ins().rotr(v32[lhs.index()], v32[rhs.index()]);
            }
            JitOp::Clz32 { dst, src } => {
                v32[dst.index()] = builder.ins().clz(v32[src.index()]);
            }
            JitOp::Ctz32 { dst, src } => {
                v32[dst.index()] = builder.ins().ctz(v32[src.index()]);
            }
            JitOp::Popcnt32 { dst, src } => {
                v32[dst.index()] = builder.ins().popcnt(v32[src.index()]);
            }
            JitOp::Eq32 { dst, lhs, rhs } => {
                let c = builder
                    .ins()
                    .icmp(IntCC::Equal, v32[lhs.index()], v32[rhs.index()]);
                v32[dst.index()] = builder.ins().uextend(types::I32, c);
            }
            JitOp::Ne32 { dst, lhs, rhs } => {
                let c = builder
                    .ins()
                    .icmp(IntCC::NotEqual, v32[lhs.index()], v32[rhs.index()]);
                v32[dst.index()] = builder.ins().uextend(types::I32, c);
            }
            JitOp::LtU32 { dst, lhs, rhs } => {
                let c =
                    builder
                        .ins()
                        .icmp(IntCC::UnsignedLessThan, v32[lhs.index()], v32[rhs.index()]);
                v32[dst.index()] = builder.ins().uextend(types::I32, c);
            }
            JitOp::LtS32 { dst, lhs, rhs } => {
                let c =
                    builder
                        .ins()
                        .icmp(IntCC::SignedLessThan, v32[lhs.index()], v32[rhs.index()]);
                v32[dst.index()] = builder.ins().uextend(types::I32, c);
            }
            JitOp::GtU32 { dst, lhs, rhs } => {
                let c = builder.ins().icmp(
                    IntCC::UnsignedGreaterThan,
                    v32[lhs.index()],
                    v32[rhs.index()],
                );
                v32[dst.index()] = builder.ins().uextend(types::I32, c);
            }
            JitOp::GtS32 { dst, lhs, rhs } => {
                let c = builder.ins().icmp(
                    IntCC::SignedGreaterThan,
                    v32[lhs.index()],
                    v32[rhs.index()],
                );
                v32[dst.index()] = builder.ins().uextend(types::I32, c);
            }
            JitOp::LeU32 { dst, lhs, rhs } => {
                let c = builder.ins().icmp(
                    IntCC::UnsignedLessThanOrEqual,
                    v32[lhs.index()],
                    v32[rhs.index()],
                );
                v32[dst.index()] = builder.ins().uextend(types::I32, c);
            }
            JitOp::LeS32 { dst, lhs, rhs } => {
                let c = builder.ins().icmp(
                    IntCC::SignedLessThanOrEqual,
                    v32[lhs.index()],
                    v32[rhs.index()],
                );
                v32[dst.index()] = builder.ins().uextend(types::I32, c);
            }
            JitOp::GeU32 { dst, lhs, rhs } => {
                let c = builder.ins().icmp(
                    IntCC::UnsignedGreaterThanOrEqual,
                    v32[lhs.index()],
                    v32[rhs.index()],
                );
                v32[dst.index()] = builder.ins().uextend(types::I32, c);
            }
            JitOp::GeS32 { dst, lhs, rhs } => {
                let c = builder.ins().icmp(
                    IntCC::SignedGreaterThanOrEqual,
                    v32[lhs.index()],
                    v32[rhs.index()],
                );
                v32[dst.index()] = builder.ins().uextend(types::I32, c);
            }
            JitOp::Select32 {
                dst,
                cond,
                if_true,
                if_false,
            } => {
                let c_nz = builder
                    .ins()
                    .icmp_imm_s(IntCC::NotEqual, v32[cond.index()], 0);
                v32[dst.index()] =
                    builder
                        .ins()
                        .select(c_nz, v32[if_true.index()], v32[if_false.index()]);
            }
            JitOp::SignExt8To32 { dst, src } => {
                let low8 = builder.ins().ireduce(types::I8, v32[src.index()]);
                v32[dst.index()] = builder.ins().sextend(types::I32, low8);
            }
            JitOp::SignExt16To32 { dst, src } => {
                let low16 = builder.ins().ireduce(types::I16, v32[src.index()]);
                v32[dst.index()] = builder.ins().sextend(types::I32, low16);
            }

            // ---- 64-bit ALU / Conversions / Compares ----
            JitOp::Add64 { dst, lhs, rhs } => {
                v64[dst.index()] = builder.ins().iadd(v64[lhs.index()], v64[rhs.index()]);
            }
            JitOp::Sub64 { dst, lhs, rhs } => {
                v64[dst.index()] = builder.ins().isub(v64[lhs.index()], v64[rhs.index()]);
            }
            JitOp::Mul64 { dst, lhs, rhs } => {
                v64[dst.index()] = builder.ins().imul(v64[lhs.index()], v64[rhs.index()]);
            }
            JitOp::DivU64 { dst, lhs, rhs } => {
                v64[dst.index()] = emit_unsigned_div_rem(
                    builder,
                    types::I64,
                    zero64,
                    v64[lhs.index()],
                    v64[rhs.index()],
                    true,
                );
            }
            JitOp::RemU64 { dst, lhs, rhs } => {
                v64[dst.index()] = emit_unsigned_div_rem(
                    builder,
                    types::I64,
                    zero64,
                    v64[lhs.index()],
                    v64[rhs.index()],
                    false,
                );
            }
            JitOp::DivS64 { dst, lhs, rhs } => {
                v64[dst.index()] = emit_signed_div_rem(
                    builder,
                    types::I64,
                    zero64,
                    i64::MIN,
                    v64[lhs.index()],
                    v64[rhs.index()],
                    true,
                );
            }
            JitOp::RemS64 { dst, lhs, rhs } => {
                v64[dst.index()] = emit_signed_div_rem(
                    builder,
                    types::I64,
                    zero64,
                    i64::MIN,
                    v64[lhs.index()],
                    v64[rhs.index()],
                    false,
                );
            }
            JitOp::And64 { dst, lhs, rhs } => {
                v64[dst.index()] = builder.ins().band(v64[lhs.index()], v64[rhs.index()]);
            }
            JitOp::Or64 { dst, lhs, rhs } => {
                v64[dst.index()] = builder.ins().bor(v64[lhs.index()], v64[rhs.index()]);
            }
            JitOp::Xor64 { dst, lhs, rhs } => {
                v64[dst.index()] = builder.ins().bxor(v64[lhs.index()], v64[rhs.index()]);
            }
            JitOp::Shl64 { dst, lhs, rhs } => {
                v64[dst.index()] = builder.ins().ishl(v64[lhs.index()], v64[rhs.index()]);
            }
            JitOp::ShrU64 { dst, lhs, rhs } => {
                v64[dst.index()] = builder.ins().ushr(v64[lhs.index()], v64[rhs.index()]);
            }
            JitOp::ShrS64 { dst, lhs, rhs } => {
                v64[dst.index()] = builder.ins().sshr(v64[lhs.index()], v64[rhs.index()]);
            }
            JitOp::ExtendU32To64 { dst, src } => {
                v64[dst.index()] = builder.ins().uextend(types::I64, v32[src.index()]);
            }
            JitOp::ExtendS32To64 { dst, src } => {
                v64[dst.index()] = builder.ins().sextend(types::I64, v32[src.index()]);
            }
            JitOp::Wrap64To32 { dst, src } => {
                v32[dst.index()] = builder.ins().ireduce(types::I32, v64[src.index()]);
            }
            JitOp::Eq64 { dst, lhs, rhs } => {
                let c = builder
                    .ins()
                    .icmp(IntCC::Equal, v64[lhs.index()], v64[rhs.index()]);
                v32[dst.index()] = builder.ins().uextend(types::I32, c);
            }
            JitOp::Ne64 { dst, lhs, rhs } => {
                let c = builder
                    .ins()
                    .icmp(IntCC::NotEqual, v64[lhs.index()], v64[rhs.index()]);
                v32[dst.index()] = builder.ins().uextend(types::I32, c);
            }
            JitOp::LtU64 { dst, lhs, rhs } => {
                let c =
                    builder
                        .ins()
                        .icmp(IntCC::UnsignedLessThan, v64[lhs.index()], v64[rhs.index()]);
                v32[dst.index()] = builder.ins().uextend(types::I32, c);
            }
            JitOp::LtS64 { dst, lhs, rhs } => {
                let c =
                    builder
                        .ins()
                        .icmp(IntCC::SignedLessThan, v64[lhs.index()], v64[rhs.index()]);
                v32[dst.index()] = builder.ins().uextend(types::I32, c);
            }

            // ---- Guest Memory Ops ----
            JitOp::GuestRead8 { dst, addr } => {
                let sig_ref = *read_sig_ref
                    .get_or_insert_with(|| builder.import_signature(read_sig_tpl.clone()));
                v32[dst.index()] = emit_guest_read(
                    builder,
                    ptr_ty,
                    vtable_ptr,
                    bus_ptr,
                    sig_ref,
                    NativeBusVtable::OFF_READ8,
                    v32[addr.index()],
                );
            }
            JitOp::GuestRead16 { dst, addr } => {
                let sig_ref = *read_sig_ref
                    .get_or_insert_with(|| builder.import_signature(read_sig_tpl.clone()));
                v32[dst.index()] = emit_guest_read(
                    builder,
                    ptr_ty,
                    vtable_ptr,
                    bus_ptr,
                    sig_ref,
                    NativeBusVtable::OFF_READ16,
                    v32[addr.index()],
                );
            }
            JitOp::GuestRead32 { dst, addr } => {
                let sig_ref = *read_sig_ref
                    .get_or_insert_with(|| builder.import_signature(read_sig_tpl.clone()));
                v32[dst.index()] = emit_guest_read(
                    builder,
                    ptr_ty,
                    vtable_ptr,
                    bus_ptr,
                    sig_ref,
                    NativeBusVtable::OFF_READ32,
                    v32[addr.index()],
                );
            }
            JitOp::GuestWrite8 { addr, val } => {
                let sig_ref = *write_sig_ref
                    .get_or_insert_with(|| builder.import_signature(write_sig_tpl.clone()));
                emit_guest_write(
                    builder,
                    ptr_ty,
                    ctx_ptr,
                    layout,
                    vtable_ptr,
                    bus_ptr,
                    sig_ref,
                    NativeBusVtable::OFF_WRITE8,
                    v32[addr.index()],
                    v32[val.index()],
                    1,
                );
            }
            JitOp::GuestWrite16 { addr, val } => {
                let sig_ref = *write_sig_ref
                    .get_or_insert_with(|| builder.import_signature(write_sig_tpl.clone()));
                emit_guest_write(
                    builder,
                    ptr_ty,
                    ctx_ptr,
                    layout,
                    vtable_ptr,
                    bus_ptr,
                    sig_ref,
                    NativeBusVtable::OFF_WRITE16,
                    v32[addr.index()],
                    v32[val.index()],
                    2,
                );
            }
            JitOp::GuestWrite32 { addr, val } => {
                let sig_ref = *write_sig_ref
                    .get_or_insert_with(|| builder.import_signature(write_sig_tpl.clone()));
                emit_guest_write(
                    builder,
                    ptr_ty,
                    ctx_ptr,
                    layout,
                    vtable_ptr,
                    bus_ptr,
                    sig_ref,
                    NativeBusVtable::OFF_WRITE32,
                    v32[addr.index()],
                    v32[val.index()],
                    4,
                );
            }

            // ---- Control Flow & Cycle Accounting ----
            JitOp::AddCycles(cycles) => {
                if cycles != 0 {
                    elapsed = builder.ins().iadd_imm_u(elapsed, i64::from(cycles));
                }
            }
            JitOp::ExitIfZero { cond, next_pc } => {
                let is_zero = builder
                    .ins()
                    .icmp_imm_s(IntCC::Equal, v32[cond.index()], 0);
                let exit_blk = builder.create_block();
                let cont_blk = builder.create_block();
                builder.ins().brif(is_zero, exit_blk, &[], cont_blk, &[]);

                builder.seal_block(exit_blk);
                builder.switch_to_block(exit_blk);
                emit_ctx_store_u32_const(builder, ctx_ptr, layout.pc_off, next_pc);
                builder.ins().return_(&[elapsed]);

                builder.seal_block(cont_blk);
                builder.switch_to_block(cont_blk);
            }
            JitOp::ExitIfNonZero { cond, next_pc } => {
                let is_nz = builder
                    .ins()
                    .icmp_imm_s(IntCC::NotEqual, v32[cond.index()], 0);
                let exit_blk = builder.create_block();
                let cont_blk = builder.create_block();
                builder.ins().brif(is_nz, exit_blk, &[], cont_blk, &[]);

                builder.seal_block(exit_blk);
                builder.switch_to_block(exit_blk);
                emit_ctx_store_u32_const(builder, ctx_ptr, layout.pc_off, next_pc);
                builder.ins().return_(&[elapsed]);

                builder.seal_block(cont_blk);
                builder.switch_to_block(cont_blk);
            }
            JitOp::Exit { next_pc } => {
                emit_ctx_store_u32_const(builder, ctx_ptr, layout.pc_off, next_pc);
                builder.ins().return_(&[elapsed]);
                terminated = true;
                break;
            }
            JitOp::ExitIndirect { target } => {
                emit_ctx_store_u32(builder, ctx_ptr, layout.pc_off, v32[target.index()]);
                builder.ins().return_(&[elapsed]);
                terminated = true;
                break;
            }
            JitOp::Bailout { pc, reason } => {
                emit_ctx_store_u32_const(builder, ctx_ptr, layout.pc_off, pc);
                let flags = emit_ctx_load_u32(builder, ctx_ptr, layout.store_flag_off);
                let flags_bailed = builder
                    .ins()
                    .bor_imm_u(flags, i64::from(STORE_FLAG_BAILED_OUT));
                emit_ctx_store_u32(builder, ctx_ptr, layout.store_flag_off, flags_bailed);
                emit_ctx_store_u32_const(builder, ctx_ptr, layout.block_page_off, reason);
                builder.ins().return_(&[elapsed]);
                terminated = true;
                break;
            }
        }
    }

    if !terminated {
        builder.ins().return_(&[elapsed]);
    }
}

/// Emits non-trapping unsigned division or remainder: returns `0` when `rhs == 0`.
fn emit_unsigned_div_rem(
    builder: &mut FunctionBuilder<'_>,
    ty: types::Type,
    zero: Value,
    lhs: Value,
    rhs: Value,
    is_div: bool,
) -> Value {
    let is_zero = builder.ins().icmp_imm_s(IntCC::Equal, rhs, 0);
    let do_op = builder.create_block();
    let merge = builder.create_block();
    builder.append_block_param(merge, ty);

    builder
        .ins()
        .brif(is_zero, merge, &[BlockArg::Value(zero)], do_op, &[]);

    builder.seal_block(do_op);
    builder.switch_to_block(do_op);
    let res = if is_div {
        builder.ins().udiv(lhs, rhs)
    } else {
        builder.ins().urem(lhs, rhs)
    };
    builder.ins().jump(merge, &[BlockArg::Value(res)]);

    builder.seal_block(merge);
    builder.switch_to_block(merge);
    builder.block_params(merge)[0]
}

/// Emits non-trapping signed division or remainder matching `wrapping_div` / `wrapping_rem`
/// with divide-by-zero returning `0`:
/// - `rhs == 0` -> `0`
/// - `lhs == MIN && rhs == -1` -> `MIN` (div) or `0` (rem)
fn emit_signed_div_rem(
    builder: &mut FunctionBuilder<'_>,
    ty: types::Type,
    zero: Value,
    min_signed: i64,
    lhs: Value,
    rhs: Value,
    is_div: bool,
) -> Value {
    let is_zero = builder.ins().icmp_imm_s(IntCC::Equal, rhs, 0);
    let check_ovf = builder.create_block();
    let do_op = builder.create_block();
    let merge = builder.create_block();
    builder.append_block_param(merge, ty);

    builder
        .ins()
        .brif(is_zero, merge, &[BlockArg::Value(zero)], check_ovf, &[]);

    builder.seal_block(check_ovf);
    builder.switch_to_block(check_ovf);
    let lhs_min = builder.ins().icmp_imm_s(IntCC::Equal, lhs, min_signed);
    let rhs_m1 = builder.ins().icmp_imm_s(IntCC::Equal, rhs, -1);
    let is_ovf = builder.ins().band(lhs_min, rhs_m1);
    let ovf_val = if is_div {
        builder.ins().iconst(ty, min_signed)
    } else {
        zero
    };
    builder
        .ins()
        .brif(is_ovf, merge, &[BlockArg::Value(ovf_val)], do_op, &[]);

    builder.seal_block(do_op);
    builder.switch_to_block(do_op);
    let res = if is_div {
        builder.ins().sdiv(lhs, rhs)
    } else {
        builder.ins().srem(lhs, rhs)
    };
    builder.ins().jump(merge, &[BlockArg::Value(res)]);

    builder.seal_block(merge);
    builder.switch_to_block(merge);
    builder.block_params(merge)[0]
}

#[inline]
fn emit_guest_read(
    builder: &mut FunctionBuilder<'_>,
    ptr_ty: types::Type,
    vtable_ptr: Value,
    bus_ptr: Value,
    sig_ref: SigRef,
    fn_offset: i32,
    addr: Value,
) -> Value {
    let fn_ptr =
        builder
            .ins()
            .load(ptr_ty, MachMemFlags::trusted(), vtable_ptr, fn_offset);
    let call = builder.ins().call_indirect(sig_ref, fn_ptr, &[bus_ptr, addr]);
    builder.inst_results(call)[0]
}

#[allow(clippy::too_many_arguments)]
fn emit_guest_write(
    builder: &mut FunctionBuilder<'_>,
    ptr_ty: types::Type,
    ctx_ptr: Value,
    layout: &JitContextLayout,
    vtable_ptr: Value,
    bus_ptr: Value,
    sig_ref: SigRef,
    fn_offset: i32,
    addr: Value,
    val: Value,
    width: u32,
) {
    let fn_ptr =
        builder
            .ins()
            .load(ptr_ty, MachMemFlags::trusted(), vtable_ptr, fn_offset);
    builder
        .ins()
        .call_indirect(sig_ref, fn_ptr, &[bus_ptr, addr, val]);

    // Compute inclusive `end_addr = addr.saturating_add(width - 1)`.
    let end_addr = if width > 1 {
        let sum = builder.ins().iadd_imm_u(addr, i64::from(width - 1));
        let overflowed = builder.ins().icmp(IntCC::UnsignedLessThan, sum, addr);
        let max_u32 = builder.ins().iconst(types::I32, i64::from(u32::MAX));
        builder.ins().select(overflowed, max_u32, sum)
    } else {
        addr
    };

    let flags = emit_ctx_load_u32(builder, ctx_ptr, layout.store_flag_off);
    let wrote_bit = builder
        .ins()
        .band_imm_u(flags, i64::from(STORE_FLAG_WROTE_MEMORY));
    let is_first = builder.ins().icmp_imm_s(IntCC::Equal, wrote_bit, 0);

    let first_blk = builder.create_block();
    let expand_blk = builder.create_block();
    let cont_blk = builder.create_block();
    builder
        .ins()
        .brif(is_first, first_blk, &[], expand_blk, &[]);

    // First store in this invocation: initialize flag, store_min, store_max.
    builder.seal_block(first_blk);
    builder.switch_to_block(first_blk);
    let new_flags = builder
        .ins()
        .bor_imm_u(flags, i64::from(STORE_FLAG_WROTE_MEMORY));
    emit_ctx_store_u32(builder, ctx_ptr, layout.store_flag_off, new_flags);
    emit_ctx_store_u32(builder, ctx_ptr, layout.store_min_off, addr);
    emit_ctx_store_u32(builder, ctx_ptr, layout.store_max_off, end_addr);
    builder.ins().jump(cont_blk, &[]);

    // Subsequent stores: expand inclusive `[store_min, store_max]` unsigned range.
    builder.seal_block(expand_blk);
    builder.switch_to_block(expand_blk);
    let cur_min = emit_ctx_load_u32(builder, ctx_ptr, layout.store_min_off);
    let new_min = builder.ins().umin(cur_min, addr);
    emit_ctx_store_u32(builder, ctx_ptr, layout.store_min_off, new_min);

    let cur_max = emit_ctx_load_u32(builder, ctx_ptr, layout.store_max_off);
    let new_max = builder.ins().umax(cur_max, end_addr);
    emit_ctx_store_u32(builder, ctx_ptr, layout.store_max_off, new_max);
    builder.ins().jump(cont_blk, &[]);

    builder.seal_block(cont_blk);
    builder.switch_to_block(cont_blk);
}

#[inline]
pub(crate) fn unpack_outcome(
    ctx: &[u8],
    layout: &JitContextLayout,
    cycles: u32,
) -> JitExecOutcome {
    let next_pc = read_le_u32(ctx, layout.pc_off);
    let flags = read_le_u32(ctx, layout.store_flag_off);
    let wrote_memory = (flags & STORE_FLAG_WROTE_MEMORY) != 0;
    let bailed_out = (flags & STORE_FLAG_BAILED_OUT) != 0;
    let bailout_reason = if bailed_out {
        read_le_u32(ctx, layout.block_page_off)
    } else {
        0
    };
    let (write_min, write_max) = if wrote_memory {
        (
            read_le_u32(ctx, layout.store_min_off),
            read_le_u32(ctx, layout.store_max_off),
        )
    } else {
        (0, 0)
    };
    JitExecOutcome {
        cycles,
        next_pc,
        bailed_out,
        bailout_reason,
        wrote_memory,
        write_min,
        write_max,
    }
}

#[inline]
fn read_le_u32(buf: &[u8], offset: u32) -> u32 {
    let o = offset as usize;
    u32::from_le_bytes([buf[o], buf[o + 1], buf[o + 2], buf[o + 3]])
}

#[inline]
fn write_le_u32(buf: &mut [u8], offset: u32, val: u32) {
    let o = offset as usize;
    buf[o..o + 4].copy_from_slice(&val.to_le_bytes());
}
