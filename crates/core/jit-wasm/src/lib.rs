// SPDX-License-Identifier: MIT
//! Shared Stage 2 ISA-agnostic dynamic WebAssembly 1.0 MVP JIT runtime.
//!
//! Provides a compact linear intermediate representation ([`ir`]), a clean-room
//! WebAssembly 1.0 MVP binary module emitter ([`wasm_emit`]), a structural and
//! type/stack-height validator ([`validate`]), a static-dispatch execution host
//! abstraction with a zero-`unsafe` built-in WASM 1.0 bytecode interpreter and
//! direct IR reference runner ([`runner`]), and a direct-mapped fixed-slot
//! compiled block cache with 4 KiB page-generation SMC invalidation ([`cache`]).
//!
//! This crate is `#![no_std]` (`extern crate alloc`), `#![forbid(unsafe_code)]`,
//! and carries zero external crate dependencies.

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod cache;
pub mod ir;
pub mod runner;
pub mod validate;
pub mod wasm_emit;
pub(crate) mod wasm_fmt;

pub use cache::{
    BlockCodeCache, CacheCompileError, CacheExecError, CacheProbe, CACHE_SLOTS, PAGE_GEN_BUCKETS,
};
pub use ir::{
    JitContextLayout, JitIrBlock, JitOp, VReg, MAX_VREGS, PAGE_MASK, PAGE_SHIFT, PAGE_SIZE,
    STORE_FLAG_BAILED_OUT, STORE_FLAG_WROTE_MEMORY,
};
pub use runner::{
    CompiledWasmInstance, EmbeddedWasmRunner, IrReferenceRunner, JitExecError, JitExecOutcome,
    JitMemoryBus, WasmBlockHost, WasmTrap,
};
pub use validate::{validate_wasm_module, ValidatedModuleInfo, WasmValidateError};
pub use wasm_emit::{CompiledWasmBlock, JitCompileError, WasmJitCompiler};

/// Default execution count before a basic block is promoted to Stage 2 WASM-JIT.
pub const DEFAULT_HOT_THRESHOLD: u32 = 16;

/// Runtime telemetry counters tracked by [`BlockCodeCache`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct JitStats {
    /// Total basic blocks successfully compiled and instantiated as WASM 1.0 modules.
    pub blocks_compiled: u64,
    /// Total compiled block executions completed.
    pub blocks_executed: u64,
    /// Cumulative WebAssembly 1.0 binary bytes emitted across all compilations.
    pub wasm_bytes_emitted: u64,
    /// Total self-modifying code invalidation events (page or global).
    pub smc_invalidations: u64,
    /// Total compiled block executions that exited via [`JitOp::Bailout`].
    pub bailouts: u64,
}
