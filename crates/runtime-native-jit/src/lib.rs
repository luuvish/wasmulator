// SPDX-License-Identifier: MIT
//! Native 64-bit Stage 2B Cranelift JIT backend for wasmulator.
//!
//! Translates shared [`wasmulator_runtime_jit::JitIrBlock`] superblocks to native
//! `x86_64` / `aarch64` machine code via pure-Rust Cranelift (`cranelift-codegen`
//! and `cranelift-jit`), exposing a 100% safe public API while maintaining
//! bit-exact parity with [`wasmulator_runtime_jit::IrReferenceRunner`].
//!
//! # Safety Invariants
//!
//! Unlike pure-Rust interpreter crates, executing JIT-compiled machine code via
//! `cranelift-jit` requires narrow, audited internal `unsafe` boundaries:
//! - Executable memory pages are allocated, finalized, icache-synchronized, and
//!   freed exclusively through `cranelift_jit::JITModule` under RAII lifetime
//!   guards (`Arc<ImmutableJitModule>` / `NativeBlockCodeCache`).
//! - Function pointers cast from finalized Cranelift symbols match the exact
//!   host C-ABI signature emitted by the IR lowerer.
//! - Guest context slices are statically bounds-checked against `JitContextLayout`
//!   at compile time and length-checked at call time.
//! - Guest context and [`wasmulator_runtime_jit::JitMemoryBus`] pointers passed
//!   into compiled code originate from distinct `&mut` references and remain
//!   valid and non-aliasing for the entire synchronous invocation.
//!
//! # Clean-Room & SaveState Invariant
//!
//! Compiled native Cranelift code caches are strictly ephemeral host state and
//! are **never** serialized into `WMLT` SaveStates. Call
//! [`NativeBlockCodeCache::invalidate_all`] on reset or SaveState load.

#![warn(unsafe_op_in_unsafe_fn)]

pub mod bus;
pub mod cache;
pub mod compiler;
pub mod error;

pub use bus::NativeBusVtable;
pub use cache::{
    NativeBlockCodeCache, NativeCacheProbe, NativeJitStats, CACHE_SLOTS, PAGE_GEN_BUCKETS,
};
pub use compiler::{CompiledNativeBlock, CraneliftJitCompiler, MAX_IR_OPS};
pub use error::NativeJitError;
pub use wasmulator_runtime_jit::{
    JitContextLayout, JitExecOutcome, JitIrBlock, JitMemoryBus, JitOp, VReg, DEFAULT_HOT_THRESHOLD,
    MAX_VREGS, PAGE_MASK, PAGE_SHIFT, PAGE_SIZE, STORE_FLAG_BAILED_OUT, STORE_FLAG_WROTE_MEMORY,
};

/// Returns `true` when the host architecture supports the Cranelift native JIT.
#[must_use]
pub const fn is_native_jit_supported() -> bool {
    cfg!(any(target_arch = "x86_64", target_arch = "aarch64"))
}

/// Returns the canonical host architecture name (`"aarch64"`, `"x86_64"`, or `"unsupported"`).
#[must_use]
pub const fn host_architecture_name() -> &'static str {
    if cfg!(target_arch = "aarch64") {
        "aarch64"
    } else if cfg!(target_arch = "x86_64") {
        "x86_64"
    } else {
        "unsupported"
    }
}
