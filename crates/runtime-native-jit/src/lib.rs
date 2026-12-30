// SPDX-License-Identifier: MIT
//! Native 64-bit Stage 2 Cranelift JIT backend for wasmulator.
//!
//! Translates shared [`wasmulator_runtime_jit::JitIrBlock`] superblocks to native
//! `x86_64` / `aarch64` machine code via pure-Rust Cranelift (`cranelift-codegen`
//! and `cranelift-jit`).
//!
//! # Safety Invariants
//!
//! Unlike pure-Rust interpreter crates, executing JIT-compiled machine code via
//! `cranelift-jit` requires narrow, audited `unsafe` boundaries:
//! - Executable memory pages are allocated, finalized, and icache-synchronized
//!   exclusively through `cranelift_jit::JITModule`.
//! - Function pointers cast from finalized Cranelift symbols must match the exact
//!   C ABI signature emitted by the IR lowerer.
//! - Guest context and memory bus pointers passed into JIT code must remain valid,
//!   aligned, and non-aliasing for the duration of a single block execution.

/// Returns `true` when the host architecture supports the Cranelift native JIT.
#[must_use]
pub const fn is_native_jit_supported() -> bool {
    cfg!(any(target_arch = "x86_64", target_arch = "aarch64"))
}
