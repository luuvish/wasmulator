// SPDX-License-Identifier: MIT
//! Clean-room Intel x86 (8086/8088, NEC V30, 80286, 80386DX) + 80387 x87 FPU
//! Tier 1 CPU chip crate (`wasmulator-cpu-x86`) for `wasmulator`.
//!
//! Designed for NEC PC-9801/PC-9821 (Phase 13) and future reuse across
//! WonderSwan V30MZ (Phase 18), IBM PC/MS-DOS, and Fujitsu FM Towns (Phase 19):
//! - `#![no_std]` (`extern crate alloc`), `#![forbid(unsafe_code)]`, zero `dyn`
//!   in hot execution loops.
//! - Full CPU lineage via [`CpuModel`]:
//!   - `I8086` / `I8088` (strict 8086 real-mode quirks)
//!   - `NecV30` (80186 + NEC V30 `0x0F` BCD string & bitfield extensions)
//!   - `I80286` (16-bit protected mode, GDT/LDT/IDT/TSS, gates, `LOADALL`, A20)
//!   - `I80386` (32-bit flat/segmented PM, 4 KiB hardware paging + TLB + `#PF`
//!     atomic restartability, Virtual-8086 mode, hardware TSS task switching,
//!     and complete pure-Rust 80387 x87 FPU)
//! - Multi-stage [`BlockExecutor`] architecture:
//!   - [`InterpreterExecutor`] — exact single-instruction reference executor
//!   - Stage 1 [`DecodedBlockCache`] — pre-decoded IR superblocks with O(1) 4 KiB
//!     physical page dirty-generation SMC invalidation and HLT/idle-loop fusion
//!   - Stage 2A `WasmJitExecutor` (`jit-wasm`) — `wasmulator-jit-wasm` WebAssembly JIT
//!   - Stage 2B `NativeJitExecutor` / `X86NativeJitBackend` (`native-jit`) — Cranelift
//!     `x86_64` / `aarch64` native JIT (`wasmulator-jit-native`)
//!   - [`jit_lower`] — linear-memory [`X86JitContext`] ABI layout + flat IR
//!     lowering helpers
//! - Compact deterministic `serde` [`X86Snapshot`] excluding host caches.

#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]

#[cfg(feature = "alloc")]
extern crate alloc;

pub mod alu;
pub mod bus;
pub mod cache;
pub mod decode;
pub mod disasm;
pub mod exec;
pub mod exec_0f;
pub mod exec_v30;
pub mod fpu;
pub mod fpu_math;
pub mod ir;
#[cfg(any(feature = "jit-wasm", feature = "native-jit"))]
pub(crate) mod jit_ir;
pub mod jit_lower;
pub mod mmu;
#[cfg(feature = "native-jit")]
pub mod native_jit;
pub mod state;
#[cfg(feature = "jit-wasm")]
pub mod wasm_jit;

pub use bus::X86Bus;
pub use cache::{BlockExecutor, DecodedBlockCache, InterpreterExecutor};
pub use decode::{decode_insn, insn_flag, pfx, DecodedInsn};
pub use disasm::{disassemble_at, disassemble_bytes, DisassembledInsn};
pub use exec::StepResult;
pub use fpu::{sw as fpu_sw, tag as fpu_tag, X87Fpu, X87Snapshot};
pub use fpu_math::{Ext80, FpuPrec, FpuRound};
pub use ir::{BlockKey, DecodedBlock, MAX_BLOCK_OPS, PAGE_MASK, PAGE_SHIFT};
#[cfg(any(feature = "jit-wasm", feature = "native-jit"))]
pub use jit_ir::X86_JIT_LAYOUT;
pub use jit_lower::{ctx_off, lower_single_insn, JitIrOp, JitWidth, X86JitContext};
#[cfg(feature = "alloc")]
pub use jit_lower::{lower_block_to_jit_ir, JitLoweredBlock};
pub use mmu::{CpuResult, GateDesc, TaskSwitchKind, X86Fault};
#[cfg(feature = "native-jit")]
pub use native_jit::{NativeJitExecutor, X86NativeJitStats};
pub use state::{
    cr0, eflags, exc, reg, seg, CpuModel, DescriptorTableReg, SegmentReg, SystemSegReg, TlbCache,
    X86Snapshot, X86State,
};
#[cfg(feature = "jit-wasm")]
pub use wasm_jit::WasmJitExecutor;

/// Cross-crate symmetry alias for Stage 2B Cranelift native JIT executor.
#[cfg(feature = "native-jit")]
pub type X86NativeJitBackend = NativeJitExecutor;

/// Type alias for Stage 1 x86 CPU using [`DecodedBlockCache`].
pub type X86Cpu = CpuX86<DecodedBlockCache>;

/// Type alias for Stage 2A x86 CPU using [`WasmJitExecutor`] backed by `wasmulator-jit-wasm`.
#[cfg(feature = "jit-wasm")]
pub type X86JitCpu = CpuX86<WasmJitExecutor>;

/// Type alias for Stage 2B x86 CPU using [`NativeJitExecutor`] backed by `wasmulator-jit-native` (Cranelift).
#[cfg(feature = "native-jit")]
pub type X86NativeJitCpu = CpuX86<NativeJitExecutor>;

/// Type alias for exact single-step reference x86 CPU using [`InterpreterExecutor`].
pub type X86InterpreterCpu = CpuX86<InterpreterExecutor>;

/// Top-level static-dispatch x86 CPU pairing architectural [`X86State`] with a
/// pluggable [`BlockExecutor`] (`InterpreterExecutor`, `DecodedBlockCache`, or
/// Wave 2 `jit-wasm`).
#[derive(Clone, Debug)]
pub struct CpuX86<E: BlockExecutor = DecodedBlockCache> {
    pub state: X86State,
    pub executor: E,
}

impl<E: BlockExecutor> CpuX86<E> {
    /// Construct and reset a new x86 CPU for `model`.
    pub fn new(model: CpuModel) -> Self {
        Self {
            state: X86State::new(model),
            executor: E::default(),
        }
    }

    /// Perform an architectural hardware reset and flush all cached blocks.
    pub fn reset(&mut self) {
        self.state.reset();
        self.executor.invalidate_all();
    }

    /// Execute one single architectural instruction directly through [`X86State::step_one`],
    /// invalidating any modified 4 KiB physical pages in the block cache.
    #[inline]
    pub fn step<B: X86Bus>(&mut self, bus: &mut B) -> StepResult {
        self.step_budgeted(bus, u32::MAX)
    }

    /// Execute one single architectural instruction within `max_cycles` (chunking long `REP`
    /// string instructions so hardware IRQs can preempt cleanly), invalidating any modified
    /// 4 KiB physical pages in the block cache.
    #[inline]
    pub fn step_budgeted<B: X86Bus>(&mut self, bus: &mut B, max_cycles: u32) -> StepResult {
        if self.state.has_dirty_pages() {
            self.flush_dirty_pages();
        }
        let res = self.state.step_one_budgeted(bus, max_cycles);
        self.flush_dirty_pages();
        res
    }

    /// Flush any SMC dirty pages accumulated on [`Self::state`] (e.g. via [`X86State::mark_smc_page`],
    /// [`X86State::mark_smc_range`], or [`X86State::mark_smc_all`]) into the active [`BlockExecutor`].
    #[inline]
    pub fn flush_dirty_pages(&mut self) {
        self.state.flush_smc_to(&mut self.executor);
    }

    /// Execute up to/at least `max_cycles` using the active [`BlockExecutor`].
    #[inline]
    pub fn step_block<B: X86Bus>(&mut self, bus: &mut B, max_cycles: u32) -> u32 {
        self.executor
            .execute_block(&mut self.state, bus, max_cycles)
    }

    /// Invalidate cached blocks on the 4 KiB physical page containing `phys_addr`
    /// (e.g., after DMA writes into guest RAM).
    #[inline]
    pub fn invalidate_page(&mut self, phys_addr: u32) {
        self.executor.invalidate_page(phys_addr);
    }

    /// Invalidate cached blocks overlapping physical range `[phys_addr, phys_addr + len)`.
    #[inline]
    pub fn invalidate_range(&mut self, phys_addr: u32, len: u32) {
        if len == 0 {
            return;
        }
        let first_page = phys_addr & !0xFFF;
        let last_page = phys_addr.saturating_add(len - 1) & !0xFFF;
        if (last_page.saturating_sub(first_page) >> 12) >= 16 {
            self.executor.invalidate_all();
            return;
        }
        let mut page = first_page;
        loop {
            self.executor.invalidate_page(page);
            if page == last_page {
                break;
            }
            page = page.wrapping_add(4096);
        }
    }

    /// Invalidate all cached blocks.
    #[inline]
    pub fn invalidate_all(&mut self) {
        self.executor.invalidate_all();
    }

    /// Capture a compact deterministic `serde` SaveState snapshot (excluding host caches).
    #[inline]
    pub fn snapshot(&self) -> X86Snapshot {
        self.state.snapshot()
    }

    /// Restore from a SaveState [`X86Snapshot`], flushing TLB and block caches cleanly.
    #[inline]
    pub fn restore(&mut self, snap: &X86Snapshot) {
        self.state.restore(snap);
        self.executor.invalidate_all();
    }

    #[inline]
    pub const fn state(&self) -> &X86State {
        &self.state
    }

    #[inline]
    pub fn state_mut(&mut self) -> &mut X86State {
        &mut self.state
    }

    #[inline]
    pub const fn executor(&self) -> &E {
        &self.executor
    }

    #[inline]
    pub fn executor_mut(&mut self) -> &mut E {
        &mut self.executor
    }

    #[inline]
    pub const fn cycles(&self) -> u64 {
        self.state.cycles
    }
}
