// SPDX-License-Identifier: MIT
//! Stage 2A WebAssembly 1.0 MVP JIT [`BlockExecutor`] backend for NEC VR4300i
//! backed by shared [`wasmulator_jit_wasm::BlockCodeCache`],
//! [`wasmulator_jit_wasm::WasmJitCompiler`],
//! [`wasmulator_jit_wasm::EmbeddedWasmRunner`], and
//! [`wasmulator_jit_wasm::IrReferenceRunner`].
//!
//! Lowers hot 32-bit and 64-bit VR4300i basic blocks into `JitIrBlock` via
//! [`crate::jit_lower::lower_vr4300_block_to_ir`], compiles and validates them
//! as WebAssembly 1.0 MVP binary modules (`\0asm\x01\0\0\0`), and executes
//! them with 100% bit-exact parity against Stage 1 [`DecodedBlockCache`] and
//! [`crate::InterpreterExecutor`].

#![cfg(feature = "jit-wasm")]

use core::fmt;

use alloc::boxed::Box;
use alloc::vec;

use wasmulator_jit_wasm::{
    BlockCodeCache, CacheProbe, CompiledWasmBlock, EmbeddedWasmRunner, IrReferenceRunner,
    JitCompileError, JitExecError, JitExecOutcome, JitIrBlock, JitStats, WasmBlockHost,
    WasmJitCompiler, CACHE_SLOTS, DEFAULT_HOT_THRESHOLD,
};

use crate::cache::{
    decode_block_into, BlockExecutor, DecodedBlock, DecodedBlockCache, PAGE_MASK,
};
use crate::cop0::PrivilegeMode;
use crate::jit_lower::{
    invalidate_ir_range, is_kseg01_pc, jit_ctx_off, lower_vr4300_block_to_ir, pack_state_to_ctx,
    unpack_ctx_to_state, Vr4300BusAdapter, VR4300_JIT_LAYOUT,
};
use crate::{BusVr4300, Vr4300State};

/// Combined runtime telemetry reported by [`Vr4300WasmJitBackend`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct Vr4300WasmJitStats {
    /// Total block executions served by compiled Stage 2A WASM modules.
    pub jit_hits: u64,
    /// Total block executions served by Stage 1 [`DecodedBlockCache`] fallback.
    pub ir_hits: u64,
    /// Underlying `wasmulator-jit-wasm` code cache statistics.
    pub wasm_cache: JitStats,
}

/// Compile a pre-decoded [`DecodedBlock`] to a validated WebAssembly 1.0 MVP module.
///
/// Returns `None` if the block is ineligible for JIT lowering.
pub fn compile_block_to_wasm(
    block: &DecodedBlock,
) -> Option<Result<CompiledWasmBlock, JitCompileError>> {
    let ir = lower_vr4300_block_to_ir(block)?;
    Some(WasmJitCompiler::compile(&ir, &VR4300_JIT_LAYOUT))
}

/// Execute a lowered [`JitIrBlock`] directly through [`IrReferenceRunner`] against
/// `state` and `bus` (used for Stage 2A IR reference differential validation).
pub fn execute_ir_reference<B: BusVr4300>(
    block: &JitIrBlock,
    state: &mut Vr4300State,
    bus: &mut B,
    max_cycles: u32,
) -> Result<JitExecOutcome, JitExecError> {
    let mut ctx = [0u8; jit_ctx_off::SIZE];
    pack_state_to_ctx(state, &mut ctx);
    let mut adapter = Vr4300BusAdapter { bus };
    let outcome = IrReferenceRunner::execute(block, &mut ctx, &VR4300_JIT_LAYOUT, &mut adapter, max_cycles)?;
    unpack_ctx_to_state(&ctx, state);
    state.advance_cycles(outcome.cycles);
    Ok(outcome)
}

/// Stage 2A WebAssembly 1.0 MVP JIT [`BlockExecutor`] for NEC VR4300i.
///
/// Parameterized by static-dispatch [`WasmBlockHost`] (defaulting to the
/// zero-`unsafe` built-in [`EmbeddedWasmRunner`]; browser Web Workers may
/// supply a host backed by `WebAssembly.Module`).
#[derive(Clone)]
pub struct Vr4300WasmJitBackend<H: WasmBlockHost = EmbeddedWasmRunner> {
    wasm_cache: BlockCodeCache<H>,
    /// Exact max cycle count for each direct-mapped slot in `wasm_cache`.
    slot_cycles: Box<[u32]>,
    ir_fallback: DecodedBlockCache,
    scratch_block: DecodedBlock,
    ctx: [u8; jit_ctx_off::SIZE],
    last_icache_epoch: u64,
    last_tlb_epoch: u64,
    jit_hits: u64,
    ir_hits: u64,
}

impl<H: WasmBlockHost> fmt::Debug for Vr4300WasmJitBackend<H> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Vr4300WasmJitBackend")
            .field("jit_hits", &self.jit_hits)
            .field("ir_hits", &self.ir_hits)
            .field("wasm_stats", &self.wasm_cache.stats())
            .finish()
    }
}

impl<H: WasmBlockHost + Default> Default for Vr4300WasmJitBackend<H> {
    fn default() -> Self {
        Self::new(H::default())
    }
}

impl<H: WasmBlockHost> Vr4300WasmJitBackend<H> {
    /// Construct a new Stage 2A [`Vr4300WasmJitBackend`] with [`DEFAULT_HOT_THRESHOLD`].
    pub fn new(host: H) -> Self {
        Self::with_hot_threshold(host, DEFAULT_HOT_THRESHOLD)
    }

    /// Construct a new Stage 2A [`Vr4300WasmJitBackend`] with a custom hot-block
    /// promotion threshold (clamped to at least `1`).
    pub fn with_hot_threshold(host: H, hot_threshold: u32) -> Self {
        Self {
            wasm_cache: BlockCodeCache::with_hot_threshold(host, hot_threshold),
            slot_cycles: vec![0u32; CACHE_SLOTS].into_boxed_slice(),
            ir_fallback: DecodedBlockCache::new(),
            scratch_block: DecodedBlock::empty(),
            ctx: [0u8; jit_ctx_off::SIZE],
            last_icache_epoch: 0,
            last_tlb_epoch: 0,
            jit_hits: 0,
            ir_hits: 0,
        }
    }

    /// Total block executions served by compiled Stage 2A WASM modules.
    #[inline]
    pub const fn jit_hits(&self) -> u64 {
        self.jit_hits
    }

    /// Total block executions served by Stage 1 IR fallback.
    #[inline]
    pub const fn ir_hits(&self) -> u64 {
        self.ir_hits
    }

    /// Total WebAssembly 1.0 modules compiled so far.
    #[inline]
    pub const fn compilations(&self) -> u64 {
        self.wasm_cache.stats().blocks_compiled
    }

    /// Underlying `wasmulator-jit-wasm` cache statistics snapshot.
    #[inline]
    pub const fn wasm_stats(&self) -> JitStats {
        self.wasm_cache.stats()
    }

    /// Combined Stage 2A runtime telemetry.
    #[inline]
    pub const fn stats(&self) -> Vr4300WasmJitStats {
        Vr4300WasmJitStats {
            jit_hits: self.jit_hits,
            ir_hits: self.ir_hits,
            wasm_cache: self.wasm_cache.stats(),
        }
    }

    /// Shared reference to the underlying [`BlockCodeCache`].
    #[inline]
    pub const fn code_cache(&self) -> &BlockCodeCache<H> {
        &self.wasm_cache
    }

    #[inline(always)]
    fn sync_epochs(&mut self, state: &Vr4300State) {
        if state.icache_epoch != self.last_icache_epoch
            || state.cop0.tlb_epoch != self.last_tlb_epoch
        {
            self.last_icache_epoch = state.icache_epoch;
            self.last_tlb_epoch = state.cop0.tlb_epoch;
            self.ir_fallback.invalidate_all();
            self.wasm_cache.invalidate_all();
        }
    }
}

impl<H: WasmBlockHost + Default> BlockExecutor for Vr4300WasmJitBackend<H> {
    fn execute_block<B: BusVr4300>(
        &mut self,
        state: &mut Vr4300State,
        bus: &mut B,
        max_cycles: u32,
    ) -> u32 {
        if max_cycles == 0 {
            return 0;
        }

        let mut elapsed = 0u32;

        while elapsed < max_cycles {
            // 1. O(1) halted idle cycle skipping.
            if state.halted {
                if state.cop0.interrupt_pending(bus.external_irq_mask()) {
                    state.halted = false;
                } else {
                    let rem = max_cycles - elapsed;
                    let skip = match state.cop0.cycles_until_timer_irq() {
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

            // 2. Sync I-cache & TLB epochs.
            self.sync_epochs(state);

            // 3. Complete pending delay slot if previous quantum ended mid-pair.
            if state.in_delay_slot {
                let res = state.step_one(bus);
                elapsed = elapsed.saturating_add(res.cycles);
                if let Some(span) = res.store {
                    let p0 = span.first_paddr & PAGE_MASK;
                    let p1 = span.last_paddr & PAGE_MASK;
                    self.invalidate_page(p0);
                    if p1 != p0 {
                        self.invalidate_page(p1);
                    }
                }
                self.sync_epochs(state);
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

            // 5. Compute exact cycle budget up to quantum end or next CP0 timer IRQ.
            let rem = max_cycles - elapsed;
            let budget = match state.cop0.cycles_until_timer_irq() {
                Some(d) => rem.min(d),
                None => rem,
            };

            let start_pc = state.pc;
            let kernel_kseg01 = matches!(state.cop0.privilege_mode(), PrivilegeMode::Kernel)
                && is_kseg01_pc(start_pc);

            // 6. Hot Stage 2A WASM-JIT execution loop (stays inside `self.ctx` across consecutive hits).
            if kernel_kseg01 {
                let start_pc32 = start_pc as u32;
                let first_slot_idx = BlockCodeCache::<H>::slot_index(start_pc32);
                if self.wasm_cache.lookup(start_pc32).is_some()
                    && self.slot_cycles[first_slot_idx] <= budget
                {
                    pack_state_to_ctx(state, &mut self.ctx);
                    let mut jit_elapsed = 0u32;
                    let mut cur_pc32 = start_pc32;
                    let mut yielded = false;

                    loop {
                        let rem_budget = budget - jit_elapsed;
                        let mut adapter = Vr4300BusAdapter { bus };
                        let Some(Ok(outcome)) = self.wasm_cache.execute_cached(
                            cur_pc32,
                            &mut self.ctx,
                            &VR4300_JIT_LAYOUT,
                            &mut adapter,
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
                            if bus.external_irq_mask() != 0 {
                                break;
                            }
                        }

                        // If the block exited at the exact same PC with 0 cycles (e.g., guarded
                        // TLB/misaligned load/store on instruction 0), break immediately to Stage 1!
                        if outcome.cycles == 0 || jit_elapsed >= budget {
                            break;
                        }

                        let next_pc64 = crate::mips::sext32(outcome.next_pc);
                        if !is_kseg01_pc(next_pc64) {
                            break;
                        }

                        let next_rem = budget - jit_elapsed;
                        let next_slot_idx = BlockCodeCache::<H>::slot_index(outcome.next_pc);
                        if self.wasm_cache.lookup(outcome.next_pc).is_some()
                            && self.slot_cycles[next_slot_idx] <= next_rem
                        {
                            cur_pc32 = outcome.next_pc;
                        } else {
                            break;
                        }
                    }

                    unpack_ctx_to_state(&self.ctx, state);
                    state.advance_cycles(jit_elapsed);
                    elapsed = elapsed.saturating_add(jit_elapsed);
                    if yielded {
                        break;
                    }
                    if jit_elapsed > 0 {
                        continue;
                    }
                    // If `jit_elapsed == 0` (immediate memory guard exit on op 0), fall through
                    // straight to Stage 1 IR below for this instruction!
                }
            }

            // 7. Translate fetch PC; if misaligned or TLB fault, step_one raises exact exception.
            let Some(start_paddr) = DecodedBlockCache::translate_fetch(&state.cop0, start_pc) else {
                let res = state.step_one(bus);
                elapsed = elapsed.saturating_add(res.cycles);
                if res.yielded || bus.should_yield() {
                    break;
                }
                continue;
            };

            let ir_idx = self.ir_fallback.lookup_or_decode(bus, start_pc, start_paddr);

            // Profile block hotness and compile via `wasmulator-jit-wasm` once threshold reached.
            if kernel_kseg01 {
                let start_pc32 = start_pc as u32;
                if let CacheProbe::PromoteNeeded = self.wasm_cache.probe_and_count(start_pc32) {
                    decode_block_into(bus, &mut self.scratch_block, start_pc, start_paddr, 0, 0);
                    match lower_vr4300_block_to_ir(&self.scratch_block) {
                        Some(ir_block) => {
                            let max_block_cycles = ir_block.guest_cycles;
                            if let Ok(slot_idx) = self
                                .wasm_cache
                                .compile_and_insert(&ir_block, &VR4300_JIT_LAYOUT)
                            {
                                self.slot_cycles[slot_idx] = max_block_cycles;
                                if max_block_cycles <= budget {
                                    continue;
                                }
                            }
                        }
                        None => {
                            self.wasm_cache.mark_rejected(start_pc32);
                        }
                    }
                }
            }

            // 8. Stage 1 IR fallback (cold blocks, partial-budget tails, COP0/TLB/FPU/syscalls).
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
                self.wasm_cache.invalidate_all();
            } else {
                for &p in dirty_pages.iter().take(dirty_len) {
                    self.wasm_cache.invalidate_page(p);
                }
            }
            self.sync_epochs(state);
            if yielded {
                break;
            }
        }

        elapsed
    }

    #[inline]
    fn invalidate_page(&mut self, phys_addr: u32) {
        self.ir_fallback.invalidate_page(phys_addr);
        self.wasm_cache.invalidate_page(phys_addr);
    }

    #[inline]
    fn invalidate_all(&mut self) {
        self.ir_fallback.invalidate_all();
        self.wasm_cache.invalidate_all();
    }
}
