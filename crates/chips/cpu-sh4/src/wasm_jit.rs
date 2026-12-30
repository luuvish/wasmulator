// SPDX-License-Identifier: MIT
//! Stage 2A WebAssembly 1.0 MVP JIT [`BlockExecutor`] backend for Hitachi SH-4
//! backed by shared [`wasmulator_jit_wasm::BlockCodeCache`],
//! [`wasmulator_jit_wasm::WasmJitCompiler`],
//! [`wasmulator_jit_wasm::EmbeddedWasmRunner`], and
//! [`wasmulator_jit_wasm::IrReferenceRunner`].
//!
//! Lowers hot SH-4 basic blocks into `JitIrBlock` via
//! [`crate::jit_lower::lower_sh4_block_to_ir`], compiles and validates them as
//! WebAssembly 1.0 MVP binary modules (`\0asm\x01\0\0\0`), and executes them
//! with 100% bit-exact parity against Stage 1 [`DecodedBlockCache`] and
//! [`crate::InterpreterExecutor`], using deduplicated `dirty_pages` tracking.

#![cfg(feature = "jit-wasm")]

use core::fmt;

use alloc::boxed::Box;
use alloc::vec;

use wasmulator_jit_wasm::{
    BlockCodeCache, CacheProbe, CompiledWasmBlock, EmbeddedWasmRunner, IrReferenceRunner,
    JitCompileError, JitExecError, JitExecOutcome, JitIrBlock, JitStats, WasmBlockHost,
    WasmJitCompiler, CACHE_SLOTS, DEFAULT_HOT_THRESHOLD,
};

use crate::cache::{BlockExecutor, DecodedBlock, DecodedBlockCache, PAGE_MASK};
use crate::jit_lower::{
    invalidate_ir_range, is_direct_jit_mode, is_direct_jit_pc, jit_ctx_off, lower_sh4_block_to_ir,
    pack_state_to_ctx, unpack_ctx_to_state, Sh4BusAdapter, SH4_JIT_LAYOUT,
};
use crate::{BusSh4, Sh4State};

/// Combined runtime telemetry reported by [`Sh4WasmJitBackend`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct Sh4WasmJitStats {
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
    let ir = lower_sh4_block_to_ir(block)?;
    Some(WasmJitCompiler::compile(&ir, &SH4_JIT_LAYOUT))
}

/// Execute a lowered [`JitIrBlock`] directly through [`IrReferenceRunner`] against
/// `state` and `bus` (used for Stage 2A IR reference differential validation).
pub fn execute_ir_reference<B: BusSh4>(
    block: &JitIrBlock,
    state: &mut Sh4State,
    bus: &mut B,
    max_cycles: u32,
) -> Result<JitExecOutcome, JitExecError> {
    let mut ctx = [0u8; jit_ctx_off::SIZE];
    pack_state_to_ctx(state, &mut ctx);
    let mut adapter = Sh4BusAdapter { bus };
    let outcome =
        IrReferenceRunner::execute(block, &mut ctx, &SH4_JIT_LAYOUT, &mut adapter, max_cycles)?;
    unpack_ctx_to_state(&ctx, state);
    state.advance_cycles(outcome.cycles);
    Ok(outcome)
}

/// Stage 2A WebAssembly 1.0 MVP JIT [`BlockExecutor`] for Hitachi SH-4.
///
/// Parameterized by static-dispatch [`WasmBlockHost`] (defaulting to the
/// zero-`unsafe` built-in [`EmbeddedWasmRunner`]; browser Web Workers may
/// supply a host backed by `WebAssembly.Module`).
#[derive(Clone)]
pub struct Sh4WasmJitBackend<H: WasmBlockHost = EmbeddedWasmRunner> {
    wasm_cache: BlockCodeCache<H>,
    slot_cycles: Box<[u32]>,
    ir_fallback: DecodedBlockCache,
    ctx: [u8; jit_ctx_off::SIZE],
    last_icache_epoch: u64,
    last_tlb_epoch: u64,
    jit_hits: u64,
    ir_hits: u64,
}

impl<H: WasmBlockHost> fmt::Debug for Sh4WasmJitBackend<H> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Sh4WasmJitBackend")
            .field("jit_hits", &self.jit_hits)
            .field("ir_hits", &self.ir_hits)
            .field("wasm_stats", &self.wasm_cache.stats())
            .finish()
    }
}

impl<H: WasmBlockHost + Default> Default for Sh4WasmJitBackend<H> {
    fn default() -> Self {
        Self::new(H::default())
    }
}

impl<H: WasmBlockHost> Sh4WasmJitBackend<H> {
    /// Construct a new Stage 2A [`Sh4WasmJitBackend`] with [`DEFAULT_HOT_THRESHOLD`].
    pub fn new(host: H) -> Self {
        Self::with_hot_threshold(host, DEFAULT_HOT_THRESHOLD)
    }

    /// Construct a new Stage 2A [`Sh4WasmJitBackend`] with a custom hot-block
    /// promotion threshold (clamped to at least `1`).
    pub fn with_hot_threshold(host: H, hot_threshold: u32) -> Self {
        Self {
            wasm_cache: BlockCodeCache::with_hot_threshold(host, hot_threshold),
            slot_cycles: vec![0u32; CACHE_SLOTS].into_boxed_slice(),
            ir_fallback: DecodedBlockCache::new(),
            ctx: [0u8; jit_ctx_off::SIZE],
            last_icache_epoch: 0,
            last_tlb_epoch: 0,
            jit_hits: 0,
            ir_hits: 0,
        }
    }

    #[inline]
    pub const fn jit_hits(&self) -> u64 {
        self.jit_hits
    }

    #[inline]
    pub const fn ir_hits(&self) -> u64 {
        self.ir_hits
    }

    #[inline]
    pub const fn compilations(&self) -> u64 {
        self.wasm_cache.stats().blocks_compiled
    }

    #[inline]
    pub const fn wasm_stats(&self) -> JitStats {
        self.wasm_cache.stats()
    }

    #[inline]
    pub const fn stats(&self) -> Sh4WasmJitStats {
        Sh4WasmJitStats {
            jit_hits: self.jit_hits,
            ir_hits: self.ir_hits,
            wasm_cache: self.wasm_cache.stats(),
        }
    }

    #[inline]
    pub const fn code_cache(&self) -> &BlockCodeCache<H> {
        &self.wasm_cache
    }

    #[inline(always)]
    fn sync_epochs(&mut self, state: &Sh4State) {
        if state.icache_epoch != self.last_icache_epoch
            || state.mmu.tlb_epoch != self.last_tlb_epoch
        {
            self.last_icache_epoch = state.icache_epoch;
            self.last_tlb_epoch = state.mmu.tlb_epoch;
            self.ir_fallback.invalidate_all();
            self.wasm_cache.invalidate_all();
        }
    }
}

impl<H: WasmBlockHost + Default> BlockExecutor for Sh4WasmJitBackend<H> {
    fn execute_block<B: BusSh4>(
        &mut self,
        state: &mut Sh4State,
        bus: &mut B,
        max_cycles: u32,
    ) -> u32 {
        if max_cycles == 0 {
            return 0;
        }

        let mut elapsed = 0u32;

        while elapsed < max_cycles {
            // 1. O(1) SLEEP idle skipping.
            if state.sleeping {
                if state.has_deliverable_interrupt(bus) {
                    state.sleeping = false;
                } else {
                    let rem = max_cycles - elapsed;
                    let skip = match state.cycles_until_tmu_irq() {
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

            // 5. Compute exact cycle budget up to quantum end or next TMU underflow IRQ.
            let rem = max_cycles - elapsed;
            let budget = match state.cycles_until_tmu_irq() {
                Some(d) => rem.min(d),
                None => rem,
            };

            let start_pc = state.pc;
            let direct_mode = is_direct_jit_mode(state);

            // 6. Hot Stage 2A WASM-JIT loop (stays in `self.ctx` across chained hits).
            if direct_mode {
                let first_slot = BlockCodeCache::<H>::slot_index(start_pc);
                if self.wasm_cache.lookup(start_pc).is_some()
                    && self.slot_cycles[first_slot] <= budget
                {
                    pack_state_to_ctx(state, &mut self.ctx);
                    let mut jit_elapsed = 0u32;
                    let mut cur_pc = start_pc;
                    let mut yielded = false;

                    loop {
                        let rem_budget = budget - jit_elapsed;
                        let mut adapter = Sh4BusAdapter { bus };
                        let Some(Ok(outcome)) = self.wasm_cache.execute_cached(
                            cur_pc,
                            &mut self.ctx,
                            &SH4_JIT_LAYOUT,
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
                            if bus.external_irl() != 0 || bus.nmi_pending() {
                                break;
                            }
                        }

                        if outcome.cycles == 0 || jit_elapsed >= budget {
                            break;
                        }

                        if !is_direct_jit_pc(outcome.next_pc) {
                            break;
                        }

                        let next_rem = budget - jit_elapsed;
                        let next_slot = BlockCodeCache::<H>::slot_index(outcome.next_pc);
                        if self.wasm_cache.lookup(outcome.next_pc).is_some()
                            && self.slot_cycles[next_slot] <= next_rem
                        {
                            cur_pc = outcome.next_pc;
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
                }
            }

            // 7. Translate fetch PC; on misalignment or TLB fault, step_one raises exact fault.
            let Some(start_paddr) = DecodedBlockCache::translate_fetch(state, start_pc) else {
                let res = state.step_one(bus);
                elapsed = elapsed.saturating_add(res.cycles);
                if res.yielded || bus.should_yield() {
                    break;
                }
                continue;
            };

            let ir_idx = self.ir_fallback.lookup_or_decode(bus, start_pc, start_paddr);

            // Profile block hotness and compile via `wasmulator-jit-wasm` once threshold reached.
            if direct_mode {
                if let CacheProbe::PromoteNeeded = self.wasm_cache.probe_and_count(start_pc) {
                    match lower_sh4_block_to_ir(self.ir_fallback.slot(ir_idx)) {
                        Some(ir_block) => {
                            let max_block_cycles = ir_block.guest_cycles;
                            if let Ok(slot_idx) = self
                                .wasm_cache
                                .compile_and_insert(&ir_block, &SH4_JIT_LAYOUT)
                            {
                                self.slot_cycles[slot_idx] = max_block_cycles;
                                if max_block_cycles <= budget {
                                    continue;
                                }
                            }
                        }
                        None => {
                            self.wasm_cache.mark_rejected(start_pc);
                        }
                    }
                }
            }

            // 8. Stage 1 IR fallback with deduplicated `dirty_pages` (zero false invalidation storms).
            self.ir_hits = self.ir_hits.wrapping_add(1);
            let mut dirty_pages = [0u32; 16];
            let mut dirty_len = 0usize;
            let mut dirty_overflow = false;
            let (added, yielded) =
                self.ir_fallback
                    .run_decoded_slot_with_hook(ir_idx, state, bus, budget, |p| {
                        if !dirty_pages[..dirty_len].contains(&p) {
                            if dirty_len < dirty_pages.len() {
                                dirty_pages[dirty_len] = p;
                                dirty_len += 1;
                            } else {
                                dirty_overflow = true;
                            }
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
