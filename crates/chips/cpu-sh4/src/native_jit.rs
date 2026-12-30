// SPDX-License-Identifier: MIT
//! Stage 2B Native Cranelift JIT [`BlockExecutor`] backend for Hitachi SH-4.
//!
//! Compiles the exact same [`wasmulator_jit_wasm::JitIrBlock`] produced by
//! [`crate::jit_lower::lower_sh4_block_to_ir`] directly to native `x86_64` /
//! `aarch64` machine code via [`wasmulator_jit_native::NativeBlockCodeCache`].
//!
//! All `unsafe` executable-memory management remains strictly encapsulated
//! inside `crates/core/jit-native`; this crate preserves `#![forbid(unsafe_code)]`.

#![cfg(feature = "native-jit")]

use core::fmt;

use wasmulator_jit_native::{
    is_native_jit_supported, NativeBlockCodeCache, NativeCacheProbe, NativeJitStats,
    DEFAULT_HOT_THRESHOLD,
};

use crate::cache::{BlockExecutor, DecodedBlockCache};
use crate::jit_lower::{
    invalidate_ir_range, is_direct_jit_mode, is_direct_jit_pc, jit_ctx_off, lower_sh4_block_to_ir,
    pack_state_to_ctx, unpack_ctx_to_state, Sh4BusAdapter, SH4_JIT_LAYOUT,
};
use crate::{BusSh4, Sh4State};

/// Combined runtime telemetry reported by [`Sh4NativeJitBackend`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct Sh4NativeJitStats {
    /// Total block executions served by Cranelift-compiled native machine code.
    pub jit_hits: u64,
    /// Total block executions served by Stage 1 [`DecodedBlockCache`] fallback.
    pub ir_hits: u64,
    /// Underlying `wasmulator-jit-native` code cache statistics.
    pub native_cache: NativeJitStats,
}

/// Stage 2B Native Cranelift JIT [`BlockExecutor`] for Hitachi SH-4.
///
/// Cloning constructs a fresh empty native code cache with the same hot
/// threshold (compiled native caches are ephemeral and never serialized into
/// SaveStates).
pub struct Sh4NativeJitBackend {
    native_cache: Option<NativeBlockCodeCache>,
    init_failed: bool,
    ir_fallback: DecodedBlockCache,
    ctx: [u8; jit_ctx_off::SIZE],
    hot_threshold: u32,
    last_icache_epoch: u64,
    last_tlb_epoch: u64,
    jit_hits: u64,
    ir_hits: u64,
}

impl Clone for Sh4NativeJitBackend {
    fn clone(&self) -> Self {
        Self::with_hot_threshold(self.hot_threshold)
    }
}

impl fmt::Debug for Sh4NativeJitBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Sh4NativeJitBackend")
            .field("native_active", &self.native_cache.is_some())
            .field("hot_threshold", &self.hot_threshold)
            .field("jit_hits", &self.jit_hits)
            .field("ir_hits", &self.ir_hits)
            .field("native_stats", &self.native_stats())
            .finish()
    }
}

impl Default for Sh4NativeJitBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl Sh4NativeJitBackend {
    /// Construct a new Stage 2B [`Sh4NativeJitBackend`] using [`DEFAULT_HOT_THRESHOLD`].
    #[must_use]
    pub fn new() -> Self {
        Self::with_hot_threshold(DEFAULT_HOT_THRESHOLD)
    }

    /// Construct a new Stage 2B [`Sh4NativeJitBackend`] with a custom hot-block
    /// promotion threshold (clamped to at least `1`).
    #[must_use]
    pub fn with_hot_threshold(hot_threshold: u32) -> Self {
        Self {
            native_cache: None,
            init_failed: !is_native_jit_supported(),
            ir_fallback: DecodedBlockCache::new(),
            ctx: [0u8; jit_ctx_off::SIZE],
            hot_threshold: hot_threshold.max(1),
            last_icache_epoch: 0,
            last_tlb_epoch: 0,
            jit_hits: 0,
            ir_hits: 0,
        }
    }

    #[inline]
    #[must_use]
    pub const fn is_native_active(&self) -> bool {
        !self.init_failed
    }

    #[inline]
    fn ensure_native_cache(&mut self) -> Option<&mut NativeBlockCodeCache> {
        if self.init_failed {
            return None;
        }
        if self.native_cache.is_none() {
            match NativeBlockCodeCache::with_hot_threshold(self.hot_threshold) {
                Ok(cache) => self.native_cache = Some(cache),
                Err(_) => {
                    self.init_failed = true;
                    return None;
                }
            }
        }
        self.native_cache.as_mut()
    }

    #[inline]
    #[must_use]
    pub const fn jit_hits(&self) -> u64 {
        self.jit_hits
    }

    #[inline]
    #[must_use]
    pub const fn ir_hits(&self) -> u64 {
        self.ir_hits
    }

    #[inline]
    #[must_use]
    pub fn compilations(&self) -> u64 {
        self.native_stats().blocks_compiled
    }

    #[inline]
    #[must_use]
    pub fn native_stats(&self) -> NativeJitStats {
        self.native_cache
            .as_ref()
            .map_or_else(NativeJitStats::default, NativeBlockCodeCache::stats)
    }

    #[inline]
    #[must_use]
    pub fn stats(&self) -> Sh4NativeJitStats {
        Sh4NativeJitStats {
            jit_hits: self.jit_hits,
            ir_hits: self.ir_hits,
            native_cache: self.native_stats(),
        }
    }

    #[inline(always)]
    fn sync_epochs(&mut self, state: &Sh4State) {
        if state.icache_epoch != self.last_icache_epoch
            || state.mmu.tlb_epoch != self.last_tlb_epoch
        {
            self.last_icache_epoch = state.icache_epoch;
            self.last_tlb_epoch = state.mmu.tlb_epoch;
            self.invalidate_all();
        }
    }
}

impl BlockExecutor for Sh4NativeJitBackend {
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
        let _ = self.ensure_native_cache();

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
                    self.ir_fallback
                        .invalidate_range(span.first_paddr, span.last_paddr);
                    if let Some(cache) = self.native_cache.as_mut() {
                        cache.invalidate_range(span.first_paddr, span.last_paddr);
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

            // 5. Compute cycle budget up to quantum end or next TMU underflow IRQ.
            let rem = max_cycles - elapsed;
            let budget = match state.cycles_until_tmu_irq() {
                Some(d) => rem.min(d),
                None => rem,
            };

            let start_pc = state.pc;
            let direct_mode = is_direct_jit_mode(state);

            // 6. Hot native Cranelift execution loop.
            if direct_mode {
                if let Some(cache) = self.native_cache.as_mut() {
                    if let Some((first_slot, first_cycles, _)) = cache.lookup_slot(start_pc) {
                        if first_cycles <= budget {
                            pack_state_to_ctx(state, &mut self.ctx);
                            let mut jit_elapsed = 0u32;
                            let mut cur_slot = first_slot;
                            let mut yielded = false;

                            loop {
                                let rem_budget = budget - jit_elapsed;
                                let mut adapter = Sh4BusAdapter { bus };
                                let Ok(outcome) = cache.execute_slot(
                                    cur_slot,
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
                                match cache.lookup_slot(outcome.next_pc) {
                                    Some((next_slot, next_cycles, _))
                                        if next_cycles <= next_rem =>
                                    {
                                        cur_slot = next_slot;
                                    }
                                    _ => break,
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

            // Profile block hotness and compile via Cranelift once threshold is reached.
            // Skip blocks starting with an unsupported op (e.g. FPU/privileged) so they
            // never churn JIT cache slot counters; blocks with a supported prefix still promote.
            if direct_mode
                && self
                    .ir_fallback
                    .slot(ir_idx)
                    .ops()
                    .first()
                    .is_some_and(|op| op.is_jit_supported())
            {
                if let Some(cache) = self.native_cache.as_mut() {
                    if let NativeCacheProbe::PromoteNeeded = cache.probe_and_count(start_pc) {
                        let decoded = self.ir_fallback.slot(ir_idx);
                        let code_start_off = (decoded.start_paddr() & 0xFFF) as u16;
                        let code_len_bytes = (decoded.len() as u16).saturating_mul(2);
                        match lower_sh4_block_to_ir(decoded) {
                            Some(ir_block) => {
                                let max_block_cycles = ir_block.guest_cycles;
                                if cache
                                    .compile_and_insert_span(
                                        &ir_block,
                                        &SH4_JIT_LAYOUT,
                                        code_start_off,
                                        code_len_bytes,
                                    )
                                    .is_ok()
                                    && max_block_cycles <= budget
                                {
                                    continue;
                                }
                            }
                            None => {
                                cache.mark_rejected(start_pc);
                            }
                        }
                    }
                }
            }

            // 8. Stage 1 IR fallback with direct byte-exact SMC invalidation (zero overflow / false arena resets).
            self.ir_hits = self.ir_hits.wrapping_add(1);
            let native_cache = &mut self.native_cache;
            let (added, yielded) =
                self.ir_fallback
                    .run_decoded_slot_with_hook(ir_idx, state, bus, budget, |span| {
                        if let Some(cache) = native_cache.as_mut() {
                            cache.invalidate_range(span.first_paddr, span.last_paddr);
                        }
                    });
            elapsed = elapsed.saturating_add(added);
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
        if let Some(cache) = self.native_cache.as_mut() {
            cache.invalidate_page(phys_addr);
        }
    }

    #[inline]
    fn invalidate_all(&mut self) {
        self.ir_fallback.invalidate_all();
        if let Some(cache) = self.native_cache.as_mut() {
            cache.invalidate_all();
        }
    }
}
