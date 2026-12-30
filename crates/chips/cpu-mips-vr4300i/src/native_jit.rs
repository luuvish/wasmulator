// SPDX-License-Identifier: MIT
//! Stage 2B Native Cranelift JIT [`BlockExecutor`] backend for NEC VR4300i.
//!
//! Compiles the exact same [`wasmulator_jit_wasm::JitIrBlock`] produced by
//! [`crate::jit_lower::lower_vr4300_block_to_ir`] directly to native `x86_64` /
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

use crate::cache::{
    decode_block_into, BlockExecutor, DecodedBlock, DecodedBlockCache, PAGE_MASK,
};
use crate::cop0::PrivilegeMode;
use crate::jit_lower::{
    invalidate_ir_range, is_kseg01_pc, jit_ctx_off, lower_vr4300_block_to_ir, pack_state_to_ctx,
    unpack_ctx_to_state, Vr4300BusAdapter, VR4300_JIT_LAYOUT,
};
use crate::mips::sext32;
use crate::{BusVr4300, Vr4300State};

/// Combined runtime telemetry reported by [`Vr4300NativeJitBackend`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct Vr4300NativeJitStats {
    /// Total block executions served by Cranelift-compiled native machine code.
    pub jit_hits: u64,
    /// Total block executions served by Stage 1 [`DecodedBlockCache`] fallback.
    pub ir_hits: u64,
    /// Underlying `wasmulator-jit-native` code cache statistics.
    pub native_cache: NativeJitStats,
}

/// Stage 2B Native Cranelift JIT [`BlockExecutor`] for NEC VR4300i.
///
/// Cloning constructs a fresh empty native code cache with the same hot
/// threshold (compiled native caches are ephemeral and never serialized into
/// SaveStates).
pub struct Vr4300NativeJitBackend {
    native_cache: Option<NativeBlockCodeCache>,
    init_failed: bool,
    ir_fallback: DecodedBlockCache,
    scratch_block: DecodedBlock,
    ctx: [u8; jit_ctx_off::SIZE],
    hot_threshold: u32,
    last_icache_epoch: u64,
    last_tlb_epoch: u64,
    jit_hits: u64,
    ir_hits: u64,
}

impl Clone for Vr4300NativeJitBackend {
    fn clone(&self) -> Self {
        Self::with_hot_threshold(self.hot_threshold)
    }
}

impl fmt::Debug for Vr4300NativeJitBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Vr4300NativeJitBackend")
            .field("native_active", &self.native_cache.is_some())
            .field("hot_threshold", &self.hot_threshold)
            .field("jit_hits", &self.jit_hits)
            .field("ir_hits", &self.ir_hits)
            .field("native_stats", &self.native_stats())
            .finish()
    }
}

impl Default for Vr4300NativeJitBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl Vr4300NativeJitBackend {
    /// Construct a new Stage 2B [`Vr4300NativeJitBackend`] using [`DEFAULT_HOT_THRESHOLD`].
    #[must_use]
    pub fn new() -> Self {
        Self::with_hot_threshold(DEFAULT_HOT_THRESHOLD)
    }

    /// Construct a new Stage 2B [`Vr4300NativeJitBackend`] with a custom hot-block
    /// promotion threshold (clamped to at least `1`).
    #[must_use]
    pub fn with_hot_threshold(hot_threshold: u32) -> Self {
        Self {
            native_cache: None,
            init_failed: !is_native_jit_supported(),
            ir_fallback: DecodedBlockCache::new(),
            scratch_block: DecodedBlock::empty(),
            ctx: [0u8; jit_ctx_off::SIZE],
            hot_threshold: hot_threshold.max(1),
            last_icache_epoch: 0,
            last_tlb_epoch: 0,
            jit_hits: 0,
            ir_hits: 0,
        }
    }

    /// True if native Cranelift JIT is supported and active on this host.
    #[inline]
    #[must_use]
    pub const fn is_native_active(&self) -> bool {
        !self.init_failed
    }

    /// Lazily initialize the Cranelift [`NativeBlockCodeCache`] on first execution.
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

    /// Total block executions served by compiled Cranelift native machine code.
    #[inline]
    #[must_use]
    pub const fn jit_hits(&self) -> u64 {
        self.jit_hits
    }

    /// Total block executions served by Stage 1 IR fallback.
    #[inline]
    #[must_use]
    pub const fn ir_hits(&self) -> u64 {
        self.ir_hits
    }

    /// Total native Cranelift blocks compiled so far.
    #[inline]
    #[must_use]
    pub fn compilations(&self) -> u64 {
        self.native_stats().blocks_compiled
    }

    /// Underlying `wasmulator-jit-native` cache statistics snapshot.
    #[inline]
    #[must_use]
    pub fn native_stats(&self) -> NativeJitStats {
        self.native_cache
            .as_ref()
            .map_or_else(NativeJitStats::default, NativeBlockCodeCache::stats)
    }

    /// Combined Stage 2B telemetry.
    #[inline]
    #[must_use]
    pub fn stats(&self) -> Vr4300NativeJitStats {
        Vr4300NativeJitStats {
            jit_hits: self.jit_hits,
            ir_hits: self.ir_hits,
            native_cache: self.native_stats(),
        }
    }

    #[inline(always)]
    fn sync_epochs(&mut self, state: &Vr4300State) {
        if state.icache_epoch != self.last_icache_epoch
            || state.cop0.tlb_epoch != self.last_tlb_epoch
        {
            self.last_icache_epoch = state.icache_epoch;
            self.last_tlb_epoch = state.cop0.tlb_epoch;
            self.invalidate_all();
        }
    }
}

impl BlockExecutor for Vr4300NativeJitBackend {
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
        let _ = self.ensure_native_cache();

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

            // 5. Compute cycle budget up to quantum end or next CP0 timer IRQ.
            let rem = max_cycles - elapsed;
            let budget = match state.cop0.cycles_until_timer_irq() {
                Some(d) => rem.min(d),
                None => rem,
            };

            let start_pc = state.pc;
            let kernel_kseg01 = matches!(state.cop0.privilege_mode(), PrivilegeMode::Kernel)
                && is_kseg01_pc(start_pc);

            // 6. Hot native Cranelift execution loop.
            if kernel_kseg01 {
                let start_pc32 = start_pc as u32;
                if let Some(cache) = self.native_cache.as_mut() {
                    if let Some((first_slot, first_cycles, _)) = cache.lookup_slot(start_pc32) {
                        if first_cycles <= budget {
                            pack_state_to_ctx(state, &mut self.ctx);
                            let mut jit_elapsed = 0u32;
                            let mut cur_slot = first_slot;
                            let mut yielded = false;

                            loop {
                                let rem_budget = budget - jit_elapsed;
                                let mut adapter = Vr4300BusAdapter { bus };
                                let Ok(outcome) = cache.execute_slot(
                                    cur_slot,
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

                                if outcome.cycles == 0 || jit_elapsed >= budget {
                                    break;
                                }

                                let next_pc64 = sext32(outcome.next_pc);
                                if !is_kseg01_pc(next_pc64) {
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

            // Profile block hotness and compile via Cranelift once threshold is reached.
            if kernel_kseg01 {
                let start_pc32 = start_pc as u32;
                if let Some(cache) = self.native_cache.as_mut() {
                    if let NativeCacheProbe::PromoteNeeded = cache.probe_and_count(start_pc32) {
                        decode_block_into(bus, &mut self.scratch_block, start_pc, start_paddr, 0, 0);
                        match lower_vr4300_block_to_ir(&self.scratch_block) {
                            Some(ir_block) => {
                                let max_block_cycles = ir_block.guest_cycles;
                                if cache
                                    .compile_and_insert(&ir_block, &VR4300_JIT_LAYOUT)
                                    .is_ok()
                                    && max_block_cycles <= budget
                                {
                                    continue;
                                }
                            }
                            None => {
                                cache.mark_rejected(start_pc32);
                            }
                        }
                    }
                }
            }

            // 8. Stage 1 IR fallback.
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
                if let Some(cache) = self.native_cache.as_mut() {
                    cache.invalidate_all();
                }
            } else if let Some(cache) = self.native_cache.as_mut() {
                for &p in dirty_pages.iter().take(dirty_len) {
                    cache.invalidate_page(p);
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
