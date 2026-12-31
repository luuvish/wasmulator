// SPDX-License-Identifier: MIT
//! Stage 2B Native Cranelift JIT [`BlockExecutor`] backend for Hitachi SH-2.
//!
//! Compiles the exact same [`wasmulator_jit_wasm::JitIrBlock`] produced by
//! [`crate::jit_lower::lower_sh2_block_to_ir`] directly to native `x86_64` /
//! `aarch64` machine code via [`wasmulator_jit_native::NativeBlockCodeCache`].
//!
//! Preserves `#![forbid(unsafe_code)]` across the entire `wasmulator-cpu-sh2` crate.

#![cfg(feature = "native-jit")]

use core::fmt;

use wasmulator_jit_native::{
    is_native_jit_supported, NativeBlockCodeCache, NativeCacheProbe, NativeJitStats, CACHE_SLOTS,
    DEFAULT_HOT_THRESHOLD,
};

use crate::cache::{
    normalize_phys_addr, normalize_phys_range, normalize_phys_subpage, translate_fetch_pc,
    BlockExecutor, ChainPolicy, DecodedBlockCache,
};
use crate::jit_lower::{
    invalidate_ir_range, is_direct_jit_mode, is_direct_jit_pc, jit_ctx_off, lower_sh2_block_to_ir,
    pack_state_to_ctx, unpack_ctx_to_state, Sh2BusAdapter, SH2_JIT_LAYOUT,
};
use crate::{Sh2Bus, Sh2State};

/// Combined runtime telemetry reported by [`Sh2NativeJitBackend`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct Sh2NativeJitStats {
    /// Total block executions served by Cranelift-compiled native machine code.
    pub jit_hits: u64,
    /// Total block executions served by Stage 1 [`DecodedBlockCache`] fallback.
    pub ir_hits: u64,
    /// Underlying `wasmulator-jit-native` code cache statistics.
    pub native_cache: NativeJitStats,
}

/// Maximum exponential backoff skip count for compiled slots that exit at 0 cycles
/// (e.g. tight on-chip peripheral or scratchpad polling loops).
const MAX_ZERO_CYCLE_BAIL_BACKOFF: u16 = 1024;

/// Stage 2B Native Cranelift JIT [`BlockExecutor`] for Hitachi SH-2 (SH7604).
pub struct Sh2NativeJitBackend {
    native_cache: Option<NativeBlockCodeCache>,
    init_failed: bool,
    ir_fallback: DecodedBlockCache,
    ctx: [u8; jit_ctx_off::SIZE],
    /// Per-slot `(remaining_skip, current_limit)` exponential backoff for 0-cycle guard exits.
    bail_backoff: Box<[(u16, u16)]>,
    has_bail_backoff: bool,
    hot_threshold: u32,
    last_icache_epoch: u64,
    jit_hits: u64,
    ir_hits: u64,
}

impl Clone for Sh2NativeJitBackend {
    fn clone(&self) -> Self {
        Self::with_hot_threshold(self.hot_threshold)
    }
}

impl fmt::Debug for Sh2NativeJitBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Sh2NativeJitBackend")
            .field("native_active", &self.native_cache.is_some())
            .field("hot_threshold", &self.hot_threshold)
            .field("jit_hits", &self.jit_hits)
            .field("ir_hits", &self.ir_hits)
            .field("native_stats", &self.native_stats())
            .finish()
    }
}

impl Default for Sh2NativeJitBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl Sh2NativeJitBackend {
    /// Construct a new Stage 2B [`Sh2NativeJitBackend`] using [`DEFAULT_HOT_THRESHOLD`].
    #[must_use]
    pub fn new() -> Self {
        Self::with_hot_threshold(DEFAULT_HOT_THRESHOLD)
    }

    /// Construct a new Stage 2B [`Sh2NativeJitBackend`] with a custom hot-block
    /// promotion threshold (clamped to at least `1`).
    #[must_use]
    pub fn with_hot_threshold(hot_threshold: u32) -> Self {
        Self {
            native_cache: None,
            init_failed: !is_native_jit_supported(),
            ir_fallback: DecodedBlockCache::new(),
            ctx: [0u8; jit_ctx_off::SIZE],
            bail_backoff: vec![(0u16, 0u16); CACHE_SLOTS].into_boxed_slice(),
            has_bail_backoff: false,
            hot_threshold: hot_threshold.max(1),
            last_icache_epoch: 0,
            jit_hits: 0,
            ir_hits: 0,
        }
    }

    #[inline]
    fn clear_bail_backoff(&mut self) {
        if self.has_bail_backoff {
            self.bail_backoff.fill((0, 0));
            self.has_bail_backoff = false;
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
    pub fn stats(&self) -> Sh2NativeJitStats {
        Sh2NativeJitStats {
            jit_hits: self.jit_hits,
            ir_hits: self.ir_hits,
            native_cache: self.native_stats(),
        }
    }

    #[inline]
    #[must_use]
    pub fn has_compiled_block(&self, pc: u32) -> bool {
        self.native_cache
            .as_ref()
            .is_some_and(|cache| cache.lookup_slot(pc).is_some())
    }

    /// Invalidate Stage 1 IR and compiled Cranelift native blocks overlapping the
    /// physical 64-byte sub-page containing `phys_addr`.
    ///
    /// Uses per-4 KiB-page 64-byte sub-page occupancy bitmasks (`code_lines_mask: u64`)
    /// so writes to disjoint data sub-pages on a mixed code+data page (e.g. `0x0600_3940`)
    /// never evict compiled JIT blocks on another sub-page (e.g. `0x0600_38C4`).
    #[inline]
    pub fn invalidate_subpage(&mut self, phys_addr: u32) {
        let lo = normalize_phys_subpage(phys_addr);
        self.ir_fallback.invalidate_subpage(lo);
        if let Some(cache) = self.native_cache.as_mut() {
            cache.invalidate_range(lo, lo | 63);
        }
    }

    /// Synchronizes `last_icache_epoch` with `state.icache_epoch` without wiping
    /// clean ROM/RAM Cranelift native blocks on routine `CCR.CP` data-cache purges.
    #[inline(always)]
    fn sync_epochs(&mut self, state: &Sh2State) {
        if state.icache_epoch != self.last_icache_epoch {
            self.last_icache_epoch = state.icache_epoch;
        }
    }
}

impl BlockExecutor for Sh2NativeJitBackend {
    fn execute_block<B: Sh2Bus>(
        &mut self,
        state: &mut Sh2State,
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
                    let skip = match state.cycles_until_timer_irq() {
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

            // 2. Sync `CCR.CP` / address-array epochs.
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
            if let Some((cyc, span)) = state.check_pending_interrupt(bus) {
                elapsed = elapsed.saturating_add(cyc);
                if let Some(s) = span {
                    self.ir_fallback
                        .invalidate_range(s.first_paddr, s.last_paddr);
                    if let Some(cache) = self.native_cache.as_mut() {
                        cache.invalidate_range(s.first_paddr, s.last_paddr);
                    }
                }
                if bus.should_yield() {
                    break;
                }
                continue;
            }

            // 5. Compute exact cycle budget up to quantum end or next FRT/WDT IRQ.
            let rem = max_cycles - elapsed;
            let budget = match state.cycles_until_timer_irq() {
                Some(d) => rem.min(d),
                None => rem,
            };

            let start_pc = state.pc;
            let direct_mode = is_direct_jit_mode(state);
            let mut jit_backoff = false;

            // 6. Hot native Cranelift execution loop.
            if direct_mode {
                if let Some(cache) = self.native_cache.as_mut() {
                    if let Some((first_slot, first_cycles, _)) = cache.lookup_slot(start_pc) {
                        let skip_rem = self.bail_backoff[first_slot].0;
                        if skip_rem > 0 {
                            self.bail_backoff[first_slot].0 = skip_rem - 1;
                            jit_backoff = true;
                        } else if first_cycles <= budget {
                            let imask = state.imask();
                            pack_state_to_ctx(state, &mut self.ctx);
                            let mut jit_elapsed = 0u32;
                            let mut cur_slot = first_slot;
                            let mut yielded = false;

                            loop {
                                let rem_budget = budget - jit_elapsed;
                                let outcome = {
                                    let mut adapter = Sh2BusAdapter {
                                        cache: &mut state.cache,
                                        bus,
                                    };
                                    match cache.execute_slot(
                                        cur_slot,
                                        &mut self.ctx,
                                        &SH2_JIT_LAYOUT,
                                        &mut adapter,
                                        rem_budget,
                                    ) {
                                        Ok(o) => o,
                                        Err(_) => break,
                                    }
                                };

                                if outcome.cycles == 0 {
                                    // Guard failed on op 0 (e.g. on-chip peripheral or scratchpad
                                    // access): exponentially back off to avoid FFI/ctx thrashing.
                                    let prev_lim = self.bail_backoff[cur_slot].1;
                                    let next_lim = prev_lim
                                        .saturating_mul(2)
                                        .clamp(2, MAX_ZERO_CYCLE_BAIL_BACKOFF);
                                    self.bail_backoff[cur_slot] = (next_lim, next_lim);
                                    self.has_bail_backoff = true;
                                    if jit_elapsed == 0 {
                                        jit_backoff = true;
                                    }
                                    break;
                                }

                                jit_elapsed = jit_elapsed.saturating_add(outcome.cycles);
                                self.jit_hits = self.jit_hits.wrapping_add(1);
                                if self.bail_backoff[cur_slot].1 != 0 {
                                    self.bail_backoff[cur_slot] = (0, 0);
                                }

                                if outcome.wrote_memory {
                                    if (outcome.write_min ^ outcome.write_max) >= 0x2000_0000 {
                                        self.ir_fallback.invalidate_all();
                                        cache.invalidate_all();
                                    } else {
                                        let pmin = outcome.write_min & 0x1FFF_FFFF;
                                        let pmax = outcome.write_max & 0x1FFF_FFFF;
                                        if outcome.write_min >= 0x2000_0000 {
                                            cache.invalidate_range(pmin, pmax);
                                        }
                                        invalidate_ir_range(&mut self.ir_fallback, pmin, pmax);
                                    }
                                    if bus.should_yield() {
                                        yielded = true;
                                        break;
                                    }
                                    if bus.nmi_pending()
                                        || bus.external_irq().is_some_and(|(lvl, _)| lvl > imask)
                                    {
                                        break;
                                    }
                                }

                                if jit_elapsed >= budget {
                                    break;
                                }

                                if !is_direct_jit_pc(outcome.next_pc) {
                                    break;
                                }

                                let next_rem = budget - jit_elapsed;
                                match cache.lookup_slot(outcome.next_pc) {
                                    Some((next_slot, next_cycles, _))
                                        if next_cycles <= next_rem
                                            && self.bail_backoff[next_slot].0 == 0 =>
                                    {
                                        cur_slot = next_slot;
                                    }
                                    _ => break,
                                }
                            }

                            if jit_elapsed > 0 {
                                unpack_ctx_to_state(&self.ctx, state);
                                state.advance_cycles(jit_elapsed);
                                elapsed = elapsed.saturating_add(jit_elapsed);
                                if yielded {
                                    break;
                                }
                                continue;
                            }
                            if yielded {
                                break;
                            }
                        }
                    }
                }
            }

            // 7. Resolve fetch PC; on misalignment/invalid area, step_one raises Address Error.
            let Some(start_paddr) = translate_fetch_pc(start_pc) else {
                let res = state.step_one(bus);
                elapsed = elapsed.saturating_add(res.cycles);
                if let Some(span) = res.store {
                    self.ir_fallback
                        .invalidate_range(span.first_paddr, span.last_paddr);
                    if let Some(cache) = self.native_cache.as_mut() {
                        cache.invalidate_range(span.first_paddr, span.last_paddr);
                    }
                }
                if res.yielded || bus.should_yield() {
                    break;
                }
                continue;
            };

            let ir_idx = self
                .ir_fallback
                .lookup_or_decode(bus, &state.cache, start_pc, start_paddr);

            let first_op_jit = self
                .ir_fallback
                .slot(ir_idx)
                .ops()
                .first()
                .is_some_and(|op| op.is_jit_supported());

            // Profile hotness and compile via Cranelift once threshold is reached.
            if direct_mode && !jit_backoff && first_op_jit {
                if let Some(cache) = self.native_cache.as_mut() {
                    if let NativeCacheProbe::PromoteNeeded = cache.probe_and_count(start_pc) {
                        let decoded = self.ir_fallback.slot(ir_idx);
                        let code_start_off = (decoded.start_paddr() & 0xFFF) as u16;
                        let code_len_bytes = (decoded.len() as u16).saturating_mul(2);
                        match lower_sh2_block_to_ir(decoded) {
                            Some(ir_block) => {
                                let max_block_cycles = ir_block.guest_cycles;
                                if let Ok(slot_idx) = cache.compile_and_insert_span(
                                    &ir_block,
                                    &SH2_JIT_LAYOUT,
                                    code_start_off,
                                    code_len_bytes,
                                ) {
                                    self.bail_backoff[slot_idx] = (0, 0);
                                    if max_block_cycles <= budget {
                                        continue;
                                    }
                                }
                            }
                            None => {
                                cache.mark_rejected(start_pc);
                            }
                        }
                    }
                }
            }

            // 8. Stage 1 IR fallback using inline fast-path + exact byte-range SMC hook.
            self.ir_hits = self.ir_hits.wrapping_add(1);
            let native_cache = &mut self.native_cache;
            let (added, yielded) = if direct_mode {
                let policy = if jit_backoff || !first_op_jit {
                    ChainPolicy::SelfOnly(start_pc)
                } else {
                    ChainPolicy::SingleBlock
                };
                self.ir_fallback.run_chained_with_hook(
                    state,
                    bus,
                    ir_idx,
                    budget,
                    policy,
                    |span| {
                        if let Some(cache) = native_cache.as_mut() {
                            cache.invalidate_range(span.first_paddr, span.last_paddr);
                        }
                    },
                )
            } else {
                self.ir_fallback
                    .run_decoded_slot_with_hook(ir_idx, state, bus, budget, |span| {
                        if let Some(cache) = native_cache.as_mut() {
                            cache.invalidate_range(span.first_paddr, span.last_paddr);
                        }
                    })
            };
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
        let p = normalize_phys_addr(phys_addr);
        self.ir_fallback.invalidate_page(p);
        if let Some(cache) = self.native_cache.as_mut() {
            cache.invalidate_page(p);
        }
    }

    #[inline]
    fn invalidate_subpage(&mut self, phys_addr: u32) {
        Sh2NativeJitBackend::invalidate_subpage(self, phys_addr);
    }

    #[inline]
    fn invalidate_range(&mut self, min: u32, max: u32) {
        let (pmin, pmax) = normalize_phys_range(min, max);
        self.ir_fallback.invalidate_range(pmin, pmax);
        if let Some(cache) = self.native_cache.as_mut() {
            cache.invalidate_range(pmin, pmax);
        }
    }

    #[inline]
    fn invalidate_all(&mut self) {
        self.clear_bail_backoff();
        self.ir_fallback.invalidate_all();
        if let Some(cache) = self.native_cache.as_mut() {
            cache.invalidate_all();
        }
    }
}
