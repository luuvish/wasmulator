// SPDX-License-Identifier: MIT
//! Stage 2B Native Cranelift JIT [`BlockExecutor`] backend (`NativeJitExecutor`)
//! for Intel x86 (`8086`/`8088`, NEC V30/V30MZ, `80286`, `80386DX`).
//!
//! Compiles the exact same [`wasmulator_jit_native::JitIrBlock`] produced by
//! [`crate::jit_ir::lower_decoded_block_to_jit_ir`] directly to native
//! `x86_64` / `aarch64` machine code via [`wasmulator_jit_native::NativeBlockCodeCache`].
//!
//! All `unsafe` executable-memory management and C-ABI invocation remain
//! strictly encapsulated inside `crates/core/jit-native`; this crate preserves
//! `#![forbid(unsafe_code)]` unconditionally.

#![cfg(feature = "native-jit")]

use core::fmt;

use wasmulator_jit_native::{
    is_native_jit_supported, NativeBlockCodeCache, NativeCacheProbe, NativeJitStats, CACHE_SLOTS,
    DEFAULT_HOT_THRESHOLD,
};

use crate::bus::X86Bus;
use crate::cache::{BlockExecutor, DecodedBlockCache};
use crate::ir::{BlockKey, PAGE_MASK};
use crate::jit_ir::{
    effective_seg_limit, lower_decoded_block_to_jit_ir, pack_state_to_ctx,
    segments_eligible_for_jit, unpack_ctx_to_state, JitSlotMeta, X86JitBusAdapter, X86_JIT_LAYOUT,
};
use crate::jit_lower::ctx_off;
use crate::state::{eflags, seg, X86State};

/// Maximum exponential backoff skip count for compiled slots that exit at 0 cycles
/// (e.g. a leading memory guard that repeatedly falls back to Stage 1).
const MAX_ZERO_CYCLE_BAIL_BACKOFF: u16 = 256;

/// Combined runtime telemetry reported by [`NativeJitExecutor`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct X86NativeJitStats {
    /// Total block executions served by Cranelift-compiled native machine code.
    pub jit_hits: u64,
    /// Total block executions served by Stage 1 [`DecodedBlockCache`] fallback.
    pub ir_hits: u64,
    /// Underlying `wasmulator-jit-native` code cache statistics.
    pub native_cache: NativeJitStats,
}

/// Stage 2B Native Cranelift JIT [`BlockExecutor`] for [`crate::CpuX86`].
///
/// Cloning constructs a fresh empty native code cache with the same hot-block
/// threshold and enabled flag (compiled native caches are ephemeral host state
/// and are never serialized into SaveStates).
pub struct NativeJitExecutor {
    stage1: DecodedBlockCache,
    native_cache: Option<NativeBlockCodeCache>,
    init_failed: bool,
    slot_meta: Box<[JitSlotMeta]>,
    bail_backoff: Box<[(u16, u16)]>,
    has_bail_backoff: bool,
    ctx_buf: [u8; ctx_off::SIZE],
    hot_threshold: u32,
    enabled: bool,
    last_mode_key: u32,
    jit_hits: u64,
    ir_hits: u64,
}

impl Clone for NativeJitExecutor {
    fn clone(&self) -> Self {
        let mut copy = Self::with_hot_threshold(self.hot_threshold);
        copy.enabled = self.enabled;
        copy
    }
}

impl fmt::Debug for NativeJitExecutor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NativeJitExecutor")
            .field("enabled", &self.enabled)
            .field("native_active", &self.is_native_active())
            .field("hot_threshold", &self.hot_threshold)
            .field("jit_hits", &self.jit_hits)
            .field("ir_hits", &self.ir_hits)
            .field("native_stats", &self.native_stats())
            .finish()
    }
}

impl Default for NativeJitExecutor {
    fn default() -> Self {
        Self::new()
    }
}

impl NativeJitExecutor {
    /// Constructs a new Stage 2B [`NativeJitExecutor`] using [`DEFAULT_HOT_THRESHOLD`].
    #[must_use]
    pub fn new() -> Self {
        Self::with_hot_threshold(DEFAULT_HOT_THRESHOLD)
    }

    /// Constructs a new Stage 2B [`NativeJitExecutor`] with a custom hot-block
    /// promotion threshold (clamped to at least `1`).
    #[must_use]
    pub fn with_hot_threshold(hot_threshold: u32) -> Self {
        Self {
            stage1: DecodedBlockCache::new(),
            native_cache: None,
            init_failed: !is_native_jit_supported(),
            slot_meta: vec![JitSlotMeta::default(); CACHE_SLOTS].into_boxed_slice(),
            bail_backoff: vec![(0u16, 0u16); CACHE_SLOTS].into_boxed_slice(),
            has_bail_backoff: false,
            ctx_buf: [0u8; ctx_off::SIZE],
            hot_threshold: hot_threshold.max(1),
            enabled: true,
            last_mode_key: u32::MAX,
            jit_hits: 0,
            ir_hits: 0,
        }
    }

    /// Returns `true` when the host architecture supports Cranelift native JIT
    /// and initialization has not failed.
    #[inline]
    #[must_use]
    pub const fn is_native_active(&self) -> bool {
        !self.init_failed
    }

    /// Returns whether Stage 2B Cranelift native JIT promotion/execution is enabled.
    #[inline]
    #[must_use]
    pub const fn enabled(&self) -> bool {
        self.enabled
    }

    /// Enables or disables Stage 2B Cranelift native JIT execution (when disabled,
    /// delegates cleanly to Stage 1 [`DecodedBlockCache`]).
    #[inline]
    pub fn set_enabled(&mut self, enabled: bool) {
        if !self.enabled && enabled {
            if let Some(cache) = self.native_cache.as_mut() {
                cache.invalidate_all();
            }
            self.clear_bail_backoff();
        }
        self.enabled = enabled;
    }

    /// Returns the configured hot-block promotion threshold.
    #[inline]
    #[must_use]
    pub const fn hot_threshold(&self) -> u32 {
        self.hot_threshold
    }

    /// Total block executions served by Cranelift-compiled native machine code.
    #[inline]
    #[must_use]
    pub const fn jit_hits(&self) -> u64 {
        self.jit_hits
    }

    /// Total block executions served by Stage 1 [`DecodedBlockCache`] fallback.
    #[inline]
    #[must_use]
    pub const fn ir_hits(&self) -> u64 {
        self.ir_hits
    }

    /// Returns Stage 1 [`DecodedBlockCache`] hit count.
    #[inline]
    #[must_use]
    pub const fn stage1_hits(&self) -> u64 {
        self.stage1.hits()
    }

    /// Returns Stage 1 [`DecodedBlockCache`] miss count.
    #[inline]
    #[must_use]
    pub const fn stage1_misses(&self) -> u64 {
        self.stage1.misses()
    }

    /// Total basic blocks compiled to native machine code.
    #[inline]
    #[must_use]
    pub fn compilations(&self) -> u64 {
        self.native_stats().blocks_compiled
    }

    /// Returns underlying `wasmulator-jit-native` code cache telemetry.
    #[inline]
    #[must_use]
    pub fn native_stats(&self) -> NativeJitStats {
        self.native_cache
            .as_ref()
            .map_or_else(NativeJitStats::default, NativeBlockCodeCache::stats)
    }

    /// Returns combined Stage 2B telemetry.
    #[inline]
    #[must_use]
    pub fn stats(&self) -> X86NativeJitStats {
        X86NativeJitStats {
            jit_hits: self.jit_hits,
            ir_hits: self.ir_hits,
            native_cache: self.native_stats(),
        }
    }

    /// Returns `true` if a valid compiled native block currently exists at `phys_pc`.
    #[inline]
    #[must_use]
    pub fn has_compiled_block(&self, phys_pc: u32) -> bool {
        self.native_cache
            .as_ref()
            .is_some_and(|cache| cache.lookup_slot(phys_pc).is_some())
    }

    #[inline]
    fn clear_bail_backoff(&mut self) {
        if self.has_bail_backoff {
            self.bail_backoff.fill((0, 0));
            self.has_bail_backoff = false;
        }
    }

    #[inline]
    fn ensure_native_cache(&mut self) -> Option<&mut NativeBlockCodeCache> {
        if self.init_failed || !self.enabled {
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
    fn process_dirty_pages(&mut self, state: &mut X86State, block_phys_page: u32) -> bool {
        if state.dirty_overflow {
            self.invalidate_all();
            state.clear_dirty_pages();
            return true;
        }
        let count = usize::from(state.dirty_page_count);
        if count == 0 {
            return false;
        }
        let mut self_mod = false;
        for i in 0..count {
            let p = state.dirty_pages[i];
            self.invalidate_page(p);
            if p == block_phys_page {
                self_mod = true;
            }
        }
        state.clear_dirty_pages();
        self_mod
    }

    #[inline]
    fn invalidate_stage1_range(&mut self, write_min: u32, write_max: u32) {
        let p0 = write_min & PAGE_MASK;
        let p1 = write_max & PAGE_MASK;
        if p1 < p0 || ((p1 - p0) >> 12) >= 16 {
            self.stage1.invalidate_all();
            return;
        }
        let mut p = p0;
        loop {
            self.stage1.invalidate_page(p);
            if p == p1 {
                break;
            }
            p = p.wrapping_add(4096);
        }
    }

    /// Attempts to execute a compiled native Cranelift block (with direct hot-loop
    /// block chaining when safe) or promote a newly hot block at `(phys_pc, start_eip)`.
    ///
    /// Returns `Some((cycles, yielded))` if native JIT executed `>= 1` instruction,
    /// or `None` to fall back to Stage 1 [`DecodedBlockCache`].
    #[allow(clippy::too_many_arguments)]
    fn try_execute_stage2b<B: X86Bus>(
        &mut self,
        state: &mut X86State,
        bus: &mut B,
        s1_idx: usize,
        phys_pc: u32,
        start_eip: u32,
        mode_key: u32,
        rem_budget: u32,
    ) -> Option<(u32, bool)> {
        if !self.enabled
            || self.init_failed
            || state.inhibit_irq != 0
            || state.trap_pending
            || (state.eflags & eflags::TF) != 0
        {
            return None;
        }

        if self.last_mode_key != mode_key {
            if let Some(cache) = self.native_cache.as_mut() {
                cache.invalidate_all();
            }
            self.clear_bail_backoff();
            self.last_mode_key = mode_key;
        }

        let cs_limit = effective_seg_limit(state, seg::CS);
        let cs_is_32 = state.cs_is_32();
        let is_pm_non_v86 = state.is_pm() && !state.is_v86();
        let can_use_mem = !state.is_paging();
        let phys_mask = state.model.phys_addr_mask(bus.a20_enabled());
        let cs_base = state.segs[seg::CS].base;

        let _ = self.ensure_native_cache()?;

        let slot_idx = NativeBlockCodeCache::slot_index(phys_pc);
        let probe = self.native_cache.as_mut()?.probe_and_count(phys_pc);

        match probe {
            NativeCacheProbe::Cold { .. } => return None,
            NativeCacheProbe::PromoteNeeded => {
                let lowered = lower_decoded_block_to_jit_ir(
                    self.stage1.block_at(s1_idx),
                    state.model,
                    start_eip,
                    cs_is_32,
                    cs_limit,
                    is_pm_non_v86,
                    can_use_mem,
                    phys_mask,
                );
                let Some(lowered) = lowered else {
                    self.native_cache.as_mut()?.mark_rejected(phys_pc);
                    self.slot_meta[slot_idx].valid = false;
                    return None;
                };

                let code_start_off = (phys_pc & 0xFFF) as u16;
                if self
                    .native_cache
                    .as_mut()?
                    .compile_and_insert_span(
                        &lowered.ir,
                        &X86_JIT_LAYOUT,
                        code_start_off,
                        lowered.code_len_bytes,
                    )
                    .is_err()
                {
                    self.slot_meta[slot_idx].valid = false;
                    return None;
                }

                self.slot_meta[slot_idx] = JitSlotMeta {
                    valid: true,
                    phys_pc,
                    start_eip,
                    mode_key,
                    cs_limit,
                    min_budget_required: lowered.min_budget_required,
                    read_seg_mask: lowered.read_seg_mask,
                    write_seg_mask: lowered.write_seg_mask,
                };
                self.bail_backoff[slot_idx] = (0, 0);
            }
            NativeCacheProbe::CompiledHit(idx) => {
                let meta = self.slot_meta[idx];
                if !meta.valid
                    || meta.phys_pc != phys_pc
                    || meta.start_eip != start_eip
                    || meta.mode_key != mode_key
                    || meta.cs_limit != cs_limit
                {
                    // Different virtual EIP or CS limit aliased the same physical PC.
                    self.native_cache.as_mut()?.invalidate_page(phys_pc);
                    self.slot_meta[idx].valid = false;
                    return None;
                }
            }
        }

        let first_meta = self.slot_meta[slot_idx];
        if !first_meta.valid || rem_budget < first_meta.min_budget_required {
            return None;
        }
        if self.bail_backoff[slot_idx].0 > 0 {
            self.bail_backoff[slot_idx].0 -= 1;
            return None;
        }
        if first_meta.uses_memory()
            && !segments_eligible_for_jit(
                state,
                first_meta.read_seg_mask,
                first_meta.write_seg_mask,
            )
        {
            return None;
        }

        // Pack active GPRs + EIP + EFLAGS (+ segment bases/limits when non-paging so
        // chained blocks with memory ops can run without repacking!).
        let segs_packed = can_use_mem;
        pack_state_to_ctx(state, &mut self.ctx_buf, segs_packed);

        let mut jit_elapsed = 0u32;
        let mut cur_slot = slot_idx;
        let mut last_next_pc = start_eip;
        let mut yielded = false;

        loop {
            let cur_rem = rem_budget - jit_elapsed;
            let outcome = {
                let cache = self.native_cache.as_mut()?;
                let mut adapter = X86JitBusAdapter(bus);
                match cache.execute_slot(
                    cur_slot,
                    &mut self.ctx_buf,
                    &X86_JIT_LAYOUT,
                    &mut adapter,
                    cur_rem,
                ) {
                    Ok(o) => o,
                    Err(_) => break,
                }
            };

            if outcome.wrote_memory {
                self.invalidate_stage1_range(outcome.write_min, outcome.write_max);
            }

            if outcome.cycles == 0 {
                let prev_lim = self.bail_backoff[cur_slot].1;
                let next_lim = prev_lim
                    .saturating_mul(2)
                    .clamp(2, MAX_ZERO_CYCLE_BAIL_BACKOFF);
                self.bail_backoff[cur_slot] = (next_lim, next_lim);
                self.has_bail_backoff = true;
                break;
            }

            jit_elapsed = jit_elapsed.saturating_add(outcome.cycles);
            last_next_pc = outcome.next_pc;
            self.jit_hits = self.jit_hits.wrapping_add(1);
            if self.bail_backoff[cur_slot].1 != 0 {
                self.bail_backoff[cur_slot] = (0, 0);
            }

            if outcome.wrote_memory {
                if bus.should_yield() {
                    yielded = true;
                }
                // Always return to outer loop after any guest store so SMC,
                // `should_yield()`, and pending IRQs are checked immediately.
                break;
            }

            if outcome.bailed_out || jit_elapsed >= rem_budget {
                break;
            }

            // Direct native block chaining when paging is off and next block is hot & eligible!
            if !can_use_mem {
                break;
            }
            let next_eip = if cs_is_32 {
                last_next_pc
            } else {
                last_next_pc & 0xFFFF
            };
            if next_eip > cs_limit {
                break;
            }
            let next_phys = cs_base.wrapping_add(next_eip) & phys_mask;
            let next_rem = rem_budget - jit_elapsed;
            let Some((next_slot, _, _)) = self.native_cache.as_ref()?.lookup_slot(next_phys) else {
                break;
            };
            let next_meta = self.slot_meta[next_slot];
            if !next_meta.valid
                || next_meta.phys_pc != next_phys
                || next_meta.start_eip != next_eip
                || next_meta.mode_key != mode_key
                || next_meta.cs_limit != cs_limit
                || next_rem < next_meta.min_budget_required
                || self.bail_backoff[next_slot].0 > 0
            {
                break;
            }
            if next_meta.uses_memory()
                && !segments_eligible_for_jit(
                    state,
                    next_meta.read_seg_mask,
                    next_meta.write_seg_mask,
                )
            {
                break;
            }
            cur_slot = next_slot;
        }

        if jit_elapsed == 0 {
            return None;
        }

        unpack_ctx_to_state(&self.ctx_buf, state, last_next_pc, jit_elapsed);
        Some((jit_elapsed, yielded))
    }
}

impl BlockExecutor for NativeJitExecutor {
    fn execute_block<B: X86Bus>(
        &mut self,
        state: &mut X86State,
        bus: &mut B,
        max_cycles: u32,
    ) -> u32 {
        if state.has_dirty_pages() {
            let _ = self.process_dirty_pages(state, u32::MAX);
        }
        if max_cycles == 0 {
            return 0;
        }

        let mut elapsed = 0u32;

        while elapsed < max_cycles {
            if state.shutdown {
                let rem = max_cycles - elapsed;
                state.cycles = state.cycles.wrapping_add(u64::from(rem));
                elapsed = elapsed.saturating_add(rem);
                break;
            }

            if state.halted {
                if let Some(c) = state.check_pending_interrupt(bus) {
                    let _ = self.process_dirty_pages(state, u32::MAX);
                    elapsed = elapsed.saturating_add(c);
                    if bus.should_yield() {
                        break;
                    }
                    continue;
                }
                let rem = max_cycles - elapsed;
                bus.idle_cycles(rem);
                state.cycles = state.cycles.wrapping_add(u64::from(rem));
                elapsed = elapsed.saturating_add(rem);
                break;
            }

            if let Some(c) = state.check_pending_interrupt(bus) {
                let _ = self.process_dirty_pages(state, u32::MAX);
                elapsed = elapsed.saturating_add(c);
                if bus.should_yield() {
                    break;
                }
                continue;
            }

            let start_eip = state.effective_eip();
            let lin = match state.check_seg_linear(seg::CS, start_eip, 1, false, true) {
                Ok(l) => l,
                Err(_) => {
                    let res = state.step_one(bus);
                    let _ = self.process_dirty_pages(state, u32::MAX);
                    elapsed = elapsed.saturating_add(res.cycles);
                    if bus.should_yield() {
                        break;
                    }
                    continue;
                }
            };
            let phys_pc = match state.translate_linear(bus, lin, false, state.cpl == 3) {
                Ok(p) => p,
                Err(_) => {
                    let res = state.step_one(bus);
                    let _ = self.process_dirty_pages(state, u32::MAX);
                    elapsed = elapsed.saturating_add(res.cycles);
                    if bus.should_yield() {
                        break;
                    }
                    continue;
                }
            };

            let mode_key = state.mode_key(bus.a20_enabled());
            let key = BlockKey::new(phys_pc, mode_key);
            let s1_idx = self.stage1.lookup_or_decode(state, bus, key, start_eip);
            let block_len = self.stage1.block_at(s1_idx).len();

            if block_len == 0 {
                let rem = max_cycles.saturating_sub(elapsed).max(1);
                let res = state.step_one_budgeted(bus, rem);
                let _ = self.process_dirty_pages(state, u32::MAX);
                elapsed = elapsed.saturating_add(res.cycles);
                if bus.should_yield() {
                    break;
                }
                continue;
            }

            let block_page = self.stage1.block_at(s1_idx).phys_page();

            // O(1) tight self-spin jump (`JMP $`) idle fusion (matches DecodedBlockCache).
            if self.stage1.block_at(s1_idx).is_idle_loop()
                && state.inhibit_irq == 0
                && !state.trap_pending
                && (state.eflags & eflags::TF) == 0
            {
                let insn = self.stage1.block_at(s1_idx).insns()[0];
                let res = state.exec_decoded(bus, insn);
                elapsed = elapsed.saturating_add(res.cycles);
                if bus.should_yield() {
                    break;
                }
                if elapsed < max_cycles && state.effective_eip() == start_eip && !state.halted {
                    if let Some(c) = state.check_pending_interrupt(bus) {
                        elapsed = elapsed.saturating_add(c);
                        if bus.should_yield() {
                            break;
                        }
                        continue;
                    }
                    let iter_c = res.cycles.max(1);
                    let rem = max_cycles - elapsed;
                    let iters = rem.div_ceil(iter_c);
                    let skip = iters.saturating_mul(iter_c);
                    bus.idle_cycles(skip);
                    state.cycles = state.cycles.wrapping_add(u64::from(skip));
                    elapsed = elapsed.saturating_add(skip);
                    break;
                }
                continue;
            }

            // Stage 2B Cranelift native JIT hot path.
            let rem_budget = max_cycles - elapsed;
            if let Some((jit_cycles, yielded)) = self
                .try_execute_stage2b(state, bus, s1_idx, phys_pc, start_eip, mode_key, rem_budget)
            {
                elapsed = elapsed.saturating_add(jit_cycles);
                if yielded || bus.should_yield() {
                    break;
                }
                continue;
            }

            // Stage 1 pre-decoded IR superblock fallback.
            self.ir_hits = self.ir_hits.wrapping_add(1);
            for op_i in 0..block_len {
                if elapsed >= max_cycles {
                    break;
                }
                if op_i > 0 {
                    if let Some(c) = state.check_pending_interrupt(bus) {
                        let _ = self.process_dirty_pages(state, u32::MAX);
                        elapsed = elapsed.saturating_add(c);
                        if bus.should_yield() {
                            return elapsed;
                        }
                        break;
                    }
                }

                let insn = self.stage1.block_at(s1_idx).insns()[op_i];
                let rem = max_cycles.saturating_sub(elapsed).max(1);
                let res = state.exec_decoded_budgeted(bus, insn, rem);
                elapsed = elapsed.saturating_add(res.cycles);

                let self_mod = self.process_dirty_pages(state, block_page);

                if bus.should_yield() {
                    return elapsed;
                }
                if res.broke_block || self_mod {
                    break;
                }
            }
        }

        elapsed
    }

    #[inline]
    fn invalidate_page(&mut self, phys_addr: u32) {
        self.stage1.invalidate_page(phys_addr);
        if let Some(cache) = self.native_cache.as_mut() {
            cache.invalidate_page(phys_addr);
        }
    }

    #[inline]
    fn invalidate_all(&mut self) {
        self.clear_bail_backoff();
        self.stage1.invalidate_all();
        if let Some(cache) = self.native_cache.as_mut() {
            cache.invalidate_all();
        }
    }
}
