// SPDX-License-Identifier: MIT
//! Stage 2A dynamic WebAssembly 1.0 JIT executor (`WasmJitExecutor`) for [`crate::CpuX86`],
//! backed by shared [`wasmulator_jit_wasm::BlockCodeCache`] and
//! [`wasmulator_jit_wasm::EmbeddedWasmRunner`].
//!
//! Executes cold blocks via Stage 1 [`DecodedBlockCache`] and promotes hot
//! ALU, shift, memory, and branch basic blocks to compiled WebAssembly 1.0 MVP
//! bytecode while preserving 100% bit-exact parity (registers, flags, EIP,
//! memory, and exact cycle counts) with [`crate::InterpreterExecutor`],
//! Stage 1 [`DecodedBlockCache`], and Stage 2B Cranelift native JIT.

#![cfg(feature = "jit-wasm")]

use alloc::boxed::Box;
use alloc::vec;

use wasmulator_jit_wasm::{
    BlockCodeCache, CacheProbe, EmbeddedWasmRunner, JitStats, CACHE_SLOTS, DEFAULT_HOT_THRESHOLD,
};

use crate::bus::X86Bus;
use crate::cache::{BlockExecutor, DecodedBlockCache};
use crate::ir::{BlockKey, PAGE_MASK};
pub use crate::jit_ir::X86_JIT_LAYOUT;
use crate::jit_ir::{
    effective_seg_limit, lower_decoded_block_to_jit_ir, pack_state_to_ctx,
    segments_eligible_for_jit, unpack_ctx_to_state, JitSlotMeta, X86JitBusAdapter,
};
use crate::jit_lower::ctx_off;
use crate::state::{eflags, seg, X86State};

/// Stage 2A dynamic WebAssembly 1.0 JIT executor implementing [`BlockExecutor`].
///
/// Combines Stage 1 [`DecodedBlockCache`] (for cold, paged-memory, privileged,
/// and FPU basic blocks) with Stage 2A [`BlockCodeCache<EmbeddedWasmRunner>`]
/// (promoting hot x86 basic blocks into validated WebAssembly 1.0 MVP bytecode
/// modules with O(1) 4 KiB physical page-generation SMC invalidation).
#[derive(Clone, Debug)]
pub struct WasmJitExecutor {
    stage1: DecodedBlockCache,
    jit_cache: BlockCodeCache<EmbeddedWasmRunner>,
    slot_meta: Box<[JitSlotMeta]>,
    ctx_buf: [u8; ctx_off::SIZE],
    enabled: bool,
    last_mode_key: u32,
}

impl Default for WasmJitExecutor {
    fn default() -> Self {
        Self::new()
    }
}

impl WasmJitExecutor {
    /// Creates a new [`WasmJitExecutor`] enabled with [`DEFAULT_HOT_THRESHOLD`].
    pub fn new() -> Self {
        Self::with_hot_threshold(DEFAULT_HOT_THRESHOLD)
    }

    /// Creates a new [`WasmJitExecutor`] with a custom hot-block promotion threshold.
    pub fn with_hot_threshold(hot_threshold: u32) -> Self {
        Self {
            stage1: DecodedBlockCache::new(),
            jit_cache: BlockCodeCache::with_hot_threshold(EmbeddedWasmRunner::new(), hot_threshold),
            slot_meta: vec![JitSlotMeta::default(); CACHE_SLOTS].into_boxed_slice(),
            ctx_buf: [0u8; ctx_off::SIZE],
            enabled: true,
            last_mode_key: u32::MAX,
        }
    }

    /// Returns whether Stage 2A WASM-JIT promotion/execution is currently enabled.
    #[inline]
    pub const fn enabled(&self) -> bool {
        self.enabled
    }

    /// Enables or disables Stage 2A WASM-JIT promotion/execution (when disabled,
    /// delegates cleanly to Stage 1 [`DecodedBlockCache`]).
    #[inline]
    pub fn set_enabled(&mut self, enabled: bool) {
        if !self.enabled && enabled {
            self.jit_cache.invalidate_all();
        }
        self.enabled = enabled;
    }

    /// Returns accumulated Stage 2A [`JitStats`] telemetry from [`BlockCodeCache`].
    #[inline]
    pub const fn jit_stats(&self) -> JitStats {
        self.jit_cache.stats()
    }

    /// Returns Stage 1 [`DecodedBlockCache`] hit count.
    #[inline]
    pub const fn stage1_hits(&self) -> u64 {
        self.stage1.hits()
    }

    /// Returns Stage 1 [`DecodedBlockCache`] miss count.
    #[inline]
    pub const fn stage1_misses(&self) -> u64 {
        self.stage1.misses()
    }

    /// Returns the configured hot-block promotion threshold.
    #[inline]
    pub const fn hot_threshold(&self) -> u32 {
        self.jit_cache.hot_threshold()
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

    /// Attempts to execute or promote a Stage 2A WASM-JIT block at `(phys_pc, start_eip)`.
    /// Returns `Some(cycles)` if Stage 2A executed `>= 1` instruction, or `None` to fall back to Stage 1.
    #[allow(clippy::too_many_arguments)]
    fn try_execute_stage2<B: X86Bus>(
        &mut self,
        state: &mut X86State,
        bus: &mut B,
        s1_idx: usize,
        phys_pc: u32,
        start_eip: u32,
        mode_key: u32,
        rem_budget: u32,
    ) -> Option<u32> {
        if !self.enabled
            || state.inhibit_irq != 0
            || state.trap_pending
            || (state.eflags & eflags::TF) != 0
        {
            return None;
        }

        if self.last_mode_key != mode_key {
            self.jit_cache.invalidate_all();
            self.last_mode_key = mode_key;
        }

        let cs_limit = effective_seg_limit(state, seg::CS);
        let slot_idx = BlockCodeCache::<EmbeddedWasmRunner>::slot_index(phys_pc);
        let probe = self.jit_cache.probe_and_count(phys_pc);

        match probe {
            CacheProbe::Cold { .. } => return None,
            CacheProbe::PromoteNeeded => {
                let cs_is_32 = state.cs_is_32();
                let is_pm_non_v86 = state.is_pm() && !state.is_v86();
                let can_use_mem = !state.is_paging();
                let phys_mask = state.model.phys_addr_mask(bus.a20_enabled());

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
                    self.jit_cache.mark_rejected(phys_pc);
                    self.slot_meta[slot_idx].valid = false;
                    return None;
                };

                if self
                    .jit_cache
                    .compile_and_insert(&lowered.ir, &X86_JIT_LAYOUT)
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
            }
            CacheProbe::CompiledHit(idx) => {
                let meta = self.slot_meta[idx];
                if !meta.valid
                    || meta.phys_pc != phys_pc
                    || meta.start_eip != start_eip
                    || meta.mode_key != mode_key
                    || meta.cs_limit != cs_limit
                {
                    // Different virtual EIP or CS limit aliased the same physical PC.
                    self.jit_cache.invalidate_page(phys_pc);
                    self.slot_meta[idx].valid = false;
                    return None;
                }
            }
        }

        let meta = self.slot_meta[slot_idx];
        if !meta.valid || rem_budget < meta.min_budget_required {
            return None;
        }
        if meta.uses_memory()
            && !segments_eligible_for_jit(state, meta.read_seg_mask, meta.write_seg_mask)
        {
            return None;
        }

        pack_state_to_ctx(state, &mut self.ctx_buf, meta.uses_memory());

        let mut adapter = X86JitBusAdapter(bus);
        let outcome = self
            .jit_cache
            .execute_cached(
                phys_pc,
                &mut self.ctx_buf,
                &X86_JIT_LAYOUT,
                &mut adapter,
                rem_budget,
            )?
            .ok()?;

        if outcome.wrote_memory {
            self.invalidate_stage1_range(outcome.write_min, outcome.write_max);
        }

        if outcome.cycles == 0 {
            // Op 0 memory/wraparound guard exited before completing any instruction -> fall back cleanly.
            return None;
        }

        unpack_ctx_to_state(&self.ctx_buf, state, outcome.next_pc, outcome.cycles);
        Some(outcome.cycles)
    }
}

impl BlockExecutor for WasmJitExecutor {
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

            // Stage 2A dynamic WebAssembly 1.0 JIT hot path.
            let rem_budget = max_cycles - elapsed;
            if let Some(jit_cycles) = self
                .try_execute_stage2(state, bus, s1_idx, phys_pc, start_eip, mode_key, rem_budget)
            {
                elapsed = elapsed.saturating_add(jit_cycles);
                if bus.should_yield() {
                    break;
                }
                continue;
            }

            // Stage 1 pre-decoded IR superblock fallback.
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
        self.jit_cache.invalidate_page(phys_addr);
    }

    #[inline]
    fn invalidate_all(&mut self) {
        self.stage1.invalidate_all();
        self.jit_cache.invalidate_all();
    }
}
