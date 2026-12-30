// SPDX-License-Identifier: MIT
//! Direct-mapped fixed-slot compiled block cache with 4 KiB page-generation
//! self-modifying code (SMC) invalidation and hot-block promotion.

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;

use crate::ir::{JitContextLayout, JitIrBlock, PAGE_MASK, PAGE_SHIFT, PAGE_SIZE};
use crate::runner::{JitExecError, JitExecOutcome, JitMemoryBus, WasmBlockHost};
use crate::wasm_emit::{CompiledWasmBlock, JitCompileError, WasmJitCompiler};
use crate::{JitStats, DEFAULT_HOT_THRESHOLD};

/// Fixed number of direct-mapped cache slots (`2048`, power of two).
pub const CACHE_SLOTS: usize = 2048;

/// Fixed number of 4 KiB page-generation SMC buckets (`4096`, power of two).
pub const PAGE_GEN_BUCKETS: usize = 4096;

/// Maximum individual pages invalidated in a range before escalating to `invalidate_all`.
const MAX_RANGE_PAGES_BEFORE_GLOBAL: u32 = 16;

/// Result of probing [`BlockCodeCache::probe_and_count`] for a guest PC.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CacheProbe {
    /// Compiled block is cached and valid at the returned slot index.
    CompiledHit(usize),
    /// Block hit count just reached `hot_threshold` and is eligible for compilation.
    PromoteNeeded,
    /// Block is cold (below `hot_threshold`) or previously failed compilation.
    Cold { exec_count: u32 },
}

/// Errors returned by [`BlockCodeCache::compile_and_insert`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CacheCompileError {
    Compile(JitCompileError),
    Instantiate(JitExecError),
}

/// Errors returned by [`BlockCodeCache::execute_or_promote`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CacheExecError {
    Compile(JitCompileError),
    Execute(JitExecError),
}

#[derive(Clone, Debug)]
struct CacheSlot<I> {
    valid: bool,
    guest_pc: u32,
    block_page: u32,
    global_epoch: u32,
    page_gen: u32,
    exec_count: u32,
    compile_attempted: bool,
    instance: Option<I>,
}

impl<I> CacheSlot<I> {
    const fn empty() -> Self {
        Self {
            valid: false,
            guest_pc: 0,
            block_page: 0,
            global_epoch: 0,
            page_gen: 0,
            exec_count: 0,
            compile_attempted: false,
            instance: None,
        }
    }
}

/// Direct-mapped fixed-slot Stage 2 WASM-JIT code cache with O(1) 4 KiB
/// page-generation SMC invalidation and zero heap churn on hot hits.
#[derive(Clone, Debug)]
pub struct BlockCodeCache<H: WasmBlockHost> {
    slots: Box<[CacheSlot<H::Instance>]>,
    page_gens: Box<[u32]>,
    /// Number of currently live compiled block instances mapped to each page-gen bucket.
    page_compiled_counts: Box<[u16]>,
    /// Total number of currently live compiled block instances across all buckets.
    compiled_total: u32,
    global_epoch: u32,
    hot_threshold: u32,
    host: H,
    stats: JitStats,
}

impl<H: WasmBlockHost + Default> Default for BlockCodeCache<H> {
    fn default() -> Self {
        Self::new(H::default())
    }
}

impl<H: WasmBlockHost> BlockCodeCache<H> {
    /// Creates a new [`BlockCodeCache`] using [`DEFAULT_HOT_THRESHOLD`].
    pub fn new(host: H) -> Self {
        Self::with_hot_threshold(host, DEFAULT_HOT_THRESHOLD)
    }

    /// Creates a new [`BlockCodeCache`] with a custom hot-block promotion threshold
    /// (clamped to at least `1`).
    pub fn with_hot_threshold(host: H, hot_threshold: u32) -> Self {
        let mut slots = Vec::with_capacity(CACHE_SLOTS);
        for _ in 0..CACHE_SLOTS {
            slots.push(CacheSlot::empty());
        }
        Self {
            slots: slots.into_boxed_slice(),
            page_gens: vec![1u32; PAGE_GEN_BUCKETS].into_boxed_slice(),
            page_compiled_counts: vec![0u16; PAGE_GEN_BUCKETS].into_boxed_slice(),
            compiled_total: 0,
            global_epoch: 1,
            hot_threshold: hot_threshold.max(1),
            host,
            stats: JitStats::default(),
        }
    }

    /// Returns the configured hot-block promotion threshold.
    #[inline]
    pub const fn hot_threshold(&self) -> u32 {
        self.hot_threshold
    }

    /// Returns a snapshot of accumulated [`JitStats`].
    #[inline]
    pub const fn stats(&self) -> JitStats {
        self.stats
    }

    /// Returns a shared reference to the underlying [`WasmBlockHost`].
    #[inline]
    pub const fn host(&self) -> &H {
        &self.host
    }

    /// Returns a mutable reference to the underlying [`WasmBlockHost`].
    #[inline]
    pub fn host_mut(&mut self) -> &mut H {
        &mut self.host
    }

    /// Direct-mapped slot hash supporting 1-byte-aligned ISAs (x86) as well as
    /// 2-byte (SH-2/SH-4) and 4-byte (MIPS/ARM) aligned ISAs.
    #[inline(always)]
    pub const fn slot_index(guest_pc: u32) -> usize {
        let mixed = guest_pc.wrapping_mul(0x9E37_79B9);
        ((mixed ^ (mixed >> 16)) as usize) & (CACHE_SLOTS - 1)
    }

    /// 4 KiB page-generation bucket index for a guest address or page base.
    #[inline(always)]
    const fn page_bucket(addr: u32) -> usize {
        let page_num = addr >> PAGE_SHIFT;
        let mixed = page_num.wrapping_mul(0x9E37_79B9);
        ((mixed ^ (mixed >> 16)) as usize) & (PAGE_GEN_BUCKETS - 1)
    }

    #[inline]
    fn slot_is_live(&self, slot: &CacheSlot<H::Instance>, guest_pc: u32) -> bool {
        slot.valid
            && slot.guest_pc == guest_pc
            && slot.global_epoch == self.global_epoch
            && slot.page_gen == self.page_gens[Self::page_bucket(slot.block_page)]
    }

    /// Looks up a currently valid, compiled block instance for `guest_pc` without
    /// modifying profiling counters.
    #[inline]
    pub fn lookup(&self, guest_pc: u32) -> Option<&H::Instance> {
        let idx = Self::slot_index(guest_pc);
        let slot = &self.slots[idx];
        if self.slot_is_live(slot, guest_pc) {
            slot.instance.as_ref()
        } else {
            None
        }
    }

    #[inline]
    fn slot_has_live_compiled(&self, slot: &CacheSlot<H::Instance>) -> bool {
        slot.valid
            && slot.instance.is_some()
            && slot.global_epoch == self.global_epoch
            && slot.page_gen == self.page_gens[Self::page_bucket(slot.block_page)]
    }

    #[inline]
    fn release_live_compiled_in_slot(&mut self, idx: usize) {
        if self.slot_has_live_compiled(&self.slots[idx]) {
            let bucket = Self::page_bucket(self.slots[idx].block_page);
            self.page_compiled_counts[bucket] = self.page_compiled_counts[bucket].saturating_sub(1);
            self.compiled_total = self.compiled_total.saturating_sub(1);
        }
    }

    /// Probes the cache for `guest_pc` and updates its hotness profile counter.
    ///
    /// Zero heap allocations occur on any path.
    pub fn probe_and_count(&mut self, guest_pc: u32) -> CacheProbe {
        let idx = Self::slot_index(guest_pc);
        let page = guest_pc & PAGE_MASK;
        let pgen = self.page_gens[Self::page_bucket(page)];
        let gepoch = self.global_epoch;

        let is_live = self.slot_is_live(&self.slots[idx], guest_pc);
        if !is_live {
            self.release_live_compiled_in_slot(idx);
            let slot = &mut self.slots[idx];
            slot.valid = true;
            slot.guest_pc = guest_pc;
            slot.block_page = page;
            slot.global_epoch = gepoch;
            slot.page_gen = pgen;
            slot.exec_count = 1;
            slot.compile_attempted = false;
            slot.instance = None;
            return if slot.exec_count >= self.hot_threshold {
                CacheProbe::PromoteNeeded
            } else {
                CacheProbe::Cold { exec_count: 1 }
            };
        }

        let slot = &mut self.slots[idx];
        if slot.instance.is_some() {
            return CacheProbe::CompiledHit(idx);
        }

        slot.exec_count = slot.exec_count.saturating_add(1);
        if !slot.compile_attempted && slot.exec_count >= self.hot_threshold {
            CacheProbe::PromoteNeeded
        } else {
            CacheProbe::Cold {
                exec_count: slot.exec_count,
            }
        }
    }

    /// Marks `guest_pc` as ineligible for JIT compilation so subsequent probes
    /// stay cold (`CacheProbe::Cold`) instead of retrying lowering on every hit.
    #[inline]
    pub fn mark_rejected(&mut self, guest_pc: u32) {
        let idx = Self::slot_index(guest_pc);
        self.mark_compile_failed(idx, guest_pc, guest_pc & PAGE_MASK);
    }

    /// Compiles `block` under `layout`, instantiates it via the host, and installs
    /// it into the direct-mapped slot for `block.guest_pc`.
    pub fn compile_and_insert(
        &mut self,
        block: &JitIrBlock,
        layout: &JitContextLayout,
    ) -> Result<usize, CacheCompileError> {
        let idx = Self::slot_index(block.guest_pc);
        let compiled = match WasmJitCompiler::compile(block, layout) {
            Ok(c) => c,
            Err(e) => {
                self.mark_compile_failed(idx, block.guest_pc, block.block_page);
                return Err(CacheCompileError::Compile(e));
            }
        };
        match self.insert_compiled(&compiled) {
            Ok(slot_idx) => Ok(slot_idx),
            Err(e) => {
                self.mark_compile_failed(idx, block.guest_pc, block.block_page);
                Err(CacheCompileError::Instantiate(e))
            }
        }
    }

    /// Instantiates a pre-compiled [`CompiledWasmBlock`] and installs it into the
    /// direct-mapped slot for `compiled.guest_pc`.
    pub fn insert_compiled(&mut self, compiled: &CompiledWasmBlock) -> Result<usize, JitExecError> {
        let instance = self.host.instantiate(compiled)?;
        let idx = Self::slot_index(compiled.guest_pc);
        let block_page = compiled.block_page & PAGE_MASK;
        let bucket = Self::page_bucket(block_page);
        let pgen = self.page_gens[bucket];

        self.release_live_compiled_in_slot(idx);

        let slot = &mut self.slots[idx];
        slot.valid = true;
        slot.guest_pc = compiled.guest_pc;
        slot.block_page = block_page;
        slot.global_epoch = self.global_epoch;
        slot.page_gen = pgen;
        slot.exec_count = self.hot_threshold;
        slot.compile_attempted = true;
        slot.instance = Some(instance);

        self.page_compiled_counts[bucket] = self.page_compiled_counts[bucket].saturating_add(1);
        self.compiled_total = self.compiled_total.saturating_add(1);

        self.stats.blocks_compiled = self.stats.blocks_compiled.wrapping_add(1);
        self.stats.wasm_bytes_emitted = self
            .stats
            .wasm_bytes_emitted
            .wrapping_add(compiled.wasm_bytes.len() as u64);

        Ok(idx)
    }

    /// Executes a cached compiled block at `guest_pc` if present and valid.
    ///
    /// Automatically updates [`JitStats`] and invalidates written pages when
    /// `outcome.wrote_memory` is `true`. Zero heap allocations occur in this path.
    pub fn execute_cached<B: JitMemoryBus>(
        &mut self,
        guest_pc: u32,
        ctx: &mut [u8],
        layout: &JitContextLayout,
        bus: &mut B,
        max_cycles: u32,
    ) -> Option<Result<JitExecOutcome, JitExecError>> {
        let idx = Self::slot_index(guest_pc);
        if !self.slot_is_live(&self.slots[idx], guest_pc) || self.slots[idx].instance.is_none() {
            return None;
        }
        Some(self.execute_slot(idx, ctx, layout, bus, max_cycles))
    }

    /// Unified hot-path entry point:
    /// - Executes immediately on a valid compiled cache hit (zero heap allocation).
    /// - On a cold block below `hot_threshold`, returns `Ok(None)` so the caller can
    ///   execute Stage 1 IR / interpreter.
    /// - Once `hot_threshold` is reached, invokes `build_ir()`, compiles and caches
    ///   the resulting [`JitIrBlock`], and executes it immediately.
    pub fn execute_or_promote<F, B>(
        &mut self,
        guest_pc: u32,
        ctx: &mut [u8],
        layout: &JitContextLayout,
        bus: &mut B,
        max_cycles: u32,
        build_ir: F,
    ) -> Result<Option<JitExecOutcome>, CacheExecError>
    where
        F: FnOnce() -> Option<JitIrBlock>,
        B: JitMemoryBus,
    {
        match self.probe_and_count(guest_pc) {
            CacheProbe::CompiledHit(idx) => self
                .execute_slot(idx, ctx, layout, bus, max_cycles)
                .map(Some)
                .map_err(CacheExecError::Execute),
            CacheProbe::Cold { .. } => Ok(None),
            CacheProbe::PromoteNeeded => {
                let Some(block) = build_ir() else {
                    let idx = Self::slot_index(guest_pc);
                    self.mark_compile_failed(idx, guest_pc, guest_pc & PAGE_MASK);
                    return Ok(None);
                };
                let idx = match self.compile_and_insert(&block, layout) {
                    Ok(i) => i,
                    Err(CacheCompileError::Compile(e)) => return Err(CacheExecError::Compile(e)),
                    Err(CacheCompileError::Instantiate(e)) => {
                        return Err(CacheExecError::Execute(e));
                    }
                };
                self.execute_slot(idx, ctx, layout, bus, max_cycles)
                    .map(Some)
                    .map_err(CacheExecError::Execute)
            }
        }
    }

    fn execute_slot<B: JitMemoryBus>(
        &mut self,
        slot_idx: usize,
        ctx: &mut [u8],
        layout: &JitContextLayout,
        bus: &mut B,
        max_cycles: u32,
    ) -> Result<JitExecOutcome, JitExecError> {
        let outcome = {
            let instance = self.slots[slot_idx]
                .instance
                .as_ref()
                .ok_or(JitExecError::MissingExport)?;
            self.host.execute(instance, ctx, layout, bus, max_cycles)?
        };

        self.stats.blocks_executed = self.stats.blocks_executed.wrapping_add(1);
        if outcome.bailed_out {
            self.stats.bailouts = self.stats.bailouts.wrapping_add(1);
        }
        if outcome.wrote_memory {
            self.invalidate_range(outcome.write_min, outcome.write_max);
        }
        Ok(outcome)
    }

    fn mark_compile_failed(&mut self, idx: usize, guest_pc: u32, block_page: u32) {
        self.release_live_compiled_in_slot(idx);
        let page = block_page & PAGE_MASK;
        let pgen = self.page_gens[Self::page_bucket(page)];
        let slot = &mut self.slots[idx];
        slot.valid = true;
        slot.guest_pc = guest_pc;
        slot.block_page = page;
        slot.global_epoch = self.global_epoch;
        slot.page_gen = pgen;
        slot.compile_attempted = true;
        slot.instance = None;
    }

    /// Invalidates all compiled blocks residing on the 4 KiB page containing `page`
    /// (either a 4 KiB page base or any byte address inside that page) in O(1) time.
    ///
    /// Returns immediately without touching page generations or incrementing
    /// `smc_invalidations` when zero live compiled blocks reside on `page`.
    #[inline]
    pub fn invalidate_page(&mut self, page: u32) {
        if self.compiled_total == 0 {
            return;
        }
        let bucket = Self::page_bucket(page);
        let count = self.page_compiled_counts[bucket];
        if count == 0 {
            return;
        }
        self.page_compiled_counts[bucket] = 0;
        self.compiled_total = self.compiled_total.saturating_sub(u32::from(count));
        self.stats.smc_invalidations = self.stats.smc_invalidations.wrapping_add(1);
        let next = self.page_gens[bucket].wrapping_add(1);
        if next == 0 {
            self.page_gens[bucket] = 1;
            self.bump_global_epoch();
        } else {
            self.page_gens[bucket] = next;
        }
    }

    /// Invalidates all compiled blocks overlapping the inclusive guest byte address
    /// range `[min, max]`. Escalates to [`Self::invalidate_all`] if the range spans
    /// more than 16 4 KiB pages.
    pub fn invalidate_range(&mut self, min: u32, max: u32) {
        if self.compiled_total == 0 {
            return;
        }
        if min > max {
            self.invalidate_all();
            return;
        }
        let p0 = min & PAGE_MASK;
        let p1 = max & PAGE_MASK;
        let span_pages = (p1 - p0) >> PAGE_SHIFT;
        if span_pages <= MAX_RANGE_PAGES_BEFORE_GLOBAL {
            let mut p = p0;
            loop {
                self.invalidate_page(p);
                if p == p1 {
                    break;
                }
                p = p.wrapping_add(PAGE_SIZE);
            }
        } else {
            self.invalidate_all();
        }
    }

    /// Invalidates every cached block in O(1) time via the global epoch counter.
    #[inline]
    pub fn invalidate_all(&mut self) {
        if self.compiled_total > 0 {
            self.stats.smc_invalidations = self.stats.smc_invalidations.wrapping_add(1);
        }
        self.bump_global_epoch();
    }

    fn bump_global_epoch(&mut self) {
        if self.compiled_total > 0 {
            self.page_compiled_counts.fill(0);
            self.compiled_total = 0;
        }
        let next = self.global_epoch.wrapping_add(1);
        if next == 0 {
            self.global_epoch = 1;
            for slot in self.slots.iter_mut() {
                slot.valid = false;
                slot.compile_attempted = false;
                slot.instance = None;
            }
        } else {
            self.global_epoch = next;
        }
    }
}
