// SPDX-License-Identifier: MIT
//! Direct-mapped fixed-slot native Cranelift code cache with O(1) 4 KiB
//! page-generation self-modifying code (SMC) invalidation, hot-block promotion,
//! and bounded arena memory reclamation.

use core::fmt;

use wasmulator_runtime_jit::{
    JitContextLayout, JitExecOutcome, JitIrBlock, JitMemoryBus, DEFAULT_HOT_THRESHOLD, PAGE_MASK,
    PAGE_SHIFT, PAGE_SIZE,
};

use crate::compiler::{execute_checked, ArenaCompiledEntry, CompiledNativeBlock, LiveJitModule};
use crate::error::NativeJitError;
use crate::CraneliftJitCompiler;

/// Fixed number of direct-mapped cache slots (`2048`, power of two), matching
/// [`wasmulator_runtime_jit::CACHE_SLOTS`].
pub const CACHE_SLOTS: usize = 2048;

/// Fixed number of 4 KiB page-generation SMC buckets (`4096`, power of two),
/// matching [`wasmulator_runtime_jit::PAGE_GEN_BUCKETS`].
pub const PAGE_GEN_BUCKETS: usize = 4096;

/// Maximum individual pages invalidated in a range before escalating to `invalidate_all`.
const MAX_RANGE_PAGES_BEFORE_GLOBAL: u32 = 16;

/// Soft cap on accumulated machine code bytes in a single [`JITModule`] arena
/// before automatically reclaiming executable memory via arena reset (`32 MiB`).
const ARENA_RECLAIM_BYTES: usize = 32 * 1024 * 1024;

/// Runtime telemetry counters tracked by [`NativeBlockCodeCache`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct NativeJitStats {
    /// Total basic blocks successfully compiled to native machine code.
    pub blocks_compiled: u64,
    /// Total compiled native block executions completed.
    pub blocks_executed: u64,
    /// Cumulative native machine-code bytes emitted across all compilations.
    pub native_bytes_emitted: u64,
    /// Total self-modifying code invalidation events (page or global).
    pub smc_invalidations: u64,
    /// Total compiled block executions that exited via [`wasmulator_runtime_jit::JitOp::Bailout`].
    pub bailouts: u64,
    /// Total times the shared executable code arena was reclaimed and reset.
    pub arena_resets: u64,
}

/// Result of probing [`NativeBlockCodeCache::probe_and_count`] for a guest PC.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum NativeCacheProbe {
    /// Compiled native block is cached and valid at the returned slot index.
    CompiledHit(usize),
    /// Block hit count just reached `hot_threshold` and is eligible for compilation.
    PromoteNeeded,
    /// Block is cold (below `hot_threshold`) or previously rejected/failed compilation.
    Cold { exec_count: u32 },
}

enum SlotCode {
    Arena(ArenaCompiledEntry),
    Standalone(CompiledNativeBlock),
}

impl SlotCode {
    #[inline]
    fn guest_cycles(&self) -> u32 {
        match self {
            Self::Arena(e) => e.guest_cycles,
            Self::Standalone(b) => b.guest_cycles(),
        }
    }

    #[inline]
    fn guest_insns(&self) -> u32 {
        match self {
            Self::Arena(e) => e.guest_insns,
            Self::Standalone(b) => b.guest_insns(),
        }
    }

    #[inline]
    fn execute<B: JitMemoryBus>(
        &self,
        ctx: &mut [u8],
        layout: &JitContextLayout,
        bus: &mut B,
        max_cycles: u32,
    ) -> Result<JitExecOutcome, NativeJitError> {
        match self {
            Self::Arena(entry) => execute_checked(
                entry.code_ptr,
                entry.block_page,
                &entry.layout,
                ctx,
                layout,
                bus,
                max_cycles,
            ),
            Self::Standalone(block) => block.execute(ctx, layout, bus, max_cycles),
        }
    }
}

struct NativeCacheSlot {
    valid: bool,
    guest_pc: u32,
    block_page: u32,
    global_epoch: u32,
    page_gen: u32,
    exec_count: u32,
    compile_attempted: bool,
    code: Option<SlotCode>,
}

impl NativeCacheSlot {
    const fn empty() -> Self {
        Self {
            valid: false,
            guest_pc: 0,
            block_page: 0,
            global_epoch: 0,
            page_gen: 0,
            exec_count: 0,
            compile_attempted: false,
            code: None,
        }
    }
}

/// Direct-mapped fixed-slot Stage 2B Cranelift native code cache with O(1) 4 KiB
/// page-generation SMC invalidation and zero heap allocations on hot hits.
///
/// Compiled native code caches are strictly ephemeral host acceleration state and
/// are **never** serialized into `WMLT` SaveStates; call [`Self::invalidate_all`]
/// on SaveState load or CPU reset.
pub struct NativeBlockCodeCache {
    slots: Box<[NativeCacheSlot]>,
    page_gens: Box<[u32]>,
    page_compiled_counts: Box<[u16]>,
    compiled_total: u32,
    global_epoch: u32,
    hot_threshold: u32,
    compiler: CraneliftJitCompiler,
    arena: LiveJitModule,
    arena_bytes: usize,
    stats: NativeJitStats,
}

impl fmt::Debug for NativeBlockCodeCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NativeBlockCodeCache")
            .field("hot_threshold", &self.hot_threshold)
            .field("compiled_total", &self.compiled_total)
            .field("arena_bytes", &self.arena_bytes)
            .field("stats", &self.stats)
            .finish()
    }
}

impl NativeBlockCodeCache {
    /// Creates a new [`NativeBlockCodeCache`] using [`DEFAULT_HOT_THRESHOLD`].
    pub fn new() -> Result<Self, NativeJitError> {
        Self::with_hot_threshold(DEFAULT_HOT_THRESHOLD)
    }

    /// Creates a new [`NativeBlockCodeCache`] with a custom hot-block promotion
    /// threshold (clamped to at least `1`).
    pub fn with_hot_threshold(hot_threshold: u32) -> Result<Self, NativeJitError> {
        let compiler = CraneliftJitCompiler::new()?;
        let arena = LiveJitModule::new(compiler.isa());
        let mut slots = Vec::with_capacity(CACHE_SLOTS);
        for _ in 0..CACHE_SLOTS {
            slots.push(NativeCacheSlot::empty());
        }
        Ok(Self {
            slots: slots.into_boxed_slice(),
            page_gens: vec![1u32; PAGE_GEN_BUCKETS].into_boxed_slice(),
            page_compiled_counts: vec![0u16; PAGE_GEN_BUCKETS].into_boxed_slice(),
            compiled_total: 0,
            global_epoch: 1,
            hot_threshold: hot_threshold.max(1),
            compiler,
            arena,
            arena_bytes: 0,
            stats: NativeJitStats::default(),
        })
    }

    /// Returns the configured hot-block promotion threshold.
    #[inline]
    #[must_use]
    pub const fn hot_threshold(&self) -> u32 {
        self.hot_threshold
    }

    /// Returns a snapshot of accumulated [`NativeJitStats`].
    #[inline]
    #[must_use]
    pub const fn stats(&self) -> NativeJitStats {
        self.stats
    }

    /// Returns the number of currently live compiled blocks in the cache.
    #[inline]
    #[must_use]
    pub const fn compiled_live_count(&self) -> u32 {
        self.compiled_total
    }

    /// Returns a reference to the underlying [`CraneliftJitCompiler`].
    #[inline]
    #[must_use]
    pub const fn compiler(&self) -> &CraneliftJitCompiler {
        &self.compiler
    }

    /// Direct-mapped slot hash matching [`wasmulator_runtime_jit::BlockCodeCache::slot_index`].
    #[inline(always)]
    #[must_use]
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

    #[inline(always)]
    fn slot_is_live(&self, slot: &NativeCacheSlot, guest_pc: u32) -> bool {
        slot.valid
            && slot.guest_pc == guest_pc
            && slot.global_epoch == self.global_epoch
            && slot.page_gen == self.page_gens[Self::page_bucket(slot.block_page)]
    }

    #[inline(always)]
    fn slot_has_live_compiled(&self, slot: &NativeCacheSlot) -> bool {
        slot.valid
            && slot.code.is_some()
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

    /// Returns `true` if a currently valid compiled native block exists for `guest_pc`.
    #[inline]
    #[must_use]
    pub fn contains(&self, guest_pc: u32) -> bool {
        let idx = Self::slot_index(guest_pc);
        let slot = &self.slots[idx];
        self.slot_is_live(slot, guest_pc) && slot.code.is_some()
    }

    /// Looks up a currently live compiled slot for `guest_pc` without modifying
    /// profiling counters, returning `(slot_idx, guest_cycles, guest_insns)`.
    #[inline(always)]
    #[must_use]
    pub fn lookup_slot(&self, guest_pc: u32) -> Option<(usize, u32, u32)> {
        let idx = Self::slot_index(guest_pc);
        let slot = &self.slots[idx];
        if self.slot_is_live(slot, guest_pc) {
            slot.code
                .as_ref()
                .map(|c| (idx, c.guest_cycles(), c.guest_insns()))
        } else {
            None
        }
    }

    /// Returns `(guest_cycles, guest_insns)` for a live compiled block at `slot_idx`.
    #[inline]
    #[must_use]
    pub fn slot_metadata(&self, slot_idx: usize) -> Option<(u32, u32)> {
        let slot = self.slots.get(slot_idx)?;
        if self.slot_has_live_compiled(slot) {
            slot.code
                .as_ref()
                .map(|c| (c.guest_cycles(), c.guest_insns()))
        } else {
            None
        }
    }

    /// Probes the cache for `guest_pc` and updates its hotness profile counter.
    ///
    /// Zero heap allocations occur on any path.
    pub fn probe_and_count(&mut self, guest_pc: u32) -> NativeCacheProbe {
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
            slot.code = None;
            return if slot.exec_count >= self.hot_threshold {
                NativeCacheProbe::PromoteNeeded
            } else {
                NativeCacheProbe::Cold { exec_count: 1 }
            };
        }

        let slot = &mut self.slots[idx];
        if slot.code.is_some() {
            return NativeCacheProbe::CompiledHit(idx);
        }

        slot.exec_count = slot.exec_count.saturating_add(1);
        if !slot.compile_attempted && slot.exec_count >= self.hot_threshold {
            NativeCacheProbe::PromoteNeeded
        } else {
            NativeCacheProbe::Cold {
                exec_count: slot.exec_count,
            }
        }
    }

    /// Marks `guest_pc` as ineligible for JIT compilation so subsequent probes
    /// remain cold instead of retrying IR lowering on every hit.
    #[inline]
    pub fn mark_rejected(&mut self, guest_pc: u32) {
        let idx = Self::slot_index(guest_pc);
        self.mark_compile_failed(idx, guest_pc, guest_pc & PAGE_MASK);
    }

    /// Compiles `block` under `layout` into the shared native code arena and
    /// installs it into the direct-mapped slot for `block.guest_pc`.
    pub fn compile_and_insert(
        &mut self,
        block: &JitIrBlock,
        layout: &JitContextLayout,
    ) -> Result<usize, NativeJitError> {
        if self.arena_bytes >= ARENA_RECLAIM_BYTES {
            self.reset_arena();
        }

        let idx = Self::slot_index(block.guest_pc);
        let entry = match self
            .compiler
            .compile_into_module(self.arena.module_mut(), block, layout)
        {
            Ok(e) => e,
            Err(err) => {
                self.mark_compile_failed(idx, block.guest_pc, block.block_page);
                return Err(err);
            }
        };

        let block_page = entry.block_page & PAGE_MASK;
        let bucket = Self::page_bucket(block_page);
        let pgen = self.page_gens[bucket];

        self.release_live_compiled_in_slot(idx);

        let code_bytes = entry.code_size_bytes;
        let slot = &mut self.slots[idx];
        slot.valid = true;
        slot.guest_pc = entry.guest_pc;
        slot.block_page = block_page;
        slot.global_epoch = self.global_epoch;
        slot.page_gen = pgen;
        slot.exec_count = self.hot_threshold;
        slot.compile_attempted = true;
        slot.code = Some(SlotCode::Arena(entry));

        self.page_compiled_counts[bucket] = self.page_compiled_counts[bucket].saturating_add(1);
        self.compiled_total = self.compiled_total.saturating_add(1);
        self.arena_bytes = self.arena_bytes.saturating_add(code_bytes);

        self.stats.blocks_compiled = self.stats.blocks_compiled.wrapping_add(1);
        self.stats.native_bytes_emitted = self
            .stats
            .native_bytes_emitted
            .wrapping_add(code_bytes as u64);

        Ok(idx)
    }

    /// Installs a standalone pre-compiled [`CompiledNativeBlock`] into its
    /// direct-mapped cache slot.
    pub fn insert_compiled(&mut self, compiled: CompiledNativeBlock) -> usize {
        let idx = Self::slot_index(compiled.guest_pc());
        let block_page = compiled.block_page() & PAGE_MASK;
        let bucket = Self::page_bucket(block_page);
        let pgen = self.page_gens[bucket];
        let code_bytes = compiled.code_size_bytes();

        self.release_live_compiled_in_slot(idx);

        let slot = &mut self.slots[idx];
        slot.valid = true;
        slot.guest_pc = compiled.guest_pc();
        slot.block_page = block_page;
        slot.global_epoch = self.global_epoch;
        slot.page_gen = pgen;
        slot.exec_count = self.hot_threshold;
        slot.compile_attempted = true;
        slot.code = Some(SlotCode::Standalone(compiled));

        self.page_compiled_counts[bucket] = self.page_compiled_counts[bucket].saturating_add(1);
        self.compiled_total = self.compiled_total.saturating_add(1);

        self.stats.blocks_compiled = self.stats.blocks_compiled.wrapping_add(1);
        self.stats.native_bytes_emitted = self
            .stats
            .native_bytes_emitted
            .wrapping_add(code_bytes as u64);

        idx
    }

    /// Executes a cached compiled block at `guest_pc` if present and valid.
    ///
    /// Automatically updates [`NativeJitStats`] and invalidates written pages when
    /// `outcome.wrote_memory` is `true`. Zero heap allocations occur on this path.
    pub fn execute_cached<B: JitMemoryBus>(
        &mut self,
        guest_pc: u32,
        ctx: &mut [u8],
        layout: &JitContextLayout,
        bus: &mut B,
        max_cycles: u32,
    ) -> Option<Result<JitExecOutcome, NativeJitError>> {
        let idx = Self::slot_index(guest_pc);
        if !self.slot_is_live(&self.slots[idx], guest_pc) || self.slots[idx].code.is_none() {
            return None;
        }
        Some(self.execute_slot(idx, ctx, layout, bus, max_cycles))
    }

    /// Executes a compiled block directly from a previously probed/looked-up `slot_idx`.
    ///
    /// Automatically updates [`NativeJitStats`] and invalidates written pages when
    /// `outcome.wrote_memory` is `true`. Zero heap allocations occur on this path.
    #[inline]
    pub fn execute_slot<B: JitMemoryBus>(
        &mut self,
        slot_idx: usize,
        ctx: &mut [u8],
        layout: &JitContextLayout,
        bus: &mut B,
        max_cycles: u32,
    ) -> Result<JitExecOutcome, NativeJitError> {
        let outcome = {
            let code = self.slots[slot_idx]
                .code
                .as_ref()
                .ok_or(NativeJitError::InvalidContextLayout)?;
            code.execute(ctx, layout, bus, max_cycles)?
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

    /// Unified hot-path entry point matching [`wasmulator_runtime_jit::BlockCodeCache::execute_or_promote`]:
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
    ) -> Result<Option<JitExecOutcome>, NativeJitError>
    where
        F: FnOnce() -> Option<JitIrBlock>,
        B: JitMemoryBus,
    {
        match self.probe_and_count(guest_pc) {
            NativeCacheProbe::CompiledHit(idx) => self
                .execute_slot(idx, ctx, layout, bus, max_cycles)
                .map(Some),
            NativeCacheProbe::Cold { .. } => Ok(None),
            NativeCacheProbe::PromoteNeeded => {
                let Some(block) = build_ir() else {
                    let idx = Self::slot_index(guest_pc);
                    self.mark_compile_failed(idx, guest_pc, guest_pc & PAGE_MASK);
                    return Ok(None);
                };
                let idx = self.compile_and_insert(&block, layout)?;
                self.execute_slot(idx, ctx, layout, bus, max_cycles)
                    .map(Some)
            }
        }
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
        slot.code = None;
    }

    /// Invalidates all compiled blocks residing on the 4 KiB page containing `page_addr`
    /// in O(1) time.
    ///
    /// Returns immediately without touching page generations or incrementing
    /// `smc_invalidations` when zero live compiled blocks reside on `page_addr`.
    #[inline]
    pub fn invalidate_page(&mut self, page_addr: u32) {
        if self.compiled_total == 0 {
            return;
        }
        let bucket = Self::page_bucket(page_addr);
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

    /// Invalidates every cached block and reclaims executable arena memory when
    /// non-empty (e.g., on CPU reset, I-cache flush, or SaveState load).
    pub fn invalidate_all(&mut self) {
        if self.compiled_total > 0 {
            self.stats.smc_invalidations = self.stats.smc_invalidations.wrapping_add(1);
        }
        if self.arena_bytes > 0 {
            self.reset_arena();
        } else {
            self.bump_global_epoch();
        }
    }

    /// Drops every cached slot referencing the shared arena and frees the underlying
    /// `JITModule` executable pages cleanly before creating a fresh arena.
    fn reset_arena(&mut self) {
        // Clear all slots BEFORE dropping `self.arena` so no `ArenaCompiledEntry`
        // pointer can ever outlive its `JITModule`.
        for slot in self.slots.iter_mut() {
            slot.valid = false;
            slot.compile_attempted = false;
            slot.code = None;
        }
        self.page_compiled_counts.fill(0);
        self.compiled_total = 0;
        self.global_epoch = 1;
        self.arena = LiveJitModule::new(self.compiler.isa());
        self.arena_bytes = 0;
        self.stats.arena_resets = self.stats.arena_resets.wrapping_add(1);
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
                slot.code = None;
            }
        } else {
            self.global_epoch = next;
        }
    }
}

impl Drop for NativeBlockCodeCache {
    fn drop(&mut self) {
        // Clear all slots before `self.arena` drops so no `ArenaCompiledEntry`
        // remains alive when `LiveJitModule::drop` calls `free_memory()`.
        for slot in self.slots.iter_mut() {
            slot.code = None;
        }
    }
}
