// SPDX-License-Identifier: MIT
//! Direct-mapped fixed-slot compiled block cache with O(1) exact 4 KiB
//! page-tagged and byte-exact sub-page self-modifying code (SMC) invalidation
//! and hot-block promotion.

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;

use crate::ir::{JitContextLayout, JitIrBlock, PAGE_MASK, PAGE_SHIFT, PAGE_SIZE};
use crate::runner::{JitExecError, JitExecOutcome, JitMemoryBus, WasmBlockHost};
use crate::wasm_emit::{CompiledWasmBlock, JitCompileError, WasmJitCompiler};
use crate::{JitStats, DEFAULT_HOT_THRESHOLD};

/// Fixed number of direct-mapped cache slots (`16384`, power of two).
pub const CACHE_SLOTS: usize = 16384;

/// Fixed number of 4 KiB exact-tagged page-table buckets (`32768`, power of two).
///
/// Since at most [`CACHE_SLOTS`] (`16384`) distinct pages can hold live compiled
/// blocks at any instant, load factor is strictly bounded below `50%`, guaranteeing
/// O(1) exact page invalidation with zero cross-page hash collisions.
pub const PAGE_GEN_BUCKETS: usize = 32768;

/// Maximum individual pages invalidated in a range before escalating to `invalidate_all`.
const MAX_RANGE_PAGES_BEFORE_GLOBAL: u32 = 16;

/// Sentinel `page_base` marking an unused page-table slot (terminates linear probe).
/// Valid 4 KiB page bases always have bits `11..=0 == 0`, so `1` and `2` are disjoint.
const PAGE_EMPTY: u32 = 1;

/// Sentinel `page_base` marking a previously occupied slot that was invalidated/released.
const PAGE_TOMBSTONE: u32 = 2;

/// Sentinel intrusive list index indicating end of per-page slot chain.
const NO_SLOT: u16 = u16::MAX;

/// Rebuild threshold (`75%` live + tombstone occupancy) keeping probe chains short.
const PAGE_REBUILD_THRESHOLD: u32 = ((PAGE_GEN_BUCKETS * 3) / 4) as u32;

#[inline(always)]
const fn line_mask_64(lo_off: u16, hi_off: u16) -> u64 {
    let b0 = (lo_off >> 6) & 63;
    let b1 = (hi_off >> 6) & 63;
    let span = b1.saturating_sub(b0);
    if span >= 63 {
        u64::MAX
    } else {
        ((1u64 << (span + 1)) - 1) << b0
    }
}

#[derive(Copy, Clone, Debug)]
struct PageEntry {
    /// Exact 4 KiB page base (`addr & PAGE_MASK`), or [`PAGE_EMPTY`] / [`PAGE_TOMBSTONE`].
    page_base: u32,
    /// Monotonic generation counter for this table slot (`>= 1`).
    gen: u32,
    /// Conservative 64-byte sub-page line occupancy mask of compiled code bytes on this page.
    code_lines_mask: u64,
    /// Head of intrusive singly-linked list of live compiled slots on this page, or [`NO_SLOT`].
    head_slot: u16,
    /// Number of currently live compiled blocks residing on this exact `page_base`.
    compiled_count: u16,
}

impl PageEntry {
    const fn empty() -> Self {
        Self {
            page_base: PAGE_EMPTY,
            gen: 1,
            code_lines_mask: 0,
            head_slot: NO_SLOT,
            compiled_count: 0,
        }
    }
}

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
    page_idx: u16,
    next_in_page: u16,
    code_start_off: u16,
    code_end_off: u16,
    page_gen: u32,
    exec_count: u32,
    contender_pc: u32,
    contender_count: u32,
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
            page_idx: 0,
            next_in_page: NO_SLOT,
            code_start_off: 0,
            code_end_off: 4095,
            page_gen: 0,
            exec_count: 0,
            contender_pc: 0,
            contender_count: 0,
            compile_attempted: false,
            instance: None,
        }
    }
}

/// Direct-mapped fixed-slot Stage 2 WASM-JIT code cache with O(1) exact 4 KiB
/// page-tagged and byte-exact sub-page SMC invalidation, and zero heap churn on hot hits.
#[derive(Clone, Debug)]
pub struct BlockCodeCache<H: WasmBlockHost> {
    slots: Box<[CacheSlot<H::Instance>]>,
    page_table: Box<[PageEntry]>,
    page_live_entries: u32,
    page_tombstones: u32,
    /// Total number of currently live compiled block instances across all pages.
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
            page_table: vec![PageEntry::empty(); PAGE_GEN_BUCKETS].into_boxed_slice(),
            page_live_entries: 0,
            page_tombstones: 0,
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

    /// Initial linear-probe bucket index for a 4 KiB guest page base or address.
    #[inline(always)]
    const fn page_bucket(addr: u32) -> usize {
        let page_num = addr >> PAGE_SHIFT;
        let mixed = page_num.wrapping_mul(0x9E37_79B9);
        ((mixed ^ (mixed >> 16)) as usize) & (PAGE_GEN_BUCKETS - 1)
    }

    #[inline(always)]
    fn slot_is_live(&self, slot: &CacheSlot<H::Instance>, guest_pc: u32) -> bool {
        if !slot.valid || slot.guest_pc != guest_pc || slot.global_epoch != self.global_epoch {
            return false;
        }
        if slot.instance.is_some() {
            slot.page_gen == self.page_table[slot.page_idx as usize].gen
        } else {
            true
        }
    }

    /// Looks up a currently valid, compiled block instance for `guest_pc` without
    /// modifying profiling counters.
    #[inline]
    pub fn lookup(&self, guest_pc: u32) -> Option<&H::Instance> {
        let idx = Self::slot_index(guest_pc);
        let slot = &self.slots[idx];
        if slot.valid
            && slot.guest_pc == guest_pc
            && slot.global_epoch == self.global_epoch
            && slot.page_gen == self.page_table[slot.page_idx as usize].gen
        {
            slot.instance.as_ref()
        } else {
            None
        }
    }

    /// Looks up a currently valid, compiled slot index for `guest_pc` without
    /// modifying profiling counters.
    #[inline(always)]
    pub fn lookup_slot(&self, guest_pc: u32) -> Option<usize> {
        let idx = Self::slot_index(guest_pc);
        let slot = &self.slots[idx];
        if slot.valid
            && slot.guest_pc == guest_pc
            && slot.global_epoch == self.global_epoch
            && slot.instance.is_some()
            && slot.page_gen == self.page_table[slot.page_idx as usize].gen
        {
            Some(idx)
        } else {
            None
        }
    }

    #[inline(always)]
    fn slot_has_live_compiled(&self, slot: &CacheSlot<H::Instance>) -> bool {
        slot.valid
            && slot.instance.is_some()
            && slot.global_epoch == self.global_epoch
            && slot.page_gen == self.page_table[slot.page_idx as usize].gen
    }

    #[inline]
    fn release_live_compiled_in_slot(&mut self, idx: usize) {
        if !self.slot_has_live_compiled(&self.slots[idx]) {
            return;
        }
        let pidx = self.slots[idx].page_idx as usize;
        let target = idx as u16;
        let mut cur = self.page_table[pidx].head_slot;
        let mut prev = NO_SLOT;
        while cur != NO_SLOT {
            let next = self.slots[cur as usize].next_in_page;
            if cur == target {
                if prev == NO_SLOT {
                    self.page_table[pidx].head_slot = next;
                } else {
                    self.slots[prev as usize].next_in_page = next;
                }
                self.slots[idx].next_in_page = NO_SLOT;
                break;
            }
            prev = cur;
            cur = next;
        }

        let entry = &mut self.page_table[pidx];
        entry.compiled_count = entry.compiled_count.saturating_sub(1);
        self.compiled_total = self.compiled_total.saturating_sub(1);
        if entry.compiled_count == 0 {
            entry.head_slot = NO_SLOT;
            entry.code_lines_mask = 0;
            entry.page_base = PAGE_TOMBSTONE;
            self.page_live_entries = self.page_live_entries.saturating_sub(1);
            self.page_tombstones = self.page_tombstones.saturating_add(1);
            let next = entry.gen.wrapping_add(1);
            if next == 0 {
                entry.gen = 1;
                self.bump_global_epoch();
            } else {
                entry.gen = next;
            }
        }
    }

    fn register_compiled_slot(
        &mut self,
        slot_idx: usize,
        block_page: u32,
        start_off: u16,
        end_off: u16,
    ) -> (u16, u32) {
        if self.page_live_entries + self.page_tombstones >= PAGE_REBUILD_THRESHOLD {
            self.rebuild_page_table();
        }
        let mask = PAGE_GEN_BUCKETS - 1;
        let line_bits = line_mask_64(start_off, end_off);
        let mut idx = Self::page_bucket(block_page);
        let mut first_tombstone: Option<usize> = None;
        loop {
            let base = self.page_table[idx].page_base;
            if base == block_page {
                let prev_head = self.page_table[idx].head_slot;
                self.slots[slot_idx].next_in_page = prev_head;
                self.page_table[idx].head_slot = slot_idx as u16;
                self.page_table[idx].code_lines_mask |= line_bits;
                self.page_table[idx].compiled_count =
                    self.page_table[idx].compiled_count.saturating_add(1);
                return (idx as u16, self.page_table[idx].gen);
            }
            if base == PAGE_EMPTY {
                let target_idx = first_tombstone.unwrap_or(idx);
                if first_tombstone.is_some() {
                    self.page_tombstones = self.page_tombstones.saturating_sub(1);
                }
                self.slots[slot_idx].next_in_page = NO_SLOT;
                let entry = &mut self.page_table[target_idx];
                entry.page_base = block_page;
                entry.code_lines_mask = line_bits;
                entry.head_slot = slot_idx as u16;
                entry.compiled_count = 1;
                self.page_live_entries = self.page_live_entries.saturating_add(1);
                return (target_idx as u16, entry.gen);
            }
            if base == PAGE_TOMBSTONE && first_tombstone.is_none() {
                first_tombstone = Some(idx);
            }
            idx = (idx + 1) & mask;
        }
    }

    fn rebuild_page_table(&mut self) {
        for slot in self.slots.iter_mut() {
            if slot.valid && slot.instance.is_some() {
                let live = slot.global_epoch == self.global_epoch
                    && slot.page_gen == self.page_table[slot.page_idx as usize].gen;
                if !live {
                    slot.valid = false;
                    slot.compile_attempted = false;
                    slot.instance = None;
                }
            }
            slot.next_in_page = NO_SLOT;
        }
        for entry in self.page_table.iter_mut() {
            entry.page_base = PAGE_EMPTY;
            entry.gen = 1;
            entry.code_lines_mask = 0;
            entry.head_slot = NO_SLOT;
            entry.compiled_count = 0;
        }
        self.page_live_entries = 0;
        self.page_tombstones = 0;
        self.compiled_total = 0;

        let mask = PAGE_GEN_BUCKETS - 1;
        for s_idx in 0..CACHE_SLOTS {
            let is_live = self.slots[s_idx].valid
                && self.slots[s_idx].instance.is_some()
                && self.slots[s_idx].global_epoch == self.global_epoch;
            if !is_live {
                continue;
            }
            let block_page = self.slots[s_idx].block_page;
            let line_bits = line_mask_64(
                self.slots[s_idx].code_start_off,
                self.slots[s_idx].code_end_off,
            );
            let mut idx = Self::page_bucket(block_page);
            loop {
                let base = self.page_table[idx].page_base;
                if base == block_page {
                    let prev_head = self.page_table[idx].head_slot;
                    self.slots[s_idx].next_in_page = prev_head;
                    self.page_table[idx].head_slot = s_idx as u16;
                    self.page_table[idx].code_lines_mask |= line_bits;
                    self.page_table[idx].compiled_count =
                        self.page_table[idx].compiled_count.saturating_add(1);
                    self.slots[s_idx].page_idx = idx as u16;
                    self.slots[s_idx].page_gen = self.page_table[idx].gen;
                    self.compiled_total = self.compiled_total.saturating_add(1);
                    break;
                }
                if base == PAGE_EMPTY {
                    self.slots[s_idx].next_in_page = NO_SLOT;
                    self.page_table[idx].page_base = block_page;
                    self.page_table[idx].code_lines_mask = line_bits;
                    self.page_table[idx].head_slot = s_idx as u16;
                    self.page_table[idx].compiled_count = 1;
                    self.page_table[idx].gen = 1;
                    self.slots[s_idx].page_idx = idx as u16;
                    self.slots[s_idx].page_gen = 1;
                    self.page_live_entries = self.page_live_entries.saturating_add(1);
                    self.compiled_total = self.compiled_total.saturating_add(1);
                    break;
                }
                idx = (idx + 1) & mask;
            }
        }
    }

    fn clear_page_table(&mut self) {
        if self.page_live_entries > 0 || self.page_tombstones > 0 {
            for entry in self.page_table.iter_mut() {
                entry.page_base = PAGE_EMPTY;
                entry.code_lines_mask = 0;
                entry.head_slot = NO_SLOT;
                entry.compiled_count = 0;
            }
            self.page_live_entries = 0;
            self.page_tombstones = 0;
        }
        self.compiled_total = 0;
    }

    /// Probes the cache for `guest_pc` and updates its hotness profile counter.
    ///
    /// Zero heap allocations occur on any path.
    pub fn probe_and_count(&mut self, guest_pc: u32) -> CacheProbe {
        let idx = Self::slot_index(guest_pc);
        let page = guest_pc & PAGE_MASK;

        let is_live = self.slot_is_live(&self.slots[idx], guest_pc);
        if !is_live {
            if self.slot_has_live_compiled(&self.slots[idx]) {
                // Protect an actively executing compiled block from eviction by
                // cold or ping-ponging contenders until the contender proves hot
                // consecutively across `hot_threshold` probes.
                let slot = &mut self.slots[idx];
                if slot.contender_pc == guest_pc {
                    slot.contender_count = slot.contender_count.saturating_add(1);
                } else {
                    slot.contender_pc = guest_pc;
                    slot.contender_count = 1;
                }
                return if slot.contender_count >= self.hot_threshold {
                    CacheProbe::PromoteNeeded
                } else {
                    CacheProbe::Cold {
                        exec_count: slot.contender_count,
                    }
                };
            }
            self.release_live_compiled_in_slot(idx);
            let gepoch = self.global_epoch;
            let slot = &mut self.slots[idx];
            slot.valid = true;
            slot.guest_pc = guest_pc;
            slot.block_page = page;
            slot.global_epoch = gepoch;
            slot.page_idx = 0;
            slot.next_in_page = NO_SLOT;
            slot.code_start_off = 0;
            slot.code_end_off = 4095;
            slot.page_gen = 0;
            slot.exec_count = 1;
            slot.contender_pc = 0;
            slot.contender_count = 0;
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
            slot.contender_count = 0;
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
        if self.slot_has_live_compiled(&self.slots[idx]) && self.slots[idx].guest_pc != guest_pc {
            self.slots[idx].contender_count = 0;
            return;
        }
        self.mark_compile_failed(idx, guest_pc, guest_pc & PAGE_MASK);
    }

    /// Compiles `block` under `layout`, instantiates it via the host, and installs
    /// it into the direct-mapped slot for `block.guest_pc`.
    pub fn compile_and_insert(
        &mut self,
        block: &JitIrBlock,
        layout: &JitContextLayout,
    ) -> Result<usize, CacheCompileError> {
        self.compile_and_insert_span(block, layout, 0, 4096)
    }

    /// Compiles `block` under `layout` and installs it with exact sub-page byte
    /// span `[code_start_off, code_start_off + code_len_bytes)` for byte-exact
    /// SMC invalidation on mixed code+data pages.
    pub fn compile_and_insert_span(
        &mut self,
        block: &JitIrBlock,
        layout: &JitContextLayout,
        code_start_off: u16,
        code_len_bytes: u16,
    ) -> Result<usize, CacheCompileError> {
        let idx = Self::slot_index(block.guest_pc);
        let compiled = match WasmJitCompiler::compile(block, layout) {
            Ok(c) => c,
            Err(e) => {
                self.mark_compile_failed(idx, block.guest_pc, block.block_page);
                return Err(CacheCompileError::Compile(e));
            }
        };
        match self.insert_compiled_span(&compiled, code_start_off, code_len_bytes) {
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
        self.insert_compiled_span(compiled, 0, 4096)
    }

    /// Instantiates a pre-compiled [`CompiledWasmBlock`] with an exact sub-page byte span.
    pub fn insert_compiled_span(
        &mut self,
        compiled: &CompiledWasmBlock,
        code_start_off: u16,
        code_len_bytes: u16,
    ) -> Result<usize, JitExecError> {
        let instance = self.host.instantiate(compiled)?;
        let idx = Self::slot_index(compiled.guest_pc);
        let block_page = compiled.block_page & PAGE_MASK;
        let start_off = code_start_off.min(4095);
        let end_off = start_off
            .saturating_add(code_len_bytes.saturating_sub(1))
            .min(4095);

        self.release_live_compiled_in_slot(idx);
        let (page_idx, page_gen) =
            self.register_compiled_slot(idx, block_page, start_off, end_off);

        let slot = &mut self.slots[idx];
        slot.valid = true;
        slot.guest_pc = compiled.guest_pc;
        slot.block_page = block_page;
        slot.global_epoch = self.global_epoch;
        slot.page_idx = page_idx;
        slot.code_start_off = start_off;
        slot.code_end_off = end_off;
        slot.page_gen = page_gen;
        slot.exec_count = self.hot_threshold;
        slot.contender_pc = 0;
        slot.contender_count = 0;
        slot.compile_attempted = true;
        slot.instance = Some(instance);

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
    /// Automatically updates [`JitStats`] and invalidates written bytes when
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

    /// Executes a compiled block directly from a previously looked-up `slot_idx`
    /// without re-hashing `guest_pc`.
    #[inline]
    pub fn execute_slot<B: JitMemoryBus>(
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

        self.slots[slot_idx].contender_count = 0;
        self.stats.blocks_executed = self.stats.blocks_executed.wrapping_add(1);
        if outcome.bailed_out {
            self.stats.bailouts = self.stats.bailouts.wrapping_add(1);
        }
        if outcome.wrote_memory {
            self.invalidate_range(outcome.write_min, outcome.write_max);
        }
        Ok(outcome)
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

    fn mark_compile_failed(&mut self, idx: usize, guest_pc: u32, block_page: u32) {
        self.release_live_compiled_in_slot(idx);
        let page = block_page & PAGE_MASK;
        let gepoch = self.global_epoch;
        let slot = &mut self.slots[idx];
        slot.valid = true;
        slot.guest_pc = guest_pc;
        slot.block_page = page;
        slot.global_epoch = gepoch;
        slot.page_idx = 0;
        slot.next_in_page = NO_SLOT;
        slot.code_start_off = 0;
        slot.code_end_off = 4095;
        slot.page_gen = 0;
        slot.compile_attempted = true;
        slot.instance = None;
    }

    /// Invalidates all compiled blocks residing on the exact 4 KiB page containing
    /// `page` (either a 4 KiB page base or any byte address inside that page) in
    /// O(1) time with zero cross-page hash collisions.
    ///
    /// Returns immediately without touching page generations or incrementing
    /// `smc_invalidations` when zero live compiled blocks reside on `page`.
    #[inline]
    pub fn invalidate_page(&mut self, page: u32) {
        if self.compiled_total == 0 {
            return;
        }
        let target = page & PAGE_MASK;
        let mask = PAGE_GEN_BUCKETS - 1;
        let mut idx = Self::page_bucket(target);
        loop {
            let base = self.page_table[idx].page_base;
            if base == target {
                let count = self.page_table[idx].compiled_count;
                self.page_table[idx].compiled_count = 0;
                self.page_table[idx].head_slot = NO_SLOT;
                self.page_table[idx].code_lines_mask = 0;
                self.page_table[idx].page_base = PAGE_TOMBSTONE;
                self.page_live_entries = self.page_live_entries.saturating_sub(1);
                self.page_tombstones = self.page_tombstones.saturating_add(1);
                self.compiled_total = self.compiled_total.saturating_sub(u32::from(count));
                self.stats.smc_invalidations = self.stats.smc_invalidations.wrapping_add(1);
                let next = self.page_table[idx].gen.wrapping_add(1);
                if next == 0 {
                    self.page_table[idx].gen = 1;
                    self.bump_global_epoch();
                } else {
                    self.page_table[idx].gen = next;
                }
                return;
            }
            if base == PAGE_EMPTY {
                return;
            }
            idx = (idx + 1) & mask;
        }
    }

    #[inline]
    fn invalidate_page_span(&mut self, target_page: u32, lo_off: u16, hi_off: u16) {
        if self.compiled_total == 0 {
            return;
        }
        if lo_off == 0 && hi_off >= 4095 {
            self.invalidate_page(target_page);
            return;
        }
        let target = target_page & PAGE_MASK;
        let mask = PAGE_GEN_BUCKETS - 1;
        let mut pidx = Self::page_bucket(target);
        loop {
            let base = self.page_table[pidx].page_base;
            if base == target {
                let wmask = line_mask_64(lo_off, hi_off);
                if (self.page_table[pidx].code_lines_mask & wmask) == 0 {
                    return;
                }
                let mut cur = self.page_table[pidx].head_slot;
                let mut prev = NO_SLOT;
                let mut new_lines_mask = 0u64;
                let mut removed = 0u16;
                while cur != NO_SLOT {
                    let c_idx = cur as usize;
                    let next = self.slots[c_idx].next_in_page;
                    let s_lo = self.slots[c_idx].code_start_off;
                    let s_hi = self.slots[c_idx].code_end_off;
                    if s_lo <= hi_off && lo_off <= s_hi {
                        if prev == NO_SLOT {
                            self.page_table[pidx].head_slot = next;
                        } else {
                            self.slots[prev as usize].next_in_page = next;
                        }
                        self.slots[c_idx].next_in_page = NO_SLOT;
                        self.slots[c_idx].valid = false;
                        self.slots[c_idx].compile_attempted = false;
                        self.slots[c_idx].instance = None;
                        removed = removed.saturating_add(1);
                    } else {
                        new_lines_mask |= line_mask_64(s_lo, s_hi);
                        prev = cur;
                    }
                    cur = next;
                }
                self.page_table[pidx].code_lines_mask = new_lines_mask;
                if removed > 0 {
                    self.page_table[pidx].compiled_count =
                        self.page_table[pidx].compiled_count.saturating_sub(removed);
                    self.compiled_total = self.compiled_total.saturating_sub(u32::from(removed));
                    self.stats.smc_invalidations = self.stats.smc_invalidations.wrapping_add(1);
                    if self.page_table[pidx].compiled_count == 0 {
                        self.page_table[pidx].head_slot = NO_SLOT;
                        self.page_table[pidx].code_lines_mask = 0;
                        self.page_table[pidx].page_base = PAGE_TOMBSTONE;
                        self.page_live_entries = self.page_live_entries.saturating_sub(1);
                        self.page_tombstones = self.page_tombstones.saturating_add(1);
                        let next_gen = self.page_table[pidx].gen.wrapping_add(1);
                        if next_gen == 0 {
                            self.page_table[pidx].gen = 1;
                            self.bump_global_epoch();
                        } else {
                            self.page_table[pidx].gen = next_gen;
                        }
                    }
                }
                return;
            }
            if base == PAGE_EMPTY {
                return;
            }
            pidx = (pidx + 1) & mask;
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
        if p0 == p1 {
            self.invalidate_page_span(p0, (min & 0xFFF) as u16, (max & 0xFFF) as u16);
            return;
        }
        let span_pages = (p1 - p0) >> PAGE_SHIFT;
        if span_pages <= MAX_RANGE_PAGES_BEFORE_GLOBAL {
            self.invalidate_page_span(p0, (min & 0xFFF) as u16, 4095);
            let mut p = p0.wrapping_add(PAGE_SIZE);
            while p != p1 {
                self.invalidate_page(p);
                p = p.wrapping_add(PAGE_SIZE);
            }
            self.invalidate_page_span(p1, 0, (max & 0xFFF) as u16);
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
        self.clear_page_table();
        let next = self.global_epoch.wrapping_add(1);
        if next == 0 {
            self.global_epoch = 1;
            for slot in self.slots.iter_mut() {
                slot.valid = false;
                slot.next_in_page = NO_SLOT;
                slot.compile_attempted = false;
                slot.instance = None;
            }
            for entry in self.page_table.iter_mut() {
                entry.gen = 1;
            }
        } else {
            self.global_epoch = next;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::JitOp;
    use crate::runner::EmbeddedWasmRunner;

    fn test_layout() -> JitContextLayout {
        JitContextLayout {
            ctx_size: 64,
            pc_off: 0,
            store_flag_off: 4,
            store_min_off: 8,
            store_max_off: 12,
            block_page_off: 16,
        }
    }

    fn nop_block(guest_pc: u32, block_page: u32) -> JitIrBlock {
        let mut block = JitIrBlock::new(guest_pc);
        block.block_page = block_page;
        block.guest_cycles = 1;
        block.guest_insns = 1;
        block.push(JitOp::AddCycles(1));
        block.push(JitOp::Exit {
            next_pc: guest_pc.wrapping_add(4),
        });
        block
    }

    #[test]
    fn test_non_colliding_exact_page_invalidation() {
        let mut cache = BlockCodeCache::with_hot_threshold(EmbeddedWasmRunner::default(), 1);
        let layout = test_layout();

        let code_page = 0x0C01_0000u32;
        let code_bucket = BlockCodeCache::<EmbeddedWasmRunner>::page_bucket(code_page);

        let mut colliding_pages = Vec::new();
        let mut cand = 0x0400_0000u32;
        while colliding_pages.len() < 3 {
            if cand != code_page
                && BlockCodeCache::<EmbeddedWasmRunner>::page_bucket(cand) == code_bucket
            {
                colliding_pages.push(cand);
            }
            cand = cand.wrapping_add(PAGE_SIZE);
        }
        let non_code_colliding = colliding_pages[0];
        let code_page_2 = colliding_pages[1];
        let non_code_colliding_2 = colliding_pages[2];

        let pc1 = 0x8C01_0010u32;
        let pc2 = 0x8000_0020u32 | (code_page_2 & 0x0FFF_F000);
        assert_ne!(
            BlockCodeCache::<EmbeddedWasmRunner>::slot_index(pc1),
            BlockCodeCache::<EmbeddedWasmRunner>::slot_index(pc2)
        );

        let b1 = nop_block(pc1, code_page);
        let b2 = nop_block(pc2, code_page_2);
        cache.compile_and_insert(&b1, &layout).expect("compile b1");
        cache.compile_and_insert(&b2, &layout).expect("compile b2");
        assert!(cache.lookup_slot(pc1).is_some());
        assert!(cache.lookup_slot(pc2).is_some());

        // Colliding non-code pages MUST NOT invalidate pc1 or pc2!
        cache.invalidate_page(non_code_colliding);
        cache.invalidate_page(non_code_colliding_2 + 0x789);
        assert!(cache.lookup_slot(pc1).is_some());
        assert!(cache.lookup_slot(pc2).is_some());
        assert_eq!(cache.stats().smc_invalidations, 0);

        // Invalidating `code_page` MUST invalidate pc1 while preserving colliding `code_page_2`!
        cache.invalidate_page(code_page + 0x200);
        assert!(cache.lookup_slot(pc1).is_none());
        assert!(cache.lookup_slot(pc2).is_some());
        assert_eq!(cache.stats().smc_invalidations, 1);

        // Tombstoned head MUST NOT break lookup of colliding `code_page_2`!
        cache.invalidate_page(code_page_2);
        assert!(cache.lookup_slot(pc2).is_none());
        assert_eq!(cache.stats().smc_invalidations, 2);
    }

    #[test]
    fn test_subpage_disjoint_data_write_preserves_code_on_same_page() {
        let mut cache = BlockCodeCache::with_hot_threshold(EmbeddedWasmRunner::default(), 1);
        let layout = test_layout();

        let page = 0x0C06_0000u32;
        let pc_irq = 0x8C06_007Cu32;
        let pc_vmu = 0x8C06_09B0u32;
        let b_irq = nop_block(pc_irq, page);
        let b_vmu = nop_block(pc_vmu, page);
        cache
            .compile_and_insert_span(&b_irq, &layout, 0x07C, 32)
            .expect("compile irq");
        cache
            .compile_and_insert_span(&b_vmu, &layout, 0x9B0, 64)
            .expect("compile vmu");

        // Writing `krn_stack` immediately adjacent to `_irq_save_regs` MUST NOT invalidate!
        cache.invalidate_range(page + 0x078, page + 0x07B);
        assert!(cache.lookup_slot(pc_irq).is_some());
        assert!(cache.lookup_slot(pc_vmu).is_some());
        assert_eq!(cache.stats().smc_invalidations, 0);

        // Overwriting actual code bytes invalidates ONLY the overlapping block!
        cache.invalidate_range(page + 0x080, page + 0x083);
        assert!(cache.lookup_slot(pc_irq).is_none());
        assert!(cache.lookup_slot(pc_vmu).is_some());
        assert_eq!(cache.stats().smc_invalidations, 1);
    }
}
