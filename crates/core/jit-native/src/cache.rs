// SPDX-License-Identifier: MIT
//! Direct-mapped fixed-slot native Cranelift code cache with O(1) exact
//! 4 KiB page-tagged and byte-exact sub-page self-modifying code (SMC)
//! invalidation, hot-block promotion, and bounded arena memory reclamation.

use core::fmt;

use wasmulator_jit_wasm::{
    JitContextLayout, JitExecOutcome, JitIrBlock, JitMemoryBus, DEFAULT_HOT_THRESHOLD, PAGE_MASK,
    PAGE_SHIFT, PAGE_SIZE,
};

use crate::compiler::{execute_checked, ArenaCompiledEntry, CompiledNativeBlock, LiveJitModule};
use crate::error::NativeJitError;
use crate::CraneliftJitCompiler;

/// Fixed number of direct-mapped cache slots (`16384`, power of two), matching
/// [`wasmulator_jit_wasm::CACHE_SLOTS`].
pub const CACHE_SLOTS: usize = 16384;

/// Fixed number of 4 KiB exact-tagged page-table buckets (`32768`, power of two),
/// matching [`wasmulator_jit_wasm::PAGE_GEN_BUCKETS`].
///
/// Since at most [`CACHE_SLOTS`] (`16384`) distinct pages can hold live compiled
/// blocks at any instant, load factor is strictly bounded below `50%`, guaranteeing
/// O(1) exact page invalidation with zero cross-page hash collisions.
pub const PAGE_GEN_BUCKETS: usize = 32768;

/// Maximum individual pages invalidated in a range before escalating to `invalidate_all`.
const MAX_RANGE_PAGES_BEFORE_GLOBAL: u32 = 16;

/// Soft cap on accumulated machine code bytes in a single [`JITModule`] arena
/// before automatically reclaiming executable memory via arena reset (`32 MiB`).
const ARENA_RECLAIM_BYTES: usize = 32 * 1024 * 1024;

/// Sentinel `page_base` marking an unused page-table slot (terminates linear probe).
/// Valid 4 KiB page bases always have bits `11..=0 == 0`, so `1` and `2` are disjoint.
const PAGE_EMPTY: u32 = 1;

/// Sentinel `page_base` marking a previously occupied slot that was invalidated/released.
const PAGE_TOMBSTONE: u32 = 2;

/// Sentinel intrusive list index indicating end of per-page slot chain.
const NO_SLOT: u16 = u16::MAX;

/// Rebuild threshold (`75%` live + tombstone occupancy) keeping probe chains short.
const PAGE_REBUILD_THRESHOLD: u32 = ((PAGE_GEN_BUCKETS * 3) / 4) as u32;

/// Computes a 64-bit bitmask covering the 64-byte sub-page lines overlapped by
/// inclusive byte offsets `[lo_off, hi_off]` within a 4 KiB page (`0..=4095`).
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
    /// Total compiled block executions that exited via [`wasmulator_jit_wasm::JitOp::Bailout`].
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
    page_idx: u16,
    next_in_page: u16,
    code_start_off: u16,
    code_end_off: u16,
    page_gen: u32,
    exec_count: u32,
    contender_pc: u32,
    contender_count: u32,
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
            page_idx: 0,
            next_in_page: NO_SLOT,
            code_start_off: 0,
            code_end_off: 4095,
            page_gen: 0,
            exec_count: 0,
            contender_pc: 0,
            contender_count: 0,
            compile_attempted: false,
            code: None,
        }
    }
}

/// Direct-mapped fixed-slot Stage 2B Cranelift native code cache with O(1) exact
/// 4 KiB page-tagged and byte-exact sub-page SMC invalidation, and zero heap
/// allocations on hot hits.
///
/// Compiled native code caches are strictly ephemeral host acceleration state and
/// are **never** serialized into `WMLT` SaveStates; call [`Self::invalidate_all`]
/// on SaveState load or CPU reset.
pub struct NativeBlockCodeCache {
    slots: Box<[NativeCacheSlot]>,
    page_table: Box<[PageEntry]>,
    page_live_entries: u32,
    page_tombstones: u32,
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
            page_table: vec![PageEntry::empty(); PAGE_GEN_BUCKETS].into_boxed_slice(),
            page_live_entries: 0,
            page_tombstones: 0,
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

    /// Direct-mapped slot hash matching [`wasmulator_jit_wasm::BlockCodeCache::slot_index`].
    #[inline(always)]
    #[must_use]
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
    fn slot_is_live(&self, slot: &NativeCacheSlot, guest_pc: u32) -> bool {
        if !slot.valid || slot.guest_pc != guest_pc || slot.global_epoch != self.global_epoch {
            return false;
        }
        if slot.code.is_some() {
            slot.page_gen == self.page_table[slot.page_idx as usize].gen
        } else {
            true
        }
    }

    #[inline(always)]
    fn slot_has_live_compiled(&self, slot: &NativeCacheSlot) -> bool {
        slot.valid
            && slot.code.is_some()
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
        // Unlink `idx` from the page's intrusive slot list.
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

    /// Registers live compiled slot `slot_idx` on exact 4 KiB page `block_page`
    /// covering inclusive byte offsets `[start_off, end_off]`, returning `(page_idx, page_gen)`.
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

    /// Compacts tombstones out of `page_table` while preserving every currently
    /// live compiled block without resetting the executable arena.
    fn rebuild_page_table(&mut self) {
        for slot in self.slots.iter_mut() {
            if slot.valid && slot.code.is_some() {
                let live = slot.global_epoch == self.global_epoch
                    && slot.page_gen == self.page_table[slot.page_idx as usize].gen;
                if !live {
                    slot.valid = false;
                    slot.compile_attempted = false;
                    slot.code = None;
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
                && self.slots[s_idx].code.is_some()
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
        if slot.valid
            && slot.guest_pc == guest_pc
            && slot.global_epoch == self.global_epoch
            && slot.page_gen == self.page_table[slot.page_idx as usize].gen
        {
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
                    NativeCacheProbe::PromoteNeeded
                } else {
                    NativeCacheProbe::Cold {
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
            slot.code = None;
            return if slot.exec_count >= self.hot_threshold {
                NativeCacheProbe::PromoteNeeded
            } else {
                NativeCacheProbe::Cold { exec_count: 1 }
            };
        }

        let slot = &mut self.slots[idx];
        if slot.code.is_some() {
            slot.contender_count = 0;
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
        if self.slot_has_live_compiled(&self.slots[idx]) && self.slots[idx].guest_pc != guest_pc {
            self.slots[idx].contender_count = 0;
            return;
        }
        self.mark_compile_failed(idx, guest_pc, guest_pc & PAGE_MASK);
    }

    /// Compiles `block` under `layout` into the shared native code arena and
    /// installs it into the direct-mapped slot for `block.guest_pc`, conservatively
    /// associating it with the full 4 KiB page `[0..=4095]`.
    pub fn compile_and_insert(
        &mut self,
        block: &JitIrBlock,
        layout: &JitContextLayout,
    ) -> Result<usize, NativeJitError> {
        self.compile_and_insert_span(block, layout, 0, 4096)
    }

    /// Compiles `block` under `layout` into the shared native code arena and
    /// installs it with exact sub-page byte span `[code_start_off, code_start_off + code_len_bytes)`
    /// so writes to disjoint data on the same 4 KiB page (such as KallistiOS `krn_stack`
    /// embedded inside `.text`) never trigger false SMC invalidations or recompiles.
    pub fn compile_and_insert_span(
        &mut self,
        block: &JitIrBlock,
        layout: &JitContextLayout,
        code_start_off: u16,
        code_len_bytes: u16,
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
        let code_bytes = entry.code_size_bytes;
        let start_off = code_start_off.min(4095);
        let end_off = start_off
            .saturating_add(code_len_bytes.saturating_sub(1))
            .min(4095);

        self.release_live_compiled_in_slot(idx);
        let (page_idx, page_gen) =
            self.register_compiled_slot(idx, block_page, start_off, end_off);

        let slot = &mut self.slots[idx];
        slot.valid = true;
        slot.guest_pc = entry.guest_pc;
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
        slot.code = Some(SlotCode::Arena(entry));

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
        let code_bytes = compiled.code_size_bytes();

        self.release_live_compiled_in_slot(idx);
        let (page_idx, page_gen) = self.register_compiled_slot(idx, block_page, 0, 4095);

        let slot = &mut self.slots[idx];
        slot.valid = true;
        slot.guest_pc = compiled.guest_pc();
        slot.block_page = block_page;
        slot.global_epoch = self.global_epoch;
        slot.page_idx = page_idx;
        slot.code_start_off = 0;
        slot.code_end_off = 4095;
        slot.page_gen = page_gen;
        slot.exec_count = self.hot_threshold;
        slot.contender_pc = 0;
        slot.contender_count = 0;
        slot.compile_attempted = true;
        slot.code = Some(SlotCode::Standalone(compiled));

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
    /// Automatically updates [`NativeJitStats`] and invalidates written bytes when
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
    /// Automatically updates [`NativeJitStats`] and invalidates written bytes when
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

    /// Unified hot-path entry point matching [`wasmulator_jit_wasm::BlockCodeCache::execute_or_promote`]:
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
        slot.code = None;
    }

    /// Invalidates all compiled blocks residing on the exact 4 KiB page containing
    /// `page_addr` in O(1) time with zero cross-page hash collisions.
    ///
    /// Returns immediately without touching page generations or incrementing
    /// `smc_invalidations` when zero live compiled blocks reside on `page_addr`.
    #[inline]
    pub fn invalidate_page(&mut self, page_addr: u32) {
        if self.compiled_total == 0 {
            return;
        }
        let target = page_addr & PAGE_MASK;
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

    /// Invalidates only compiled blocks on `target_page` whose exact byte span
    /// overlaps inclusive sub-page byte range `[lo_off, hi_off]`.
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
                        // Exact byte overlap: unlink and invalidate this block only!
                        if prev == NO_SLOT {
                            self.page_table[pidx].head_slot = next;
                        } else {
                            self.slots[prev as usize].next_in_page = next;
                        }
                        self.slots[c_idx].next_in_page = NO_SLOT;
                        self.slots[c_idx].valid = false;
                        self.slots[c_idx].compile_attempted = false;
                        self.slots[c_idx].code = None;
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
            slot.next_in_page = NO_SLOT;
            slot.compile_attempted = false;
            slot.code = None;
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
        self.global_epoch = 1;
        self.arena = LiveJitModule::new(self.compiler.isa());
        self.arena_bytes = 0;
        self.stats.arena_resets = self.stats.arena_resets.wrapping_add(1);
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
                slot.code = None;
            }
            for entry in self.page_table.iter_mut() {
                entry.gen = 1;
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

#[cfg(test)]
mod tests {
    use super::*;
    use wasmulator_jit_wasm::JitOp;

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
        let Ok(mut cache) = NativeBlockCodeCache::with_hot_threshold(1) else {
            return; // Host architecture unsupported
        };
        let layout = test_layout();

        let code_page = 0x0C01_0000u32;
        let code_bucket = NativeBlockCodeCache::page_bucket(code_page);

        // Find three distinct pages whose initial hash collides with `code_page`.
        let mut colliding_pages = Vec::new();
        let mut cand = 0x0400_0000u32;
        while colliding_pages.len() < 3 {
            if cand != code_page && NativeBlockCodeCache::page_bucket(cand) == code_bucket {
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
            NativeBlockCodeCache::slot_index(pc1),
            NativeBlockCodeCache::slot_index(pc2)
        );

        let b1 = nop_block(pc1, code_page);
        let b2 = nop_block(pc2, code_page_2);
        cache.compile_and_insert(&b1, &layout).expect("compile b1");
        cache.compile_and_insert(&b2, &layout).expect("compile b2");
        assert!(cache.contains(pc1));
        assert!(cache.contains(pc2));
        assert_eq!(cache.compiled_live_count(), 2);

        // Invalidating colliding non-code pages MUST NOT invalidate pc1 or pc2!
        cache.invalidate_page(non_code_colliding);
        cache.invalidate_page(non_code_colliding_2 + 0x456);
        assert!(cache.contains(pc1));
        assert!(cache.contains(pc2));
        assert_eq!(cache.stats().smc_invalidations, 0);
        assert_eq!(cache.compiled_live_count(), 2);

        // Invalidating `code_page` MUST invalidate pc1 while preserving colliding `code_page_2`!
        cache.invalidate_page(code_page + 0x100);
        assert!(!cache.contains(pc1));
        assert!(cache.contains(pc2));
        assert_eq!(cache.stats().smc_invalidations, 1);
        assert_eq!(cache.compiled_live_count(), 1);

        // Tombstoned head MUST NOT break lookup of colliding `code_page_2`!
        cache.invalidate_page(code_page_2);
        assert!(!cache.contains(pc2));
        assert_eq!(cache.stats().smc_invalidations, 2);
        assert_eq!(cache.compiled_live_count(), 0);
    }

    #[test]
    fn test_subpage_disjoint_data_write_preserves_code_on_same_page() {
        let Ok(mut cache) = NativeBlockCodeCache::with_hot_threshold(1) else {
            return;
        };
        let layout = test_layout();

        // Model KOS `entry.s`: `krn_stack` at 0x0C06_0000..0x0C06_007C, `_irq_save_regs` at 0x0C06_007C..0x0C06_009C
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

        // Writing `krn_stack` at 0x0C06_0078..=0x0C06_007B (immediately adjacent to 0x07C!)
        // MUST NOT invalidate either compiled block!
        cache.invalidate_range(page + 0x078, page + 0x07B);
        assert!(cache.contains(pc_irq));
        assert!(cache.contains(pc_vmu));
        assert_eq!(cache.stats().smc_invalidations, 0);

        // Writing into `pc_irq` bytes (0x0C06_0080..=0x0C06_0083) invalidates ONLY `pc_irq`, keeping `pc_vmu`!
        cache.invalidate_range(page + 0x080, page + 0x083);
        assert!(!cache.contains(pc_irq));
        assert!(cache.contains(pc_vmu));
        assert_eq!(cache.stats().smc_invalidations, 1);
    }
}
