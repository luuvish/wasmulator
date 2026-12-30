// SPDX-License-Identifier: MIT
//! Static-dispatch [`BlockExecutor`] trait, [`InterpreterExecutor`], and Stage 1
//! [`DecodedBlockCache`] for Hitachi SH-4.
//!
//! Pre-decodes 16-bit SH-4 basic blocks once into compact [`DecodedOp`] arrays
//! (up to 64 instructions strictly within one 4 KiB virtual & physical page) with
//! pre-resolved `(branch, delay_slot)` pairs, O(1) exact 4 KiB physical-page SMC
//! invalidation (zero cross-page hash collisions), automatic ITLB/UTLB and
//! `CCR.ICI` I-cache epoch invalidation, direct-mode block-to-block chaining
//! with batched TMU cycle accounting, and O(1) idle-loop (`BRA -2; NOP`) fast-exit.

#[cfg(feature = "alloc")]
use alloc::boxed::Box;
#[cfg(feature = "alloc")]
use alloc::vec;

use crate::ir::{DecodedOp, OpKind, StoreSpan};
use crate::isa::{decode_sh4, execute_op};
use crate::{BusSh4, Sh4State};

/// Maximum number of pre-decoded 16-bit micro-ops stored in one cached basic block.
pub const MAX_BLOCK_OPS: usize = 64;

/// Page shift matching 4 KiB Fastmem / SMC invalidation pages (`4096` bytes).
pub const PAGE_SHIFT: u32 = 12;

/// 4 KiB page address mask (`!0xFFF`).
pub const PAGE_MASK: u32 = !((1u32 << PAGE_SHIFT) - 1);

#[cfg(feature = "alloc")]
const CACHE_SLOTS: usize = 8192;
#[cfg(not(feature = "alloc"))]
const CACHE_SLOTS: usize = 32;

#[cfg(feature = "alloc")]
const PAGE_GEN_BUCKETS: usize = 16384;
#[cfg(not(feature = "alloc"))]
const PAGE_GEN_BUCKETS: usize = 64;

/// Sentinel `page_base` marking an unused page-table slot (terminates linear probe).
const PAGE_EMPTY: u32 = 1;

/// Sentinel `page_base` marking a previously occupied slot that was invalidated/released.
const PAGE_TOMBSTONE: u32 = 2;

/// Sentinel intrusive list index indicating end of per-page slot chain.
const NO_SLOT: u16 = u16::MAX;

/// Rebuild threshold (`75%` occupancy) keeping probe chains short.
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
    /// Exact physical 4 KiB page base (`phys_addr & PAGE_MASK`), or sentinel.
    page_base: u32,
    /// Monotonic generation counter for this table slot (`>= 1`).
    gen: u32,
    /// Conservative 64-byte sub-page line occupancy mask of decoded code bytes on this page.
    code_lines_mask: u64,
    /// Head of intrusive singly-linked list of live decoded blocks on this page, or [`NO_SLOT`].
    head_slot: u16,
    /// Number of currently live decoded blocks residing on this exact `page_base`.
    decoded_count: u16,
}

impl PageEntry {
    const fn empty() -> Self {
        Self {
            page_base: PAGE_EMPTY,
            gen: 1,
            code_lines_mask: 0,
            head_slot: NO_SLOT,
            decoded_count: 0,
        }
    }
}

/// Static-dispatch basic-block execution backend for [`crate::CpuSh4`].
///
/// Implemented by:
/// - [`InterpreterExecutor`] — exact single-instruction reference executor
/// - [`DecodedBlockCache`] — Stage 1 pre-decoded IR superblock interpreter
/// - `Sh4WasmJitBackend` (`jit-wasm` / `wasm-jit` feature) — Stage 2A `wasmulator-jit-wasm`
/// - `Sh4NativeJitBackend` (`native-jit` feature) — Stage 2B `wasmulator-jit-native` (Cranelift)
pub trait BlockExecutor: Default {
    /// Execute instructions/blocks until at least `max_cycles` have elapsed
    /// (or `0` if `max_cycles == 0`), or until [`BusSh4::should_yield`] requests early exit.
    fn execute_block<B: BusSh4>(
        &mut self,
        state: &mut Sh4State,
        bus: &mut B,
        max_cycles: u32,
    ) -> u32;

    /// Invalidate cached blocks residing on the physical 4 KiB page containing `phys_addr`.
    fn invalidate_page(&mut self, phys_addr: u32);

    /// Invalidate all cached blocks (e.g., on `CCR.ICI`, `LDTLB`, DMA, or SaveState load).
    fn invalidate_all(&mut self);
}

/// Zero-size exact single-instruction reference executor implementing [`BlockExecutor`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct InterpreterExecutor;

impl BlockExecutor for InterpreterExecutor {
    fn execute_block<B: BusSh4>(
        &mut self,
        state: &mut Sh4State,
        bus: &mut B,
        max_cycles: u32,
    ) -> u32 {
        let mut elapsed = 0u32;
        while elapsed < max_cycles {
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
            let res = state.step_one(bus);
            elapsed = elapsed.saturating_add(res.cycles);
            if res.yielded || bus.should_yield() {
                break;
            }
        }
        elapsed
    }

    #[inline]
    fn invalidate_page(&mut self, _phys_addr: u32) {}

    #[inline]
    fn invalidate_all(&mut self) {}
}

/// One pre-decoded SH-4 basic block residing strictly within a single 4 KiB page.
#[derive(Clone, Debug)]
pub struct DecodedBlock {
    /// Block start 32-bit virtual PC (2-byte aligned).
    pub(crate) start_pc: u32,
    /// Block start 29-bit translated physical address (2-byte aligned).
    pub(crate) start_paddr: u32,
    /// Physical 4 KiB page base address (`start_paddr & PAGE_MASK`).
    pub(crate) phys_page: u32,
    /// Global cache epoch captured at decode time.
    pub(crate) global_epoch: u32,
    /// Index into [`DecodedBlockCache::page_table`] for `phys_page`.
    pub(crate) page_idx: u16,
    /// Next live decoded slot index on the same physical 4 KiB page, or [`NO_SLOT`].
    pub(crate) next_in_page: u16,
    /// Inclusive first code byte offset within `phys_page` (`0..=4095`).
    pub(crate) code_start_off: u16,
    /// Inclusive last code byte offset within `phys_page` (`0..=4095`).
    pub(crate) code_end_off: u16,
    /// Precomputed direct-mapped cache slot index for fallthrough target PC.
    pub(crate) fallthrough_slot: u16,
    /// Precomputed direct-mapped cache slot index for static branch target PC.
    pub(crate) branch_slot: u16,
    /// Physical page generation counter captured at decode time.
    pub(crate) page_gen: u32,
    /// Number of valid pre-decoded instructions in `ops` (`1..=MAX_BLOCK_OPS`).
    pub(crate) len: u8,
    /// True if `len >= 2` and `ops[len - 2]` is a delayed branch followed by its delay slot.
    pub(crate) has_branch_pair: bool,
    /// True if block is an unconditional pure self-spin (`BRA -2; NOP`).
    pub(crate) is_idle_loop: bool,
    /// True if every op in `ops[..len]` is lowerable by Stage 2A/2B JIT.
    pub(crate) all_jit_supported: bool,
    /// Whether this slot holds a valid decoded block.
    pub(crate) valid: bool,
    /// Contiguous pre-decoded micro-op array.
    pub(crate) ops: [DecodedOp; MAX_BLOCK_OPS],
}

impl DecodedBlock {
    #[inline]
    pub(crate) const fn empty() -> Self {
        Self {
            start_pc: 0,
            start_paddr: 0,
            phys_page: 0,
            global_epoch: 0,
            page_idx: 0,
            next_in_page: NO_SLOT,
            code_start_off: 0,
            code_end_off: 0,
            fallthrough_slot: 0,
            branch_slot: 0,
            page_gen: 0,
            len: 0,
            has_branch_pair: false,
            is_idle_loop: false,
            all_jit_supported: false,
            valid: false,
            ops: [DecodedOp::empty(); MAX_BLOCK_OPS],
        }
    }

    #[inline]
    pub const fn start_pc(&self) -> u32 {
        self.start_pc
    }

    #[inline]
    pub const fn start_paddr(&self) -> u32 {
        self.start_paddr
    }

    #[inline]
    pub const fn phys_page(&self) -> u32 {
        self.phys_page
    }

    #[inline]
    pub const fn len(&self) -> usize {
        self.len as usize
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub const fn has_branch_pair(&self) -> bool {
        self.has_branch_pair
    }

    #[inline]
    pub const fn is_idle_loop(&self) -> bool {
        self.is_idle_loop
    }

    #[inline]
    pub const fn all_jit_supported(&self) -> bool {
        self.all_jit_supported
    }

    #[inline]
    pub fn ops(&self) -> &[DecodedOp] {
        &self.ops[..usize::from(self.len)]
    }
}

/// Decode a standalone basic block starting at `(start_pc, start_paddr)`.
pub fn decode_block_at<B: BusSh4>(bus: &B, start_pc: u32, start_paddr: u32) -> DecodedBlock {
    let mut block = DecodedBlock::empty();
    decode_block_into(bus, &mut block, start_pc, start_paddr, 0, 0, 0);
    block
}

#[inline(always)]
const fn is_direct_fetch_pc(pc: u32) -> bool {
    (pc & 1) == 0 && pc < 0xE000_0000 && (pc & 0x1FFF_FFFF) < 0x1C00_0000
}

#[inline(always)]
const fn is_direct_fast_state(state: &Sh4State) -> bool {
    state.is_privileged()
        && !state.mmu.mmu_enabled()
        && !state.mmu.oc_ram_enabled()
        && !state.in_delay_slot
        && !state.sleeping
}

/// Decode an SH-4 basic block into `slot`, bounded to a single 4 KiB page in BOTH
/// virtual and physical address spaces (so a single TLB entry covers all instructions).
pub(crate) fn decode_block_into<B: BusSh4>(
    bus: &B,
    slot: &mut DecodedBlock,
    start_pc: u32,
    start_paddr: u32,
    global_epoch: u32,
    page_idx: u16,
    page_gen: u32,
) {
    let vpage = start_pc & PAGE_MASK;
    let phys_page = start_paddr & PAGE_MASK;

    let mut pc = start_pc;
    let mut paddr = start_paddr;
    let mut count = 0usize;
    let mut has_branch_pair = false;
    let mut all_jit = true;

    while count < MAX_BLOCK_OPS {
        let op = decode_sh4(bus.peek16(paddr));
        slot.ops[count] = op;
        count += 1;
        if !op.is_jit_supported() {
            all_jit = false;
        }

        let next_pc = pc.wrapping_add(2);
        let next_paddr = paddr.wrapping_add(2);
        let next_same_page =
            (next_pc & PAGE_MASK) == vpage && (next_paddr & PAGE_MASK) == phys_page;

        if op.is_delayed_branch() {
            if next_same_page && count < MAX_BLOCK_OPS {
                let delay_op = decode_sh4(bus.peek16(next_paddr));
                slot.ops[count] = delay_op;
                count += 1;
                if !delay_op.is_jit_supported() || delay_op.is_slot_illegal() {
                    all_jit = false;
                }
                has_branch_pair = true;
            }
            break;
        }

        if op.is_block_terminator() || !next_same_page {
            break;
        }
        pc = next_pc;
        paddr = next_paddr;
    }

    // Precompute static fallthrough & branch cache slot indices for zero-hash chaining.
    let fallthrough_pc = start_pc.wrapping_add((count as u32) * 2);
    let fallthrough_slot = DecodedBlockCache::slot_index(fallthrough_pc) as u16;
    let branch_slot = if has_branch_pair {
        let branch_op = slot.ops[count - 2];
        let b_pc = start_pc.wrapping_add(((count - 2) as u32) * 2);
        match branch_op.kind {
            OpKind::Bra | OpKind::Bsr | OpKind::Bts | OpKind::Bfs => {
                let target = b_pc
                    .wrapping_add(4)
                    .wrapping_add(((branch_op.imm as i32) << 1) as u32);
                DecodedBlockCache::slot_index(target) as u16
            }
            _ => fallthrough_slot,
        }
    } else if count > 0 {
        let last_op = slot.ops[count - 1];
        let last_pc = start_pc.wrapping_add(((count - 1) as u32) * 2);
        match last_op.kind {
            OpKind::Bt | OpKind::Bf => {
                let target = last_pc
                    .wrapping_add(4)
                    .wrapping_add(((last_op.imm as i32) << 1) as u32);
                DecodedBlockCache::slot_index(target) as u16
            }
            _ => fallthrough_slot,
        }
    } else {
        fallthrough_slot
    };

    // Pure self-spin idle loop: `BRA -2; NOP` (`pc + 4 + (-2 * 2) == pc`).
    let is_idle_loop = count == 2
        && has_branch_pair
        && slot.ops[0].kind == OpKind::Bra
        && slot.ops[0].imm == -2
        && slot.ops[1].kind == OpKind::Nop;

    let start_off = (start_paddr & 0xFFF) as u16;
    let end_off = start_off
        .saturating_add(((count as u16).saturating_mul(2)).saturating_sub(1))
        .min(4095);

    slot.start_pc = start_pc;
    slot.start_paddr = start_paddr;
    slot.phys_page = phys_page;
    slot.global_epoch = global_epoch;
    slot.page_idx = page_idx;
    slot.code_start_off = start_off;
    slot.code_end_off = end_off;
    slot.fallthrough_slot = fallthrough_slot;
    slot.branch_slot = branch_slot;
    slot.page_gen = page_gen;
    slot.len = count as u8;
    slot.has_branch_pair = has_branch_pair;
    slot.is_idle_loop = is_idle_loop;
    slot.all_jit_supported = all_jit;
    slot.valid = true;
}

/// Stage 1 direct-mapped pre-decoded IR basic-block cache for Hitachi SH-4.
#[derive(Clone, Debug)]
pub struct DecodedBlockCache {
    #[cfg(feature = "alloc")]
    entries: Box<[DecodedBlock]>,
    #[cfg(not(feature = "alloc"))]
    entries: [DecodedBlock; CACHE_SLOTS],

    #[cfg(feature = "alloc")]
    page_table: Box<[PageEntry]>,
    #[cfg(not(feature = "alloc"))]
    page_table: [PageEntry; PAGE_GEN_BUCKETS],

    page_live_entries: u32,
    page_tombstones: u32,
    decoded_total: u32,
    global_epoch: u32,
    last_icache_epoch: u64,
    last_tlb_epoch: u64,
    hits: u64,
    misses: u64,
}

impl Default for DecodedBlockCache {
    fn default() -> Self {
        Self::new()
    }
}

impl DecodedBlockCache {
    /// Construct an empty Stage 1 [`DecodedBlockCache`].
    pub fn new() -> Self {
        Self {
            #[cfg(feature = "alloc")]
            entries: vec![DecodedBlock::empty(); CACHE_SLOTS].into_boxed_slice(),
            #[cfg(not(feature = "alloc"))]
            entries: [const { DecodedBlock::empty() }; CACHE_SLOTS],

            #[cfg(feature = "alloc")]
            page_table: vec![PageEntry::empty(); PAGE_GEN_BUCKETS].into_boxed_slice(),
            #[cfg(not(feature = "alloc"))]
            page_table: [const { PageEntry::empty() }; PAGE_GEN_BUCKETS],

            page_live_entries: 0,
            page_tombstones: 0,
            decoded_total: 0,
            global_epoch: 1,
            last_icache_epoch: 0,
            last_tlb_epoch: 0,
            hits: 0,
            misses: 0,
        }
    }

    #[inline]
    pub const fn hits(&self) -> u64 {
        self.hits
    }

    #[inline]
    pub const fn misses(&self) -> u64 {
        self.misses
    }

    #[inline]
    pub const fn global_epoch(&self) -> u32 {
        self.global_epoch
    }

    #[inline(always)]
    const fn slot_index(pc: u32) -> usize {
        (((pc >> 1).wrapping_mul(0x9E37_79B9)) >> 16) as usize & (CACHE_SLOTS - 1)
    }

    #[inline(always)]
    const fn page_bucket(phys_addr: u32) -> usize {
        let page_num = phys_addr >> PAGE_SHIFT;
        let mixed = page_num.wrapping_mul(0x9E37_79B9);
        ((mixed ^ (mixed >> 16)) as usize) & (PAGE_GEN_BUCKETS - 1)
    }

    #[inline(always)]
    fn slot_is_live(&self, slot: &DecodedBlock) -> bool {
        slot.valid
            && slot.global_epoch == self.global_epoch
            && slot.page_gen == self.page_table[slot.page_idx as usize].gen
    }

    #[inline]
    fn release_live_slot(&mut self, idx: usize) {
        if !self.slot_is_live(&self.entries[idx]) {
            return;
        }
        let pidx = self.entries[idx].page_idx as usize;
        let target = idx as u16;
        let mut cur = self.page_table[pidx].head_slot;
        let mut prev = NO_SLOT;
        while cur != NO_SLOT {
            let next = self.entries[cur as usize].next_in_page;
            if cur == target {
                if prev == NO_SLOT {
                    self.page_table[pidx].head_slot = next;
                } else {
                    self.entries[prev as usize].next_in_page = next;
                }
                self.entries[idx].next_in_page = NO_SLOT;
                break;
            }
            prev = cur;
            cur = next;
        }

        let entry = &mut self.page_table[pidx];
        entry.decoded_count = entry.decoded_count.saturating_sub(1);
        self.decoded_total = self.decoded_total.saturating_sub(1);
        if entry.decoded_count == 0 {
            entry.head_slot = NO_SLOT;
            entry.code_lines_mask = 0;
            entry.page_base = PAGE_TOMBSTONE;
            self.page_live_entries = self.page_live_entries.saturating_sub(1);
            self.page_tombstones = self.page_tombstones.saturating_add(1);
            let next = entry.gen.wrapping_add(1);
            if next == 0 {
                entry.gen = 1;
                self.invalidate_all();
            } else {
                entry.gen = next;
            }
        }
    }

    fn register_decoded_slot(
        &mut self,
        slot_idx: usize,
        phys_page: u32,
        start_off: u16,
        end_off: u16,
    ) -> (u16, u32) {
        if self.page_live_entries + self.page_tombstones >= PAGE_REBUILD_THRESHOLD {
            self.rebuild_page_table();
        }
        let mask = PAGE_GEN_BUCKETS - 1;
        let line_bits = line_mask_64(start_off, end_off);
        let mut idx = Self::page_bucket(phys_page);
        let mut first_tombstone: Option<usize> = None;
        loop {
            let base = self.page_table[idx].page_base;
            if base == phys_page {
                let prev_head = self.page_table[idx].head_slot;
                self.entries[slot_idx].next_in_page = prev_head;
                self.page_table[idx].head_slot = slot_idx as u16;
                self.page_table[idx].code_lines_mask |= line_bits;
                self.page_table[idx].decoded_count =
                    self.page_table[idx].decoded_count.saturating_add(1);
                return (idx as u16, self.page_table[idx].gen);
            }
            if base == PAGE_EMPTY {
                let target_idx = first_tombstone.unwrap_or(idx);
                if first_tombstone.is_some() {
                    self.page_tombstones = self.page_tombstones.saturating_sub(1);
                }
                self.entries[slot_idx].next_in_page = NO_SLOT;
                let entry = &mut self.page_table[target_idx];
                entry.page_base = phys_page;
                entry.code_lines_mask = line_bits;
                entry.head_slot = slot_idx as u16;
                entry.decoded_count = 1;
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
        for slot in self.entries.iter_mut() {
            if slot.valid {
                let live = slot.global_epoch == self.global_epoch
                    && slot.page_gen == self.page_table[slot.page_idx as usize].gen;
                if !live {
                    slot.valid = false;
                }
            }
            slot.next_in_page = NO_SLOT;
        }
        for entry in self.page_table.iter_mut() {
            entry.page_base = PAGE_EMPTY;
            entry.gen = 1;
            entry.code_lines_mask = 0;
            entry.head_slot = NO_SLOT;
            entry.decoded_count = 0;
        }
        self.page_live_entries = 0;
        self.page_tombstones = 0;
        self.decoded_total = 0;

        let mask = PAGE_GEN_BUCKETS - 1;
        for s_idx in 0..CACHE_SLOTS {
            let is_live =
                self.entries[s_idx].valid && self.entries[s_idx].global_epoch == self.global_epoch;
            if !is_live {
                continue;
            }
            let phys_page = self.entries[s_idx].phys_page;
            let line_bits = line_mask_64(
                self.entries[s_idx].code_start_off,
                self.entries[s_idx].code_end_off,
            );
            let mut idx = Self::page_bucket(phys_page);
            loop {
                let base = self.page_table[idx].page_base;
                if base == phys_page {
                    let prev_head = self.page_table[idx].head_slot;
                    self.entries[s_idx].next_in_page = prev_head;
                    self.page_table[idx].head_slot = s_idx as u16;
                    self.page_table[idx].code_lines_mask |= line_bits;
                    self.page_table[idx].decoded_count =
                        self.page_table[idx].decoded_count.saturating_add(1);
                    self.entries[s_idx].page_idx = idx as u16;
                    self.entries[s_idx].page_gen = self.page_table[idx].gen;
                    self.decoded_total = self.decoded_total.saturating_add(1);
                    break;
                }
                if base == PAGE_EMPTY {
                    self.entries[s_idx].next_in_page = NO_SLOT;
                    self.page_table[idx].page_base = phys_page;
                    self.page_table[idx].code_lines_mask = line_bits;
                    self.page_table[idx].head_slot = s_idx as u16;
                    self.page_table[idx].decoded_count = 1;
                    self.page_table[idx].gen = 1;
                    self.entries[s_idx].page_idx = idx as u16;
                    self.entries[s_idx].page_gen = 1;
                    self.page_live_entries = self.page_live_entries.saturating_add(1);
                    self.decoded_total = self.decoded_total.saturating_add(1);
                    break;
                }
                idx = (idx + 1) & mask;
            }
        }
    }

    /// Synchronize any pending `CCR.ICI` I-cache or ITLB/UTLB epoch change from `state`.
    #[inline(always)]
    pub(crate) fn sync_epochs(&mut self, state: &Sh4State) {
        if state.icache_epoch != self.last_icache_epoch
            || state.mmu.tlb_epoch != self.last_tlb_epoch
        {
            self.last_icache_epoch = state.icache_epoch;
            self.last_tlb_epoch = state.mmu.tlb_epoch;
            self.invalidate_all();
        }
    }

    /// Look up or decode the basic block starting at `(start_pc, start_paddr)`.
    #[inline]
    pub(crate) fn lookup_or_decode<B: BusSh4>(
        &mut self,
        bus: &B,
        start_pc: u32,
        start_paddr: u32,
    ) -> usize {
        let idx = Self::slot_index(start_pc);
        let gepoch = self.global_epoch;

        let hit = {
            let slot = &self.entries[idx];
            slot.valid
                && slot.start_pc == start_pc
                && slot.start_paddr == start_paddr
                && slot.global_epoch == gepoch
                && slot.page_gen == self.page_table[slot.page_idx as usize].gen
        };

        if hit {
            self.hits = self.hits.wrapping_add(1);
        } else {
            self.misses = self.misses.wrapping_add(1);
            self.release_live_slot(idx);
            let phys_page = start_paddr & PAGE_MASK;
            decode_block_into(bus, &mut self.entries[idx], start_pc, start_paddr, 0, 0, 0);
            let start_off = self.entries[idx].code_start_off;
            let end_off = self.entries[idx].code_end_off;
            let (page_idx, page_gen) =
                self.register_decoded_slot(idx, phys_page, start_off, end_off);
            let cur_epoch = self.global_epoch;
            self.entries[idx].global_epoch = cur_epoch;
            self.entries[idx].page_idx = page_idx;
            self.entries[idx].page_gen = page_gen;
            self.decoded_total = self.decoded_total.saturating_add(1);
        }
        idx
    }

    #[cfg(feature = "jit-wasm")]
    #[inline]
    pub(crate) fn slot(&self, idx: usize) -> &DecodedBlock {
        &self.entries[idx]
    }

    /// Execute one already-decoded block slot `idx` with budget `remaining_cycles`,
    /// invoking `on_store_dirty(span)` for every physical byte range written by stores.
    /// Returns `(added_cycles, yielded)`.
    pub(crate) fn run_decoded_slot_with_hook<B: BusSh4, F: FnMut(StoreSpan)>(
        &mut self,
        idx: usize,
        state: &mut Sh4State,
        bus: &mut B,
        remaining_cycles: u32,
        mut on_store_dirty: F,
    ) -> (u32, bool) {
        let block_len = usize::from(self.entries[idx].len);
        let block_phys_page = self.entries[idx].phys_page;
        let block_code_start = block_phys_page | u32::from(self.entries[idx].code_start_off);
        let block_code_end = block_phys_page | u32::from(self.entries[idx].code_end_off);
        let is_idle_loop = self.entries[idx].is_idle_loop;
        let has_branch_pair = self.entries[idx].has_branch_pair;

        // Exact cycle cap up to next enabled TMU underflow IRQ.
        let timer_cap = match state.cycles_until_tmu_irq() {
            Some(d) => remaining_cycles.min(d),
            None => remaining_cycles,
        };

        // O(1) pure self-spin idle loop fast-skip (`BRA -2; NOP`).
        if is_idle_loop && timer_cap >= 2 {
            let even_skip = timer_cap & !1;
            if even_skip >= 2 {
                bus.idle_cycles(even_skip);
                state.advance_cycles(even_skip);
                return (even_skip, bus.should_yield());
            }
        }

        let mut added = 0u32;
        let straight_end = if has_branch_pair {
            block_len - 2
        } else {
            block_len
        };

        for op_idx in 0..straight_end {
            if added >= timer_cap {
                return (added, false);
            }
            let op = self.entries[idx].ops[op_idx];
            let res = execute_op(state, bus, op);
            added = added.saturating_add(res.cycles);

            let mut break_block = res.broke_block || state.sleeping;
            if let Some(span) = res.store {
                self.invalidate_range(span.first_paddr, span.last_paddr);
                on_store_dirty(span);
                let self_modified =
                    span.first_paddr <= block_code_end && block_code_start <= span.last_paddr;
                if self_modified || state.has_deliverable_interrupt(bus) {
                    break_block = true;
                }
            }
            if state.icache_epoch != self.last_icache_epoch
                || state.mmu.tlb_epoch != self.last_tlb_epoch
            {
                self.sync_epochs(state);
                break_block = true;
            }
            if res.yielded || bus.should_yield() {
                return (added, true);
            }
            if break_block {
                return (added, false);
            }
        }

        // Execute pre-resolved `(delayed_branch, delay_slot)` pair if present.
        if has_branch_pair && added < timer_cap {
            let branch_op = self.entries[idx].ops[block_len - 2];
            let delay_op = self.entries[idx].ops[block_len - 1];
            let delay_pc = state.pc.wrapping_add(2);

            let bres = execute_op(state, bus, branch_op);
            added = added.saturating_add(bres.cycles);
            if bres.yielded || bus.should_yield() {
                return (added, true);
            }
            if bres.broke_block {
                return (added, false);
            }

            if state.pc == delay_pc && added < remaining_cycles {
                // Note: if the branch was NOT taken (`BT/S`/`BF/S` with `in_delay_slot == false`),
                // an interrupt could arrive at `delay_pc` if `added >= timer_cap`.
                if !state.in_delay_slot && added >= timer_cap {
                    return (added, false);
                }
                let dres = execute_op(state, bus, delay_op);
                added = added.saturating_add(dres.cycles);

                if let Some(span) = dres.store {
                    self.invalidate_range(span.first_paddr, span.last_paddr);
                    on_store_dirty(span);
                }
                if state.icache_epoch != self.last_icache_epoch
                    || state.mmu.tlb_epoch != self.last_tlb_epoch
                {
                    self.sync_epochs(state);
                }
                if dres.yielded || bus.should_yield() {
                    return (added, true);
                }
            }
        }

        (added, false)
    }

    /// High-throughput direct-mode (`SR.MD == 1 && MMUCR.AT == 0 && CCR.ORA == 0`)
    /// block-chaining Stage 1 executor with batched TMU cycle accounting and inline
    /// hot integer/load/store/branch execution.
    ///
    /// Preserves 100% bit-exact parity with [`InterpreterExecutor`] (exact bus read/write
    /// sequence, exact exception semantics, exact TMU IRQ timing, exact SMC invalidation).
    fn run_direct_chained<B: BusSh4>(
        &mut self,
        state: &mut Sh4State,
        bus: &mut B,
        start_idx: usize,
        remaining_cycles: u32,
    ) -> (u32, bool) {
        let timer_cap = match state.cycles_until_tmu_irq() {
            Some(d) => remaining_cycles.min(d),
            None => remaining_cycles,
        };
        if timer_cap == 0 {
            return (0, false);
        }

        let mut idx = start_idx;
        let mut total_added = 0u32;
        let mut pending_cycles = 0u32;
        let mut pc = state.pc;
        let mut yielded = false;
        let gepoch = self.global_epoch;

        'chain: loop {
            if total_added >= timer_cap {
                break 'chain;
            }

            let block_len = usize::from(self.entries[idx].len);
            let block_phys_page = self.entries[idx].phys_page;
            let block_code_start = block_phys_page | u32::from(self.entries[idx].code_start_off);
            let block_code_end = block_phys_page | u32::from(self.entries[idx].code_end_off);
            let is_idle_loop = self.entries[idx].is_idle_loop;
            let has_branch_pair = self.entries[idx].has_branch_pair;
            let fallthrough_slot = usize::from(self.entries[idx].fallthrough_slot);
            let branch_slot = usize::from(self.entries[idx].branch_slot);

            // O(1) pure self-spin idle loop fast-skip (`BRA -2; NOP`).
            if is_idle_loop {
                let rem = timer_cap - total_added;
                if rem >= 2 {
                    if pending_cycles > 0 {
                        state.advance_cycles(pending_cycles);
                        pending_cycles = 0;
                    }
                    let even_skip = rem & !1;
                    bus.idle_cycles(even_skip);
                    state.advance_cycles(even_skip);
                    total_added = total_added.saturating_add(even_skip);
                    yielded = bus.should_yield();
                    break 'chain;
                }
            }

            let straight_end = if has_branch_pair {
                block_len - 2
            } else {
                block_len
            };

            for op_idx in 0..straight_end {
                if total_added >= timer_cap {
                    break 'chain;
                }
                let op = self.entries[idx].ops[op_idx];
                let n = op.n as usize;
                let m = op.m as usize;

                match op.kind {
                    OpKind::Nop => {
                        pc = pc.wrapping_add(2);
                        total_added += 1;
                        pending_cycles += 1;
                    }
                    OpKind::MovImm => {
                        state.r[n] = (op.imm as i32) as u32;
                        pc = pc.wrapping_add(2);
                        total_added += 1;
                        pending_cycles += 1;
                    }
                    OpKind::MovReg => {
                        state.r[n] = state.r[m];
                        pc = pc.wrapping_add(2);
                        total_added += 1;
                        pending_cycles += 1;
                    }
                    OpKind::Add => {
                        state.r[n] = state.r[n].wrapping_add(state.r[m]);
                        pc = pc.wrapping_add(2);
                        total_added += 1;
                        pending_cycles += 1;
                    }
                    OpKind::AddImm => {
                        state.r[n] = state.r[n].wrapping_add((op.imm as i32) as u32);
                        pc = pc.wrapping_add(2);
                        total_added += 1;
                        pending_cycles += 1;
                    }
                    OpKind::Sub => {
                        state.r[n] = state.r[n].wrapping_sub(state.r[m]);
                        pc = pc.wrapping_add(2);
                        total_added += 1;
                        pending_cycles += 1;
                    }
                    OpKind::And => {
                        state.r[n] &= state.r[m];
                        pc = pc.wrapping_add(2);
                        total_added += 1;
                        pending_cycles += 1;
                    }
                    OpKind::AndImm => {
                        state.r[0] &= (op.imm as u16 as u32) & 0xFF;
                        pc = pc.wrapping_add(2);
                        total_added += 1;
                        pending_cycles += 1;
                    }
                    OpKind::Or => {
                        state.r[n] |= state.r[m];
                        pc = pc.wrapping_add(2);
                        total_added += 1;
                        pending_cycles += 1;
                    }
                    OpKind::OrImm => {
                        state.r[0] |= (op.imm as u16 as u32) & 0xFF;
                        pc = pc.wrapping_add(2);
                        total_added += 1;
                        pending_cycles += 1;
                    }
                    OpKind::Xor => {
                        state.r[n] ^= state.r[m];
                        pc = pc.wrapping_add(2);
                        total_added += 1;
                        pending_cycles += 1;
                    }
                    OpKind::XorImm => {
                        state.r[0] ^= (op.imm as u16 as u32) & 0xFF;
                        pc = pc.wrapping_add(2);
                        total_added += 1;
                        pending_cycles += 1;
                    }
                    OpKind::Not => {
                        state.r[n] = !state.r[m];
                        pc = pc.wrapping_add(2);
                        total_added += 1;
                        pending_cycles += 1;
                    }
                    OpKind::Tst => {
                        state.set_t_flag((state.r[n] & state.r[m]) == 0);
                        pc = pc.wrapping_add(2);
                        total_added += 1;
                        pending_cycles += 1;
                    }
                    OpKind::TstImm => {
                        state.set_t_flag((state.r[0] & ((op.imm as u16 as u32) & 0xFF)) == 0);
                        pc = pc.wrapping_add(2);
                        total_added += 1;
                        pending_cycles += 1;
                    }
                    OpKind::Dt => {
                        let v = state.r[n].wrapping_sub(1);
                        state.r[n] = v;
                        state.set_t_flag(v == 0);
                        pc = pc.wrapping_add(2);
                        total_added += 1;
                        pending_cycles += 1;
                    }
                    OpKind::CmpEq => {
                        state.set_t_flag(state.r[n] == state.r[m]);
                        pc = pc.wrapping_add(2);
                        total_added += 1;
                        pending_cycles += 1;
                    }
                    OpKind::CmpEqImm => {
                        state.set_t_flag(state.r[0] == (op.imm as i32) as u32);
                        pc = pc.wrapping_add(2);
                        total_added += 1;
                        pending_cycles += 1;
                    }
                    OpKind::CmpHs => {
                        state.set_t_flag(state.r[n] >= state.r[m]);
                        pc = pc.wrapping_add(2);
                        total_added += 1;
                        pending_cycles += 1;
                    }
                    OpKind::CmpGe => {
                        state.set_t_flag((state.r[n] as i32) >= (state.r[m] as i32));
                        pc = pc.wrapping_add(2);
                        total_added += 1;
                        pending_cycles += 1;
                    }
                    OpKind::CmpHi => {
                        state.set_t_flag(state.r[n] > state.r[m]);
                        pc = pc.wrapping_add(2);
                        total_added += 1;
                        pending_cycles += 1;
                    }
                    OpKind::CmpGt => {
                        state.set_t_flag((state.r[n] as i32) > (state.r[m] as i32));
                        pc = pc.wrapping_add(2);
                        total_added += 1;
                        pending_cycles += 1;
                    }
                    OpKind::CmpPz => {
                        state.set_t_flag((state.r[n] as i32) >= 0);
                        pc = pc.wrapping_add(2);
                        total_added += 1;
                        pending_cycles += 1;
                    }
                    OpKind::CmpPl => {
                        state.set_t_flag((state.r[n] as i32) > 0);
                        pc = pc.wrapping_add(2);
                        total_added += 1;
                        pending_cycles += 1;
                    }
                    OpKind::ExtuB => {
                        state.r[n] = state.r[m] & 0xFF;
                        pc = pc.wrapping_add(2);
                        total_added += 1;
                        pending_cycles += 1;
                    }
                    OpKind::ExtuW => {
                        state.r[n] = state.r[m] & 0xFFFF;
                        pc = pc.wrapping_add(2);
                        total_added += 1;
                        pending_cycles += 1;
                    }
                    OpKind::ExtsB => {
                        state.r[n] = state.r[m] as i8 as i32 as u32;
                        pc = pc.wrapping_add(2);
                        total_added += 1;
                        pending_cycles += 1;
                    }
                    OpKind::ExtsW => {
                        state.r[n] = state.r[m] as i16 as i32 as u32;
                        pc = pc.wrapping_add(2);
                        total_added += 1;
                        pending_cycles += 1;
                    }
                    OpKind::Shll2 => {
                        state.r[n] <<= 2;
                        pc = pc.wrapping_add(2);
                        total_added += 1;
                        pending_cycles += 1;
                    }
                    OpKind::Shlr2 => {
                        state.r[n] >>= 2;
                        pc = pc.wrapping_add(2);
                        total_added += 1;
                        pending_cycles += 1;
                    }
                    OpKind::Shll8 => {
                        state.r[n] <<= 8;
                        pc = pc.wrapping_add(2);
                        total_added += 1;
                        pending_cycles += 1;
                    }
                    OpKind::Shlr8 => {
                        state.r[n] >>= 8;
                        pc = pc.wrapping_add(2);
                        total_added += 1;
                        pending_cycles += 1;
                    }
                    OpKind::Shll16 => {
                        state.r[n] <<= 16;
                        pc = pc.wrapping_add(2);
                        total_added += 1;
                        pending_cycles += 1;
                    }
                    OpKind::Shlr16 => {
                        state.r[n] >>= 16;
                        pc = pc.wrapping_add(2);
                        total_added += 1;
                        pending_cycles += 1;
                    }
                    OpKind::MovLLoad => {
                        let vaddr = state.r[m];
                        if (vaddr & 3) == 0 && vaddr < 0xE000_0000 {
                            let paddr = vaddr & 0x1FFF_FFFF;
                            if paddr < 0x1C00_0000 {
                                state.r[n] = bus.read32(paddr);
                                pc = pc.wrapping_add(2);
                                total_added += 1;
                                pending_cycles += 1;
                                continue;
                            }
                        }
                        state.pc = pc;
                        if pending_cycles > 0 {
                            state.advance_cycles(pending_cycles);
                            pending_cycles = 0;
                        }
                        let res = execute_op(state, bus, op);
                        total_added = total_added.saturating_add(res.cycles);
                        pc = state.pc;
                        if res.yielded || bus.should_yield() {
                            yielded = true;
                        }
                        break 'chain;
                    }
                    OpKind::MovLLoadPost => {
                        let vaddr = state.r[m];
                        if (vaddr & 3) == 0 && vaddr < 0xE000_0000 {
                            let paddr = vaddr & 0x1FFF_FFFF;
                            if paddr < 0x1C00_0000 {
                                let val = bus.read32(paddr);
                                if n != m {
                                    state.r[m] = vaddr.wrapping_add(4);
                                }
                                state.r[n] = val;
                                pc = pc.wrapping_add(2);
                                total_added += 1;
                                pending_cycles += 1;
                                continue;
                            }
                        }
                        state.pc = pc;
                        if pending_cycles > 0 {
                            state.advance_cycles(pending_cycles);
                            pending_cycles = 0;
                        }
                        let res = execute_op(state, bus, op);
                        total_added = total_added.saturating_add(res.cycles);
                        pc = state.pc;
                        if res.yielded || bus.should_yield() {
                            yielded = true;
                        }
                        break 'chain;
                    }
                    OpKind::MovLLoadDisp => {
                        let disp = ((op.imm as u16 as u32) & 0xF) << 2;
                        let vaddr = state.r[m].wrapping_add(disp);
                        if (vaddr & 3) == 0 && vaddr < 0xE000_0000 {
                            let paddr = vaddr & 0x1FFF_FFFF;
                            if paddr < 0x1C00_0000 {
                                state.r[n] = bus.read32(paddr);
                                pc = pc.wrapping_add(2);
                                total_added += 1;
                                pending_cycles += 1;
                                continue;
                            }
                        }
                        state.pc = pc;
                        if pending_cycles > 0 {
                            state.advance_cycles(pending_cycles);
                            pending_cycles = 0;
                        }
                        let res = execute_op(state, bus, op);
                        total_added = total_added.saturating_add(res.cycles);
                        pc = state.pc;
                        if res.yielded || bus.should_yield() {
                            yielded = true;
                        }
                        break 'chain;
                    }
                    OpKind::MovLLoadPc => {
                        let disp = ((op.imm as u16 as u32) & 0xFF) << 2;
                        let vaddr = (pc.wrapping_add(4) & !3).wrapping_add(disp);
                        if vaddr < 0xE000_0000 {
                            let paddr = vaddr & 0x1FFF_FFFF;
                            if paddr < 0x1C00_0000 {
                                state.r[n] = bus.read32(paddr);
                                pc = pc.wrapping_add(2);
                                total_added += 1;
                                pending_cycles += 1;
                                continue;
                            }
                        }
                        state.pc = pc;
                        if pending_cycles > 0 {
                            state.advance_cycles(pending_cycles);
                            pending_cycles = 0;
                        }
                        let res = execute_op(state, bus, op);
                        total_added = total_added.saturating_add(res.cycles);
                        pc = state.pc;
                        if res.yielded || bus.should_yield() {
                            yielded = true;
                        }
                        break 'chain;
                    }
                    OpKind::MovWLoadPc => {
                        let disp = ((op.imm as u16 as u32) & 0xFF) << 1;
                        let vaddr = pc.wrapping_add(4).wrapping_add(disp);
                        if vaddr < 0xE000_0000 {
                            let paddr = vaddr & 0x1FFF_FFFF;
                            if paddr < 0x1C00_0000 {
                                state.r[n] = bus.read16(paddr) as i16 as i32 as u32;
                                pc = pc.wrapping_add(2);
                                total_added += 1;
                                pending_cycles += 1;
                                continue;
                            }
                        }
                        state.pc = pc;
                        if pending_cycles > 0 {
                            state.advance_cycles(pending_cycles);
                            pending_cycles = 0;
                        }
                        let res = execute_op(state, bus, op);
                        total_added = total_added.saturating_add(res.cycles);
                        pc = state.pc;
                        if res.yielded || bus.should_yield() {
                            yielded = true;
                        }
                        break 'chain;
                    }
                    OpKind::MovWLoad => {
                        let vaddr = state.r[m];
                        if (vaddr & 1) == 0 && vaddr < 0xE000_0000 {
                            let paddr = vaddr & 0x1FFF_FFFF;
                            if paddr < 0x1C00_0000 {
                                state.r[n] = bus.read16(paddr) as i16 as i32 as u32;
                                pc = pc.wrapping_add(2);
                                total_added += 1;
                                pending_cycles += 1;
                                continue;
                            }
                        }
                        state.pc = pc;
                        if pending_cycles > 0 {
                            state.advance_cycles(pending_cycles);
                            pending_cycles = 0;
                        }
                        let res = execute_op(state, bus, op);
                        total_added = total_added.saturating_add(res.cycles);
                        pc = state.pc;
                        if res.yielded || bus.should_yield() {
                            yielded = true;
                        }
                        break 'chain;
                    }
                    OpKind::MovBLoad => {
                        let vaddr = state.r[m];
                        if vaddr < 0xE000_0000 {
                            let paddr = vaddr & 0x1FFF_FFFF;
                            if paddr < 0x1C00_0000 {
                                state.r[n] = bus.read8(paddr) as i8 as i32 as u32;
                                pc = pc.wrapping_add(2);
                                total_added += 1;
                                pending_cycles += 1;
                                continue;
                            }
                        }
                        state.pc = pc;
                        if pending_cycles > 0 {
                            state.advance_cycles(pending_cycles);
                            pending_cycles = 0;
                        }
                        let res = execute_op(state, bus, op);
                        total_added = total_added.saturating_add(res.cycles);
                        pc = state.pc;
                        if res.yielded || bus.should_yield() {
                            yielded = true;
                        }
                        break 'chain;
                    }
                    OpKind::MovLStore | OpKind::MovLStoreDisp | OpKind::MovLStorePre => {
                        let (vaddr, update_pre) = match op.kind {
                            OpKind::MovLStore => (state.r[n], false),
                            OpKind::MovLStoreDisp => {
                                let disp = ((op.imm as u16 as u32) & 0xF) << 2;
                                (state.r[n].wrapping_add(disp), false)
                            }
                            _ => (state.r[n].wrapping_sub(4), true),
                        };
                        if (vaddr & 3) == 0 && vaddr < 0xE000_0000 {
                            let paddr = vaddr & 0x1FFF_FFFF;
                            if paddr < 0x1C00_0000 {
                                let val = if update_pre && n == m {
                                    vaddr
                                } else {
                                    state.r[m]
                                };
                                bus.write32(paddr, val);
                                if update_pre {
                                    state.r[n] = vaddr;
                                }
                                pc = pc.wrapping_add(2);
                                total_added += 1;
                                pending_cycles += 1;
                                let p = paddr & PAGE_MASK;
                                let w_lo = (paddr & 0xFFF) as u16;
                                let w_hi = w_lo.saturating_add(3).min(4095);
                                self.invalidate_page_span(p, w_lo, w_hi);
                                if bus.should_yield() {
                                    yielded = true;
                                    break 'chain;
                                }
                                let self_modified = paddr <= block_code_end
                                    && block_code_start <= paddr.wrapping_add(3);
                                if self_modified || state.has_deliverable_interrupt(bus) {
                                    break 'chain;
                                }
                                continue;
                            }
                        }
                        state.pc = pc;
                        if pending_cycles > 0 {
                            state.advance_cycles(pending_cycles);
                            pending_cycles = 0;
                        }
                        let res = execute_op(state, bus, op);
                        total_added = total_added.saturating_add(res.cycles);
                        pc = state.pc;
                        if let Some(span) = res.store {
                            self.invalidate_range(span.first_paddr, span.last_paddr);
                        }
                        if state.icache_epoch != self.last_icache_epoch
                            || state.mmu.tlb_epoch != self.last_tlb_epoch
                        {
                            self.sync_epochs(state);
                        }
                        if res.yielded || bus.should_yield() {
                            yielded = true;
                        }
                        break 'chain;
                    }
                    OpKind::Bt | OpKind::Bf => {
                        let taken = if op.kind == OpKind::Bt {
                            state.t_flag()
                        } else {
                            !state.t_flag()
                        };
                        pc = if taken {
                            pc.wrapping_add(4)
                                .wrapping_add(((op.imm as i32) << 1) as u32)
                        } else {
                            pc.wrapping_add(2)
                        };
                        total_added += 1;
                        pending_cycles += 1;
                        if bus.should_yield() {
                            yielded = true;
                            break 'chain;
                        }
                        if total_added >= timer_cap {
                            break 'chain;
                        }
                        let next_idx = if taken { branch_slot } else { fallthrough_slot };
                        let ns = &self.entries[next_idx];
                        if ns.valid
                            && ns.start_pc == pc
                            && ns.global_epoch == gepoch
                            && ns.page_gen == self.page_table[ns.page_idx as usize].gen
                        {
                            self.hits = self.hits.wrapping_add(1);
                            idx = next_idx;
                            continue 'chain;
                        }
                        break 'chain;
                    }
                    _ => {
                        state.pc = pc;
                        if pending_cycles > 0 {
                            state.advance_cycles(pending_cycles);
                            pending_cycles = 0;
                        }
                        let res = execute_op(state, bus, op);
                        total_added = total_added.saturating_add(res.cycles);
                        pc = state.pc;

                        let mut break_chain = res.broke_block
                            || !is_direct_fast_state(state)
                            || op.is_mem_op();
                        if let Some(span) = res.store {
                            self.invalidate_range(span.first_paddr, span.last_paddr);
                            let self_modified = span.first_paddr <= block_code_end
                                && block_code_start <= span.last_paddr;
                            if self_modified || state.has_deliverable_interrupt(bus) {
                                break_chain = true;
                            }
                        }
                        if state.icache_epoch != self.last_icache_epoch
                            || state.mmu.tlb_epoch != self.last_tlb_epoch
                        {
                            self.sync_epochs(state);
                            break_chain = true;
                        }
                        if res.yielded || bus.should_yield() {
                            yielded = true;
                            break 'chain;
                        }
                        if break_chain {
                            break 'chain;
                        }
                    }
                }
            }

            // Execute pre-resolved `(delayed_branch, delay_slot)` pair if present.
            if has_branch_pair {
                if total_added >= timer_cap {
                    break 'chain;
                }
                state.pc = pc;
                if pending_cycles > 0 {
                    state.advance_cycles(pending_cycles);
                    pending_cycles = 0;
                }
                let branch_op = self.entries[idx].ops[block_len - 2];
                let delay_op = self.entries[idx].ops[block_len - 1];
                let delay_pc = pc.wrapping_add(2);
                let prev_irq_mask = state.sr & (crate::sr_bit::BL | crate::sr_bit::IMASK_MASK);

                let bres = execute_op(state, bus, branch_op);
                total_added = total_added.saturating_add(bres.cycles);
                pc = state.pc;
                if bres.yielded || bus.should_yield() {
                    yielded = true;
                    break 'chain;
                }
                if bres.broke_block {
                    break 'chain;
                }

                if pc == delay_pc && total_added < remaining_cycles {
                    if !state.in_delay_slot && total_added >= timer_cap {
                        break 'chain;
                    }
                    let dres = execute_op(state, bus, delay_op);
                    total_added = total_added.saturating_add(dres.cycles);
                    pc = state.pc;

                    let sr_irq_changed =
                        (state.sr & (crate::sr_bit::BL | crate::sr_bit::IMASK_MASK))
                            != prev_irq_mask;
                    let mut break_chain = !is_direct_fast_state(state)
                        || sr_irq_changed
                        || branch_op.kind == OpKind::Rte
                        || delay_op.is_mem_op();
                    if let Some(span) = dres.store {
                        self.invalidate_range(span.first_paddr, span.last_paddr);
                        if state.has_deliverable_interrupt(bus) {
                            break_chain = true;
                        }
                    }
                    if state.icache_epoch != self.last_icache_epoch
                        || state.mmu.tlb_epoch != self.last_tlb_epoch
                    {
                        self.sync_epochs(state);
                        break_chain = true;
                    }
                    if dres.yielded || bus.should_yield() {
                        yielded = true;
                        break 'chain;
                    }
                    if break_chain || total_added >= timer_cap || !is_direct_fetch_pc(pc) {
                        break 'chain;
                    }
                    let next_idx = Self::slot_index(pc);
                    let ns = &self.entries[next_idx];
                    if ns.valid
                        && ns.start_pc == pc
                        && ns.global_epoch == gepoch
                        && ns.page_gen == self.page_table[ns.page_idx as usize].gen
                    {
                        self.hits = self.hits.wrapping_add(1);
                        idx = next_idx;
                        continue 'chain;
                    }
                    break 'chain;
                }
                break 'chain;
            }

            // Straight-line block reached end (e.g., page boundary or MAX_BLOCK_OPS): chain if hit.
            if bus.should_yield() {
                yielded = true;
                break 'chain;
            }
            if total_added >= timer_cap {
                break 'chain;
            }
            let ns = &self.entries[fallthrough_slot];
            if ns.valid
                && ns.start_pc == pc
                && ns.global_epoch == gepoch
                && ns.page_gen == self.page_table[ns.page_idx as usize].gen
            {
                self.hits = self.hits.wrapping_add(1);
                idx = fallthrough_slot;
                continue 'chain;
            }
            break 'chain;
        }

        state.pc = pc;
        if pending_cycles > 0 {
            state.advance_cycles(pending_cycles);
        }
        (total_added, yielded)
    }

    /// Invalidates decoded blocks overlapping inclusive physical byte range `[min, max]`.
    #[inline]
    pub fn invalidate_range(&mut self, min: u32, max: u32) {
        if self.decoded_total == 0 {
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
        if span_pages <= 16 {
            self.invalidate_page_span(p0, (min & 0xFFF) as u16, 4095);
            let mut p = p0.wrapping_add(1 << PAGE_SHIFT);
            while p != p1 {
                self.invalidate_page(p);
                p = p.wrapping_add(1 << PAGE_SHIFT);
            }
            self.invalidate_page_span(p1, 0, (max & 0xFFF) as u16);
        } else {
            self.invalidate_all();
        }
    }

    #[inline]
    fn invalidate_page_span(&mut self, target_page: u32, lo_off: u16, hi_off: u16) {
        if self.decoded_total == 0 {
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
                    let next = self.entries[c_idx].next_in_page;
                    let s_lo = self.entries[c_idx].code_start_off;
                    let s_hi = self.entries[c_idx].code_end_off;
                    if s_lo <= hi_off && lo_off <= s_hi {
                        if prev == NO_SLOT {
                            self.page_table[pidx].head_slot = next;
                        } else {
                            self.entries[prev as usize].next_in_page = next;
                        }
                        self.entries[c_idx].next_in_page = NO_SLOT;
                        self.entries[c_idx].valid = false;
                        removed = removed.saturating_add(1);
                    } else {
                        new_lines_mask |= line_mask_64(s_lo, s_hi);
                        prev = cur;
                    }
                    cur = next;
                }
                self.page_table[pidx].code_lines_mask = new_lines_mask;
                if removed > 0 {
                    self.page_table[pidx].decoded_count =
                        self.page_table[pidx].decoded_count.saturating_sub(removed);
                    self.decoded_total = self.decoded_total.saturating_sub(u32::from(removed));
                    if self.page_table[pidx].decoded_count == 0 {
                        self.page_table[pidx].head_slot = NO_SLOT;
                        self.page_table[pidx].code_lines_mask = 0;
                        self.page_table[pidx].page_base = PAGE_TOMBSTONE;
                        self.page_live_entries = self.page_live_entries.saturating_sub(1);
                        self.page_tombstones = self.page_tombstones.saturating_add(1);
                        let next_gen = self.page_table[pidx].gen.wrapping_add(1);
                        if next_gen == 0 {
                            self.page_table[pidx].gen = 1;
                            self.invalidate_all();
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

    /// Side-effect-free fetch address translation for block lookup.
    #[inline]
    pub(crate) fn translate_fetch(state: &Sh4State, pc: u32) -> Option<u32> {
        state
            .mmu
            .translate_fetch_peek(pc, state.is_privileged() || state.rte_delay_slot)
    }
}

impl BlockExecutor for DecodedBlockCache {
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
            // 1. O(1) SLEEP idle cycle skipping.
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

            // 2. Sync any `CCR.ICI` I-cache or ITLB/UTLB epoch invalidations.
            self.sync_epochs(state);

            // 3. Complete pending delay slot single-step before entering block cache.
            if state.in_delay_slot {
                let res = state.step_one(bus);
                elapsed = elapsed.saturating_add(res.cycles);
                if let Some(span) = res.store {
                    self.invalidate_range(span.first_paddr, span.last_paddr);
                }
                self.sync_epochs(state);
                if res.yielded || bus.should_yield() {
                    break;
                }
                continue;
            }

            // 4. Service pending interrupts before fetching a new basic block.
            if state.check_pending_interrupt(bus) {
                elapsed = elapsed.saturating_add(1);
                if bus.should_yield() {
                    break;
                }
                continue;
            }

            // 5. Translate fetch PC; on misalignment or ITLB/UTLB fault, step_one raises exact fault.
            let start_pc = state.pc;
            let direct_fast = is_direct_fast_state(state) && is_direct_fetch_pc(start_pc);
            let start_paddr = if direct_fast {
                start_pc & 0x1FFF_FFFF
            } else {
                let Some(p) = Self::translate_fetch(state, start_pc) else {
                    let res = state.step_one(bus);
                    elapsed = elapsed.saturating_add(res.cycles);
                    if res.yielded || bus.should_yield() {
                        break;
                    }
                    continue;
                };
                p
            };

            // 6. Lookup/decode and execute cached block (chaining in direct mode).
            let idx = self.lookup_or_decode(bus, start_pc, start_paddr);
            let (added, yielded) = if direct_fast {
                self.run_direct_chained(state, bus, idx, max_cycles - elapsed)
            } else {
                self.run_decoded_slot_with_hook(idx, state, bus, max_cycles - elapsed, |_| {})
            };
            elapsed = elapsed.saturating_add(added);
            if yielded {
                break;
            }
        }

        elapsed
    }

    #[inline]
    fn invalidate_page(&mut self, phys_addr: u32) {
        if self.decoded_total == 0 {
            return;
        }
        let target = phys_addr & PAGE_MASK;
        let mask = PAGE_GEN_BUCKETS - 1;
        let mut idx = Self::page_bucket(target);
        loop {
            let base = self.page_table[idx].page_base;
            if base == target {
                let count = self.page_table[idx].decoded_count;
                self.page_table[idx].decoded_count = 0;
                self.page_table[idx].head_slot = NO_SLOT;
                self.page_table[idx].code_lines_mask = 0;
                self.page_table[idx].page_base = PAGE_TOMBSTONE;
                self.page_live_entries = self.page_live_entries.saturating_sub(1);
                self.page_tombstones = self.page_tombstones.saturating_add(1);
                self.decoded_total = self.decoded_total.saturating_sub(u32::from(count));
                let next = self.page_table[idx].gen.wrapping_add(1);
                if next == 0 {
                    self.page_table[idx].gen = 1;
                    self.invalidate_all();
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
    fn invalidate_all(&mut self) {
        if self.page_live_entries > 0 || self.page_tombstones > 0 {
            for entry in self.page_table.iter_mut() {
                entry.page_base = PAGE_EMPTY;
                entry.code_lines_mask = 0;
                entry.head_slot = NO_SLOT;
                entry.decoded_count = 0;
            }
            self.page_live_entries = 0;
            self.page_tombstones = 0;
        }
        self.decoded_total = 0;
        let next = self.global_epoch.wrapping_add(1);
        if next == 0 {
            self.global_epoch = 1;
            for entry in self.entries.iter_mut() {
                entry.valid = false;
                entry.next_in_page = NO_SLOT;
            }
            for entry in self.page_table.iter_mut() {
                entry.gen = 1;
            }
        } else {
            self.global_epoch = next;
        }
    }
}
