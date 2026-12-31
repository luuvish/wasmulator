// SPDX-License-Identifier: MIT
//! Stage 1 pre-decoded IR superblock cache ([`V810BlockCache`]), static-dispatch
//! [`BlockExecutor`] trait, and pure single-step [`V810Interpreter`].
//!
//! Guarantees 100% bit-exact architectural state, 1 KiB I-Cache counter, and cycle
//! parity between [`V810BlockCache`] and [`V810Interpreter`] across variable-length
//! 16/32-bit instructions, page boundaries, self-modifying code, `CHCW` clears,
//! `ADTRE` address traps, bitstrings, FPU exceptions, and hardware interrupts.

#[cfg(feature = "alloc")]
use alloc::boxed::Box;
#[cfg(feature = "alloc")]
use alloc::vec;

use crate::exec::execute_op;
use crate::ir::{decode_v810, is_32bit_opcode, DecodedOp, StoreSpan};
use crate::state::V810State;
use crate::V810Bus;

/// Maximum number of pre-decoded micro-ops stored in one cached basic block.
///
/// `32` ops span at most `128` bytes (`< 1024` bytes), guaranteeing that no two
/// instructions within a single block can ever collide in the 1 KiB direct-mapped I-Cache.
pub const MAX_BLOCK_OPS: usize = 32;

/// Page shift matching 4 KiB Fastmem / SMC pages (`4096` bytes).
pub const PAGE_SHIFT: u32 = 12;

/// 4 KiB page address mask (`!0xFFF`).
pub const PAGE_MASK: u32 = !((1u32 << PAGE_SHIFT) - 1);

/// Maximum number of distinct 4 KiB pages invalidated individually before falling back
/// to a full epoch bump (e.g., on huge multi-kilobyte bitstring writes).
const MAX_INDIVIDUAL_INVALIDATE_PAGES: u32 = 16;

#[cfg(feature = "alloc")]
const CACHE_SLOTS: usize = 2048;
#[cfg(not(feature = "alloc"))]
const CACHE_SLOTS: usize = 32;

#[cfg(feature = "alloc")]
const PAGE_GEN_BUCKETS: usize = 4096;
#[cfg(not(feature = "alloc"))]
const PAGE_GEN_BUCKETS: usize = 64;

/// Static-dispatch basic-block execution backend for [`crate::CpuV810`].
pub trait BlockExecutor: Default {
    /// Execute instructions until at least `max_cycles` have elapsed (or `0` when
    /// `max_cycles == 0`), or until [`V810Bus::should_yield`] requests an early break.
    fn execute_block<B: V810Bus>(
        &mut self,
        state: &mut V810State,
        bus: &mut B,
        max_cycles: u32,
    ) -> u32;

    /// Invalidate cached blocks residing on the 4 KiB page containing `page_addr`.
    fn invalidate_page(&mut self, page_addr: u32);

    /// Invalidate all cached blocks (e.g., on `CHCW` flush, reset, or SaveState restore).
    fn invalidate_all(&mut self);
}

/// Zero-size pure single-step reference executor implementing [`BlockExecutor`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct V810Interpreter;

/// Alias for [`V810Interpreter`] matching sibling CPU crates.
pub type InterpreterExecutor = V810Interpreter;

impl BlockExecutor for V810Interpreter {
    fn execute_block<B: V810Bus>(
        &mut self,
        state: &mut V810State,
        bus: &mut B,
        max_cycles: u32,
    ) -> u32 {
        let mut elapsed = 0u32;
        while elapsed < max_cycles {
            let res = state.step_one(bus);
            elapsed = elapsed.saturating_add(res.cycles);
            if res.yielded || bus.should_yield() {
                break;
            }
        }
        elapsed
    }

    #[inline]
    fn invalidate_page(&mut self, _page_addr: u32) {}

    #[inline]
    fn invalidate_all(&mut self) {}
}

/// One pre-decoded NEC V810 basic block residing strictly within a single 4 KiB page.
#[derive(Clone, Debug)]
pub struct DecodedBlock {
    /// Block start PC (halfword-aligned).
    pub(crate) start_pc: u32,
    /// 4 KiB page base (`start_pc & PAGE_MASK`).
    pub(crate) page_addr: u32,
    /// Global cache epoch captured at decode time.
    pub(crate) global_epoch: u32,
    /// Page generation counter captured at decode time.
    pub(crate) page_gen: u32,
    /// Whether this block was decoded with `CHCW.ICE == 1`.
    pub(crate) decoded_with_ice: bool,
    /// `state.icache.epoch()` captured at decode time (used when `decoded_with_ice`).
    pub(crate) decoded_icache_epoch: u32,
    /// Number of valid pre-decoded instructions in `ops` (`1..=MAX_BLOCK_OPS`).
    pub(crate) len: u8,
    /// Whether this slot holds a valid decoded block.
    pub(crate) valid: bool,
    /// Number of prefix ops (`0..=len`) verified resident in the 1 KiB I-Cache.
    pub(crate) verified_ops: u8,
    /// `icache.fills()` snapshot when `verified_ops` was established.
    pub(crate) verified_fills: u64,
    /// `icache.epoch()` snapshot when `verified_ops` was established.
    pub(crate) verified_epoch: u32,
    /// Contiguous pre-decoded micro-op array.
    pub(crate) ops: [DecodedOp; MAX_BLOCK_OPS],
}

impl DecodedBlock {
    #[inline]
    pub(crate) const fn empty() -> Self {
        Self {
            start_pc: 0,
            page_addr: 0,
            global_epoch: 0,
            page_gen: 0,
            decoded_with_ice: false,
            decoded_icache_epoch: 0,
            len: 0,
            valid: false,
            verified_ops: 0,
            verified_fills: 0,
            verified_epoch: 0,
            ops: [DecodedOp::empty(); MAX_BLOCK_OPS],
        }
    }

    /// Block start PC.
    #[inline]
    pub const fn start_pc(&self) -> u32 {
        self.start_pc
    }

    /// Number of pre-decoded micro-ops in this block.
    #[inline]
    pub const fn len(&self) -> usize {
        self.len as usize
    }

    /// True if this block contains zero micro-ops.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Slice of pre-decoded micro-ops in this block.
    #[inline]
    pub fn ops(&self) -> &[DecodedOp] {
        &self.ops[..usize::from(self.len)]
    }
}

#[inline(always)]
const fn slot_index(pc: u32) -> usize {
    let h = (pc >> 1) ^ (pc >> 12);
    (h as usize) & (CACHE_SLOTS - 1)
}

#[inline(always)]
const fn page_bucket(page_addr: u32) -> usize {
    ((page_addr >> PAGE_SHIFT) as usize) & (PAGE_GEN_BUCKETS - 1)
}

/// Decode a single-page NEC V810 basic block starting at `start_pc` into `slot`.
///
/// Caller guarantees `start_pc` does not begin a 4-byte instruction straddling `0xFFE`.
fn decode_block_into<B: V810Bus>(
    state: &V810State,
    bus: &B,
    slot: &mut DecodedBlock,
    start_pc: u32,
    global_epoch: u32,
    page_gen: u32,
    ice: bool,
) {
    let page_addr = start_pc & PAGE_MASK;
    let mut pc = start_pc;
    let mut count = 0usize;

    while count < MAX_BLOCK_OPS {
        let hw0 = state.peek_code16(bus, pc);
        let is_32 = is_32bit_opcode(hw0);
        if is_32 && (pc & 0xFFF) == 0xFFE {
            // Do not include a 4-byte instruction that crosses into the next 4 KiB page.
            break;
        }
        let hw1 = if is_32 {
            state.peek_code16(bus, pc.wrapping_add(2))
        } else {
            0
        };
        let op = decode_v810(hw0, hw1);
        slot.ops[count] = op;
        count += 1;

        let next_pc = pc.wrapping_add(u32::from(op.len));
        if op.is_terminator() || (next_pc & PAGE_MASK) != page_addr {
            break;
        }
        pc = next_pc;
    }

    slot.start_pc = start_pc;
    slot.page_addr = page_addr;
    slot.global_epoch = global_epoch;
    slot.page_gen = page_gen;
    slot.decoded_with_ice = ice;
    slot.decoded_icache_epoch = state.icache.epoch();
    slot.len = count as u8;
    slot.valid = count > 0;
    slot.verified_ops = 0;
    slot.verified_fills = 0;
    slot.verified_epoch = 0;
}

/// Public helper to decode a basic block starting at `start_pc` for inspection or testing.
pub fn decode_block_at<B: V810Bus>(state: &V810State, bus: &B, start_pc: u32) -> DecodedBlock {
    let mut block = DecodedBlock::empty();
    let aligned = start_pc & !1;
    let hw0 = state.peek_code16(bus, aligned);
    if is_32bit_opcode(hw0) && (aligned & 0xFFF) == 0xFFE {
        let hw1 = state.peek_code16(bus, aligned.wrapping_add(2));
        block.ops[0] = decode_v810(hw0, hw1);
        block.start_pc = aligned;
        block.page_addr = aligned & PAGE_MASK;
        block.len = 1;
        block.valid = true;
        return block;
    }
    decode_block_into(
        state,
        bus,
        &mut block,
        aligned,
        0,
        0,
        state.icache_enabled(),
    );
    block
}

/// Direct-mapped Stage 1 pre-decoded IR superblock cache with O(1) 4 KiB page invalidation.
///
/// Allocates fixed storage once at construction (`2048` blocks + `4096` page-generation
/// buckets under `alloc`; compact inline arrays under pure `no_std`), performing zero
/// heap allocations and zero dynamic dispatch in hot execution loops.
#[derive(Clone, Debug)]
pub struct V810BlockCache {
    #[cfg(feature = "alloc")]
    entries: Box<[DecodedBlock]>,
    #[cfg(not(feature = "alloc"))]
    entries: [DecodedBlock; CACHE_SLOTS],

    #[cfg(feature = "alloc")]
    page_gens: Box<[u32]>,
    #[cfg(not(feature = "alloc"))]
    page_gens: [u32; PAGE_GEN_BUCKETS],

    global_epoch: u32,
    block_hits: u64,
    block_misses: u64,
}

/// Alias for [`V810BlockCache`] matching sibling CPU crates.
pub type DecodedBlockCache = V810BlockCache;

impl Default for V810BlockCache {
    fn default() -> Self {
        Self::new()
    }
}

impl V810BlockCache {
    /// Construct a new empty Stage 1 decoded block cache.
    pub fn new() -> Self {
        Self {
            #[cfg(feature = "alloc")]
            entries: vec![DecodedBlock::empty(); CACHE_SLOTS].into_boxed_slice(),
            #[cfg(not(feature = "alloc"))]
            entries: [const { DecodedBlock::empty() }; CACHE_SLOTS],

            #[cfg(feature = "alloc")]
            page_gens: vec![1u32; PAGE_GEN_BUCKETS].into_boxed_slice(),
            #[cfg(not(feature = "alloc"))]
            page_gens: [1u32; PAGE_GEN_BUCKETS],

            global_epoch: 1,
            block_hits: 0,
            block_misses: 0,
        }
    }

    /// Cumulative Stage 1 block-cache hits.
    #[inline]
    pub const fn hits(&self) -> u64 {
        self.block_hits
    }

    /// Cumulative Stage 1 block-cache misses (decodes).
    #[inline]
    pub const fn misses(&self) -> u64 {
        self.block_misses
    }

    #[inline]
    fn bump_page_gen(page_gens: &mut [u32], page_addr: u32) {
        let b = page_bucket(page_addr);
        page_gens[b] = page_gens[b].wrapping_add(1);
    }

    /// Invalidate all canonical 4 KiB pages touched by `span`, returning `true` if
    /// `current_smc_page` was touched or if a full global epoch invalidation occurred.
    #[inline]
    fn invalidate_store_span<B: V810Bus>(
        bus: &B,
        page_gens: &mut [u32],
        global_epoch: &mut u32,
        span: StoreSpan,
        current_smc_page: u32,
    ) -> bool {
        let p0 = span.first_addr & PAGE_MASK;
        let p1 = span.last_addr & PAGE_MASK;
        if p0 == p1 {
            let cp = bus.canonical_smc_page(p0);
            Self::bump_page_gen(page_gens, cp);
            return cp == current_smc_page;
        }
        if p1 > p0 {
            let pages = ((p1 - p0) >> PAGE_SHIFT) + 1;
            if pages <= MAX_INDIVIDUAL_INVALIDATE_PAGES {
                let mut touched_self = false;
                let mut p = p0;
                for _ in 0..pages {
                    let cp = bus.canonical_smc_page(p);
                    Self::bump_page_gen(page_gens, cp);
                    if cp == current_smc_page {
                        touched_self = true;
                    }
                    p = p.wrapping_add(1u32 << PAGE_SHIFT);
                }
                return touched_self;
            }
        }
        // Large or wrapping write span: O(1) full epoch invalidation.
        *global_epoch = global_epoch.wrapping_add(1);
        true
    }
}

impl BlockExecutor for V810BlockCache {
    #[inline]
    fn invalidate_page(&mut self, page_addr: u32) {
        Self::bump_page_gen(&mut self.page_gens, page_addr & PAGE_MASK);
    }

    #[inline]
    fn invalidate_all(&mut self) {
        self.global_epoch = self.global_epoch.wrapping_add(1);
    }

    fn execute_block<B: V810Bus>(
        &mut self,
        state: &mut V810State,
        bus: &mut B,
        max_cycles: u32,
    ) -> u32 {
        let mut elapsed = 0u32;

        while elapsed < max_cycles {
            // 1. Check deliverable NMI / maskable hardware interrupts.
            if let Some(irq_cycles) = state.check_and_deliver_interrupt(bus) {
                elapsed = elapsed.saturating_add(irq_cycles);
                if bus.should_yield() {
                    break;
                }
                continue;
            }

            // 2. Halted state: advance 1 idle cycle at a time for exact wake/yield parity.
            if state.halted {
                state.cycles = state.cycles.wrapping_add(1);
                bus.idle_cycles(1);
                elapsed = elapsed.saturating_add(1);
                if bus.should_yield() {
                    break;
                }
                continue;
            }

            let start_pc = state.pc & !1;
            let page_addr = start_pc & PAGE_MASK;
            let smc_page = bus.canonical_smc_page(start_pc);

            // 3. Cross-page 32-bit instruction fallback at offset 0xFFE.
            if (start_pc & 0xFFF) == 0xFFE && is_32bit_opcode(state.peek_code16(bus, start_pc)) {
                let res = state.step_one(bus);
                elapsed = elapsed.saturating_add(res.cycles);
                if let Some(span) = res.store {
                    Self::invalidate_store_span(
                        bus,
                        &mut self.page_gens,
                        &mut self.global_epoch,
                        span,
                        smc_page,
                    );
                }
                if res.chcw_changed {
                    self.global_epoch = self.global_epoch.wrapping_add(1);
                }
                if res.yielded || bus.should_yield() {
                    break;
                }
                continue;
            }

            // 4. Direct-mapped Stage 1 block lookup / decode.
            let ice = state.icache_enabled();
            let icache_epoch_start = state.icache.epoch();
            let page_gen = self.page_gens[page_bucket(smc_page)];
            let idx = slot_index(start_pc);
            let slot = &mut self.entries[idx];

            let hit = slot.valid
                && slot.start_pc == start_pc
                && slot.page_addr == page_addr
                && slot.global_epoch == self.global_epoch
                && slot.page_gen == page_gen
                && slot.decoded_with_ice == ice
                && (!ice || slot.decoded_icache_epoch == icache_epoch_start);

            if hit {
                self.block_hits = self.block_hits.wrapping_add(1);
            } else {
                self.block_misses = self.block_misses.wrapping_add(1);
                decode_block_into(state, bus, slot, start_pc, self.global_epoch, page_gen, ice);
            }

            // 5. Execute pre-decoded ops sequentially.
            let fast_verified_limit = if ice
                && slot.verified_ops > 0
                && slot.verified_fills == state.icache.fills()
                && slot.verified_epoch == icache_epoch_start
            {
                usize::from(slot.verified_ops)
            } else {
                0
            };

            let block_len = usize::from(slot.len);
            let mut ops_verified_ok = 0usize;
            let mut slot_stale = false;
            let mut yielded = false;

            for i in 0..block_len {
                let op = slot.ops[i];
                let op_pc = state.pc & !1;

                let (active_op, fetch_wait) = if ice {
                    if i < fast_verified_limit {
                        // Proven resident in the 1 KiB I-Cache with identical bytes.
                        state.icache.record_hits(op.halfword_count());
                        (op, 0u32)
                    } else {
                        let (hw0, mut wait) = state.icache.fetch16(bus, op_pc);
                        if hw0 != op.hw0 {
                            let hw1 = if is_32bit_opcode(hw0) {
                                let (h1, w1) = state.icache.fetch16(bus, op_pc.wrapping_add(2));
                                wait = wait.saturating_add(w1);
                                h1
                            } else {
                                0
                            };
                            slot_stale = true;
                            (decode_v810(hw0, hw1), wait)
                        } else if op.len == 4 {
                            let (hw1, w1) = state.icache.fetch16(bus, op_pc.wrapping_add(2));
                            wait = wait.saturating_add(w1);
                            if hw1 != op.hw1 {
                                slot_stale = true;
                                (decode_v810(hw0, hw1), wait)
                            } else {
                                (op, wait)
                            }
                        } else {
                            (op, wait)
                        }
                    }
                } else {
                    let mut wait = bus.fetch_wait_cycles(op_pc);
                    if op.len == 4 {
                        wait = wait.saturating_add(bus.fetch_wait_cycles(op_pc.wrapping_add(2)));
                    }
                    (op, wait)
                };

                let res = execute_op(state, bus, active_op);
                let total_cycles = res.cycles.saturating_add(fetch_wait);
                state.cycles = state.cycles.wrapping_add(u64::from(total_cycles));
                elapsed = elapsed.saturating_add(total_cycles);

                if !slot_stale {
                    ops_verified_ok = i + 1;
                }

                let mut smc_self = false;
                if let Some(span) = res.store {
                    smc_self = Self::invalidate_store_span(
                        bus,
                        &mut self.page_gens,
                        &mut self.global_epoch,
                        span,
                        smc_page,
                    );
                }
                if res.chcw_changed {
                    self.global_epoch = self.global_epoch.wrapping_add(1);
                    break;
                }

                if res.yielded || bus.should_yield() {
                    yielded = true;
                    break;
                }
                if slot_stale || smc_self || res.exited_block || elapsed >= max_cycles {
                    break;
                }
                if res.store.is_some() && state.has_deliverable_interrupt(bus) {
                    break;
                }
            }

            if slot_stale {
                slot.valid = false;
                slot.verified_ops = 0;
            } else if ice && ops_verified_ok > 0 && state.icache.epoch() == icache_epoch_start {
                let cur_fills = state.icache.fills();
                if cur_fills != slot.verified_fills
                    || icache_epoch_start != slot.verified_epoch
                    || ops_verified_ok > usize::from(slot.verified_ops)
                {
                    slot.verified_ops = ops_verified_ok as u8;
                    slot.verified_fills = cur_fills;
                    slot.verified_epoch = icache_epoch_start;
                }
            }

            if yielded {
                break;
            }
        }

        elapsed
    }
}
