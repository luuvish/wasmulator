// SPDX-License-Identifier: MIT
//! Static-dispatch [`BlockExecutor`] trait, [`InterpreterExecutor`], and
//! [`DecodedBlockCache`] pre-decoded basic-block cache.
//!
//! Pre-decodes hot R3000A basic blocks once into compact 16-byte [`DecodedOp`]
//! arrays with O(1) 4 KiB page invalidation (for DMA, I-Cache flush, and
//! self-modifying code) while maintaining 100% bit-exact parity with
//! [`crate::CpuR3000a::step`] across load delay slots, branch delay slots,
//! COP0 interrupts/exceptions, `SR.IsC`, hardware I-Cache, and HLE BIOS PC hooks.

#[cfg(feature = "alloc")]
use alloc::boxed::Box;
#[cfg(feature = "alloc")]
use alloc::vec;

use crate::cpu::{is_cached_segment, virtual_to_physical, R3000aState};
use crate::exec::execute_op;
use crate::ir::{decode_r3000a, DecodedOp};
use crate::BusR3000a;

/// Maximum number of pre-decoded micro-ops stored in one cached basic block.
pub const MAX_BLOCK_OPS: usize = 32;

/// Page shift matching 4 KiB Fastmem pages (`4096` bytes).
pub const PAGE_SHIFT: u32 = 12;

/// 4 KiB page address mask (`!0xFFF`).
pub const PAGE_MASK: u32 = !((1u32 << PAGE_SHIFT) - 1);

#[cfg(feature = "alloc")]
const CACHE_SLOTS: usize = 2048;
#[cfg(not(feature = "alloc"))]
const CACHE_SLOTS: usize = 32;

#[cfg(feature = "alloc")]
const PAGE_GEN_BUCKETS: usize = 4096;
#[cfg(not(feature = "alloc"))]
const PAGE_GEN_BUCKETS: usize = 64;

/// Static-dispatch basic-block execution backend for [`crate::CpuR3000a`].
pub trait BlockExecutor: Default {
    /// Execute basic blocks until at least `max_cycles` have elapsed (or `0` if
    /// `max_cycles == 0`), or until [`BusR3000a::should_yield`] / an HLE PC hook
    /// requests an immediate early exit.
    fn execute_block<B: BusR3000a>(
        &mut self,
        state: &mut R3000aState,
        bus: &mut B,
        max_cycles: u32,
    ) -> u32;

    /// Invalidate cached blocks residing on the 4 KiB page containing `page_addr`.
    fn invalidate_page(&mut self, page_addr: u32);

    /// Invalidate all cached blocks (e.g., on I-Cache flush or SaveState restore).
    fn invalidate_all(&mut self);
}

/// Zero-size pure single-step reference executor implementing [`BlockExecutor`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct InterpreterExecutor;

impl BlockExecutor for InterpreterExecutor {
    fn execute_block<B: BusR3000a>(
        &mut self,
        state: &mut R3000aState,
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

/// Normalize any R3000A virtual or physical address to its canonical physical 4 KiB
/// page base so aliases across `KUSEG` (`0x0000_0000`), `KSEG0` (`0x8000_0000`),
/// `KSEG1` (`0xA000_0000`), and the 2 MiB Main RAM mirror aperture (`0x0000_0000..0x007F_FFFF`)
/// share a single invalidation bucket and page identity.
#[inline(always)]
const fn canonical_phys_page(addr: u32) -> u32 {
    let phys = virtual_to_physical(addr);
    let canonical = if phys < 0x0080_0000 {
        phys & 0x001F_FFFF
    } else {
        phys
    };
    canonical & PAGE_MASK
}

/// One pre-decoded R3000A basic block residing strictly within a single 4 KiB page.
#[derive(Clone, Debug)]
pub struct DecodedBlock {
    /// Block start PC (4-byte aligned virtual address).
    pub(crate) start_pc: u32,
    /// Canonical physical 4 KiB page base (`canonical_phys_page(start_pc)`).
    pub(crate) page_addr: u32,
    /// Global cache epoch captured at decode time.
    pub(crate) global_epoch: u32,
    /// Page generation counter captured at decode time.
    pub(crate) page_gen: u32,
    /// Number of valid pre-decoded instructions in `ops` (`1..=MAX_BLOCK_OPS`).
    pub(crate) len: u8,
    /// True if `len >= 2` and `ops[len - 2]` is a branch/jump followed by its delay slot.
    pub(crate) has_branch_pair: bool,
    /// Whether this slot holds a valid decoded block.
    pub(crate) valid: bool,
    /// True if all ops in this cached block were verified resident in `R3000aState::icache`.
    pub(crate) icache_verified: bool,
    /// `icache.misses()` snapshot when `icache_verified` was established.
    pub(crate) icache_verified_misses: u64,
    /// `state.icache_epoch` snapshot when `icache_verified` was established.
    pub(crate) icache_verified_epoch: u32,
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
            len: 0,
            has_branch_pair: false,
            valid: false,
            icache_verified: false,
            icache_verified_misses: 0,
            icache_verified_epoch: 0,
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

    /// True if the block ends with a pre-decoded branch + delay-slot pair.
    #[inline]
    pub const fn has_branch_pair(&self) -> bool {
        self.has_branch_pair
    }

    /// Slice of pre-decoded micro-ops in this block.
    #[inline]
    pub fn ops(&self) -> &[DecodedOp] {
        &self.ops[..usize::from(self.len)]
    }
}

/// Decode a basic block starting at `start_pc` into `slot`.
///
/// Bundles a branch/jump and its delay slot together whenever the delay slot
/// lies on the same 4 KiB page and fits within [`MAX_BLOCK_OPS`].
fn decode_block_into<B: BusR3000a>(
    state: &R3000aState,
    bus: &B,
    slot: &mut DecodedBlock,
    start_pc: u32,
    global_epoch: u32,
    page_gen: u32,
) {
    let virt_page_addr = start_pc & PAGE_MASK;
    let virt_page_end = virt_page_addr.wrapping_add(1u32 << PAGE_SHIFT);
    let phys_page_addr = canonical_phys_page(start_pc);

    let mut pc = start_pc;
    let mut count = 0usize;
    let mut has_branch_pair = false;

    while count < MAX_BLOCK_OPS {
        let op = decode_r3000a(state.peek_insn(bus, pc));
        slot.ops[count] = op;
        count += 1;

        let next_pc = pc.wrapping_add(4);
        let next_same_page = (next_pc & PAGE_MASK) == virt_page_addr && next_pc != virt_page_end;

        if op.is_branch() {
            if next_same_page && count < MAX_BLOCK_OPS {
                let delay_op = decode_r3000a(state.peek_insn(bus, next_pc));
                slot.ops[count] = delay_op;
                count += 1;
                has_branch_pair = true;
            }
            break;
        }

        if op.is_terminator() || !next_same_page {
            break;
        }
        pc = next_pc;
    }

    slot.start_pc = start_pc;
    slot.page_addr = phys_page_addr;
    slot.global_epoch = global_epoch;
    slot.page_gen = page_gen;
    slot.len = count as u8;
    slot.has_branch_pair = has_branch_pair;
    slot.valid = true;
    slot.icache_verified = false;
    slot.icache_verified_misses = 0;
    slot.icache_verified_epoch = 0;
}

/// Direct-mapped pre-decoded IR basic-block cache with O(1) 4 KiB page invalidation.
///
/// Allocates fixed-size storage once at construction (`2048` blocks + `4096`
/// page-generation buckets under `alloc`; compact inline arrays under pure `no_std`).
/// Zero heap allocations and zero dynamic dispatch occur in hot execution loops.
#[derive(Clone, Debug)]
pub struct DecodedBlockCache {
    #[cfg(feature = "alloc")]
    entries: Box<[DecodedBlock]>,
    #[cfg(not(feature = "alloc"))]
    entries: [DecodedBlock; CACHE_SLOTS],

    #[cfg(feature = "alloc")]
    page_gens: Box<[u32]>,
    #[cfg(not(feature = "alloc"))]
    page_gens: [u32; PAGE_GEN_BUCKETS],

    global_epoch: u32,
    last_icache_epoch: u32,
    hits: u64,
    misses: u64,
}

impl Default for DecodedBlockCache {
    fn default() -> Self {
        Self::new()
    }
}

impl DecodedBlockCache {
    /// Construct an empty [`DecodedBlockCache`].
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
            last_icache_epoch: 0,
            hits: 0,
            misses: 0,
        }
    }

    /// Total block-cache hits observed.
    #[inline]
    pub const fn hits(&self) -> u64 {
        self.hits
    }

    /// Total block-cache misses (block decodes) observed.
    #[inline]
    pub const fn misses(&self) -> u64 {
        self.misses
    }

    /// Current global invalidation epoch.
    #[inline]
    pub const fn global_epoch(&self) -> u32 {
        self.global_epoch
    }

    #[inline(always)]
    const fn slot_index(pc: u32) -> usize {
        (((pc >> 2).wrapping_mul(0x9E37_79B9)) >> 16) as usize & (CACHE_SLOTS - 1)
    }

    #[inline(always)]
    const fn page_bucket(addr: u32) -> usize {
        let phys_page = canonical_phys_page(addr);
        (((phys_page >> PAGE_SHIFT).wrapping_mul(0x9E37_79B9)) >> 16) as usize
            & (PAGE_GEN_BUCKETS - 1)
    }

    /// Sync any pending I-Cache isolation / cache-control epoch change from `state`.
    #[inline(always)]
    fn sync_icache_epoch(&mut self, state: &R3000aState) {
        if state.icache_epoch != self.last_icache_epoch {
            self.last_icache_epoch = state.icache_epoch;
            self.invalidate_all();
        }
    }

    /// Look up or decode the basic block starting at `start_pc`, returning its slot index.
    #[inline]
    fn lookup_or_decode<B: BusR3000a>(
        &mut self,
        state: &R3000aState,
        bus: &B,
        start_pc: u32,
    ) -> usize {
        let idx = Self::slot_index(start_pc);
        let pbucket = Self::page_bucket(start_pc);
        let pgen = self.page_gens[pbucket];
        let gepoch = self.global_epoch;

        let hit = {
            let slot = &self.entries[idx];
            slot.valid
                && slot.start_pc == start_pc
                && slot.global_epoch == gepoch
                && slot.page_gen == pgen
        };

        if hit {
            self.hits = self.hits.wrapping_add(1);
        } else {
            self.misses = self.misses.wrapping_add(1);
            decode_block_into(state, bus, &mut self.entries[idx], start_pc, gepoch, pgen);
        }
        idx
    }

    /// Execute one pre-decoded op inside a cached block, maintaining exact parity
    /// with [`R3000aState::step_one`] for I-Cache refills, interrupts, PC hooks,
    /// `DCIC` breakpoints, and self-modifying stores.
    ///
    /// Returns `(cycles, yielded, stop_block)`.
    #[inline]
    fn run_block_op<B: BusR3000a>(
        &mut self,
        state: &mut R3000aState,
        bus: &mut B,
        op: DecodedOp,
        block_page: u32,
        cached_block: bool,
    ) -> (u32, bool, bool) {
        if state.check_pending_interrupt(bus) {
            return (1, bus.should_yield(), true);
        }

        if let Some(fault) = state.check_prefetch_faults() {
            return (fault.cycles, bus.should_yield(), true);
        }

        if let Some(hooked) = state.check_pc_hook(bus) {
            return (hooked.cycles, hooked.yielded || bus.should_yield(), true);
        }

        let (exec_op, fetch_cycles, invalidated_self) = if cached_block && state.icache_enabled {
            let (raw, refill_words) = state.icache.fetch(state.pc, bus);
            let fcyc = if refill_words == 0 {
                1
            } else {
                1u32.saturating_add(bus.icache_miss_cycles(state.pc, refill_words))
            };
            if raw == op.raw {
                (op, fcyc, false)
            } else {
                // RAM modified & hardware I-Cache refilled with a different word.
                self.invalidate_page(block_page);
                (decode_r3000a(raw), fcyc, true)
            }
        } else {
            (op, bus.fetch_cycles(state.pc), false)
        };

        let res = execute_op(state, bus, exec_op, fetch_cycles);
        let mut stop = res.broke_block || invalidated_self;

        if let Some(span) = res.store {
            let p0 = canonical_phys_page(span.first_addr);
            let p1 = canonical_phys_page(span.last_addr);
            self.invalidate_page(p0);
            if p1 != p0 {
                self.invalidate_page(p1);
            }
            if !cached_block && (p0 == block_page || p1 == block_page) {
                stop = true;
            }
        }

        if state.icache_epoch != self.last_icache_epoch {
            self.last_icache_epoch = state.icache_epoch;
            self.invalidate_all();
            stop = true;
        }

        let yielded = res.yielded || bus.should_yield();
        (res.cycles, yielded, stop)
    }
}

impl BlockExecutor for DecodedBlockCache {
    fn execute_block<B: BusR3000a>(
        &mut self,
        state: &mut R3000aState,
        bus: &mut B,
        max_cycles: u32,
    ) -> u32 {
        if max_cycles == 0 {
            return 0;
        }

        let mut elapsed = 0u32;

        'outer: while elapsed < max_cycles {
            self.sync_icache_epoch(state);

            // Handle pending branch delay slot, misaligned PC, or User-mode kernel access
            // via direct single-step before entering the block cache.
            if state.in_delay_slot
                || (state.pc & 3) != 0
                || (state.cop0.in_user_mode() && state.pc >= 0x8000_0000)
            {
                let res = state.step_one(bus);
                elapsed = elapsed.saturating_add(res.cycles);
                if let Some(span) = res.store {
                    let p0 = span.first_addr & PAGE_MASK;
                    let p1 = span.last_addr & PAGE_MASK;
                    self.invalidate_page(p0);
                    if p1 != p0 {
                        self.invalidate_page(p1);
                    }
                }
                self.sync_icache_epoch(state);
                if res.yielded || bus.should_yield() {
                    break;
                }
                continue;
            }

            let start_pc = state.pc;
            let idx = self.lookup_or_decode(state, bus, start_pc);
            let block_len = usize::from(self.entries[idx].len);
            let block_page = self.entries[idx].page_addr;
            let cached_block = state.icache_enabled && is_cached_segment(start_pc);

            let icache_fast = cached_block
                && self.entries[idx].icache_verified
                && self.entries[idx].icache_verified_misses == state.icache.misses()
                && self.entries[idx].icache_verified_epoch == state.icache_epoch
                && state.icache.is_hit_fast(start_pc);
            let can_fast_path = (!cached_block || icache_fast)
                && !bus.has_pc_hook_in_page(start_pc & PAGE_MASK)
                && (state.cop0.dcic & crate::cpu::cop0::dcic::PC_EN) == 0;

            if can_fast_path {
                // Single unified fast loop: aligned in-page block, no PC hook on this page,
                // no DCIC PC breakpoint, and either provably resident I-Cache hits (1 cycle
                // each) or uncached segment. Tight self-loops repeat in-place without re-hashing.
                state.cop0.update_irq_line(bus.irq_pending());
                'fast_repeat: loop {
                    let mut ops_executed = 0u64;
                    let mut exited_early = false;
                    let mut yielded_out = false;
                    let mut op_idx = 0usize;
                    while op_idx < block_len {
                        if elapsed >= max_cycles {
                            exited_early = true;
                            break;
                        }
                        if (state.cop0.sr & crate::cpu::cop0::sr::IEC) != 0 {
                            let irq = bus.irq_pending();
                            let ip = (state.cop0.cause & crate::cpu::cop0::cause::IP_SW_MASK)
                                | if irq { crate::cpu::cop0::cause::IP2 } else { 0 };
                            if (state.cop0.sr & ip & crate::cpu::cop0::cause::IP_MASK) != 0 {
                                if icache_fast && ops_executed != 0 {
                                    state.icache.add_hits(ops_executed);
                                    ops_executed = 0;
                                }
                                state.cop0.update_irq_line(irq);
                                state.take_interrupt();
                                elapsed = elapsed.saturating_add(1);
                                yielded_out = bus.should_yield();
                                exited_early = true;
                                break;
                            }
                        }
                        let op = self.entries[idx].ops[op_idx];
                        let fetch_cycles = if icache_fast {
                            ops_executed += 1;
                            1
                        } else {
                            bus.fetch_cycles(state.pc)
                        };
                        let res = execute_op(state, bus, op, fetch_cycles);
                        elapsed = elapsed.saturating_add(res.cycles);
                        if let Some(span) = res.store {
                            let p0 = canonical_phys_page(span.first_addr);
                            let p1 = canonical_phys_page(span.last_addr);
                            self.invalidate_page(p0);
                            if p1 != p0 {
                                self.invalidate_page(p1);
                            }
                            state.cop0.update_irq_line(bus.irq_pending());
                            if !cached_block && (p0 == block_page || p1 == block_page) {
                                exited_early = true;
                            }
                        }
                        if state.icache_epoch != self.last_icache_epoch {
                            self.last_icache_epoch = state.icache_epoch;
                            self.invalidate_all();
                            exited_early = true;
                        }
                        if res.broke_block {
                            exited_early = true;
                        }
                        if res.yielded || bus.should_yield() {
                            yielded_out = true;
                            exited_early = true;
                        }
                        if exited_early {
                            break;
                        }
                        op_idx += 1;
                    }
                    if icache_fast && ops_executed != 0 {
                        state.icache.add_hits(ops_executed);
                    }
                    if yielded_out {
                        break 'outer;
                    }
                    if !exited_early
                        && elapsed < max_cycles
                        && state.pc == start_pc
                        && !state.in_delay_slot
                        && (state.cop0.dcic & crate::cpu::cop0::dcic::PC_EN) == 0
                        && state.icache_epoch == self.last_icache_epoch
                    {
                        continue 'fast_repeat;
                    }
                    break 'fast_repeat;
                }
                continue;
            }

            let start_icache_epoch = state.icache_epoch;
            let pbucket = Self::page_bucket(start_pc);
            let start_page_gen = self.page_gens[pbucket];
            let mut completed_full = true;

            for op_idx in 0..block_len {
                if elapsed >= max_cycles {
                    completed_full = false;
                    break;
                }
                let op = self.entries[idx].ops[op_idx];
                let (cyc, yielded, stop) =
                    self.run_block_op(state, bus, op, block_page, cached_block);
                elapsed = elapsed.saturating_add(cyc);
                if yielded {
                    break 'outer;
                }
                if stop {
                    completed_full = false;
                    break;
                }
            }

            if cached_block
                && completed_full
                && state.icache_epoch == start_icache_epoch
                && self.page_gens[pbucket] == start_page_gen
            {
                let slot = &mut self.entries[idx];
                slot.icache_verified = true;
                slot.icache_verified_misses = state.icache.misses();
                slot.icache_verified_epoch = state.icache_epoch;
            }
        }

        state.cop0.update_irq_line(bus.irq_pending());
        elapsed
    }

    #[inline]
    fn invalidate_page(&mut self, page_addr: u32) {
        let bucket = Self::page_bucket(page_addr);
        let next = self.page_gens[bucket].wrapping_add(1);
        if next == 0 {
            self.page_gens[bucket] = 1;
            self.invalidate_all();
        } else {
            self.page_gens[bucket] = next;
        }
    }

    #[inline]
    fn invalidate_all(&mut self) {
        let next = self.global_epoch.wrapping_add(1);
        if next == 0 {
            self.global_epoch = 1;
            for entry in self.entries.iter_mut() {
                entry.valid = false;
            }
        } else {
            self.global_epoch = next;
        }
    }
}
