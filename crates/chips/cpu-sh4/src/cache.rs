// SPDX-License-Identifier: MIT
//! Static-dispatch [`BlockExecutor`] trait, [`InterpreterExecutor`], and Stage 1
//! [`DecodedBlockCache`] for Hitachi SH-4.
//!
//! Pre-decodes 16-bit SH-4 basic blocks once into compact [`DecodedOp`] arrays
//! (up to 64 instructions strictly within one 4 KiB virtual & physical page) with
//! pre-resolved `(branch, delay_slot)` pairs, O(1) 4 KiB physical-page SMC
//! invalidation, automatic ITLB/UTLB and `CCR.ICI` I-cache epoch invalidation,
//! and O(1) idle-loop (`BRA -2; NOP`) fast-exit bounded by TMU IRQs.

#[cfg(feature = "alloc")]
use alloc::boxed::Box;
#[cfg(feature = "alloc")]
use alloc::vec;

use crate::ir::{DecodedOp, OpKind};
use crate::isa::{decode_sh4, execute_op};
use crate::{BusSh4, Sh4State};

/// Maximum number of pre-decoded 16-bit micro-ops stored in one cached basic block.
pub const MAX_BLOCK_OPS: usize = 64;

/// Page shift matching 4 KiB Fastmem / SMC invalidation pages (`4096` bytes).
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
    decode_block_into(bus, &mut block, start_pc, start_paddr, 0, 0);
    block
}

/// Decode an SH-4 basic block into `slot`, bounded to a single 4 KiB page in BOTH
/// virtual and physical address spaces (so a single TLB entry covers all instructions).
pub(crate) fn decode_block_into<B: BusSh4>(
    bus: &B,
    slot: &mut DecodedBlock,
    start_pc: u32,
    start_paddr: u32,
    global_epoch: u32,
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

    // Pure self-spin idle loop: `BRA -2; NOP` (`pc + 4 + (-2 * 2) == pc`).
    let is_idle_loop = count == 2
        && has_branch_pair
        && slot.ops[0].kind == OpKind::Bra
        && slot.ops[0].imm == -2
        && slot.ops[1].kind == OpKind::Nop;

    slot.start_pc = start_pc;
    slot.start_paddr = start_paddr;
    slot.phys_page = phys_page;
    slot.global_epoch = global_epoch;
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
    page_gens: Box<[u32]>,
    #[cfg(not(feature = "alloc"))]
    page_gens: [u32; PAGE_GEN_BUCKETS],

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
            page_gens: vec![1u32; PAGE_GEN_BUCKETS].into_boxed_slice(),
            #[cfg(not(feature = "alloc"))]
            page_gens: [1u32; PAGE_GEN_BUCKETS],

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
        (((phys_addr >> PAGE_SHIFT).wrapping_mul(0x9E37_79B9)) >> 16) as usize
            & (PAGE_GEN_BUCKETS - 1)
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
        let pbucket = Self::page_bucket(start_paddr);
        let pgen = self.page_gens[pbucket];
        let gepoch = self.global_epoch;

        let hit = {
            let slot = &self.entries[idx];
            slot.valid
                && slot.start_pc == start_pc
                && slot.start_paddr == start_paddr
                && slot.global_epoch == gepoch
                && slot.page_gen == pgen
        };

        if hit {
            self.hits = self.hits.wrapping_add(1);
        } else {
            self.misses = self.misses.wrapping_add(1);
            decode_block_into(
                bus,
                &mut self.entries[idx],
                start_pc,
                start_paddr,
                gepoch,
                pgen,
            );
        }
        idx
    }

    #[cfg(feature = "jit-wasm")]
    #[inline]
    pub(crate) fn slot(&self, idx: usize) -> &DecodedBlock {
        &self.entries[idx]
    }

    /// Execute one already-decoded block slot `idx` with budget `remaining_cycles`,
    /// invoking `on_page_dirty(phys_page)` for every physical 4 KiB page written by stores.
    /// Returns `(added_cycles, yielded)`.
    pub(crate) fn run_decoded_slot_with_hook<B: BusSh4, F: FnMut(u32)>(
        &mut self,
        idx: usize,
        state: &mut Sh4State,
        bus: &mut B,
        remaining_cycles: u32,
        mut on_page_dirty: F,
    ) -> (u32, bool) {
        let block_len = usize::from(self.entries[idx].len);
        let block_phys_page = self.entries[idx].phys_page;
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
                let p0 = span.first_paddr & PAGE_MASK;
                let p1 = span.last_paddr & PAGE_MASK;
                self.invalidate_page(p0);
                on_page_dirty(p0);
                if p1 != p0 {
                    let mut p = p0.wrapping_add(1 << PAGE_SHIFT);
                    let mut steps = 0u32;
                    while steps < 16 {
                        self.invalidate_page(p);
                        on_page_dirty(p);
                        if p == p1 {
                            break;
                        }
                        p = p.wrapping_add(1 << PAGE_SHIFT);
                        steps += 1;
                    }
                    if p != p1 {
                        self.invalidate_all();
                        // Signal overflow so Stage 2A/2B also invalidates safely.
                        for k in 0..17u32 {
                            on_page_dirty(k << PAGE_SHIFT);
                        }
                    }
                }
                if (p0 <= block_phys_page && block_phys_page <= p1)
                    || state.has_deliverable_interrupt(bus)
                {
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
                    let p0 = span.first_paddr & PAGE_MASK;
                    let p1 = span.last_paddr & PAGE_MASK;
                    self.invalidate_page(p0);
                    on_page_dirty(p0);
                    if p1 != p0 {
                        self.invalidate_page(p1);
                        on_page_dirty(p1);
                    }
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

    /// Side-effect-free fetch address translation for block lookup.
    #[inline]
    pub(crate) fn translate_fetch(state: &Sh4State, pc: u32) -> Option<u32> {
        state.mmu.translate_fetch_peek(pc, state.is_privileged())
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
                    let p0 = span.first_paddr & PAGE_MASK;
                    let p1 = span.last_paddr & PAGE_MASK;
                    self.invalidate_page(p0);
                    if p1 != p0 {
                        self.invalidate_page(p1);
                    }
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
            let Some(start_paddr) = Self::translate_fetch(state, start_pc) else {
                let res = state.step_one(bus);
                elapsed = elapsed.saturating_add(res.cycles);
                if res.yielded || bus.should_yield() {
                    break;
                }
                continue;
            };

            // 6. Lookup/decode and execute cached block.
            let idx = self.lookup_or_decode(bus, start_pc, start_paddr);
            let (added, yielded) =
                self.run_decoded_slot_with_hook(idx, state, bus, max_cycles - elapsed, |_| {});
            elapsed = elapsed.saturating_add(added);
            if yielded {
                break;
            }
        }

        elapsed
    }

    #[inline]
    fn invalidate_page(&mut self, phys_addr: u32) {
        let bucket = Self::page_bucket(phys_addr);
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
