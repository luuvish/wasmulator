// SPDX-License-Identifier: MIT
//! Static-dispatch [`BlockExecutor`] trait, [`Sh2Interpreter`] reference executor,
//! and Stage 1 [`DecodedBlockCache`] for Hitachi SH-2 (SH7604).
//!
//! Incorporates the Phase 15 exact page + 64-byte sub-page SMC invalidation cache:
//! - Open-addressed exact-tagged 4 KiB page table (`0` cross-page hash collisions)
//! - Conservative 64-byte line bitmask (`u64`) + intrusive per-page slot list for
//!   byte-exact sub-page invalidation on mixed code+data pages
//! - Automatic `CCR.CP` / address-array `icache_epoch` flushing
//! - Support for executing code from both external memory (`0x0000_0000..=0x3FFF_FFFF`)
//!   AND `2 KiB` Cache-as-RAM Scratchpad (`0xC000_0000..=0xDFFF_FFFF`)
//! - Direct block-to-block chaining with batched FRT/WDT cycle accounting and
//!   exact O(1) `BRA -2; NOP` (3-cycle) idle-loop skipping.

#[cfg(feature = "alloc")]
use alloc::boxed::Box;
#[cfg(feature = "alloc")]
use alloc::vec;

use crate::ir::{DecodedOp, OpKind, StoreSpan};
use crate::isa::{decode_sh2, execute_op};
use crate::sh2_cache::Sh2Cache;
use crate::{Sh2Bus, Sh2State};

/// Maximum number of pre-decoded 16-bit micro-ops stored in one cached basic block.
pub const MAX_BLOCK_OPS: usize = 64;

/// Page shift matching 4 KiB Fastmem / SMC invalidation pages (`4096` bytes).
pub const PAGE_SHIFT: u32 = 12;

/// 4 KiB page address mask (`!0xFFF`).
pub const PAGE_MASK: u32 = !((1u32 << PAGE_SHIFT) - 1);

/// Sub-page shift matching 64-byte SMC invalidation lines (`64` bytes).
pub const SUBPAGE_SHIFT: u32 = 6;

/// 64-byte sub-page address mask (`!0x3F`).
pub const SUBPAGE_MASK: u32 = !((1u32 << SUBPAGE_SHIFT) - 1);

/// Normalizes an SH-2 external cached/cache-through address (`0x0000_0000..=0x3FFF_FFFF`)
/// to its 29-bit physical address (`0x0000_0000..=0x1FFF_FFFF`), leaving scratchpad
/// (`0xC000_0000..`) and other regions untouched.
#[inline(always)]
pub(crate) const fn normalize_phys_addr(addr: u32) -> u32 {
    if addr < 0x4000_0000 {
        addr & 0x1FFF_FFFF
    } else {
        addr
    }
}

/// Normalizes an SH-2 address to its 64-byte physical sub-page base.
#[inline(always)]
pub(crate) const fn normalize_phys_subpage(addr: u32) -> u32 {
    normalize_phys_addr(addr) & SUBPAGE_MASK
}

/// Normalizes an inclusive SH-2 byte range `[min, max]` to 29-bit physical space.
#[inline(always)]
pub(crate) const fn normalize_phys_range(min: u32, max: u32) -> (u32, u32) {
    if min <= max && min < 0x4000_0000 && max < 0x4000_0000 {
        if (min ^ max) < 0x2000_0000 {
            (min & 0x1FFF_FFFF, max & 0x1FFF_FFFF)
        } else {
            (1, 0)
        }
    } else {
        (min, max)
    }
}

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

/// Rebuild threshold (`75%` occupancy) keeping linear probe chains short.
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

/// Static-dispatch basic-block execution backend for [`crate::CpuSh2`].
///
/// Implemented by:
/// - [`Sh2Interpreter`] — exact single-instruction reference executor
/// - [`DecodedBlockCache`] — Stage 1 pre-decoded IR superblock cache
/// - `Sh2WasmJitBackend` (`jit-wasm` / `wasm-jit` feature) — Stage 2A `wasmulator-jit-wasm`
/// - `Sh2NativeJitBackend` (`native-jit` feature) — Stage 2B `wasmulator-jit-native` (Cranelift)
pub trait BlockExecutor: Default {
    /// Execute instructions/blocks until at least `max_cycles` have elapsed
    /// (or `0` if `max_cycles == 0`), or until [`Sh2Bus::should_yield`] requests early exit.
    fn execute_block<B: Sh2Bus>(
        &mut self,
        state: &mut Sh2State,
        bus: &mut B,
        max_cycles: u32,
    ) -> u32;

    /// Invalidate cached blocks residing on the physical 4 KiB page containing `phys_addr`.
    fn invalidate_page(&mut self, phys_addr: u32);

    /// Invalidate cached blocks overlapping the physical 64-byte sub-page containing `phys_addr`.
    #[inline]
    fn invalidate_subpage(&mut self, phys_addr: u32) {
        let lo = normalize_phys_subpage(phys_addr);
        self.invalidate_range(lo, lo | 63);
    }

    /// Invalidate cached blocks overlapping inclusive physical byte range `[min, max]`.
    #[inline]
    fn invalidate_range(&mut self, min: u32, max: u32) {
        if min > max {
            self.invalidate_all();
            return;
        }
        let p0 = min & PAGE_MASK;
        let p1 = max & PAGE_MASK;
        let span_pages = (p1 - p0) >> PAGE_SHIFT;
        if span_pages <= 16 {
            let mut p = p0;
            loop {
                self.invalidate_page(p);
                if p == p1 {
                    break;
                }
                p = p.wrapping_add(1 << PAGE_SHIFT);
            }
        } else {
            self.invalidate_all();
        }
    }

    /// Invalidate all cached blocks (e.g., on `CCR.CP`, reset, or SaveState load).
    fn invalidate_all(&mut self);
}

/// Zero-size exact single-instruction reference executor implementing [`BlockExecutor`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct Sh2Interpreter;

/// Alias of [`Sh2Interpreter`] matching sibling CPU crates.
pub type InterpreterExecutor = Sh2Interpreter;

impl BlockExecutor for Sh2Interpreter {
    fn execute_block<B: Sh2Bus>(
        &mut self,
        state: &mut Sh2State,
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
                    let skip = match state.cycles_until_timer_irq() {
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
    fn invalidate_subpage(&mut self, _phys_addr: u32) {}

    #[inline]
    fn invalidate_range(&mut self, _min: u32, _max: u32) {}

    #[inline]
    fn invalidate_all(&mut self) {}
}

/// Pre-classified tight self-polling wait loop shape for exact O(1) cycle skipping.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum PollLoopKind {
    None = 0,
    /// Unconditional pure self-spin (`BRA -2; NOP`, 3 cycles/iter).
    BraSelf = 1,
    /// `MOV.B @Rm, R0; TST #0x80, R0; BT start` or `BT/S start; NOP` (5 cycles/iter),
    /// polling SH7604 on-chip `FRT.FTCSR` (`0xFFFF_FE11`) bit 7 (`ICF`).
    FtcsrIcfImm = 2,
    /// `MOV.B @Rm, Rn; TST Rk, Rn; BT start` or `BT/S start; NOP` (5 cycles/iter),
    /// polling SH7604 on-chip `FRT.FTCSR` (`0xFFFF_FE11`) bit 7 (`ICF`) with register mask.
    FtcsrIcfReg = 3,
}

/// Controls block-to-block chaining inside [`DecodedBlockCache::run_chained_with_hook`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum ChainPolicy {
    /// Chain freely across all valid decoded external-memory blocks (Stage 1 IR default).
    All,
    /// Execute only the starting block without chaining (cold JIT profiling).
    #[cfg(feature = "jit-wasm")]
    SingleBlock,
    /// Chain only back to the exact starting PC (hot JIT-backoff / non-JIT self-loop).
    #[cfg(feature = "jit-wasm")]
    SelfOnly(u32),
}

/// One pre-decoded SH-2 basic block residing strictly within a single 4 KiB page.
#[derive(Clone, Debug)]
pub struct DecodedBlock {
    /// Block start 32-bit virtual PC (2-byte aligned).
    pub(crate) start_pc: u32,
    /// Block start normalized physical address (`0x0000_0000..=0x1FFF_FFFF` or `0xC000_0000..=0xC000_0FFF`).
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
    /// True if block is an unconditional pure self-spin (`BRA -2; NOP`, 3 cycles/iter).
    pub(crate) is_idle_loop: bool,
    /// Pre-classified wait-loop kind for exact O(1) skipping.
    pub(crate) poll_kind: PollLoopKind,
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
            poll_kind: PollLoopKind::None,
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

/// Decode a standalone external-memory basic block starting at `start_pc`.
pub fn decode_block_at<B: Sh2Bus>(bus: &B, start_pc: u32) -> DecodedBlock {
    let mut block = DecodedBlock::empty();
    let paddr = start_pc & 0x1FFF_FFFF;
    decode_block_into(bus, None, &mut block, start_pc, paddr, 0, 0, 0);
    block
}

#[inline(always)]
const fn is_external_fetch_pc(pc: u32) -> bool {
    (pc & 1) == 0 && pc < 0x4000_0000
}

/// Translate SH-2 fetch PC to normalized physical code address, or `None` on Address Error.
#[inline(always)]
pub(crate) const fn translate_fetch_pc(pc: u32) -> Option<u32> {
    if (pc & 1) != 0 {
        return None;
    }
    match pc >> 29 {
        0 | 1 => Some(pc & 0x1FFF_FFFF),
        6 => Some(0xC000_0000 | (pc & 0xFFF)),
        _ => None,
    }
}

/// Decode an SH-2 basic block into `slot`, bounded strictly within a single 4 KiB page.
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_block_into<B: Sh2Bus>(
    bus: &B,
    cache: Option<&Sh2Cache>,
    slot: &mut DecodedBlock,
    start_pc: u32,
    start_paddr: u32,
    global_epoch: u32,
    page_idx: u16,
    page_gen: u32,
) {
    let vpage = start_pc & PAGE_MASK;
    let phys_page = start_paddr & PAGE_MASK;
    let from_scratchpad = phys_page == 0xC000_0000;

    let read_word = |p: u32| -> u16 {
        if from_scratchpad {
            cache.map_or(0, |c| c.data_array_read16(p & 0xFFF))
        } else {
            bus.read_code16(p)
        }
    };

    let mut pc = start_pc;
    let mut paddr = start_paddr;
    let mut count = 0usize;
    let mut has_branch_pair = false;
    let mut all_jit = true;

    while count < MAX_BLOCK_OPS {
        let op = decode_sh2(read_word(paddr));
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
                let delay_op = decode_sh2(read_word(next_paddr));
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

    // Pure self-spin idle loop: `BRA -2; NOP` (3 SH-2 cycles per iteration).
    let is_idle_loop = count == 2
        && has_branch_pair
        && slot.ops[0].kind == OpKind::Bra
        && slot.ops[0].imm == -2
        && slot.ops[1].kind == OpKind::Nop;

    // Classify exact 5-cycle on-chip `FRT.FTCSR` (`0xFFFF_FE11`) `ICF` (bit 7) wait loops:
    //   `MOV.B @Rm, R0; TST #0x80, R0; BT -4` (or `BT/S -4; NOP`)
    //   `MOV.B @Rm, Rn; TST Rk, Rn;    BT -4` (or `BT/S -4; NOP`)
    let is_self_bt5 = (count == 3
        && !has_branch_pair
        && slot.ops[2].kind == OpKind::Bt
        && slot.ops[2].imm == -4)
        || (count == 4
            && has_branch_pair
            && slot.ops[2].kind == OpKind::Bts
            && slot.ops[2].imm == -4
            && slot.ops[3].kind == OpKind::Nop);

    let poll_kind = if is_idle_loop {
        PollLoopKind::BraSelf
    } else if is_self_bt5 && slot.ops[0].kind == OpKind::MovBLoad && slot.ops[0].m != slot.ops[0].n
    {
        if slot.ops[0].n == 0
            && slot.ops[1].kind == OpKind::TstImm
            && ((slot.ops[1].imm as u16) & 0xFF) == 0x80
        {
            PollLoopKind::FtcsrIcfImm
        } else if slot.ops[1].kind == OpKind::Tst
            && ((slot.ops[1].n == slot.ops[0].n && slot.ops[1].m != slot.ops[0].n)
                || (slot.ops[1].m == slot.ops[0].n && slot.ops[1].n != slot.ops[0].n))
        {
            PollLoopKind::FtcsrIcfReg
        } else {
            PollLoopKind::None
        }
    } else {
        PollLoopKind::None
    };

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
    slot.poll_kind = poll_kind;
    slot.all_jit_supported = all_jit;
    slot.valid = true;
}

/// Stage 1 direct-mapped pre-decoded IR basic-block cache for Hitachi SH-2
/// with O(1) exact 4 KiB page-tagged and 64-byte sub-page SMC invalidation.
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
    hits: u64,
    misses: u64,
    smc_invalidations: u64,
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
            hits: 0,
            misses: 0,
            smc_invalidations: 0,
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
    pub const fn smc_invalidations(&self) -> u64 {
        self.smc_invalidations
    }

    #[inline]
    pub const fn global_epoch(&self) -> u32 {
        self.global_epoch
    }

    #[inline]
    pub const fn decoded_total(&self) -> u32 {
        self.decoded_total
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

    /// Synchronizes `last_icache_epoch` with `state.icache_epoch` without wiping
    /// clean ROM/RAM decoded blocks on routine `CCR.CP` data-cache purges.
    ///
    /// All self-modifying, cross-CPU, and DMA code writes already invalidate
    /// overlapping blocks via exact byte/64-byte sub-page/page hooks, while
    /// `Sh2Cache::write_ccr` purges the 4 KiB data cache accurately.
    #[inline(always)]
    pub(crate) fn sync_epochs(&mut self, state: &Sh2State) {
        if state.icache_epoch != self.last_icache_epoch {
            self.last_icache_epoch = state.icache_epoch;
        }
    }

    /// Look up or decode the basic block starting at `(start_pc, start_paddr)`.
    #[inline]
    pub(crate) fn lookup_or_decode<B: Sh2Bus>(
        &mut self,
        bus: &B,
        cache: &Sh2Cache,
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
            decode_block_into(
                bus,
                Some(cache),
                &mut self.entries[idx],
                start_pc,
                start_paddr,
                0,
                0,
                0,
            );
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

    /// Returns `true` when `block` is polling on-chip `FRT.FTCSR` (`0xFFFF_FE11`) bit 7 (`ICF`)
    /// while `ICF == 0`, guaranteeing every iteration until the next external `FTI` pulse takes
    /// the self-branch in exactly `5` cycles (with `R0`/`Rn` updated from `FTCSR` on the final
    /// iteration executed normally).
    #[inline(always)]
    fn ftcsr_icf_poll_active(block: &DecodedBlock, state: &Sh2State) -> bool {
        match block.poll_kind {
            PollLoopKind::FtcsrIcfImm => {
                let addr_reg = block.ops[0].m as usize;
                state.r[addr_reg] == 0xFFFF_FE11
                    && (state.periph.frt.ftcsr & crate::periph::FrtState::FTCSR_ICF) == 0
            }
            PollLoopKind::FtcsrIcfReg => {
                let load_n = block.ops[0].n;
                let addr_reg = block.ops[0].m as usize;
                let mask_reg = if block.ops[1].n == load_n {
                    block.ops[1].m as usize
                } else {
                    block.ops[1].n as usize
                };
                state.r[addr_reg] == 0xFFFF_FE11
                    && (state.r[mask_reg] & 0x7F) == 0
                    && (state.periph.frt.ftcsr & crate::periph::FrtState::FTCSR_ICF) == 0
            }
            _ => false,
        }
    }

    /// Execute one already-decoded block slot `idx` with budget `remaining_cycles`,
    /// invoking `on_store_dirty(span)` for every physical byte range written by stores.
    pub(crate) fn run_decoded_slot_with_hook<B: Sh2Bus, F: FnMut(StoreSpan)>(
        &mut self,
        idx: usize,
        state: &mut Sh2State,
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

        let timer_cap = match state.cycles_until_timer_irq() {
            Some(d) => remaining_cycles.min(d),
            None => remaining_cycles,
        };

        // O(1) pure self-spin idle loop fast-skip (`BRA -2; NOP` = 3 cycles/iter).
        if is_idle_loop && timer_cap >= 3 {
            let skip = (timer_cap / 3) * 3;
            if skip >= 3 {
                bus.idle_cycles(skip);
                state.advance_cycles(skip);
                return (skip, bus.should_yield());
            }
        }

        let mut added = 0u32;

        // O(1) exact on-chip `FRT.FTCSR` (`0xFFFF_FE11`) `ICF` wait-loop fast-skip:
        // skip `N - 1` iterations analytically, then execute the final iteration normally so
        // `R0`/`Rn` captures the exact post-tick `FTCSR` value (including `OCFA`/`OCFB`/`OVF`).
        if timer_cap >= 10 && Self::ftcsr_icf_poll_active(&self.entries[idx], state) {
            let skip = ((timer_cap / 5) - 1) * 5;
            state.advance_cycles(skip);
            added = skip;
        }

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

            let mut break_block = res.broke_block || state.sleeping || state.in_delay_slot;
            if let Some(span) = res.store {
                self.invalidate_range(span.first_paddr, span.last_paddr);
                on_store_dirty(span);
                let self_modified =
                    span.first_paddr <= block_code_end && block_code_start <= span.last_paddr;
                if self_modified || state.has_deliverable_interrupt(bus) {
                    break_block = true;
                }
            }
            if state.icache_epoch != self.last_icache_epoch {
                self.sync_epochs(state);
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
            if let Some(span) = bres.store {
                self.invalidate_range(span.first_paddr, span.last_paddr);
                on_store_dirty(span);
            }
            if bres.yielded || bus.should_yield() {
                return (added, true);
            }
            if bres.broke_block {
                return (added, false);
            }

            if state.pc == delay_pc && added < remaining_cycles {
                if !state.in_delay_slot && added >= timer_cap {
                    return (added, false);
                }
                let dres = execute_op(state, bus, delay_op);
                added = added.saturating_add(dres.cycles);

                if let Some(span) = dres.store {
                    self.invalidate_range(span.first_paddr, span.last_paddr);
                    on_store_dirty(span);
                }
                if state.icache_epoch != self.last_icache_epoch {
                    self.sync_epochs(state);
                }
                if dres.yielded || bus.should_yield() {
                    return (added, true);
                }
            }
        }

        (added, false)
    }

    /// High-throughput Stage 1 block-chaining executor with inline hot ALU/load/store/branch
    /// execution, O(1) idle/`FRT.FTCSR` wait-loop skipping, and batched FRT/WDT cycle accounting
    /// (preserving 100% bit-exact parity).
    pub(crate) fn run_chained_with_hook<B: Sh2Bus, F: FnMut(StoreSpan)>(
        &mut self,
        state: &mut Sh2State,
        bus: &mut B,
        start_idx: usize,
        remaining_cycles: u32,
        chain_policy: ChainPolicy,
        mut on_store_dirty: F,
    ) -> (u32, bool) {
        let timer_cap = match state.cycles_until_timer_irq() {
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
            let poll_kind = self.entries[idx].poll_kind;
            let has_branch_pair = self.entries[idx].has_branch_pair;
            let fallthrough_slot = usize::from(self.entries[idx].fallthrough_slot);
            let branch_slot = usize::from(self.entries[idx].branch_slot);

            // O(1) pure self-spin idle loop (`BRA -2; NOP`) & `FRT.FTCSR.ICF` wait-loop skipping.
            match poll_kind {
                PollLoopKind::None => {}
                PollLoopKind::BraSelf => {
                    let rem = timer_cap - total_added;
                    if rem >= 3 {
                        if pending_cycles > 0 {
                            state.advance_cycles(pending_cycles);
                            pending_cycles = 0;
                        }
                        let skip = (rem / 3) * 3;
                        bus.idle_cycles(skip);
                        state.advance_cycles(skip);
                        total_added = total_added.saturating_add(skip);
                        yielded = bus.should_yield();
                        break 'chain;
                    }
                }
                PollLoopKind::FtcsrIcfImm | PollLoopKind::FtcsrIcfReg => {
                    let rem = timer_cap - total_added;
                    if rem >= 10 && Self::ftcsr_icf_poll_active(&self.entries[idx], state) {
                        if pending_cycles > 0 {
                            state.advance_cycles(pending_cycles);
                            pending_cycles = 0;
                        }
                        let skip = ((rem / 5) - 1) * 5;
                        state.advance_cycles(skip);
                        total_added = total_added.saturating_add(skip);
                    }
                }
            }

            let straight_end = if has_branch_pair {
                block_len - 2
            } else {
                block_len
            };

            let cache_en = state.cache.enabled();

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
                    OpKind::MovBLoad | OpKind::MovBLoadPost | OpKind::MovBLoadDisp => {
                        let (vaddr, dst_reg) = match op.kind {
                            OpKind::MovBLoadDisp => (
                                state.r[m].wrapping_add((op.imm as u16 as u32) & 0xF),
                                0usize,
                            ),
                            _ => (state.r[m], n),
                        };
                        if vaddr < 0x4000_0000 {
                            let val = if cache_en && vaddr < 0x2000_0000 {
                                state.cache.read8(vaddr, bus)
                            } else {
                                bus.read8(vaddr & 0x1FFF_FFFF)
                            };
                            if op.kind == OpKind::MovBLoadPost && n != m {
                                state.r[m] = vaddr.wrapping_add(1);
                            }
                            state.r[dst_reg] = val as i8 as i32 as u32;
                            pc = pc.wrapping_add(2);
                            total_added += 1;
                            pending_cycles += 1;
                            continue;
                        }
                        if vaddr == 0xFFFF_FE11 && op.kind != OpKind::MovBLoadPost {
                            if pending_cycles > 0 {
                                state.advance_cycles(pending_cycles);
                                pending_cycles = 0;
                            }
                            state.r[dst_reg] = state.periph.frt.ftcsr as i8 as i32 as u32;
                            pc = pc.wrapping_add(2);
                            total_added += 1;
                            pending_cycles += 1;
                            continue;
                        }
                        if (vaddr >> 29) == 6 {
                            let val = state.cache.data_array_read8(vaddr & 0xFFF);
                            if op.kind == OpKind::MovBLoadPost && n != m {
                                state.r[m] = vaddr.wrapping_add(1);
                            }
                            state.r[dst_reg] = val as i8 as i32 as u32;
                            pc = pc.wrapping_add(2);
                            total_added += 1;
                            pending_cycles += 1;
                            continue;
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
                            on_store_dirty(span);
                        }
                        if res.yielded || bus.should_yield() {
                            yielded = true;
                        }
                        break 'chain;
                    }
                    OpKind::MovWLoad | OpKind::MovWLoadPost | OpKind::MovWLoadDisp => {
                        let (vaddr, dst_reg) = match op.kind {
                            OpKind::MovWLoadDisp => (
                                state.r[m].wrapping_add(((op.imm as u16 as u32) & 0xF) << 1),
                                0usize,
                            ),
                            _ => (state.r[m], n),
                        };
                        if (vaddr & 1) == 0 && vaddr < 0x4000_0000 {
                            let val = if cache_en && vaddr < 0x2000_0000 {
                                state.cache.read16(vaddr, bus)
                            } else {
                                bus.read16(vaddr & 0x1FFF_FFFF)
                            };
                            if op.kind == OpKind::MovWLoadPost && n != m {
                                state.r[m] = vaddr.wrapping_add(2);
                            }
                            state.r[dst_reg] = val as i16 as i32 as u32;
                            pc = pc.wrapping_add(2);
                            total_added += 1;
                            pending_cycles += 1;
                            continue;
                        }
                        if (vaddr & 1) == 0 && (vaddr >> 29) == 6 {
                            let val = state.cache.data_array_read16(vaddr & 0xFFF);
                            if op.kind == OpKind::MovWLoadPost && n != m {
                                state.r[m] = vaddr.wrapping_add(2);
                            }
                            state.r[dst_reg] = val as i16 as i32 as u32;
                            pc = pc.wrapping_add(2);
                            total_added += 1;
                            pending_cycles += 1;
                            continue;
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
                            on_store_dirty(span);
                        }
                        if res.yielded || bus.should_yield() {
                            yielded = true;
                        }
                        break 'chain;
                    }
                    OpKind::MovLLoad | OpKind::MovLLoadPost | OpKind::MovLLoadDisp => {
                        let vaddr = match op.kind {
                            OpKind::MovLLoadDisp => {
                                state.r[m].wrapping_add(((op.imm as u16 as u32) & 0xF) << 2)
                            }
                            _ => state.r[m],
                        };
                        if (vaddr & 3) == 0 && vaddr < 0x4000_0000 {
                            let val = if cache_en && vaddr < 0x2000_0000 {
                                state.cache.read32(vaddr, bus)
                            } else {
                                bus.read32(vaddr & 0x1FFF_FFFF)
                            };
                            if op.kind == OpKind::MovLLoadPost && n != m {
                                state.r[m] = vaddr.wrapping_add(4);
                            }
                            state.r[n] = val;
                            pc = pc.wrapping_add(2);
                            total_added += 1;
                            pending_cycles += 1;
                            continue;
                        }
                        if (vaddr & 3) == 0 && (vaddr >> 29) == 6 {
                            let val = state.cache.data_array_read32(vaddr & 0xFFF);
                            if op.kind == OpKind::MovLLoadPost && n != m {
                                state.r[m] = vaddr.wrapping_add(4);
                            }
                            state.r[n] = val;
                            pc = pc.wrapping_add(2);
                            total_added += 1;
                            pending_cycles += 1;
                            continue;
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
                            on_store_dirty(span);
                        }
                        if res.yielded || bus.should_yield() {
                            yielded = true;
                        }
                        break 'chain;
                    }
                    OpKind::MovLLoadPc => {
                        let vaddr = (pc.wrapping_add(4) & !3)
                            .wrapping_add(((op.imm as u16 as u32) & 0xFF) << 2);
                        if vaddr < 0x4000_0000 {
                            state.r[n] = if cache_en && vaddr < 0x2000_0000 {
                                state.cache.read32(vaddr, bus)
                            } else {
                                bus.read32(vaddr & 0x1FFF_FFFF)
                            };
                            pc = pc.wrapping_add(2);
                            total_added += 1;
                            pending_cycles += 1;
                            continue;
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
                        let vaddr = pc
                            .wrapping_add(4)
                            .wrapping_add(((op.imm as u16 as u32) & 0xFF) << 1);
                        if vaddr < 0x4000_0000 {
                            let w = if cache_en && vaddr < 0x2000_0000 {
                                state.cache.read16(vaddr, bus)
                            } else {
                                bus.read16(vaddr & 0x1FFF_FFFF)
                            };
                            state.r[n] = w as i16 as i32 as u32;
                            pc = pc.wrapping_add(2);
                            total_added += 1;
                            pending_cycles += 1;
                            continue;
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
                    OpKind::MovBStore | OpKind::MovBStoreDisp | OpKind::MovBStorePre => {
                        let (vaddr, val, update_pre) = match op.kind {
                            OpKind::MovBStore => (state.r[n], state.r[m] as u8, false),
                            OpKind::MovBStoreDisp => (
                                state.r[n].wrapping_add((op.imm as u16 as u32) & 0xF),
                                state.r[0] as u8,
                                false,
                            ),
                            _ => {
                                let a = state.r[n].wrapping_sub(1);
                                let v = if n == m { a as u8 } else { state.r[m] as u8 };
                                (a, v, true)
                            }
                        };
                        if vaddr < 0x4000_0000 {
                            let paddr = vaddr & 0x1FFF_FFFF;
                            if cache_en && vaddr < 0x2000_0000 {
                                state.cache.write8(paddr, val, bus);
                            } else {
                                bus.write8(paddr, val);
                            }
                            if update_pre {
                                state.r[n] = vaddr;
                            }
                            pc = pc.wrapping_add(2);
                            total_added += 1;
                            pending_cycles += 1;
                            let p = paddr & PAGE_MASK;
                            let w_lo = (paddr & 0xFFF) as u16;
                            self.invalidate_page_span(p, w_lo, w_lo);
                            on_store_dirty(StoreSpan::single(paddr, 1));
                            if bus.should_yield() {
                                yielded = true;
                                break 'chain;
                            }
                            let self_modified =
                                paddr <= block_code_end && block_code_start <= paddr;
                            if self_modified || state.has_deliverable_interrupt(bus) {
                                break 'chain;
                            }
                            continue;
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
                            on_store_dirty(span);
                        }
                        if state.icache_epoch != self.last_icache_epoch {
                            self.sync_epochs(state);
                        }
                        if res.yielded || bus.should_yield() {
                            yielded = true;
                        }
                        break 'chain;
                    }
                    OpKind::MovWStore | OpKind::MovWStoreDisp | OpKind::MovWStorePre => {
                        let (vaddr, val, update_pre) = match op.kind {
                            OpKind::MovWStore => (state.r[n], state.r[m] as u16, false),
                            OpKind::MovWStoreDisp => (
                                state.r[n].wrapping_add(((op.imm as u16 as u32) & 0xF) << 1),
                                state.r[0] as u16,
                                false,
                            ),
                            _ => {
                                let a = state.r[n].wrapping_sub(2);
                                let v = if n == m { a as u16 } else { state.r[m] as u16 };
                                (a, v, true)
                            }
                        };
                        if (vaddr & 1) == 0 && vaddr < 0x4000_0000 {
                            let paddr = vaddr & 0x1FFF_FFFF;
                            if cache_en && vaddr < 0x2000_0000 {
                                state.cache.write16(paddr, val, bus);
                            } else {
                                bus.write16(paddr, val);
                            }
                            if update_pre {
                                state.r[n] = vaddr;
                            }
                            pc = pc.wrapping_add(2);
                            total_added += 1;
                            pending_cycles += 1;
                            let p = paddr & PAGE_MASK;
                            let w_lo = (paddr & 0xFFF) as u16;
                            let w_hi = w_lo.saturating_add(1).min(4095);
                            self.invalidate_page_span(p, w_lo, w_hi);
                            on_store_dirty(StoreSpan::single(paddr, 2));
                            if bus.should_yield() {
                                yielded = true;
                                break 'chain;
                            }
                            let self_modified = paddr <= block_code_end
                                && block_code_start <= paddr.wrapping_add(1);
                            if self_modified || state.has_deliverable_interrupt(bus) {
                                break 'chain;
                            }
                            continue;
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
                            on_store_dirty(span);
                        }
                        if state.icache_epoch != self.last_icache_epoch {
                            self.sync_epochs(state);
                        }
                        if res.yielded || bus.should_yield() {
                            yielded = true;
                        }
                        break 'chain;
                    }
                    OpKind::MovLStore | OpKind::MovLStoreDisp | OpKind::MovLStorePre => {
                        let (vaddr, update_pre) = match op.kind {
                            OpKind::MovLStore => (state.r[n], false),
                            OpKind::MovLStoreDisp => (
                                state.r[n].wrapping_add(((op.imm as u16 as u32) & 0xF) << 2),
                                false,
                            ),
                            _ => (state.r[n].wrapping_sub(4), true),
                        };
                        if (vaddr & 3) == 0 && vaddr < 0x4000_0000 {
                            let paddr = vaddr & 0x1FFF_FFFF;
                            let val = if update_pre && n == m {
                                vaddr
                            } else {
                                state.r[m]
                            };
                            if cache_en && vaddr < 0x2000_0000 {
                                state.cache.write32(paddr, val, bus);
                            } else {
                                bus.write32(paddr, val);
                            }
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
                            on_store_dirty(StoreSpan::single(paddr, 4));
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
                            on_store_dirty(span);
                        }
                        if state.icache_epoch != self.last_icache_epoch {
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
                        let cyc = if taken {
                            pc = pc
                                .wrapping_add(4)
                                .wrapping_add(((op.imm as i32) << 1) as u32);
                            3
                        } else {
                            pc = pc.wrapping_add(2);
                            1
                        };
                        total_added += cyc;
                        pending_cycles += cyc;
                        if bus.should_yield() {
                            yielded = true;
                            break 'chain;
                        }
                        if total_added >= timer_cap {
                            break 'chain;
                        }
                        let can_chain = match chain_policy {
                            ChainPolicy::All => true,
                            #[cfg(feature = "jit-wasm")]
                            ChainPolicy::SingleBlock => false,
                            #[cfg(feature = "jit-wasm")]
                            ChainPolicy::SelfOnly(target_pc) => pc == target_pc,
                        };
                        if !can_chain {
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
                            || state.sleeping
                            || state.in_delay_slot
                            || op.is_mem_op();
                        if let Some(span) = res.store {
                            self.invalidate_range(span.first_paddr, span.last_paddr);
                            on_store_dirty(span);
                            let self_modified = span.first_paddr <= block_code_end
                                && block_code_start <= span.last_paddr;
                            if self_modified || state.has_deliverable_interrupt(bus) {
                                break_chain = true;
                            }
                        }
                        if state.icache_epoch != self.last_icache_epoch {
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
                let prev_imask = state.sr & crate::sr_bit::IMASK_MASK;

                let bres = execute_op(state, bus, branch_op);
                total_added = total_added.saturating_add(bres.cycles);
                pc = state.pc;
                if let Some(span) = bres.store {
                    self.invalidate_range(span.first_paddr, span.last_paddr);
                    on_store_dirty(span);
                }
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

                    let sr_imask_changed = (state.sr & crate::sr_bit::IMASK_MASK) != prev_imask;
                    let mut break_chain = dres.broke_block
                        || state.sleeping
                        || state.in_delay_slot
                        || sr_imask_changed
                        || branch_op.kind == OpKind::Rte
                        || delay_op.is_mem_op();
                    if let Some(span) = dres.store {
                        self.invalidate_range(span.first_paddr, span.last_paddr);
                        on_store_dirty(span);
                        if state.has_deliverable_interrupt(bus) {
                            break_chain = true;
                        }
                    }
                    if state.icache_epoch != self.last_icache_epoch {
                        self.sync_epochs(state);
                        break_chain = true;
                    }
                    if dres.yielded || bus.should_yield() {
                        yielded = true;
                        break 'chain;
                    }
                    let can_chain = match chain_policy {
                        ChainPolicy::All => true,
                        #[cfg(feature = "jit-wasm")]
                        ChainPolicy::SingleBlock => false,
                        #[cfg(feature = "jit-wasm")]
                        ChainPolicy::SelfOnly(target_pc) => pc == target_pc,
                    };
                    if break_chain
                        || !can_chain
                        || total_added >= timer_cap
                        || !is_external_fetch_pc(pc)
                    {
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

            // Straight-line block reached end (page boundary or MAX_BLOCK_OPS): chain if hit.
            if bus.should_yield() {
                yielded = true;
                break 'chain;
            }
            let can_chain = match chain_policy {
                ChainPolicy::All => true,
                #[cfg(feature = "jit-wasm")]
                ChainPolicy::SingleBlock => false,
                #[cfg(feature = "jit-wasm")]
                ChainPolicy::SelfOnly(target_pc) => pc == target_pc,
            };
            if state.in_delay_slot
                || !can_chain
                || total_added >= timer_cap
                || !is_external_fetch_pc(pc)
            {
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

    /// Invalidates decoded blocks overlapping the 64-byte sub-page containing `phys_addr`.
    ///
    /// Checks the per-4 KiB-page `code_lines_mask: u64` bitmask in O(1) so writes to
    /// data sub-pages on a mixed code+data page incur zero false evictions.
    #[inline]
    pub fn invalidate_subpage(&mut self, phys_addr: u32) {
        if self.decoded_total == 0 {
            return;
        }
        let lo = normalize_phys_subpage(phys_addr);
        let lo_off = (lo & 0xFFF) as u16;
        self.invalidate_page_span(lo & PAGE_MASK, lo_off, lo_off | 63);
    }

    /// Invalidates decoded blocks overlapping inclusive physical byte range `[min, max]`.
    #[inline]
    pub fn invalidate_range(&mut self, min: u32, max: u32) {
        if self.decoded_total == 0 {
            return;
        }
        let (min, max) = normalize_phys_range(min, max);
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
                    self.smc_invalidations = self.smc_invalidations.wrapping_add(1);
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
}

impl BlockExecutor for DecodedBlockCache {
    fn execute_block<B: Sh2Bus>(
        &mut self,
        state: &mut Sh2State,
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
                    let skip = match state.cycles_until_timer_irq() {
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

            // 2. Sync any `CCR.CP` or address-array epoch invalidations.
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
            if let Some((cyc, span)) = state.check_pending_interrupt(bus) {
                elapsed = elapsed.saturating_add(cyc);
                if let Some(s) = span {
                    self.invalidate_range(s.first_paddr, s.last_paddr);
                }
                if bus.should_yield() {
                    break;
                }
                continue;
            }

            // 5. Resolve fetch PC; on misalignment or invalid area, step_one raises CPU Address Error.
            let start_pc = state.pc;
            let Some(start_paddr) = translate_fetch_pc(start_pc) else {
                let res = state.step_one(bus);
                elapsed = elapsed.saturating_add(res.cycles);
                if let Some(span) = res.store {
                    self.invalidate_range(span.first_paddr, span.last_paddr);
                }
                if res.yielded || bus.should_yield() {
                    break;
                }
                continue;
            };

            // 6. Lookup/decode and execute cached block (chaining for external code).
            let idx = self.lookup_or_decode(bus, &state.cache, start_pc, start_paddr);
            let (added, yielded) = if is_external_fetch_pc(start_pc) {
                self.run_chained_with_hook(
                    state,
                    bus,
                    idx,
                    max_cycles - elapsed,
                    ChainPolicy::All,
                    |_| {},
                )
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
        let target = normalize_phys_addr(phys_addr) & PAGE_MASK;
        let mask = PAGE_GEN_BUCKETS - 1;
        let mut idx = Self::page_bucket(target);
        loop {
            let base = self.page_table[idx].page_base;
            if base == target {
                let count = self.page_table[idx].decoded_count;
                self.smc_invalidations = self.smc_invalidations.wrapping_add(1);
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
    fn invalidate_subpage(&mut self, phys_addr: u32) {
        DecodedBlockCache::invalidate_subpage(self, phys_addr);
    }

    #[inline]
    fn invalidate_range(&mut self, min: u32, max: u32) {
        DecodedBlockCache::invalidate_range(self, min, max);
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
