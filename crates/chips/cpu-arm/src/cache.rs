// SPDX-License-Identifier: MIT
//! Static-dispatch [`BlockExecutor`] trait and [`DecodedBlockCache`] basic-block cache.
//!
//! Pre-decodes hot ARM (32-bit) and Thumb (16-bit) basic blocks once into compact
//! 12-byte [`DecodedOp`] arrays so repeated execution skips bitfield decoding
//! completely with zero heap allocations and zero dynamic dispatch in hot loops.
//!
//! Supports O(1) 4 KiB page invalidation via [`BlockExecutor::invalidate_page`]
//! (wired to Fastmem dirty-page write-watch bits AND automatic CPU store tracking)
//! and O(1) full cache invalidation via [`BlockExecutor::invalidate_all`] (wired
//! to CP15 cache maintenance operations and SaveState restores).

#[cfg(feature = "alloc")]
use alloc::boxed::Box;
#[cfg(feature = "alloc")]
use alloc::vec;

use crate::ir::{decode_arm, decode_thumb, execute_op, DecodedOp};
use crate::{ArmArch, BusArm, CpuCore};

/// Maximum number of pre-decoded micro-ops stored in a single cached basic block.
pub const MAX_BLOCK_OPS: usize = 32;

/// Page shift matching 4 KiB Fastmem pages (`4096` bytes).
pub const PAGE_SHIFT: u32 = 12;

/// Page address mask (`!0xFFF`).
pub const PAGE_MASK: u32 = !((1u32 << PAGE_SHIFT) - 1);

#[cfg(feature = "alloc")]
const CACHE_SLOTS: usize = 2048;
#[cfg(not(feature = "alloc"))]
const CACHE_SLOTS: usize = 32;

#[cfg(feature = "alloc")]
const PAGE_GEN_BUCKETS: usize = 4096;
#[cfg(not(feature = "alloc"))]
const PAGE_GEN_BUCKETS: usize = 64;

/// Static-dispatch basic-block execution backend for [`crate::CpuArm`].
///
/// Stage 1 uses [`DecodedBlockCache`] (pre-decoded IR superblock interpreter);
/// future Stage 2 dynamic WASM-JIT backends can plug into this trait with zero
/// changes to CPU state, bus, or system crates.
pub trait BlockExecutor: Default {
    /// Execute basic blocks until at least `max_cycles` have elapsed (or `0` if
    /// `max_cycles == 0`), or until [`BusArm::should_yield`] returns `true`,
    /// returning exact elapsed CPU cycles.
    fn execute_block<A: ArmArch, B: BusArm>(
        &mut self,
        core: &mut CpuCore<A>,
        bus: &mut B,
        max_cycles: u32,
    ) -> u32;

    /// Invalidate any cached blocks intersecting the 4 KiB page containing `page_addr`.
    fn invalidate_page(&mut self, page_addr: u32);

    /// Invalidate all cached blocks (e.g., on CP15 I-cache flush or SaveState load).
    fn invalidate_all(&mut self);
}

/// Zero-size pure single-step interpreter implementing [`BlockExecutor`].
///
/// Useful for parity testing and memory-constrained targets.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct InterpreterExecutor;

impl BlockExecutor for InterpreterExecutor {
    fn execute_block<A: ArmArch, B: BusArm>(
        &mut self,
        core: &mut CpuCore<A>,
        bus: &mut B,
        max_cycles: u32,
    ) -> u32 {
        let mut elapsed = 0u32;
        while elapsed < max_cycles {
            if core.halted {
                if core.irq_line || core.fiq_line {
                    core.halted = false;
                } else {
                    let rem = max_cycles - elapsed;
                    bus.idle_cycles(rem);
                    core.cycles = core.cycles.wrapping_add(u64::from(rem));
                    return max_cycles;
                }
            }
            elapsed = elapsed.saturating_add(core.step_one(bus).cycles);
            if bus.should_yield() {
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

/// One pre-decoded basic block residing within a single 4 KiB memory page.
#[derive(Clone, Debug)]
pub struct DecodedBlock {
    /// Block start PC (`addr | (thumb as u32)` tag key).
    tag: u32,
    /// 4 KiB page address (`start_pc & PAGE_MASK`).
    page_addr: u32,
    /// Global cache epoch captured at decode time.
    global_epoch: u32,
    /// Page generation counter captured at decode time.
    page_gen: u32,
    /// Number of valid pre-decoded instructions in `ops` (`1..=MAX_BLOCK_OPS`).
    len: u8,
    /// Whether this slot holds a valid decoded block.
    valid: bool,
    /// Contiguous pre-decoded micro-op array.
    ops: [DecodedOp; MAX_BLOCK_OPS],
}

impl DecodedBlock {
    #[inline]
    const fn empty() -> Self {
        Self {
            tag: 0,
            page_addr: 0,
            global_epoch: 0,
            page_gen: 0,
            len: 0,
            valid: false,
            ops: [DecodedOp::empty(); MAX_BLOCK_OPS],
        }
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

/// Direct-mapped pre-decoded IR basic-block cache.
///
/// Allocates fixed-size storage once at construction (`2048` blocks + `4096`
/// page-generation buckets under `alloc`; compact inline storage under pure
/// `no_std` without `alloc`). Zero allocations occur during execution.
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
    last_cp15_epoch: u32,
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
            last_cp15_epoch: 0,
            hits: 0,
            misses: 0,
        }
    }

    /// Total block-cache hits observed.
    #[inline]
    pub const fn hits(&self) -> u64 {
        self.hits
    }

    /// Total block-cache misses (decodes) observed.
    #[inline]
    pub const fn misses(&self) -> u64 {
        self.misses
    }

    /// Current global invalidation epoch.
    #[inline]
    pub const fn global_epoch(&self) -> u32 {
        self.global_epoch
    }

    /// Hash a `(pc, thumb)` block start key to a direct-mapped slot index.
    #[inline(always)]
    const fn slot_index(tag: u32) -> usize {
        // Mix bits with golden ratio constant to prevent aliasing across mirrored regions.
        ((tag.wrapping_mul(0x9E37_79B9)) >> 16) as usize & (CACHE_SLOTS - 1)
    }

    /// Hash a 4 KiB page address to a page-generation bucket index.
    #[inline(always)]
    const fn page_bucket(addr: u32) -> usize {
        (((addr >> PAGE_SHIFT).wrapping_mul(0x9E37_79B9)) >> 16) as usize & (PAGE_GEN_BUCKETS - 1)
    }

    /// Decode a fresh basic block starting at `(start_pc, thumb)` into `slot`.
    fn decode_into_slot<A: ArmArch, B: BusArm>(
        bus: &B,
        slot: &mut DecodedBlock,
        start_pc: u32,
        thumb: bool,
        tag: u32,
        global_epoch: u32,
        page_gen: u32,
    ) {
        let step: u32 = if thumb { 2 } else { 4 };
        let page_addr = start_pc & PAGE_MASK;
        let page_end = page_addr.wrapping_add(1u32 << PAGE_SHIFT);

        let mut pc = start_pc;
        let mut count = 0usize;

        while count < MAX_BLOCK_OPS {
            let op = if thumb {
                decode_thumb::<A>(bus.peek16(pc))
            } else {
                decode_arm::<A>(bus.peek32(pc))
            };
            slot.ops[count] = op;
            count += 1;

            let ends = op.ends_block();
            let next_pc = pc.wrapping_add(step);
            // Stop at block terminator or 4 KiB page boundary (including wrap at 0xFFFF_FFFF).
            if ends || (next_pc & PAGE_MASK) != page_addr || next_pc == page_end {
                break;
            }
            pc = next_pc;
        }

        slot.tag = tag;
        slot.page_addr = page_addr;
        slot.global_epoch = global_epoch;
        slot.page_gen = page_gen;
        slot.len = count as u8;
        slot.valid = true;
    }
}

impl BlockExecutor for DecodedBlockCache {
    fn execute_block<A: ArmArch, B: BusArm>(
        &mut self,
        core: &mut CpuCore<A>,
        bus: &mut B,
        max_cycles: u32,
    ) -> u32 {
        if max_cycles == 0 {
            return 0;
        }

        let mut elapsed = 0u32;

        'outer: while elapsed < max_cycles {
            // 1. Handle WFI / HLE Halt state with O(1) idle-cycle skipping.
            if core.halted {
                if core.irq_line || core.fiq_line {
                    core.halted = false;
                } else {
                    let rem = max_cycles - elapsed;
                    bus.idle_cycles(rem);
                    core.cycles = core.cycles.wrapping_add(u64::from(rem));
                    return max_cycles;
                }
            }

            // 2. Service pending unmasked FIQ / IRQ before fetching next block.
            if let Some(exc_cyc) = core.check_pending_interrupts(bus) {
                elapsed = elapsed.saturating_add(exc_cyc);
                if bus.should_yield() {
                    break;
                }
                continue;
            }

            // 3. Honor any CP15 I-cache invalidation triggered since the last block.
            if core.cp15_cache_epoch != self.last_cp15_epoch {
                self.last_cp15_epoch = core.cp15_cache_epoch;
                self.invalidate_all();
            }

            // 4. Direct-mapped lookup (or decode on miss).
            let thumb = core.thumb();
            let start_pc = core.regs[15] & if thumb { !1 } else { !3 };
            let tag = start_pc | u32::from(thumb);
            let idx = Self::slot_index(tag);
            let pbucket = Self::page_bucket(start_pc);
            let pgen = self.page_gens[pbucket];
            let gepoch = self.global_epoch;

            let hit = {
                let slot = &self.entries[idx];
                slot.valid
                    && slot.tag == tag
                    && slot.global_epoch == gepoch
                    && slot.page_gen == pgen
            };

            if hit {
                self.hits = self.hits.wrapping_add(1);
            } else {
                self.misses = self.misses.wrapping_add(1);
                Self::decode_into_slot::<A, B>(
                    bus,
                    &mut self.entries[idx],
                    start_pc,
                    thumb,
                    tag,
                    gepoch,
                    pgen,
                );
            }

            // Copy block metadata & op count so we can invalidate pages cleanly on stores
            // while executing pre-decoded micro-ops straight from `self.entries[idx]`.
            let block_len = usize::from(self.entries[idx].len);
            let block_page = self.entries[idx].page_addr;

            for op_idx in 0..block_len {
                if elapsed >= max_cycles {
                    break;
                }
                let op = self.entries[idx].ops[op_idx];
                let fetch_pc = core.regs[15] & if thumb { !1 } else { !3 };
                let fetch_cyc = bus.fetch_cycles(fetch_pc, thumb);
                let res = execute_op(core, bus, op, fetch_cyc);
                elapsed = elapsed.saturating_add(res.cycles);

                // Automatically maintain SMC coherence for all CPU store instructions.
                let mut break_block = op.ends_block() || core.halted;
                if let Some(span) = res.store {
                    let p0 = span.first_addr & PAGE_MASK;
                    let p1 = span.last_addr & PAGE_MASK;
                    self.invalidate_page(p0);
                    if p1 != p0 {
                        self.invalidate_page(p1);
                    }
                    if p0 == block_page || p1 == block_page {
                        break_block = true;
                    }
                }

                if core.cp15_cache_epoch != self.last_cp15_epoch {
                    self.last_cp15_epoch = core.cp15_cache_epoch;
                    self.invalidate_all();
                    break_block = true;
                }

                if bus.should_yield() {
                    break 'outer;
                }

                if break_block {
                    break;
                }
            }
        }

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
