// SPDX-License-Identifier: MIT
//! Static-dispatch [`BlockExecutor`] trait, exact [`InterpreterExecutor`], and
//! Stage 1 [`DecodedBlockCache`] with O(1) 4 KiB physical page dirty-generation
//! SMC invalidation and HLT/idle-loop spin fusion.

#[cfg(feature = "alloc")]
use alloc::boxed::Box;
#[cfg(feature = "alloc")]
use alloc::vec;

use crate::bus::X86Bus;
use crate::decode::decode_insn;
use crate::ir::{BlockKey, DecodedBlock, MAX_BLOCK_OPS, PAGE_MASK, PAGE_SHIFT};
use crate::mmu::X86Fault;
use crate::state::{seg, X86State};

#[cfg(feature = "alloc")]
const CACHE_SLOTS: usize = 2048;
#[cfg(not(feature = "alloc"))]
const CACHE_SLOTS: usize = 32;

#[cfg(feature = "alloc")]
const PAGE_GEN_BUCKETS: usize = 4096;
#[cfg(not(feature = "alloc"))]
const PAGE_GEN_BUCKETS: usize = 64;

/// Static-dispatch basic-block execution backend for [`crate::CpuX86`].
///
/// Implemented by:
/// - [`InterpreterExecutor`] — exact single-instruction reference executor
/// - [`DecodedBlockCache`] — Stage 1 pre-decoded IR superblock cache
/// - Wave 2 `crates/core/jit-wasm` dynamic WASM-JIT backend
pub trait BlockExecutor: Default {
    /// Execute instructions/blocks until at least `max_cycles` have elapsed
    /// (or `0` if `max_cycles == 0`), or until [`X86Bus::should_yield`] requests exit.
    fn execute_block<B: X86Bus>(
        &mut self,
        state: &mut X86State,
        bus: &mut B,
        max_cycles: u32,
    ) -> u32;

    /// Invalidate cached blocks residing on the 4 KiB physical page containing `phys_addr`.
    fn invalidate_page(&mut self, phys_addr: u32);

    /// Invalidate all cached blocks (e.g., on SaveState restore or DMA burst).
    fn invalidate_all(&mut self);
}

/// Zero-size exact single-instruction reference executor implementing [`BlockExecutor`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct InterpreterExecutor;

impl BlockExecutor for InterpreterExecutor {
    fn execute_block<B: X86Bus>(
        &mut self,
        state: &mut X86State,
        bus: &mut B,
        max_cycles: u32,
    ) -> u32 {
        let mut elapsed = 0u32;
        while elapsed < max_cycles {
            if state.shutdown {
                let rem = max_cycles - elapsed;
                state.cycles = state.cycles.wrapping_add(u64::from(rem));
                elapsed = elapsed.saturating_add(rem);
                break;
            }
            if state.halted {
                if let Some(c) = state.check_pending_interrupt(bus) {
                    elapsed = elapsed.saturating_add(c);
                    if bus.should_yield() {
                        break;
                    }
                    continue;
                }
                let rem = max_cycles - elapsed;
                bus.idle_cycles(rem);
                state.cycles = state.cycles.wrapping_add(u64::from(rem));
                elapsed = elapsed.saturating_add(rem);
                break;
            }
            let rem = max_cycles.saturating_sub(elapsed).max(1);
            let res = state.step_one_budgeted(bus, rem);
            elapsed = elapsed.saturating_add(res.cycles);
            if bus.should_yield() {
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

/// Decode a single-page basic block starting at `(start_eip, start_phys)` into `slot`.
///
/// Guarantees every decoded instruction's bytes reside strictly within `phys_page`
/// and within `CS.limit`, so execution never crosses a page boundary or segment limit.
fn decode_block_into<B: X86Bus>(
    state: &X86State,
    bus: &B,
    slot: &mut DecodedBlock,
    key: BlockKey,
    start_eip: u32,
    global_epoch: u32,
    page_gen: u32,
) {
    let phys_page = key.phys_pc & PAGE_MASK;
    let page_end_off = 4096u32 - (key.phys_pc & 0xFFF);
    let default_32 = state.cs_is_32();
    let model = state.model;
    let cs_limit = if (!state.is_pm() && model.is_real_mode_only()) || state.is_v86() {
        0xFFFF
    } else {
        state.segs[seg::CS].limit
    };

    let mut cur_eip = start_eip;
    let mut cur_delta = 0u32;
    let mut count = 0usize;
    let mut all_jit = true;

    while count < MAX_BLOCK_OPS {
        // Compute remaining contiguous bytes in this 4 KiB physical page.
        let page_rem = page_end_off.saturating_sub(cur_delta);
        if page_rem == 0 {
            break;
        }
        // Check segment limit headroom.
        if cur_eip > cs_limit {
            break;
        }
        let seg_rem = cs_limit.saturating_sub(cur_eip).saturating_add(1);
        let max_bytes = page_rem.min(seg_rem);

        let insn_phys_base = key.phys_pc.wrapping_add(cur_delta);
        let decoded = decode_insn(model, default_32, cur_eip, |off| {
            let rel = if default_32 {
                off.wrapping_sub(cur_eip)
            } else {
                off.wrapping_sub(cur_eip) & 0xFFFF
            };
            if rel >= max_bytes {
                // Straddles 4 KiB page or segment limit -> abort decoding this instruction.
                return Err(X86Fault::GeneralProtection(0));
            }
            Ok(bus.peek8(insn_phys_base.wrapping_add(rel)))
        });

        let Ok(insn) = decoded else {
            break;
        };

        slot.insns[count] = insn;
        count += 1;
        if !insn.is_jit_supported() {
            all_jit = false;
        }

        cur_delta = cur_delta.wrapping_add(u32::from(insn.len));
        cur_eip = if default_32 {
            cur_eip.wrapping_add(u32::from(insn.len))
        } else {
            cur_eip.wrapping_add(u32::from(insn.len)) & 0xFFFF
        };

        if insn.is_terminator() {
            break;
        }
    }

    let is_idle_loop = count == 1 && slot.insns[0].is_self_spin_jmp();

    slot.key = key;
    slot.phys_page = phys_page;
    slot.global_epoch = global_epoch;
    slot.page_gen = page_gen;
    slot.len = count as u8;
    slot.is_idle_loop = is_idle_loop;
    slot.all_jit_supported = all_jit && count > 0;
    slot.valid = count > 0;
}

/// Stage 1 direct-mapped pre-decoded x86 IR superblock cache.
///
/// Allocates fixed storage once at construction (`2048` blocks + `4096` physical
/// page-generation buckets under `alloc`), executing with zero heap allocations
/// and zero dynamic dispatch in hot loops while maintaining 100% bit-exact parity
/// with [`InterpreterExecutor`] across real mode, V30, 286 PM, 386 PM + paging,
/// and self-modifying code (SMC).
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

    #[cfg(feature = "alloc")]
    page_block_counts: Box<[u16]>,
    #[cfg(not(feature = "alloc"))]
    page_block_counts: [u16; PAGE_GEN_BUCKETS],

    live_blocks: u32,
    global_epoch: u32,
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

            #[cfg(feature = "alloc")]
            page_block_counts: vec![0u16; PAGE_GEN_BUCKETS].into_boxed_slice(),
            #[cfg(not(feature = "alloc"))]
            page_block_counts: [0u16; PAGE_GEN_BUCKETS],

            live_blocks: 0,
            global_epoch: 1,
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
    const fn slot_index(key: BlockKey) -> usize {
        let h = key.phys_pc.wrapping_mul(0x9E37_79B9) ^ key.mode_key.wrapping_mul(0x85EB_CA6B);
        ((h >> 16) ^ h) as usize & (CACHE_SLOTS - 1)
    }

    #[inline(always)]
    const fn page_bucket(phys_addr: u32) -> usize {
        (((phys_addr >> PAGE_SHIFT).wrapping_mul(0x9E37_79B9)) >> 16) as usize
            & (PAGE_GEN_BUCKETS - 1)
    }

    /// Look up or decode the basic block for `(key, start_eip)` and return its slot index.
    pub fn lookup_or_decode<B: X86Bus>(
        &mut self,
        state: &X86State,
        bus: &B,
        key: BlockKey,
        start_eip: u32,
    ) -> usize {
        let idx = Self::slot_index(key);
        let pbucket = Self::page_bucket(key.phys_pc);
        let pgen = self.page_gens[pbucket];
        let gepoch = self.global_epoch;

        let hit = {
            let slot = &self.entries[idx];
            slot.valid && slot.key == key && slot.global_epoch == gepoch && slot.page_gen == pgen
        };

        if hit {
            self.hits = self.hits.wrapping_add(1);
        } else {
            self.misses = self.misses.wrapping_add(1);
            // If evicting an existing live block from this slot, decrement its bucket count.
            {
                let old = &self.entries[idx];
                if old.valid && old.global_epoch == gepoch {
                    let old_bucket = Self::page_bucket(old.phys_page);
                    if old.page_gen == self.page_gens[old_bucket] {
                        self.page_block_counts[old_bucket] =
                            self.page_block_counts[old_bucket].saturating_sub(1);
                        self.live_blocks = self.live_blocks.saturating_sub(1);
                    }
                }
            }
            decode_block_into(
                state,
                bus,
                &mut self.entries[idx],
                key,
                start_eip,
                gepoch,
                pgen,
            );
            if self.entries[idx].valid {
                self.page_block_counts[pbucket] = self.page_block_counts[pbucket].saturating_add(1);
                self.live_blocks = self.live_blocks.saturating_add(1);
            }
        }
        idx
    }

    /// Inspect a cached block slot (used by [`crate::jit_lower`] and telemetry).
    #[inline]
    pub fn block_at(&self, slot_idx: usize) -> &DecodedBlock {
        &self.entries[slot_idx]
    }

    /// Apply SMC dirty-page invalidations recorded by `state` during the last instruction
    /// (or externally via `mark_smc_*`) and clear them.
    /// Returns `true` if `block_phys_page` itself was modified (forcing immediate block exit).
    #[inline]
    fn process_dirty_pages(&mut self, state: &mut X86State, block_phys_page: u32) -> bool {
        if state.dirty_overflow {
            self.invalidate_all();
            state.clear_dirty_pages();
            return true;
        }
        let count = usize::from(state.dirty_page_count);
        if count == 0 {
            return false;
        }
        let mut self_mod = false;
        for i in 0..count {
            let p = state.dirty_pages[i];
            self.invalidate_page(p);
            if p == block_phys_page {
                self_mod = true;
            }
        }
        state.clear_dirty_pages();
        self_mod
    }
}

impl BlockExecutor for DecodedBlockCache {
    fn execute_block<B: X86Bus>(
        &mut self,
        state: &mut X86State,
        bus: &mut B,
        max_cycles: u32,
    ) -> u32 {
        if state.has_dirty_pages() {
            let _ = self.process_dirty_pages(state, u32::MAX);
        }
        if max_cycles == 0 {
            return 0;
        }

        let mut elapsed = 0u32;

        while elapsed < max_cycles {
            if state.shutdown {
                let rem = max_cycles - elapsed;
                state.cycles = state.cycles.wrapping_add(u64::from(rem));
                elapsed = elapsed.saturating_add(rem);
                break;
            }

            // 1. O(1) HLT idle-cycle fusion (matching InterpreterExecutor exactly).
            if state.halted {
                if let Some(c) = state.check_pending_interrupt(bus) {
                    let _ = self.process_dirty_pages(state, u32::MAX);
                    elapsed = elapsed.saturating_add(c);
                    if bus.should_yield() {
                        break;
                    }
                    continue;
                }
                let rem = max_cycles - elapsed;
                bus.idle_cycles(rem);
                state.cycles = state.cycles.wrapping_add(u64::from(rem));
                elapsed = elapsed.saturating_add(rem);
                break;
            }

            // 2. Check pending interrupts/traps before entering a block.
            if let Some(c) = state.check_pending_interrupt(bus) {
                let _ = self.process_dirty_pages(state, u32::MAX);
                elapsed = elapsed.saturating_add(c);
                if bus.should_yield() {
                    break;
                }
                continue;
            }

            // 3. Resolve code physical address (sets PDE/PTE A-bits identically to step_one!).
            let start_eip = state.effective_eip();
            let lin = match state.check_seg_linear(seg::CS, start_eip, 1, false, true) {
                Ok(l) => l,
                Err(_) => {
                    let res = state.step_one(bus);
                    let _ = self.process_dirty_pages(state, u32::MAX);
                    elapsed = elapsed.saturating_add(res.cycles);
                    if bus.should_yield() {
                        break;
                    }
                    continue;
                }
            };
            let phys_pc = match state.translate_linear(bus, lin, false, state.cpl == 3) {
                Ok(p) => p,
                Err(_) => {
                    let res = state.step_one(bus);
                    let _ = self.process_dirty_pages(state, u32::MAX);
                    elapsed = elapsed.saturating_add(res.cycles);
                    if bus.should_yield() {
                        break;
                    }
                    continue;
                }
            };

            let key = BlockKey::new(phys_pc, state.mode_key(bus.a20_enabled()));
            let idx = self.lookup_or_decode(state, bus, key, start_eip);
            let block_len = usize::from(self.entries[idx].len);

            // Instruction straddles 4 KiB physical page or CS.limit -> exact single-step fallback!
            if block_len == 0 {
                let rem = max_cycles.saturating_sub(elapsed).max(1);
                let res = state.step_one_budgeted(bus, rem);
                let _ = self.process_dirty_pages(state, u32::MAX);
                elapsed = elapsed.saturating_add(res.cycles);
                if bus.should_yield() {
                    break;
                }
                continue;
            }

            let block_page = self.entries[idx].phys_page;

            // 4. O(1) tight self-spin jump (`JMP $`) idle fusion!
            // Only fuse when TF=0 and inhibit_irq=0 so exact single-step/interrupt parity holds.
            if self.entries[idx].is_idle_loop
                && state.inhibit_irq == 0
                && !state.trap_pending
                && (state.eflags & crate::state::eflags::TF) == 0
            {
                // Execute one iteration normally to honor any fault/RF clear, then fast-skip remaining multiples.
                let insn = self.entries[idx].insns[0];
                let res = state.exec_decoded(bus, insn);
                elapsed = elapsed.saturating_add(res.cycles);
                if bus.should_yield() {
                    break;
                }
                if elapsed < max_cycles && state.effective_eip() == start_eip && !state.halted {
                    if let Some(c) = state.check_pending_interrupt(bus) {
                        elapsed = elapsed.saturating_add(c);
                        if bus.should_yield() {
                            break;
                        }
                        continue;
                    }
                    let iter_c = res.cycles.max(1);
                    let rem = max_cycles - elapsed;
                    let iters = rem.div_ceil(iter_c);
                    let skip = iters.saturating_mul(iter_c);
                    bus.idle_cycles(skip);
                    state.cycles = state.cycles.wrapping_add(u64::from(skip));
                    elapsed = elapsed.saturating_add(skip);
                    break;
                }
                continue;
            }

            // 5. Execute pre-decoded instructions in this single-page basic block.
            for op_i in 0..block_len {
                if elapsed >= max_cycles {
                    break;
                }
                if op_i > 0 {
                    if let Some(c) = state.check_pending_interrupt(bus) {
                        let _ = self.process_dirty_pages(state, u32::MAX);
                        elapsed = elapsed.saturating_add(c);
                        if bus.should_yield() {
                            return elapsed;
                        }
                        break;
                    }
                }

                let insn = self.entries[idx].insns[op_i];
                let rem = max_cycles.saturating_sub(elapsed).max(1);
                let res = state.exec_decoded_budgeted(bus, insn, rem);
                elapsed = elapsed.saturating_add(res.cycles);

                let self_mod = self.process_dirty_pages(state, block_page);

                if bus.should_yield() {
                    return elapsed;
                }
                if res.broke_block || self_mod {
                    break;
                }
            }
        }

        elapsed
    }

    #[inline]
    fn invalidate_page(&mut self, phys_addr: u32) {
        if self.live_blocks == 0 {
            return;
        }
        let bucket = Self::page_bucket(phys_addr);
        let cnt = self.page_block_counts[bucket];
        if cnt == 0 {
            return;
        }
        self.page_block_counts[bucket] = 0;
        self.live_blocks = self.live_blocks.saturating_sub(u32::from(cnt));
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
        if self.live_blocks > 0 {
            self.page_block_counts.fill(0);
            self.live_blocks = 0;
        }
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
