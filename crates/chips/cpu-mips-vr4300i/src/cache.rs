// SPDX-License-Identifier: MIT
//! Static-dispatch [`BlockExecutor`] trait, [`InterpreterExecutor`], and Stage 1
//! [`DecodedBlockCache`] for NEC VR4300i.
//!
//! Pre-decodes MIPS III basic blocks once into compact 16-byte [`DecodedOp`]
//! arrays with pre-resolved branch + delay-slot pairs, O(1) 4 KiB physical-page
//! SMC invalidation, automatic TLB/ASID and `CACHE` I-cache epoch invalidation,
//! and O(1) idle-loop fast-exit.

#[cfg(feature = "alloc")]
use alloc::boxed::Box;
#[cfg(feature = "alloc")]
use alloc::vec;

use crate::cop0::{AccessType, Cop0State};
use crate::ir::{DecodedOp, OpKind};
use crate::mips::{decode_vr4300, execute_op, sext32};
use crate::{BusVr4300, Vr4300State};

/// Maximum number of pre-decoded micro-ops stored in one cached basic block.
pub const MAX_BLOCK_OPS: usize = 64;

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

/// Static-dispatch basic-block execution backend for [`crate::CpuVr4300`].
///
/// Implemented by:
/// - [`InterpreterExecutor`] — exact single-instruction reference executor
/// - [`DecodedBlockCache`] — Stage 1 pre-decoded IR superblock interpreter
/// - `Vr4300WasmJitBackend` (`jit-wasm` / `wasm-jit` feature) — Stage 2A `wasmulator-jit-wasm`
/// - `Vr4300NativeJitBackend` (`native-jit` feature) — Stage 2B `wasmulator-jit-native` (Cranelift)
pub trait BlockExecutor: Default {
    /// Execute instructions/blocks until at least `max_cycles` have elapsed
    /// (or `0` if `max_cycles == 0`), or until [`BusVr4300::should_yield`] requests early exit.
    fn execute_block<B: BusVr4300>(
        &mut self,
        state: &mut Vr4300State,
        bus: &mut B,
        max_cycles: u32,
    ) -> u32;

    /// Invalidate cached blocks residing on the physical 4 KiB page containing `phys_addr`.
    fn invalidate_page(&mut self, phys_addr: u32);

    /// Invalidate all cached blocks (e.g., on `CACHE` I-cache flush, TLB change, or SaveState load).
    fn invalidate_all(&mut self);
}

/// Zero-size exact single-instruction reference executor implementing [`BlockExecutor`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct InterpreterExecutor;

impl BlockExecutor for InterpreterExecutor {
    fn execute_block<B: BusVr4300>(
        &mut self,
        state: &mut Vr4300State,
        bus: &mut B,
        max_cycles: u32,
    ) -> u32 {
        let mut elapsed = 0u32;
        while elapsed < max_cycles {
            if state.halted {
                if state.cop0.interrupt_pending(bus.external_irq_mask()) {
                    state.halted = false;
                } else {
                    let rem = max_cycles - elapsed;
                    let skip = match state.cop0.cycles_until_timer_irq() {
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

/// Detected `COP0 Count` polling spin-wait loop pattern for O(1) cycle-exact fast-skip.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum CountWaitLoop {
    None,
    /// `mfc0 rt, Count; subu rd, rt, start; sltu rc, rd, limit; bne/bnel rc, $0, self; nop`
    SubuSltuBne {
        rt: u8,
        rd: u8,
        rc: u8,
        start_reg: u8,
        limit_reg: u8,
    },
    /// `mfc0 rt, Count; subu rd, target, rt; bgtz/bgtzl rd, self; nop`
    SubuBgtz {
        rt: u8,
        rd: u8,
        target_reg: u8,
    },
    /// `mfc0 rt, Count; subu rd, rt, target; bltz/bltzl rd, self; nop`
    SubuBltz {
        rt: u8,
        rd: u8,
        target_reg: u8,
    },
}

/// One pre-decoded VR4300i basic block residing strictly within a single 4 KiB physical page.
#[derive(Clone, Debug)]
pub struct DecodedBlock {
    /// Block start 64-bit virtual PC (4-byte aligned).
    pub(crate) start_pc: u64,
    /// Block start 32-bit translated physical address (4-byte aligned).
    pub(crate) start_paddr: u32,
    /// Physical 4 KiB page base address (`start_paddr & PAGE_MASK`).
    pub(crate) phys_page: u32,
    /// Global cache epoch captured at decode time.
    pub(crate) global_epoch: u32,
    /// Physical page generation counter captured at decode time.
    pub(crate) page_gen: u32,
    /// Number of valid pre-decoded instructions in `ops` (`1..=MAX_BLOCK_OPS`).
    pub(crate) len: u8,
    /// True if `len >= 2` and `ops[len - 2]` is a branch/jump followed by its delay slot.
    pub(crate) has_branch_pair: bool,
    /// True if block is an unconditional pure self-spin (`b self; nop` or `j self; nop`).
    pub(crate) is_idle_loop: bool,
    /// Detected `COP0 Count` polling spin-wait pattern (`CountWaitLoop::None` for normal blocks).
    pub(crate) count_wait_loop: CountWaitLoop,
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
            count_wait_loop: CountWaitLoop::None,
            all_jit_supported: false,
            valid: false,
            ops: [DecodedOp::empty(); MAX_BLOCK_OPS],
        }
    }

    /// Block start 64-bit virtual PC.
    #[inline]
    pub const fn start_pc(&self) -> u64 {
        self.start_pc
    }

    /// Block start 32-bit translated physical address.
    #[inline]
    pub const fn start_paddr(&self) -> u32 {
        self.start_paddr
    }

    /// Physical 4 KiB page base address.
    #[inline]
    pub const fn phys_page(&self) -> u32 {
        self.phys_page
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

    /// True if the block is a pure unconditional spin loop (`b .; nop` / `j .; nop`).
    #[inline]
    pub const fn is_idle_loop(&self) -> bool {
        self.is_idle_loop
    }

    /// True if the block is a `COP0 Count` polling spin-wait loop accelerated in O(1).
    #[inline]
    pub const fn is_count_wait_loop(&self) -> bool {
        !matches!(self.count_wait_loop, CountWaitLoop::None)
    }

    /// True if every instruction in this block is lowerable by Stage 2A/2B JIT.
    #[inline]
    pub const fn all_jit_supported(&self) -> bool {
        self.all_jit_supported
    }

    /// Slice of pre-decoded micro-ops in this block.
    #[inline]
    pub fn ops(&self) -> &[DecodedOp] {
        &self.ops[..usize::from(self.len)]
    }
}

/// Detect whether `op` at `start_pc` is an unconditional self-branch to `start_pc`
/// with no register side effects (used for O(1) idle-loop fast-exit).
#[inline]
fn is_unconditional_self_branch(op: DecodedOp, start_pc: u64) -> bool {
    let delay_pc = start_pc.wrapping_add(4);
    match op.kind {
        OpKind::J => ((delay_pc & 0xFFFF_FFFF_F000_0000) | u64::from(op.imm)) == start_pc,
        OpKind::Beq | OpKind::Beql => {
            op.a == op.b && delay_pc.wrapping_add(sext32(op.imm)) == start_pc
        }
        OpKind::Blez | OpKind::Blezl | OpKind::Bgez | OpKind::Bgezl => {
            op.a == 0 && delay_pc.wrapping_add(sext32(op.imm)) == start_pc
        }
        _ => false,
    }
}

/// Detect libdragon / MIPS III `COP0 Count` polling spin-wait loops for O(1)
/// bit-exact cycle advancement.
#[inline]
fn detect_count_wait_loop(
    ops: &[DecodedOp],
    has_branch_pair: bool,
    start_pc: u64,
) -> CountWaitLoop {
    if !has_branch_pair {
        return CountWaitLoop::None;
    }
    match ops.len() {
        5 => {
            let op0 = ops[0];
            let op1 = ops[1];
            let op2 = ops[2];
            let op3 = ops[3];
            let op4 = ops[4];
            if op0.kind == OpKind::Mfc0
                && op0.c == crate::cop0::reg::COUNT
                && op0.b != 0
                && op1.kind == OpKind::Subu
                && op1.a == op0.b
                && op1.c != 0
                && op1.b != op0.b
                && op1.b != op1.c
                && op2.kind == OpKind::Sltu
                && op2.a == op1.c
                && op2.c != 0
                && op2.b != op0.b
                && op2.b != op1.c
                && op2.b != op2.c
                && op1.b != op2.c
                && matches!(op3.kind, OpKind::Bne | OpKind::Bnel)
                && ((op3.a == op2.c && op3.b == 0) || (op3.a == 0 && op3.b == op2.c))
                && op4.kind == OpKind::Nop
            {
                let delay_pc = start_pc.wrapping_add(16);
                if delay_pc.wrapping_add(sext32(op3.imm)) == start_pc {
                    return CountWaitLoop::SubuSltuBne {
                        rt: op0.b,
                        rd: op1.c,
                        rc: op2.c,
                        start_reg: op1.b,
                        limit_reg: op2.b,
                    };
                }
            }
            CountWaitLoop::None
        }
        4 => {
            let op0 = ops[0];
            let op1 = ops[1];
            let op2 = ops[2];
            let op3 = ops[3];
            if op0.kind == OpKind::Mfc0
                && op0.c == crate::cop0::reg::COUNT
                && op0.b != 0
                && op1.kind == OpKind::Subu
                && op1.c != 0
                && op3.kind == OpKind::Nop
            {
                let delay_pc = start_pc.wrapping_add(12);
                if delay_pc.wrapping_add(sext32(op2.imm)) == start_pc {
                    if op1.b == op0.b
                        && op1.a != op0.b
                        && op1.a != op1.c
                        && matches!(op2.kind, OpKind::Bgtz | OpKind::Bgtzl)
                        && op2.a == op1.c
                    {
                        return CountWaitLoop::SubuBgtz {
                            rt: op0.b,
                            rd: op1.c,
                            target_reg: op1.a,
                        };
                    }
                    if op1.a == op0.b
                        && op1.b != op0.b
                        && op1.b != op1.c
                        && matches!(op2.kind, OpKind::Bltz | OpKind::Bltzl)
                        && op2.a == op1.c
                    {
                        return CountWaitLoop::SubuBltz {
                            rt: op0.b,
                            rd: op1.c,
                            target_reg: op1.b,
                        };
                    }
                }
            }
            CountWaitLoop::None
        }
        _ => CountWaitLoop::None,
    }
}

/// Decode a standalone basic block starting at `(start_pc, start_paddr)`.
pub fn decode_block_at<B: BusVr4300>(bus: &B, start_pc: u64, start_paddr: u32) -> DecodedBlock {
    let mut block = DecodedBlock::empty();
    decode_block_into(bus, &mut block, start_pc, start_paddr, 0, 0);
    block
}

/// Decode a basic block starting at `(start_pc, start_paddr)` into `slot`.
///
/// Strictly bounds every block to a single 4 KiB page in BOTH virtual and physical
/// space so a single TLB entry covers all instructions in the block.
pub(crate) fn decode_block_into<B: BusVr4300>(
    bus: &B,
    slot: &mut DecodedBlock,
    start_pc: u64,
    start_paddr: u32,
    global_epoch: u32,
    page_gen: u32,
) {
    let vpage = start_pc & !0xFFFu64;
    let phys_page = start_paddr & PAGE_MASK;

    let mut pc = start_pc;
    let mut paddr = start_paddr;
    let mut count = 0usize;
    let mut has_branch_pair = false;
    let mut all_jit = true;

    while count < MAX_BLOCK_OPS {
        let op = decode_vr4300(bus.peek32(paddr));
        slot.ops[count] = op;
        count += 1;
        if !op.is_jit_supported() {
            all_jit = false;
        }

        let next_pc = pc.wrapping_add(4);
        let next_paddr = paddr.wrapping_add(4);
        let next_same_page = (next_pc & !0xFFFu64) == vpage && (next_paddr & PAGE_MASK) == phys_page;

        if op.is_branch() {
            if next_same_page && count < MAX_BLOCK_OPS {
                let delay_op = decode_vr4300(bus.peek32(next_paddr));
                slot.ops[count] = delay_op;
                count += 1;
                if !delay_op.is_jit_supported() || delay_op.is_branch() {
                    all_jit = false;
                }
                has_branch_pair = true;
            }
            break;
        }

        if op.is_terminator() || !next_same_page {
            break;
        }
        pc = next_pc;
        paddr = next_paddr;
    }

    let is_idle_loop = count == 2
        && has_branch_pair
        && is_unconditional_self_branch(slot.ops[0], start_pc)
        && slot.ops[1].kind == OpKind::Nop;
    let count_wait_loop = detect_count_wait_loop(&slot.ops[..count], has_branch_pair, start_pc);

    slot.start_pc = start_pc;
    slot.start_paddr = start_paddr;
    slot.phys_page = phys_page;
    slot.global_epoch = global_epoch;
    slot.page_gen = page_gen;
    slot.len = count as u8;
    slot.has_branch_pair = has_branch_pair;
    slot.is_idle_loop = is_idle_loop;
    slot.count_wait_loop = count_wait_loop;
    slot.all_jit_supported = all_jit;
    slot.valid = true;
}

/// Stage 1 direct-mapped pre-decoded IR basic-block cache for NEC VR4300i.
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
    const fn slot_index(pc: u64) -> usize {
        let folded = (pc as u32) ^ ((pc >> 32) as u32);
        (((folded >> 2).wrapping_mul(0x9E37_79B9)) >> 16) as usize & (CACHE_SLOTS - 1)
    }

    #[inline(always)]
    const fn page_bucket(phys_addr: u32) -> usize {
        (((phys_addr >> PAGE_SHIFT).wrapping_mul(0x9E37_79B9)) >> 16) as usize
            & (PAGE_GEN_BUCKETS - 1)
    }

    /// Synchronize any pending `CACHE` I-cache or TLB/ASID invalidation epoch from `state`.
    #[inline(always)]
    pub(crate) fn sync_epochs(&mut self, state: &Vr4300State) {
        if state.icache_epoch != self.last_icache_epoch
            || state.cop0.tlb_epoch != self.last_tlb_epoch
        {
            self.last_icache_epoch = state.icache_epoch;
            self.last_tlb_epoch = state.cop0.tlb_epoch;
            self.invalidate_all();
        }
    }

    /// Look up or decode the basic block starting at `(start_pc, start_paddr)`.
    #[inline]
    pub(crate) fn lookup_or_decode<B: BusVr4300>(
        &mut self,
        bus: &B,
        start_pc: u64,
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
            decode_block_into(bus, &mut self.entries[idx], start_pc, start_paddr, gepoch, pgen);
        }
        idx
    }

    /// Immutable access to a decoded cache slot previously returned by [`Self::lookup_or_decode`].
    #[cfg(feature = "jit-wasm")]
    #[inline]
    pub(crate) fn slot(&self, idx: usize) -> &DecodedBlock {
        &self.entries[idx]
    }

    /// Execute one already-decoded block slot `idx` with budget `remaining_cycles`,
    /// invoking `on_page_dirty(phys_page)` for every physical 4 KiB page written by stores.
    /// Returns `(added_cycles, yielded)`.
    pub(crate) fn run_decoded_slot_with_hook<B: BusVr4300, F: FnMut(u32)>(
        &mut self,
        idx: usize,
        state: &mut Vr4300State,
        bus: &mut B,
        remaining_cycles: u32,
        mut on_page_dirty: F,
    ) -> (u32, bool) {
        let block_len = usize::from(self.entries[idx].len);
        let block_phys_page = self.entries[idx].phys_page;
        let is_idle_loop = self.entries[idx].is_idle_loop;
        let count_wait_loop = self.entries[idx].count_wait_loop;
        let has_branch_pair = self.entries[idx].has_branch_pair;

        // Compute exact safe cycle cap before COP0 `Count`/`Compare` timer IRQ (`IP7`)
        // can become pending (callers have already checked `check_pending_interrupt`).
        let timer_cap = match state.cop0.cycles_until_timer_irq() {
            Some(d) => remaining_cycles.min(d),
            None => remaining_cycles,
        };

        // Fast-path 1: pure unconditional self-spin loop (`b .; nop` / `j .; nop`).
        if is_idle_loop && timer_cap >= 2 {
            let even_skip = timer_cap & !1;
            if even_skip >= 2 {
                bus.idle_cycles(even_skip);
                state.advance_cycles(even_skip);
                return (even_skip, bus.should_yield());
            }
        }

        // Fast-path 2: O(1) bit-exact `COP0 Count` polling spin-wait loop (`wait_ticks`).
        match count_wait_loop {
            CountWaitLoop::None => {}
            CountWaitLoop::SubuSltuBne {
                rt,
                rd,
                rc,
                start_reg,
                limit_reg,
            } => {
                if timer_cap >= 5 && state.cop0.cop0_usable() {
                    let limit64 = state.read_gpr(limit_reg);
                    if limit64 > 0 && limit64 <= 0x7FFF_FFFF {
                        let limit32 = limit64 as u32;
                        let start32 = state.read_gpr(start_reg) as u32;
                        let c0 = state.cop0.count();
                        let h0 = u64::from(state.cop0.count_half);
                        let diff0 = c0.wrapping_sub(start32);
                        if diff0 < limit32 {
                            let ticks_needed = u64::from(limit32 - diff0);
                            let max_taken_i = (2 * ticks_needed - 1 - h0) / 5;
                            let taken_iters = max_taken_i + 1;
                            let k = taken_iters.min(u64::from(timer_cap / 5));
                            if k >= 1 {
                                let last_i = k - 1;
                                let last_count =
                                    c0.wrapping_add(((5 * last_i + h0) >> 1) as u32);
                                let last_diff = last_count.wrapping_sub(start32);
                                state.write_gpr(rt, sext32(last_count));
                                state.write_gpr(rd, sext32(last_diff));
                                state.write_gpr(rc, 1);
                                let skip = (5 * k) as u32;
                                bus.idle_cycles(skip);
                                state.advance_cycles(skip);
                                return (skip, bus.should_yield());
                            }
                        }
                    }
                }
            }
            CountWaitLoop::SubuBgtz { rt, rd, target_reg } => {
                if timer_cap >= 4 && state.cop0.cop0_usable() {
                    let target32 = state.read_gpr(target_reg) as u32;
                    let c0 = state.cop0.count();
                    let h0 = u64::from(state.cop0.count_half);
                    let diff0 = target32.wrapping_sub(c0) as i32;
                    if diff0 > 0 {
                        let ticks_needed = diff0 as u64;
                        let max_taken_i = (ticks_needed - 1) / 2;
                        let taken_iters = max_taken_i + 1;
                        let k = taken_iters.min(u64::from(timer_cap / 4));
                        if k >= 1 {
                            let last_i = k - 1;
                            let last_count = c0.wrapping_add(((4 * last_i + h0) >> 1) as u32);
                            let last_diff = target32.wrapping_sub(last_count);
                            state.write_gpr(rt, sext32(last_count));
                            state.write_gpr(rd, sext32(last_diff));
                            let skip = (4 * k) as u32;
                            bus.idle_cycles(skip);
                            state.advance_cycles(skip);
                            return (skip, bus.should_yield());
                        }
                    }
                }
            }
            CountWaitLoop::SubuBltz { rt, rd, target_reg } => {
                if timer_cap >= 4 && state.cop0.cop0_usable() {
                    let target32 = state.read_gpr(target_reg) as u32;
                    let c0 = state.cop0.count();
                    let h0 = u64::from(state.cop0.count_half);
                    let diff0 = c0.wrapping_sub(target32) as i32;
                    if diff0 < 0 {
                        let ticks_needed = i64::from(diff0).unsigned_abs();
                        let max_taken_i = (ticks_needed - 1) / 2;
                        let taken_iters = max_taken_i + 1;
                        let k = taken_iters.min(u64::from(timer_cap / 4));
                        if k >= 1 {
                            let last_i = k - 1;
                            let last_count = c0.wrapping_add(((4 * last_i + h0) >> 1) as u32);
                            let last_diff = last_count.wrapping_sub(target32);
                            state.write_gpr(rt, sext32(last_count));
                            state.write_gpr(rd, sext32(last_diff));
                            let skip = (4 * k) as u32;
                            bus.idle_cycles(skip);
                            state.advance_cycles(skip);
                            return (skip, bus.should_yield());
                        }
                    }
                }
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

            let mut break_block = res.broke_block || state.halted;
            if let Some(span) = res.store {
                let p0 = span.first_paddr & PAGE_MASK;
                let p1 = span.last_paddr & PAGE_MASK;
                self.invalidate_page(p0);
                on_page_dirty(p0);
                if p1 != p0 {
                    self.invalidate_page(p1);
                    on_page_dirty(p1);
                }
                if p0 == block_phys_page
                    || p1 == block_phys_page
                    || bus.external_irq_mask() != 0
                {
                    break_block = true;
                }
            }
            if state.icache_epoch != self.last_icache_epoch
                || state.cop0.tlb_epoch != self.last_tlb_epoch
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

        // Execute pre-resolved (branch, delay_slot) pair if present.
        if has_branch_pair && added < timer_cap {
            let branch_op = self.entries[idx].ops[block_len - 2];
            let delay_op = self.entries[idx].ops[block_len - 1];
            let delay_pc = state.pc.wrapping_add(4);

            let bres = execute_op(state, bus, branch_op);
            added = added.saturating_add(bres.cycles);
            if bres.yielded || bus.should_yield() {
                return (added, true);
            }
            if bres.broke_block {
                return (added, false);
            }

            // If branch-likely was NOT taken, `state.pc` skipped to `branch_pc + 8`;
            // otherwise `state.pc == delay_pc` and we execute the pre-decoded delay slot
            // (interrupts are architecturally masked inside delay slots, so check `remaining_cycles`).
            if state.pc == delay_pc && added < remaining_cycles {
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
                    || state.cop0.tlb_epoch != self.last_tlb_epoch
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

    /// Translate instruction fetch address `pc` for block lookup.
    #[inline]
    pub(crate) fn translate_fetch(cop0: &Cop0State, pc: u64) -> Option<u32> {
        if (pc & 3) != 0 {
            return None;
        }
        cop0.translate(pc, AccessType::Fetch).ok().map(|t| t.paddr)
    }
}

impl BlockExecutor for DecodedBlockCache {
    fn execute_block<B: BusVr4300>(
        &mut self,
        state: &mut Vr4300State,
        bus: &mut B,
        max_cycles: u32,
    ) -> u32 {
        if max_cycles == 0 {
            return 0;
        }

        let mut elapsed = 0u32;

        while elapsed < max_cycles {
            // 1. O(1) halted idle cycle skipping.
            if state.halted {
                if state.cop0.interrupt_pending(bus.external_irq_mask()) {
                    state.halted = false;
                } else {
                    let rem = max_cycles - elapsed;
                    let skip = match state.cop0.cycles_until_timer_irq() {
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

            // 2. Sync any `CACHE` I-cache or TLB/ASID invalidation since last block.
            self.sync_epochs(state);

            // 3. Complete any pending delay slot single-step before entering block cache.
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

            // 5. Translate fetch PC; on misalignment or TLB fault, step_one raises the exact fault.
            let start_pc = state.pc;
            let Some(start_paddr) = Self::translate_fetch(&state.cop0, start_pc) else {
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
