// SPDX-License-Identifier: MIT
//! Clean-room PS1 / PSX MIPS I R3000A CPU (`33.8688 MHz`), COP0, 4 KiB
//! direct-mapped Instruction Cache, and COP2 Geometry Transformation Engine (GTE)
//! with optional PGXP high-precision side-channel for `wasmulator`.
//!
//! Designed for maximum native and WebAssembly performance with zero `unsafe`,
//! zero dynamic dispatch (`dyn`), and zero heap allocations in hot loops:
//! - Static-dispatch [`BusR3000a`] trait lets concrete system buses inline
//!   Fastmem and clean-room `A0`/`B0`/`C0` HLE BIOS PC hooks directly into
//!   [`CpuR3000a::step`] and [`CpuR3000a::step_block`].
//! - Complete MIPS I ISA with exact branch delay slots (`EPC` / `CAUSE.BD` /
//!   `CAUSE.BT` / `JUMPDEST`), 1-instruction load delay slots (including load-delay
//!   cancellation and `LWL`/`LWR` chaining), signed overflow traps, COP0 (`BPC`,
//!   `BDA`, `JUMPDEST`, `DCIC`, `BadVAddr`, `BDAM`, `BPCM`, `SR`, `CAUSE`, `EPC`,
//!   `PRId = 0x0000_0002`, `RFE`, `SR.IsC`), and 4 KiB direct-mapped I-Cache.
//! - Static-dispatch [`BlockExecutor`] + [`DecodedBlockCache`] pre-decode basic
//!   blocks with O(1) 4 KiB page invalidation and bit-exact parity with `step()`.
//! - Clean-room bit-exact COP2 GTE implementing all 23 commands, exact `UNR`
//!   Newton-Raphson hardware division, full `FLAG` saturation semantics, safe
//!   `wasm32 simd128` vector products, and optional [`PgxpVertex`] side-channel.
//! - Guest-only `serde` SaveState snapshot of [`R3000aState`] (never persists
//!   decoded block caches; rebuilds cleanly on load).

#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]

#[cfg(feature = "alloc")]
extern crate alloc;

pub mod cache;
pub mod cpu;
pub mod disasm;
pub mod exec;
pub mod gte;
pub mod ir;

pub use cache::{
    BlockExecutor, DecodedBlock, DecodedBlockCache, InterpreterExecutor, MAX_BLOCK_OPS, PAGE_MASK,
    PAGE_SHIFT,
};
pub use cpu::{
    cop0, is_cached_segment, virtual_to_physical, Cop0State, ExceptionCode, ExceptionContext,
    ICache, ICacheLine, R3000aState, ICACHE_LINES, ICACHE_LINE_WORDS,
};
pub use disasm::{
    disassemble, disassemble_at, disassemble_word, DisassembledInstruction, COP0_REG_NAMES,
    GPR_NAMES, GTE_CTRL_REG_NAMES, GTE_DATA_REG_NAMES,
};
pub use exec::execute_op;
pub use gte::{gte_command_cycles, gte_flag, GteState, PgxpVertex, UNR_TABLE};
pub use ir::{decode_r3000a, DecodedOp, ExecResult, OpKind, StoreSpan};

/// PS1 R3000A CPU nominal clock frequency (`33.8688 MHz`).
pub const CPU_CLOCK_HZ: u32 = 33_868_800;

/// Canonical MIPS I GPR register index constants (`$zero..$ra`).
pub mod reg {
    pub const ZERO: usize = 0;
    pub const AT: usize = 1;
    pub const V0: usize = 2;
    pub const V1: usize = 3;
    pub const A0: usize = 4;
    pub const A1: usize = 5;
    pub const A2: usize = 6;
    pub const A3: usize = 7;
    pub const T0: usize = 8;
    pub const T1: usize = 9;
    pub const T2: usize = 10;
    pub const T3: usize = 11;
    pub const T4: usize = 12;
    pub const T5: usize = 13;
    pub const T6: usize = 14;
    pub const T7: usize = 15;
    pub const S0: usize = 16;
    pub const S1: usize = 17;
    pub const S2: usize = 18;
    pub const S3: usize = 19;
    pub const S4: usize = 20;
    pub const S5: usize = 21;
    pub const S6: usize = 22;
    pub const S7: usize = 23;
    pub const T8: usize = 24;
    pub const T9: usize = 25;
    pub const K0: usize = 26;
    pub const K1: usize = 27;
    pub const GP: usize = 28;
    pub const SP: usize = 29;
    pub const FP: usize = 30;
    pub const RA: usize = 31;
}

/// Static-dispatch 32-bit PS1 R3000A memory, interrupt, and HLE BIOS bus interface.
///
/// Implementing this trait directly on a concrete system bus eliminates virtual
/// dispatch (`dyn`) and lets Fastmem page tables and `A0`/`B0`/`C0` HLE BIOS
/// hooks inline straight into [`CpuR3000a::step`] and [`CpuR3000a::step_block`].
pub trait BusR3000a {
    /// Read an 8-bit byte from `addr`.
    fn read8(&mut self, addr: u32) -> u8;

    /// Read a 16-bit little-endian halfword from `addr` (2-byte aligned by CPU).
    fn read16(&mut self, addr: u32) -> u16;

    /// Read a 32-bit little-endian word from `addr` (4-byte aligned by CPU).
    fn read32(&mut self, addr: u32) -> u32;

    /// Write an 8-bit byte to `addr`.
    fn write8(&mut self, addr: u32, val: u8);

    /// Write a 16-bit little-endian halfword to `addr` (2-byte aligned by CPU).
    fn write16(&mut self, addr: u32, val: u16);

    /// Write a 32-bit little-endian word to `addr` (4-byte aligned by CPU).
    fn write32(&mut self, addr: u32, val: u32);

    /// Side-effect-free 32-bit read used by disassemblers, debuggers, and block decode.
    fn peek32(&self, addr: u32) -> u32;

    /// Fetch a 32-bit instruction word at `addr` (defaults to [`BusR3000a::read32`]).
    #[inline]
    fn fetch32(&mut self, addr: u32) -> u32 {
        self.read32(addr)
    }

    /// Cycle cost of an uncached instruction fetch at `addr` (defaults to `1`).
    #[inline]
    fn fetch_cycles(&mut self, _addr: u32) -> u32 {
        1
    }

    /// Extra refill cycles incurred on an I-Cache miss refilling `refill_words` (`1..=4`)
    /// at `addr` (defaults to `0` so 1 instruction = 1 cycle unless overridden by bus).
    #[inline]
    fn icache_miss_cycles(&mut self, _addr: u32, _refill_words: u32) -> u32 {
        0
    }

    /// Query whether an external PS1 IRQ controller interrupt (`CAUSE.IP2`) is pending.
    #[inline]
    fn irq_pending(&self) -> bool {
        false
    }

    /// Query whether the system bus requests an immediate early break out of
    /// [`CpuR3000a::step_block`] (e.g., DMA completion or event reschedule).
    #[inline]
    fn should_yield(&self) -> bool {
        false
    }

    /// Account for `cycles` idle CPU cycles.
    #[inline]
    fn idle_cycles(&mut self, _cycles: u32) {}

    /// Fast page-level hint indicating whether [`BusR3000a::on_pc_hook_with_state`] can
    /// intercept any PC residing on the 4 KiB virtual page `page_vaddr`.
    ///
    /// Defaults to `true` (always check); system buses whose HLE BIOS hooks only live on
    /// specific pages (such as PS1 low RAM page 0) can override this to eliminate per-op
    /// hook checks in hot basic blocks with zero accuracy loss.
    #[inline(always)]
    fn has_pc_hook_in_page(&self, _page_vaddr: u32) -> bool {
        true
    }

    /// Fast HLE BIOS PC hook invoked before executing an instruction at `pc`
    /// (for trapping PS1 `0xA0`/`0xB0`/`0xC0` BIOS vectors without executing guest BIOS code).
    ///
    /// Return values:
    /// - `None`: not intercepted; execute guest instruction normally.
    /// - `Some(false)`: intercepted and handled; continue execution (when using the
    ///   default [`BusR3000a::on_pc_hook_with_state`], automatically returns to `$ra`).
    /// - `Some(true)`: intercepted and requests yielding out of [`CpuR3000a::step_block`]
    ///   immediately.
    #[inline]
    fn on_pc_hook(&mut self, _pc: u32) -> Option<bool> {
        None
    }

    /// Extended HLE BIOS PC hook providing direct mutable access to [`R3000aState`]
    /// so `sys-psx` can inspect `$t1`/`$a0..$a3`, write `$v0`, and jump to `$ra`.
    ///
    /// Defaults to delegating to [`BusR3000a::on_pc_hook`]; if that returns `Some(false)`,
    /// automatically flushes any pending load delay and returns to `$ra`.
    #[inline]
    fn on_pc_hook_with_state(&mut self, pc: u32, state: &mut R3000aState) -> Option<bool> {
        let res = self.on_pc_hook(pc)?;
        if !res {
            state.flush_load_delay();
            let ra = state.read_gpr(31);
            state.set_pc(ra);
        }
        Some(res)
    }

    /// Optional HLE `SYSCALL` intercept invoked with the 20-bit syscall code.
    /// Return `true` if handled in HLE (bypassing the hardware COP0 exception),
    /// or `false` (default) to deliver the architectural `ExceptionCode::Syscall`.
    #[inline]
    fn on_syscall(&mut self, _code: u32, _state: &mut R3000aState) -> bool {
        false
    }
}

/// Snapshot of R3000A CPU state captured immediately before executing an instruction.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CpuR3000aTrace {
    /// Current instruction address (`PC`).
    pub pc: u32,
    /// Raw 32-bit instruction word at `PC`.
    pub opcode: u32,
    /// General-purpose registers `$zero..$ra`.
    pub gpr: [u32; 32],
    /// `HI` register.
    pub hi: u32,
    /// `LO` register.
    pub lo: u32,
    /// COP0 Status Register (`SR`).
    pub sr: u32,
    /// COP0 Cause Register (`CAUSE`).
    pub cause: u32,
    /// Whether this instruction executes in a branch delay slot.
    pub in_delay_slot: bool,
    /// Pending load-delay destination register (`0` if none).
    pub load_delay_reg: u8,
    /// Pending load-delay value.
    pub load_delay_val: u32,
    /// Total elapsed CPU cycles before execution.
    pub cycles: u64,
}

/// Clean-room PS1 MIPS I R3000A CPU core parameterized by static-dispatch
/// [`BlockExecutor`] (defaulting to [`DecodedBlockCache`]).
///
/// `PartialEq`/`Eq` and `serde` SaveState operate strictly on guest architectural
/// state ([`R3000aState`]); decoded block caches are never serialized and rebuild
/// transparently on load.
#[derive(Clone, Debug)]
pub struct CpuR3000a<E: BlockExecutor = DecodedBlockCache> {
    state: R3000aState,
    executor: E,
}

impl<E: BlockExecutor> PartialEq for CpuR3000a<E> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.state == other.state
    }
}

impl<E: BlockExecutor> Eq for CpuR3000a<E> {}

impl<E: BlockExecutor> Default for CpuR3000a<E> {
    fn default() -> Self {
        Self::with_executor(E::default())
    }
}

#[cfg(feature = "serde")]
impl<E: BlockExecutor> serde::Serialize for CpuR3000a<E> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.state.serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de, E: BlockExecutor> serde::Deserialize<'de> for CpuR3000a<E> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let state = R3000aState::deserialize(deserializer)?;
        Ok(Self {
            state,
            executor: E::default(),
        })
    }
}

impl CpuR3000a<DecodedBlockCache> {
    /// Construct a new R3000A CPU with [`DecodedBlockCache`].
    pub fn new() -> Self {
        Self::with_executor(DecodedBlockCache::new())
    }
}

impl<E: BlockExecutor> CpuR3000a<E> {
    /// Construct a new R3000A CPU with a custom [`BlockExecutor`] backend.
    pub fn with_executor(executor: E) -> Self {
        Self {
            state: R3000aState::new(),
            executor,
        }
    }

    /// Reset CPU guest state and invalidate all cached blocks.
    pub fn reset(&mut self) {
        self.state.reset();
        self.executor.invalidate_all();
    }

    // ---- Register & State Accessors ----

    /// Immutable reference to pure guest architectural state.
    #[inline]
    pub const fn state(&self) -> &R3000aState {
        &self.state
    }

    /// Mutable reference to pure guest architectural state.
    #[inline]
    pub fn state_mut(&mut self) -> &mut R3000aState {
        &mut self.state
    }

    /// Read GPR `r` (`0..=31`; `$zero` always returns `0`).
    #[inline]
    pub const fn gpr(&self, r: usize) -> u32 {
        self.state.read_gpr(r as u8)
    }

    /// Write GPR `r` (`0..=31`; writes to `$zero` are ignored; cancels matching load delay).
    #[inline]
    pub fn set_gpr(&mut self, r: usize, val: u32) {
        self.state.write_gpr(r as u8, val);
    }

    /// Current Program Counter (`PC`).
    #[inline]
    pub const fn pc(&self) -> u32 {
        self.state.pc
    }

    /// Set Program Counter (`PC`) and clear any pending branch delay slot.
    #[inline]
    pub fn set_pc(&mut self, pc: u32) {
        self.state.set_pc(pc);
    }

    /// Next Program Counter (`next_pc`).
    #[inline]
    pub const fn next_pc(&self) -> u32 {
        self.state.next_pc
    }

    /// `HI` register.
    #[inline]
    pub const fn hi(&self) -> u32 {
        self.state.hi
    }

    /// Set `HI` register.
    #[inline]
    pub fn set_hi(&mut self, val: u32) {
        self.state.hi = val;
    }

    /// `LO` register.
    #[inline]
    pub const fn lo(&self) -> u32 {
        self.state.lo
    }

    /// Set `LO` register.
    #[inline]
    pub fn set_lo(&mut self, val: u32) {
        self.state.lo = val;
    }

    /// True if currently executing inside a branch delay slot.
    #[inline]
    pub const fn in_delay_slot(&self) -> bool {
        self.state.in_delay_slot
    }

    /// True if the preceding branch was taken (`CAUSE.BT`).
    #[inline]
    pub const fn branch_taken(&self) -> bool {
        self.state.branch_taken
    }

    /// Pending 1-instruction load-delay slot `(reg, val)` (`reg == 0` when none).
    #[inline]
    pub const fn load_delay(&self) -> (u8, u32) {
        (self.state.load_delay_reg, self.state.load_delay_val)
    }

    /// Total elapsed CPU cycles.
    #[inline]
    pub const fn cycles(&self) -> u64 {
        self.state.cycles
    }

    /// Set total elapsed CPU cycles.
    #[inline]
    pub fn set_cycles(&mut self, cycles: u64) {
        self.state.cycles = cycles;
    }

    /// Immutable reference to COP0 state.
    #[inline]
    pub const fn cop0(&self) -> &Cop0State {
        &self.state.cop0
    }

    /// Mutable reference to COP0 state.
    #[inline]
    pub fn cop0_mut(&mut self) -> &mut Cop0State {
        &mut self.state.cop0
    }

    /// Immutable reference to the 4 KiB hardware Instruction Cache.
    #[inline]
    pub const fn icache(&self) -> &ICache {
        &self.state.icache
    }

    /// Mutable reference to the 4 KiB hardware Instruction Cache.
    #[inline]
    pub fn icache_mut(&mut self) -> &mut ICache {
        &mut self.state.icache
    }

    /// True if the 4 KiB hardware Instruction Cache is enabled.
    #[inline]
    pub const fn icache_enabled(&self) -> bool {
        self.state.icache_enabled
    }

    /// Enable or disable the 4 KiB hardware Instruction Cache (and bump cache epoch).
    #[inline]
    pub fn set_icache_enabled(&mut self, enabled: bool) {
        if self.state.icache_enabled != enabled {
            self.state.icache_enabled = enabled;
            self.state.icache_epoch = self.state.icache_epoch.wrapping_add(1);
            self.executor.invalidate_all();
        }
    }

    /// True if I-Cache tag-test mode (`0xFFFE_0130` bit 2) is enabled.
    #[inline]
    pub const fn tag_test_mode(&self) -> bool {
        self.state.tag_test_mode
    }

    /// Set I-Cache tag-test mode (`0xFFFE_0130` bit 2).
    #[inline]
    pub fn set_tag_test_mode(&mut self, enabled: bool) {
        self.state.tag_test_mode = enabled;
    }

    /// Apply a PSX Cache Control (`0xFFFE_0130`) register write.
    #[inline]
    pub fn set_cache_control(&mut self, val: u32) {
        let prev = self.state.icache_epoch;
        self.state.set_cache_control(val);
        if self.state.icache_epoch != prev {
            self.executor.invalidate_all();
        }
    }

    /// Immutable reference to COP2 GTE state.
    #[inline]
    pub const fn gte(&self) -> &GteState {
        &self.state.gte
    }

    /// Mutable reference to COP2 GTE state.
    #[inline]
    pub fn gte_mut(&mut self) -> &mut GteState {
        &mut self.state.gte
    }

    /// True if optional PGXP high-precision side-channel tracking is enabled.
    #[inline]
    pub const fn pgxp_enabled(&self) -> bool {
        self.state.gte.pgxp_enabled
    }

    /// Enable or disable optional PGXP high-precision side-channel tracking.
    #[inline]
    pub fn set_pgxp_enabled(&mut self, enabled: bool) {
        self.state.gte.set_pgxp_enabled(enabled);
    }

    /// Immutable reference to the active [`BlockExecutor`] backend.
    #[inline]
    pub const fn executor(&self) -> &E {
        &self.executor
    }

    /// Mutable reference to the active [`BlockExecutor`] backend.
    #[inline]
    pub fn executor_mut(&mut self) -> &mut E {
        &mut self.executor
    }

    // ---- Execution, Cache Coherence & SaveStates ----

    /// Invalidate decoded blocks on the 4 KiB page containing `page_addr` (for DMA / SMC).
    #[inline]
    pub fn invalidate_page(&mut self, page_addr: u32) {
        self.executor.invalidate_page(page_addr);
    }

    /// Invalidate all decoded blocks.
    #[inline]
    pub fn invalidate_all(&mut self) {
        self.executor.invalidate_all();
    }

    /// Flush the hardware 4 KiB I-Cache and invalidate all decoded blocks.
    #[inline]
    pub fn flush_icache(&mut self) {
        self.state.icache.invalidate_all();
        self.state.icache_epoch = self.state.icache_epoch.wrapping_add(1);
        self.executor.invalidate_all();
    }

    /// Execute one single instruction via direct decode/execute, maintaining
    /// block-cache coherence for self-modifying stores and `SR.IsC` writes.
    #[inline]
    pub fn step<B: BusR3000a>(&mut self, bus: &mut B) -> u32 {
        let prev_epoch = self.state.icache_epoch;
        let res = self.state.step_one(bus);
        if let Some(span) = res.store {
            let p0 = span.first_addr & PAGE_MASK;
            let p1 = span.last_addr & PAGE_MASK;
            self.executor.invalidate_page(p0);
            if p1 != p0 {
                self.executor.invalidate_page(p1);
            }
        }
        if self.state.icache_epoch != prev_epoch {
            self.executor.invalidate_all();
        }
        res.cycles
    }

    /// Execute basic blocks via [`BlockExecutor`] until at least `max_cycles`
    /// have elapsed or [`BusR3000a::should_yield`] / an HLE PC hook yields.
    #[inline]
    pub fn step_block<B: BusR3000a>(&mut self, bus: &mut B, max_cycles: u32) -> u32 {
        self.executor
            .execute_block(&mut self.state, bus, max_cycles)
    }

    /// Execute basic blocks using an external [`BlockExecutor`] instance.
    #[inline]
    pub fn step_with_executor<B: BusR3000a, X: BlockExecutor>(
        &mut self,
        executor: &mut X,
        bus: &mut B,
        max_cycles: u32,
    ) -> u32 {
        executor.execute_block(&mut self.state, bus, max_cycles)
    }

    /// Capture a side-effect-free [`CpuR3000aTrace`] snapshot before executing `PC`.
    pub fn trace_snapshot<B: BusR3000a>(&self, bus: &B) -> CpuR3000aTrace {
        let pc = self.state.pc;
        CpuR3000aTrace {
            pc,
            opcode: self.state.peek_insn(bus, pc),
            gpr: self.state.gpr,
            hi: self.state.hi,
            lo: self.state.lo,
            sr: self.state.cop0.sr,
            cause: self.state.cop0.cause,
            in_delay_slot: self.state.in_delay_slot,
            load_delay_reg: self.state.load_delay_reg,
            load_delay_val: self.state.load_delay_val,
            cycles: self.state.cycles,
        }
    }

    /// Clone pure guest architectural state (excluding block cache) for SaveStates.
    #[inline]
    pub fn save_state(&self) -> R3000aState {
        self.state.clone()
    }

    /// Restore pure guest architectural state and invalidate all decoded block caches.
    #[inline]
    pub fn load_state(&mut self, state: R3000aState) {
        self.state = state;
        self.executor.invalidate_all();
    }
}
