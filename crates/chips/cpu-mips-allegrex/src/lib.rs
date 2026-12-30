// SPDX-License-Identifier: MIT
//! Clean-room PSP Allegrex CPU crate (MIPS32 R2 + Allegrex custom extensions +
//! COP1 FPU + 128-register COP2 VFPU) for `wasmulator`.
//!
//! Designed for maximum native and WebAssembly performance with zero `unsafe`,
//! zero dynamic dispatch (`dyn`), and zero heap allocations in CPU hot loops:
//! - Static-dispatch [`BusMips`] trait allows system buses to inline Fastmem
//!   and clean-room HLE syscall dispatch directly into CPU execution loops.
//! - Complete MIPS32 R2 integer, branch-delay + branch-likely, unaligned
//!   `lwl`/`lwr`/`swl`/`swr`, `ll`/`sc`, Allegrex custom ops (`clz`/`clo`,
//!   `min`/`max`, `seb`/`seh`, `wsbh`/`wsbw`, `bitrev`, `ext`/`ins`, `rotr`/`rotrv`,
//!   `madd`/`maddu`/`msub`/`msubu`/`mul`), CP0, COP1 FPU (32×`f32`), and COP2
//!   VFPU (8×4×4 `f32` matrices with safe `wasm32 simd128` acceleration).
//! - Two-stage [`BlockExecutor`] architecture:
//!   - [`InterpreterExecutor`] — exact single-instruction reference executor
//!   - Stage 1 [`DecodedBlockCache`] — pre-decoded IR basic blocks with delay-slot
//!     resolution, O(1) 4 KiB page invalidation, and idle-loop fast-exit
//!   - Stage 2 [`wasm_jit::WasmJitBackend`] — pure-Rust WebAssembly 1.0 binary
//!     compiler + structural validator + bit-exact execution with IR fallback
//! - Guest-only `serde` SaveState snapshot of [`AllegrexState`] (never persists
//!   decoded/JIT block caches; rebuilds cleanly on load).

#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]

#[cfg(feature = "alloc")]
extern crate alloc;

pub mod cache;
pub mod cp0;
pub mod disasm;
pub mod fpu;
pub mod ir;
pub mod math;
pub mod mips;
#[cfg(feature = "native-jit")]
pub mod native_jit;
pub mod vfpu;
#[cfg(feature = "alloc")]
pub mod wasm_jit;

pub use cache::{
    BlockExecutor, DecodedBlock, DecodedBlockCache, InterpreterExecutor, MAX_BLOCK_OPS, PAGE_MASK,
    PAGE_SHIFT,
};
pub use cp0::{Cp0State, ExceptionCode};
pub use disasm::{disassemble, disassemble_at, disassemble_word, DisassembledInstruction};
pub use fpu::FpuState;
pub use ir::{DecodedOp, ExecResult, OpKind, StoreSpan};
pub use mips::{decode_mips, execute_op};
#[cfg(feature = "native-jit")]
pub use native_jit::{
    lower_allegrex_block_to_ir, AllegrexNativeJitBackend, AllegrexNativeJitStats,
    ALLEGREX_JIT_LAYOUT,
};
pub use vfpu::VfpuState;
#[cfg(feature = "alloc")]
pub use wasm_jit::{
    validate_wasm_module, CompiledWasmModule, EmbeddedWasmRunner, IrFallbackHost,
    ValidatedModuleInfo, WasmBlockHost, WasmInvokeResult, WasmJitBackend, WasmModuleEmitter,
    WasmValidationError, DEFAULT_HOT_THRESHOLD,
};

/// Canonical MIPS32 GPR register index constants.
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

/// Type alias for Stage 1 PSP Allegrex CPU (`DecodedBlockCache`).
pub type AllegrexCpu = CpuMips<DecodedBlockCache>;

/// Type alias for Stage 2 PSP Allegrex CPU (`WasmJitBackend`).
#[cfg(feature = "alloc")]
pub type AllegrexJitCpu = CpuMips<WasmJitBackend<EmbeddedWasmRunner>>;

/// Type alias for Stage 2B Native Cranelift JIT PSP Allegrex CPU (`AllegrexNativeJitBackend`).
#[cfg(feature = "native-jit")]
pub type AllegrexNativeJitCpu = CpuMips<AllegrexNativeJitBackend>;

/// Action returned by [`BusMips::on_syscall`] / [`BusMips::on_break`] to steer
/// CPU execution after an HLE kernel trap or hardware exception.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SyscallAction {
    /// Continue execution at `cpu.pc` (which was already advanced to the return
    /// address, including returning from `jr $ra; syscall` import stubs).
    Continue,
    /// Yield out of the current [`CpuMips::step_block`] quantum immediately
    /// (e.g., after an HLE thread context switch or VBlank wait).
    Yield,
    /// Halt the CPU until woken by an interrupt or external HLE scheduler resume.
    Halt,
    /// Deliver the architectural MIPS CP0 `Syscall` / `Breakpoint` exception.
    Exception,
}

/// Alias for [`SyscallAction`] returned by [`BusMips::on_break`].
pub type BreakAction = SyscallAction;

/// Static-dispatch 32-bit PSP Allegrex memory, syscall, and interrupt bus interface.
///
/// Implementing this trait on a concrete system bus eliminates virtual dispatch
/// and allows Fastmem page tables and clean-room HLE hooks to inline straight
/// into [`CpuMips::step`] and [`CpuMips::step_block`].
pub trait BusMips {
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

    /// Side-effect-free 32-bit read used by disassemblers, debuggers, and block decoding.
    fn peek32(&self, addr: u32) -> u32;

    /// Fetch a 32-bit instruction word at `addr` (defaults to [`BusMips::read32`]).
    #[inline]
    fn fetch32(&mut self, addr: u32) -> u32 {
        self.read32(addr)
    }

    /// Hook invoked on `SYSCALL code` (20-bit code field).
    ///
    /// Before invoking this hook, `cpu.pc` has already advanced to the architectural
    /// return PC (so PSP `jr $ra; syscall N` import stubs already have `cpu.pc == $ra`
    /// and `cpu.in_delay_slot == false`), enabling clean HLE thread context switches.
    ///
    /// Defaults to [`SyscallAction::Exception`] (standard MIPS hardware exception).
    #[inline]
    fn on_syscall(&mut self, _code: u32, _cpu: &mut AllegrexState) -> SyscallAction {
        SyscallAction::Exception
    }

    /// Hook invoked on `BREAK code` (20-bit code field).
    ///
    /// Defaults to [`SyscallAction::Exception`] (standard MIPS hardware breakpoint).
    #[inline]
    fn on_break(&mut self, _code: u32, _cpu: &mut AllegrexState) -> BreakAction {
        SyscallAction::Exception
    }

    /// Hook invoked on `CACHE op, addr` maintenance instructions.
    #[inline]
    fn on_cache_op(&mut self, _op: u8, _addr: u32) {}

    /// Account for `cycles` idle/halted cycles.
    #[inline]
    fn idle_cycles(&mut self, _cycles: u32) {}

    /// Query whether the bus requests an immediate early exit from
    /// [`CpuMips::step_block`] (e.g., HLE thread reschedule or tight spin-loop yield).
    #[inline]
    fn should_yield(&self) -> bool {
        false
    }

    /// Query whether an external hardware interrupt line (`CP0 Cause.IP2`) is pending.
    #[inline]
    fn irq_pending(&self) -> bool {
        false
    }
}

/// Snapshot of Allegrex CPU state captured immediately before executing an instruction.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CpuMipsTrace {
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
    /// Whether this instruction executes in a branch delay slot.
    pub in_delay_slot: bool,
    /// Target PC of the pending branch if `in_delay_slot` is true.
    pub delay_slot_pc: u32,
    /// Total elapsed CPU cycles before execution.
    pub cycles: u64,
}

/// Pure guest-only PSP Allegrex architectural state.
///
/// Serialized by `serde` SaveStates (never includes Stage 1 decoded caches or
/// Stage 2 compiled WASM modules, which rebuild cleanly on load).
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AllegrexState {
    /// 32 general-purpose registers (`gpr[0]` is hardwired to `0`).
    pub gpr: [u32; 32],
    /// Current instruction Program Counter.
    pub pc: u32,
    /// Target PC to jump to after completing the current branch delay slot.
    pub delay_slot_pc: u32,
    /// True if the instruction at `pc` is executing in a branch delay slot.
    pub in_delay_slot: bool,
    /// Multiply/divide `HI` register.
    pub hi: u32,
    /// Multiply/divide `LO` register.
    pub lo: u32,
    /// Load-Linked reservation bit (`LL` sets true; `SC`/exception/`ERET` clear).
    pub ll_bit: bool,
    /// True when halted by `WAIT` or [`SyscallAction::Halt`].
    pub halted: bool,
    /// Total elapsed CPU cycles.
    pub cycles: u64,
    /// CP0 System Control Coprocessor state.
    pub cp0: Cp0State,
    /// COP1 FPU state (32 × `f32`, `FCR0`, `FCR31`).
    pub fpu: FpuState,
    /// COP2 VFPU state (8 × 4 × 4 `f32` matrices, `VCR`, prefixes).
    pub vfpu: VfpuState,
    /// Monotonic counter bumped by I-cache `CACHE` operations to flush block caches.
    pub icache_epoch: u32,
}

impl Default for AllegrexState {
    fn default() -> Self {
        Self::new()
    }
}

impl AllegrexState {
    /// Reset vector (`0xBFC0_0000` architectural MIPS reset PC).
    pub const RESET_PC: u32 = 0xBFC0_0000;

    /// Construct deterministic reset Allegrex CPU state.
    pub const fn new() -> Self {
        Self {
            gpr: [0; 32],
            pc: Self::RESET_PC,
            delay_slot_pc: 0,
            in_delay_slot: false,
            hi: 0,
            lo: 0,
            ll_bit: false,
            halted: false,
            cycles: 0,
            cp0: Cp0State::new(),
            fpu: FpuState::new(),
            vfpu: VfpuState::new(),
            icache_epoch: 0,
        }
    }

    /// Reset all guest registers to deterministic initial values.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Read GPR `idx` (`$zero` always returns `0`).
    #[inline(always)]
    pub const fn read_gpr(&self, idx: u8) -> u32 {
        let i = (idx & 31) as usize;
        if i == 0 {
            0
        } else {
            self.gpr[i]
        }
    }

    /// Write GPR `idx` (writes to `$zero` are ignored).
    #[inline(always)]
    pub fn write_gpr(&mut self, idx: u8, val: u32) {
        let i = (idx & 31) as usize;
        if i != 0 {
            self.gpr[i] = val;
        }
    }

    /// Advance elapsed `cycles` and `CP0.Count` by `n` cycles.
    #[inline(always)]
    pub fn advance_cycles(&mut self, n: u32) {
        self.cycles = self.cycles.wrapping_add(u64::from(n));
        self.cp0.tick(n);
    }

    /// Enter architectural MIPS CP0 exception `code`.
    #[inline]
    pub fn raise_exception(&mut self, code: ExceptionCode, insn_pc: u32, in_delay_slot: bool) {
        let vec = self.cp0.enter_exception(code, insn_pc, in_delay_slot);
        self.pc = vec;
        self.in_delay_slot = false;
        self.delay_slot_pc = 0;
        self.ll_bit = false;
        self.halted = false;
    }

    /// Check and service a pending unmasked interrupt when not inside a delay slot.
    ///
    /// Returns `true` if an interrupt exception was taken (consuming 1 cycle).
    #[inline]
    pub(crate) fn check_pending_interrupt<B: BusMips>(&mut self, bus: &mut B) -> bool {
        if !self.in_delay_slot && self.cp0.interrupt_pending(bus.irq_pending()) {
            let pc = self.pc;
            self.raise_exception(ExceptionCode::Interrupt, pc, false);
            self.advance_cycles(1);
            true
        } else {
            false
        }
    }

    /// Execute one single instruction (or service a pending interrupt, or 1 idle
    /// cycle while halted) without consulting any block cache.
    pub(crate) fn step_one<B: BusMips>(&mut self, bus: &mut B) -> ExecResult {
        if self.halted {
            if self.cp0.interrupt_pending(bus.irq_pending()) {
                self.halted = false;
            } else {
                bus.idle_cycles(1);
                self.advance_cycles(1);
                return ExecResult::normal(None);
            }
        }

        if self.check_pending_interrupt(bus) {
            return ExecResult::control(false);
        }

        let raw = bus.fetch32(self.pc & !3);
        let op = decode_mips(raw);
        execute_op(self, bus, op)
    }
}

/// Clean-room PSP Allegrex CPU core parameterized by static-dispatch
/// [`BlockExecutor`] (defaulting to Stage 1 [`DecodedBlockCache`]).
///
/// `PartialEq`/`Eq` and `serde` SaveState operate strictly on guest architectural
/// state ([`AllegrexState`]); decoded/JIT caches are skipped during serialization
/// and rebuilt cleanly on load.
#[derive(Clone, Debug)]
pub struct CpuMips<E: BlockExecutor = DecodedBlockCache> {
    state: AllegrexState,
    executor: E,
}

impl<E: BlockExecutor> PartialEq for CpuMips<E> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.state == other.state
    }
}

impl<E: BlockExecutor> Eq for CpuMips<E> {}

impl<E: BlockExecutor> Default for CpuMips<E> {
    fn default() -> Self {
        Self::with_executor(E::default())
    }
}

#[cfg(feature = "serde")]
impl<E: BlockExecutor> serde::Serialize for CpuMips<E> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.state.serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de, E: BlockExecutor> serde::Deserialize<'de> for CpuMips<E> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let state = AllegrexState::deserialize(deserializer)?;
        Ok(Self {
            state,
            executor: E::default(),
        })
    }
}

impl CpuMips<DecodedBlockCache> {
    /// Construct a new Allegrex CPU with Stage 1 [`DecodedBlockCache`].
    pub fn new() -> Self {
        Self::with_executor(DecodedBlockCache::new())
    }
}

impl<E: BlockExecutor> CpuMips<E> {
    /// Construct a new Allegrex CPU with a custom [`BlockExecutor`] backend.
    pub fn with_executor(executor: E) -> Self {
        Self {
            state: AllegrexState::new(),
            executor,
        }
    }

    /// Reset CPU guest state and invalidate all cached/compiled blocks.
    pub fn reset(&mut self) {
        self.state.reset();
        self.executor.invalidate_all();
    }

    // ---- Register & State Accessors ----

    /// Immutable reference to pure guest architectural state.
    #[inline]
    pub const fn state(&self) -> &AllegrexState {
        &self.state
    }

    /// Mutable reference to pure guest architectural state.
    #[inline]
    pub fn state_mut(&mut self) -> &mut AllegrexState {
        &mut self.state
    }

    /// Read GPR `r` (`0..=31`; `$zero` always `0`).
    #[inline]
    pub const fn gpr(&self, r: usize) -> u32 {
        self.state.read_gpr(r as u8)
    }

    /// Write GPR `r` (`0..=31`; writes to `$zero` are ignored).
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
        self.state.pc = pc;
        self.state.in_delay_slot = false;
        self.state.delay_slot_pc = 0;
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

    /// Target PC of the pending branch delay slot.
    #[inline]
    pub const fn delay_slot_pc(&self) -> u32 {
        self.state.delay_slot_pc
    }

    /// True if halted (`WAIT` or [`SyscallAction::Halt`]).
    #[inline]
    pub const fn halted(&self) -> bool {
        self.state.halted
    }

    /// Set halted state directly.
    #[inline]
    pub fn set_halted(&mut self, halted: bool) {
        self.state.halted = halted;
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

    /// Immutable reference to CP0 state.
    #[inline]
    pub const fn cp0(&self) -> &Cp0State {
        &self.state.cp0
    }

    /// Mutable reference to CP0 state.
    #[inline]
    pub fn cp0_mut(&mut self) -> &mut Cp0State {
        &mut self.state.cp0
    }

    /// Immutable reference to COP1 FPU state.
    #[inline]
    pub const fn fpu(&self) -> &FpuState {
        &self.state.fpu
    }

    /// Mutable reference to COP1 FPU state.
    #[inline]
    pub fn fpu_mut(&mut self) -> &mut FpuState {
        &mut self.state.fpu
    }

    /// Immutable reference to COP2 VFPU state.
    #[inline]
    pub const fn vfpu(&self) -> &VfpuState {
        &self.state.vfpu
    }

    /// Mutable reference to COP2 VFPU state.
    #[inline]
    pub fn vfpu_mut(&mut self) -> &mut VfpuState {
        &mut self.state.vfpu
    }

    /// Immutable reference to active [`BlockExecutor`] backend.
    #[inline]
    pub const fn executor(&self) -> &E {
        &self.executor
    }

    /// Mutable reference to active [`BlockExecutor`] backend.
    #[inline]
    pub fn executor_mut(&mut self) -> &mut E {
        &mut self.executor
    }

    // ---- Execution, Cache Coherence & SaveStates ----

    /// Invalidate cached/compiled basic blocks on the 4 KiB page containing `page_addr`.
    #[inline]
    pub fn invalidate_page(&mut self, page_addr: u32) {
        self.executor.invalidate_page(page_addr);
    }

    /// Invalidate all cached/compiled basic blocks.
    #[inline]
    pub fn invalidate_all(&mut self) {
        self.executor.invalidate_all();
    }

    /// Execute one single instruction via direct decode/execute, maintaining
    /// cache coherence for self-modifying stores and `CACHE` I-cache ops.
    #[inline]
    pub fn step<B: BusMips>(&mut self, bus: &mut B) -> u32 {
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
    /// have elapsed or [`BusMips::should_yield`] / `SyscallAction::Yield` fires.
    #[inline]
    pub fn step_block<B: BusMips>(&mut self, bus: &mut B, max_cycles: u32) -> u32 {
        self.executor
            .execute_block(&mut self.state, bus, max_cycles)
    }

    /// Execute basic blocks using an external [`BlockExecutor`] instance.
    #[inline]
    pub fn step_with_executor<B: BusMips, X: BlockExecutor>(
        &mut self,
        executor: &mut X,
        bus: &mut B,
        max_cycles: u32,
    ) -> u32 {
        executor.execute_block(&mut self.state, bus, max_cycles)
    }

    /// Capture a side-effect-free [`CpuMipsTrace`] snapshot before executing `PC`.
    pub fn trace_snapshot<B: BusMips>(&self, bus: &B) -> CpuMipsTrace {
        let pc = self.state.pc & !3;
        CpuMipsTrace {
            pc,
            opcode: bus.peek32(pc),
            gpr: self.state.gpr,
            hi: self.state.hi,
            lo: self.state.lo,
            in_delay_slot: self.state.in_delay_slot,
            delay_slot_pc: self.state.delay_slot_pc,
            cycles: self.state.cycles,
        }
    }

    /// Clone pure guest architectural state (excluding caches) for SaveStates.
    #[inline]
    pub fn save_state(&self) -> AllegrexState {
        self.state.clone()
    }

    /// Restore pure guest architectural state and invalidate all block caches.
    #[inline]
    pub fn load_state(&mut self, state: AllegrexState) {
        self.state = state;
        self.executor.invalidate_all();
    }
}
