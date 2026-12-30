// SPDX-License-Identifier: MIT
//! Clean-room Tier 1 **NEC VR4300i @ 93.75 MHz 64-bit MIPS III CPU** crate
//! (`wasmulator-cpu-mips-vr4300i`) for Nintendo 64 (`wasmulator`).
//!
//! Designed for maximum deterministic accuracy and native/WebAssembly speed:
//! - `#![no_std]` (with optional `alloc`, `std`, `serde`, `jit-wasm`/`wasm-jit`,
//!   and `native-jit` features), `#![forbid(unsafe_code)]`, zero `dyn` in hot loops.
//! - **Complete 64-bit MIPS III ISA**: 32×64-bit GPRs (`r0 = 0`), 64-bit `HI`/`LO`,
//!   64-bit `PC`, branch delay slots, branch-likely (`BEQL`..`BGEZALL`, `BC1FL`/`BC1TL`),
//!   all 32-bit & 64-bit ALU/shift/mul/div (`DADD*`, `DSUB*`, `DMULT*`, `DDIV*`,
//!   `DSLL/DSRL/DSRA*`), Big-Endian loads/stores (`LD/SD`, `LWU`, unaligned
//!   `LWL/LWR/SWL/SWR` & `LDL/LDR/SDL/SDR`, `LL/LLD/SC/SCD`), traps (`TEQ/TNE/TLT/TGE*`),
//!   `SYSCALL`, `BREAK`, `ERET`, `SYNC`, `CACHE`.
//! - **Complete COP0**: All 32 COP0 registers (`PRId = 0x0000_0B22`), 32-entry
//!   dual-page TLB (`TLBR`/`TLBWI`/`TLBWR`/`TLBP`, variable `PageMask` 4 KiB..16 MiB,
//!   `ASID` + `Global`, KUSEG/KSEG0/KSEG1/KSSEG/KSEG3 + 64-bit XUSEG/XSSEG/XKPHYS/XKSEG,
//!   TLB Refill/XTLB Refill/Invalid/Modified exceptions + Fastmem `tlb_epoch` hook),
//!   `Count`/`Compare` PClock/2 timer IRQ (`IP7`), and `16 KiB` I-Cache / `8 KiB` D-Cache
//!   coherency hooks.
//! - **Complete IEEE-754 COP1 FPU**: `FR=1` (32×64-bit) & `FR=0` (16×64-bit paired),
//!   `FCR0 = 0x0000_0B00`, `FCR31` (RN/RZ/RP/RM rounding, `FS` flush-to-zero, condition
//!   bit, sticky flags, trap enables, cause), single/double/word/long ISA.
//! - **Two-Stage Execution & Dual JIT Backends**:
//!   - [`InterpreterExecutor`] — exact single-instruction reference executor
//!   - Stage 1 [`DecodedBlockCache`] — pre-decoded IR superblock cache with 4 KiB
//!     physical-page SMC + TLB/CACHE invalidation
//!   - Stage 2A `Vr4300WasmJitBackend` (`wasm-jit` / `jit-wasm` feature) — shared
//!     `wasmulator-jit-wasm` 32-bit/64-bit IR lowerer + WebAssembly 1.0 MVP binary
//!     emitter/validator + `EmbeddedWasmRunner` / `IrReferenceRunner`
//!   - Stage 2B `Vr4300NativeJitBackend` (`native-jit` feature) — Cranelift native
//!     `x86_64` / `aarch64` JIT compiling the identical `JitIrBlock` while keeping
//!     `#![forbid(unsafe_code)]` inside this crate.
//! - Guest-only `serde` SaveState snapshot of [`Vr4300State`] (ephemeral IR and JIT
//!   caches are never serialized and rebuild cleanly on load).

#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]

#[cfg(feature = "alloc")]
extern crate alloc;

pub mod cache;
pub mod cop0;
pub mod disasm;
pub mod fpu;
pub mod ir;
#[cfg(feature = "jit-wasm")]
pub mod jit_lower;
pub mod math;
pub mod mips;
#[cfg(feature = "native-jit")]
pub mod native_jit;
#[cfg(feature = "jit-wasm")]
pub mod wasm_jit;

pub use cache::{
    decode_block_at, BlockExecutor, DecodedBlock, DecodedBlockCache, InterpreterExecutor,
    MAX_BLOCK_OPS, PAGE_MASK, PAGE_SHIFT,
};
pub use cop0::{
    AccessType, CacheTagState, Cop0State, ExceptionCode, ExceptionVectorKind, PrivilegeMode,
    TlbEntry, TranslatedAddr, TranslationFault, DCACHE_LINES, ICACHE_LINES, TLB_ENTRIES,
};
#[cfg(feature = "alloc")]
pub use disasm::disassemble;
pub use disasm::{disassemble_at, disassemble_word, DisassembledInstruction};
pub use fpu::{FpuExecOutcome, FpuState};
pub use ir::{DecodedOp, ExecResult, OpKind, StoreSpan};
#[cfg(feature = "jit-wasm")]
pub use jit_lower::{jit_ctx_off, lower_vr4300_block_to_ir, VR4300_JIT_LAYOUT};
pub use math::{FpFlags, RoundMode};
pub use mips::{decode_vr4300, execute_op, sext32};
#[cfg(feature = "native-jit")]
pub use native_jit::{Vr4300NativeJitBackend, Vr4300NativeJitStats};
#[cfg(feature = "jit-wasm")]
pub use wasm_jit::{
    compile_block_to_wasm, execute_ir_reference, Vr4300WasmJitBackend, Vr4300WasmJitStats,
};

/// Canonical MIPS III GPR register index constants.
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

/// Type alias for Stage 1 NEC VR4300i CPU (`DecodedBlockCache`).
pub type Vr4300Cpu = CpuVr4300<DecodedBlockCache>;

/// Type alias for Stage 2A NEC VR4300i CPU (`Vr4300WasmJitBackend` with `EmbeddedWasmRunner`).
#[cfg(feature = "jit-wasm")]
pub type Vr4300WasmJitCpu = CpuVr4300<Vr4300WasmJitBackend<wasmulator_jit_wasm::EmbeddedWasmRunner>>;

/// Type alias for Stage 2B Native Cranelift JIT NEC VR4300i CPU (`Vr4300NativeJitBackend`).
#[cfg(feature = "native-jit")]
pub type Vr4300NativeJitCpu = CpuVr4300<Vr4300NativeJitBackend>;

/// Static-dispatch 32-bit physical-address Big-Endian memory & interrupt bus for
/// NEC VR4300i.
///
/// All addresses passed to `BusVr4300` are **translated 32-bit physical addresses**
/// (after COP0 segment / 32-entry TLB resolution), and multi-byte reads/writes use
/// native N64 **Big-Endian** byte order.
pub trait BusVr4300 {
    /// Read an 8-bit byte from physical address `paddr`.
    fn read8(&mut self, paddr: u32) -> u8;

    /// Read a 16-bit Big-Endian halfword from physical address `paddr` (2-byte aligned).
    fn read16(&mut self, paddr: u32) -> u16;

    /// Read a 32-bit Big-Endian word from physical address `paddr` (4-byte aligned).
    fn read32(&mut self, paddr: u32) -> u32;

    /// Read a 64-bit Big-Endian doubleword from physical address `paddr` (8-byte aligned).
    #[inline]
    fn read64(&mut self, paddr: u32) -> u64 {
        let hi = u64::from(self.read32(paddr));
        let lo = u64::from(self.read32(paddr.wrapping_add(4)));
        (hi << 32) | lo
    }

    /// Write an 8-bit byte to physical address `paddr`.
    fn write8(&mut self, paddr: u32, val: u8);

    /// Write a 16-bit Big-Endian halfword to physical address `paddr` (2-byte aligned).
    fn write16(&mut self, paddr: u32, val: u16);

    /// Write a 32-bit Big-Endian word to physical address `paddr` (4-byte aligned).
    fn write32(&mut self, paddr: u32, val: u32);

    /// Write a 64-bit Big-Endian doubleword to physical address `paddr` (8-byte aligned).
    #[inline]
    fn write64(&mut self, paddr: u32, val: u64) {
        self.write32(paddr, (val >> 32) as u32);
        self.write32(paddr.wrapping_add(4), val as u32);
    }

    /// Side-effect-free 32-bit Big-Endian physical read used by block decoding & disassemblers.
    fn peek32(&self, paddr: u32) -> u32;

    /// Fetch a 32-bit instruction word from physical address `paddr` (defaults to [`Self::read32`]).
    #[inline]
    fn fetch32(&mut self, paddr: u32) -> u32 {
        self.read32(paddr)
    }

    /// Query whether the N64 RCP MI external interrupt (`Cause.IP2`) is asserted.
    #[inline]
    fn mi_irq_pending(&self) -> bool {
        false
    }

    /// External hardware interrupt mask (`bits 2..=6` map to `Cause.IP[6:2]`).
    ///
    /// Defaults to asserting `IP2` (`1 << 2`) whenever [`Self::mi_irq_pending`] returns `true`.
    #[inline]
    fn external_irq_mask(&self) -> u8 {
        if self.mi_irq_pending() {
            1 << 2
        } else {
            0
        }
    }

    /// Hook invoked whenever `TLBWI`, `TLBWR`, or `EntryHi.ASID` modifies the TLB,
    /// allowing Fastmem page tables to invalidate affected mappings.
    #[inline]
    fn on_tlb_change(&mut self, _tlb_epoch: u64) {}

    /// Hook invoked on `CACHE op, offset(base)` maintenance instructions.
    #[inline]
    fn on_cache_op(&mut self, _op: u8, _vaddr: u64, _paddr: u32) {}

    /// Account for `cycles` idle/halted PClock cycles.
    #[inline]
    fn idle_cycles(&mut self, _cycles: u32) {}

    /// Query whether the bus requests an immediate early exit from [`CpuVr4300::step_block`].
    #[inline]
    fn should_yield(&self) -> bool {
        false
    }
}

/// Snapshot of VR4300i CPU state captured immediately before executing an instruction.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Vr4300Trace {
    /// Current 64-bit virtual instruction address (`PC`).
    pub pc: u64,
    /// Translated physical address (if valid), else `None`.
    pub paddr: Option<u32>,
    /// Raw 32-bit instruction word (0 if translation fault).
    pub opcode: u32,
    /// General-purpose registers `$zero..$ra`.
    pub gpr: [u64; 32],
    /// 64-bit `HI` register.
    pub hi: u64,
    /// 64-bit `LO` register.
    pub lo: u64,
    /// Whether this instruction executes in a branch delay slot.
    pub in_delay_slot: bool,
    /// Target PC of the pending branch if `in_delay_slot` is true.
    pub delay_slot_pc: u64,
    /// Total elapsed PClock cycles before execution.
    pub cycles: u64,
}

/// Pure guest-only NEC VR4300i architectural state.
///
/// Serialized by `serde` SaveStates (never includes Stage 1 decoded caches or
/// Stage 2A/2B compiled JIT caches, which rebuild cleanly on load).
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Vr4300State {
    /// 32 × 64-bit general-purpose registers (`gpr[0]` is hardwired to `0`).
    pub gpr: [u64; 32],
    /// Current 64-bit virtual Program Counter.
    pub pc: u64,
    /// 64-bit target PC to jump to after completing the current branch delay slot.
    pub delay_slot_pc: u64,
    /// True if the instruction at `pc` is executing in a branch delay slot.
    pub in_delay_slot: bool,
    /// 64-bit multiply/divide `HI` register.
    pub hi: u64,
    /// 64-bit multiply/divide `LO` register.
    pub lo: u64,
    /// Load-Linked reservation bit (`LL`/`LLD` set true; `SC`/`SCD`/exception/`ERET` clear).
    pub ll_bit: bool,
    /// True when halted externally.
    pub halted: bool,
    /// Total elapsed PClock cycles (`93.75 MHz`).
    pub cycles: u64,
    /// COP0 System Control Coprocessor + 32-entry TLB + cache coherency state.
    pub cop0: Cop0State,
    /// COP1 IEEE-754 FPU state (`32 × 64-bit` FPRs, `FCR0 = 0x0000_0B00`, `FCR31`).
    pub cop1: FpuState,
    /// Monotonic counter bumped by I-cache `CACHE` operations to flush block caches.
    pub icache_epoch: u64,
}

impl Default for Vr4300State {
    fn default() -> Self {
        Self::new()
    }
}

impl Vr4300State {
    /// Architectural MIPS III / VR4300i reset vector (`KSEG1 0xBFC0_0000` sign-extended).
    pub const RESET_PC: u64 = 0xFFFF_FFFF_BFC0_0000;

    /// Nominal NEC VR4300i PClock frequency in Hz (`93.75 MHz`).
    pub const CLOCK_HZ: u32 = 93_750_000;

    /// Construct deterministic reset VR4300i architectural state.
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
            cop0: Cop0State::new(),
            cop1: FpuState::new(),
            icache_epoch: 0,
        }
    }

    /// Reset all guest registers, COP0/TLB, and COP1 FPU to deterministic reset state.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Read GPR `idx` (`$zero` always returns `0`).
    #[inline(always)]
    pub const fn read_gpr(&self, idx: u8) -> u64 {
        let i = (idx & 31) as usize;
        if i == 0 {
            0
        } else {
            self.gpr[i]
        }
    }

    /// Write GPR `idx` (writes to `$zero` are ignored).
    #[inline(always)]
    pub fn write_gpr(&mut self, idx: u8, val: u64) {
        let i = (idx & 31) as usize;
        if i != 0 {
            self.gpr[i] = val;
        }
    }

    /// Advance elapsed PClock `cycles`, COP0 `Count` (at PClock / 2), and `Random` by `n`.
    #[inline(always)]
    pub fn advance_cycles(&mut self, n: u32) {
        self.cycles = self.cycles.wrapping_add(u64::from(n));
        self.cop0.tick(n);
    }

    /// Enter architectural MIPS III general exception `code`.
    #[inline]
    pub fn raise_exception(&mut self, code: ExceptionCode, insn_pc: u64, in_delay_slot: bool) {
        self.raise_exception_full(code, ExceptionVectorKind::General, insn_pc, in_delay_slot, 0);
    }

    /// Enter architectural MIPS III exception with explicit vector kind and `Cause.CE`.
    #[inline]
    pub fn raise_exception_full(
        &mut self,
        code: ExceptionCode,
        vec_kind: ExceptionVectorKind,
        insn_pc: u64,
        in_delay_slot: bool,
        cop_err: u8,
    ) {
        let vec = self
            .cop0
            .enter_exception(code, vec_kind, insn_pc, in_delay_slot, cop_err);
        self.pc = vec;
        self.in_delay_slot = false;
        self.delay_slot_pc = 0;
        self.ll_bit = false;
        self.halted = false;
    }

    /// Check and service a pending unmasked interrupt when not inside a branch delay slot.
    ///
    /// Returns `true` if an interrupt exception was taken (consuming 1 cycle).
    #[inline]
    pub(crate) fn check_pending_interrupt<B: BusVr4300>(&mut self, bus: &mut B) -> bool {
        if !self.in_delay_slot && self.cop0.interrupt_pending(bus.external_irq_mask()) {
            let pc = self.pc;
            self.raise_exception(ExceptionCode::Interrupt, pc, false);
            self.advance_cycles(1);
            true
        } else {
            false
        }
    }

    /// Execute one single instruction (or service a pending interrupt, or 1 idle cycle
    /// while halted) without consulting any block cache.
    pub(crate) fn step_one<B: BusVr4300>(&mut self, bus: &mut B) -> ExecResult {
        if self.halted {
            if self.cop0.interrupt_pending(bus.external_irq_mask()) {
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

        let insn_pc = self.pc;
        let in_delay_slot = self.in_delay_slot;

        // Instruction fetch alignment check (`AdEL`).
        if (insn_pc & 3) != 0 {
            self.cop0.record_bad_vaddr(insn_pc, false);
            self.raise_exception(ExceptionCode::AddressErrorLoad, insn_pc, in_delay_slot);
            self.advance_cycles(1);
            return ExecResult::control(false);
        }

        // Virtual-to-physical translation for instruction fetch.
        let tr = match self.cop0.translate(insn_pc, AccessType::Fetch) {
            Ok(t) => t,
            Err(fault) => {
                self.cop0.record_bad_vaddr(fault.vaddr, fault.update_entry_hi);
                self.raise_exception_full(
                    fault.code,
                    fault.vector,
                    insn_pc,
                    in_delay_slot,
                    0,
                );
                self.advance_cycles(1);
                return ExecResult::control(false);
            }
        };

        let raw = bus.fetch32(tr.paddr);
        let op = decode_vr4300(raw);
        execute_op(self, bus, op)
    }
}

/// Clean-room NEC VR4300i CPU core parameterized by static-dispatch [`BlockExecutor`]
/// (defaulting to Stage 1 [`DecodedBlockCache`]).
///
/// `PartialEq`/`Eq` and `serde` SaveState operate strictly on pure guest architectural
/// state ([`Vr4300State`]); ephemeral IR and JIT block caches are never serialized.
#[derive(Clone, Debug)]
pub struct CpuVr4300<E: BlockExecutor = DecodedBlockCache> {
    state: Vr4300State,
    executor: E,
}

impl<E: BlockExecutor> PartialEq for CpuVr4300<E> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.state == other.state
    }
}

impl<E: BlockExecutor> Eq for CpuVr4300<E> {}

impl<E: BlockExecutor> Default for CpuVr4300<E> {
    fn default() -> Self {
        Self::with_executor(E::default())
    }
}

#[cfg(feature = "serde")]
impl<E: BlockExecutor> serde::Serialize for CpuVr4300<E> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.state.serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de, E: BlockExecutor> serde::Deserialize<'de> for CpuVr4300<E> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let state = Vr4300State::deserialize(deserializer)?;
        Ok(Self {
            state,
            executor: E::default(),
        })
    }
}

impl CpuVr4300<DecodedBlockCache> {
    /// Construct a new VR4300i CPU with Stage 1 [`DecodedBlockCache`].
    pub fn new() -> Self {
        Self::with_executor(DecodedBlockCache::new())
    }
}

impl<E: BlockExecutor> CpuVr4300<E> {
    /// Construct a new VR4300i CPU with a custom [`BlockExecutor`] backend.
    pub fn with_executor(executor: E) -> Self {
        Self {
            state: Vr4300State::new(),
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
    pub const fn state(&self) -> &Vr4300State {
        &self.state
    }

    /// Mutable reference to pure guest architectural state.
    #[inline]
    pub fn state_mut(&mut self) -> &mut Vr4300State {
        &mut self.state
    }

    /// Read 64-bit GPR `r` (`0..=31`; `$zero` always `0`).
    #[inline]
    pub const fn gpr(&self, r: usize) -> u64 {
        self.state.read_gpr(r as u8)
    }

    /// Write 64-bit GPR `r` (`0..=31`; writes to `$zero` are ignored).
    #[inline]
    pub fn set_gpr(&mut self, r: usize, val: u64) {
        self.state.write_gpr(r as u8, val);
    }

    /// Current 64-bit virtual Program Counter (`PC`).
    #[inline]
    pub const fn pc(&self) -> u64 {
        self.state.pc
    }

    /// Set 64-bit virtual Program Counter (`PC`) and clear any pending branch delay slot.
    #[inline]
    pub fn set_pc(&mut self, pc: u64) {
        self.state.pc = pc;
        self.state.in_delay_slot = false;
        self.state.delay_slot_pc = 0;
    }

    /// Set 32-bit sign-extended Program Counter (e.g., `0x8000_0400` -> `0xFFFF_FFFF_8000_0400`).
    #[inline]
    pub fn set_pc32(&mut self, pc: u32) {
        self.set_pc(sext32(pc));
    }

    /// 64-bit `HI` register.
    #[inline]
    pub const fn hi(&self) -> u64 {
        self.state.hi
    }

    /// Set 64-bit `HI` register.
    #[inline]
    pub fn set_hi(&mut self, val: u64) {
        self.state.hi = val;
    }

    /// 64-bit `LO` register.
    #[inline]
    pub const fn lo(&self) -> u64 {
        self.state.lo
    }

    /// Set 64-bit `LO` register.
    #[inline]
    pub fn set_lo(&mut self, val: u64) {
        self.state.lo = val;
    }

    /// True if currently executing inside a branch delay slot.
    #[inline]
    pub const fn in_delay_slot(&self) -> bool {
        self.state.in_delay_slot
    }

    /// Target 64-bit PC of the pending branch delay slot.
    #[inline]
    pub const fn delay_slot_pc(&self) -> u64 {
        self.state.delay_slot_pc
    }

    /// True if halted.
    #[inline]
    pub const fn halted(&self) -> bool {
        self.state.halted
    }

    /// Set halted state directly.
    #[inline]
    pub fn set_halted(&mut self, halted: bool) {
        self.state.halted = halted;
    }

    /// Total elapsed PClock cycles.
    #[inline]
    pub const fn cycles(&self) -> u64 {
        self.state.cycles
    }

    /// Set total elapsed PClock cycles.
    #[inline]
    pub fn set_cycles(&mut self, cycles: u64) {
        self.state.cycles = cycles;
    }

    /// Immutable reference to COP0 state (registers + 32-entry TLB + cache tags).
    #[inline]
    pub const fn cop0(&self) -> &Cop0State {
        &self.state.cop0
    }

    /// Mutable reference to COP0 state.
    #[inline]
    pub fn cop0_mut(&mut self) -> &mut Cop0State {
        &mut self.state.cop0
    }

    /// Immutable reference to COP1 FPU state.
    #[inline]
    pub const fn cop1(&self) -> &FpuState {
        &self.state.cop1
    }

    /// Mutable reference to COP1 FPU state.
    #[inline]
    pub fn cop1_mut(&mut self) -> &mut FpuState {
        &mut self.state.cop1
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

    /// Invalidate cached/compiled basic blocks on the physical 4 KiB page containing `phys_addr`.
    #[inline]
    pub fn invalidate_page(&mut self, phys_addr: u32) {
        self.executor.invalidate_page(phys_addr);
    }

    /// Invalidate all cached/compiled basic blocks (e.g., on DMA into RDRAM or TLB change).
    #[inline]
    pub fn invalidate_all(&mut self) {
        self.executor.invalidate_all();
    }

    /// Execute one single instruction via direct decode/execute, maintaining
    /// cache coherence for self-modifying stores, TLB writes, and `CACHE` I-cache ops.
    #[inline]
    pub fn step<B: BusVr4300>(&mut self, bus: &mut B) -> u32 {
        let prev_icache = self.state.icache_epoch;
        let prev_tlb = self.state.cop0.tlb_epoch;
        let res = self.state.step_one(bus);
        if let Some(span) = res.store {
            let p0 = span.first_paddr & PAGE_MASK;
            let p1 = span.last_paddr & PAGE_MASK;
            self.executor.invalidate_page(p0);
            if p1 != p0 {
                self.executor.invalidate_page(p1);
            }
        }
        if self.state.icache_epoch != prev_icache || self.state.cop0.tlb_epoch != prev_tlb {
            self.executor.invalidate_all();
        }
        res.cycles
    }

    /// Execute basic blocks via [`BlockExecutor`] until at least `max_cycles`
    /// have elapsed or [`BusVr4300::should_yield`] fires.
    #[inline]
    pub fn step_block<B: BusVr4300>(&mut self, bus: &mut B, max_cycles: u32) -> u32 {
        self.executor
            .execute_block(&mut self.state, bus, max_cycles)
    }

    /// Execute basic blocks using an external [`BlockExecutor`] instance.
    #[inline]
    pub fn step_with_executor<B: BusVr4300, X: BlockExecutor>(
        &mut self,
        executor: &mut X,
        bus: &mut B,
        max_cycles: u32,
    ) -> u32 {
        executor.execute_block(&mut self.state, bus, max_cycles)
    }

    /// Capture a side-effect-free [`Vr4300Trace`] snapshot before executing `PC`.
    pub fn trace_snapshot<B: BusVr4300>(&self, bus: &B) -> Vr4300Trace {
        let pc = self.state.pc;
        let paddr = if (pc & 3) == 0 {
            self.state
                .cop0
                .translate(pc, AccessType::Fetch)
                .ok()
                .map(|t| t.paddr)
        } else {
            None
        };
        let opcode = paddr.map_or(0, |p| bus.peek32(p));
        Vr4300Trace {
            pc,
            paddr,
            opcode,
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
    pub fn save_state(&self) -> Vr4300State {
        self.state.clone()
    }

    /// Restore pure guest architectural state and invalidate all block caches.
    #[inline]
    pub fn load_state(&mut self, state: Vr4300State) {
        self.state = state;
        self.executor.invalidate_all();
    }
}
