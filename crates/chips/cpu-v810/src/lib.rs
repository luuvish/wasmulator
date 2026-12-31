// SPDX-License-Identifier: MIT
//! Clean-room Tier 1 **NEC V810 (NVC)** 32-bit RISC CPU crate (`wasmulator-cpu-v810`)
//! for **Nintendo Virtual Boy** (`sys-vb` @ `20.0 MHz`).
//!
//! Designed for bit-exact determinism and high native/WebAssembly performance:
//! - Pure `#![cfg_attr(not(feature = "std"), no_std)]`, `#![forbid(unsafe_code)]`,
//!   zero `dyn` in hot execution loops.
//! - **Complete NEC V810 (NVC) 32-Bit RISC ISA (16-bit Formats I–III & 32-bit Formats IV–VII)**:
//!   - 32 × 32-bit GPRs (`r0` hardwired `0`), 32-bit halfword-aligned `PC` (reset `0xFFFF_FFF0`),
//!     and System Registers (`EIPC`, `EIPSW`, `FEPC`, `FEPSW`, `ECR`, `PSW`, `PIR = 0x0000_5346`,
//!     `TKCW = 0x0000_00E0`, `CHCW`, `ADTRE`).
//!   - All integer ALU, shift, multiply/divide, conditional branch (`Bcond` 16 conditions),
//!     `SETF`, `JMP`/`JR`/`JAL`, `LD.*`/`ST.*`/`IN.*`/`OUT.*`/`CAXI`, `LDSR`/`STSR`,
//!     `TRAP`/`RETI`/`HALT`/`SEI`/`CLI`.
//!   - **All 12 Bitstring Instructions** (`opcode 0x1F`: `SCH0BSU`, `SCH0BSD`, `SCH1BSU`,
//!     `SCH1BSD`, `ORBSU`, `ANDBSU`, `XORBSU`, `MOVBSU`, `ORNBSU`, `ANDNBSU`, `XORNBSU`,
//!     `NOTBSU`) with exact `r26..r30`, `PSW.Z`, and mid-instruction interruptibility.
//!   - **Bit-Exact Pure-Integer IEEE-754 Single-Precision FPU** (`opcode 0x3E`: `CMPF.S`,
//!     `CVT.WS`, `CVT.SW`, `ADDF.S`, `SUBF.S`, `MULF.S`, `DIVF.S`, `TRNC.SW`) with exact
//!     sticky `FPR`/`FUD`/`FOV`/`FZD`/`FIV`/`FRO` flags and FPU exception trapping.
//!   - **Nintendo Virtual Boy Extended Opcodes** (`0x3E`: `XB`, `XH`, `REV`, `MPYHW`).
//!   - **1 KiB Direct-Mapped Instruction Cache** (`CHCW`, `128` entries × `8` bytes / 2 subblocks)
//!     and exact exception/NMI/IRQ priority (`PSW.ID`, `PSW.EP`, `PSW.NP`, `PSW.I3..I0`).
//! - **Stage 1 Decoded IR Superblock Cache ([`V810BlockCache`])**: direct-mapped pre-decoded
//!   IR cache with O(1) 4 KiB SMC page invalidation and 100% state/cycle parity against
//!   [`V810Interpreter`].
//! - **Disassembler** ([`disassemble_at`], [`disassemble`]) and compact deterministic `serde`
//!   [`V810Snapshot`] (excluding host block caches).

#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]

#[cfg(feature = "alloc")]
extern crate alloc;

pub mod bitstring;
pub mod cache;
pub mod disasm;
pub mod exec;
pub mod fpu;
pub mod ir;
pub mod state;

pub use cache::{
    decode_block_at, BlockExecutor, DecodedBlock, DecodedBlockCache, InterpreterExecutor,
    V810BlockCache, V810Interpreter, MAX_BLOCK_OPS, PAGE_MASK, PAGE_SHIFT,
};
pub use disasm::{
    disassemble, disassemble_at, disassemble_halfwords, fmt_v810, DisassembledInstruction,
    BCOND_NAMES, GPR_NAMES, SETF_COND_NAMES, SYS_REG_NAMES,
};
pub use exec::execute_op;
pub use fpu::{FpuOutcome, FpuTrap};
pub use ir::{
    bs_subop, decode_v810, ext_subop, is_32bit_opcode, DecodedOp, ExecResult, OpKind, StoreSpan,
    FLAG_STORE, FLAG_TERMINATOR,
};
pub use state::{
    chcw_bit, ecode, irq_ecode, irq_vector, psw_bit, reg, sys_reg, vec_addr, ICacheEntry,
    V810ICache, V810State, CPU_CLOCK_HZ, DEFAULT_PIR, DEFAULT_TKCW, ICACHE_ENTRIES,
    ICACHE_LINE_BYTES, ICACHE_SIZE_BYTES,
};

/// Compact deterministic SaveState snapshot of NEC V810 architectural state
/// (strictly excludes host Stage 1 decoded block caches).
pub type V810Snapshot = V810State;

/// Type alias for Stage 1 NEC V810 CPU with [`V810BlockCache`].
pub type V810Cpu = CpuV810<V810BlockCache>;

/// Memory access width passed to [`V810Bus::wait_cycles`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum AccessWidth {
    /// 8-bit byte access (`LD.B`/`ST.B`/`IN.B`/`OUT.B`).
    Byte = 1,
    /// 16-bit halfword access (`LD.H`/`ST.H`/`IN.H`/`OUT.H`).
    Halfword = 2,
    /// 32-bit word access (`LD.W`/`ST.W`/`IN.W`/`OUT.W`/`CAXI`/Bitstring).
    Word = 4,
}

/// Static-dispatch 32-bit linear little-endian memory, I/O, wait-state, and interrupt
/// bus for NEC V810 (NVC).
///
/// Implementing this trait directly on a concrete system bus (`sys-vb`) eliminates
/// virtual dispatch (`dyn`) and allows Fastmem / VIP / VSU / WRAM routing to inline
/// directly into [`CpuV810::step`] and [`CpuV810::step_block`].
pub trait V810Bus {
    /// Read an 8-bit byte from 32-bit linear address `addr`.
    fn read8(&mut self, addr: u32) -> u8;

    /// Read a 16-bit little-endian halfword from `addr` (CPU clears bit 0).
    fn read16(&mut self, addr: u32) -> u16;

    /// Read a 32-bit little-endian word from `addr` (CPU clears bits 1..0).
    fn read32(&mut self, addr: u32) -> u32;

    /// Write an 8-bit byte to `addr`.
    fn write8(&mut self, addr: u32, val: u8);

    /// Write a 16-bit little-endian halfword to `addr` (CPU clears bit 0).
    fn write16(&mut self, addr: u32, val: u16);

    /// Write a 32-bit little-endian word to `addr` (CPU clears bits 1..0).
    fn write32(&mut self, addr: u32, val: u32);

    /// Side-effect-free 16-bit little-endian code read used by instruction fetch,
    /// block decoding, tracing, and disassemblers (`addr` has bit 0 cleared).
    fn peek16(&self, addr: u32) -> u16;

    /// Side-effect-free 32-bit little-endian read used for 1 KiB I-Cache subblock
    /// refills (defaults to two little-endian [`V810Bus::peek16`] reads).
    #[inline]
    fn peek32(&self, addr: u32) -> u32 {
        let aligned = addr & !3;
        let lo = u32::from(self.peek16(aligned));
        let hi = u32::from(self.peek16(aligned.wrapping_add(2)));
        lo | (hi << 16)
    }

    /// I/O-space byte read (`IN.B`); defaults to [`V810Bus::read8`].
    #[inline]
    fn in8(&mut self, addr: u32) -> u8 {
        self.read8(addr)
    }

    /// I/O-space halfword read (`IN.H`); defaults to [`V810Bus::read16`].
    #[inline]
    fn in16(&mut self, addr: u32) -> u16 {
        self.read16(addr)
    }

    /// I/O-space word read (`IN.W`); defaults to [`V810Bus::read32`].
    #[inline]
    fn in32(&mut self, addr: u32) -> u32 {
        self.read32(addr)
    }

    /// I/O-space byte write (`OUT.B`); defaults to [`V810Bus::write8`].
    #[inline]
    fn out8(&mut self, addr: u32, val: u8) {
        self.write8(addr, val);
    }

    /// I/O-space halfword write (`OUT.H`); defaults to [`V810Bus::write16`].
    #[inline]
    fn out16(&mut self, addr: u32, val: u16) {
        self.write16(addr, val);
    }

    /// I/O-space word write (`OUT.W`); defaults to [`V810Bus::write32`].
    #[inline]
    fn out32(&mut self, addr: u32, val: u32) {
        self.write32(addr, val);
    }

    /// Extra wait-state cycles for a data memory access at `addr`. Defaults to `0`.
    #[inline]
    fn wait_cycles(&self, _addr: u32, _width: AccessWidth, _is_write: bool) -> u32 {
        0
    }

    /// Extra wait-state cycles for an uncached instruction fetch or 1 KiB I-Cache
    /// subblock refill at `addr`. Defaults to `0`.
    #[inline]
    fn fetch_wait_cycles(&self, _addr: u32) -> u32 {
        0
    }

    /// Highest-priority pending maskable hardware interrupt `(level 0..=15, vector_addr)`.
    ///
    /// Canonical NEC V810 vector is [`irq_vector`]`(level)` (`0xFFFF_FE00 | (level << 4)`).
    /// Return `None` when no maskable interrupt is pending.
    #[inline]
    fn pending_irq(&self) -> Option<(u8, u32)> {
        None
    }

    /// Hook invoked when the CPU accepts a maskable hardware interrupt.
    #[inline]
    fn acknowledge_irq(&mut self, _level: u8, _vector: u32) {}

    /// External Non-Maskable Interrupt (`NMI`) assertion state.
    #[inline]
    fn nmi_pending(&self) -> bool {
        false
    }

    /// Hook invoked when the CPU accepts an NMI.
    #[inline]
    fn acknowledge_nmi(&mut self) {}

    /// Account for `cycles` spent idling in `HALT`.
    #[inline]
    fn idle_cycles(&mut self, _cycles: u32) {}

    /// Query whether the bus requests an immediate early break out of [`CpuV810::step_block`].
    #[inline]
    fn should_yield(&self) -> bool {
        false
    }

    /// Canonical 4 KiB page address for self-modifying code (SMC) block invalidation.
    ///
    /// Systems with aliased/mirrored writable RAM regions (e.g., Virtual Boy's 27-bit
    /// bus mirroring `64 KiB` WRAM across `$0500_0000..$05FF_FFFF`) override this so
    /// writes through any mirror invalidate cached blocks executing from any alias.
    #[inline]
    fn canonical_smc_page(&self, addr: u32) -> u32 {
        addr & PAGE_MASK
    }

    /// Optional hook called immediately before a data store (`ST.*`/`OUT.*`) with the
    /// CPU's current elapsed cycle timestamp, allowing cycle-sensitive peripherals
    /// (such as the Virtual Boy VSU) to catch up lazily before mutating audio state.
    #[inline(always)]
    fn on_store_cycles(&mut self, _cycles: u64) {}
}

/// Side-effect-free trace snapshot captured immediately before executing an instruction.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct V810Trace {
    /// Current halfword-aligned `PC`.
    pub pc: u32,
    /// First 16-bit instruction halfword at `PC`.
    pub hw0: u16,
    /// Second 16-bit instruction halfword at `PC + 2` (`0` for 16-bit instructions).
    pub hw1: u16,
    /// General-purpose registers `r0..r31`.
    pub gpr: [u32; 32],
    /// Program Status Word (`PSW`).
    pub psw: u32,
    /// Exception Cause Register (`ECR`).
    pub ecr: u32,
    /// Cache Control Word (`CHCW`).
    pub chcw: u32,
    /// True if currently halted.
    pub halted: bool,
    /// Elapsed CPU cycles before executing this instruction.
    pub cycles: u64,
}

/// Clean-room NEC V810 (NVC) 32-bit RISC CPU core parameterized by static-dispatch
/// [`BlockExecutor`] (defaulting to [`V810BlockCache`]).
///
/// `PartialEq`/`Eq` and `serde` SaveState operate strictly on guest architectural state
/// ([`V810State`] / [`V810Snapshot`]); host decoded block caches are never serialized and
/// rebuild transparently after restore.
#[derive(Clone, Debug)]
pub struct CpuV810<E: BlockExecutor = V810BlockCache> {
    state: V810State,
    executor: E,
}

impl<E: BlockExecutor> PartialEq for CpuV810<E> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.state == other.state
    }
}

impl<E: BlockExecutor> Eq for CpuV810<E> {}

impl<E: BlockExecutor> Default for CpuV810<E> {
    fn default() -> Self {
        Self::with_executor(E::default())
    }
}

#[cfg(feature = "serde")]
impl<E: BlockExecutor> serde::Serialize for CpuV810<E> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.state.serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de, E: BlockExecutor> serde::Deserialize<'de> for CpuV810<E> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let state = V810State::deserialize(deserializer)?;
        Ok(Self {
            state,
            executor: E::default(),
        })
    }
}

impl CpuV810<V810BlockCache> {
    /// Construct a new NEC V810 CPU with the Stage 1 [`V810BlockCache`].
    pub fn new() -> Self {
        Self::with_executor(V810BlockCache::new())
    }
}

impl CpuV810<V810Interpreter> {
    /// Construct a new NEC V810 CPU running pure single-step [`V810Interpreter`].
    pub fn new_interpreter() -> Self {
        Self::with_executor(V810Interpreter)
    }
}

impl<E: BlockExecutor> CpuV810<E> {
    /// Construct a new NEC V810 CPU with a custom [`BlockExecutor`] backend.
    pub fn with_executor(executor: E) -> Self {
        Self {
            state: V810State::new(),
            executor,
        }
    }

    /// Reset CPU guest state to power-on defaults (`PC = 0xFFFF_FFF0`, `PSW = 0x0000_8000`)
    /// and invalidate all cached blocks.
    pub fn reset(&mut self) {
        self.state.reset();
        self.executor.invalidate_all();
    }

    // ---- Architectural State & Register Accessors ----

    /// Immutable reference to pure guest architectural state.
    #[inline]
    pub const fn state(&self) -> &V810State {
        &self.state
    }

    /// Mutable reference to pure guest architectural state.
    #[inline]
    pub fn state_mut(&mut self) -> &mut V810State {
        &mut self.state
    }

    /// Read GPR `r` (`0..=31`; `r0` always returns `0`).
    #[inline]
    pub const fn gpr(&self, r: usize) -> u32 {
        self.state.read_gpr(r as u8)
    }

    /// Write GPR `r` (`0..=31`; writes to `r0` are ignored).
    #[inline]
    pub fn set_gpr(&mut self, r: usize, val: u32) {
        self.state.write_gpr(r as u8, val);
    }

    /// Current Program Counter (`PC`, always halfword-aligned).
    #[inline]
    pub const fn pc(&self) -> u32 {
        self.state.pc
    }

    /// Set Program Counter (`PC`, masked to halfword alignment `pc & !1`).
    #[inline]
    pub fn set_pc(&mut self, pc: u32) {
        self.state.set_pc(pc);
    }

    /// Program Status Word (`PSW`).
    #[inline]
    pub const fn psw(&self) -> u32 {
        self.state.psw
    }

    /// Set Program Status Word (`PSW`, masked to architectural bits).
    #[inline]
    pub fn set_psw(&mut self, psw: u32) {
        self.state.set_psw(psw);
    }

    /// Read System Register `reg_id` (`sys_reg::*`).
    #[inline]
    pub const fn sys_reg(&self, reg_id: u8) -> u32 {
        self.state.read_sys_reg(reg_id)
    }

    /// Write System Register `reg_id` (`sys_reg::*`), invalidating block caches if `CHCW` changed.
    #[inline]
    pub fn set_sys_reg(&mut self, reg_id: u8, val: u32) {
        if self.state.write_sys_reg(reg_id, val) {
            self.executor.invalidate_all();
        }
    }

    /// True if currently halted (`HALT` or fatal triple exception).
    #[inline]
    pub const fn halted(&self) -> bool {
        self.state.halted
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

    /// Immutable reference to the 1 KiB hardware instruction cache.
    #[inline]
    pub const fn icache(&self) -> &V810ICache {
        &self.state.icache
    }

    /// Mutable reference to the 1 KiB hardware instruction cache.
    #[inline]
    pub fn icache_mut(&mut self) -> &mut V810ICache {
        &mut self.state.icache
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

    // ---- Execution, Coherence & SaveState Snapshots ----

    /// Invalidate decoded blocks on the 4 KiB page containing `page_addr` (for external DMA / SMC).
    #[inline]
    pub fn invalidate_page(&mut self, page_addr: u32) {
        self.executor.invalidate_page(page_addr);
    }

    /// Invalidate all decoded host blocks.
    #[inline]
    pub fn invalidate_all(&mut self) {
        self.executor.invalidate_all();
    }

    /// Flush the hardware 1 KiB I-Cache and invalidate all decoded host blocks.
    #[inline]
    pub fn flush_icache(&mut self) {
        self.state.icache.clear_all();
        self.executor.invalidate_all();
    }

    /// Execute one architectural NEC V810 instruction via the reference single-step path,
    /// maintaining Stage 1 block-cache coherence for stores and `CHCW` writes.
    #[inline]
    pub fn step<B: V810Bus>(&mut self, bus: &mut B) -> u32 {
        let res = self.state.step_one(bus);
        if let Some(span) = res.store {
            let p0 = span.first_addr & PAGE_MASK;
            let p1 = span.last_addr & PAGE_MASK;
            if p0 == p1 {
                self.executor.invalidate_page(bus.canonical_smc_page(p0));
            } else if p1 > p0 && (((p1 - p0) >> PAGE_SHIFT) + 1) <= 16 {
                let mut p = p0;
                while p <= p1 {
                    self.executor.invalidate_page(bus.canonical_smc_page(p));
                    match p.checked_add(1u32 << PAGE_SHIFT) {
                        Some(next) => p = next,
                        None => break,
                    }
                }
            } else {
                self.executor.invalidate_all();
            }
        }
        if res.chcw_changed {
            self.executor.invalidate_all();
        }
        res.cycles
    }

    /// Execute basic blocks via [`BlockExecutor`] until at least `max_cycles` have elapsed
    /// or [`V810Bus::should_yield`] requests an early exit.
    #[inline]
    pub fn step_block<B: V810Bus>(&mut self, bus: &mut B, max_cycles: u32) -> u32 {
        self.executor
            .execute_block(&mut self.state, bus, max_cycles)
    }

    /// Execute basic blocks using an externally owned [`BlockExecutor`].
    #[inline]
    pub fn step_with_executor<B: V810Bus, X: BlockExecutor>(
        &mut self,
        executor: &mut X,
        bus: &mut B,
        max_cycles: u32,
    ) -> u32 {
        executor.execute_block(&mut self.state, bus, max_cycles)
    }

    /// Capture a side-effect-free [`V810Trace`] snapshot before executing `PC`.
    pub fn trace_snapshot<B: V810Bus>(&self, bus: &B) -> V810Trace {
        let pc = self.state.pc & !1;
        let hw0 = self.state.peek_code16(bus, pc);
        let hw1 = if is_32bit_opcode(hw0) {
            self.state.peek_code16(bus, pc.wrapping_add(2))
        } else {
            0
        };
        V810Trace {
            pc,
            hw0,
            hw1,
            gpr: self.state.gpr,
            psw: self.state.psw,
            ecr: self.state.ecr,
            chcw: self.state.chcw,
            halted: self.state.halted,
            cycles: self.state.cycles,
        }
    }

    /// Capture a deterministic [`V810Snapshot`] (excluding host block caches).
    #[inline]
    pub fn snapshot(&self) -> V810Snapshot {
        self.state.clone()
    }

    /// Restore a [`V810Snapshot`] and invalidate all host decoded block caches.
    #[inline]
    pub fn restore_snapshot(&mut self, snapshot: V810Snapshot) {
        self.state = snapshot;
        self.executor.invalidate_all();
    }

    /// Alias for [`CpuV810::snapshot`] matching sibling CPU crates.
    #[inline]
    pub fn save_state(&self) -> V810State {
        self.snapshot()
    }

    /// Alias for [`CpuV810::restore_snapshot`] matching sibling CPU crates.
    #[inline]
    pub fn load_state(&mut self, state: V810State) {
        self.restore_snapshot(state);
    }
}
