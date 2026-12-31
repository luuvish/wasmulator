// SPDX-License-Identifier: MIT
//! Clean-room Tier 1 **Hitachi SH-2 (SH7604)** CPU crate (`wasmulator-cpu-sh2`),
//! shared by both **Sega Saturn** (`sys-saturn` @ `28.636 MHz`) and **Sega 32X**
//! (`sys-32x` @ `23.011 MHz`).
//!
//! Designed for deterministic accuracy and high-clock dual-CPU native/WebAssembly speed:
//! - `#![cfg_attr(not(feature = "std"), no_std)]`, `#![forbid(unsafe_code)]`, zero `dyn`
//!   in hot loops, lean binary footprint (zero FPU/MMU bloat for `wasmulator-32x.wasm`).
//! - **Complete SH7604 16-bit Big-Endian RISC ISA**: `R0..R15`, `SR`, `GBR`, `VBR`,
//!   `MACH`, `MACL`, `PR`, `PC`; all ALU, shift/rotate, sign/zero extend, byte/word swap,
//!   `MULU.W`/`MULS.W`/`MUL.L`/`DMULU.L`/`DMULS.L`/`MAC.W`/`MAC.L` (with `S` saturation),
//!   `DIV0S`/`DIV0U`/`DIV1` (Renesas spec capturing `R[m]` before shifting `R[n]`),
//!   atomic `TAS.B`, delayed branches (`BRA`/`BSR`/`BRAF`/`BSRF`/`JMP`/`JSR`/`RTS`/
//!   `RTE` committing `SR` AFTER delay-slot execution, `BT/S`/`BF/S`), `BT`/`BF`,
//!   `TRAPA`, `SLEEP`, `LDC`/`STC`/`LDS`/`STS`, and exact SH-2 cycle counts.
//! - **Complete SH7604 On-Chip Peripherals (`0xFFFF_FE00..=0xFFFF_FFFF` & Cache Areas)**:
//!   - `DIVU` 32/32 & 64/32 signed hardware divider with `OVF`/`OVFIE` & `VCRDIV`
//!   - `4 KiB` 4-way/2-way unified cache + `2 KiB` Cache-as-RAM scratchpad
//!     (`0xC000_0000..=0xC000_07FF`), `CCR`, associative purge, address/data arrays,
//!     and cache-through (`0x2000_0000..=0x3FFF_FFFF`) coherence
//!   - 2-channel `DMAC` (auto-request + external `DREQ0`/`DREQ1`, 1/2/4/16-byte units, `TE` IRQ)
//!   - `FRT` (`OCRA`/`OCRB`, `CCLRA`, ÷8/÷32/÷128, `trigger_fti()` Master↔Slave sync),
//!     `WDT`, `SCI`, `INTC` (external explicit + autovector IRL & NMI), and `BSC`
//! - **4-Way Execution Engine & Exact SMC Cache**:
//!   - [`Sh2Interpreter`] — exact single-instruction reference executor
//!   - Stage 1 [`DecodedBlockCache`] — pre-decoded IR superblock cache with exact
//!     non-colliding page/sub-page SMC invalidation
//!   - Stage 2A `Sh2WasmJitBackend` (`jit-wasm` / `wasm-jit`) — `wasmulator-jit-wasm`
//!   - Stage 2B `Sh2NativeJitBackend` (`native-jit`) — Cranelift `x86_64`/`aarch64` JIT.

#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]

#[cfg(feature = "alloc")]
extern crate alloc;

pub mod cache;
pub mod disasm;
pub mod ir;
pub mod isa;
#[cfg(feature = "jit-wasm")]
pub mod jit_lower;
#[cfg(feature = "native-jit")]
pub mod native_jit;
pub mod periph;
pub mod sh2_cache;
#[cfg(feature = "jit-wasm")]
pub mod wasm_jit;

pub use cache::{
    decode_block_at, BlockExecutor, DecodedBlock, DecodedBlockCache, InterpreterExecutor,
    Sh2Interpreter, MAX_BLOCK_OPS, PAGE_MASK, PAGE_SHIFT, SUBPAGE_MASK, SUBPAGE_SHIFT,
};
#[cfg(feature = "alloc")]
pub use disasm::disassemble;
pub use disasm::{disasm_sh2, disassemble_at, disassemble_word, DisassembledInstruction};
pub use ir::{ctrl_reg, sys_reg, DecodedOp, ExecResult, OpKind, StoreSpan};
pub use isa::{decode_sh2, execute_op};
#[cfg(feature = "jit-wasm")]
pub use jit_lower::{jit_ctx_off, lower_sh2_block_to_ir, SH2_JIT_LAYOUT};
#[cfg(feature = "native-jit")]
pub use native_jit::{Sh2NativeJitBackend, Sh2NativeJitStats};
pub use periph::{
    BscState, DivuState, DmacChannel, DmacState, FrtState, IntcState, IrqSource, OnChipPeripherals,
    PendingIrq, SciState, WdtState,
};
pub use sh2_cache::{
    ccr_bit, CacheSetMeta, Sh2Cache, CACHE_DATA_SIZE, CACHE_LINE_BYTES, CACHE_SETS, CACHE_WAYS,
    SCRATCHPAD_SIZE,
};
#[cfg(feature = "jit-wasm")]
pub use wasm_jit::{
    compile_block_to_wasm, execute_ir_reference, Sh2WasmJitBackend, Sh2WasmJitStats,
};

use crate::cache::translate_fetch_pc;
use crate::isa::{
    read_addr16, read_addr32, read_addr8, service_external_dma_inner,
    service_external_dma_unit_inner, write_addr16, write_addr32, write_addr8,
};

/// Canonical SH-2 general-purpose register indices (`R0..R15`).
pub mod reg {
    pub const R0: usize = 0;
    pub const R1: usize = 1;
    pub const R2: usize = 2;
    pub const R3: usize = 3;
    pub const R4: usize = 4;
    pub const R5: usize = 5;
    pub const R6: usize = 6;
    pub const R7: usize = 7;
    pub const R8: usize = 8;
    pub const R9: usize = 9;
    pub const R10: usize = 10;
    pub const R11: usize = 11;
    pub const R12: usize = 12;
    pub const R13: usize = 13;
    pub const R14: usize = 14;
    /// Stack Pointer (`R15`).
    pub const SP: usize = 15;
    pub const R15: usize = 15;
}

/// SH-2 Status Register (`SR`) bit definitions (`0x0000_03F3`).
pub mod sr_bit {
    /// True/False condition & carry/borrow flag (`bit 0`).
    pub const T: u32 = 1 << 0;
    /// Saturation mode for `MAC.W` / `MAC.L` (`bit 1`).
    pub const S: u32 = 1 << 1;
    /// Interrupt Mask level `I3..I0` (`bits 7..=4`).
    pub const IMASK_SHIFT: u32 = 4;
    pub const IMASK_MASK: u32 = 0xF << 4;
    /// Divide step state `Q` (`bit 8`).
    pub const Q: u32 = 1 << 8;
    /// Divide step state `M` (`bit 9`).
    pub const M: u32 = 1 << 9;
    /// Architectural writable/valid SH-2 `SR` bitmask (`0x0000_03F3`).
    pub const VALID_MASK: u32 = 0x0000_03F3;
    /// Power-on reset `SR` value (`IMASK = 0xF`, `T = S = Q = M = 0`).
    pub const RESET: u32 = 0x0000_00F0;
}

/// Standard SH7604 exception vector indices (`handler = VBR + vec * 4`).
pub mod vec_num {
    pub const POWER_ON_RESET_PC: u8 = 0;
    pub const POWER_ON_RESET_SP: u8 = 1;
    pub const MANUAL_RESET_PC: u8 = 2;
    pub const MANUAL_RESET_SP: u8 = 3;
    pub const ILLEGAL_INSN: u8 = 4;
    pub const SLOT_ILLEGAL_INSN: u8 = 6;
    pub const CPU_ADDR_ERROR: u8 = 9;
    pub const DMA_ADDR_ERROR: u8 = 10;
    pub const NMI: u8 = 11;
    pub const USER_BREAK: u8 = 12;
}

/// Type alias for Stage 1 Hitachi SH-2 CPU (`DecodedBlockCache`).
pub type Sh2Cpu = CpuSh2<DecodedBlockCache>;

/// Type alias for Stage 2A Hitachi SH-2 CPU (`Sh2WasmJitBackend` with `EmbeddedWasmRunner`).
#[cfg(feature = "jit-wasm")]
pub type Sh2WasmJitCpu = CpuSh2<Sh2WasmJitBackend<wasmulator_jit_wasm::EmbeddedWasmRunner>>;

/// Type alias for Stage 2B Native Cranelift JIT Hitachi SH-2 CPU (`Sh2NativeJitBackend`).
#[cfg(feature = "native-jit")]
pub type Sh2NativeJitCpu = CpuSh2<Sh2NativeJitBackend>;

/// Static-dispatch 29-bit physical-address Big-Endian external memory, DMAC,
/// and interrupt bus for Hitachi SH-2 (SH7604).
///
/// On-chip SH7604 resources (`4 KiB` cache / `2 KiB` scratchpad `0xC000_0000..`,
/// associative purge `0x4000_0000..`, address array `0x6000_0000..`, and on-chip
/// `DIVU`/`DMAC`/`FRT`/`WDT`/`SCI`/`INTC`/`BSC` registers `0xFFFF_FE00..=0xFFFF_FFFF`)
/// are handled internally by [`Sh2State`]; external physical addresses
/// (`0x0000_0000..=0x1FFF_FFFF`) route statically to this trait with zero `dyn`.
pub trait Sh2Bus {
    /// Read an 8-bit byte from external 29-bit physical address `addr`.
    fn read8(&mut self, addr: u32) -> u8;

    /// Read a 16-bit Big-Endian halfword from external physical address `addr` (2-byte aligned).
    fn read16(&mut self, addr: u32) -> u16;

    /// Read a 32-bit Big-Endian word from external physical address `addr` (4-byte aligned).
    fn read32(&mut self, addr: u32) -> u32;

    /// Write an 8-bit byte to external physical address `addr`.
    fn write8(&mut self, addr: u32, val: u8);

    /// Write a 16-bit Big-Endian halfword to external physical address `addr` (2-byte aligned).
    fn write16(&mut self, addr: u32, val: u16);

    /// Write a 32-bit Big-Endian word to external physical address `addr` (4-byte aligned).
    fn write32(&mut self, addr: u32, val: u32);

    /// Side-effect-free 16-bit Big-Endian physical instruction read used by
    /// instruction fetch, block decoding, tracing, and disassemblers.
    fn read_code16(&self, addr: u32) -> u16;

    /// External IRL interrupt request `(priority 1..=15, optional_explicit_vector)`.
    ///
    /// Return `Some((level, Some(vec)))` for Saturn SCU external vector fetch,
    /// `Some((level, None))` for SH-2 autovector (`64 + (level >> 1)`, Sega 32X),
    /// or `None` when no external IRL is pending.
    #[inline]
    fn external_irq(&self) -> Option<(u8, Option<u8>)> {
        None
    }

    /// Hook invoked when SH-2 accepts an external IRL interrupt.
    #[inline]
    fn acknowledge_irq(&mut self, _level: u8, _vector: u8) {}

    /// External NMI pin assertion.
    #[inline]
    fn nmi_pending(&self) -> bool {
        false
    }

    /// Hook invoked when SH-2 accepts an NMI.
    #[inline]
    fn acknowledge_nmi(&mut self) {}

    /// External `DREQ0`/`DREQ1` pin assertion state (`ch` = `0` or `1`).
    #[inline]
    fn dreq_asserted(&self, _ch: u8) -> bool {
        false
    }

    /// Hook invoked when an external-DREQ DMAC channel (`CHCR.AR == 0`) is armed
    /// or serviced (matching Saturn SCU & Sega 32X 68k→SH-2 FIFO DMA).
    ///
    /// Return `false` if external `DREQ` is not yet asserted (leaving the DMAC
    /// channel armed with `TE == 0`), or `true` if the external device handled
    /// the transfer synchronously.
    #[inline]
    fn on_dmac_transfer(
        &mut self,
        _ch: u8,
        _sar: u32,
        _dar: u32,
        _tcr: u32,
        _unit_bytes: u32,
    ) -> bool {
        false
    }

    /// Optional hook invoked whenever guest writes a byte to SCI `TDR` (`0xFFFF_FE03`).
    #[inline]
    fn on_sci_tx(&mut self, _byte: u8) {}

    /// Account for `cycles` idle / `SLEEP` / `BRA -2; NOP` CPU cycles.
    #[inline]
    fn idle_cycles(&mut self, _cycles: u32) {}

    /// Query whether the bus requests an immediate early exit from [`CpuSh2::step_block`].
    #[inline]
    fn should_yield(&self) -> bool {
        false
    }
}

/// Misaligned memory access error returned by [`Sh2State::read_mem16`],
/// [`Sh2State::read_mem32`], [`Sh2State::write_mem16`], and [`Sh2State::write_mem32`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct AddrError;

/// Snapshot of SH-2 CPU state captured immediately before executing an instruction.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Sh2Trace {
    pub pc: u32,
    pub opcode: u16,
    pub r: [u32; 16],
    pub sr: u32,
    pub pr: u32,
    pub gbr: u32,
    pub vbr: u32,
    pub mach: u32,
    pub macl: u32,
    pub in_delay_slot: bool,
    pub delay_slot_pc: u32,
    pub cycles: u64,
}

/// Pure guest-only Hitachi SH-2 (SH7604) architectural state.
///
/// Serialized by `serde` SaveStates (never includes ephemeral Stage 1 decoded
/// block caches or Stage 2A/2B compiled JIT caches, which rebuild cleanly on load).
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Sh2State {
    /// General-purpose registers `R0..R15` (`R15` = Stack Pointer).
    pub r: [u32; 16],
    /// Program Counter (`PC`).
    pub pc: u32,
    /// Target `PC` for pending branch delay slot.
    pub delay_slot_pc: u32,
    /// True if instruction at `pc` executes in a branch delay slot.
    pub in_delay_slot: bool,
    /// Popped `SR` awaiting commit AFTER `RTE`'s delay-slot instruction executes.
    #[cfg_attr(feature = "serde", serde(default))]
    pub rte_pending_sr: Option<u32>,
    /// Status Register (`SR`, masked to `0x0000_03F3`, reset `0x0000_00F0`).
    pub sr: u32,
    /// Global Base Register (`GBR`).
    pub gbr: u32,
    /// Vector Base Register (`VBR`, reset `0x0000_0000`).
    pub vbr: u32,
    /// Multiply-and-Accumulate High (`MACH`).
    pub mach: u32,
    /// Multiply-and-Accumulate Low (`MACL`).
    pub macl: u32,
    /// Procedure Register (`PR`).
    pub pr: u32,
    /// True while halted in `SLEEP` mode awaiting an unmasked interrupt or NMI.
    pub sleeping: bool,
    /// Total elapsed SH-2 CPU clock cycles.
    pub cycles: u64,
    /// On-chip `4 KiB` unified cache + `2 KiB` Cache-as-RAM Scratchpad (`0xC000_0000..=0xC000_07FF`).
    pub cache: Sh2Cache,
    /// On-chip `DIVU`, `DMAC`, `FRT`, `WDT`, `SCI`, `INTC`, and `BSC` peripherals.
    pub periph: OnChipPeripherals,
    /// Monotonic counter bumped on `CCR.CP` or cache address-array writes to flush block caches.
    pub icache_epoch: u64,
}

impl Default for Sh2State {
    fn default() -> Self {
        Self::new()
    }
}

impl Sh2State {
    /// Nominal Sega Saturn SH-2 clock frequency (`28.63636 MHz` NTSC).
    pub const SATURN_CLOCK_HZ: u32 = 28_636_360;

    /// Nominal Sega 32X SH-2 clock frequency (`23.01136 MHz` NTSC).
    pub const MARS_32X_CLOCK_HZ: u32 = 23_011_360;

    /// Construct deterministic Master SH-2 power-on reset architectural state.
    pub const fn new() -> Self {
        Self::new_with_role(false)
    }

    /// Construct deterministic Master (`is_slave = false`) or Slave (`is_slave = true`) SH-2 state.
    pub const fn new_with_role(is_slave: bool) -> Self {
        Self {
            r: [0; 16],
            pc: 0,
            delay_slot_pc: 0,
            in_delay_slot: false,
            rte_pending_sr: None,
            sr: sr_bit::RESET,
            gbr: 0,
            vbr: 0,
            mach: 0,
            macl: 0,
            pr: 0,
            sleeping: false,
            cycles: 0,
            cache: Sh2Cache::new(),
            periph: OnChipPeripherals::new(is_slave),
            icache_epoch: 0,
        }
    }

    /// Reset all guest CPU, cache, and peripheral state while preserving Master/Slave strapping.
    pub fn reset(&mut self) {
        let is_slave = self.periph.bsc.is_slave;
        *self = Self::new_with_role(is_slave);
    }

    /// Perform architectural SH-2 power-on reset reading `(PC, SP)` from vectors `0` and `1`.
    pub fn power_on_reset<B: Sh2Bus>(&mut self, bus: &mut B) {
        self.reset();
        self.pc = bus.read32(0);
        self.r[15] = bus.read32(4);
    }

    /// Perform architectural SH-2 manual reset reading `(PC, SP)` from vectors `2` and `3`.
    pub fn manual_reset<B: Sh2Bus>(&mut self, bus: &mut B) {
        self.reset();
        self.pc = bus.read32(8);
        self.r[15] = bus.read32(12);
    }

    /// Current 4-bit interrupt mask level (`SR.IMASK`, `0..=15`).
    #[inline(always)]
    pub const fn imask(&self) -> u8 {
        ((self.sr & sr_bit::IMASK_MASK) >> sr_bit::IMASK_SHIFT) as u8
    }

    #[inline(always)]
    pub const fn t_flag(&self) -> bool {
        (self.sr & sr_bit::T) != 0
    }

    #[inline(always)]
    pub fn set_t_flag(&mut self, val: bool) {
        if val {
            self.sr |= sr_bit::T;
        } else {
            self.sr &= !sr_bit::T;
        }
    }

    #[inline(always)]
    pub const fn s_flag(&self) -> bool {
        (self.sr & sr_bit::S) != 0
    }

    #[inline(always)]
    pub const fn q_flag(&self) -> bool {
        (self.sr & sr_bit::Q) != 0
    }

    #[inline(always)]
    pub fn set_q_flag(&mut self, val: bool) {
        if val {
            self.sr |= sr_bit::Q;
        } else {
            self.sr &= !sr_bit::Q;
        }
    }

    #[inline(always)]
    pub const fn m_flag(&self) -> bool {
        (self.sr & sr_bit::M) != 0
    }

    #[inline(always)]
    pub fn set_m_flag(&mut self, val: bool) {
        if val {
            self.sr |= sr_bit::M;
        } else {
            self.sr &= !sr_bit::M;
        }
    }

    /// Write `SR`, masking strictly to architectural SH-2 bits (`0x0000_03F3`).
    #[inline(always)]
    pub fn set_sr(&mut self, val: u32) {
        self.sr = val & sr_bit::VALID_MASK;
    }

    /// Advance total CPU `cycles` and running on-chip `FRT` + `WDT` timers in O(1).
    #[inline(always)]
    pub fn advance_cycles(&mut self, n: u32) {
        self.cycles = self.cycles.wrapping_add(u64::from(n));
        self.periph.tick(n);
    }

    /// Minimum CPU cycles until any running `FRT` or `WDT` timer can raise an unmasked IRQ.
    #[inline]
    pub fn cycles_until_timer_irq(&self) -> Option<u32> {
        self.periph.cycles_until_timer_irq(self.imask())
    }

    /// Push `SR` and `saved_pc` onto the stack (`R15`), optionally raise `SR.IMASK`
    /// (for interrupts), and load `PC` from `VBR + vector * 4`.
    pub(crate) fn enter_exception<B: Sh2Bus>(
        &mut self,
        bus: &mut B,
        vector: u8,
        saved_pc: u32,
        new_imask: Option<u8>,
    ) -> Option<StoreSpan> {
        // Align SP to 4 bytes on stack push so a misaligned R15 cannot cause recursive faults.
        let sp_sr = self.r[15].wrapping_sub(4) & !3;
        let sp_pc = sp_sr.wrapping_sub(4);
        let s0 = write_addr32(self, bus, sp_sr, self.sr & sr_bit::VALID_MASK)
            .ok()
            .flatten();
        let s1 = write_addr32(self, bus, sp_pc, saved_pc).ok().flatten();
        self.r[15] = sp_pc;

        if let Some(level) = new_imask {
            let masked_level = u32::from(level.min(15));
            self.sr = (self.sr & !sr_bit::IMASK_MASK) | (masked_level << sr_bit::IMASK_SHIFT);
        }

        let vec_addr = self.vbr.wrapping_add(u32::from(vector) << 2) & !3;
        self.pc = read_addr32(self, bus, vec_addr).unwrap_or(0);
        self.in_delay_slot = false;
        self.delay_slot_pc = 0;
        self.rte_pending_sr = None;
        self.sleeping = false;
        StoreSpan::merge(s0, s1)
    }

    /// Query whether any pending interrupt (or NMI) has priority strictly above `SR.IMASK`.
    #[inline]
    pub fn has_deliverable_interrupt<B: Sh2Bus>(&self, bus: &B) -> bool {
        let imask = self.imask();
        let nmi = bus.nmi_pending();
        if imask == 15 && !nmi {
            return false;
        }
        self.periph
            .intc
            .highest_pending_irq(&self.periph, bus.external_irq(), nmi)
            .is_some_and(|irq| irq.level > imask)
    }

    /// Check and service the highest-priority unmasked interrupt when not in a delay slot.
    /// Returns `Some((cycles, dirty_span))` if an interrupt was accepted.
    #[inline]
    pub(crate) fn check_pending_interrupt<B: Sh2Bus>(
        &mut self,
        bus: &mut B,
    ) -> Option<(u32, Option<StoreSpan>)> {
        if self.in_delay_slot {
            return None;
        }
        let imask = self.imask();
        let nmi = bus.nmi_pending();
        if imask == 15 && !nmi {
            return None;
        }
        let irq = self
            .periph
            .intc
            .highest_pending_irq(&self.periph, bus.external_irq(), nmi)?;
        if irq.level <= imask {
            return None;
        }

        match irq.source {
            IrqSource::Nmi => bus.acknowledge_nmi(),
            IrqSource::ExternalIrl => bus.acknowledge_irq(irq.level, irq.vector),
            IrqSource::OnChip => {}
        }

        let saved_pc = self.pc;
        let span = self.enter_exception(bus, irq.vector, saved_pc, Some(irq.level));
        self.advance_cycles(5);
        Some((5, span))
    }

    /// Side-effect-free 16-bit instruction fetch helper supporting both external bus and scratchpad.
    #[inline]
    pub(crate) fn peek_code16<B: Sh2Bus>(&self, bus: &B, pc: u32) -> Option<u16> {
        let paddr = translate_fetch_pc(pc)?;
        if paddr >= 0xC000_0000 {
            Some(self.cache.data_array_read16(paddr & 0xFFF))
        } else {
            Some(bus.read_code16(paddr))
        }
    }

    /// Execute one single instruction (or service a pending interrupt, or 1 idle cycle
    /// while in `SLEEP` mode) without consulting any block cache.
    pub(crate) fn step_one<B: Sh2Bus>(&mut self, bus: &mut B) -> ExecResult {
        if self.sleeping {
            if self.has_deliverable_interrupt(bus) {
                self.sleeping = false;
            } else {
                bus.idle_cycles(1);
                self.advance_cycles(1);
                return ExecResult::normal(1, None);
            }
        }

        if let Some((cyc, span)) = self.check_pending_interrupt(bus) {
            return ExecResult::control_store(cyc, span);
        }

        let insn_pc = self.pc;
        let in_delay_slot = self.in_delay_slot;

        let Some(raw) = self.peek_code16(bus, insn_pc) else {
            let saved_pc = if in_delay_slot {
                insn_pc.wrapping_sub(2)
            } else {
                insn_pc
            };
            let span = self.enter_exception(bus, vec_num::CPU_ADDR_ERROR, saved_pc, None);
            self.advance_cycles(5);
            return ExecResult::control_store(5, span);
        };

        let op = decode_sh2(raw);
        execute_op(self, bus, op)
    }

    /// Direct memory read helpers routed through SH7604 32-bit address space
    /// (useful for debugger/DMAC/bus inspection).
    #[inline]
    pub fn read_mem8<B: Sh2Bus>(&mut self, bus: &mut B, addr: u32) -> u8 {
        read_addr8(self, bus, addr)
    }

    #[inline]
    pub fn read_mem16<B: Sh2Bus>(&mut self, bus: &mut B, addr: u32) -> Result<u16, AddrError> {
        read_addr16(self, bus, addr).map_err(|()| AddrError)
    }

    #[inline]
    pub fn read_mem32<B: Sh2Bus>(&mut self, bus: &mut B, addr: u32) -> Result<u32, AddrError> {
        read_addr32(self, bus, addr).map_err(|()| AddrError)
    }

    #[inline]
    pub fn write_mem8<B: Sh2Bus>(&mut self, bus: &mut B, addr: u32, val: u8) -> Option<StoreSpan> {
        write_addr8(self, bus, addr, val)
    }

    #[inline]
    pub fn write_mem16<B: Sh2Bus>(
        &mut self,
        bus: &mut B,
        addr: u32,
        val: u16,
    ) -> Result<Option<StoreSpan>, AddrError> {
        write_addr16(self, bus, addr, val).map_err(|()| AddrError)
    }

    #[inline]
    pub fn write_mem32<B: Sh2Bus>(
        &mut self,
        bus: &mut B,
        addr: u32,
        val: u32,
    ) -> Result<Option<StoreSpan>, AddrError> {
        write_addr32(self, bus, addr, val).map_err(|()| AddrError)
    }

    /// True if DMAC channel `ch` (`0` or `1`) is armed and awaiting external `DREQ`.
    #[inline]
    pub const fn dmac_channel_awaiting_dreq(&self, ch: usize) -> bool {
        ch < 2
            && self.periph.dmac.master_enabled()
            && self.periph.dmac.channels[ch].is_armed()
            && !self.periph.dmac.channels[ch].is_auto_request()
    }
}

/// Clean-room Hitachi SH-2 (SH7604) CPU core parameterized by static-dispatch
/// [`BlockExecutor`] (defaulting to Stage 1 [`DecodedBlockCache`]).
///
/// `PartialEq`/`Eq` and `serde` SaveState operate strictly on pure guest architectural
/// state ([`Sh2State`]); ephemeral IR and JIT caches are never serialized.
#[derive(Clone, Debug)]
pub struct CpuSh2<E: BlockExecutor = DecodedBlockCache> {
    state: Sh2State,
    executor: E,
}

impl<E: BlockExecutor> PartialEq for CpuSh2<E> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.state == other.state
    }
}

impl<E: BlockExecutor> Eq for CpuSh2<E> {}

impl<E: BlockExecutor> Default for CpuSh2<E> {
    fn default() -> Self {
        Self::with_executor(E::default())
    }
}

#[cfg(feature = "serde")]
impl<E: BlockExecutor> serde::Serialize for CpuSh2<E> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.state.serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de, E: BlockExecutor> serde::Deserialize<'de> for CpuSh2<E> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let state = Sh2State::deserialize(deserializer)?;
        Ok(Self {
            state,
            executor: E::default(),
        })
    }
}

impl CpuSh2<DecodedBlockCache> {
    /// Construct a new Master SH-2 CPU with Stage 1 [`DecodedBlockCache`].
    pub fn new() -> Self {
        Self::with_executor(DecodedBlockCache::new())
    }

    /// Construct a new Master SH-2 CPU (`BCR1.MASTER = 0`).
    pub fn new_master() -> Self {
        Self::with_executor_and_role(DecodedBlockCache::new(), false)
    }

    /// Construct a new Slave SH-2 CPU (`BCR1.MASTER = 1`).
    pub fn new_slave() -> Self {
        Self::with_executor_and_role(DecodedBlockCache::new(), true)
    }
}

impl<E: BlockExecutor> CpuSh2<E> {
    /// Construct a new Master SH-2 CPU with a custom [`BlockExecutor`] backend.
    pub fn with_executor(executor: E) -> Self {
        Self::with_executor_and_role(executor, false)
    }

    /// Construct a new Master (`is_slave = false`) or Slave (`is_slave = true`) SH-2 CPU
    /// with a custom [`BlockExecutor`] backend.
    pub fn with_executor_and_role(executor: E, is_slave: bool) -> Self {
        Self {
            state: Sh2State::new_with_role(is_slave),
            executor,
        }
    }

    /// Reset CPU guest state and invalidate all cached/compiled blocks.
    pub fn reset(&mut self) {
        self.state.reset();
        self.executor.invalidate_all();
    }

    /// Perform architectural SH-2 power-on reset (loads `PC` from `0x0000_0000` and `SP` from `0x0000_0004`).
    pub fn power_on_reset<B: Sh2Bus>(&mut self, bus: &mut B) {
        self.state.power_on_reset(bus);
        self.executor.invalidate_all();
    }

    /// Perform architectural SH-2 manual reset (loads `PC` from `0x0000_0008` and `SP` from `0x0000_000C`).
    pub fn manual_reset<B: Sh2Bus>(&mut self, bus: &mut B) {
        self.state.manual_reset(bus);
        self.executor.invalidate_all();
    }

    /// Configure Master (`false`) vs Slave (`true`) hardware strapping (`BCR1` bit 15).
    #[inline]
    pub fn set_slave(&mut self, is_slave: bool) {
        self.state.periph.bsc.is_slave = is_slave;
        let bcr1 = self.state.periph.bsc.read_bcr1();
        self.state.periph.bsc.write_bcr1(bcr1);
    }

    // ---- Register & State Accessors ----

    #[inline]
    pub const fn state(&self) -> &Sh2State {
        &self.state
    }

    #[inline]
    pub fn state_mut(&mut self) -> &mut Sh2State {
        &mut self.state
    }

    #[inline]
    pub const fn gpr(&self, r: usize) -> u32 {
        self.state.r[r & 15]
    }

    #[inline]
    pub fn set_gpr(&mut self, r: usize, val: u32) {
        self.state.r[r & 15] = val;
    }

    #[inline]
    pub const fn pc(&self) -> u32 {
        self.state.pc
    }

    #[inline]
    pub fn set_pc(&mut self, pc: u32) {
        self.state.pc = pc;
        self.state.in_delay_slot = false;
        self.state.delay_slot_pc = 0;
        self.state.rte_pending_sr = None;
    }

    #[inline]
    pub const fn sr(&self) -> u32 {
        self.state.sr
    }

    #[inline]
    pub fn set_sr(&mut self, sr: u32) {
        self.state.set_sr(sr);
    }

    #[inline]
    pub const fn pr(&self) -> u32 {
        self.state.pr
    }

    #[inline]
    pub fn set_pr(&mut self, pr: u32) {
        self.state.pr = pr;
    }

    #[inline]
    pub const fn gbr(&self) -> u32 {
        self.state.gbr
    }

    #[inline]
    pub fn set_gbr(&mut self, gbr: u32) {
        self.state.gbr = gbr;
    }

    #[inline]
    pub const fn vbr(&self) -> u32 {
        self.state.vbr
    }

    #[inline]
    pub fn set_vbr(&mut self, vbr: u32) {
        self.state.vbr = vbr;
    }

    #[inline]
    pub const fn mach(&self) -> u32 {
        self.state.mach
    }

    #[inline]
    pub fn set_mach(&mut self, mach: u32) {
        self.state.mach = mach;
    }

    #[inline]
    pub const fn macl(&self) -> u32 {
        self.state.macl
    }

    #[inline]
    pub fn set_macl(&mut self, macl: u32) {
        self.state.macl = macl;
    }

    #[inline]
    pub const fn cycles(&self) -> u64 {
        self.state.cycles
    }

    #[inline]
    pub const fn sleeping(&self) -> bool {
        self.state.sleeping
    }

    #[inline]
    pub const fn in_delay_slot(&self) -> bool {
        self.state.in_delay_slot
    }

    #[inline]
    pub const fn cache(&self) -> &Sh2Cache {
        &self.state.cache
    }

    #[inline]
    pub fn cache_mut(&mut self) -> &mut Sh2Cache {
        &mut self.state.cache
    }

    #[inline]
    pub const fn periph(&self) -> &OnChipPeripherals {
        &self.state.periph
    }

    #[inline]
    pub fn periph_mut(&mut self) -> &mut OnChipPeripherals {
        &mut self.state.periph
    }

    #[inline]
    pub const fn executor(&self) -> &E {
        &self.executor
    }

    #[inline]
    pub fn executor_mut(&mut self) -> &mut E {
        &mut self.executor
    }

    // ---- External Hardware Hooks (Saturn FTI Sync & External DREQ DMA) ----

    /// Pulse the Free-Running Timer external Input Capture pin (`FTI`), latching
    /// `ICR = FRC` and setting `FTCSR.ICF` (used by Sega Saturn Master↔Slave sync).
    #[inline]
    pub fn trigger_fti(&mut self) {
        self.state.periph.frt.trigger_fti();
    }

    /// Service an armed external-DREQ (`CHCR.AR == 0`) DMAC channel (`0` or `1`) when
    /// external hardware asserts `DREQ0`/`DREQ1` (Saturn SCU / Sega 32X FIFO DMA).
    ///
    /// Returns `true` if a transfer occurred, `false` if the channel was not armed.
    #[inline]
    pub fn service_external_dma<B: Sh2Bus>(&mut self, bus: &mut B, ch: usize) -> bool {
        let (serviced, dirty) = service_external_dma_inner(&mut self.state, bus, ch);
        if let Some(span) = dirty {
            self.executor.invalidate_range(span.first_paddr, span.last_paddr);
        }
        serviced
    }

    /// Service ONE transfer unit (1/2/4/16 bytes) on an armed external-DREQ DMAC channel
    /// (`0` or `1`), matching Sega 32X 68k→SH-2 FIFO word-by-word DMA pumping.
    #[inline]
    pub fn service_external_dma_unit<B: Sh2Bus>(&mut self, bus: &mut B, ch: usize) -> bool {
        let (serviced, dirty) = service_external_dma_unit_inner(&mut self.state, bus, ch);
        if let Some(span) = dirty {
            self.executor.invalidate_range(span.first_paddr, span.last_paddr);
        }
        serviced
    }

    // ---- Execution, Cache Coherence & SaveStates ----

    #[inline]
    pub fn invalidate_page(&mut self, phys_addr: u32) {
        self.executor.invalidate_page(phys_addr);
    }

    #[inline]
    pub fn invalidate_subpage(&mut self, phys_addr: u32) {
        self.executor.invalidate_subpage(phys_addr);
    }

    #[inline]
    pub fn invalidate_range(&mut self, min: u32, max: u32) {
        self.executor.invalidate_range(min, max);
    }

    #[inline]
    pub fn invalidate_all(&mut self) {
        self.executor.invalidate_all();
    }

    /// Execute one single instruction, maintaining exact byte-range SMC coherence.
    #[inline]
    pub fn step<B: Sh2Bus>(&mut self, bus: &mut B) -> u32 {
        let res = self.state.step_one(bus);
        if let Some(span) = res.store {
            self.executor
                .invalidate_range(span.first_paddr, span.last_paddr);
        }
        res.cycles
    }

    /// Execute basic blocks via [`BlockExecutor`] until at least `max_cycles` have elapsed
    /// or [`Sh2Bus::should_yield`] fires.
    #[inline]
    pub fn step_block<B: Sh2Bus>(&mut self, bus: &mut B, max_cycles: u32) -> u32 {
        self.executor
            .execute_block(&mut self.state, bus, max_cycles)
    }

    /// Execute basic blocks using an external [`BlockExecutor`] instance.
    #[inline]
    pub fn step_with_executor<B: Sh2Bus, X: BlockExecutor>(
        &mut self,
        executor: &mut X,
        bus: &mut B,
        max_cycles: u32,
    ) -> u32 {
        executor.execute_block(&mut self.state, bus, max_cycles)
    }

    /// Capture a side-effect-free [`Sh2Trace`] snapshot before executing `PC`.
    pub fn trace_snapshot<B: Sh2Bus>(&self, bus: &B) -> Sh2Trace {
        let pc = self.state.pc;
        let opcode = self.state.peek_code16(bus, pc).unwrap_or(0);
        Sh2Trace {
            pc,
            opcode,
            r: self.state.r,
            sr: self.state.sr,
            pr: self.state.pr,
            gbr: self.state.gbr,
            vbr: self.state.vbr,
            mach: self.state.mach,
            macl: self.state.macl,
            in_delay_slot: self.state.in_delay_slot,
            delay_slot_pc: self.state.delay_slot_pc,
            cycles: self.state.cycles,
        }
    }

    /// Clone pure guest architectural state (excluding caches) for SaveStates.
    #[inline]
    pub fn save_state(&self) -> Sh2State {
        self.state.clone()
    }

    /// Restore pure guest architectural state and invalidate all block caches.
    #[inline]
    pub fn load_state(&mut self, state: Sh2State) {
        self.state = state;
        self.executor.invalidate_all();
    }
}
