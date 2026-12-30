// SPDX-License-Identifier: MIT
//! Clean-room Tier 1 **Hitachi SH-4 @ 200 MHz (SH7750 / Dreamcast)** CPU crate
//! (`wasmulator-cpu-sh4`) for Sega Dreamcast (`wasmulator`).
//!
//! Designed for deterministic accuracy and high-clock native/WebAssembly speed:
//! - `#![no_std]` (with default `alloc`, optional `std`, `serde`, `jit-wasm` /
//!   `wasm-jit`, and `native-jit` features), `#![forbid(unsafe_code)]`, zero `dyn`
//!   in hot loops.
//! - **Complete SH-4 16-bit Fixed-Width ISA**: `R0..R15`, banked `R0_BANK..R7_BANK`
//!   (`SR.RB`), `GBR`, `VBR`, `SSR`, `SPC`, `SGR`, `DBR`, `MACH`, `MACL`, `PR`,
//!   `PC`, `SR`, `FPSCR`, `FPUL`; full data transfer, ALU, shift/rotate, multiply/MAC
//!   (`MUL.L`, `DMULS.L`, `DMULU.L`, `MAC.L`, `MAC.W`, `DIV0S`/`DIV0U`/`DIV1`),
//!   logical, branch & delay-slot (`BT`/`BF`/`BT/S`/`BF/S`/`BRA`/`BRAF`/`BSR`/
//!   `BSRF`/`JMP`/`JSR`/`RTS`/`RTE`/`TRAPA`/`SLEEP`), cache/sync (`PREF`, `OCBI`/
//!   `OCBP`/`OCBWB`, `MOVCA.L`, `TAS.B`, `LDTLB`), and exact delay-slot exception
//!   handling.
//! - **Dual-Bank `32 × 32-bit` FPU + `wasm32 simd128` `FTRV`/`FIPR`**:
//!   `FR0..FR15` + `XF0..XF15` (`FRCHG`, `FSCHG`, `PR`, `DN`, `RM`), `FSCA`,
//!   `FSRRA`, and safe `core::arch::wasm32` `simd128`-accelerated `FTRV` & `FIPR`
//!   with 100% bit-identical portable scalar fallbacks.
//! - **Store Queues (`SQ0`/`SQ1`), MMU & On-Chip Peripherals**:
//!   2 × 32-byte Store Queue burst buffers flushed via `PREF @Rn`, 4-entry ITLB +
//!   64-entry UTLB (`LDTLB`, 1K/4K/64K/1M pages, `ASID`, P0/U0/P1/P2/P3/P4,
//!   `tlb_epoch` Fastmem hook), `8 KiB` Operand Cache RAM mode (`CCR.ORA`),
//!   4-ch DMAC, 3-ch TMU timers, INTC priority controller, and CCN/BSC/SCIF.
//! - **Two-Stage Execution & 2-Backend JIT**:
//!   - [`InterpreterExecutor`] — exact single-instruction reference executor
//!   - Stage 1 [`DecodedBlockCache`] — pre-decoded IR superblock cache
//!   - Stage 2A `Sh4WasmJitBackend` (`wasm-jit` / `jit-wasm`) — `wasmulator-jit-wasm`
//!   - Stage 2B `Sh4NativeJitBackend` (`native-jit`) — Cranelift `x86_64`/`aarch64` JIT
//!     compiling the identical `JitIrBlock` while preserving `#![forbid(unsafe_code)]`.

#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]

#[cfg(feature = "alloc")]
extern crate alloc;

pub mod cache;
pub mod disasm;
pub mod fp_math;
pub mod fpu;
pub mod ir;
pub mod isa;
#[cfg(feature = "jit-wasm")]
pub mod jit_lower;
pub mod mmu;
#[cfg(feature = "native-jit")]
pub mod native_jit;
pub mod periph;
#[cfg(feature = "jit-wasm")]
pub mod wasm_jit;

pub use cache::{
    decode_block_at, BlockExecutor, DecodedBlock, DecodedBlockCache, InterpreterExecutor,
    MAX_BLOCK_OPS, PAGE_MASK, PAGE_SHIFT,
};
#[cfg(feature = "alloc")]
pub use disasm::disassemble;
pub use disasm::{disassemble_at, disassemble_word, DisassembledInstruction};
pub use fp_math::{
    fipr_scalar, fipr_simd, fsca_sincos, fsrra_f32, ftrv_scalar, ftrv_simd, FpFlags, Sh4RoundMode,
    SH4_QNAN_F32, SH4_QNAN_F64,
};
pub use fpu::{fpscr_bit, FpuExecOutcome, FpuState};
pub use ir::{ctrl_reg, sys_reg, CacheOp, DecodedOp, ExecResult, OpKind, StoreSpan};
pub use isa::{decode_sh4, execute_op};
#[cfg(feature = "jit-wasm")]
pub use jit_lower::{jit_ctx_off, lower_sh4_block_to_ir, SH4_JIT_LAYOUT};
pub use mmu::{
    ccr_bit, expevt, mmucr_bit, AccessType, ItlbEntry, MmuFault, MmuState, ResolvedAddr, UtlbEntry,
    ITLB_ENTRIES, OC_RAM_SIZE, SH4_PVR_DREAMCAST, UTLB_ENTRIES,
};
#[cfg(feature = "native-jit")]
pub use native_jit::{Sh4NativeJitBackend, Sh4NativeJitStats};
pub use periph::{
    intevt, BscState, CpgRtcState, DmacChannel, DmacState, IntcState, OnChipPeripherals, ScifState,
    TmuChannel, TmuState,
};
#[cfg(feature = "jit-wasm")]
pub use wasm_jit::{
    compile_block_to_wasm, execute_ir_reference, Sh4WasmJitBackend, Sh4WasmJitStats,
};

/// Canonical SH-4 general-purpose register indices (`R0..R15`).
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
    /// Stack Pointer (`R15`, saved into `SGR` on exception entry).
    pub const SP: usize = 15;
    pub const R15: usize = 15;
}

/// SH-4 Status Register (`SR`) bit definitions.
pub mod sr_bit {
    /// True/False condition & carry/borrow flag (`bit 0`).
    pub const T: u32 = 1 << 0;
    /// Saturation mode for `MAC.L` / `MAC.W` (`bit 1`).
    pub const S: u32 = 1 << 1;
    /// Interrupt Mask level `I3..I0` (`bits 7..=4`).
    pub const IMASK_SHIFT: u32 = 4;
    pub const IMASK_MASK: u32 = 0xF << 4;
    /// Divide step state `Q` (`bit 8`).
    pub const Q: u32 = 1 << 8;
    /// Divide step state `M` (`bit 9`).
    pub const M: u32 = 1 << 9;
    /// FPU Disable (`bit 15`: `1` = FPU ops raise `0x800`/`0x820`).
    pub const FD: u32 = 1 << 15;
    /// Exception / Interrupt Block (`bit 28`).
    pub const BL: u32 = 1 << 28;
    /// Register Bank select (`bit 29`: swaps `R0..R7 <-> R0_BANK..R7_BANK`).
    pub const RB: u32 = 1 << 29;
    /// Processor Mode (`bit 30`: `1` = Privileged, `0` = User).
    pub const MD: u32 = 1 << 30;
    /// Architectural writable/valid `SR` bitmask (`0x7000_83F3`).
    pub const VALID_MASK: u32 = 0x7000_83F3;
    /// Power-on reset `SR` value (`MD = 1`, `RB = 1`, `BL = 1`, `IMASK = 0xF`).
    pub const RESET: u32 = 0x7000_00F0;
}

/// Type alias for Stage 1 Hitachi SH-4 CPU (`DecodedBlockCache`).
pub type Sh4Cpu = CpuSh4<DecodedBlockCache>;

/// Type alias for Stage 2A Hitachi SH-4 CPU (`Sh4WasmJitBackend` with `EmbeddedWasmRunner`).
#[cfg(feature = "jit-wasm")]
pub type Sh4WasmJitCpu = CpuSh4<Sh4WasmJitBackend<wasmulator_jit_wasm::EmbeddedWasmRunner>>;

/// Type alias for Stage 2B Native Cranelift JIT Hitachi SH-4 CPU (`Sh4NativeJitBackend`).
#[cfg(feature = "native-jit")]
pub type Sh4NativeJitCpu = CpuSh4<Sh4NativeJitBackend>;

/// Static-dispatch 29-bit physical-address Little-Endian external memory, Store Queue,
/// and interrupt bus for Hitachi SH-4.
///
/// On-chip SH-4 resources (Store Queue buffers `0xE000_0000..`, ITLB/UTLB arrays
/// `0xF200_0000..`, `8 KiB` OC RAM `0x7C00_0000..`, and on-chip CCN/BSC/DMAC/INTC/
/// TMU/SCIF registers `0xFF00_0000..`) are handled internally by [`Sh4State`]; all
/// translated external 29-bit physical addresses (`0x0000_0000..=0x1BFF_FFFF`) route
/// statically to this trait with zero dynamic dispatch.
pub trait BusSh4 {
    /// Read an 8-bit byte from external physical address `paddr`.
    fn read8(&mut self, paddr: u32) -> u8;

    /// Read a 16-bit Little-Endian halfword from physical address `paddr` (2-byte aligned).
    fn read16(&mut self, paddr: u32) -> u16;

    /// Read a 32-bit Little-Endian word from physical address `paddr` (4-byte aligned).
    fn read32(&mut self, paddr: u32) -> u32;

    /// Read a 64-bit Little-Endian doubleword from physical address `paddr`.
    #[inline]
    fn read64(&mut self, paddr: u32) -> u64 {
        let lo = u64::from(self.read32(paddr));
        let hi = u64::from(self.read32(paddr.wrapping_add(4)));
        (hi << 32) | lo
    }

    /// Write an 8-bit byte to external physical address `paddr`.
    fn write8(&mut self, paddr: u32, val: u8);

    /// Write a 16-bit Little-Endian halfword to physical address `paddr` (2-byte aligned).
    fn write16(&mut self, paddr: u32, val: u16);

    /// Write a 32-bit Little-Endian word to physical address `paddr` (4-byte aligned).
    fn write32(&mut self, paddr: u32, val: u32);

    /// Write a 64-bit Little-Endian doubleword to physical address `paddr`.
    #[inline]
    fn write64(&mut self, paddr: u32, val: u64) {
        self.write32(paddr, val as u32);
        self.write32(paddr.wrapping_add(4), (val >> 32) as u32);
    }

    /// Side-effect-free 16-bit Little-Endian physical read used by block decoding & disassemblers.
    fn peek16(&self, paddr: u32) -> u16;

    /// Fetch a 16-bit instruction word from physical address `paddr` (defaults to [`Self::read16`]).
    #[inline]
    fn fetch16(&mut self, paddr: u32) -> u16 {
        self.read16(paddr)
    }

    /// 32-byte Store Queue (`SQ0`/`SQ1`) burst transfer flushed by `PREF @Rn` to
    /// 32-byte-aligned physical address `paddr`.
    ///
    /// Default implementation issues eight Little-Endian 32-bit writes; Dreamcast
    /// `sys-dc` overrides this to submit 32B polygon packets directly into PowerVR2 TA.
    #[inline]
    fn write_store_queue(&mut self, paddr: u32, data: &[u8; 32]) {
        for i in 0..8 {
            let off = i * 4;
            let word = u32::from_le_bytes([
                data[off],
                data[off + 1],
                data[off + 2],
                data[off + 3],
            ]);
            self.write32(paddr.wrapping_add(off as u32), word);
        }
    }

    /// External encoded IRL interrupt priority level (`0` = none, `1..=15` = active priority;
    /// Dreamcast Holly drives IRL 9/11/13).
    #[inline]
    fn external_irl(&self) -> u8 {
        0
    }

    /// External NMI pin assertion.
    #[inline]
    fn nmi_pending(&self) -> bool {
        false
    }

    /// Hook invoked whenever `LDTLB`, `MMUCR.TI`/`AT`/`SV`, `PTEH.ASID`, or direct
    /// ITLB/UTLB array writes modify address translation, allowing Fastmem page
    /// tables to invalidate affected mappings.
    #[inline]
    fn on_tlb_change(&mut self, _tlb_epoch: u64) {}

    /// Hook invoked on Operand Cache / prefetch maintenance instructions.
    #[inline]
    fn on_cache_op(&mut self, _op: CacheOp, _vaddr: u32, _paddr: u32) {}

    /// Hook invoked whenever guest writes a byte to SCIF transmit FIFO (`SCFTDR2`).
    #[inline]
    fn on_scif_tx(&mut self, _byte: u8) {}

    /// Optional external pin override when guest reads BSC `PDTRA` (Dreamcast cable detect).
    #[inline]
    fn read_pdtra(&mut self) -> Option<u16> {
        None
    }

    /// Hook invoked for external-DREQ DMAC channels (e.g., Dreamcast Channel 2 TA DMA).
    /// Return `true` if the external device consumed the transfer synchronously.
    #[inline]
    fn on_dmac_transfer(&mut self, _ch: u8, _sar: u32, _dar: u32, _bytes: u32) -> bool {
        false
    }

    /// Account for `cycles` idle / `SLEEP` CPU cycles.
    #[inline]
    fn idle_cycles(&mut self, _cycles: u32) {}

    /// Query whether the bus requests an immediate early exit from [`CpuSh4::step_block`].
    #[inline]
    fn should_yield(&self) -> bool {
        false
    }
}

/// Snapshot of SH-4 CPU state captured immediately before executing an instruction.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Sh4Trace {
    pub pc: u32,
    pub paddr: Option<u32>,
    pub opcode: u16,
    pub r: [u32; 16],
    pub sr: u32,
    pub pr: u32,
    pub gbr: u32,
    pub mach: u32,
    pub macl: u32,
    pub in_delay_slot: bool,
    pub delay_slot_pc: u32,
    pub cycles: u64,
}

/// Pure guest-only Hitachi SH-4 architectural state.
///
/// Serialized by `serde` SaveStates (never includes Stage 1 decoded block caches
/// or Stage 2A/2B compiled JIT caches, which rebuild cleanly on load).
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Sh4State {
    /// Active foreground general-purpose registers `R0..R15`.
    pub r: [u32; 16],
    /// Inactive banked registers `R0_BANK..R7_BANK` (swapped with `r[0..8]` when `SR.RB` flips).
    pub r_bank: [u32; 8],
    /// Program Counter (`PC`, reset `0xA000_0000`).
    pub pc: u32,
    /// Target `PC` for pending branch delay slot.
    pub delay_slot_pc: u32,
    /// True if instruction at `pc` executes in a branch delay slot.
    pub in_delay_slot: bool,
    /// True if the pending delay slot belongs to an `RTE` instruction (per SH-4
    /// spec, fetching `RTE`'s delay slot uses pre-`RTE` privileged `SR.MD = 1`
    /// while execution uses the restored `SR = SSR`).
    #[cfg_attr(feature = "serde", serde(default))]
    pub rte_delay_slot: bool,
    /// Status Register (`SR`, reset `0x7000_00F0`).
    pub sr: u32,
    /// Global Base Register (`GBR`).
    pub gbr: u32,
    /// Vector Base Register (`VBR`, reset `0x0000_0000`).
    pub vbr: u32,
    /// Saved Status Register (`SSR`).
    pub ssr: u32,
    /// Saved Program Counter (`SPC`).
    pub spc: u32,
    /// Saved General Register `R15` (`SGR`).
    pub sgr: u32,
    /// Debug Base Register (`DBR`).
    pub dbr: u32,
    /// Multiply-and-Accumulate High (`MACH`).
    pub mach: u32,
    /// Multiply-and-Accumulate Low (`MACL`).
    pub macl: u32,
    /// Procedure Register (`PR`).
    pub pr: u32,
    /// True while halted in `SLEEP` mode awaiting an interrupt.
    pub sleeping: bool,
    /// Total elapsed 200 MHz CPU cycles.
    pub cycles: u64,
    /// Dual-bank `32 × 32-bit` FPU state (`FR0..15`, `XF0..15`, `FPSCR`, `FPUL`).
    pub fpu: FpuState,
    /// CCN, `4`-entry ITLB + `64`-entry UTLB, Store Queues (`SQ0`/`SQ1`), and `8 KiB` OC RAM.
    pub mmu: MmuState,
    /// On-chip `TMU`, `INTC`, `DMAC`, `BSC`, `SCIF`, and `CPG/RTC` peripherals.
    pub periph: OnChipPeripherals,
    /// Monotonic counter bumped on `CCR.ICI` or direct IC array writes to flush block caches.
    pub icache_epoch: u64,
}

impl Default for Sh4State {
    fn default() -> Self {
        Self::new()
    }
}

impl Sh4State {
    /// Architectural SH-4 power-on reset vector (`P2 0xA000_0000`).
    pub const RESET_PC: u32 = 0xA000_0000;

    /// Nominal Dreamcast Hitachi SH-4 clock frequency (`200 MHz`).
    pub const CLOCK_HZ: u32 = 200_000_000;

    /// Construct deterministic SH-4 power-on reset architectural state.
    pub const fn new() -> Self {
        Self {
            r: [0; 16],
            r_bank: [0; 8],
            pc: Self::RESET_PC,
            delay_slot_pc: 0,
            in_delay_slot: false,
            rte_delay_slot: false,
            sr: sr_bit::RESET,
            gbr: 0,
            vbr: 0,
            ssr: 0,
            spc: 0,
            sgr: 0,
            dbr: 0,
            mach: 0,
            macl: 0,
            pr: 0,
            sleeping: false,
            cycles: 0,
            fpu: FpuState::new(),
            mmu: MmuState::new(),
            periph: OnChipPeripherals::new(),
            icache_epoch: 0,
        }
    }

    /// Reset all guest CPU, FPU, MMU, Store Queue, OC RAM, and peripheral state.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// True if CPU is in Privileged mode (`SR.MD == 1`).
    #[inline(always)]
    pub const fn is_privileged(&self) -> bool {
        (self.sr & sr_bit::MD) != 0
    }

    /// True if exceptions/interrupts are blocked (`SR.BL == 1`).
    #[inline(always)]
    pub const fn is_blocked(&self) -> bool {
        (self.sr & sr_bit::BL) != 0
    }

    /// True if FPU is disabled (`SR.FD == 1`).
    #[inline(always)]
    pub const fn fpu_disabled(&self) -> bool {
        (self.sr & sr_bit::FD) != 0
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

    /// Write `SR`, automatically swapping `r[0..8] <-> r_bank[0..8]` if `SR.RB` flips.
    #[inline]
    pub fn set_sr(&mut self, val: u32) {
        let masked = val & sr_bit::VALID_MASK;
        if ((self.sr ^ masked) & sr_bit::RB) != 0 {
            for i in 0..8 {
                core::mem::swap(&mut self.r[i], &mut self.r_bank[i]);
            }
        }
        self.sr = masked;
    }

    /// Advance total CPU `cycles` and running on-chip TMU timers in O(1).
    #[inline(always)]
    pub fn advance_cycles(&mut self, n: u32) {
        self.cycles = self.cycles.wrapping_add(u64::from(n));
        self.periph.tmu.tick(n);
    }

    /// Minimum CPU cycles until any running TMU timer can raise an unmasked IRQ.
    #[inline]
    pub fn cycles_until_tmu_irq(&self) -> Option<u32> {
        self.periph
            .tmu
            .cycles_until_next_irq(&self.periph.intc, self.imask(), self.is_blocked())
    }

    /// Trigger a hardware reset exception (e.g., exception while `SR.BL == 1` or TLB multi-hit).
    pub fn raise_reset(&mut self, evt: u32) {
        self.set_sr(sr_bit::RESET);
        self.pc = Self::RESET_PC;
        self.vbr = 0;
        self.in_delay_slot = false;
        self.rte_delay_slot = false;
        self.delay_slot_pc = 0;
        self.sleeping = false;
        self.mmu.expevt = evt;
        self.mmu.mmucr = 0;
        self.mmu.ccr = 0;
        self.mmu.tlb_epoch = self.mmu.tlb_epoch.wrapping_add(1);
        self.icache_epoch = self.icache_epoch.wrapping_add(1);
    }

    /// Enter architectural SH-4 general or TLB-miss exception.
    ///
    /// Saves `SSR`, `SPC`, `SGR = R15`, sets `MD = 1`, `BL = 1`, `RB = 1` (swapping
    /// `R0..R7 <-> R0_BANK..R7_BANK` if `RB` was `0`), writes `EXPEVT`, and branches
    /// to `VBR + 0x400` (TLB miss) or `VBR + 0x100` (general exception).
    pub fn raise_exception(&mut self, evt: u32, saved_pc: u32, is_tlb_miss: bool) {
        if self.is_blocked() {
            // Exception while SR.BL == 1 triggers manual reset on SH-4.
            self.raise_reset(expevt::MANUAL_RESET);
            return;
        }
        self.ssr = self.sr;
        self.spc = saved_pc;
        self.sgr = self.r[15];
        let next_sr = self.sr | sr_bit::MD | sr_bit::BL | sr_bit::RB;
        self.set_sr(next_sr);
        self.mmu.expevt = evt;
        self.pc = self.vbr.wrapping_add(if is_tlb_miss { 0x400 } else { 0x100 });
        self.in_delay_slot = false;
        self.rte_delay_slot = false;
        self.delay_slot_pc = 0;
        self.sleeping = false;
    }

    /// Enter architectural SH-4 interrupt exception (`INTEVT`, vector `VBR + 0x600`).
    pub fn enter_interrupt(&mut self, intevt_code: u32) {
        self.ssr = self.sr;
        self.spc = self.pc;
        self.sgr = self.r[15];
        let next_sr = self.sr | sr_bit::MD | sr_bit::BL | sr_bit::RB;
        self.set_sr(next_sr);
        self.mmu.intevt = intevt_code;
        self.pc = self.vbr.wrapping_add(0x600);
        self.in_delay_slot = false;
        self.rte_delay_slot = false;
        self.delay_slot_pc = 0;
        self.sleeping = false;
    }

    /// Query whether any pending interrupt has priority strictly above `SR.IMASK`
    /// while `SR.BL == 0`.
    #[inline]
    pub fn has_deliverable_interrupt<B: BusSh4>(&self, bus: &B) -> bool {
        if self.is_blocked() {
            return false;
        }
        let imask = self.imask();
        if imask == 15 && !bus.nmi_pending() {
            return false;
        }
        if let Some((prio, _)) = self.periph.intc.highest_pending_irq(
            &self.periph.tmu,
            &self.periph.dmac,
            &self.periph.scif,
            bus.external_irl(),
            bus.nmi_pending(),
        ) {
            prio > imask
        } else {
            false
        }
    }

    /// Check and service the highest-priority unmasked interrupt when not in a delay slot.
    #[inline]
    pub(crate) fn check_pending_interrupt<B: BusSh4>(&mut self, bus: &mut B) -> bool {
        if self.in_delay_slot || self.is_blocked() {
            return false;
        }
        let imask = self.imask();
        if imask == 15 && !bus.nmi_pending() {
            return false;
        }
        if let Some((prio, evt)) = self.periph.intc.highest_pending_irq(
            &self.periph.tmu,
            &self.periph.dmac,
            &self.periph.scif,
            bus.external_irl(),
            bus.nmi_pending(),
        ) {
            if prio > imask {
                self.enter_interrupt(evt);
                self.advance_cycles(1);
                return true;
            }
        }
        false
    }

    /// Execute one single instruction (or service a pending interrupt, or 1 idle cycle
    /// while in `SLEEP` mode) without consulting any block cache.
    pub(crate) fn step_one<B: BusSh4>(&mut self, bus: &mut B) -> ExecResult {
        if self.sleeping {
            if self.has_deliverable_interrupt(bus) {
                self.sleeping = false;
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
        // Per SH-4 architecture, instruction fetch of an `RTE` delay slot uses
        // pre-`RTE` privileged `SR.MD = 1` even when `SSR.MD == 0`.
        let priv_mode = self.is_privileged() || self.rte_delay_slot;

        let resolved = match self.mmu.translate(insn_pc, AccessType::Fetch, 1, priv_mode) {
            Ok(r) => r,
            Err(fault) => {
                self.mmu.record_fault(fault);
                if fault.is_multi_hit {
                    self.raise_reset(expevt::TLB_MULTI_HIT);
                } else {
                    let saved_pc = if in_delay_slot {
                        insn_pc.wrapping_sub(2)
                    } else {
                        insn_pc
                    };
                    self.raise_exception(fault.expevt, saved_pc, fault.is_tlb_miss);
                }
                self.advance_cycles(1);
                return ExecResult::control(false);
            }
        };

        let ResolvedAddr::External(paddr) = resolved else {
            // Fetching instructions from P4/OC RAM/on-chip peripherals raises Address Error Load.
            let fault = MmuFault {
                expevt: expevt::ADDR_ERROR_LOAD,
                vaddr: insn_pc,
                is_tlb_miss: false,
                update_pteh: false,
                is_multi_hit: false,
            };
            self.mmu.record_fault(fault);
            let saved_pc = if in_delay_slot {
                insn_pc.wrapping_sub(2)
            } else {
                insn_pc
            };
            self.raise_exception(expevt::ADDR_ERROR_LOAD, saved_pc, false);
            self.advance_cycles(1);
            return ExecResult::control(false);
        };

        let raw = bus.fetch16(paddr);
        let op = decode_sh4(raw);
        execute_op(self, bus, op)
    }
}

/// Clean-room Hitachi SH-4 CPU core parameterized by static-dispatch [`BlockExecutor`]
/// (defaulting to Stage 1 [`DecodedBlockCache`]).
///
/// `PartialEq`/`Eq` and `serde` SaveState operate strictly on pure guest architectural
/// state ([`Sh4State`]); ephemeral IR and JIT caches are never serialized.
#[derive(Clone, Debug)]
pub struct CpuSh4<E: BlockExecutor = DecodedBlockCache> {
    state: Sh4State,
    executor: E,
}

impl<E: BlockExecutor> PartialEq for CpuSh4<E> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.state == other.state
    }
}

impl<E: BlockExecutor> Eq for CpuSh4<E> {}

impl<E: BlockExecutor> Default for CpuSh4<E> {
    fn default() -> Self {
        Self::with_executor(E::default())
    }
}

#[cfg(feature = "serde")]
impl<E: BlockExecutor> serde::Serialize for CpuSh4<E> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.state.serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de, E: BlockExecutor> serde::Deserialize<'de> for CpuSh4<E> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let state = Sh4State::deserialize(deserializer)?;
        Ok(Self {
            state,
            executor: E::default(),
        })
    }
}

impl CpuSh4<DecodedBlockCache> {
    /// Construct a new SH-4 CPU with Stage 1 [`DecodedBlockCache`].
    pub fn new() -> Self {
        Self::with_executor(DecodedBlockCache::new())
    }
}

impl<E: BlockExecutor> CpuSh4<E> {
    /// Construct a new SH-4 CPU with a custom [`BlockExecutor`] backend.
    pub fn with_executor(executor: E) -> Self {
        Self {
            state: Sh4State::new(),
            executor,
        }
    }

    /// Reset CPU guest state and invalidate all cached/compiled blocks.
    pub fn reset(&mut self) {
        self.state.reset();
        self.executor.invalidate_all();
    }

    // ---- Register & State Accessors ----

    #[inline]
    pub const fn state(&self) -> &Sh4State {
        &self.state
    }

    #[inline]
    pub fn state_mut(&mut self) -> &mut Sh4State {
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
    pub const fn gpr_bank(&self, r: usize) -> u32 {
        self.state.r_bank[r & 7]
    }

    #[inline]
    pub fn set_gpr_bank(&mut self, r: usize, val: u32) {
        self.state.r_bank[r & 7] = val;
    }

    #[inline]
    pub const fn pc(&self) -> u32 {
        self.state.pc
    }

    #[inline]
    pub fn set_pc(&mut self, pc: u32) {
        self.state.pc = pc;
        self.state.in_delay_slot = false;
        self.state.rte_delay_slot = false;
        self.state.delay_slot_pc = 0;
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
    pub const fn ssr(&self) -> u32 {
        self.state.ssr
    }

    #[inline]
    pub const fn spc(&self) -> u32 {
        self.state.spc
    }

    #[inline]
    pub const fn sgr(&self) -> u32 {
        self.state.sgr
    }

    #[inline]
    pub const fn dbr(&self) -> u32 {
        self.state.dbr
    }

    #[inline]
    pub const fn mach(&self) -> u32 {
        self.state.mach
    }

    #[inline]
    pub const fn macl(&self) -> u32 {
        self.state.macl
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
    pub const fn fpu(&self) -> &FpuState {
        &self.state.fpu
    }

    #[inline]
    pub fn fpu_mut(&mut self) -> &mut FpuState {
        &mut self.state.fpu
    }

    #[inline]
    pub const fn mmu(&self) -> &MmuState {
        &self.state.mmu
    }

    #[inline]
    pub fn mmu_mut(&mut self) -> &mut MmuState {
        &mut self.state.mmu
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

    // ---- Execution, Cache Coherence & SaveStates ----

    #[inline]
    pub fn invalidate_page(&mut self, phys_addr: u32) {
        self.executor.invalidate_page(phys_addr);
    }

    #[inline]
    pub fn invalidate_all(&mut self) {
        self.executor.invalidate_all();
    }

    /// Execute one single instruction, maintaining SMC / I-cache / TLB cache coherence.
    #[inline]
    pub fn step<B: BusSh4>(&mut self, bus: &mut B) -> u32 {
        let prev_icache = self.state.icache_epoch;
        let prev_tlb = self.state.mmu.tlb_epoch;
        let res = self.state.step_one(bus);
        if let Some(span) = res.store {
            let p0 = span.first_paddr & PAGE_MASK;
            let p1 = span.last_paddr & PAGE_MASK;
            self.executor.invalidate_page(p0);
            if p1 != p0 {
                self.executor.invalidate_page(p1);
            }
        }
        if self.state.icache_epoch != prev_icache || self.state.mmu.tlb_epoch != prev_tlb {
            self.executor.invalidate_all();
        }
        res.cycles
    }

    /// Execute basic blocks via [`BlockExecutor`] until at least `max_cycles` have elapsed
    /// or [`BusSh4::should_yield`] fires.
    #[inline]
    pub fn step_block<B: BusSh4>(&mut self, bus: &mut B, max_cycles: u32) -> u32 {
        self.executor
            .execute_block(&mut self.state, bus, max_cycles)
    }

    /// Execute basic blocks using an external [`BlockExecutor`] instance.
    #[inline]
    pub fn step_with_executor<B: BusSh4, X: BlockExecutor>(
        &mut self,
        executor: &mut X,
        bus: &mut B,
        max_cycles: u32,
    ) -> u32 {
        executor.execute_block(&mut self.state, bus, max_cycles)
    }

    /// Capture a side-effect-free [`Sh4Trace`] snapshot before executing `PC`.
    pub fn trace_snapshot<B: BusSh4>(&self, bus: &B) -> Sh4Trace {
        let pc = self.state.pc;
        let paddr = self
            .state
            .mmu
            .translate_fetch_peek(pc, self.state.is_privileged());
        let opcode = paddr.map_or(0, |p| bus.peek16(p));
        Sh4Trace {
            pc,
            paddr,
            opcode,
            r: self.state.r,
            sr: self.state.sr,
            pr: self.state.pr,
            gbr: self.state.gbr,
            mach: self.state.mach,
            macl: self.state.macl,
            in_delay_slot: self.state.in_delay_slot,
            delay_slot_pc: self.state.delay_slot_pc,
            cycles: self.state.cycles,
        }
    }

    /// Clone pure guest architectural state (excluding caches) for SaveStates.
    #[inline]
    pub fn save_state(&self) -> Sh4State {
        self.state.clone()
    }

    /// Restore pure guest architectural state and invalidate all block caches.
    #[inline]
    pub fn load_state(&mut self, state: Sh4State) {
        self.state = state;
        self.executor.invalidate_all();
    }
}
