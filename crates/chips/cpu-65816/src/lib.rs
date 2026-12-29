// SPDX-License-Identifier: MIT
//! Clean-room WDC 65C816 CPU implementation.
//!
//! Designed for zero dynamic dispatch and zero heap allocation in hot loops:
//! callers implement [`Bus65816`] on their concrete system bus (e.g., SNES 5A22
//! Main CPU @ 3.58 MHz with FastROM/SlowROM/WRAM wait states, or SA-1 @ 10.74 MHz)
//! and invoke [`Cpu65816::step`] so the execution loop monomorphizes completely
//! at compile time.
//!
//! Implements all 256 WDC 65C816 opcodes in both 6502 Emulation mode (`E = 1`)
//! and 16-bit Native mode (`E = 0`), with exact instruction-level cycle counts,
//! internal (`idle`) bus cycles, 24-bit bank addressing, Direct Page wrapping
//! quirks, CMOS 8-bit and 16-bit BCD arithmetic, step-resumable `MVN`/`MVP` block
//! moves, `WAI`/`STP`/`WDM`, and all native & emulation interrupt vectors.

#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]

#[cfg(feature = "alloc")]
extern crate alloc;

mod alu;
pub mod disasm;
mod exec;
pub mod opcodes;

pub use disasm::{disassemble, disassemble_at, DisassembledInstruction};
pub use opcodes::{AddressingMode, OpcodeInfo, OPCODE_TABLE};

/// WDC 65C816 processor status (`P`) flag bit masks (`NVMXDIZC` / emulation `NV1BDIZC`).
pub mod flags {
    /// Carry flag (bit 0).
    pub const C: u8 = 0x01;
    /// Zero flag (bit 1).
    pub const Z: u8 = 0x02;
    /// IRQ Disable flag (bit 2).
    pub const I: u8 = 0x04;
    /// Decimal Mode flag (bit 3).
    pub const D: u8 = 0x08;
    /// Index register width flag (bit 4; `0` = 16-bit, `1` = 8-bit; forced `1` in emulation mode).
    pub const X: u8 = 0x10;
    /// Emulation-mode Break flag alias for bit 4 (pushed as `1` by `BRK`/`PHP`, `0` by `IRQ`/`NMI`).
    pub const B: u8 = X;
    /// Accumulator/Memory width flag (bit 5; `0` = 16-bit, `1` = 8-bit; forced `1` in emulation mode).
    pub const M: u8 = 0x20;
    /// Emulation-mode unused bit alias for bit 5 (always `1` in emulation mode).
    pub const U: u8 = M;
    /// Overflow flag (bit 6).
    pub const V: u8 = 0x40;
    /// Negative flag (bit 7).
    pub const N: u8 = 0x80;
}

/// Hardware and software interrupt vector addresses in Bank `$00`.
pub mod vectors {
    /// Native-mode `COP` vector (`$00FFE4..=$00FFE5`).
    pub const NATIVE_COP: u16 = 0xFFE4;
    /// Native-mode `BRK` vector (`$00FFE6..=$00FFE7`).
    pub const NATIVE_BRK: u16 = 0xFFE6;
    /// Native-mode `ABORT` vector (`$00FFE8..=$00FFE9`).
    pub const NATIVE_ABORT: u16 = 0xFFE8;
    /// Native-mode `NMI` vector (`$00FFEA..=$00FFEB`).
    pub const NATIVE_NMI: u16 = 0xFFEA;
    /// Native-mode `IRQ` vector (`$00FFEE..=$00FFEF`).
    pub const NATIVE_IRQ: u16 = 0xFFEE;

    /// Emulation-mode `COP` vector (`$00FFF4..=$00FFF5`).
    pub const EMUL_COP: u16 = 0xFFF4;
    /// Emulation-mode `ABORT` vector (`$00FFF8..=$00FFF9`).
    pub const EMUL_ABORT: u16 = 0xFFF8;
    /// Emulation-mode `NMI` vector (`$00FFFA..=$00FFFB`).
    pub const EMUL_NMI: u16 = 0xFFFA;
    /// Hardware `RESET` vector (`$00FFFC..=$00FFFD`, always enters emulation mode).
    pub const RESET: u16 = 0xFFFC;
    /// Emulation-mode `IRQ`/`BRK` vector (`$00FFFE..=$00FFFF`).
    pub const EMUL_IRQ: u16 = 0xFFFE;
}

/// Static-dispatch 24-bit WDC 65C816 memory bus interface.
///
/// Implementing this trait directly on a concrete system bus eliminates virtual
/// calls and lets the compiler inline fastmem / wait-state accounting straight
/// into [`Cpu65816::step`].
///
/// Every single CPU cycle executed by [`Cpu65816::step`] invokes exactly one of
/// [`Bus65816::read`] (or [`Bus65816::read_opcode`] / [`Bus65816::read_vector`]),
/// [`Bus65816::write`], or [`Bus65816::idle`], allowing concrete buses such as
/// the SNES 5A22 (6/8/12 master cycles) and SA-1 (10.74 MHz + contention waits)
/// to account for exact per-cycle bus timing without dynamic dispatch.
pub trait Bus65816 {
    /// Read one byte from the 24-bit address space (`addr & 0x00FF_FFFF`).
    fn read(&mut self, addr: u32) -> u8;

    /// Write one byte to the 24-bit address space (`addr & 0x00FF_FFFF`).
    fn write(&mut self, addr: u32, val: u8);

    /// Side-effect-free memory read used by disassemblers, debuggers, and tracing.
    fn peek(&self, addr: u32) -> u8;

    /// Called on each internal (`IO`) CPU cycle where neither `VDA` nor `VPA` is asserted.
    ///
    /// On SNES 5A22 this consumes 6 master cycles (3.58 MHz); on SA-1 it consumes
    /// 1 SA-1 cycle (2 master cycles @ 10.74 MHz).
    #[inline]
    fn idle(&mut self) {}

    /// Fetch an instruction opcode byte (`VPA = 1, VDA = 1`).
    ///
    /// Defaults to [`Bus65816::read`].
    #[inline]
    fn read_opcode(&mut self, addr: u32) -> u8 {
        self.read(addr)
    }

    /// Read a vector byte during `RESET`/`NMI`/`IRQ`/`ABORT`/`BRK`/`COP` (`VPB = 0, VDA = 1`).
    ///
    /// Defaults to [`Bus65816::read`].
    #[inline]
    fn read_vector(&mut self, addr: u32) -> u8 {
        self.read(addr)
    }
}

/// Snapshot of WDC 65C816 CPU state captured immediately before an instruction executes.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Cpu65816Trace {
    /// 16-bit Program Counter (`PC`) before execution.
    pub pc: u16,
    /// 8-bit Program Bank Register (`PBR`/`K`) before execution.
    pub pbr: u8,
    /// Primary opcode byte.
    pub opcode: u8,
    /// Raw encoded instruction bytes (indices `len..4` are 0).
    pub bytes: [u8; 4],
    /// Encoded instruction length in bytes (`1..=4`).
    pub len: u8,
    /// 16-bit Accumulator (`C = B:A`) before execution.
    pub a: u16,
    /// Index register `X` before execution.
    pub x: u16,
    /// Index register `Y` before execution.
    pub y: u16,
    /// Stack pointer `S` before execution.
    pub s: u16,
    /// Direct Page register `D` before execution.
    pub d: u16,
    /// Data Bank Register (`DBR`/`B`) before execution.
    pub dbr: u8,
    /// Processor status register (`P`) before execution.
    pub p: u8,
    /// Emulation mode flag (`E`) before execution.
    pub emulation: bool,
    /// Waiting for interrupt (`WAI`) state before execution.
    pub waiting: bool,
    /// Stopped (`STP`) state before execution.
    pub stopped: bool,
    /// Total elapsed CPU cycles before execution.
    pub cycles: u64,
}

/// Deterministic fixed-size serialized state length in bytes for [`Cpu65816::to_bytes`].
pub const CPU_65816_STATE_BYTES: usize = 28;

/// Clean-room WDC 65C816 CPU core.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Cpu65816 {
    /// 16-bit Accumulator (`C`: low byte `A`, high byte `B`).
    pub(crate) a: u16,
    /// Index register `X` (high byte forced `0x00` when `X = 1` or `E = 1`).
    pub(crate) x: u16,
    /// Index register `Y` (high byte forced `0x00` when `X = 1` or `E = 1`).
    pub(crate) y: u16,
    /// Stack pointer `S` (high byte forced `0x01` in emulation mode `E = 1`).
    pub(crate) s: u16,
    /// 16-bit Direct Page register `D`.
    pub(crate) d: u16,
    /// 16-bit Program Counter `PC`.
    pub(crate) pc: u16,
    /// 8-bit Program Bank Register `PBR` (`K`).
    pub(crate) pbr: u8,
    /// 8-bit Data Bank Register `DBR` (`B`).
    pub(crate) dbr: u8,
    /// Processor status register `P` (`NVMXDIZC` / emulation `NV1BDIZC`).
    pub(crate) p: u8,
    /// Emulation mode flag (`E`: `true` = 6502 emulation, `false` = 65816 native).
    pub(crate) emulation: bool,
    /// True after executing `WAI` until `NMI`, `IRQ`, `ABORT`, or `RESET`.
    pub(crate) waiting: bool,
    /// True after executing `STP` until `RESET`.
    pub(crate) stopped: bool,
    /// Edge-triggered `NMI` input line state.
    pub(crate) nmi_line: bool,
    /// Latched pending `NMI` edge awaiting service.
    pub(crate) nmi_pending: bool,
    /// Level-sensitive `IRQ` input line state.
    pub(crate) irq_line: bool,
    /// One-shot latched `IRQ` trigger from [`Cpu65816::irq`].
    pub(crate) irq_pending: bool,
    /// Edge-triggered `ABORT` input line state.
    pub(crate) abort_line: bool,
    /// Latched pending `ABORT` edge awaiting service.
    pub(crate) abort_pending: bool,
    /// Previous `I` flag sampled before `CLI`/`SEI`/`REP`/`SEP`/`PLP` to model
    /// 65xx penultimate-cycle IRQ polling latency.
    pub(crate) delayed_irq_i: Option<bool>,
    /// Total elapsed CPU cycles executed.
    pub(crate) cycles: u64,
}

impl Default for Cpu65816 {
    fn default() -> Self {
        Self::new()
    }
}

impl Cpu65816 {
    /// Construct a WDC 65C816 CPU in deterministic power-on state
    /// (`E = 1`, `M = 1`, `X = 1`, `I = 1`, `D = 0`, `S = 0x01FF`, `P = 0x34`).
    pub const fn new() -> Self {
        Self {
            a: 0x0000,
            x: 0x0000,
            y: 0x0000,
            s: 0x01FF,
            d: 0x0000,
            pc: 0x0000,
            pbr: 0x00,
            dbr: 0x00,
            p: flags::M | flags::X | flags::I,
            emulation: true,
            waiting: false,
            stopped: false,
            nmi_line: false,
            nmi_pending: false,
            irq_line: false,
            irq_pending: false,
            abort_line: false,
            abort_pending: false,
            delayed_irq_i: None,
            cycles: 0,
        }
    }

    /// Cold power-on initialization followed by the hardware `RESET` sequence.
    pub fn power_on<B: Bus65816>(&mut self, bus: &mut B) {
        *self = Self::new();
        self.reset(bus);
    }

    /// Execute the 7-cycle hardware `RESET` sequence.
    ///
    /// Enters 6502 emulation mode (`E = 1`, `M = 1`, `X = 1`, `I = 1`, `D = 0`),
    /// clears `D`, `DBR`, `PBR`, `XH`, `YH`, forces `SH = 0x01`, exits `WAI`/`STP`,
    /// clears pending interrupt latches, and loads `PC` from `$00FFFC..=$00FFFD`.
    pub fn reset<B: Bus65816>(&mut self, bus: &mut B) {
        self.emulation = true;
        self.d = 0x0000;
        self.dbr = 0x00;
        self.pbr = 0x00;
        self.x &= 0x00FF;
        self.y &= 0x00FF;
        self.s = 0x0100 | (self.s & 0x00FF);
        self.p = (self.p & !flags::D) | flags::M | flags::X | flags::I;
        self.waiting = false;
        self.stopped = false;
        self.nmi_pending = false;
        self.irq_pending = false;
        self.abort_pending = false;
        self.delayed_irq_i = None;

        // 5 internal/suppressed cycles + 2 vector fetch cycles = 7 cycles total.
        bus.idle();
        bus.idle();
        bus.idle();
        bus.idle();
        bus.idle();
        let lo = bus.read_vector(u32::from(vectors::RESET));
        let hi = bus.read_vector(u32::from(vectors::RESET.wrapping_add(1)));
        self.pc = u16::from_le_bytes([lo, hi]);
        self.cycles = self.cycles.wrapping_add(7);
    }

    // ---- Register getters & setters ----

    /// Read the 16-bit Accumulator (`C = B:A`).
    #[inline]
    pub const fn a(&self) -> u16 {
        self.a
    }

    /// Write the 16-bit Accumulator (`C = B:A`).
    #[inline]
    pub fn set_a(&mut self, val: u16) {
        self.a = val;
    }

    /// Read the low byte (`A`) of the Accumulator.
    #[inline]
    pub const fn a_lo(&self) -> u8 {
        self.a as u8
    }

    /// Write the low byte (`A`) of the Accumulator while preserving high byte (`B`).
    #[inline]
    pub fn set_a_lo(&mut self, val: u8) {
        self.a = (self.a & 0xFF00) | u16::from(val);
    }

    /// Read the high byte (`B`) of the Accumulator.
    #[inline]
    pub const fn a_hi(&self) -> u8 {
        (self.a >> 8) as u8
    }

    /// Write the high byte (`B`) of the Accumulator while preserving low byte (`A`).
    #[inline]
    pub fn set_a_hi(&mut self, val: u8) {
        self.a = (self.a & 0x00FF) | (u16::from(val) << 8);
    }

    /// Read index register `X`.
    #[inline]
    pub const fn x(&self) -> u16 {
        self.x
    }

    /// Write index register `X`.
    #[inline]
    pub fn set_x(&mut self, val: u16) {
        self.x = val;
    }

    /// Read index register `Y`.
    #[inline]
    pub const fn y(&self) -> u16 {
        self.y
    }

    /// Write index register `Y`.
    #[inline]
    pub fn set_y(&mut self, val: u16) {
        self.y = val;
    }

    /// Read stack pointer `S`.
    #[inline]
    pub const fn s(&self) -> u16 {
        self.s
    }

    /// Write stack pointer `S`.
    #[inline]
    pub fn set_s(&mut self, val: u16) {
        self.s = val;
    }

    /// Read 16-bit Direct Page register `D`.
    #[inline]
    pub const fn d(&self) -> u16 {
        self.d
    }

    /// Write 16-bit Direct Page register `D`.
    #[inline]
    pub fn set_d(&mut self, val: u16) {
        self.d = val;
    }

    /// Read 16-bit Program Counter `PC`.
    #[inline]
    pub const fn pc(&self) -> u16 {
        self.pc
    }

    /// Write 16-bit Program Counter `PC`.
    #[inline]
    pub fn set_pc(&mut self, val: u16) {
        self.pc = val;
    }

    /// Read the full 24-bit program address `(pbr << 16) | pc`.
    #[inline]
    pub const fn pc24(&self) -> u32 {
        ((self.pbr as u32) << 16) | (self.pc as u32)
    }

    /// Read Program Bank Register `PBR` (`K`).
    #[inline]
    pub const fn pbr(&self) -> u8 {
        self.pbr
    }

    /// Write Program Bank Register `PBR` (`K`).
    #[inline]
    pub fn set_pbr(&mut self, val: u8) {
        self.pbr = val;
    }

    /// Read Data Bank Register `DBR` (`B`).
    #[inline]
    pub const fn dbr(&self) -> u8 {
        self.dbr
    }

    /// Write Data Bank Register `DBR` (`B`).
    #[inline]
    pub fn set_dbr(&mut self, val: u8) {
        self.dbr = val;
    }

    /// Read Processor Status register `P`.
    #[inline]
    pub const fn p(&self) -> u8 {
        self.p
    }

    /// Write Processor Status register `P`.
    #[inline]
    pub fn set_p(&mut self, val: u8) {
        self.p = val;
    }

    /// Read Emulation mode flag (`E`).
    #[inline]
    pub const fn emulation(&self) -> bool {
        self.emulation
    }

    /// Write Emulation mode flag (`E`).
    ///
    /// Entering emulation mode (`val == true`) enforces WDC 65C816 hardware
    /// invariants (`P |= M | X`, `XH = 0`, `YH = 0`, `SH = 0x01`).
    #[inline]
    pub fn set_emulation(&mut self, val: bool) {
        self.emulation = val;
        if val {
            self.normalize_mode_registers();
        }
    }

    /// Query whether the CPU is waiting for an interrupt after executing `WAI`.
    #[inline]
    pub const fn waiting(&self) -> bool {
        self.waiting
    }

    /// Set the `WAI` waiting state directly.
    #[inline]
    pub fn set_waiting(&mut self, val: bool) {
        self.waiting = val;
    }

    /// Query whether the CPU is halted after executing `STP` (until `reset`).
    #[inline]
    pub const fn stopped(&self) -> bool {
        self.stopped
    }

    /// Set the `STP` stopped state directly.
    #[inline]
    pub fn set_stopped(&mut self, val: bool) {
        self.stopped = val;
    }

    /// Read total elapsed CPU cycles.
    #[inline]
    pub const fn cycles(&self) -> u64 {
        self.cycles
    }

    /// Set total elapsed CPU cycles.
    #[inline]
    pub fn set_cycles(&mut self, val: u64) {
        self.cycles = val;
    }

    // ---- Flag helpers ----

    /// Return whether a specific processor status flag bit is set.
    #[inline]
    pub const fn get_flag(&self, mask: u8) -> bool {
        (self.p & mask) != 0
    }

    /// Set or clear a specific processor status flag bit.
    #[inline]
    pub fn set_flag(&mut self, mask: u8, value: bool) {
        if value {
            self.p |= mask;
        } else {
            self.p &= !mask;
        }
    }

    /// Effective 8-bit Accumulator/Memory mode (`true` when `E = 1` or `M = 1`).
    #[inline]
    pub const fn flag_m(&self) -> bool {
        self.emulation || (self.p & flags::M) != 0
    }

    /// Effective 8-bit Index register mode (`true` when `E = 1` or `X = 1`).
    #[inline]
    pub const fn flag_x(&self) -> bool {
        self.emulation || (self.p & flags::X) != 0
    }

    /// Carry flag (`C`).
    #[inline]
    pub const fn flag_c(&self) -> bool {
        (self.p & flags::C) != 0
    }

    /// Zero flag (`Z`).
    #[inline]
    pub const fn flag_z(&self) -> bool {
        (self.p & flags::Z) != 0
    }

    /// IRQ Disable flag (`I`).
    #[inline]
    pub const fn flag_i(&self) -> bool {
        (self.p & flags::I) != 0
    }

    /// Decimal Mode flag (`D`).
    #[inline]
    pub const fn flag_d(&self) -> bool {
        (self.p & flags::D) != 0
    }

    /// Overflow flag (`V`).
    #[inline]
    pub const fn flag_v(&self) -> bool {
        (self.p & flags::V) != 0
    }

    /// Negative flag (`N`).
    #[inline]
    pub const fn flag_n(&self) -> bool {
        (self.p & flags::N) != 0
    }

    /// Enforce hardware register invariants after mode/flag mutations (`XCE`/`REP`/`SEP`/`PLP`/`RTI`).
    #[inline]
    pub(crate) fn normalize_mode_registers(&mut self) {
        if self.emulation {
            self.p |= flags::M | flags::X;
            self.x &= 0x00FF;
            self.y &= 0x00FF;
            self.s = 0x0100 | (self.s & 0x00FF);
        } else if (self.p & flags::X) != 0 {
            self.x &= 0x00FF;
            self.y &= 0x00FF;
        }
    }

    // ---- Interrupt controls ----

    /// Latch a pending Non-Maskable Interrupt (`NMI`) edge.
    #[inline]
    pub fn nmi(&mut self) {
        self.nmi_pending = true;
    }

    /// Drive the edge-triggered `NMI` input line (`true` = asserted / active).
    ///
    /// A `false -> true` transition latches a pending NMI.
    #[inline]
    pub fn set_nmi_line(&mut self, asserted: bool) {
        if asserted && !self.nmi_line {
            self.nmi_pending = true;
        }
        self.nmi_line = asserted;
    }

    /// Query whether an `NMI` edge is currently latched and awaiting service.
    #[inline]
    pub const fn nmi_pending(&self) -> bool {
        self.nmi_pending
    }

    /// Latch a one-shot maskable `IRQ` request (cleared automatically once serviced).
    ///
    /// For level-sensitive hardware IRQ lines (such as SNES H/V timers or SA-1 IRQs),
    /// use [`Cpu65816::set_irq_line`].
    #[inline]
    pub fn irq(&mut self) {
        self.irq_pending = true;
    }

    /// Clear any one-shot latched `IRQ` request triggered by [`Cpu65816::irq`].
    #[inline]
    pub fn clear_irq(&mut self) {
        self.irq_pending = false;
    }

    /// Drive the level-sensitive `IRQ` input line (`true` = asserted / active).
    #[inline]
    pub fn set_irq_line(&mut self, asserted: bool) {
        self.irq_line = asserted;
    }

    /// Query whether the level-sensitive `IRQ` input line is currently asserted.
    #[inline]
    pub const fn irq_line(&self) -> bool {
        self.irq_line
    }

    /// Latch a pending `ABORT` hardware interrupt edge.
    #[inline]
    pub fn abort(&mut self) {
        self.abort_pending = true;
    }

    /// Drive the edge-triggered `ABORT` input line (`true` = asserted / active).
    #[inline]
    pub fn set_abort_line(&mut self, asserted: bool) {
        if asserted && !self.abort_line {
            self.abort_pending = true;
        }
        self.abort_line = asserted;
    }

    /// Query whether an `ABORT` edge is currently latched and awaiting service.
    #[inline]
    pub const fn abort_pending(&self) -> bool {
        self.abort_pending
    }

    // ---- Execution & tracing ----

    /// Capture a side-effect-free trace snapshot of the current instruction at `(pbr, pc)`.
    pub fn trace_snapshot<B: Bus65816>(&self, bus: &B) -> Cpu65816Trace {
        let dis = disassemble(self, bus);
        Cpu65816Trace {
            pc: self.pc,
            pbr: self.pbr,
            opcode: dis.opcode,
            bytes: dis.bytes,
            len: dis.len,
            a: self.a,
            x: self.x,
            y: self.y,
            s: self.s,
            d: self.d,
            dbr: self.dbr,
            p: self.p,
            emulation: self.emulation,
            waiting: self.waiting,
            stopped: self.stopped,
            cycles: self.cycles,
        }
    }

    /// Execute one instruction (or service a pending `ABORT`/`NMI`/`IRQ`, or one
    /// idle cycle while in `WAI`/`STP`) and return exact elapsed CPU cycles.
    ///
    /// Hot-loop execution entry point: zero dynamic dispatch, zero heap allocations.
    #[inline]
    pub fn step<B: Bus65816>(&mut self, bus: &mut B) -> u8 {
        self.step_internal(bus)
    }

    /// Capture a pre-execution trace snapshot, execute one step, and return `(cycles, trace)`.
    pub fn step_with_trace<B: Bus65816>(&mut self, bus: &mut B) -> (u8, Cpu65816Trace) {
        let trace = self.trace_snapshot(bus);
        let cyc = self.step_internal(bus);
        (cyc, trace)
    }

    /// Execute instructions until at least `target_cycles` have elapsed, returning
    /// the actual CPU cycles executed.
    pub fn run_cycles<B: Bus65816>(&mut self, bus: &mut B, target_cycles: u32) -> u32 {
        let mut elapsed = 0u32;
        while elapsed < target_cycles {
            elapsed += u32::from(self.step_internal(bus));
        }
        elapsed
    }

    // ---- Deterministic binary SaveState serialization ----

    /// Serialize complete CPU state into a deterministic 28-byte little-endian snapshot.
    pub fn to_bytes(&self) -> [u8; CPU_65816_STATE_BYTES] {
        let mut out = [0u8; CPU_65816_STATE_BYTES];
        out[0..2].copy_from_slice(&self.a.to_le_bytes());
        out[2..4].copy_from_slice(&self.x.to_le_bytes());
        out[4..6].copy_from_slice(&self.y.to_le_bytes());
        out[6..8].copy_from_slice(&self.s.to_le_bytes());
        out[8..10].copy_from_slice(&self.d.to_le_bytes());
        out[10..12].copy_from_slice(&self.pc.to_le_bytes());
        out[12] = self.pbr;
        out[13] = self.dbr;
        out[14] = self.p;

        let mut bits0 = 0u8;
        if self.emulation {
            bits0 |= 1 << 0;
        }
        if self.waiting {
            bits0 |= 1 << 1;
        }
        if self.stopped {
            bits0 |= 1 << 2;
        }
        if self.nmi_line {
            bits0 |= 1 << 3;
        }
        if self.nmi_pending {
            bits0 |= 1 << 4;
        }
        if self.irq_line {
            bits0 |= 1 << 5;
        }
        if self.irq_pending {
            bits0 |= 1 << 6;
        }
        if self.abort_line {
            bits0 |= 1 << 7;
        }
        out[15] = bits0;

        let mut bits1 = 0u8;
        if self.abort_pending {
            bits1 |= 1 << 0;
        }
        out[16] = bits1;
        out[17] = match self.delayed_irq_i {
            None => 0,
            Some(false) => 1,
            Some(true) => 2,
        };
        out[18..20].copy_from_slice(&[0, 0]);
        out[20..28].copy_from_slice(&self.cycles.to_le_bytes());
        out
    }

    /// Restore complete CPU state from a 28-byte snapshot produced by [`Cpu65816::to_bytes`].
    pub fn from_bytes(bytes: &[u8; CPU_65816_STATE_BYTES]) -> Self {
        let bits0 = bytes[15];
        let bits1 = bytes[16];
        let delayed_irq_i = match bytes[17] {
            1 => Some(false),
            2 => Some(true),
            _ => None,
        };
        let mut cyc = [0u8; 8];
        cyc.copy_from_slice(&bytes[20..28]);
        Self {
            a: u16::from_le_bytes([bytes[0], bytes[1]]),
            x: u16::from_le_bytes([bytes[2], bytes[3]]),
            y: u16::from_le_bytes([bytes[4], bytes[5]]),
            s: u16::from_le_bytes([bytes[6], bytes[7]]),
            d: u16::from_le_bytes([bytes[8], bytes[9]]),
            pc: u16::from_le_bytes([bytes[10], bytes[11]]),
            pbr: bytes[12],
            dbr: bytes[13],
            p: bytes[14],
            emulation: (bits0 & (1 << 0)) != 0,
            waiting: (bits0 & (1 << 1)) != 0,
            stopped: (bits0 & (1 << 2)) != 0,
            nmi_line: (bits0 & (1 << 3)) != 0,
            nmi_pending: (bits0 & (1 << 4)) != 0,
            irq_line: (bits0 & (1 << 5)) != 0,
            irq_pending: (bits0 & (1 << 6)) != 0,
            abort_line: (bits0 & (1 << 7)) != 0,
            abort_pending: (bits1 & (1 << 0)) != 0,
            delayed_irq_i,
            cycles: u64::from_le_bytes(cyc),
        }
    }
}
