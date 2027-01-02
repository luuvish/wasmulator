// SPDX-License-Identifier: MIT
//! Clean-room MOS 6502 and Ricoh 2A03 CPU implementation.
//!
//! Designed for zero dynamic dispatch and zero heap allocation in hot loops:
//! callers implement [`Bus6502`] on their system bus and invoke [`Cpu6502::step`]
//! so the execution loop monomorphizes completely at compile time.

#![no_std]
#![forbid(unsafe_code)]

#[cfg(feature = "alloc")]
extern crate alloc;

pub mod disasm;
mod exec;
pub mod opcodes;

pub use disasm::{disassemble_at, DisassembledInstruction};
pub use opcodes::{AddressingMode, OpcodeInfo, OPCODE_TABLE};

/// Processor status (`P`) flag bit masks (`NV-BDIZC`).
pub mod flags {
    /// Carry flag (bit 0).
    pub const C: u8 = 0x01;
    /// Zero flag (bit 1).
    pub const Z: u8 = 0x02;
    /// Interrupt Disable flag (bit 2).
    pub const I: u8 = 0x04;
    /// Decimal Mode flag (bit 3; stored on 2A03, ignored by ADC/SBC when disabled).
    pub const D: u8 = 0x08;
    /// Break flag (bit 4; pushed as 1 by PHP/BRK, 0 by IRQ/NMI).
    pub const B: u8 = 0x10;
    /// Unused flag (bit 5; always reads/pushes as 1).
    pub const U: u8 = 0x20;
    /// Overflow flag (bit 6).
    pub const V: u8 = 0x40;
    /// Negative flag (bit 7).
    pub const N: u8 = 0x80;
}

/// Hardware interrupt / reset vector addresses.
pub mod vectors {
    /// Non-Maskable Interrupt vector (`$FFFA..=$FFFB`).
    pub const NMI: u16 = 0xFFFA;
    /// Hardware Reset vector (`$FFFC..=$FFFD`).
    pub const RESET: u16 = 0xFFFC;
    /// IRQ / BRK vector (`$FFFE..=$FFFF`).
    pub const IRQ: u16 = 0xFFFE;
}

/// Static-dispatch 6502 memory bus interface.
///
/// Implementing this trait directly on a concrete system bus eliminates virtual
/// calls and lets the compiler inline fastmem lookups into [`Cpu6502::step`].
pub trait Bus6502 {
    /// Read one byte from the 16-bit address space (may trigger MMIO side effects).
    fn read(&mut self, addr: u16) -> u8;

    /// Write one byte to the 16-bit address space.
    fn write(&mut self, addr: u16, val: u8);

    /// Side-effect-free memory read used by disassemblers, debuggers, and tracing.
    fn peek(&self, addr: u16) -> u8;

    /// Poll and consume a pending NMI edge that asserted mid-instruction during
    /// `BRK` or `IRQ` (cycles T0..T4) before the T5 vector fetch, allowing NMI to
    /// hijack the vector to `$FFFA`.
    #[inline]
    fn take_nmi_hijack(&mut self) -> bool {
        false
    }

    /// Optional per-cycle bus tick invoked once at the start of every CPU clock cycle
    /// (including `RDY`-stalled read cycles, `RESET`, and `JAM` idle cycles).
    ///
    /// Default no-op: compiles away with zero overhead on buses that advance peripherals
    /// inside `read`/`write` (such as `sys-nes`), while letting cycle-exact systems like
    /// Commodore 64 (`sys-c64`) advance VIC-II, CIA 6526, and SID on every CPU cycle.
    #[inline]
    fn on_cycle(&mut self) {}

    /// Optional hardware `RDY` stall input (`true` = `RDY` pulled low, e.g., C64 VIC-II
    /// `BA` low during badlines and sprite DMA, or Atari 2600 TIA `WSYNC`).
    ///
    /// Per NMOS 6502 / MOS 6510 hardware, `RDY` stalls only **read** cycles (never write
    /// cycles): while `rdy_low()` returns `true` on a read cycle, [`Cpu6502`] advances the
    /// bus one cycle at a time via [`Bus6502::on_cycle`] without completing the read until
    /// `rdy_low()` becomes `false`.
    ///
    /// Default `false`: compiles completely away via static dispatch when unused.
    #[inline]
    fn rdy_low(&self) -> bool {
        false
    }
}

/// Configuration for selecting between standard NMOS 6502 and Ricoh 2A03 (NES).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Cpu6502Config {
    /// Enable BCD arithmetic in `ADC`/`SBC`/`ARR`.
    /// `true` for MOS 6502, `false` for Ricoh 2A03 (NES).
    pub decimal_mode: bool,
}

impl Cpu6502Config {
    /// Configuration for the NES Ricoh 2A03 (decimal arithmetic disabled).
    pub const fn ricoh_2a03() -> Self {
        Self {
            decimal_mode: false,
        }
    }

    /// Configuration for the standard NMOS MOS 6502 (decimal arithmetic enabled).
    pub const fn mos_6502() -> Self {
        Self { decimal_mode: true }
    }

    /// Configuration for the Commodore 64 MOS 6510 (NMOS 6502 ISA with BCD decimal mode enabled;
    /// on-chip `$00`/`$01` I/O port and PLA banking are decoded by the system bus).
    pub const fn mos_6510() -> Self {
        Self::mos_6502()
    }
}

impl Default for Cpu6502Config {
    fn default() -> Self {
        Self::ricoh_2a03()
    }
}

/// Snapshot of CPU state captured immediately before an instruction executes.
///
/// Matches the fields required by `nestest` golden logs and `DebugInspector`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Cpu6502Trace {
    /// Program counter of the instruction.
    pub pc: u16,
    /// Primary opcode byte.
    pub opcode: u8,
    /// Raw instruction bytes (up to 3 bytes; entries beyond `len` are 0).
    pub bytes: [u8; 3],
    /// Encoded instruction length in bytes (`1..=3`).
    pub len: u8,
    /// Accumulator before execution.
    pub a: u8,
    /// Index register X before execution.
    pub x: u8,
    /// Index register Y before execution.
    pub y: u8,
    /// Stack pointer before execution.
    pub sp: u8,
    /// Processor status register (`P`) before execution.
    pub p: u8,
    /// Total elapsed CPU cycles before execution.
    pub cycles: u64,
}

/// Clean-room MOS 6502 / Ricoh 2A03 CPU core.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Cpu6502 {
    /// Accumulator.
    pub a: u8,
    /// Index register X.
    pub x: u8,
    /// Index register Y.
    pub y: u8,
    /// Stack pointer (`$0100 | sp`).
    pub sp: u8,
    /// Program counter.
    pub pc: u16,
    /// Processor status flags (`NV-BDIZC`).
    pub p: u8,
    /// Total CPU cycles executed.
    pub cycles: u64,
    /// Enable BCD arithmetic in `ADC`/`SBC`/`ARR` (`false` on Ricoh 2A03).
    pub decimal_mode: bool,
    /// Current state of the NMI input line (for rising-edge detection).
    nmi_line: bool,
    /// Latched pending NMI edge awaiting service.
    nmi_pending: bool,
    /// Current state of the level-sensitive IRQ line.
    irq_line: bool,
    /// Previous `I` flag sampled before `CLI`/`SEI`/`PLP` to model 6502
    /// penultimate-cycle IRQ polling latency.
    delayed_irq_i: Option<bool>,
    /// True after executing a `JAM`/`KIL` undocumented halt opcode until reset.
    jammed: bool,
}

impl Default for Cpu6502 {
    fn default() -> Self {
        Self::new(Cpu6502Config::ricoh_2a03())
    }
}

impl Cpu6502 {
    /// Construct a CPU in power-on register state (not yet having fetched the reset vector).
    pub const fn new(config: Cpu6502Config) -> Self {
        Self {
            a: 0,
            x: 0,
            y: 0,
            sp: 0xFD,
            pc: 0x0000,
            p: flags::I | flags::U,
            cycles: 0,
            decimal_mode: config.decimal_mode,
            nmi_line: false,
            nmi_pending: false,
            irq_line: false,
            delayed_irq_i: None,
            jammed: false,
        }
    }

    /// Construct a Ricoh 2A03 (NES) CPU with decimal mode disabled.
    pub const fn new_2a03() -> Self {
        Self::new(Cpu6502Config::ricoh_2a03())
    }

    /// Construct a standard NMOS MOS 6502 CPU with decimal mode enabled.
    pub const fn new_6502() -> Self {
        Self::new(Cpu6502Config::mos_6502())
    }

    /// Construct a Commodore 64 MOS 6510 CPU (NMOS 6502 ISA with BCD decimal mode enabled).
    pub const fn new_6510() -> Self {
        Self::new(Cpu6502Config::mos_6510())
    }

    /// Power-on initialization followed by the 7-cycle hardware RESET sequence.
    ///
    /// Leaves `A=0, X=0, Y=0, SP=0xFD, P=0x24, cycles=7` and `PC` loaded from `$FFFC..=$FFFD`.
    pub fn power_on<B: Bus6502>(&mut self, bus: &mut B) {
        self.a = 0;
        self.x = 0;
        self.y = 0;
        self.sp = 0x00;
        self.p = flags::I | flags::U;
        self.cycles = 0;
        self.nmi_line = false;
        self.nmi_pending = false;
        self.irq_line = false;
        self.delayed_irq_i = None;
        self.jammed = false;
        self.reset(bus);
    }

    /// Execute the 7-cycle hardware RESET sequence.
    ///
    /// Matches MOS 6502 / 2A03 reset behavior: preserves `A`, `X`, `Y`, decrements `SP`
    /// by 3 via suppressed stack writes (dummy reads), sets `I = 1`, clears `jammed` and
    /// any pending NMI edge, loads `PC` from `$FFFC..=$FFFD`, and adds 7 cycles.
    pub fn reset<B: Bus6502>(&mut self, bus: &mut B) {
        self.jammed = false;
        self.nmi_pending = false;
        self.delayed_irq_i = None;
        // T0, T1: dummy reads at PC
        bus.on_cycle();
        let _ = bus.read(self.pc);
        bus.on_cycle();
        let _ = bus.read(self.pc);
        // T2, T3, T4: 3 suppressed stack pushes (reads) decrementing SP
        bus.on_cycle();
        let _ = bus.read(0x0100 | u16::from(self.sp));
        self.sp = self.sp.wrapping_sub(1);
        bus.on_cycle();
        let _ = bus.read(0x0100 | u16::from(self.sp));
        self.sp = self.sp.wrapping_sub(1);
        bus.on_cycle();
        let _ = bus.read(0x0100 | u16::from(self.sp));
        self.sp = self.sp.wrapping_sub(1);
        self.set_flag(flags::I, true);
        self.p |= flags::U;
        // T5, T6: fetch reset vector
        bus.on_cycle();
        let lo = bus.read(vectors::RESET);
        bus.on_cycle();
        let hi = bus.read(vectors::RESET.wrapping_add(1));
        self.pc = u16::from_le_bytes([lo, hi]);
        self.cycles = self.cycles.wrapping_add(7);
    }

    /// Drive the edge-triggered NMI input line (`true` = asserted / active).
    ///
    /// A `false -> true` transition latches a pending NMI.
    #[inline]
    pub fn set_nmi_line(&mut self, asserted: bool) {
        if asserted && !self.nmi_line {
            self.nmi_pending = true;
        }
        self.nmi_line = asserted;
    }

    /// Directly trigger a pending NMI edge (convenience wrapper for pulse-style callers).
    #[inline]
    pub fn trigger_nmi(&mut self) {
        self.nmi_pending = true;
    }

    /// Query whether an NMI edge is currently latched and awaiting service.
    #[inline]
    pub const fn nmi_pending(&self) -> bool {
        self.nmi_pending
    }

    /// Query the current state of the NMI input line.
    #[inline]
    pub const fn nmi_line(&self) -> bool {
        self.nmi_line
    }

    /// Drive the level-sensitive IRQ input line (`true` = asserted / active).
    #[inline]
    pub fn set_irq_line(&mut self, asserted: bool) {
        self.irq_line = asserted;
    }

    /// Query whether the IRQ input line is currently asserted.
    #[inline]
    pub const fn irq_line(&self) -> bool {
        self.irq_line
    }

    /// Query whether the CPU is halted by an undocumented `JAM`/`KIL` opcode.
    #[inline]
    pub const fn is_jammed(&self) -> bool {
        self.jammed
    }

    /// Return whether a specific processor status flag bit is set.
    #[inline]
    pub const fn get_flag(&self, mask: u8) -> bool {
        (self.p & mask) != 0
    }

    /// Set or clear a processor status flag bit.
    #[inline]
    pub fn set_flag(&mut self, mask: u8, value: bool) {
        if value {
            self.p |= mask;
        } else {
            self.p &= !mask;
        }
    }

    /// Set the status register while enforcing architectural bit 5 (`U = 1`) and bit 4 (`B = 0`).
    #[inline]
    pub fn set_p(&mut self, val: u8) {
        self.p = (val & !flags::B) | flags::U;
    }

    /// Capture a side-effect-free trace snapshot of the current instruction at `self.pc`.
    pub fn trace_snapshot<B: Bus6502>(&self, bus: &B) -> Cpu6502Trace {
        let opcode = bus.peek(self.pc);
        let info = &OPCODE_TABLE[usize::from(opcode)];
        let len = info.mode.instruction_len();
        let mut bytes = [0u8; 3];
        bytes[0] = opcode;
        if len >= 2 {
            bytes[1] = bus.peek(self.pc.wrapping_add(1));
        }
        if len >= 3 {
            bytes[2] = bus.peek(self.pc.wrapping_add(2));
        }
        Cpu6502Trace {
            pc: self.pc,
            opcode,
            bytes,
            len,
            a: self.a,
            x: self.x,
            y: self.y,
            sp: self.sp,
            p: self.p,
            cycles: self.cycles,
        }
    }

    /// Execute one instruction (or service a pending NMI/IRQ) and return elapsed CPU cycles.
    ///
    /// This is the hot-loop execution entry point: zero dynamic dispatch, zero allocations.
    /// Saturates at `u8::MAX` only if a bus holds `RDY` low for more than 255 cycles in a single
    /// instruction (see [`Cpu6502::step_exact`] for exact `u32` cycle counts; `self.cycles` always
    /// records the exact un-clamped total).
    #[inline]
    pub fn step<B: Bus6502>(&mut self, bus: &mut B) -> u8 {
        self.step_internal(bus).min(u32::from(u8::MAX)) as u8
    }

    /// Execute one instruction (or service a pending NMI/IRQ) and return the exact elapsed CPU
    /// cycle count as `u32` (including any `RDY` stall cycles).
    #[inline]
    pub fn step_exact<B: Bus6502>(&mut self, bus: &mut B) -> u32 {
        self.step_internal(bus)
    }

    /// Capture a pre-execution trace snapshot, execute one step, and return `(cycles, trace)`.
    pub fn step_with_trace<B: Bus6502>(&mut self, bus: &mut B) -> (u8, Cpu6502Trace) {
        let trace = self.trace_snapshot(bus);
        let cyc = self.step_internal(bus).min(u32::from(u8::MAX)) as u8;
        (cyc, trace)
    }

    /// Execute instructions until at least `target_cycles` have elapsed, returning actual cycles run.
    pub fn run_cycles<B: Bus6502>(&mut self, bus: &mut B, target_cycles: u32) -> u32 {
        let mut elapsed = 0u32;
        while elapsed < target_cycles {
            elapsed = elapsed.saturating_add(self.step_internal(bus));
        }
        elapsed
    }

    /// Serialize CPU state into a deterministic 20-byte little-endian snapshot.
    pub fn to_bytes(&self) -> [u8; 20] {
        let mut out = [0u8; 20];
        out[0] = self.a;
        out[1] = self.x;
        out[2] = self.y;
        out[3] = self.sp;
        let pc = self.pc.to_le_bytes();
        out[4] = pc[0];
        out[5] = pc[1];
        out[6] = self.p;
        let cyc = self.cycles.to_le_bytes();
        out[7..15].copy_from_slice(&cyc);
        let mut bits = 0u8;
        if self.decimal_mode {
            bits |= 1 << 0;
        }
        if self.nmi_line {
            bits |= 1 << 1;
        }
        if self.nmi_pending {
            bits |= 1 << 2;
        }
        if self.irq_line {
            bits |= 1 << 3;
        }
        if self.jammed {
            bits |= 1 << 4;
        }
        out[15] = bits;
        out[16] = match self.delayed_irq_i {
            None => 0,
            Some(false) => 1,
            Some(true) => 2,
        };
        out
    }

    /// Restore CPU state from a 20-byte snapshot produced by [`Cpu6502::to_bytes`].
    pub fn from_bytes(bytes: &[u8; 20]) -> Self {
        let bits = bytes[15];
        let delayed_irq_i = match bytes[16] {
            1 => Some(false),
            2 => Some(true),
            _ => None,
        };
        let mut cyc = [0u8; 8];
        cyc.copy_from_slice(&bytes[7..15]);
        Self {
            a: bytes[0],
            x: bytes[1],
            y: bytes[2],
            sp: bytes[3],
            pc: u16::from_le_bytes([bytes[4], bytes[5]]),
            p: bytes[6],
            cycles: u64::from_le_bytes(cyc),
            decimal_mode: (bits & (1 << 0)) != 0,
            nmi_line: (bits & (1 << 1)) != 0,
            nmi_pending: (bits & (1 << 2)) != 0,
            irq_line: (bits & (1 << 3)) != 0,
            jammed: (bits & (1 << 4)) != 0,
            delayed_irq_i,
        }
    }
}
