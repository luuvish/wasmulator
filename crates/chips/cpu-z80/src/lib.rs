// SPDX-License-Identifier: MIT
//! Clean-room Zilog Z80A CPU implementation.
//!
//! Designed for zero dynamic dispatch and zero heap allocation in hot loops:
//! callers implement [`BusZ80`] on their concrete system bus and invoke
//! [`CpuZ80::step`] so the execution loop monomorphizes completely at compile time.
//!
//! Implements all official and undocumented Zilog Z80A opcodes (`main`, `CB`,
//! `ED`, `DD`, `FD`, `DDCB`, `FDCB`), exact T-state instruction timing, `M1`
//! and bus wait-state hooks, 7-bit refresh register `R`, internal `WZ`
//! (`MEMPTR`) register, `Q` flag latch for `SCF`/`CCF`, undocumented `X`/`Y`
//! flags, block-instruction quirks, `HALT`, `EI` 1-instruction delay, `NMI`,
//! and `INT` in modes `IM 0`, `IM 1`, and `IM 2`.

#![no_std]
#![forbid(unsafe_code)]

#[cfg(feature = "alloc")]
extern crate alloc;

mod alu;
pub mod disasm;
mod exec;

pub use disasm::{disassemble_at, DisassembledInstruction};

/// Z80 processor status (`F`) flag bit masks (`SZ5H3PNC`).
pub mod flags {
    /// Carry flag (bit 0).
    pub const C: u8 = 0x01;
    /// Add/Subtract flag (bit 1).
    pub const N: u8 = 0x02;
    /// Parity / Overflow flag (bit 2).
    pub const PV: u8 = 0x04;
    /// Undocumented X / F3 flag (bit 3).
    pub const X: u8 = 0x08;
    /// Half-Carry flag (bit 4).
    pub const H: u8 = 0x10;
    /// Undocumented Y / F5 flag (bit 5).
    pub const Y: u8 = 0x20;
    /// Zero flag (bit 6).
    pub const Z: u8 = 0x40;
    /// Sign flag (bit 7).
    pub const S: u8 = 0x80;
    /// Mask for undocumented `X` (bit 3) and `Y` (bit 5) flags.
    pub const XY: u8 = X | Y;
}

/// Hardware interrupt vector / restart addresses.
pub mod vectors {
    /// Non-Maskable Interrupt entry address (`$0066`).
    pub const NMI: u16 = 0x0066;
    /// Maskable Interrupt Mode 1 entry address (`$0038`).
    pub const IM1: u16 = 0x0038;
}

/// Z80 maskable interrupt mode (`IM 0`, `IM 1`, `IM 2`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[repr(u8)]
pub enum InterruptMode {
    /// Mode 0: execute the opcode placed on the data bus during `INT` acknowledge.
    #[default]
    Mode0 = 0,
    /// Mode 1: jump to fixed vector `$0038`.
    Mode1 = 1,
    /// Mode 2: vectored jump through table pointer `(I << 8) | irq_data`.
    Mode2 = 2,
}

impl InterruptMode {
    /// Convert a raw numeric mode (`0`, `1`, `2`) into [`InterruptMode`].
    #[inline]
    pub const fn from_u8(val: u8) -> Self {
        match val {
            1 => Self::Mode1,
            2 => Self::Mode2,
            _ => Self::Mode0,
        }
    }

    /// Return the numeric interrupt mode (`0`, `1`, or `2`).
    #[inline]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }
}

/// Static-dispatch Z80 memory and I/O bus interface.
///
/// Implementing this trait directly on a concrete system bus eliminates virtual
/// calls and allows the compiler to inline fastmem lookups into [`CpuZ80::step`].
pub trait BusZ80 {
    /// Read one byte from the 16-bit memory address space (may have side effects).
    fn read_mem(&mut self, addr: u16) -> u8;

    /// Write one byte to the 16-bit memory address space.
    fn write_mem(&mut self, addr: u16, val: u8);

    /// Side-effect-free memory read used by disassemblers, debuggers, and tracing.
    fn peek_mem(&self, addr: u16) -> u8;

    /// Read one byte from the 16-bit I/O port address space.
    ///
    /// The Z80 drives all 16 address lines during I/O cycles (e.g., `BC` for
    /// `IN r,(C)` or `(A << 8) | n` for `IN A,(n)`). Systems using 8-bit port
    /// decoding simply inspect `port as u8`.
    fn read_io(&mut self, port: u16) -> u8;

    /// Write one byte to the 16-bit I/O port address space.
    fn write_io(&mut self, port: u16, val: u8);

    /// Read the data byte driven on the bus during an `INT` acknowledge cycle.
    ///
    /// Used as the executed opcode in `IM 0` and as the low vector index byte
    /// `(I << 8) | data` in `IM 2`. Defaults to `0xFF` (floating bus / MSX default).
    #[inline]
    fn read_irq_data(&mut self) -> u8 {
        0xFF
    }

    /// Fetch an opcode byte during an `M1` machine cycle.
    ///
    /// Defaults to [`BusZ80::read_mem`]. Systems that observe `M1` cycles may
    /// override this method.
    #[inline]
    fn read_m1(&mut self, addr: u16) -> u8 {
        self.read_mem(addr)
    }

    /// Extra wait T-states inserted on an `M1` opcode fetch at `addr`.
    ///
    /// Defaults to `0`. Standard MSX hardware inserts `1` wait state per `M1` cycle.
    #[inline]
    fn m1_wait_states(&mut self, _addr: u16) -> u8 {
        0
    }

    /// Extra wait T-states inserted on a non-`M1` memory read or write at `addr`.
    #[inline]
    fn mem_wait_states(&mut self, _addr: u16, _write: bool) -> u8 {
        0
    }

    /// Extra wait T-states inserted on an I/O port read or write at `port`.
    #[inline]
    fn io_wait_states(&mut self, _port: u16, _write: bool) -> u8 {
        0
    }
}

/// Snapshot of Z80 CPU state captured immediately before an instruction executes.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CpuZ80Trace {
    /// Program counter before execution.
    pub pc: u16,
    /// Raw instruction bytes (up to 4 bytes; entries beyond `len` are 0).
    pub bytes: [u8; 4],
    /// Encoded instruction length in bytes (`1..=4`).
    pub len: u8,
    /// `AF` register pair before execution.
    pub af: u16,
    /// `BC` register pair before execution.
    pub bc: u16,
    /// `DE` register pair before execution.
    pub de: u16,
    /// `HL` register pair before execution.
    pub hl: u16,
    /// `IX` index register before execution.
    pub ix: u16,
    /// `IY` index register before execution.
    pub iy: u16,
    /// Stack pointer before execution.
    pub sp: u16,
    /// Interrupt vector base register `I`.
    pub i: u8,
    /// Memory refresh counter `R`.
    pub r: u8,
    /// Internal `WZ` (`MEMPTR`) register before execution.
    pub wz: u16,
    /// Interrupt enable flip-flop 1.
    pub iff1: bool,
    /// Interrupt enable flip-flop 2.
    pub iff2: bool,
    /// Active interrupt mode (`0`, `1`, or `2`).
    pub im: InterruptMode,
    /// Whether the CPU is currently in the `HALT` state.
    pub halted: bool,
    /// Total elapsed T-states before execution.
    pub cycles: u64,
}

/// Deterministic fixed-size serialized state length in bytes for [`CpuZ80::to_bytes`].
pub const CPU_Z80_STATE_BYTES: usize = 44;

/// Clean-room Zilog Z80A CPU core.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CpuZ80 {
    /// Accumulator (`A`).
    pub a: u8,
    /// Flags register (`F`: `S Z Y H X P/V N C`).
    pub f: u8,
    /// General-purpose register `B`.
    pub b: u8,
    /// General-purpose register `C`.
    pub c: u8,
    /// General-purpose register `D`.
    pub d: u8,
    /// General-purpose register `E`.
    pub e: u8,
    /// General-purpose register `H`.
    pub h: u8,
    /// General-purpose register `L`.
    pub l: u8,
    /// Shadow register pair `AF'`.
    pub af_: u16,
    /// Shadow register pair `BC'`.
    pub bc_: u16,
    /// Shadow register pair `DE'`.
    pub de_: u16,
    /// Shadow register pair `HL'`.
    pub hl_: u16,
    /// 16-bit index register `IX`.
    pub ix: u16,
    /// 16-bit index register `IY`.
    pub iy: u16,
    /// 16-bit stack pointer `SP`.
    pub sp: u16,
    /// 16-bit program counter `PC`.
    pub pc: u16,
    /// Interrupt vector base register `I`.
    pub i: u8,
    /// 7-bit memory refresh counter `R` (bit 7 preserved across M1 increments).
    pub r: u8,
    /// Internal 16-bit temporary address register `WZ` (`MEMPTR`).
    pub wz: u16,
    /// Internal `Q` flag latch (equals `F` if previous instruction modified flags, `0` otherwise).
    pub q: u8,
    /// True if the previous instruction modified `F` (boolean mirror of `Q` for `F == 0` cases).
    pub q_modified: bool,
    /// True immediately after `LD A,I` or `LD A,R` (NMOS Z80 interrupt parity reset quirk).
    pub p_flag: bool,
    /// Maskable interrupt enable flip-flop 1.
    pub iff1: bool,
    /// Maskable interrupt enable flip-flop 2 (shadow saved across NMI).
    pub iff2: bool,
    /// Active maskable interrupt mode (`IM 0`, `IM 1`, `IM 2`).
    pub im: InterruptMode,
    /// True while halted after executing `HALT` (`0x76`) until `NMI`/`INT`/reset.
    pub halted: bool,
    /// True immediately after `EI` to delay maskable `INT` acceptance by 1 instruction.
    pub ei_delay: bool,
    /// True when a chained `DD`/`FD` prefix defers interrupts until the following byte executes.
    prefix_inhibit: bool,
    /// Current state of the edge-triggered `NMI` line (`true` = asserted).
    nmi_line: bool,
    /// Latched pending `NMI` edge awaiting service.
    nmi_pending: bool,
    /// Current state of the level-sensitive maskable `INT` line (`true` = asserted).
    int_line: bool,
    /// Total elapsed T-states executed.
    pub cycles: u64,
}

impl Default for CpuZ80 {
    fn default() -> Self {
        Self::new()
    }
}

impl CpuZ80 {
    /// Construct a Zilog Z80A CPU in deterministic power-on reset state.
    ///
    /// Matches Z80 hardware reset: `PC = 0x0000`, `SP = 0xFFFF`, `AF = 0xFFFF`,
    /// `I = 0`, `R = 0`, `IFF1 = IFF2 = false`, `IM = 0`.
    pub const fn new() -> Self {
        Self {
            a: 0xFF,
            f: 0xFF,
            b: 0,
            c: 0,
            d: 0,
            e: 0,
            h: 0,
            l: 0,
            af_: 0,
            bc_: 0,
            de_: 0,
            hl_: 0,
            ix: 0,
            iy: 0,
            sp: 0xFFFF,
            pc: 0x0000,
            i: 0,
            r: 0,
            wz: 0x0000,
            q: 0,
            q_modified: false,
            p_flag: false,
            iff1: false,
            iff2: false,
            im: InterruptMode::Mode0,
            halted: false,
            ei_delay: false,
            prefix_inhibit: false,
            nmi_line: false,
            nmi_pending: false,
            int_line: false,
            cycles: 0,
        }
    }

    /// Cold power-on initialization (resets all registers, interrupt lines, and cycle counter).
    pub fn power_on(&mut self) {
        *self = Self::new();
    }

    /// Hardware `RESET` signal.
    ///
    /// Preserves general-purpose/shadow registers and total cycle counter while
    /// resetting `PC = 0x0000`, `SP = 0xFFFF`, `AF = 0xFFFF`, `I = 0`, `R = 0`,
    /// `IM = Mode0`, `IFF1 = IFF2 = false`, `HALT = false`, and internal latches.
    pub fn reset(&mut self) {
        self.a = 0xFF;
        self.f = 0xFF;
        self.sp = 0xFFFF;
        self.pc = 0x0000;
        self.i = 0;
        self.r = 0;
        self.wz = 0x0000;
        self.q = 0;
        self.q_modified = false;
        self.p_flag = false;
        self.iff1 = false;
        self.iff2 = false;
        self.im = InterruptMode::Mode0;
        self.halted = false;
        self.ei_delay = false;
        self.prefix_inhibit = false;
        self.nmi_pending = false;
    }

    // ---- 16-bit & split register pair accessors ----

    /// Read the 16-bit `AF` register pair.
    #[inline]
    pub const fn af(&self) -> u16 {
        u16::from_be_bytes([self.a, self.f])
    }

    /// Write the 16-bit `AF` register pair.
    #[inline]
    pub fn set_af(&mut self, val: u16) {
        let [hi, lo] = val.to_be_bytes();
        self.a = hi;
        self.f = lo;
    }

    /// Read the 16-bit `BC` register pair.
    #[inline]
    pub const fn bc(&self) -> u16 {
        u16::from_be_bytes([self.b, self.c])
    }

    /// Write the 16-bit `BC` register pair.
    #[inline]
    pub fn set_bc(&mut self, val: u16) {
        let [hi, lo] = val.to_be_bytes();
        self.b = hi;
        self.c = lo;
    }

    /// Read the 16-bit `DE` register pair.
    #[inline]
    pub const fn de(&self) -> u16 {
        u16::from_be_bytes([self.d, self.e])
    }

    /// Write the 16-bit `DE` register pair.
    #[inline]
    pub fn set_de(&mut self, val: u16) {
        let [hi, lo] = val.to_be_bytes();
        self.d = hi;
        self.e = lo;
    }

    /// Read the 16-bit `HL` register pair.
    #[inline]
    pub const fn hl(&self) -> u16 {
        u16::from_be_bytes([self.h, self.l])
    }

    /// Write the 16-bit `HL` register pair.
    #[inline]
    pub fn set_hl(&mut self, val: u16) {
        let [hi, lo] = val.to_be_bytes();
        self.h = hi;
        self.l = lo;
    }

    /// Read high byte of `IX` (`IXH`).
    #[inline]
    pub const fn ixh(&self) -> u8 {
        (self.ix >> 8) as u8
    }

    /// Write high byte of `IX` (`IXH`).
    #[inline]
    pub fn set_ixh(&mut self, val: u8) {
        self.ix = (self.ix & 0x00FF) | (u16::from(val) << 8);
    }

    /// Read low byte of `IX` (`IXL`).
    #[inline]
    pub const fn ixl(&self) -> u8 {
        self.ix as u8
    }

    /// Write low byte of `IX` (`IXL`).
    #[inline]
    pub fn set_ixl(&mut self, val: u8) {
        self.ix = (self.ix & 0xFF00) | u16::from(val);
    }

    /// Read high byte of `IY` (`IYH`).
    #[inline]
    pub const fn iyh(&self) -> u8 {
        (self.iy >> 8) as u8
    }

    /// Write high byte of `IY` (`IYH`).
    #[inline]
    pub fn set_iyh(&mut self, val: u8) {
        self.iy = (self.iy & 0x00FF) | (u16::from(val) << 8);
    }

    /// Read low byte of `IY` (`IYL`).
    #[inline]
    pub const fn iyl(&self) -> u8 {
        self.iy as u8
    }

    /// Write low byte of `IY` (`IYL`).
    #[inline]
    pub fn set_iyl(&mut self, val: u8) {
        self.iy = (self.iy & 0xFF00) | u16::from(val);
    }

    // ---- Flag helpers ----

    /// Return whether a specific bit mask in `F` is set.
    #[inline]
    pub const fn get_flag(&self, mask: u8) -> bool {
        (self.f & mask) != 0
    }

    /// Set or clear a specific bit mask in `F`.
    #[inline]
    pub fn set_flag(&mut self, mask: u8, value: bool) {
        if value {
            self.f |= mask;
        } else {
            self.f &= !mask;
        }
    }

    // ---- Interrupt line controls ----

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

    /// Directly trigger a pending NMI edge (convenience wrapper for pulse callers).
    #[inline]
    pub fn trigger_nmi(&mut self) {
        self.nmi_pending = true;
    }

    /// Query whether an NMI edge is currently latched and awaiting service.
    #[inline]
    pub const fn nmi_pending(&self) -> bool {
        self.nmi_pending
    }

    /// Drive the level-sensitive maskable `INT` input line (`true` = asserted / active).
    #[inline]
    pub fn set_int_line(&mut self, asserted: bool) {
        self.int_line = asserted;
    }

    /// Query whether the maskable `INT` line is currently asserted.
    #[inline]
    pub const fn int_line(&self) -> bool {
        self.int_line
    }

    /// Query whether the CPU is currently halted (`HALT`).
    #[inline]
    pub const fn is_halted(&self) -> bool {
        self.halted
    }

    // ---- Execution & tracing ----

    /// Capture a side-effect-free trace snapshot of the current instruction at `self.pc`.
    pub fn trace_snapshot<B: BusZ80>(&self, bus: &B) -> CpuZ80Trace {
        let dis = disassemble_at(bus, self.pc);
        CpuZ80Trace {
            pc: self.pc,
            bytes: dis.bytes,
            len: dis.len,
            af: self.af(),
            bc: self.bc(),
            de: self.de(),
            hl: self.hl(),
            ix: self.ix,
            iy: self.iy,
            sp: self.sp,
            i: self.i,
            r: self.r,
            wz: self.wz,
            iff1: self.iff1,
            iff2: self.iff2,
            im: self.im,
            halted: self.halted,
            cycles: self.cycles,
        }
    }

    /// Execute one instruction (or service a pending `NMI`/`INT` or `HALT` NOP cycle)
    /// and return elapsed T-states.
    ///
    /// Hot-loop execution entry point: zero dynamic dispatch, zero heap allocations.
    #[inline]
    pub fn step<B: BusZ80>(&mut self, bus: &mut B) -> u8 {
        self.step_internal(bus)
    }

    /// Capture a pre-execution trace snapshot, execute one step, and return `(tstates, trace)`.
    pub fn step_with_trace<B: BusZ80>(&mut self, bus: &mut B) -> (u8, CpuZ80Trace) {
        let trace = self.trace_snapshot(bus);
        let cyc = self.step_internal(bus);
        (cyc, trace)
    }

    /// Execute instructions until at least `target_cycles` T-states have elapsed,
    /// returning the actual T-states executed.
    pub fn run_cycles<B: BusZ80>(&mut self, bus: &mut B, target_cycles: u32) -> u32 {
        let mut elapsed = 0u32;
        while elapsed < target_cycles {
            elapsed += u32::from(self.step_internal(bus));
        }
        elapsed
    }

    // ---- Deterministic SaveState binary serialization ----

    /// Serialize complete CPU state into a deterministic 44-byte little-endian snapshot.
    pub fn to_bytes(&self) -> [u8; CPU_Z80_STATE_BYTES] {
        let mut out = [0u8; CPU_Z80_STATE_BYTES];
        out[0] = self.a;
        out[1] = self.f;
        out[2] = self.b;
        out[3] = self.c;
        out[4] = self.d;
        out[5] = self.e;
        out[6] = self.h;
        out[7] = self.l;
        out[8..10].copy_from_slice(&self.af_.to_le_bytes());
        out[10..12].copy_from_slice(&self.bc_.to_le_bytes());
        out[12..14].copy_from_slice(&self.de_.to_le_bytes());
        out[14..16].copy_from_slice(&self.hl_.to_le_bytes());
        out[16..18].copy_from_slice(&self.ix.to_le_bytes());
        out[18..20].copy_from_slice(&self.iy.to_le_bytes());
        out[20..22].copy_from_slice(&self.sp.to_le_bytes());
        out[22..24].copy_from_slice(&self.pc.to_le_bytes());
        out[24] = self.i;
        out[25] = self.r;
        out[26..28].copy_from_slice(&self.wz.to_le_bytes());
        out[28..36].copy_from_slice(&self.cycles.to_le_bytes());
        out[36] = self.q;
        out[37] = self.im.as_u8();
        let mut bits0 = 0u8;
        if self.iff1 {
            bits0 |= 1 << 0;
        }
        if self.iff2 {
            bits0 |= 1 << 1;
        }
        if self.halted {
            bits0 |= 1 << 2;
        }
        if self.ei_delay {
            bits0 |= 1 << 3;
        }
        if self.prefix_inhibit {
            bits0 |= 1 << 4;
        }
        if self.p_flag {
            bits0 |= 1 << 5;
        }
        if self.nmi_line {
            bits0 |= 1 << 6;
        }
        if self.nmi_pending {
            bits0 |= 1 << 7;
        }
        out[38] = bits0;
        let mut bits1 = 0u8;
        if self.int_line {
            bits1 |= 1 << 0;
        }
        if self.q_modified {
            bits1 |= 1 << 1;
        }
        out[39] = bits1;
        out
    }

    /// Restore complete CPU state from a 44-byte snapshot produced by [`CpuZ80::to_bytes`].
    pub fn from_bytes(bytes: &[u8; CPU_Z80_STATE_BYTES]) -> Self {
        let mut cyc = [0u8; 8];
        cyc.copy_from_slice(&bytes[28..36]);
        let bits0 = bytes[38];
        let bits1 = bytes[39];
        Self {
            a: bytes[0],
            f: bytes[1],
            b: bytes[2],
            c: bytes[3],
            d: bytes[4],
            e: bytes[5],
            h: bytes[6],
            l: bytes[7],
            af_: u16::from_le_bytes([bytes[8], bytes[9]]),
            bc_: u16::from_le_bytes([bytes[10], bytes[11]]),
            de_: u16::from_le_bytes([bytes[12], bytes[13]]),
            hl_: u16::from_le_bytes([bytes[14], bytes[15]]),
            ix: u16::from_le_bytes([bytes[16], bytes[17]]),
            iy: u16::from_le_bytes([bytes[18], bytes[19]]),
            sp: u16::from_le_bytes([bytes[20], bytes[21]]),
            pc: u16::from_le_bytes([bytes[22], bytes[23]]),
            i: bytes[24],
            r: bytes[25],
            wz: u16::from_le_bytes([bytes[26], bytes[27]]),
            cycles: u64::from_le_bytes(cyc),
            q: bytes[36],
            im: InterruptMode::from_u8(bytes[37]),
            iff1: (bits0 & (1 << 0)) != 0,
            iff2: (bits0 & (1 << 1)) != 0,
            halted: (bits0 & (1 << 2)) != 0,
            ei_delay: (bits0 & (1 << 3)) != 0,
            prefix_inhibit: (bits0 & (1 << 4)) != 0,
            p_flag: (bits0 & (1 << 5)) != 0,
            nmi_line: (bits0 & (1 << 6)) != 0,
            nmi_pending: (bits0 & (1 << 7)) != 0,
            int_line: (bits1 & (1 << 0)) != 0,
            q_modified: (bits1 & (1 << 1)) != 0,
        }
    }
}
