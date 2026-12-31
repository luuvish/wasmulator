// SPDX-License-Identifier: MIT
//! Clean-room Toshiba TLCS-900/H (TMP95C061) 16/32-bit CPU core for `wasmulator`.
//!
//! Designed for zero dynamic dispatch and zero heap allocation in hot execution loops:
//! callers implement [`Tlcs900hBus`] on their concrete system bus (e.g., SNK Neo Geo
//! Pocket / Color `sys-ngp`) and invoke [`CpuTlcs900h::step`] or [`CpuTlcs900h::run_cycles`]
//! so the entire execution loop monomorphizes at compile time.
//!
//! # Architecture Highlights
//! - `#![no_std]` (`alloc`, `std`, and `serde` features) and `#![forbid(unsafe_code)]`.
//! - 4 selectable register banks (`RFP = 0..=3`) × 4 × 32-bit registers (`XWA`, `XBC`,
//!   `XDE`, `XHL`) plus bank-independent `XIX`, `XIY`, `XIZ`, `XSP`, 24-bit `PC`, 16-bit
//!   `SR` (`SYSM`, `IFF[2:0]`, `MAX`, `RFP[1:0]`, `S/Z/H/V/N/C`), and alternate `F'`.
//! - Complete TLCS-900/H instruction set across primary opcodes, register prefixes
//!   (`0xC7..0xCF`, `0xD7..0xDF`, `0xE7..0xEF`), source memory prefixes (`0x80..0xAF`,
//!   `0xC0..0xC5`, `0xD0..0xD5`, `0xE0..0xE5`), and destination memory prefixes
//!   (`0xB0..0xBF`, `0xF0..0xF5`).
//! - Integrated TMP95C061 peripherals: programmable clock gear (`/1`..`/16`), 4-channel
//!   MicroDMA (`DMAS`/`DMAD`/`DMAC`/`DMAM` via `LDC` and `DMA0V..3V`), 4 × 8-bit timers
//!   (`T0..T3`, cascade/16-bit modes + external `TI0` HBlank clock), 2 × 16-bit timers
//!   (`T4..T5`), watchdog timer, and prioritized interrupt controller (`IFF` `0..=7`).
//! - Side-effect-free disassembler ([`disassemble_at`], [`disassemble_bytes`]) and
//!   deterministic `serde` [`Tlcs900hSnapshot`].

#![no_std]
#![forbid(unsafe_code)]

#[cfg(feature = "alloc")]
extern crate alloc;

#[cfg(feature = "std")]
extern crate std;

pub mod alu;
pub mod disasm;
mod exec;
pub mod periph;
pub mod regs;

#[cfg(test)]
mod tests;

pub use disasm::{disassemble_at, disassemble_bytes, DisassembledInstruction, MAX_INSTRUCTION_LEN};
pub use periph::{
    sfr, AdcUnit, ClockGear, InterruptController, IrqSource, MicroDmaChannel, MicroDmaMode,
    Timers16Bit, Timers8Bit, Tmp95c061Peripherals, WatchdogEvent, WatchdogTimer,
    MASKABLE_IRQ_SOURCES,
};
pub use regs::{
    control_reg_name, cr, reg_code, reg_code_name, short_reg16_to_code, short_reg32_to_code,
    short_reg8_to_code, RegisterFile, Width, SHORT_REG16_NAMES, SHORT_REG32_NAMES,
    SHORT_REG8_NAMES,
};

/// Native SNK Neo Geo Pocket / Color TLCS-900/H master clock frequency (`6.144 MHz`).
pub const MASTER_CLOCK_HZ: u32 = 6_144_000;

/// 24-bit linear external address bus mask (`16 MiB`, `0x00_0000..=0xFF_FFFF`).
pub const ADDR_MASK: u32 = 0x00FF_FFFF;

/// Base address of the 24-bit hardware exception & interrupt vector table (`0xFFFF00`).
pub const VECTOR_TABLE_BASE: u32 = 0x00FF_FF00;

/// Status Register (`SR`, 16-bit) bit masks (`SYSM_IFF2..0_MAX_0_RFP1..0_SZ0H0VNC`).
pub mod sr {
    /// System Mode bit (bit 15; always `1` on TLCS-900/H).
    pub const SYSM: u16 = 0x8000;
    /// Interrupt Mask Flip-Flop mask (`IFF2..IFF0`, bits 14..=12).
    pub const IFF_MASK: u16 = 0x7000;
    /// Interrupt Mask Flip-Flop bit shift.
    pub const IFF_SHIFT: u16 = 12;
    /// Maximum Mode bit (bit 11; always `1` on TLCS-900/H).
    pub const MAX: u16 = 0x0800;
    /// Register File Pointer mask (`RFP1..RFP0`, bits 9..=8).
    pub const RFP_MASK: u16 = 0x0300;
    /// Register File Pointer bit shift.
    pub const RFP_SHIFT: u16 = 8;
    /// Low byte Flag Register (`F`) valid mask (`S|Z|H|V|N|C`).
    pub const FLAGS_MASK: u16 = 0x00D7;
    /// Implemented bits mask in `SR`.
    pub const VALID_MASK: u16 = 0xFBD7;
    /// Forced-high bits on TLCS-900/H (`SYSM | MAX`).
    pub const FORCED_HIGH: u16 = SYSM | MAX;
    /// Power-on reset `SR` value (`SYSM=1, IFF=7, MAX=1, RFP=0, F=0`).
    pub const RESET_VALUE: u16 = 0xF800;
}

/// Low-byte Flag Register (`F`) bit masks (`S_Z_0_H_0_V_N_C`).
pub mod flags {
    /// Carry flag (bit 0).
    pub const C: u8 = 0x01;
    /// Add/Subtract flag (bit 1: `0` = add, `1` = sub).
    pub const N: u8 = 0x02;
    /// Overflow / Even-Parity flag (bit 2).
    pub const V: u8 = 0x04;
    /// Half-Carry flag (bit 4).
    pub const H: u8 = 0x10;
    /// Zero flag (bit 6).
    pub const Z: u8 = 0x40;
    /// Sign flag (bit 7).
    pub const S: u8 = 0x80;
    /// Mask of all implemented flag bits (`0xD7`).
    pub const MASK: u8 = S | Z | H | V | N | C;
}

/// TLCS-900/H 4-bit condition codes (`0x0..=0xF`) for `JP`, `JR`, `JRL`, `CALL`, `RET`, `SCC`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Condition {
    /// `0x0`: Always false (`F`).
    F = 0x0,
    /// `0x1`: Signed less than (`LT`: `S ^ V == 1`).
    Lt = 0x1,
    /// `0x2`: Signed less than or equal (`LE`: `Z | (S ^ V) == 1`).
    Le = 0x2,
    /// `0x3`: Unsigned less than or equal (`ULE`: `C | Z == 1`).
    Ule = 0x3,
    /// `0x4`: Overflow / Parity Even (`OV` / `PE`: `V == 1`).
    Ov = 0x4,
    /// `0x5`: Minus / Negative (`MI` / `M`: `S == 1`).
    Mi = 0x5,
    /// `0x6`: Zero / Equal (`Z` / `EQ`: `Z == 1`).
    Z = 0x6,
    /// `0x7`: Carry / Unsigned Less Than (`C` / `ULT`: `C == 1`).
    C = 0x7,
    /// `0x8`: Always true (`T`).
    T = 0x8,
    /// `0x9`: Signed greater than or equal (`GE`: `S ^ V == 0`).
    Ge = 0x9,
    /// `0xA`: Signed greater than (`GT`: `Z | (S ^ V) == 0`).
    Gt = 0xA,
    /// `0xB`: Unsigned greater than (`UGT`: `C | Z == 0`).
    Ugt = 0xB,
    /// `0xC`: No overflow / Parity Odd (`NOV` / `PO`: `V == 0`).
    Nov = 0xC,
    /// `0xD`: Plus / Positive (`PL` / `P`: `S == 0`).
    Pl = 0xD,
    /// `0xE`: Non-zero / Not equal (`NZ` / `NE`: `Z == 0`).
    Nz = 0xE,
    /// `0xF`: No carry / Unsigned greater or equal (`NC` / `UGE`: `C == 0`).
    Nc = 0xF,
}

impl Condition {
    /// Decode the low 4 bits of an opcode into a [`Condition`].
    #[inline]
    pub const fn from_nibble(n: u8) -> Self {
        match n & 0x0F {
            0x0 => Self::F,
            0x1 => Self::Lt,
            0x2 => Self::Le,
            0x3 => Self::Ule,
            0x4 => Self::Ov,
            0x5 => Self::Mi,
            0x6 => Self::Z,
            0x7 => Self::C,
            0x8 => Self::T,
            0x9 => Self::Ge,
            0xA => Self::Gt,
            0xB => Self::Ugt,
            0xC => Self::Nov,
            0xD => Self::Pl,
            0xE => Self::Nz,
            _ => Self::Nc,
        }
    }

    /// Evaluate this condition against the low-byte flag register `f`.
    #[inline]
    pub const fn eval(self, f: u8) -> bool {
        let s = (f & flags::S) != 0;
        let z = (f & flags::Z) != 0;
        let v = (f & flags::V) != 0;
        let c = (f & flags::C) != 0;
        match self {
            Self::F => false,
            Self::Lt => s ^ v,
            Self::Le => z || (s ^ v),
            Self::Ule => c || z,
            Self::Ov => v,
            Self::Mi => s,
            Self::Z => z,
            Self::C => c,
            Self::T => true,
            Self::Ge => !(s ^ v),
            Self::Gt => !(z || (s ^ v)),
            Self::Ugt => !(c || z),
            Self::Nov => !v,
            Self::Pl => !s,
            Self::Nz => !z,
            Self::Nc => !c,
        }
    }

    /// Standard assembly mnemonic for this condition code.
    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::F => "F",
            Self::Lt => "LT",
            Self::Le => "LE",
            Self::Ule => "ULE",
            Self::Ov => "OV",
            Self::Mi => "MI",
            Self::Z => "Z",
            Self::C => "C",
            Self::T => "T",
            Self::Ge => "GE",
            Self::Gt => "GT",
            Self::Ugt => "UGT",
            Self::Nov => "NOV",
            Self::Pl => "PL",
            Self::Nz => "NZ",
            Self::Nc => "NC",
        }
    }
}

/// Static-dispatch 24-bit linear bus trait for the Toshiba TLCS-900/H (TMP95C061) CPU.
///
/// Implementing this trait on a concrete system bus enables full monomorphization with
/// zero `dyn` dispatch in hot execution loops.
pub trait Tlcs900hBus {
    /// Read one byte from the 24-bit address space (`0x00_0000..=0xFF_FFFF`).
    fn read8(&mut self, addr: u32) -> u8;

    /// Write one byte to the 24-bit address space (`0x00_0000..=0xFF_FFFF`).
    fn write8(&mut self, addr: u32, val: u8);

    /// Side-effect-free read for disassemblers and debuggers.
    #[inline]
    fn peek8(&self, _addr: u32) -> u8 {
        0xFF
    }

    /// Read a little-endian 16-bit word from `addr` (24-bit masked).
    #[inline]
    fn read16(&mut self, addr: u32) -> u16 {
        let lo = u16::from(self.read8(addr & ADDR_MASK));
        let hi = u16::from(self.read8(addr.wrapping_add(1) & ADDR_MASK));
        lo | (hi << 8)
    }

    /// Write a little-endian 16-bit word to `addr` (24-bit masked).
    #[inline]
    fn write16(&mut self, addr: u32, val: u16) {
        self.write8(addr & ADDR_MASK, val as u8);
        self.write8(addr.wrapping_add(1) & ADDR_MASK, (val >> 8) as u8);
    }

    /// Read a little-endian 32-bit long word from `addr` (24-bit masked).
    #[inline]
    fn read32(&mut self, addr: u32) -> u32 {
        let lo = u32::from(self.read16(addr & ADDR_MASK));
        let hi = u32::from(self.read16(addr.wrapping_add(2) & ADDR_MASK));
        lo | (hi << 16)
    }

    /// Write a little-endian 32-bit long word to `addr` (24-bit masked).
    #[inline]
    fn write32(&mut self, addr: u32, val: u32) {
        self.write16(addr & ADDR_MASK, val as u16);
        self.write16(addr.wrapping_add(2) & ADDR_MASK, (val >> 16) as u16);
    }

    /// Fetch the 24-bit target PC for an interrupt or `SWI` vector code (`0x00..=0x3F`).
    ///
    /// Defaults to reading the little-endian 32-bit vector entry at
    /// `0xFFFF00 + (vector * 4)` masked to 24 bits.
    #[inline]
    fn fetch_irq_vector(&mut self, vector: u8) -> u32 {
        let addr = VECTOR_TABLE_BASE | (u32::from(vector) << 2);
        self.read32(addr) & ADDR_MASK
    }

    /// Notification invoked when the CPU executes `HALT` (`0x05`).
    #[inline]
    fn on_halt(&mut self) {}

    /// Notification invoked when an interrupt or `SWI` vector is acknowledged.
    #[inline]
    fn irq_ack(&mut self, _vector: u8, _level: u8) {}

    /// Notification invoked after a MicroDMA channel completes a single transfer step.
    #[inline]
    fn on_micro_dma(&mut self, _channel: u8, _src: u32, _dst: u32, _size_bytes: u8) {}

    /// Notification invoked when the watchdog timer triggers a hardware reset (`RESCR = 1`).
    #[inline]
    fn on_watchdog_reset(&mut self) {}

    /// Optional HLE hook invoked when `SWI 0..=7` executes.
    /// Return `Some(base_cycles)` to intercept the syscall without pushing a stack frame
    /// or branching through `0xFFFF00`, or `None` for normal hardware `SWI` execution.
    #[inline]
    fn on_swi(&mut self, _swi_num: u8) -> Option<u32> {
        None
    }
}

/// Deterministic serializable snapshot of the complete TLCS-900/H CPU and TMP95C061
/// integrated peripheral state.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Tlcs900hSnapshot {
    /// 4 register banks + `XIX`/`XIY`/`XIZ`/`XSP`.
    pub regs: RegisterFile,
    /// 24-bit Program Counter (`0x00_0000..=0xFF_FFFF`).
    pub pc: u32,
    /// 16-bit Status Register (`SYSM`, `IFF`, `MAX`, `RFP`, `S/Z/H/V/N/C`).
    pub sr: u16,
    /// Alternate Flag Register (`F'`, swapped by `EX F, F'`).
    pub f_alt: u8,
    /// Interrupt nesting counter (`INTNEST`, control register `0x3C`).
    pub intnest: u16,
    /// Whether the CPU is currently halted awaiting an interrupt.
    pub halted: bool,
    /// Whether `$000020..=$000080` memory accesses route internally to `periph` SFRs.
    pub internal_sfr_decode: bool,
    /// Total elapsed master clock cycles executed by this core.
    pub total_cycles: u64,
    /// Integrated TMP95C061 peripherals (clock gear, MicroDMA, timers, WDT, INTC).
    pub periph: Tmp95c061Peripherals,
}

/// Clean-room Toshiba TLCS-900/H (TMP95C061) CPU core.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CpuTlcs900h {
    /// General-purpose 4-bank register file and `XIX`/`XIY`/`XIZ`/`XSP`.
    pub regs: RegisterFile,
    /// 24-bit Program Counter (`0x00_0000..=0xFF_FFFF`).
    pub pc: u32,
    /// 16-bit Status Register (`SYSM`, `IFF[2:0]`, `MAX`, `RFP[1:0]`, `S/Z/H/V/N/C`).
    pub sr: u16,
    /// Alternate Flag Register (`F'`).
    pub f_alt: u8,
    /// Interrupt nesting counter (`INTNEST`, control register `0x3C`).
    pub intnest: u16,
    /// Whether the CPU is halted (`HALT`, resumed on accepted interrupt).
    pub halted: bool,
    /// When `true`, bus accesses to `$000020..=$000080` decode into [`Self::periph`]
    /// SFRs automatically before falling back to [`Tlcs900hBus`].
    pub internal_sfr_decode: bool,
    /// Total elapsed master clock cycles.
    pub total_cycles: u64,
    /// Integrated TMP95C061 peripherals (clock gear, MicroDMA, timers, WDT, INTC).
    pub periph: Tmp95c061Peripherals,
}

impl Default for CpuTlcs900h {
    fn default() -> Self {
        Self::new()
    }
}

impl CpuTlcs900h {
    /// Construct a new TLCS-900/H core in power-on reset state (`SR = 0xF800`, `PC = 0`).
    pub const fn new() -> Self {
        Self {
            regs: RegisterFile::new(),
            pc: 0,
            sr: sr::RESET_VALUE,
            f_alt: 0,
            intnest: 0,
            halted: false,
            internal_sfr_decode: false,
            total_cycles: 0,
            periph: Tmp95c061Peripherals::new(),
        }
    }

    /// Perform a hardware reset, fetching the initial 24-bit `PC` from vector 0 (`0xFFFF00`).
    pub fn reset<B: Tlcs900hBus>(&mut self, bus: &mut B) {
        self.regs.reset();
        self.sr = sr::RESET_VALUE;
        self.f_alt = 0;
        self.intnest = 0;
        self.halted = false;
        self.total_cycles = 0;
        self.periph.reset();
        self.pc = bus.fetch_irq_vector(0) & ADDR_MASK;
    }

    /// Reset CPU and peripheral registers without fetching a reset vector, setting `PC = start_pc`.
    pub fn reset_to(&mut self, start_pc: u32) {
        self.regs.reset();
        self.sr = sr::RESET_VALUE;
        self.f_alt = 0;
        self.intnest = 0;
        self.halted = false;
        self.total_cycles = 0;
        self.periph.reset();
        self.pc = start_pc & ADDR_MASK;
    }

    /// Capture a compact deterministic snapshot of the full CPU + peripheral state.
    pub const fn snapshot(&self) -> Tlcs900hSnapshot {
        Tlcs900hSnapshot {
            regs: self.regs,
            pc: self.pc,
            sr: self.sr,
            f_alt: self.f_alt,
            intnest: self.intnest,
            halted: self.halted,
            internal_sfr_decode: self.internal_sfr_decode,
            total_cycles: self.total_cycles,
            periph: self.periph,
        }
    }

    /// Restore full CPU + peripheral state deterministically from a [`Tlcs900hSnapshot`].
    pub fn restore(&mut self, snap: &Tlcs900hSnapshot) {
        self.regs = snap.regs;
        self.pc = snap.pc & ADDR_MASK;
        self.sr = (snap.sr & sr::VALID_MASK) | sr::FORCED_HIGH;
        self.f_alt = snap.f_alt & flags::MASK;
        self.intnest = snap.intnest;
        self.halted = snap.halted;
        self.internal_sfr_decode = snap.internal_sfr_decode;
        self.total_cycles = snap.total_cycles;
        self.periph = snap.periph;
    }

    /// Enable or disable automatic internal SFR routing (`$000020..=$000080`) on CPU bus accesses.
    #[inline]
    pub fn set_internal_sfr_decode(&mut self, enabled: bool) {
        self.internal_sfr_decode = enabled;
    }

    /// Current 24-bit Program Counter.
    #[inline]
    pub const fn pc(&self) -> u32 {
        self.pc
    }

    /// Set the 24-bit Program Counter (masked to `ADDR_MASK`).
    #[inline]
    pub fn set_pc(&mut self, pc: u32) {
        self.pc = pc & ADDR_MASK;
    }

    /// Current 16-bit Status Register (`SR`).
    #[inline]
    pub const fn sr(&self) -> u16 {
        self.sr
    }

    /// Write the 16-bit Status Register, preserving TLCS-900/H forced `SYSM`/`MAX` bits
    /// and zeroing reserved bits.
    #[inline]
    pub fn set_sr(&mut self, val: u16) {
        self.sr = (val & sr::VALID_MASK) | sr::FORCED_HIGH;
    }

    /// Current Register File Pointer (`RFP`, `0..=3`).
    #[inline]
    pub const fn rfp(&self) -> u8 {
        ((self.sr & sr::RFP_MASK) >> sr::RFP_SHIFT) as u8
    }

    /// Set the active Register File Pointer (`RFP`, `0..=3`).
    #[inline]
    pub fn set_rfp(&mut self, bank: u8) {
        self.sr = (self.sr & !sr::RFP_MASK) | ((u16::from(bank & 0x03)) << sr::RFP_SHIFT);
    }

    /// Current Interrupt Mask Flip-Flop (`IFF`, `0..=7`).
    #[inline]
    pub const fn iff(&self) -> u8 {
        ((self.sr & sr::IFF_MASK) >> sr::IFF_SHIFT) as u8
    }

    /// Set the Interrupt Mask Flip-Flop (`IFF`, `0..=7`).
    #[inline]
    pub fn set_iff(&mut self, level: u8) {
        self.sr = (self.sr & !sr::IFF_MASK) | ((u16::from(level & 0x07)) << sr::IFF_SHIFT);
    }

    /// Current 8-bit Flag Register (`F`, low byte of `SR`).
    #[inline]
    pub const fn flags(&self) -> u8 {
        (self.sr as u8) & flags::MASK
    }

    /// Write the 8-bit Flag Register (`F`, low byte of `SR`).
    #[inline]
    pub fn set_flags(&mut self, f: u8) {
        self.sr = (self.sr & 0xFF00) | u16::from(f & flags::MASK);
    }

    /// Current active clock gear divider (`1`, `2`, `4`, `8`, or `16`).
    #[inline]
    pub const fn clock_gear(&self) -> ClockGear {
        self.periph.clock_gear
    }

    /// Program the clock gear divider directly.
    #[inline]
    pub fn set_clock_gear(&mut self, gear: ClockGear) {
        self.periph.clock_gear = gear;
    }

    /// Latch a hardware interrupt request on the integrated TMP95C061 interrupt controller.
    #[inline]
    pub fn request_irq(&mut self, source: IrqSource) {
        self.periph.intc.set_pending(source);
    }

    /// Convenience helper to latch a non-maskable `NMI` (`0xFFFF20`).
    #[inline]
    pub fn request_nmi(&mut self) {
        self.periph.intc.set_pending(IrqSource::Nmi);
    }

    /// Read a unified 8-bit register code (`0x00..=0x3F`, `0xD0..=0xFF`).
    #[inline]
    pub fn read_reg8(&self, code: u8) -> u8 {
        self.regs.read8(code, self.rfp())
    }

    /// Write a unified 8-bit register code.
    #[inline]
    pub fn write_reg8(&mut self, code: u8, val: u8) {
        let rfp = self.rfp();
        self.regs.write8(code, rfp, val);
    }

    /// Read a unified 16-bit register code.
    #[inline]
    pub fn read_reg16(&self, code: u8) -> u16 {
        self.regs.read16(code, self.rfp())
    }

    /// Write a unified 16-bit register code.
    #[inline]
    pub fn write_reg16(&mut self, code: u8, val: u16) {
        let rfp = self.rfp();
        self.regs.write16(code, rfp, val);
    }

    /// Read a unified 32-bit register code.
    #[inline]
    pub fn read_reg32(&self, code: u8) -> u32 {
        self.regs.read32(code, self.rfp())
    }

    /// Write a unified 32-bit register code.
    #[inline]
    pub fn write_reg32(&mut self, code: u8, val: u32) {
        let rfp = self.rfp();
        self.regs.write32(code, rfp, val);
    }

    /// Read `XWA` in the active register bank.
    #[inline]
    pub fn xwa(&self) -> u32 {
        self.regs.banks[usize::from(self.rfp())][0]
    }
    /// Set `XWA` in the active register bank.
    #[inline]
    pub fn set_xwa(&mut self, v: u32) {
        let b = usize::from(self.rfp());
        self.regs.banks[b][0] = v;
    }
    /// Read `XBC` in the active register bank.
    #[inline]
    pub fn xbc(&self) -> u32 {
        self.regs.banks[usize::from(self.rfp())][1]
    }
    /// Set `XBC` in the active register bank.
    #[inline]
    pub fn set_xbc(&mut self, v: u32) {
        let b = usize::from(self.rfp());
        self.regs.banks[b][1] = v;
    }
    /// Read `XDE` in the active register bank.
    #[inline]
    pub fn xde(&self) -> u32 {
        self.regs.banks[usize::from(self.rfp())][2]
    }
    /// Set `XDE` in the active register bank.
    #[inline]
    pub fn set_xde(&mut self, v: u32) {
        let b = usize::from(self.rfp());
        self.regs.banks[b][2] = v;
    }
    /// Read `XHL` in the active register bank.
    #[inline]
    pub fn xhl(&self) -> u32 {
        self.regs.banks[usize::from(self.rfp())][3]
    }
    /// Set `XHL` in the active register bank.
    #[inline]
    pub fn set_xhl(&mut self, v: u32) {
        let b = usize::from(self.rfp());
        self.regs.banks[b][3] = v;
    }

    /// Read `A` (low byte of active-bank `WA`).
    #[inline]
    pub fn a(&self) -> u8 {
        self.xwa() as u8
    }
    /// Set `A` (low byte of active-bank `WA`).
    #[inline]
    pub fn set_a(&mut self, v: u8) {
        let b = usize::from(self.rfp());
        self.regs.banks[b][0] = (self.regs.banks[b][0] & 0xFFFF_FF00) | u32::from(v);
    }
    /// Read `W` (high byte of active-bank `WA`).
    #[inline]
    pub fn w(&self) -> u8 {
        (self.xwa() >> 8) as u8
    }
    /// Set `W` (high byte of active-bank `WA`).
    #[inline]
    pub fn set_w(&mut self, v: u8) {
        let b = usize::from(self.rfp());
        self.regs.banks[b][0] = (self.regs.banks[b][0] & 0xFFFF_00FF) | (u32::from(v) << 8);
    }
    /// Read `WA` (low 16 bits of active-bank `XWA`).
    #[inline]
    pub fn wa(&self) -> u16 {
        self.xwa() as u16
    }
    /// Set `WA` (low 16 bits of active-bank `XWA`).
    #[inline]
    pub fn set_wa(&mut self, v: u16) {
        let b = usize::from(self.rfp());
        self.regs.banks[b][0] = (self.regs.banks[b][0] & 0xFFFF_0000) | u32::from(v);
    }
    /// Read `BC` (low 16 bits of active-bank `XBC`).
    #[inline]
    pub fn bc(&self) -> u16 {
        self.xbc() as u16
    }
    /// Set `BC` (low 16 bits of active-bank `XBC`).
    #[inline]
    pub fn set_bc(&mut self, v: u16) {
        let b = usize::from(self.rfp());
        self.regs.banks[b][1] = (self.regs.banks[b][1] & 0xFFFF_0000) | u32::from(v);
    }
    /// Read `DE` (low 16 bits of active-bank `XDE`).
    #[inline]
    pub fn de(&self) -> u16 {
        self.xde() as u16
    }
    /// Set `DE` (low 16 bits of active-bank `XDE`).
    #[inline]
    pub fn set_de(&mut self, v: u16) {
        let b = usize::from(self.rfp());
        self.regs.banks[b][2] = (self.regs.banks[b][2] & 0xFFFF_0000) | u32::from(v);
    }
    /// Read `HL` (low 16 bits of active-bank `XHL`).
    #[inline]
    pub fn hl(&self) -> u16 {
        self.xhl() as u16
    }
    /// Set `HL` (low 16 bits of active-bank `XHL`).
    #[inline]
    pub fn set_hl(&mut self, v: u16) {
        let b = usize::from(self.rfp());
        self.regs.banks[b][3] = (self.regs.banks[b][3] & 0xFFFF_0000) | u32::from(v);
    }

    /// Read `XIX`.
    #[inline]
    pub const fn xix(&self) -> u32 {
        self.regs.index_regs[0]
    }
    /// Set `XIX`.
    #[inline]
    pub fn set_xix(&mut self, v: u32) {
        self.regs.index_regs[0] = v;
    }
    /// Read `XIY`.
    #[inline]
    pub const fn xiy(&self) -> u32 {
        self.regs.index_regs[1]
    }
    /// Set `XIY`.
    #[inline]
    pub fn set_xiy(&mut self, v: u32) {
        self.regs.index_regs[1] = v;
    }
    /// Read `XIZ`.
    #[inline]
    pub const fn xiz(&self) -> u32 {
        self.regs.index_regs[2]
    }
    /// Set `XIZ`.
    #[inline]
    pub fn set_xiz(&mut self, v: u32) {
        self.regs.index_regs[2] = v;
    }
    /// Read `XSP`.
    #[inline]
    pub const fn xsp(&self) -> u32 {
        self.regs.index_regs[3]
    }
    /// Set `XSP`.
    #[inline]
    pub fn set_xsp(&mut self, v: u32) {
        self.regs.index_regs[3] = v;
    }

    /// Read a TLCS-900/H Control Register (`DMAS0..3`, `DMAD0..3`, `DMAC0..3`, `DMAM0..3`, `INTNEST`).
    pub fn read_control_reg(&self, width: Width, code: u8) -> u32 {
        let raw = match code {
            0x00..=0x0F => {
                let ch = usize::from((code >> 2) & 0x03);
                let shift = u32::from(code & 0x03) * 8;
                self.periph.micro_dma[ch].dmas >> shift
            }
            0x10..=0x1F => {
                let ch = usize::from((code >> 2) & 0x03);
                let shift = u32::from(code & 0x03) * 8;
                self.periph.micro_dma[ch].dmad >> shift
            }
            0x20..=0x2F => {
                let ch = usize::from((code >> 2) & 0x03);
                let packed = u32::from(self.periph.micro_dma[ch].dmac)
                    | (u32::from(self.periph.micro_dma[ch].dmam) << 16);
                let shift = u32::from(code & 0x03) * 8;
                packed >> shift
            }
            0x3C..=0x3D => {
                let shift = u32::from(code & 0x01) * 8;
                u32::from(self.intnest) >> shift
            }
            _ => 0,
        };
        alu::mask_width(width, raw)
    }

    /// Write a TLCS-900/H Control Register (`DMAS0..3`, `DMAD0..3`, `DMAC0..3`, `DMAM0..3`, `INTNEST`).
    pub fn write_control_reg(&mut self, width: Width, code: u8, val: u32) {
        let width_mask = alu::mask_width(width, u32::MAX);
        let masked_val = val & width_mask;
        match code {
            0x00..=0x0F => {
                let ch = usize::from((code >> 2) & 0x03);
                let shift = u32::from(code & 0x03) * 8;
                let clear = !(width_mask.wrapping_shl(shift));
                let updated =
                    (self.periph.micro_dma[ch].dmas & clear) | (masked_val.wrapping_shl(shift));
                self.periph.micro_dma[ch].dmas = updated & ADDR_MASK;
            }
            0x10..=0x1F => {
                let ch = usize::from((code >> 2) & 0x03);
                let shift = u32::from(code & 0x03) * 8;
                let clear = !(width_mask.wrapping_shl(shift));
                let updated =
                    (self.periph.micro_dma[ch].dmad & clear) | (masked_val.wrapping_shl(shift));
                self.periph.micro_dma[ch].dmad = updated & ADDR_MASK;
            }
            0x20..=0x2F => {
                let ch = usize::from((code >> 2) & 0x03);
                let shift = u32::from(code & 0x03) * 8;
                let packed = u32::from(self.periph.micro_dma[ch].dmac)
                    | (u32::from(self.periph.micro_dma[ch].dmam) << 16);
                let clear = !(width_mask.wrapping_shl(shift));
                let updated = (packed & clear) | (masked_val.wrapping_shl(shift));
                self.periph.micro_dma[ch].dmac = updated as u16;
                self.periph.micro_dma[ch].dmam = ((updated >> 16) as u8) & 0x1F;
            }
            0x3C..=0x3D => {
                let shift = u32::from(code & 0x01) * 8;
                let clear = !((width_mask as u16).wrapping_shl(shift));
                self.intnest = (self.intnest & clear) | ((masked_val as u16).wrapping_shl(shift));
            }
            _ => {}
        }
    }
}
