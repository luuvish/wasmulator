// SPDX-License-Identifier: MIT
//! Clean-room Motorola 68000 CPU core for `wasmulator`.
//!
//! Designed for zero dynamic dispatch and zero heap allocations in hot execution loops:
//! - Concrete system buses (e.g., Sega Mega Drive 68k bus @ 7.67 MHz or Sharp X68000)
//!   implement [`BusM68k`] so [`CpuM68k::step`] and [`CpuM68k::run_cycles`] monomorphize
//!   completely at compile time.
//! - All 65,536 16-bit opcodes dispatch in O(1) via the static compile-time [`OPCODE_TABLE`].
//! - Static-dispatch [`M68kArch`] marker (defaulting to [`Mc68000`]) structures the crate
//!   cleanly for Phase 12 extensions (MC68030 MMU and MC68881/68882 FPU) without breaking
//!   MC68000 callers.

#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]

#[cfg(feature = "alloc")]
extern crate alloc;

pub mod alu;
pub mod cpu;
pub mod decode;
pub mod disasm;
pub mod ea;
mod exec;

pub use cpu::{AddressError, CpuM68k, M68kSaveState};
pub use decode::{decode_opcode, Condition, OpKind, Size, OPCODE_TABLE};
pub use disasm::{disassemble, disassemble_at, DisassembledInstruction};

/// Motorola 68000 Status Register (`SR`) bit masks (`T_S_IPM_XNZVC`).
pub mod sr {
    /// Carry flag (bit 0).
    pub const C: u16 = 0x0001;
    /// Overflow flag (bit 1).
    pub const V: u16 = 0x0002;
    /// Zero flag (bit 2).
    pub const Z: u16 = 0x0004;
    /// Negative flag (bit 3).
    pub const N: u16 = 0x0008;
    /// Extend flag (bit 4).
    pub const X: u16 = 0x0010;
    /// Condition Code Register (`CCR`) mask (bits 4..=0).
    pub const CCR_MASK: u16 = 0x001F;
    /// Interrupt Priority Mask (`IPM`, bits 10..=8).
    pub const IPM_MASK: u16 = 0x0700;
    /// Interrupt Priority Mask bit shift.
    pub const IPM_SHIFT: u16 = 8;
    /// Supervisor mode flag (bit 13).
    pub const S: u16 = 0x2000;
    /// Trace enable flag (bit 15; T1 on MC68000).
    pub const T: u16 = 0x8000;
    /// All implemented SR bits on MC68000 (`T | S | IPM | XNZVC`).
    pub const MASK_68000: u16 = 0xA71F;
}

/// Motorola 68000 exception vector numbers (`vector_addr = vector * 4`).
pub mod vectors {
    /// Initial Supervisor Stack Pointer (`0x000000`).
    pub const RESET_SSP: u8 = 0;
    /// Initial Program Counter (`0x000004`).
    pub const RESET_PC: u8 = 1;
    /// Bus Error (Group 0, `0x000008`).
    pub const BUS_ERROR: u8 = 2;
    /// Address Error (Group 0, `0x00000C`).
    pub const ADDRESS_ERROR: u8 = 3;
    /// Illegal Instruction (`0x000010`).
    pub const ILLEGAL_INSTRUCTION: u8 = 4;
    /// Zero Divide (`DIVU`/`DIVS`, `0x000014`).
    pub const ZERO_DIVIDE: u8 = 5;
    /// `CHK` Instruction (`0x000018`).
    pub const CHK: u8 = 6;
    /// `TRAPV` Instruction (`0x00001C`).
    pub const TRAPV: u8 = 7;
    /// Privilege Violation (`0x000020`).
    pub const PRIVILEGE_VIOLATION: u8 = 8;
    /// Trace Exception (`0x000024`).
    pub const TRACE: u8 = 9;
    /// Line 1010 Emulator (`0xAxxx`, `0x000028`).
    pub const LINE_A: u8 = 10;
    /// Line 1111 Emulator (`0xFxxx`, `0x00002C`).
    pub const LINE_F: u8 = 11;
    /// Uninitialized Interrupt Vector (`0x00003C`).
    pub const UNINITIALIZED_IRQ: u8 = 15;
    /// Spurious Interrupt (`0x000060`).
    pub const SPURIOUS_IRQ: u8 = 24;
    /// Base vector for Level 1..=7 autovectored interrupts (`24 + level` = `25..=31`).
    pub const AUTOVECTOR_BASE: u8 = 24;
    /// Base vector for `TRAP #0..#15` (`32 + n` = `32..=47`).
    pub const TRAP_BASE: u8 = 32;
}

/// Motorola 68000 bus Function Code (`FC2..FC0`) constants used in Group 0 stack frames.
pub mod fc {
    /// User Data Space (`0b001`).
    pub const USER_DATA: u16 = 0b001;
    /// User Program Space (`0b010`).
    pub const USER_PROGRAM: u16 = 0b010;
    /// Supervisor Data Space (`0b101`).
    pub const SUPERVISOR_DATA: u16 = 0b101;
    /// Supervisor Program Space (`0b110`).
    pub const SUPERVISOR_PROGRAM: u16 = 0b110;
    /// CPU Space / Interrupt Acknowledge (`0b111`).
    pub const CPU_SPACE: u16 = 0b111;
}

/// Static-dispatch Motorola 68k architecture marker trait.
///
/// Defaults to [`Mc68000`] in Phase 11 and provides clean compile-time extension hooks
/// for Phase 12 (MC68030 32-bit bus + PMMU + MC68881/68882 FPU).
pub trait M68kArch: Copy + Clone + Default + PartialEq + Eq + 'static {
    /// Human-readable processor model name.
    const NAME: &'static str;
    /// External address bus mask (`0x00FF_FFFF` on 24-bit MC68000; `0xFFFF_FFFF` on MC68030).
    const ADDR_MASK: u32;
    /// Implemented Status Register bit mask.
    const SR_MASK: u16;
    /// Whether `MOVE SR, <ea>` is privileged (`false` on MC68000, `true` on MC68010+).
    const MOVE_FROM_SR_PRIVILEGED: bool;
    /// Whether odd word/long data accesses raise Address Error (`true` on MC68000, `false` on MC68020+).
    const STRICT_DATA_ALIGNMENT: bool;
    /// Whether `CLR` and `MOVE from SR` perform the MC68000 dummy read before writing memory.
    const DUMMY_READ_ON_CLR_AND_MOVE_SR: bool;
}

/// Motorola MC68000 architecture profile (24-bit external bus, 16-bit data bus, strict alignment).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct Mc68000;

impl M68kArch for Mc68000 {
    const NAME: &'static str = "MC68000";
    const ADDR_MASK: u32 = 0x00FF_FFFF;
    const SR_MASK: u16 = sr::MASK_68000;
    const MOVE_FROM_SR_PRIVILEGED: bool = false;
    const STRICT_DATA_ALIGNMENT: bool = true;
    const DUMMY_READ_ON_CLR_AND_MOVE_SR: bool = true;
}

/// Static-dispatch Motorola 68000 memory & interrupt bus trait.
///
/// Implementing this trait directly on a concrete system bus eliminates virtual calls
/// and allows the compiler to inline Fastmem, VDP/MMIO dispatch, and wait states straight
/// into [`CpuM68k::step`] and [`CpuM68k::run_cycles`].
pub trait BusM68k {
    /// Read an 8-bit byte from `addr` (already masked by `M68kArch::ADDR_MASK`).
    fn read8(&mut self, addr: u32) -> u8;

    /// Read a big-endian 16-bit word from an even `addr` (masked by `M68kArch::ADDR_MASK`).
    fn read16(&mut self, addr: u32) -> u16;

    /// Write an 8-bit byte to `addr` (masked by `M68kArch::ADDR_MASK`).
    fn write8(&mut self, addr: u32, val: u8);

    /// Write a big-endian 16-bit word to an even `addr` (masked by `M68kArch::ADDR_MASK`).
    fn write16(&mut self, addr: u32, val: u16);

    /// Side-effect-free 8-bit read for disassemblers and debuggers.
    #[inline]
    fn peek8(&self, _addr: u32) -> u8 {
        0xFF
    }

    /// Side-effect-free big-endian 16-bit read for disassemblers and debuggers.
    #[inline]
    fn peek16(&self, addr: u32) -> u16 {
        let hi = self.peek8(addr);
        let lo = self.peek8(addr.wrapping_add(1));
        u16::from_be_bytes([hi, lo])
    }

    /// Encoded interrupt priority level (`0..=7`).
    /// `0` = no IRQ, `1..=6` = maskable level-sensitive IRQ, `7` = non-maskable edge-triggered NMI.
    #[inline]
    fn irq_level(&self) -> u8 {
        0
    }

    /// Acknowledge an interrupt of `level` (`1..=7`) during the IACK bus cycle.
    ///
    /// Return `Some(vector_number)` for vectored interrupts, or `None` for autovectored
    /// interrupts (vector `24 + level`, i.e., `25..=31`).
    #[inline]
    fn ack_irq(&mut self, _level: u8) -> Option<u8> {
        None
    }

    /// Invoked when the CPU executes the privileged `RESET` instruction
    /// (asserts external `/RESET` for 124 clock cycles without resetting CPU registers).
    #[inline]
    fn on_reset(&mut self) {}

    /// Controls whether memory `TAS <ea>` writes bit 7 back to the bus.
    ///
    /// Defaults to `true` (standard MC68000). Sega Mega Drive buses return `false` to model
    /// the hardware bus-lock write-suppress quirk (register `TAS Dn` always writes back).
    #[inline]
    fn tas_allows_write(&self) -> bool {
        true
    }

    /// Optional bus-freeze / DMA yield hook checked by [`CpuM68k::run_cycles`].
    ///
    /// When `true` (e.g., Mega Drive VDP 68k-to-VRAM DMA freezing the 68000),
    /// `run_cycles` returns early so the host system can advance DMA slots.
    #[inline]
    fn should_yield(&self) -> bool {
        false
    }

    /// Optional callback notifying the bus of elapsed clock cycles after each step.
    #[inline]
    fn on_cycles(&mut self, _cycles: u32) {}
}
