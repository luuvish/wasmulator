// SPDX-License-Identifier: MIT
//! Clean-room Motorola 68000 / MC68030 (with On-Chip PMMU & MC68881/68882 FPU) CPU core
//! for `wasmulator`.
//!
//! Designed for zero dynamic dispatch and zero heap allocations in hot execution loops:
//! - Concrete system buses (e.g., Sega Mega Drive 68k bus @ 7.67 MHz or Sharp X68000/X68030)
//!   implement [`BusM68k`] so [`CpuM68k::step`] and [`CpuM68k::run_cycles`] monomorphize
//!   completely at compile time.
//! - All 65,536 16-bit opcodes dispatch in O(1) via static compile-time tables
//!   ([`OPCODE_TABLE`] for MC68000 and [`OPCODE_TABLE_68030`] for MC68030 + PMMU + FPU).
//! - Static-dispatch [`M68kArch`] profiles ([`Mc68000`] default, [`Mc68030`]) plus the
//!   zero-`dyn` [`CpuM68kCore`] enum wrapper allow multi-model systems (`X68000Ace`,
//!   `X68000Xvi`, `X68030`) to switch models cleanly without regressions to MC68000 callers.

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
pub mod fpu;
pub mod mmu;

pub use cpu::{
    AddressError, BusError, CpuM68k, CpuM68k020Core, CpuM68kCore, M68030SaveState, M68kSaveState,
};
pub use decode::{
    decode_opcode, decode_opcode_68030, Condition, OpKind, Size, OPCODE_TABLE, OPCODE_TABLE_68030,
};
pub use disasm::{
    disassemble, disassemble_at, disassemble_at_68020, disassemble_at_68030, disassemble_at_model,
    DisassembledInstruction,
};
pub use fpu::{ExtFloat, FpuSaveState, FpuState};
pub use mmu::{PmmuSaveState, PmmuState};

/// Motorola 68000 / MC68030 Status Register (`SR`) bit masks (`T1_T0_S_M_IPM_XNZVC`).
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
    /// Master/Interrupt stack select flag (bit 12, MC68020/MC68030 only).
    pub const M: u16 = 0x1000;
    /// Supervisor mode flag (bit 13).
    pub const S: u16 = 0x2000;
    /// Trace on change-of-flow flag (bit 14, MC68020/MC68030 only).
    pub const T0: u16 = 0x4000;
    /// Trace enable flag (bit 15; T1 on MC68000/MC68030).
    pub const T: u16 = 0x8000;
    /// Alias for `sr::T` (bit 15, Trace on any instruction).
    pub const T1: u16 = 0x8000;
    /// Combined Trace mask (`T1 | T0`).
    pub const TRACE_MASK: u16 = 0xC000;
    /// All implemented SR bits on MC68000 (`T | S | IPM | XNZVC`).
    pub const MASK_68000: u16 = 0xA71F;
    /// All implemented SR bits on MC68020 (`T1 | T0 | S | M | IPM | XNZVC`).
    pub const MASK_68020: u16 = 0xF71F;
    /// All implemented SR bits on MC68030 (`T1 | T0 | S | M | IPM | XNZVC`).
    pub const MASK_68030: u16 = 0xF71F;
}

/// MC68020 / MC68030 Cache Control Register (`CACR`) bit masks (256-byte I-cache & optional D-cache).
pub mod cacr {
    /// Enable Instruction Cache (bit 0).
    pub const EI: u32 = 0x0000_0001;
    /// Freeze Instruction Cache (bit 1).
    pub const FI: u32 = 0x0000_0002;
    /// Clear Entry in Instruction Cache (bit 2, write-only, always reads 0).
    pub const CEI: u32 = 0x0000_0004;
    /// Clear Instruction Cache (bit 3, write-only, always reads 0).
    pub const CI: u32 = 0x0000_0008;
    /// Instruction Burst Enable (bit 4, MC68030 only).
    pub const IBE: u32 = 0x0000_0010;
    /// Enable Data Cache (bit 8, MC68030 only).
    pub const ED: u32 = 0x0000_0100;
    /// Freeze Data Cache (bit 9, MC68030 only).
    pub const FD: u32 = 0x0000_0200;
    /// Clear Entry in Data Cache (bit 10, write-only, MC68030 only, always reads 0).
    pub const CED: u32 = 0x0000_0400;
    /// Clear Data Cache (bit 11, write-only, MC68030 only, always reads 0).
    pub const CD: u32 = 0x0000_0800;
    /// Data Burst Enable (bit 12, MC68030 only).
    pub const DBE: u32 = 0x0000_1000;
    /// Write Allocate (bit 13, MC68030 only).
    pub const WA: u32 = 0x0000_2000;
    /// Readable/stored MC68020 CACR bits (`FI | EI`; no D-cache or burst bits).
    pub const STORED_MASK_68020: u32 = FI | EI;
    /// Readable/stored MC68030 CACR bits (`WA | DBE | FD | ED | IBE | FI | EI`).
    pub const STORED_MASK: u32 = WA | DBE | FD | ED | IBE | FI | EI;
}

/// Motorola 68000 / MC68030 exception vector numbers (`vector_addr = VBR + vector * 4`).
pub mod vectors {
    /// Initial Supervisor Stack Pointer (`0x000000`).
    pub const RESET_SSP: u8 = 0;
    /// Initial Program Counter (`0x000004`).
    pub const RESET_PC: u8 = 1;
    /// Bus Error (`0x000008`).
    pub const BUS_ERROR: u8 = 2;
    /// Address Error (`0x00000C`).
    pub const ADDRESS_ERROR: u8 = 3;
    /// Illegal Instruction (`0x000010`).
    pub const ILLEGAL_INSTRUCTION: u8 = 4;
    /// Zero Divide (`DIVU`/`DIVS`/`DIV*.L`, `0x000014`).
    pub const ZERO_DIVIDE: u8 = 5;
    /// `CHK` / `CHK2` Instruction (`0x000018`).
    pub const CHK: u8 = 6;
    /// `TRAPV` / `TRAPcc` / `cpTRAPcc` Instruction (`0x00001C`).
    pub const TRAPV: u8 = 7;
    /// Privilege Violation (`0x000020`).
    pub const PRIVILEGE_VIOLATION: u8 = 8;
    /// Trace Exception (`0x000024`).
    pub const TRACE: u8 = 9;
    /// Line 1010 Emulator (`0xAxxx`, `0x000028`).
    pub const LINE_A: u8 = 10;
    /// Line 1111 Emulator (`0xFxxx`, `0x00002C`).
    pub const LINE_F: u8 = 11;
    /// Coprocessor Protocol Violation (`0x000034`, MC68020/MC68030).
    pub const COPROCESSOR_PROTOCOL_VIOLATION: u8 = 13;
    /// Format Error (`0x000038`, MC68010+ `RTE`/`FRESTORE`).
    pub const FORMAT_ERROR: u8 = 14;
    /// Uninitialized Interrupt Vector (`0x00003C`).
    pub const UNINITIALIZED_IRQ: u8 = 15;
    /// Spurious Interrupt (`0x000060`).
    pub const SPURIOUS_IRQ: u8 = 24;
    /// Base vector for Level 1..=7 autovectored interrupts (`24 + level` = `25..=31`).
    pub const AUTOVECTOR_BASE: u8 = 24;
    /// Base vector for `TRAP #0..#15` (`32 + n` = `32..=47`).
    pub const TRAP_BASE: u8 = 32;
    /// FP Branch or Set on Unordered Condition (`0x0000C0`, MC68881/68882).
    pub const FPU_BSUN: u8 = 48;
    /// FP Inexact Result (`0x0000C4`, MC68881/68882).
    pub const FPU_INEXACT: u8 = 49;
    /// FP Divide by Zero (`0x0000C8`, MC68881/68882).
    pub const FPU_DIV_ZERO: u8 = 50;
    /// FP Underflow (`0x0000CC`, MC68881/68882).
    pub const FPU_UNDERFLOW: u8 = 51;
    /// FP Operand Error (`0x0000D0`, MC68881/68882).
    pub const FPU_OPERAND_ERROR: u8 = 52;
    /// FP Overflow (`0x0000D4`, MC68881/68882).
    pub const FPU_OVERFLOW: u8 = 53;
    /// FP Signaling NaN (`0x0000D8`, MC68881/68882).
    pub const FPU_SNAN: u8 = 54;
    /// PMMU Configuration Error (`0x0000E0`, MC68030).
    pub const MMU_CONFIGURATION_ERROR: u8 = 56;
}

/// Motorola 68000 / MC68030 bus Function Code (`FC2..FC0`) constants.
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

/// Runtime CPU model selector for multi-profile systems (e.g., X68000 Ace/XVI vs X68030).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum M68kModel {
    /// Motorola MC68000 (24-bit bus, strict alignment, no PMMU/FPU).
    #[default]
    Mc68000,
    /// Motorola MC68030 (32-bit bus, full 68020/030 ISA, on-chip PMMU & MC68881/68882 FPU).
    Mc68030,
}

/// Static-dispatch Motorola 68k architecture marker trait.
///
/// Defaults to [`Mc68000`] and provides compile-time specialization for [`Mc68030`]
/// (32-bit bus + 68020/030 ISA + on-chip PMMU + MC68881/68882 FPU) with zero overhead
/// on MC68000 builds.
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
    /// Whether MC68020/MC68030 32-bit ISA, `VBR`, control registers, and Format 0/1/2/A/B frames are enabled.
    const IS_68030: bool = false;
    /// Whether the on-chip MC68030 PMMU (CpID 0) is present.
    const HAS_PMMU: bool = false;
    /// Whether an MC68881/68882 FPU (CpID 1) is present by default.
    const HAS_FPU: bool = false;
    /// Readable/stored `CACR` bits (`STORED_MASK_68020` on MC68020; `STORED_MASK` on MC68030).
    const CACR_STORED_MASK: u32 = cacr::STORED_MASK;
    /// Whether an on-chip Data Cache (`CACR` `CD`/`CED`/`ED`/`FD`/`DBE`/`WA`) is present.
    const HAS_DCACHE: bool = false;
    /// Whether MC68020-only `CALLM` / `RTM` module call/return instructions are implemented.
    const HAS_CALLM_RTM: bool = false;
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
    const IS_68030: bool = false;
    const HAS_PMMU: bool = false;
    const HAS_FPU: bool = false;
    const CACR_STORED_MASK: u32 = 0;
    const HAS_DCACHE: bool = false;
    const HAS_CALLM_RTM: bool = false;
}

/// Motorola MC68020 / MC68EC020 architecture profile (Amiga 1200 AGA):
/// full 32-bit 68020 ISA (`BF*`, 32-bit `MUL*/DIV*`, `EXTB.L`, `PACK`/`UNPK`, `CAS`/`CAS2`,
/// `CHK2`/`CMP2`, `CALLM`/`RTM`, scaled index & memory-indirect EA, `VBR`, 256-byte I-cache
/// `CACR`), with **no** on-chip PMMU and **no** FPU so all Line-F coprocessor opcodes cleanly
/// trap to Vector `#11` (`LINE_F`) and PMMU/FPU code is dead-code-eliminated at compile time.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct Mc68020;

impl M68kArch for Mc68020 {
    const NAME: &'static str = "MC68020";
    const ADDR_MASK: u32 = 0xFFFF_FFFF;
    const SR_MASK: u16 = sr::MASK_68020;
    const MOVE_FROM_SR_PRIVILEGED: bool = true;
    const STRICT_DATA_ALIGNMENT: bool = false;
    const DUMMY_READ_ON_CLR_AND_MOVE_SR: bool = false;
    const IS_68030: bool = true;
    const HAS_PMMU: bool = false;
    const HAS_FPU: bool = false;
    const CACR_STORED_MASK: u32 = cacr::STORED_MASK_68020;
    const HAS_DCACHE: bool = false;
    const HAS_CALLM_RTM: bool = true;
}

/// Motorola MC68030 architecture profile (32-bit external bus, unaligned data accesses,
/// full 68020/030 ISA, on-chip PMMU, 256B I/D cache control, and MC68881/68882 FPU).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct Mc68030;

impl M68kArch for Mc68030 {
    const NAME: &'static str = "MC68030";
    const ADDR_MASK: u32 = 0xFFFF_FFFF;
    const SR_MASK: u16 = sr::MASK_68030;
    const MOVE_FROM_SR_PRIVILEGED: bool = true;
    const STRICT_DATA_ALIGNMENT: bool = false;
    const DUMMY_READ_ON_CLR_AND_MOVE_SR: bool = false;
    const IS_68030: bool = true;
    const HAS_PMMU: bool = true;
    const HAS_FPU: bool = true;
    const CACR_STORED_MASK: u32 = cacr::STORED_MASK;
    const HAS_DCACHE: bool = true;
    const HAS_CALLM_RTM: bool = false;
}

/// Static-dispatch Motorola 68000 / MC68030 memory & interrupt bus trait.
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

    /// Optional MC68030 callback fired when `PMOVE` (`TC`/`CRP`/`SRP`/`TT0`/`TT1`) or
    /// `PFLUSH`/`PFLUSHA` invalidates the PMMU ATC/TLB so host Fastmem tables can flush.
    #[inline]
    fn on_mmu_invalidate(&mut self) {}

    /// Optional MC68030 callback fired when `MOVEC Rn, CACR` clears/updates I-cache or D-cache.
    #[inline]
    fn on_cache_invalidate(&mut self, _cacr_written: u32) {}

    /// Optional function-code-tagged 8-bit read used by MC68010/MC68030 `MOVES`.
    #[inline]
    fn read_fc8(&mut self, _fc: u8, addr: u32) -> u8 {
        self.read8(addr)
    }

    /// Optional function-code-tagged 8-bit write used by MC68010/MC68030 `MOVES`.
    #[inline]
    fn write_fc8(&mut self, _fc: u8, addr: u32, val: u8) {
        self.write8(addr, val);
    }

    /// Optional external `/BERR` (Bus Error) latch consumed immediately after a bus read/write.
    ///
    /// Defaults to `false` (zero overhead via static dispatch on systems without external bus
    /// errors such as Mega Drive). Systems with hardware bus-timeout decoding (such as Sharp
    /// X68000 / X68030) return `true` when the last bus cycle targeted unmapped memory or
    /// unpopulated expansion I/O so the CPU raises Vector 2 (Bus Error).
    #[inline]
    fn take_bus_error(&mut self) -> bool {
        false
    }
}
