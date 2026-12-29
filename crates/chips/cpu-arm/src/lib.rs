// SPDX-License-Identifier: MIT
//! Clean-room dual-architecture ARMv4T (ARM7TDMI @ 33.51 MHz) and ARMv5TE
//! (ARM946E-S @ 67.03 MHz) CPU crate for `wasmulator`.
//!
//! Designed for maximum WASM/native performance with zero dynamic dispatch
//! and zero heap allocations in hot execution loops:
//! - Static-dispatch [`ArmArch`] markers ([`ArmV4T`] and [`ArmV5TE`]) monomorphize
//!   all architecture-specific behavior (`LDR PC`/`LDM {PC}` Thumb interworking,
//!   `LDM`/`STM` writeback & empty-list quirks, unaligned `LDRH`/`LDRSH`, ARMv5TE
//!   DSP multiplies, saturating arithmetic, `CLZ`, `BLX`, `BKPT`, `LDRD`/`STRD`,
//!   and ARM946E-S CP15) at compile time.
//! - Static-dispatch [`BusArm`] trait lets concrete system buses inline Fastmem
//!   and wait-state cycle accounting directly into [`CpuArm::step`] and
//!   [`CpuArm::step_block`].
//! - Static-dispatch [`BlockExecutor`] trait + [`DecodedBlockCache`] pre-decode
//!   hot ARM and Thumb basic blocks once into compact 12-byte [`DecodedOp`]
//!   micro-op arrays with O(1) 4 KiB page invalidation and bit-exact parity with
//!   single-step execution.
//! - Guest-only `serde` SaveState serialization never persists the decoded block
//!   cache and cleanly rebuilds it on load.

#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]

#[cfg(feature = "alloc")]
extern crate alloc;

mod arm;
pub mod cache;
pub mod cp15;
pub mod disasm;
pub mod ir;
pub mod shifter;
mod thumb;

use core::marker::PhantomData;

pub use cache::{
    BlockExecutor, DecodedBlock, DecodedBlockCache, InterpreterExecutor, MAX_BLOCK_OPS, PAGE_MASK,
    PAGE_SHIFT,
};
pub use cp15::{Cp15, Cp15WriteEffect};
pub use disasm::{
    disassemble, disassemble_arm_word, disassemble_at, disassemble_thumb_halfword,
    DisassembledInstruction,
};
pub use ir::{decode_arm, decode_thumb, execute_op, DecodedOp, ExecResult, OpKind, StoreSpan};

/// CPSR / SPSR flag bit masks.
pub mod cpsr {
    /// Negative flag (bit 31).
    pub const N: u32 = 1 << 31;
    /// Zero flag (bit 30).
    pub const Z: u32 = 1 << 30;
    /// Carry flag (bit 29).
    pub const C: u32 = 1 << 29;
    /// Overflow flag (bit 28).
    pub const V: u32 = 1 << 28;
    /// Sticky DSP saturation flag (bit 27, ARMv5TE only).
    pub const Q: u32 = 1 << 27;
    /// All four NZCV ALU condition flags (`0xF000_0000`).
    pub const NZCV: u32 = N | Z | C | V;
    /// IRQ disable bit (bit 7).
    pub const I: u32 = 1 << 7;
    /// FIQ disable bit (bit 6).
    pub const F: u32 = 1 << 6;
    /// Thumb execution state bit (bit 5).
    pub const T: u32 = 1 << 5;
    /// Mode field bit mask (bits 4..=0).
    pub const MODE_MASK: u32 = 0x1F;

    /// Implemented CPSR/SPSR bits on ARMv4T (ARM7TDMI): `NZCV` + `IFT` + `M[4:0]`.
    pub const MASK_V4T: u32 = 0xF000_00FF;
    /// Implemented CPSR/SPSR bits on ARMv5TE (ARM946E-S): `NZCVQ` + `IFT` + `M[4:0]`.
    pub const MASK_V5TE: u32 = 0xF800_00FF;
}

/// Exception vector offsets relative to vector base (`0x0000_0000` or CP15 `0xFFFF_0000`).
pub mod vectors {
    /// Hardware Reset (`base + 0x00`).
    pub const RESET: u32 = 0x00;
    /// Undefined Instruction (`base + 0x04`).
    pub const UNDEF: u32 = 0x04;
    /// Software Interrupt (`base + 0x08`).
    pub const SWI: u32 = 0x08;
    /// Prefetch Abort / `BKPT` (`base + 0x0C`).
    pub const PREFETCH_ABORT: u32 = 0x0C;
    /// Data Abort (`base + 0x10`).
    pub const DATA_ABORT: u32 = 0x10;
    /// IRQ (`base + 0x18`).
    pub const IRQ: u32 = 0x18;
    /// FIQ (`base + 0x1C`).
    pub const FIQ: u32 = 0x1C;
}

/// Static-dispatch ARM architecture configuration trait.
pub trait ArmArch: Copy + Clone + Default + PartialEq + Eq + 'static {
    /// True for ARMv5TE (ARM946E-S), false for ARMv4T (ARM7TDMI).
    const IS_V5: bool;
    /// True if CP15 System Control Coprocessor is present (ARM946E-S).
    const HAS_CP15: bool;
    /// Human-readable processor name.
    const NAME: &'static str;
}

/// ARMv4T marker type (Nintendo DS ARM7TDMI @ 33.51 MHz).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct ArmV4T;

impl ArmArch for ArmV4T {
    const IS_V5: bool = false;
    const HAS_CP15: bool = false;
    const NAME: &'static str = "ARM7TDMI";
}

/// ARMv5TE marker type (Nintendo DS ARM946E-S @ 67.03 MHz).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct ArmV5TE;

impl ArmArch for ArmV5TE {
    const IS_V5: bool = true;
    const HAS_CP15: bool = true;
    const NAME: &'static str = "ARM946E-S";
}

/// Type alias for the Nintendo DS ARM7TDMI (ARMv4T) CPU with [`DecodedBlockCache`].
pub type Arm7Tdmi = CpuArm<ArmV4T, DecodedBlockCache>;

/// Type alias for the Nintendo DS ARM946E-S (ARMv5TE) CPU with [`DecodedBlockCache`].
pub type Arm946Es = CpuArm<ArmV5TE, DecodedBlockCache>;

/// ARM processor privilege modes (`CPSR[4:0]`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Mode {
    User = 0x10,
    Fiq = 0x11,
    Irq = 0x12,
    Supervisor = 0x13,
    Abort = 0x17,
    Undefined = 0x1B,
    System = 0x1F,
}

impl Mode {
    /// Decode 5-bit `CPSR[4:0]` mode encoding into a [`Mode`], if valid.
    #[inline]
    pub const fn from_bits(bits: u32) -> Option<Self> {
        match bits & 0x1F {
            0x10 => Some(Self::User),
            0x11 => Some(Self::Fiq),
            0x12 => Some(Self::Irq),
            0x13 => Some(Self::Supervisor),
            0x17 => Some(Self::Abort),
            0x1B => Some(Self::Undefined),
            0x1F => Some(Self::System),
            _ => None,
        }
    }

    /// Raw 5-bit `CPSR[4:0]` encoding.
    #[inline]
    pub const fn bits(self) -> u32 {
        self as u32
    }

    /// Index into `spsr: [u32; 5]` (`[FIQ, SVC, ABT, IRQ, UND]`), or `None` for User/System.
    #[inline]
    pub const fn spsr_index(self) -> Option<usize> {
        match self {
            Self::Fiq => Some(0),
            Self::Supervisor => Some(1),
            Self::Abort => Some(2),
            Self::Irq => Some(3),
            Self::Undefined => Some(4),
            Self::User | Self::System => None,
        }
    }
}

/// ARM architectural exception types.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Exception {
    Reset,
    Undefined,
    Swi,
    PrefetchAbort,
    DataAbort,
    Irq,
    Fiq,
}

impl Exception {
    /// Vector table offset (`0x00..=0x1C`).
    #[inline]
    pub const fn vector_offset(self) -> u32 {
        match self {
            Self::Reset => vectors::RESET,
            Self::Undefined => vectors::UNDEF,
            Self::Swi => vectors::SWI,
            Self::PrefetchAbort => vectors::PREFETCH_ABORT,
            Self::DataAbort => vectors::DATA_ABORT,
            Self::Irq => vectors::IRQ,
            Self::Fiq => vectors::FIQ,
        }
    }

    /// Target privilege mode entered on this exception.
    #[inline]
    pub const fn target_mode(self) -> Mode {
        match self {
            Self::Reset | Self::Swi => Mode::Supervisor,
            Self::Undefined => Mode::Undefined,
            Self::PrefetchAbort | Self::DataAbort => Mode::Abort,
            Self::Irq => Mode::Irq,
            Self::Fiq => Mode::Fiq,
        }
    }
}

/// Static-dispatch 32-bit ARM memory and coprocessor bus interface.
///
/// Implementing this trait directly on a concrete system bus eliminates virtual
/// calls and lets the compiler inline Fastmem and wait-state accounting straight
/// into [`CpuArm::step`] and [`CpuArm::step_block`].
pub trait BusArm {
    /// Read an 8-bit value from `addr`, returning `(value, cycles)`.
    fn read8(&mut self, addr: u32) -> (u8, u32);

    /// Read a 16-bit halfword from `addr` (2-byte aligned by CPU), returning `(value, cycles)`.
    fn read16(&mut self, addr: u32) -> (u16, u32);

    /// Read a 32-bit word from `addr` (4-byte aligned by CPU), returning `(value, cycles)`.
    fn read32(&mut self, addr: u32) -> (u32, u32);

    /// Write an 8-bit value to `addr`, returning elapsed access cycles.
    fn write8(&mut self, addr: u32, val: u8) -> u32;

    /// Write a 16-bit halfword to `addr` (2-byte aligned by CPU), returning elapsed access cycles.
    fn write16(&mut self, addr: u32, val: u16) -> u32;

    /// Write a 32-bit word to `addr` (4-byte aligned by CPU), returning elapsed access cycles.
    fn write32(&mut self, addr: u32, val: u32) -> u32;

    /// Side-effect-free 32-bit read used by disassemblers, debuggers, and block-cache decode.
    fn peek32(&self, addr: u32) -> u32;

    /// Side-effect-free 16-bit read (defaults to extracting halfword from [`BusArm::peek32`]).
    #[inline]
    fn peek16(&self, addr: u32) -> u16 {
        let word = self.peek32(addr & !3);
        if (addr & 2) != 0 {
            (word >> 16) as u16
        } else {
            word as u16
        }
    }

    /// Side-effect-free 8-bit read (defaults to extracting byte from [`BusArm::peek32`]).
    #[inline]
    fn peek8(&self, addr: u32) -> u8 {
        let word = self.peek32(addr & !3);
        (word >> ((addr & 3) * 8)) as u8
    }

    /// Fetch a 32-bit ARM opcode at `addr` (defaults to [`BusArm::read32`]).
    #[inline]
    fn fetch32(&mut self, addr: u32) -> (u32, u32) {
        self.read32(addr)
    }

    /// Fetch a 16-bit Thumb opcode at `addr` (defaults to [`BusArm::read16`]).
    #[inline]
    fn fetch16(&mut self, addr: u32) -> (u16, u32) {
        self.read16(addr)
    }

    /// Return fetch wait-state cycles for an already-cached block instruction at `addr`.
    ///
    /// Defaults to calling [`BusArm::fetch16`]/[`BusArm::fetch32`] for automatic
    /// cycle parity with any custom bus. High-speed Fastmem buses can override this
    /// with an O(1) region wait-state lookup to skip memory reads on block hits.
    #[inline]
    fn fetch_cycles(&mut self, addr: u32, thumb: bool) -> u32 {
        if thumb {
            self.fetch16(addr).1
        } else {
            self.fetch32(addr).1
        }
    }

    /// Account for `cycles` internal (`I`) or halted CPU cycles.
    #[inline]
    fn idle_cycles(&mut self, _cycles: u32) {}

    /// Hook invoked on `SWI` instructions with the raw architectural comment field
    /// (`imm24` in ARM state, `imm8` in Thumb state).
    ///
    /// Return `true` if handled by a clean-room HLE BIOS (CPU continues past `SWI`
    /// without vectoring to hardware BIOS), or `false` to take the hardware SWI
    /// exception at `vector_base + 0x08`.
    #[inline]
    fn on_swi(&mut self, _comment: u32) -> bool {
        false
    }

    /// Extended HLE BIOS `SWI` hook providing mutable access to active guest
    /// registers (`R0..R15`), `CPSR`, and `halted` state.
    ///
    /// Defaults to delegating to [`BusArm::on_swi`].
    #[inline]
    fn on_swi_with_state(
        &mut self,
        comment: u32,
        _regs: &mut [u32; 16],
        _cpsr: &mut u32,
        _halted: &mut bool,
    ) -> bool {
        self.on_swi(comment)
    }

    /// Query whether the system bus requests an immediate early break out of
    /// [`CpuArm::step_block`] (e.g., after an inter-processor sync/FIFO register
    /// write so dual-CPU lockstep handshakes yield immediately to the peer CPU).
    ///
    /// Defaults to `false` (zero-cost constant-folded away for buses that do not
    /// require mid-quantum yielding).
    #[inline]
    fn should_yield(&self) -> bool {
        false
    }

    /// Consume any extra CPU cycles spent inside the most recent HLE BIOS `SWI`
    /// handled by [`BusArm::on_swi_with_state`] (e.g., `SWI 0x03 WaitByLoop`).
    ///
    /// Called immediately after `on_swi_with_state` returns `true` and added to
    /// the instruction's elapsed cycles (updating both `core.cycles` and
    /// [`CpuArm::step_block`] quantum accounting).
    ///
    /// Defaults to `0` (zero-cost constant-folded away for buses that do not
    /// report extra HLE SWI cycles).
    #[inline]
    fn take_swi_extra_cycles(&mut self) -> u32 {
        0
    }

    /// Optional CP15 `MRC` read intercept (`Some(val)` overrides embedded [`Cp15`]).
    #[inline]
    fn on_cp15_read(&mut self, _crn: u8, _crm: u8, _opc2: u8) -> Option<u32> {
        None
    }

    /// Optional CP15 `MCR` write observer invoked after embedded [`Cp15`] updates
    /// (e.g., so `sys-nds` can refresh ITCM/DTCM Fastmem routing tables).
    #[inline]
    fn on_cp15_write(&mut self, _crn: u8, _crm: u8, _opc2: u8, _val: u32) -> bool {
        false
    }
}

/// Snapshot of ARM CPU state captured immediately before executing an instruction.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CpuArmTrace {
    /// Current instruction address (`PC`).
    pub pc: u32,
    /// Raw encoded instruction (`32-bit` ARM or zero-extended `16-bit` Thumb).
    pub opcode: u32,
    /// True if executing in Thumb (16-bit) state.
    pub thumb: bool,
    /// Active registers `R0..R15` before execution (`regs[15] == pc`).
    pub regs: [u32; 16],
    /// Current Program Status Register (`CPSR`) before execution.
    pub cpsr: u32,
    /// Active mode's Saved Program Status Register (`SPSR`), if any.
    pub spsr: Option<u32>,
    /// True if CPU is currently halted in WFI / HLE Halt state.
    pub halted: bool,
    /// Total elapsed CPU cycles before execution.
    pub cycles: u64,
}

/// Pure guest-only ARM CPU architectural state (serialized by `serde` SaveState;
/// excludes all decoded block-cache state).
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CpuCore<A: ArmArch> {
    /// Active general-purpose registers `R0..R15` (`regs[15]` is current instruction `PC`).
    pub(crate) regs: [u32; 16],
    /// Banked User/System `R8..R14` (indices `0..=6` map to `R8..=R14`).
    pub(crate) bank_usr: [u32; 7],
    /// Banked FIQ `R8..R14` (indices `0..=6` map to `R8..=R14`).
    pub(crate) bank_fiq: [u32; 7],
    /// Banked IRQ `R13..R14`.
    pub(crate) bank_irq: [u32; 2],
    /// Banked Supervisor `R13..R14`.
    pub(crate) bank_svc: [u32; 2],
    /// Banked Abort `R13..R14`.
    pub(crate) bank_abt: [u32; 2],
    /// Banked Undefined `R13..R14`.
    pub(crate) bank_und: [u32; 2],
    /// Current Program Status Register (`CPSR`).
    pub(crate) cpsr: u32,
    /// Saved Program Status Registers in order `[FIQ, SVC, ABT, IRQ, UND]`.
    pub(crate) spsr: [u32; 5],
    /// Embedded ARM946E-S CP15 System Control Coprocessor state.
    pub(crate) cp15: Cp15,
    /// True when halted by CP15 WFI (`MCR p15, 0, Rd, c7, c0, 4`) or HLE `SWI Halt`.
    pub(crate) halted: bool,
    /// Level-sensitive external `IRQ` input line (`true` = asserted).
    pub(crate) irq_line: bool,
    /// Level-sensitive external `FIQ` input line (`true` = asserted).
    pub(crate) fiq_line: bool,
    /// Total elapsed CPU cycles.
    pub(crate) cycles: u64,
    /// Monotonic counter bumped whenever CP15 invalidates the instruction cache.
    pub(crate) cp15_cache_epoch: u32,
    #[cfg_attr(feature = "serde", serde(skip))]
    _arch: PhantomData<A>,
}

impl<A: ArmArch> Default for CpuCore<A> {
    fn default() -> Self {
        Self::new()
    }
}

impl<A: ArmArch> CpuCore<A> {
    /// Construct a `CpuCore` in deterministic Supervisor reset state (`SVC`, `I=1`, `F=1`, `T=0`).
    pub const fn new() -> Self {
        Self {
            regs: [0; 16],
            bank_usr: [0; 7],
            bank_fiq: [0; 7],
            bank_irq: [0; 2],
            bank_svc: [0; 2],
            bank_abt: [0; 2],
            bank_und: [0; 2],
            cpsr: Mode::Supervisor.bits() | cpsr::I | cpsr::F,
            spsr: [0; 5],
            cp15: Cp15::new(),
            halted: false,
            irq_line: false,
            fiq_line: false,
            cycles: 0,
            cp15_cache_epoch: 0,
            _arch: PhantomData,
        }
    }

    /// Implemented CPSR/SPSR bit mask for architecture `A`.
    #[inline(always)]
    pub const fn psr_mask(&self) -> u32 {
        if A::IS_V5 {
            cpsr::MASK_V5TE
        } else {
            cpsr::MASK_V4T
        }
    }

    /// Active privilege mode decoded from `CPSR[4:0]` (defaults to [`Mode::User`] on invalid bits).
    #[inline(always)]
    pub const fn mode(&self) -> Mode {
        match Mode::from_bits(self.cpsr) {
            Some(m) => m,
            None => Mode::User,
        }
    }

    /// True if executing in 16-bit Thumb state (`CPSR.T == 1`).
    #[inline(always)]
    pub const fn thumb(&self) -> bool {
        (self.cpsr & cpsr::T) != 0
    }

    /// Carry flag (`CPSR.C`).
    #[inline(always)]
    pub const fn flag_c(&self) -> bool {
        (self.cpsr & cpsr::C) != 0
    }

    /// Exception vector base (`0xFFFF_0000` on ARMv5TE with CP15 high vectors, else `0x0000_0000`).
    #[inline(always)]
    pub const fn exception_base(&self) -> u32 {
        if A::HAS_CP15 {
            self.cp15.exception_base()
        } else {
            0x0000_0000
        }
    }

    /// Read register `r` in ARM state where `R15` returns `PC + pc_offset` (`8` or `12`).
    #[inline(always)]
    pub(crate) fn read_reg_arm(&self, r: u8, pc_offset: u32) -> u32 {
        let idx = usize::from(r & 0xF);
        if idx == 15 {
            self.regs[15].wrapping_add(pc_offset)
        } else {
            self.regs[idx]
        }
    }

    /// Read register `r` in Thumb state where `R15` returns `PC + 4`.
    #[inline(always)]
    pub(crate) fn read_reg_thumb(&self, r: u8) -> u32 {
        let idx = usize::from(r & 0xF);
        if idx == 15 {
            self.regs[15].wrapping_add(4)
        } else {
            self.regs[idx]
        }
    }

    #[inline(always)]
    pub(crate) fn set_nz(&mut self, res: u32) {
        let mut f = self.cpsr & !(cpsr::N | cpsr::Z);
        if (res & 0x8000_0000) != 0 {
            f |= cpsr::N;
        }
        if res == 0 {
            f |= cpsr::Z;
        }
        self.cpsr = f;
    }

    #[inline(always)]
    pub(crate) fn set_nz_64(&mut self, res: u64) {
        let mut f = self.cpsr & !(cpsr::N | cpsr::Z);
        if (res >> 63) != 0 {
            f |= cpsr::N;
        }
        if res == 0 {
            f |= cpsr::Z;
        }
        self.cpsr = f;
    }

    #[inline(always)]
    pub(crate) fn set_nzc(&mut self, res: u32, carry: bool) {
        let mut f = self.cpsr & !(cpsr::N | cpsr::Z | cpsr::C);
        if (res & 0x8000_0000) != 0 {
            f |= cpsr::N;
        }
        if res == 0 {
            f |= cpsr::Z;
        }
        if carry {
            f |= cpsr::C;
        }
        self.cpsr = f;
    }

    #[inline(always)]
    pub(crate) fn set_nzcv(&mut self, res: u32, carry: bool, overflow: bool) {
        let mut f = self.cpsr & !cpsr::NZCV;
        if (res & 0x8000_0000) != 0 {
            f |= cpsr::N;
        }
        if res == 0 {
            f |= cpsr::Z;
        }
        if carry {
            f |= cpsr::C;
        }
        if overflow {
            f |= cpsr::V;
        }
        self.cpsr = f;
    }

    /// Set `PC` aligned to the current `CPSR.T` state (`!1` in Thumb; `!3` in ARM
    /// on ARMv5TE, while ARMv4T preserves raw `R15[1:0]` bits and aligns fetches).
    #[inline(always)]
    pub(crate) fn set_pc_aligned(&mut self, val: u32) {
        if self.thumb() {
            self.regs[15] = val & !1;
        } else if A::IS_V5 {
            self.regs[15] = val & !3;
        } else {
            self.regs[15] = val;
        }
    }

    /// Perform `BX`/`BLX` interworking branch to `target`.
    #[inline(always)]
    pub(crate) fn branch_exchange(&mut self, target: u32) {
        if (target & 1) != 0 {
            self.cpsr |= cpsr::T;
            self.regs[15] = target & !1;
        } else {
            self.cpsr &= !cpsr::T;
            self.regs[15] = if A::IS_V5 { target & !3 } else { target };
        }
    }

    /// Load `PC` via `LDR PC`, `LDM {..., PC}` (without `^`), or Thumb `POP {..., PC}`.
    ///
    /// Exact ARMv4T vs ARMv5TE difference:
    /// - ARMv5TE (when CP15 `CR1.15` `L4 == 0`): updates `CPSR.T` from bit 0 of `val`!
    /// - ARMv4T (or ARMv5TE with `L4 == 1`): never modifies `CPSR.T`.
    #[inline(always)]
    pub(crate) fn load_pc_interwork(&mut self, val: u32) {
        if A::IS_V5 && !self.cp15.disable_tbit_on_load_pc() {
            self.branch_exchange(val);
        } else {
            self.set_pc_aligned(val);
        }
    }

    /// Read current mode's `SPSR`, or `None` in User/System mode.
    #[inline]
    pub const fn spsr(&self) -> Option<u32> {
        match self.mode().spsr_index() {
            Some(i) => Some(self.spsr[i]),
            None => None,
        }
    }

    /// Write current mode's `SPSR` (ignored in User/System mode).
    #[inline]
    pub fn set_spsr(&mut self, val: u32) {
        if let Some(i) = self.mode().spsr_index() {
            self.spsr[i] = val & self.psr_mask();
        }
    }

    /// Restore `CPSR` from the current mode's `SPSR` (switches register banks if mode changes).
    #[inline]
    pub(crate) fn restore_cpsr_from_spsr(&mut self) {
        if let Some(saved) = self.spsr() {
            self.write_cpsr(saved);
        }
    }

    /// Write `CPSR` (applying architecture mask and swapping banked registers on mode change).
    #[inline]
    pub fn write_cpsr(&mut self, new_cpsr: u32) {
        let masked = new_cpsr & self.psr_mask();
        let old_mode = self.mode();
        self.cpsr = masked;
        let new_mode = self.mode();
        if old_mode != new_mode {
            self.swap_banks(old_mode, new_mode);
        }
    }

    /// Swap banked registers when transitioning from `old_mode` to `new_mode`.
    fn swap_banks(&mut self, old_mode: Mode, new_mode: Mode) {
        // 1. Save outgoing mode's banked registers.
        match old_mode {
            Mode::Fiq => {
                self.bank_fiq.copy_from_slice(&self.regs[8..15]);
            }
            _ => {
                if new_mode == Mode::Fiq {
                    self.bank_usr[0..5].copy_from_slice(&self.regs[8..13]);
                }
                match old_mode {
                    Mode::User | Mode::System => {
                        self.bank_usr[5] = self.regs[13];
                        self.bank_usr[6] = self.regs[14];
                    }
                    Mode::Irq => {
                        self.bank_irq[0] = self.regs[13];
                        self.bank_irq[1] = self.regs[14];
                    }
                    Mode::Supervisor => {
                        self.bank_svc[0] = self.regs[13];
                        self.bank_svc[1] = self.regs[14];
                    }
                    Mode::Abort => {
                        self.bank_abt[0] = self.regs[13];
                        self.bank_abt[1] = self.regs[14];
                    }
                    Mode::Undefined => {
                        self.bank_und[0] = self.regs[13];
                        self.bank_und[1] = self.regs[14];
                    }
                    Mode::Fiq => {}
                }
            }
        }

        // 2. Load incoming mode's banked registers.
        match new_mode {
            Mode::Fiq => {
                self.regs[8..15].copy_from_slice(&self.bank_fiq);
            }
            _ => {
                if old_mode == Mode::Fiq {
                    self.regs[8..13].copy_from_slice(&self.bank_usr[0..5]);
                }
                match new_mode {
                    Mode::User | Mode::System => {
                        self.regs[13] = self.bank_usr[5];
                        self.regs[14] = self.bank_usr[6];
                    }
                    Mode::Irq => {
                        self.regs[13] = self.bank_irq[0];
                        self.regs[14] = self.bank_irq[1];
                    }
                    Mode::Supervisor => {
                        self.regs[13] = self.bank_svc[0];
                        self.regs[14] = self.bank_svc[1];
                    }
                    Mode::Abort => {
                        self.regs[13] = self.bank_abt[0];
                        self.regs[14] = self.bank_abt[1];
                    }
                    Mode::Undefined => {
                        self.regs[13] = self.bank_und[0];
                        self.regs[14] = self.bank_und[1];
                    }
                    Mode::Fiq => {}
                }
            }
        }
    }

    /// True if User-bank register `r` aliases the currently active `regs[r]`.
    #[inline]
    pub(crate) fn user_reg_aliases_active(&self, r: usize) -> bool {
        match r {
            0..=7 | 15 => true,
            8..=12 => self.mode() != Mode::Fiq,
            13 | 14 => matches!(self.mode(), Mode::User | Mode::System),
            _ => false,
        }
    }

    /// Read a User-mode register `r` (`0..16`) regardless of current privilege mode.
    #[inline]
    pub fn read_user_reg(&self, r: usize) -> u32 {
        match r {
            0..=7 | 15 => self.regs[r],
            8..=12 => {
                if self.mode() == Mode::Fiq {
                    self.bank_usr[r - 8]
                } else {
                    self.regs[r]
                }
            }
            13 | 14 => {
                if matches!(self.mode(), Mode::User | Mode::System) {
                    self.regs[r]
                } else {
                    self.bank_usr[r - 8]
                }
            }
            _ => 0,
        }
    }

    /// Write a User-mode register `r` (`0..16`) regardless of current privilege mode.
    #[inline]
    pub fn write_user_reg(&mut self, r: usize, val: u32) {
        match r {
            0..=7 | 15 => self.regs[r] = val,
            8..=12 => {
                if self.mode() == Mode::Fiq {
                    self.bank_usr[r - 8] = val;
                } else {
                    self.regs[r] = val;
                }
            }
            13 | 14 => {
                if matches!(self.mode(), Mode::User | Mode::System) {
                    self.regs[r] = val;
                } else {
                    self.bank_usr[r - 8] = val;
                }
            }
            _ => {}
        }
    }

    /// Enter architectural exception `exc`, saving `LR = PC + lr_offset` and `SPSR = CPSR`.
    ///
    /// Returns extra exception-entry pipeline cycles (`2`).
    pub(crate) fn take_exception<B: BusArm>(
        &mut self,
        bus: &mut B,
        exc: Exception,
        lr_offset: u32,
    ) -> u32 {
        let old_cpsr = self.cpsr;
        let ret_lr = self.regs[15].wrapping_add(lr_offset);
        let new_mode = exc.target_mode();

        let mut next_cpsr = (old_cpsr & !(cpsr::MODE_MASK | cpsr::T)) | new_mode.bits() | cpsr::I;
        if matches!(exc, Exception::Reset | Exception::Fiq) {
            next_cpsr |= cpsr::F;
        }

        self.write_cpsr(next_cpsr);

        if exc != Exception::Reset {
            self.set_spsr(old_cpsr);
            self.regs[14] = ret_lr;
        }
        self.regs[15] = self.exception_base().wrapping_add(exc.vector_offset());
        self.halted = false;

        bus.idle_cycles(2);
        2
    }

    /// Check and service any pending unmasked `FIQ` or `IRQ`.
    ///
    /// Returns `Some(cycles)` if an interrupt was taken, or `None` otherwise.
    #[inline]
    pub(crate) fn check_pending_interrupts<B: BusArm>(&mut self, bus: &mut B) -> Option<u32> {
        if self.fiq_line && (self.cpsr & cpsr::F) == 0 {
            let cyc = self.take_exception(bus, Exception::Fiq, 4) + 1;
            self.cycles = self.cycles.wrapping_add(u64::from(cyc));
            return Some(cyc);
        }
        if self.irq_line && (self.cpsr & cpsr::I) == 0 {
            let cyc = self.take_exception(bus, Exception::Irq, 4) + 1;
            self.cycles = self.cycles.wrapping_add(u64::from(cyc));
            return Some(cyc);
        }
        None
    }

    /// Execute one single instruction (or service a pending interrupt, or 1 idle
    /// cycle while halted) without consulting any block cache.
    pub(crate) fn step_one<B: BusArm>(&mut self, bus: &mut B) -> ExecResult {
        if self.halted {
            if self.irq_line || self.fiq_line {
                self.halted = false;
            } else {
                bus.idle_cycles(1);
                self.cycles = self.cycles.wrapping_add(1);
                return ExecResult::new(1, None);
            }
        }

        if let Some(exc_cyc) = self.check_pending_interrupts(bus) {
            return ExecResult::new(exc_cyc, None);
        }

        let thumb = self.thumb();
        let (op, fetch_cyc) = if thumb {
            let pc = self.regs[15] & !1;
            let (raw, cyc) = bus.fetch16(pc);
            (decode_thumb::<A>(raw), cyc)
        } else {
            let pc = self.regs[15] & !3;
            let (raw, cyc) = bus.fetch32(pc);
            (decode_arm::<A>(raw), cyc)
        };

        execute_op(self, bus, op, fetch_cyc)
    }
}

/// Clean-room ARM CPU core parameterized by architecture (`ArmV4T` or `ArmV5TE`)
/// and static-dispatch [`BlockExecutor`] (defaulting to [`DecodedBlockCache`]).
///
/// `PartialEq`/`Eq` and `serde` SaveState operate strictly on guest state
/// ([`CpuCore`]) — the decoded IR block cache is never serialized and rebuilds
/// transparently after deserialization.
#[derive(Clone, Debug)]
pub struct CpuArm<A: ArmArch, E: BlockExecutor = DecodedBlockCache> {
    core: CpuCore<A>,
    executor: E,
}

impl<A: ArmArch, E: BlockExecutor> PartialEq for CpuArm<A, E> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.core == other.core
    }
}

impl<A: ArmArch, E: BlockExecutor> Eq for CpuArm<A, E> {}

impl<A: ArmArch, E: BlockExecutor> Default for CpuArm<A, E> {
    fn default() -> Self {
        Self::with_executor(E::default())
    }
}

#[cfg(feature = "serde")]
impl<A: ArmArch, E: BlockExecutor> serde::Serialize for CpuArm<A, E> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.core.serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de, A: ArmArch, E: BlockExecutor> serde::Deserialize<'de> for CpuArm<A, E> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let core = CpuCore::<A>::deserialize(deserializer)?;
        Ok(Self {
            core,
            executor: E::default(),
        })
    }
}

impl<A: ArmArch> CpuArm<A, DecodedBlockCache> {
    /// Construct a new ARM CPU in Supervisor reset state with an empty [`DecodedBlockCache`].
    pub fn new() -> Self {
        Self::with_executor(DecodedBlockCache::new())
    }
}

impl<A: ArmArch, E: BlockExecutor> CpuArm<A, E> {
    /// Construct a new ARM CPU in Supervisor reset state with a custom [`BlockExecutor`].
    pub fn with_executor(executor: E) -> Self {
        Self {
            core: CpuCore::new(),
            executor,
        }
    }

    /// Hardware Reset sequence: enters Supervisor mode (`I=1, F=1, T=0`), resets
    /// CP15 (on ARM946E-S), clears halted state, invalidates block cache, and
    /// sets `PC = exception_base() + 0x00`.
    pub fn reset(&mut self) {
        self.core.cp15.reset();
        self.core.halted = false;
        self.core
            .write_cpsr(Mode::Supervisor.bits() | cpsr::I | cpsr::F);
        self.core.regs[15] = self.core.exception_base();
        self.executor.invalidate_all();
    }

    /// Hardware Reset keeping custom CP15 configuration (e.g., NDS high vectors).
    pub fn reset_preserve_cp15(&mut self) {
        self.core.halted = false;
        self.core
            .write_cpsr(Mode::Supervisor.bits() | cpsr::I | cpsr::F);
        self.core.regs[15] = self.core.exception_base();
        self.executor.invalidate_all();
    }

    // ---- Register & Status Accessors ----

    /// Read active register `r` (`0..=15`; `reg(15)` is the current instruction `PC`).
    #[inline]
    pub const fn reg(&self, r: usize) -> u32 {
        self.core.regs[r & 0xF]
    }

    /// Write active register `r` (`0..=15`).
    #[inline]
    pub fn set_reg(&mut self, r: usize, val: u32) {
        self.core.regs[r & 0xF] = val;
    }

    /// Immutable reference to active registers `R0..R15`.
    #[inline]
    pub const fn regs(&self) -> &[u32; 16] {
        &self.core.regs
    }

    /// Current instruction Program Counter (aligned to 2 bytes in Thumb, 4 bytes in ARM).
    #[inline]
    pub const fn pc(&self) -> u32 {
        self.core.regs[15] & if self.core.thumb() { !1 } else { !3 }
    }

    /// Set Program Counter (`R15`).
    #[inline]
    pub fn set_pc(&mut self, val: u32) {
        self.core.regs[15] = val;
    }

    /// Pipelined `R15` value (`pc + 4` in Thumb, `pc + 8` in ARM).
    #[inline]
    pub const fn pc_pipelined(&self) -> u32 {
        self.core.regs[15].wrapping_add(if self.core.thumb() { 4 } else { 8 })
    }

    /// Active Stack Pointer (`R13`).
    #[inline]
    pub const fn sp(&self) -> u32 {
        self.core.regs[13]
    }

    /// Set active Stack Pointer (`R13`).
    #[inline]
    pub fn set_sp(&mut self, val: u32) {
        self.core.regs[13] = val;
    }

    /// Active Link Register (`R14`).
    #[inline]
    pub const fn lr(&self) -> u32 {
        self.core.regs[14]
    }

    /// Set active Link Register (`R14`).
    #[inline]
    pub fn set_lr(&mut self, val: u32) {
        self.core.regs[14] = val;
    }

    /// Read Current Program Status Register (`CPSR`).
    #[inline]
    pub const fn cpsr(&self) -> u32 {
        self.core.cpsr
    }

    /// Write `CPSR` (applying architecture mask and switching banked registers on mode change).
    #[inline]
    pub fn set_cpsr(&mut self, val: u32) {
        self.core.write_cpsr(val);
    }

    /// Read active mode's `SPSR`, or `None` in User/System mode.
    #[inline]
    pub const fn spsr(&self) -> Option<u32> {
        self.core.spsr()
    }

    /// Write active mode's `SPSR` (ignored in User/System mode).
    #[inline]
    pub fn set_spsr(&mut self, val: u32) {
        self.core.set_spsr(val);
    }

    /// Read the `SPSR` for a specific exception [`Mode`], or `None` for User/System.
    #[inline]
    pub const fn spsr_of_mode(&self, mode: Mode) -> Option<u32> {
        match mode.spsr_index() {
            Some(i) => Some(self.core.spsr[i]),
            None => None,
        }
    }

    /// Write the `SPSR` for a specific exception [`Mode`].
    #[inline]
    pub fn set_spsr_of_mode(&mut self, mode: Mode, val: u32) {
        if let Some(i) = mode.spsr_index() {
            self.core.spsr[i] = val & self.core.psr_mask();
        }
    }

    /// Active processor privilege [`Mode`].
    #[inline]
    pub const fn mode(&self) -> Mode {
        self.core.mode()
    }

    /// Switch processor privilege mode (swapping banked registers cleanly).
    #[inline]
    pub fn set_mode(&mut self, mode: Mode) {
        let next = (self.core.cpsr & !cpsr::MODE_MASK) | mode.bits();
        self.core.write_cpsr(next);
    }

    /// True if in 16-bit Thumb state (`CPSR.T == 1`).
    #[inline]
    pub const fn thumb(&self) -> bool {
        self.core.thumb()
    }

    /// Enable or disable 16-bit Thumb state (`CPSR.T`).
    #[inline]
    pub fn set_thumb(&mut self, thumb: bool) {
        if thumb {
            self.core.cpsr |= cpsr::T;
        } else {
            self.core.cpsr &= !cpsr::T;
        }
    }

    /// Read a User-bank register (`R0..R15`) regardless of current privilege mode.
    #[inline]
    pub fn user_reg(&self, r: usize) -> u32 {
        self.core.read_user_reg(r)
    }

    /// Write a User-bank register (`R0..R15`) regardless of current privilege mode.
    #[inline]
    pub fn set_user_reg(&mut self, r: usize, val: u32) {
        self.core.write_user_reg(r, val);
    }

    /// Export FIQ banked `R8..R14` (reflects active registers if currently in FIQ mode).
    pub fn fiq_regs(&self) -> [u32; 7] {
        if self.core.mode() == Mode::Fiq {
            let mut out = [0u32; 7];
            out.copy_from_slice(&self.core.regs[8..15]);
            out
        } else {
            self.core.bank_fiq
        }
    }

    /// Set FIQ banked `R8..R14` (writes active registers directly if currently in FIQ mode).
    pub fn set_fiq_regs(&mut self, vals: [u32; 7]) {
        if self.core.mode() == Mode::Fiq {
            self.core.regs[8..15].copy_from_slice(&vals);
        } else {
            self.core.bank_fiq = vals;
        }
    }

    /// Export banked `(R13, R14)` for a given exception mode (`SVC`, `ABT`, `IRQ`, `UND`).
    pub fn banked_sp_lr(&self, mode: Mode) -> [u32; 2] {
        if self.core.mode() == mode {
            [self.core.regs[13], self.core.regs[14]]
        } else {
            match mode {
                Mode::Supervisor => self.core.bank_svc,
                Mode::Abort => self.core.bank_abt,
                Mode::Irq => self.core.bank_irq,
                Mode::Undefined => self.core.bank_und,
                Mode::Fiq => [self.core.bank_fiq[5], self.core.bank_fiq[6]],
                Mode::User | Mode::System => [self.core.bank_usr[5], self.core.bank_usr[6]],
            }
        }
    }

    /// Set banked `(R13, R14)` for a given mode (`USR`/`SYS`/`FIQ`/`SVC`/`ABT`/`IRQ`/`UND`).
    pub fn set_banked_sp_lr(&mut self, mode: Mode, vals: [u32; 2]) {
        if self.core.mode() == mode
            || (matches!(mode, Mode::User | Mode::System)
                && matches!(self.core.mode(), Mode::User | Mode::System))
        {
            self.core.regs[13] = vals[0];
            self.core.regs[14] = vals[1];
        } else {
            match mode {
                Mode::Supervisor => self.core.bank_svc = vals,
                Mode::Abort => self.core.bank_abt = vals,
                Mode::Irq => self.core.bank_irq = vals,
                Mode::Undefined => self.core.bank_und = vals,
                Mode::Fiq => {
                    self.core.bank_fiq[5] = vals[0];
                    self.core.bank_fiq[6] = vals[1];
                }
                Mode::User | Mode::System => {
                    self.core.bank_usr[5] = vals[0];
                    self.core.bank_usr[6] = vals[1];
                }
            }
        }
    }

    /// Query CPSR flag bit(s).
    #[inline]
    pub const fn get_flag(&self, mask: u32) -> bool {
        (self.core.cpsr & mask) != 0
    }

    /// Query whether CPU is halted in CP15 WFI or HLE Halt state.
    #[inline]
    pub const fn halted(&self) -> bool {
        self.core.halted
    }

    /// Set halted state directly (e.g., from NDS `HALTCNT`).
    #[inline]
    pub fn set_halted(&mut self, halted: bool) {
        self.core.halted = halted;
    }

    /// Drive the level-sensitive external `IRQ` input line (`true` = asserted).
    #[inline]
    pub fn set_irq_line(&mut self, asserted: bool) {
        self.core.irq_line = asserted;
    }

    /// Query external `IRQ` input line state.
    #[inline]
    pub const fn irq_line(&self) -> bool {
        self.core.irq_line
    }

    /// Drive the level-sensitive external `FIQ` input line (`true` = asserted).
    #[inline]
    pub fn set_fiq_line(&mut self, asserted: bool) {
        self.core.fiq_line = asserted;
    }

    /// Query external `FIQ` input line state.
    #[inline]
    pub const fn fiq_line(&self) -> bool {
        self.core.fiq_line
    }

    /// Read embedded CP15 System Control Coprocessor state.
    #[inline]
    pub const fn cp15(&self) -> &Cp15 {
        &self.core.cp15
    }

    /// Mutable reference to embedded CP15 state (call [`CpuArm::invalidate_all`]
    /// if modifying ITCM/cache enable bits outside `MCR`).
    #[inline]
    pub fn cp15_mut(&mut self) -> &mut Cp15 {
        &mut self.core.cp15
    }

    /// Total elapsed CPU cycles.
    #[inline]
    pub const fn cycles(&self) -> u64 {
        self.core.cycles
    }

    /// Set total elapsed CPU cycles.
    #[inline]
    pub fn set_cycles(&mut self, cycles: u64) {
        self.core.cycles = cycles;
    }

    /// Reference to the active [`BlockExecutor`] backend (e.g., for cache hit/miss stats).
    #[inline]
    pub const fn executor(&self) -> &E {
        &self.executor
    }

    /// Mutable reference to the active [`BlockExecutor`] backend.
    #[inline]
    pub fn executor_mut(&mut self) -> &mut E {
        &mut self.executor
    }

    /// Trigger an explicit hardware exception (e.g., `DataAbort`, `PrefetchAbort`, `Reset`).
    pub fn raise_exception<B: BusArm>(&mut self, bus: &mut B, exc: Exception) -> u32 {
        let lr_off = match exc {
            Exception::Reset => 0,
            Exception::Undefined | Exception::Swi => {
                if self.core.thumb() {
                    2
                } else {
                    4
                }
            }
            Exception::PrefetchAbort | Exception::Irq | Exception::Fiq => 4,
            Exception::DataAbort => 8,
        };
        let cyc = self.core.take_exception(bus, exc, lr_off);
        self.core.cycles = self.core.cycles.wrapping_add(u64::from(cyc));
        cyc
    }

    // ---- Execution, Block Cache & Tracing ----

    /// Invalidate cached basic blocks on the 4 KiB page containing `page_addr`
    /// (wired to Fastmem dirty-page write-watch bits or DMA writes).
    #[inline]
    pub fn invalidate_page(&mut self, page_addr: u32) {
        self.executor.invalidate_page(page_addr);
    }

    /// Invalidate the entire decoded basic-block cache (wired to CP15 cache flush).
    #[inline]
    pub fn invalidate_all(&mut self) {
        self.executor.invalidate_all();
    }

    /// Execute one single instruction (or service pending FIQ/IRQ, or 1 halted
    /// idle cycle) via single-step decoding, returning exact elapsed cycles.
    ///
    /// Maintains decoded block-cache coherence by invalidating any 4 KiB page(s)
    /// written by store instructions (and honoring CP15 I-cache invalidations).
    #[inline]
    pub fn step<B: BusArm>(&mut self, bus: &mut B) -> u32 {
        let prev_epoch = self.core.cp15_cache_epoch;
        let res = self.core.step_one(bus);
        if let Some(span) = res.store {
            let p0 = span.first_addr & PAGE_MASK;
            let p1 = span.last_addr & PAGE_MASK;
            self.executor.invalidate_page(p0);
            if p1 != p0 {
                self.executor.invalidate_page(p1);
            }
        }
        if self.core.cp15_cache_epoch != prev_epoch {
            self.executor.invalidate_all();
        }
        res.cycles
    }

    /// Execute pre-decoded basic blocks via [`BlockExecutor`] until at least
    /// `max_cycles` have elapsed or [`BusArm::should_yield`] returns `true`,
    /// returning exact elapsed CPU cycles.
    ///
    /// Bit-exact parity with running [`CpuArm::step`] in a loop for `max_cycles`.
    #[inline]
    pub fn step_block<B: BusArm>(&mut self, bus: &mut B, max_cycles: u32) -> u32 {
        self.executor.execute_block(&mut self.core, bus, max_cycles)
    }

    /// Execute basic blocks using an external [`BlockExecutor`] instance.
    #[inline]
    pub fn step_with_executor<B: BusArm, X: BlockExecutor>(
        &mut self,
        executor: &mut X,
        bus: &mut B,
        max_cycles: u32,
    ) -> u32 {
        executor.execute_block(&mut self.core, bus, max_cycles)
    }

    /// Execute single-step instructions until at least `target_cycles` have elapsed
    /// or [`BusArm::should_yield`] returns `true`.
    pub fn run_cycles<B: BusArm>(&mut self, bus: &mut B, target_cycles: u32) -> u32 {
        let mut elapsed = 0u32;
        while elapsed < target_cycles {
            elapsed = elapsed.saturating_add(self.step(bus));
            if bus.should_yield() {
                break;
            }
        }
        elapsed
    }

    /// Capture a side-effect-free [`CpuArmTrace`] snapshot before executing the current instruction.
    pub fn trace_snapshot<B: BusArm>(&self, bus: &B) -> CpuArmTrace {
        let thumb = self.core.thumb();
        let pc = self.core.regs[15] & if thumb { !1 } else { !3 };
        let opcode = if thumb {
            u32::from(bus.peek16(pc))
        } else {
            bus.peek32(pc)
        };
        CpuArmTrace {
            pc,
            opcode,
            thumb,
            regs: self.core.regs,
            cpsr: self.core.cpsr,
            spsr: self.core.spsr(),
            halted: self.core.halted,
            cycles: self.core.cycles,
        }
    }

    /// Capture a pre-execution trace snapshot, execute one instruction, and return `(cycles, trace)`.
    pub fn step_with_trace<B: BusArm>(&mut self, bus: &mut B) -> (u32, CpuArmTrace) {
        let trace = self.trace_snapshot(bus);
        let cyc = self.step(bus);
        (cyc, trace)
    }

    /// Clone pure guest architectural state (excluding block cache) for SaveStates.
    #[inline]
    pub fn save_state(&self) -> CpuCore<A> {
        self.core.clone()
    }

    /// Restore pure guest architectural state and invalidate the decoded block cache.
    #[inline]
    pub fn load_state(&mut self, state: CpuCore<A>) {
        self.core = state;
        self.executor.invalidate_all();
    }
}
