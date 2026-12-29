// SPDX-License-Identifier: MIT
//! Compact pre-decoded IR micro-op representation shared by single-step
//! interpretation and [`crate::DecodedBlockCache`].
//!
//! Because both [`crate::CpuArm::step`] and [`crate::CpuArm::step_block`]
//! execute the exact same [`DecodedOp`] through [`execute_op`], single-step
//! and cached-block execution are guaranteed to be bit-exact by construction.

use crate::arm;
use crate::thumb;
use crate::{ArmArch, BusArm, CpuCore};

/// Pre-decoded ARM / Thumb micro-operation kind.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum OpKind {
    // ---- ARM (32-bit) ----
    ArmNop = 0,
    ArmUndef,
    ArmDpImm,
    ArmDpImmShift,
    ArmDpRegShift,
    ArmMul,
    ArmMulLong,
    ArmDspMul,
    ArmDspSat,
    ArmClz,
    ArmBx,
    ArmBlxReg,
    ArmBranch,
    ArmBlxImm,
    ArmSwp,
    ArmSingleImm,
    ArmSingleReg,
    ArmHalfword,
    ArmBlockTransfer,
    ArmMrs,
    ArmMsrReg,
    ArmMsrImm,
    ArmSwi,
    ArmBkpt,
    ArmCpTransfer,

    // ---- Thumb (16-bit) ----
    ThumbUndef,
    ThumbShiftImm,
    ThumbAddSub,
    ThumbImm8,
    ThumbAlu,
    ThumbHiReg,
    ThumbPcRelLoad,
    ThumbLdrStrReg,
    ThumbHalfwordReg,
    ThumbLdrStrImm,
    ThumbHalfwordImm,
    ThumbSpRel,
    ThumbLoadAddr,
    ThumbAddSp,
    ThumbPushPop,
    ThumbLdmStm,
    ThumbBranchCond,
    ThumbSwi,
    ThumbBranch,
    ThumbBlPrefix,
    ThumbBlSuffix,
    ThumbBlxSuffix,
    ThumbBkpt,
}

/// Bit in [`DecodedOp::aux`] marking the end of a basic block (branch, PC write,
/// mode/CPSR change, SWI/BKPT/UND, CP15 transfer).
pub const AUX_ENDS_BLOCK: u8 = 0x80;

/// Bit in [`DecodedOp::aux`] indicating a 16-bit Thumb instruction.
pub const AUX_THUMB: u8 = 0x40;

/// Compact 12-byte pre-decoded ARM or Thumb instruction.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct DecodedOp {
    /// Micro-op category.
    pub kind: OpKind,
    /// 4-bit ARM/Thumb condition code (`0xE` = always for unconditional instructions).
    pub cond: u8,
    /// Destination register (`Rd` / `RdHi`), `0..=15`.
    pub rd: u8,
    /// First source / base register (`Rn` / `RdLo` / `CRn`), `0..=15`.
    pub rn: u8,
    /// Second source / index register (`Rm` / `CRm`), `0..=15`.
    pub rm: u8,
    /// Packed shift/register/sub-op selector (`Rs`, `(shift_type << 5) | imm5`, etc.).
    pub rs_shift: u8,
    /// Packed instruction-specific control flags (`S`, `P/U/B/W/L`, ALU opcode, etc.).
    pub flags: u8,
    /// Block metadata (`AUX_ENDS_BLOCK`, `AUX_THUMB`) and extra sub-flags.
    pub aux: u8,
    /// Pre-decoded 32-bit immediate, signed branch offset, register list, or SWI comment.
    pub imm: u32,
}

impl DecodedOp {
    /// Construct a default zeroed `ArmNop` slot (used to initialize fixed block arrays).
    #[inline]
    pub const fn empty() -> Self {
        Self {
            kind: OpKind::ArmNop,
            cond: 0xE,
            rd: 0,
            rn: 0,
            rm: 0,
            rs_shift: 0,
            flags: 0,
            aux: 0,
            imm: 0,
        }
    }

    /// True if this instruction must terminate a basic block.
    #[inline(always)]
    pub const fn ends_block(self) -> bool {
        (self.aux & AUX_ENDS_BLOCK) != 0
    }

    /// True if this instruction was decoded from 16-bit Thumb state.
    #[inline(always)]
    pub const fn is_thumb(self) -> bool {
        (self.aux & AUX_THUMB) != 0
    }
}

/// Optional memory write address span `(first_addr, last_addr)` emitted by store
/// instructions so [`crate::DecodedBlockCache`] can invalidate affected 4 KiB pages.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct StoreSpan {
    pub first_addr: u32,
    pub last_addr: u32,
}

impl StoreSpan {
    #[inline(always)]
    pub const fn single(addr: u32) -> Self {
        Self {
            first_addr: addr,
            last_addr: addr,
        }
    }

    #[inline(always)]
    pub const fn range(first_addr: u32, last_addr: u32) -> Self {
        Self {
            first_addr,
            last_addr,
        }
    }
}

/// Result of executing one pre-decoded [`DecodedOp`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ExecResult {
    /// Total elapsed CPU cycles for this instruction (including fetch, data, and idle cycles).
    pub cycles: u32,
    /// Memory write span if the instruction wrote to the bus (for SMC page invalidation).
    pub store: Option<StoreSpan>,
}

impl ExecResult {
    #[inline(always)]
    pub const fn new(cycles: u32, store: Option<StoreSpan>) -> Self {
        Self { cycles, store }
    }
}

/// Decode one 32-bit ARM instruction for architecture `A`.
#[inline]
pub fn decode_arm<A: ArmArch>(opcode: u32) -> DecodedOp {
    arm::decode_arm::<A>(opcode)
}

/// Decode one 16-bit Thumb instruction for architecture `A`.
#[inline]
pub fn decode_thumb<A: ArmArch>(opcode: u16) -> DecodedOp {
    thumb::decode_thumb::<A>(opcode)
}

/// Execute one pre-decoded [`DecodedOp`] on `core` against `bus`, accounting for
/// `fetch_cycles` already paid to fetch this instruction.
#[inline]
pub fn execute_op<A: ArmArch, B: BusArm>(
    core: &mut CpuCore<A>,
    bus: &mut B,
    op: DecodedOp,
    fetch_cycles: u32,
) -> ExecResult {
    if op.is_thumb() {
        thumb::exec_thumb_op(core, bus, op, fetch_cycles)
    } else {
        arm::exec_arm_op(core, bus, op, fetch_cycles)
    }
}
