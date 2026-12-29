// SPDX-License-Identifier: MIT
//! Compact pre-decoded IR micro-op representation shared across single-step
//! interpretation, Stage 1 [`crate::DecodedBlockCache`], and Stage 2
//! [`crate::wasm_jit::WasmJitBackend`].
//!
//! Decoding every MIPS32 / Allegrex / COP1 / COP2 instruction once into a
//! 16-byte [`DecodedOp`] eliminates instruction bitfield extraction from hot
//! execution loops and guarantees bit-exact parity across all three executors.

/// Pre-decoded Allegrex instruction micro-operation kind.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum OpKind {
    // ---- No-op & Reserved ----
    Nop = 0,
    Reserved,

    // ---- Integer ALU Immediate ----
    Addi,
    Addiu,
    Slti,
    Sltiu,
    Andi,
    Ori,
    Xori,
    Lui,

    // ---- Integer ALU Register ----
    Add,
    Addu,
    Sub,
    Subu,
    And,
    Or,
    Xor,
    Nor,
    Slt,
    Sltu,
    Min,
    Max,

    // ---- Shifts & Rotates ----
    Sll,
    Srl,
    Rotr,
    Sra,
    Sllv,
    Srlv,
    Rotrv,
    Srav,

    // ---- Conditional Move & Bit Manipulation ----
    Movz,
    Movn,
    Movf,
    Movt,
    Clz,
    Clo,
    Seb,
    Seh,
    Wsbh,
    Wsbw,
    Bitrev,
    Ext,
    Ins,

    // ---- Multiply / Divide / HI / LO ----
    Mfhi,
    Mthi,
    Mflo,
    Mtlo,
    Mult,
    Multu,
    Div,
    Divu,
    Madd,
    Maddu,
    Msub,
    Msubu,
    Mul,

    // ---- Branches & Jumps ----
    J,
    Jal,
    Jr,
    Jalr,
    Beq,
    Bne,
    Blez,
    Bgtz,
    Bltz,
    Bgez,
    Bltzal,
    Bgezal,
    Beql,
    Bnel,
    Blezl,
    Bgtzl,
    Bltzl,
    Bgezl,
    Bltzall,
    Bgezall,

    // ---- Integer Loads & Stores ----
    Lb,
    Lh,
    Lwl,
    Lw,
    Lbu,
    Lhu,
    Lwr,
    Ll,
    Sb,
    Sh,
    Swl,
    Sw,
    Swr,
    Sc,

    // ---- System / Traps / CP0 ----
    Syscall,
    Break,
    Sync,
    Cache,
    TrapReg,
    TrapImm,
    Mfc0,
    Mtc0,
    Eret,
    Wait,
    Mfic,
    Mtic,
    Rdhwr,

    // ---- COP1 FPU ----
    Lwc1,
    Swc1,
    Mfc1,
    Cfc1,
    Mtc1,
    Ctc1,
    Bc1,
    Cop1FmtS,
    Cop1FmtW,

    // ---- COP2 VFPU ----
    Mfv,
    Mfvc,
    Mtv,
    Mtvc,
    Bv,
    Lvs,
    Svs,
    Lvq,
    Svq,
    Lvlq,
    Lvrq,
    Svlq,
    Svrq,
    Vfpu0,
    Vfpu1,
    Vfpu3,
    Vfpu4,
    Vfpu5,
    Vfpu6,
    Vfpu7,
}

/// Flag bit: instruction terminates a basic block immediately (non-branch).
pub const FLAG_TERMINATOR: u8 = 0x01;
/// Flag bit: instruction is a branch or jump with an architectural delay slot.
pub const FLAG_BRANCH: u8 = 0x02;
/// Flag bit: instruction is a branch-likely (nullifies delay slot when not taken).
pub const FLAG_BRANCH_LIKELY: u8 = 0x04;
/// Flag bit: instruction writes guest memory (requires SMC 4 KiB page check).
pub const FLAG_STORE: u8 = 0x08;
/// Flag bit: instruction is directly compilable by Stage 2 [`crate::wasm_jit::WasmModuleEmitter`].
pub const FLAG_JIT_SUPPORTED: u8 = 0x10;

/// Compact 16-byte pre-decoded MIPS32 / Allegrex / FPU / VFPU micro-operation.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct DecodedOp {
    /// Raw 32-bit instruction word.
    pub raw: u32,
    /// Pre-decoded 32-bit immediate, signed byte branch offset, or 26-bit jump target.
    pub imm: u32,
    /// Micro-operation kind.
    pub kind: OpKind,
    /// First operand register (`rs` / `fs` / `base`).
    pub a: u8,
    /// Second operand register (`rt` / `ft` / `vt` / `cache_op`).
    pub b: u8,
    /// Third operand / destination register (`rd` / `fd` / `sa`).
    pub c: u8,
    /// Sub-operation / shift amount / funct / condition code / CP0 sel.
    pub sub: u8,
    /// Block & JIT classification flags (`FLAG_*`).
    pub flags: u8,
}

impl DecodedOp {
    /// Default NOP slot for initializing fixed block arrays.
    #[inline]
    pub const fn empty() -> Self {
        Self {
            raw: 0,
            imm: 0,
            kind: OpKind::Nop,
            a: 0,
            b: 0,
            c: 0,
            sub: 0,
            flags: FLAG_JIT_SUPPORTED,
        }
    }

    /// True if this instruction is a branch or jump with a delay slot.
    #[inline(always)]
    pub const fn is_branch(self) -> bool {
        (self.flags & FLAG_BRANCH) != 0
    }

    /// True if this instruction is a branch-likely (nullifies delay slot if not taken).
    #[inline(always)]
    pub const fn is_branch_likely(self) -> bool {
        (self.flags & FLAG_BRANCH_LIKELY) != 0
    }

    /// True if this instruction terminates a basic block immediately (e.g., `SYSCALL`, `ERET`).
    #[inline(always)]
    pub const fn is_terminator(self) -> bool {
        (self.flags & FLAG_TERMINATOR) != 0
    }

    /// True if this instruction performs a guest memory store.
    #[inline(always)]
    pub const fn is_store(self) -> bool {
        (self.flags & FLAG_STORE) != 0
    }

    /// True if this instruction is supported by Stage 2 WASM-JIT emission.
    #[inline(always)]
    pub const fn is_jit_supported(self) -> bool {
        (self.flags & FLAG_JIT_SUPPORTED) != 0
    }
}

/// Optional guest memory write address span `(first_addr, last_addr)` emitted
/// by store instructions for O(1) 4 KiB SMC page invalidation.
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

/// Outcome of executing a single [`DecodedOp`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ExecResult {
    /// Elapsed CPU cycles (`1` for normal instructions).
    pub cycles: u32,
    /// Guest memory write span, if the instruction wrote to the bus.
    pub store: Option<StoreSpan>,
    /// True if execution must yield immediately out of the current block/quantum
    /// (e.g., `SyscallAction::Yield`, `SyscallAction::Halt`, `WAIT`, or exception).
    pub yielded: bool,
    /// True if control flow terminated or redirected unexpectedly (exception, `ERET`,
    /// `SYSCALL`, `BREAK`, `CACHE`, or `MTC0`), signaling block executors to stop the block.
    pub broke_block: bool,
}

impl ExecResult {
    #[inline(always)]
    pub const fn normal(store: Option<StoreSpan>) -> Self {
        Self {
            cycles: 1,
            store,
            yielded: false,
            broke_block: false,
        }
    }

    #[inline(always)]
    pub const fn control(yielded: bool) -> Self {
        Self {
            cycles: 1,
            store: None,
            yielded,
            broke_block: true,
        }
    }
}
