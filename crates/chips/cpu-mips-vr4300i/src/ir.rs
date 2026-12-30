// SPDX-License-Identifier: MIT
//! Compact pre-decoded IR micro-op representation shared across single-step
//! interpretation, Stage 1 [`crate::DecodedBlockCache`], Stage 2A
//! `wasmulator-jit-wasm`, and Stage 2B `wasmulator-jit-native`.

/// Pre-decoded NEC VR4300i (64-bit MIPS III) instruction micro-operation kind.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum OpKind {
    // ---- No-op & Reserved ----
    Nop = 0,
    Reserved,

    // ---- 32-bit Integer ALU Immediate ----
    Addi,
    Addiu,
    Slti,
    Sltiu,
    Andi,
    Ori,
    Xori,
    Lui,

    // ---- 64-bit Integer ALU Immediate ----
    Daddi,
    Daddiu,

    // ---- 32-bit & Logical Integer ALU Register ----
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

    // ---- 64-bit Integer ALU Register ----
    Dadd,
    Daddu,
    Dsub,
    Dsubu,

    // ---- 32-bit Shifts ----
    Sll,
    Srl,
    Sra,
    Sllv,
    Srlv,
    Srav,

    // ---- 64-bit Shifts ----
    Dsll,
    Dsrl,
    Dsra,
    Dsll32,
    Dsrl32,
    Dsra32,
    Dsllv,
    Dsrlv,
    Dsrav,

    // ---- Multiply / Divide / HI / LO (32-bit & 64-bit) ----
    Mfhi,
    Mthi,
    Mflo,
    Mtlo,
    Mult,
    Multu,
    Div,
    Divu,
    Dmult,
    Dmultu,
    Ddiv,
    Ddivu,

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

    // ---- Integer Loads & Stores (32-bit, 64-bit, Unaligned, LL/SC) ----
    Lb,
    Lbu,
    Lh,
    Lhu,
    Lw,
    Lwu,
    Ld,
    Lwl,
    Lwr,
    Ldl,
    Ldr,
    Ll,
    Lld,
    Sb,
    Sh,
    Sw,
    Sd,
    Swl,
    Swr,
    Sdl,
    Sdr,
    Sc,
    Scd,

    // ---- System / Traps / COP0 / TLB / Cache ----
    Syscall,
    Break,
    Sync,
    Cache,
    TrapReg,
    TrapImm,
    Mfc0,
    Dmfc0,
    Mtc0,
    Dmtc0,
    Tlbr,
    Tlbwi,
    Tlbwr,
    Tlbp,
    Eret,

    // ---- COP1 FPU ----
    Lwc1,
    Ldc1,
    Swc1,
    Sdc1,
    Mfc1,
    Dmfc1,
    Cfc1,
    Mtc1,
    Dmtc1,
    Ctc1,
    Bc1,
    Cop1FmtS,
    Cop1FmtD,
    Cop1FmtW,
    Cop1FmtL,

    // ---- COP2 Unusable Stub ----
    Cop2,
}

/// Flag bit: instruction terminates a basic block immediately (non-branch).
pub const FLAG_TERMINATOR: u8 = 0x01;
/// Flag bit: instruction is a branch or jump with an architectural delay slot.
pub const FLAG_BRANCH: u8 = 0x02;
/// Flag bit: instruction is a branch-likely (nullifies delay slot when not taken).
pub const FLAG_BRANCH_LIKELY: u8 = 0x04;
/// Flag bit: instruction writes guest memory (requires 4 KiB SMC page invalidation).
pub const FLAG_STORE: u8 = 0x08;
/// Flag bit: instruction is directly lowerable to `wasmulator-jit-wasm` / `jit-native`.
pub const FLAG_JIT_SUPPORTED: u8 = 0x10;
/// Flag bit: instruction accesses guest memory (load or store).
pub const FLAG_MEM_OP: u8 = 0x20;

/// Compact 16-byte pre-decoded VR4300i MIPS III micro-operation.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct DecodedOp {
    /// Raw 32-bit instruction word.
    pub raw: u32,
    /// Pre-decoded 32-bit immediate (sign- or zero-extended in 32-bit form),
    /// signed byte branch offset, or 26-bit jump target (`instr_index << 2`).
    pub imm: u32,
    /// Micro-operation kind.
    pub kind: OpKind,
    /// First operand register (`rs` / `fs` / `base`).
    pub a: u8,
    /// Second operand register (`rt` / `ft` / `cache_op`).
    pub b: u8,
    /// Third operand / destination register (`rd` / `fd` / `sa`).
    pub c: u8,
    /// Sub-operation / shift amount / funct / trap code / BC1 flags.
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

    /// True if this instruction performs a guest memory load or store.
    #[inline(always)]
    pub const fn is_mem_op(self) -> bool {
        (self.flags & FLAG_MEM_OP) != 0
    }

    /// True if this instruction is supported by Stage 2A/2B JIT lowering.
    #[inline(always)]
    pub const fn is_jit_supported(self) -> bool {
        (self.flags & FLAG_JIT_SUPPORTED) != 0
    }
}

/// Optional guest physical memory write span `(first_paddr, last_paddr)` emitted
/// by store instructions for O(1) 4 KiB SMC physical-page invalidation.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct StoreSpan {
    pub first_paddr: u32,
    pub last_paddr: u32,
}

impl StoreSpan {
    #[inline(always)]
    pub const fn single(paddr: u32) -> Self {
        Self {
            first_paddr: paddr,
            last_paddr: paddr,
        }
    }

    #[inline(always)]
    pub const fn range(first_paddr: u32, last_paddr: u32) -> Self {
        Self {
            first_paddr,
            last_paddr,
        }
    }
}

/// Outcome of executing a single [`DecodedOp`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ExecResult {
    /// Elapsed CPU cycles (`1` for normal instructions).
    pub cycles: u32,
    /// Guest physical memory write span, if the instruction wrote to the bus.
    pub store: Option<StoreSpan>,
    /// True if execution must yield immediately out of the current block/quantum.
    pub yielded: bool,
    /// True if control flow terminated or architectural MMU/COP0 state changed
    /// (exception, `ERET`, `TLBWI`/`TLBWR`, `MTC0`/`DMTC0`, `CACHE`), signaling block
    /// executors to stop the current block.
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
