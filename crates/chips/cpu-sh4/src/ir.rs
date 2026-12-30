// SPDX-License-Identifier: MIT
//! Compact pre-decoded SH-4 micro-operation IR (`DecodedOp`, `OpKind`) and
//! execution result metadata shared by the reference interpreter, Stage 1
//! [`crate::DecodedBlockCache`], and Stage 2A/2B JIT lowerers.

/// Control register selector used by `STC` / `STC.L` / `LDC` / `LDC.L`.
pub mod ctrl_reg {
    pub const SR: u8 = 0;
    pub const GBR: u8 = 1;
    pub const VBR: u8 = 2;
    pub const SSR: u8 = 3;
    pub const SPC: u8 = 4;
    pub const SGR: u8 = 5;
    pub const DBR: u8 = 6;
    /// Banked register `R0_BANK..=R7_BANK` encoded as `8..=15`.
    pub const BANK_BASE: u8 = 8;
}

/// System register selector used by `STS` / `STS.L` / `LDS` / `LDS.L`.
pub mod sys_reg {
    pub const MACH: u8 = 0;
    pub const MACL: u8 = 1;
    pub const PR: u8 = 2;
    pub const FPUL: u8 = 5;
    pub const FPSCR: u8 = 6;
}

/// Cache maintenance operation kind reported to [`crate::BusSh4::on_cache_op`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CacheOp {
    /// `PREF @Rn` (non-Store-Queue prefetch hint).
    Prefetch,
    /// `OCBI @Rn` (Operand Cache Invalidate).
    Ocbi,
    /// `OCBP @Rn` (Operand Cache Purge: write-back + invalidate).
    Ocbp,
    /// `OCBWB @Rn` (Operand Cache Write-Back).
    Ocbwb,
    /// `MOVCA.L R0, @Rn` (Operand Cache Allocate + store).
    Movca,
}

/// Physical address span dirtied by a memory store (for 4 KiB SMC invalidation).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct StoreSpan {
    /// First written physical byte address.
    pub first_paddr: u32,
    /// Last written physical byte address (inclusive).
    pub last_paddr: u32,
}

impl StoreSpan {
    #[inline(always)]
    pub const fn single(paddr: u32, len: u32) -> Self {
        Self {
            first_paddr: paddr,
            last_paddr: paddr.wrapping_add(len.saturating_sub(1)),
        }
    }
}

/// Outcome of executing one SH-4 instruction via [`crate::execute_op`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ExecResult {
    /// Elapsed 200 MHz CPU clock cycles.
    pub cycles: u32,
    /// Physical address span written to external memory (for SMC page invalidation).
    pub store: Option<StoreSpan>,
    /// True if control flow redirected, an exception/reset fired, `SR`/`FPSCR` mode
    /// changed, or the block must terminate early.
    pub broke_block: bool,
    /// True if the bus requested immediate yield.
    pub yielded: bool,
}

impl ExecResult {
    #[inline(always)]
    pub const fn normal(store: Option<StoreSpan>) -> Self {
        Self {
            cycles: 1,
            store,
            broke_block: false,
            yielded: false,
        }
    }

    #[inline(always)]
    pub const fn control(yielded: bool) -> Self {
        Self {
            cycles: 1,
            store: None,
            broke_block: true,
            yielded,
        }
    }

    #[inline(always)]
    pub const fn control_store(store: Option<StoreSpan>) -> Self {
        Self {
            cycles: 1,
            store,
            broke_block: true,
            yielded: false,
        }
    }
}

/// Complete Hitachi SH-4 decoded instruction opcode discriminant.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum OpKind {
    // ---- Data Transfer ----
    MovImm,
    MovReg,
    MovBLoad,
    MovWLoad,
    MovLLoad,
    MovBLoadPost,
    MovWLoadPost,
    MovLLoadPost,
    MovBStore,
    MovWStore,
    MovLStore,
    MovBStorePre,
    MovWStorePre,
    MovLStorePre,
    MovBLoadR0,
    MovWLoadR0,
    MovLLoadR0,
    MovBStoreR0,
    MovWStoreR0,
    MovLStoreR0,
    MovBLoadDisp,
    MovWLoadDisp,
    MovLLoadDisp,
    MovBStoreDisp,
    MovWStoreDisp,
    MovLStoreDisp,
    MovBLoadGbr,
    MovWLoadGbr,
    MovLLoadGbr,
    MovBStoreGbr,
    MovWStoreGbr,
    MovLStoreGbr,
    MovWLoadPc,
    MovLLoadPc,
    Mova,
    Movt,
    SwapB,
    SwapW,
    Xtrct,

    // ---- Integer Arithmetic, Multiply & Divide ----
    Add,
    AddImm,
    Addc,
    Addv,
    Sub,
    Subc,
    Subv,
    Neg,
    Negc,
    Dt,
    MulL,
    MuluW,
    MulsW,
    DmulsL,
    DmuluL,
    MacL,
    MacW,
    Div0U,
    Div0S,
    Div1,
    ExtuB,
    ExtuW,
    ExtsB,
    ExtsW,

    // ---- Comparisons ----
    CmpEq,
    CmpEqImm,
    CmpHs,
    CmpGe,
    CmpHi,
    CmpGt,
    CmpPz,
    CmpPl,
    CmpStr,

    // ---- Logical ----
    And,
    AndImm,
    AndB,
    Or,
    OrImm,
    OrB,
    Xor,
    XorImm,
    XorB,
    Not,
    Tst,
    TstImm,
    TstB,

    // ---- Shifts & Rotates ----
    Shll,
    Shlr,
    Shal,
    Shar,
    Rotl,
    Rotr,
    Rotcl,
    Rotcr,
    Shll2,
    Shlr2,
    Shll8,
    Shlr8,
    Shll16,
    Shlr16,
    Shad,
    Shld,

    // ---- Branches & Flow Control ----
    Bt,
    Bf,
    Bts,
    Bfs,
    Bra,
    Bsr,
    Braf,
    Bsrf,
    Jmp,
    Jsr,
    Rts,
    Rte,
    Trapa,
    Sleep,

    // ---- System, Control, Cache & Sync ----
    Nop,
    Clrt,
    Sett,
    Clrs,
    Sets,
    Clrmac,
    Ldtlb,
    Pref,
    Ocbi,
    Ocbp,
    Ocbwb,
    MovcaL,
    TasB,
    Stc,
    StcL,
    Ldc,
    LdcL,
    Sts,
    StsL,
    Lds,
    LdsL,

    // ---- Dual-Bank FPU & Vector SIMD (`0xFxxx`) ----
    Fadd,
    Fsub,
    Fmul,
    Fdiv,
    Fmac,
    Fsqrt,
    Fabs,
    Fneg,
    FcmpEq,
    FcmpGt,
    FmovReg,
    FmovLoad,
    FmovLoadPost,
    FmovLoadR0,
    FmovStore,
    FmovStorePre,
    FmovStoreR0,
    Fldi0,
    Fldi1,
    Flds,
    Fsts,
    Float,
    Ftrc,
    Fcnvsd,
    Fcnvds,
    Fsca,
    Fsrra,
    Fipr,
    Ftrv,
    Fschg,
    Frchg,

    // ---- Illegal / Reserved ----
    Illegal,
}

/// Compact 8-byte pre-decoded Hitachi SH-4 micro-operation.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct DecodedOp {
    /// Decoded instruction operation kind.
    pub kind: OpKind,
    /// Primary register index `n` (or control/system target selector).
    pub n: u8,
    /// Secondary register index `m` (or control/system source selector).
    pub m: u8,
    /// Immediate or displacement operand (`imm8`, `disp4`, `disp8`, or signed `disp12`).
    pub imm: i16,
    /// Raw 16-bit instruction word (for debugging / illegal-instruction diagnostics).
    pub raw: u16,
}

impl DecodedOp {
    /// Construct an empty `NOP` placeholder for static block cache arrays.
    #[inline(always)]
    pub const fn empty() -> Self {
        Self {
            kind: OpKind::Nop,
            n: 0,
            m: 0,
            imm: 0,
            raw: 0x0009,
        }
    }

    #[inline(always)]
    pub const fn new(kind: OpKind, n: u8, m: u8, imm: i16, raw: u16) -> Self {
        Self {
            kind,
            n,
            m,
            imm,
            raw,
        }
    }

    /// True if this instruction is a **delayed** branch/jump (executes the immediately
    /// following 16-bit instruction in its delay slot when taken).
    #[inline(always)]
    pub const fn is_delayed_branch(self) -> bool {
        matches!(
            self.kind,
            OpKind::Bts
                | OpKind::Bfs
                | OpKind::Bra
                | OpKind::Bsr
                | OpKind::Braf
                | OpKind::Bsrf
                | OpKind::Jmp
                | OpKind::Jsr
                | OpKind::Rts
                | OpKind::Rte
        )
    }

    /// True if this instruction is ANY branch/jump (delayed or non-delayed `BT`/`BF`).
    #[inline(always)]
    pub const fn is_branch(self) -> bool {
        self.is_delayed_branch() || matches!(self.kind, OpKind::Bt | OpKind::Bf)
    }

    /// True if this instruction is architecturally forbidden inside a branch delay slot
    /// (raises `EXPEVT = 0x1A0` Slot Illegal Instruction with `SPC = branch_pc`).
    #[inline(always)]
    pub const fn is_slot_illegal(self) -> bool {
        self.is_branch()
            || matches!(
                self.kind,
                OpKind::Trapa
                    | OpKind::Mova
                    | OpKind::MovWLoadPc
                    | OpKind::MovLLoadPc
                    | OpKind::Illegal
            )
    }

    /// True if this non-branch instruction terminates a straight-line basic block
    /// (because it may trap, sleep, alter translation/privilege/SR, or flush caches).
    #[inline(always)]
    pub const fn is_block_terminator(self) -> bool {
        matches!(
            self.kind,
            OpKind::Bt
                | OpKind::Bf
                | OpKind::Trapa
                | OpKind::Sleep
                | OpKind::Ldtlb
                | OpKind::Illegal
        ) || (matches!(self.kind, OpKind::Ldc | OpKind::LdcL) && self.n == ctrl_reg::SR)
    }

    /// True if this instruction accesses memory (load or store).
    #[inline(always)]
    pub const fn is_mem_op(self) -> bool {
        self.is_load() || self.is_store() || matches!(
            self.kind,
            OpKind::AndB | OpKind::OrB | OpKind::XorB | OpKind::TstB | OpKind::TasB | OpKind::MacL | OpKind::MacW
        )
    }

    /// True if this instruction performs a memory load.
    #[inline(always)]
    pub const fn is_load(self) -> bool {
        matches!(
            self.kind,
            OpKind::MovBLoad
                | OpKind::MovWLoad
                | OpKind::MovLLoad
                | OpKind::MovBLoadPost
                | OpKind::MovWLoadPost
                | OpKind::MovLLoadPost
                | OpKind::MovBLoadR0
                | OpKind::MovWLoadR0
                | OpKind::MovLLoadR0
                | OpKind::MovBLoadDisp
                | OpKind::MovWLoadDisp
                | OpKind::MovLLoadDisp
                | OpKind::MovBLoadGbr
                | OpKind::MovWLoadGbr
                | OpKind::MovLLoadGbr
                | OpKind::MovWLoadPc
                | OpKind::MovLLoadPc
                | OpKind::LdcL
                | OpKind::LdsL
                | OpKind::FmovLoad
                | OpKind::FmovLoadPost
                | OpKind::FmovLoadR0
        )
    }

    /// True if this instruction performs a memory store.
    #[inline(always)]
    pub const fn is_store(self) -> bool {
        matches!(
            self.kind,
            OpKind::MovBStore
                | OpKind::MovWStore
                | OpKind::MovLStore
                | OpKind::MovBStorePre
                | OpKind::MovWStorePre
                | OpKind::MovLStorePre
                | OpKind::MovBStoreR0
                | OpKind::MovWStoreR0
                | OpKind::MovLStoreR0
                | OpKind::MovBStoreDisp
                | OpKind::MovWStoreDisp
                | OpKind::MovLStoreDisp
                | OpKind::MovBStoreGbr
                | OpKind::MovWStoreGbr
                | OpKind::MovLStoreGbr
                | OpKind::MovcaL
                | OpKind::StcL
                | OpKind::StsL
                | OpKind::FmovStore
                | OpKind::FmovStorePre
                | OpKind::FmovStoreR0
        )
    }

    /// True if this instruction is lowerable by Stage 2A/2B JIT (`jit_lower`).
    #[cfg(feature = "jit-wasm")]
    #[inline(always)]
    pub const fn is_jit_supported(self) -> bool {
        crate::jit_lower::is_jit_op_supported(self)
    }

    /// Stub when `jit-wasm` feature is disabled.
    #[cfg(not(feature = "jit-wasm"))]
    #[inline(always)]
    pub const fn is_jit_supported(self) -> bool {
        false
    }
}
