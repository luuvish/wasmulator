// SPDX-License-Identifier: MIT
//! Compact pre-decoded Hitachi SH-2 (SH7604) micro-operation IR (`DecodedOp`,
//! `OpKind`) and execution result metadata shared by [`crate::Sh2Interpreter`],
//! Stage 1 [`crate::DecodedBlockCache`], and Stage 2A/2B JIT lowerers.

/// Control register selector used by SH-2 `STC` / `STC.L` / `LDC` / `LDC.L`.
pub mod ctrl_reg {
    pub const SR: u8 = 0;
    pub const GBR: u8 = 1;
    pub const VBR: u8 = 2;
}

/// System register selector used by SH-2 `STS` / `STS.L` / `LDS` / `LDS.L`.
pub mod sys_reg {
    pub const MACH: u8 = 0;
    pub const MACL: u8 = 1;
    pub const PR: u8 = 2;
}

/// Physical address span dirtied by a memory write or associative purge
/// (for byte-exact 4 KiB page / sub-page SMC invalidation).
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

    /// Merge two optional store spans into one bounding span.
    #[inline(always)]
    pub const fn merge(a: Option<Self>, b: Option<Self>) -> Option<Self> {
        match (a, b) {
            (None, x) | (x, None) => x,
            (Some(x), Some(y)) => Some(Self {
                first_paddr: if x.first_paddr < y.first_paddr {
                    x.first_paddr
                } else {
                    y.first_paddr
                },
                last_paddr: if x.last_paddr > y.last_paddr {
                    x.last_paddr
                } else {
                    y.last_paddr
                },
            }),
        }
    }
}

/// Outcome of executing one SH-2 instruction via [`crate::execute_op`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ExecResult {
    /// Elapsed SH-2 clock cycles for this instruction.
    pub cycles: u32,
    /// Physical address span written to RAM or scratchpad (for SMC invalidation).
    pub store: Option<StoreSpan>,
    /// True if control flow redirected, an exception/interrupt fired, `SR` changed,
    /// or the basic block must terminate early.
    pub broke_block: bool,
    /// True if the bus requested immediate yield.
    pub yielded: bool,
}

impl ExecResult {
    #[inline(always)]
    pub const fn normal(cycles: u32, store: Option<StoreSpan>) -> Self {
        Self {
            cycles,
            store,
            broke_block: false,
            yielded: false,
        }
    }

    #[inline(always)]
    pub const fn control(cycles: u32, yielded: bool) -> Self {
        Self {
            cycles,
            store: None,
            broke_block: true,
            yielded,
        }
    }

    #[inline(always)]
    pub const fn control_store(cycles: u32, store: Option<StoreSpan>) -> Self {
        Self {
            cycles,
            store,
            broke_block: true,
            yielded: false,
        }
    }
}

/// Complete Hitachi SH-2 (SH7604) decoded instruction opcode discriminant.
///
/// Contains strictly the SH-2 16-bit RISC ISA (no SH-3/SH-4 FPU, MMU, or banked
/// register extensions), keeping decoder/executor tables compact and fast.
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

    // ---- System & Control ----
    Nop,
    Clrt,
    Sett,
    Clrmac,
    TasB,
    Stc,
    StcL,
    Ldc,
    LdcL,
    Sts,
    StsL,
    Lds,
    LdsL,

    // ---- Illegal / Reserved ----
    Illegal,
}

/// Compact 8-byte pre-decoded Hitachi SH-2 micro-operation.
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
    /// Raw 16-bit instruction word (for diagnostics / disassembly).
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

    /// Exact SH-2 base cycle count for non-branching instructions (for conditional
    /// branches `BT`/`BF` = 1 not-taken / 3 taken; `BT/S`/`BF/S` = 1 not-taken / 2 taken).
    #[inline(always)]
    pub const fn base_cycles(self) -> u32 {
        match self.kind {
            OpKind::MulL
            | OpKind::MuluW
            | OpKind::MulsW
            | OpKind::DmulsL
            | OpKind::DmuluL
            | OpKind::Bra
            | OpKind::Bsr
            | OpKind::Braf
            | OpKind::Bsrf
            | OpKind::Jmp
            | OpKind::Jsr
            | OpKind::Rts
            | OpKind::StcL
            | OpKind::StsL => 2,
            OpKind::MacL
            | OpKind::MacW
            | OpKind::AndB
            | OpKind::OrB
            | OpKind::XorB
            | OpKind::TstB
            | OpKind::LdcL
            | OpKind::Sleep => 3,
            OpKind::TasB | OpKind::Rte => 4,
            OpKind::Trapa => 8,
            OpKind::Illegal => 5,
            _ => 1,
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
    /// (raises Vector 6 Slot Illegal Instruction with `saved_pc = branch_pc`).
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

    /// True if this non-delayed instruction terminates a straight-line basic block
    /// (because it branches, traps, sleeps, alters `SR.IMASK`, or faults).
    #[inline(always)]
    pub const fn is_block_terminator(self) -> bool {
        matches!(
            self.kind,
            OpKind::Bt | OpKind::Bf | OpKind::Trapa | OpKind::Sleep | OpKind::Illegal
        ) || (matches!(self.kind, OpKind::Ldc | OpKind::LdcL) && self.n == ctrl_reg::SR)
    }

    /// True if this instruction accesses memory (load, store, or RMW).
    #[inline(always)]
    pub const fn is_mem_op(self) -> bool {
        self.is_load()
            || self.is_store()
            || matches!(
                self.kind,
                OpKind::AndB
                    | OpKind::OrB
                    | OpKind::XorB
                    | OpKind::TstB
                    | OpKind::TasB
                    | OpKind::MacL
                    | OpKind::MacW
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
                | OpKind::StcL
                | OpKind::StsL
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
