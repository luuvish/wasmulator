// SPDX-License-Identifier: MIT
//! Complete Hitachi SH-4 16-bit fixed-width instruction decoder, architectural
//! execution engine, on-chip peripheral register bus (`CCN`, `BSC`, `DMAC`,
//! `INTC`, `TMU`, `SCIF`, `CPG/RTC`), Store Queues, and `8 KiB` OC RAM access.

use crate::fpu::FpuExecOutcome;
use crate::ir::{ctrl_reg, sys_reg, CacheOp, DecodedOp, ExecResult, OpKind, StoreSpan};
use crate::mmu::{expevt, AccessType, MmuFault, ResolvedAddr, SH4_PVR_DREAMCAST};
use crate::periph::{DmacChannel, ScifState, TmuChannel};
use crate::{sr_bit, BusSh4, Sh4State};

/// Sign-extend a 12-bit branch displacement (`0..4096`) to `i16`.
#[inline(always)]
const fn sext12(raw: u16) -> i16 {
    let v = (raw & 0x0FFF) as i16;
    if (v & 0x0800) != 0 {
        v | !0x0FFF
    } else {
        v
    }
}

/// Decode one 16-bit Hitachi SH-4 instruction word into a compact [`DecodedOp`].
pub const fn decode_sh4(raw: u16) -> DecodedOp {
    let top = (raw >> 12) & 0xF;
    let n = ((raw >> 8) & 0xF) as u8;
    let m = ((raw >> 4) & 0xF) as u8;
    let low = (raw & 0xF) as u8;
    let imm8 = (raw & 0xFF) as u8;

    match top {
        0x0 => match low {
            0x2 => match m {
                0x0 => DecodedOp::new(OpKind::Stc, n, ctrl_reg::SR, 0, raw),
                0x1 => DecodedOp::new(OpKind::Stc, n, ctrl_reg::GBR, 0, raw),
                0x2 => DecodedOp::new(OpKind::Stc, n, ctrl_reg::VBR, 0, raw),
                0x3 => DecodedOp::new(OpKind::Stc, n, ctrl_reg::SSR, 0, raw),
                0x4 => DecodedOp::new(OpKind::Stc, n, ctrl_reg::SPC, 0, raw),
                0x8..=0xF => {
                    DecodedOp::new(OpKind::Stc, n, ctrl_reg::BANK_BASE + (m & 7), 0, raw)
                }
                _ => DecodedOp::new(OpKind::Illegal, 0, 0, 0, raw),
            },
            0x3 => match m {
                0x0 => DecodedOp::new(OpKind::Bsrf, n, 0, 0, raw),
                0x2 => DecodedOp::new(OpKind::Braf, n, 0, 0, raw),
                0x8 => DecodedOp::new(OpKind::Pref, n, 0, 0, raw),
                0x9 => DecodedOp::new(OpKind::Ocbi, n, 0, 0, raw),
                0xA => DecodedOp::new(OpKind::Ocbp, n, 0, 0, raw),
                0xB => DecodedOp::new(OpKind::Ocbwb, n, 0, 0, raw),
                0xC => DecodedOp::new(OpKind::MovcaL, n, 0, 0, raw),
                _ => DecodedOp::new(OpKind::Illegal, 0, 0, 0, raw),
            },
            0x4 => DecodedOp::new(OpKind::MovBStoreR0, n, m, 0, raw),
            0x5 => DecodedOp::new(OpKind::MovWStoreR0, n, m, 0, raw),
            0x6 => DecodedOp::new(OpKind::MovLStoreR0, n, m, 0, raw),
            0x7 => DecodedOp::new(OpKind::MulL, n, m, 0, raw),
            0x8 => match raw {
                0x0008 => DecodedOp::new(OpKind::Clrt, 0, 0, 0, raw),
                0x0018 => DecodedOp::new(OpKind::Sett, 0, 0, 0, raw),
                0x0028 => DecodedOp::new(OpKind::Clrmac, 0, 0, 0, raw),
                0x0038 => DecodedOp::new(OpKind::Ldtlb, 0, 0, 0, raw),
                0x0048 => DecodedOp::new(OpKind::Clrs, 0, 0, 0, raw),
                0x0058 => DecodedOp::new(OpKind::Sets, 0, 0, 0, raw),
                _ => DecodedOp::new(OpKind::Illegal, 0, 0, 0, raw),
            },
            0x9 => match raw {
                0x0009 => DecodedOp::new(OpKind::Nop, 0, 0, 0, raw),
                0x0019 => DecodedOp::new(OpKind::Div0U, 0, 0, 0, raw),
                _ if m == 0x2 => DecodedOp::new(OpKind::Movt, n, 0, 0, raw),
                _ => DecodedOp::new(OpKind::Illegal, 0, 0, 0, raw),
            },
            0xA => match m {
                0x0 => DecodedOp::new(OpKind::Sts, n, sys_reg::MACH, 0, raw),
                0x1 => DecodedOp::new(OpKind::Sts, n, sys_reg::MACL, 0, raw),
                0x2 => DecodedOp::new(OpKind::Sts, n, sys_reg::PR, 0, raw),
                0x3 => DecodedOp::new(OpKind::Stc, n, ctrl_reg::SGR, 0, raw),
                0x5 => DecodedOp::new(OpKind::Sts, n, sys_reg::FPUL, 0, raw),
                0x6 => DecodedOp::new(OpKind::Sts, n, sys_reg::FPSCR, 0, raw),
                0xF => DecodedOp::new(OpKind::Stc, n, ctrl_reg::DBR, 0, raw),
                _ => DecodedOp::new(OpKind::Illegal, 0, 0, 0, raw),
            },
            0xB => match raw {
                0x000B => DecodedOp::new(OpKind::Rts, 0, 0, 0, raw),
                0x001B => DecodedOp::new(OpKind::Sleep, 0, 0, 0, raw),
                0x002B => DecodedOp::new(OpKind::Rte, 0, 0, 0, raw),
                _ => DecodedOp::new(OpKind::Illegal, 0, 0, 0, raw),
            },
            0xC => DecodedOp::new(OpKind::MovBLoadR0, n, m, 0, raw),
            0xD => DecodedOp::new(OpKind::MovWLoadR0, n, m, 0, raw),
            0xE => DecodedOp::new(OpKind::MovLLoadR0, n, m, 0, raw),
            0xF => DecodedOp::new(OpKind::MacL, n, m, 0, raw),
            _ => DecodedOp::new(OpKind::Illegal, 0, 0, 0, raw),
        },
        0x1 => DecodedOp::new(OpKind::MovLStoreDisp, n, m, low as i16, raw),
        0x2 => match low {
            0x0 => DecodedOp::new(OpKind::MovBStore, n, m, 0, raw),
            0x1 => DecodedOp::new(OpKind::MovWStore, n, m, 0, raw),
            0x2 => DecodedOp::new(OpKind::MovLStore, n, m, 0, raw),
            0x4 => DecodedOp::new(OpKind::MovBStorePre, n, m, 0, raw),
            0x5 => DecodedOp::new(OpKind::MovWStorePre, n, m, 0, raw),
            0x6 => DecodedOp::new(OpKind::MovLStorePre, n, m, 0, raw),
            0x7 => DecodedOp::new(OpKind::Div0S, n, m, 0, raw),
            0x8 => DecodedOp::new(OpKind::Tst, n, m, 0, raw),
            0x9 => DecodedOp::new(OpKind::And, n, m, 0, raw),
            0xA => DecodedOp::new(OpKind::Xor, n, m, 0, raw),
            0xB => DecodedOp::new(OpKind::Or, n, m, 0, raw),
            0xC => DecodedOp::new(OpKind::CmpStr, n, m, 0, raw),
            0xD => DecodedOp::new(OpKind::Xtrct, n, m, 0, raw),
            0xE => DecodedOp::new(OpKind::MuluW, n, m, 0, raw),
            0xF => DecodedOp::new(OpKind::MulsW, n, m, 0, raw),
            _ => DecodedOp::new(OpKind::Illegal, 0, 0, 0, raw),
        },
        0x3 => match low {
            0x0 => DecodedOp::new(OpKind::CmpEq, n, m, 0, raw),
            0x2 => DecodedOp::new(OpKind::CmpHs, n, m, 0, raw),
            0x3 => DecodedOp::new(OpKind::CmpGe, n, m, 0, raw),
            0x4 => DecodedOp::new(OpKind::Div1, n, m, 0, raw),
            0x5 => DecodedOp::new(OpKind::DmuluL, n, m, 0, raw),
            0x6 => DecodedOp::new(OpKind::CmpHi, n, m, 0, raw),
            0x7 => DecodedOp::new(OpKind::CmpGt, n, m, 0, raw),
            0x8 => DecodedOp::new(OpKind::Sub, n, m, 0, raw),
            0xA => DecodedOp::new(OpKind::Subc, n, m, 0, raw),
            0xB => DecodedOp::new(OpKind::Subv, n, m, 0, raw),
            0xC => DecodedOp::new(OpKind::Add, n, m, 0, raw),
            0xD => DecodedOp::new(OpKind::DmulsL, n, m, 0, raw),
            0xE => DecodedOp::new(OpKind::Addc, n, m, 0, raw),
            0xF => DecodedOp::new(OpKind::Addv, n, m, 0, raw),
            _ => DecodedOp::new(OpKind::Illegal, 0, 0, 0, raw),
        },
        0x4 => match low {
            0x0 => match m {
                0x0 => DecodedOp::new(OpKind::Shll, n, 0, 0, raw),
                0x1 => DecodedOp::new(OpKind::Dt, n, 0, 0, raw),
                0x2 => DecodedOp::new(OpKind::Shal, n, 0, 0, raw),
                _ => DecodedOp::new(OpKind::Illegal, 0, 0, 0, raw),
            },
            0x1 => match m {
                0x0 => DecodedOp::new(OpKind::Shlr, n, 0, 0, raw),
                0x1 => DecodedOp::new(OpKind::CmpPz, n, 0, 0, raw),
                0x2 => DecodedOp::new(OpKind::Shar, n, 0, 0, raw),
                _ => DecodedOp::new(OpKind::Illegal, 0, 0, 0, raw),
            },
            0x2 => match m {
                0x0 => DecodedOp::new(OpKind::StsL, n, sys_reg::MACH, 0, raw),
                0x1 => DecodedOp::new(OpKind::StsL, n, sys_reg::MACL, 0, raw),
                0x2 => DecodedOp::new(OpKind::StsL, n, sys_reg::PR, 0, raw),
                0x3 => DecodedOp::new(OpKind::StcL, n, ctrl_reg::SGR, 0, raw),
                0x5 => DecodedOp::new(OpKind::StsL, n, sys_reg::FPUL, 0, raw),
                0x6 => DecodedOp::new(OpKind::StsL, n, sys_reg::FPSCR, 0, raw),
                0xF => DecodedOp::new(OpKind::StcL, n, ctrl_reg::DBR, 0, raw),
                _ => DecodedOp::new(OpKind::Illegal, 0, 0, 0, raw),
            },
            0x3 => match m {
                0x0 => DecodedOp::new(OpKind::StcL, n, ctrl_reg::SR, 0, raw),
                0x1 => DecodedOp::new(OpKind::StcL, n, ctrl_reg::GBR, 0, raw),
                0x2 => DecodedOp::new(OpKind::StcL, n, ctrl_reg::VBR, 0, raw),
                0x3 => DecodedOp::new(OpKind::StcL, n, ctrl_reg::SSR, 0, raw),
                0x4 => DecodedOp::new(OpKind::StcL, n, ctrl_reg::SPC, 0, raw),
                0x8..=0xF => {
                    DecodedOp::new(OpKind::StcL, n, ctrl_reg::BANK_BASE + (m & 7), 0, raw)
                }
                _ => DecodedOp::new(OpKind::Illegal, 0, 0, 0, raw),
            },
            0x4 => match m {
                0x0 => DecodedOp::new(OpKind::Rotl, n, 0, 0, raw),
                0x2 => DecodedOp::new(OpKind::Rotcl, n, 0, 0, raw),
                _ => DecodedOp::new(OpKind::Illegal, 0, 0, 0, raw),
            },
            0x5 => match m {
                0x0 => DecodedOp::new(OpKind::Rotr, n, 0, 0, raw),
                0x1 => DecodedOp::new(OpKind::CmpPl, n, 0, 0, raw),
                0x2 => DecodedOp::new(OpKind::Rotcr, n, 0, 0, raw),
                _ => DecodedOp::new(OpKind::Illegal, 0, 0, 0, raw),
            },
            0x6 => match m {
                0x0 => DecodedOp::new(OpKind::LdsL, sys_reg::MACH, n, 0, raw),
                0x1 => DecodedOp::new(OpKind::LdsL, sys_reg::MACL, n, 0, raw),
                0x2 => DecodedOp::new(OpKind::LdsL, sys_reg::PR, n, 0, raw),
                0x5 => DecodedOp::new(OpKind::LdsL, sys_reg::FPUL, n, 0, raw),
                0x6 => DecodedOp::new(OpKind::LdsL, sys_reg::FPSCR, n, 0, raw),
                0xF => DecodedOp::new(OpKind::LdcL, ctrl_reg::DBR, n, 0, raw),
                _ => DecodedOp::new(OpKind::Illegal, 0, 0, 0, raw),
            },
            0x7 => match m {
                0x0 => DecodedOp::new(OpKind::LdcL, ctrl_reg::SR, n, 0, raw),
                0x1 => DecodedOp::new(OpKind::LdcL, ctrl_reg::GBR, n, 0, raw),
                0x2 => DecodedOp::new(OpKind::LdcL, ctrl_reg::VBR, n, 0, raw),
                0x3 => DecodedOp::new(OpKind::LdcL, ctrl_reg::SSR, n, 0, raw),
                0x4 => DecodedOp::new(OpKind::LdcL, ctrl_reg::SPC, n, 0, raw),
                0x8..=0xF => {
                    DecodedOp::new(OpKind::LdcL, ctrl_reg::BANK_BASE + (m & 7), n, 0, raw)
                }
                _ => DecodedOp::new(OpKind::Illegal, 0, 0, 0, raw),
            },
            0x8 => match m {
                0x0 => DecodedOp::new(OpKind::Shll2, n, 0, 0, raw),
                0x1 => DecodedOp::new(OpKind::Shll8, n, 0, 0, raw),
                0x2 => DecodedOp::new(OpKind::Shll16, n, 0, 0, raw),
                _ => DecodedOp::new(OpKind::Illegal, 0, 0, 0, raw),
            },
            0x9 => match m {
                0x0 => DecodedOp::new(OpKind::Shlr2, n, 0, 0, raw),
                0x1 => DecodedOp::new(OpKind::Shlr8, n, 0, 0, raw),
                0x2 => DecodedOp::new(OpKind::Shlr16, n, 0, 0, raw),
                _ => DecodedOp::new(OpKind::Illegal, 0, 0, 0, raw),
            },
            0xA => match m {
                0x0 => DecodedOp::new(OpKind::Lds, sys_reg::MACH, n, 0, raw),
                0x1 => DecodedOp::new(OpKind::Lds, sys_reg::MACL, n, 0, raw),
                0x2 => DecodedOp::new(OpKind::Lds, sys_reg::PR, n, 0, raw),
                0x5 => DecodedOp::new(OpKind::Lds, sys_reg::FPUL, n, 0, raw),
                0x6 => DecodedOp::new(OpKind::Lds, sys_reg::FPSCR, n, 0, raw),
                0xF => DecodedOp::new(OpKind::Ldc, ctrl_reg::DBR, n, 0, raw),
                _ => DecodedOp::new(OpKind::Illegal, 0, 0, 0, raw),
            },
            0xB => match m {
                0x0 => DecodedOp::new(OpKind::Jsr, n, 0, 0, raw),
                0x1 => DecodedOp::new(OpKind::TasB, n, 0, 0, raw),
                0x2 => DecodedOp::new(OpKind::Jmp, n, 0, 0, raw),
                _ => DecodedOp::new(OpKind::Illegal, 0, 0, 0, raw),
            },
            0xC => DecodedOp::new(OpKind::Shad, n, m, 0, raw),
            0xD => DecodedOp::new(OpKind::Shld, n, m, 0, raw),
            0xE => match m {
                0x0 => DecodedOp::new(OpKind::Ldc, ctrl_reg::SR, n, 0, raw),
                0x1 => DecodedOp::new(OpKind::Ldc, ctrl_reg::GBR, n, 0, raw),
                0x2 => DecodedOp::new(OpKind::Ldc, ctrl_reg::VBR, n, 0, raw),
                0x3 => DecodedOp::new(OpKind::Ldc, ctrl_reg::SSR, n, 0, raw),
                0x4 => DecodedOp::new(OpKind::Ldc, ctrl_reg::SPC, n, 0, raw),
                0x8..=0xF => {
                    DecodedOp::new(OpKind::Ldc, ctrl_reg::BANK_BASE + (m & 7), n, 0, raw)
                }
                _ => DecodedOp::new(OpKind::Illegal, 0, 0, 0, raw),
            },
            0xF => DecodedOp::new(OpKind::MacW, n, m, 0, raw),
            _ => DecodedOp::new(OpKind::Illegal, 0, 0, 0, raw),
        },
        0x5 => DecodedOp::new(OpKind::MovLLoadDisp, n, m, low as i16, raw),
        0x6 => match low {
            0x0 => DecodedOp::new(OpKind::MovBLoad, n, m, 0, raw),
            0x1 => DecodedOp::new(OpKind::MovWLoad, n, m, 0, raw),
            0x2 => DecodedOp::new(OpKind::MovLLoad, n, m, 0, raw),
            0x3 => DecodedOp::new(OpKind::MovReg, n, m, 0, raw),
            0x4 => DecodedOp::new(OpKind::MovBLoadPost, n, m, 0, raw),
            0x5 => DecodedOp::new(OpKind::MovWLoadPost, n, m, 0, raw),
            0x6 => DecodedOp::new(OpKind::MovLLoadPost, n, m, 0, raw),
            0x7 => DecodedOp::new(OpKind::Not, n, m, 0, raw),
            0x8 => DecodedOp::new(OpKind::SwapB, n, m, 0, raw),
            0x9 => DecodedOp::new(OpKind::SwapW, n, m, 0, raw),
            0xA => DecodedOp::new(OpKind::Negc, n, m, 0, raw),
            0xB => DecodedOp::new(OpKind::Neg, n, m, 0, raw),
            0xC => DecodedOp::new(OpKind::ExtuB, n, m, 0, raw),
            0xD => DecodedOp::new(OpKind::ExtuW, n, m, 0, raw),
            0xE => DecodedOp::new(OpKind::ExtsB, n, m, 0, raw),
            0xF => DecodedOp::new(OpKind::ExtsW, n, m, 0, raw),
            _ => DecodedOp::new(OpKind::Illegal, 0, 0, 0, raw),
        },
        0x7 => DecodedOp::new(OpKind::AddImm, n, 0, (imm8 as i8) as i16, raw),
        0x8 => match n {
            0x0 => DecodedOp::new(OpKind::MovBStoreDisp, m, 0, low as i16, raw),
            0x1 => DecodedOp::new(OpKind::MovWStoreDisp, m, 0, low as i16, raw),
            0x4 => DecodedOp::new(OpKind::MovBLoadDisp, 0, m, low as i16, raw),
            0x5 => DecodedOp::new(OpKind::MovWLoadDisp, 0, m, low as i16, raw),
            0x8 => DecodedOp::new(OpKind::CmpEqImm, 0, 0, (imm8 as i8) as i16, raw),
            0x9 => DecodedOp::new(OpKind::Bt, 0, 0, (imm8 as i8) as i16, raw),
            0xB => DecodedOp::new(OpKind::Bf, 0, 0, (imm8 as i8) as i16, raw),
            0xD => DecodedOp::new(OpKind::Bts, 0, 0, (imm8 as i8) as i16, raw),
            0xF => DecodedOp::new(OpKind::Bfs, 0, 0, (imm8 as i8) as i16, raw),
            _ => DecodedOp::new(OpKind::Illegal, 0, 0, 0, raw),
        },
        0x9 => DecodedOp::new(OpKind::MovWLoadPc, n, 0, imm8 as i16, raw),
        0xA => DecodedOp::new(OpKind::Bra, 0, 0, sext12(raw), raw),
        0xB => DecodedOp::new(OpKind::Bsr, 0, 0, sext12(raw), raw),
        0xC => match n {
            0x0 => DecodedOp::new(OpKind::MovBStoreGbr, 0, 0, imm8 as i16, raw),
            0x1 => DecodedOp::new(OpKind::MovWStoreGbr, 0, 0, imm8 as i16, raw),
            0x2 => DecodedOp::new(OpKind::MovLStoreGbr, 0, 0, imm8 as i16, raw),
            0x3 => DecodedOp::new(OpKind::Trapa, 0, 0, imm8 as i16, raw),
            0x4 => DecodedOp::new(OpKind::MovBLoadGbr, 0, 0, imm8 as i16, raw),
            0x5 => DecodedOp::new(OpKind::MovWLoadGbr, 0, 0, imm8 as i16, raw),
            0x6 => DecodedOp::new(OpKind::MovLLoadGbr, 0, 0, imm8 as i16, raw),
            0x7 => DecodedOp::new(OpKind::Mova, 0, 0, imm8 as i16, raw),
            0x8 => DecodedOp::new(OpKind::TstImm, 0, 0, imm8 as i16, raw),
            0x9 => DecodedOp::new(OpKind::AndImm, 0, 0, imm8 as i16, raw),
            0xA => DecodedOp::new(OpKind::XorImm, 0, 0, imm8 as i16, raw),
            0xB => DecodedOp::new(OpKind::OrImm, 0, 0, imm8 as i16, raw),
            0xC => DecodedOp::new(OpKind::TstB, 0, 0, imm8 as i16, raw),
            0xD => DecodedOp::new(OpKind::AndB, 0, 0, imm8 as i16, raw),
            0xE => DecodedOp::new(OpKind::XorB, 0, 0, imm8 as i16, raw),
            0xF => DecodedOp::new(OpKind::OrB, 0, 0, imm8 as i16, raw),
            _ => DecodedOp::new(OpKind::Illegal, 0, 0, 0, raw),
        },
        0xD => DecodedOp::new(OpKind::MovLLoadPc, n, 0, imm8 as i16, raw),
        0xE => DecodedOp::new(OpKind::MovImm, n, 0, (imm8 as i8) as i16, raw),
        0xF => match low {
            0x0 => DecodedOp::new(OpKind::Fadd, n, m, 0, raw),
            0x1 => DecodedOp::new(OpKind::Fsub, n, m, 0, raw),
            0x2 => DecodedOp::new(OpKind::Fmul, n, m, 0, raw),
            0x3 => DecodedOp::new(OpKind::Fdiv, n, m, 0, raw),
            0x4 => DecodedOp::new(OpKind::FcmpEq, n, m, 0, raw),
            0x5 => DecodedOp::new(OpKind::FcmpGt, n, m, 0, raw),
            0x6 => DecodedOp::new(OpKind::FmovLoadR0, n, m, 0, raw),
            0x7 => DecodedOp::new(OpKind::FmovStoreR0, n, m, 0, raw),
            0x8 => DecodedOp::new(OpKind::FmovLoad, n, m, 0, raw),
            0x9 => DecodedOp::new(OpKind::FmovLoadPost, n, m, 0, raw),
            0xA => DecodedOp::new(OpKind::FmovStore, n, m, 0, raw),
            0xB => DecodedOp::new(OpKind::FmovStorePre, n, m, 0, raw),
            0xC => DecodedOp::new(OpKind::FmovReg, n, m, 0, raw),
            0xD => match m {
                0x0 => DecodedOp::new(OpKind::Fsts, n, 0, 0, raw),
                0x1 => DecodedOp::new(OpKind::Flds, n, 0, 0, raw),
                0x2 => DecodedOp::new(OpKind::Float, n, 0, 0, raw),
                0x3 => DecodedOp::new(OpKind::Ftrc, n, 0, 0, raw),
                0x4 => DecodedOp::new(OpKind::Fneg, n, 0, 0, raw),
                0x5 => DecodedOp::new(OpKind::Fabs, n, 0, 0, raw),
                0x6 => DecodedOp::new(OpKind::Fsqrt, n, 0, 0, raw),
                0x7 => DecodedOp::new(OpKind::Fsrra, n, 0, 0, raw),
                0x8 => DecodedOp::new(OpKind::Fldi0, n, 0, 0, raw),
                0x9 => DecodedOp::new(OpKind::Fldi1, n, 0, 0, raw),
                0xA => DecodedOp::new(OpKind::Fcnvsd, n & 0xE, 0, 0, raw),
                0xB => DecodedOp::new(OpKind::Fcnvds, n & 0xE, 0, 0, raw),
                0xE => DecodedOp::new(OpKind::Fipr, (n >> 2) & 3, n & 3, 0, raw),
                0xF => {
                    if (n & 1) == 0 {
                        DecodedOp::new(OpKind::Fsca, n & 0xE, 0, 0, raw)
                    } else if (n & 3) == 1 {
                        DecodedOp::new(OpKind::Ftrv, (n >> 2) & 3, 0, 0, raw)
                    } else if n == 0x3 {
                        DecodedOp::new(OpKind::Fschg, 0, 0, 0, raw)
                    } else if n == 0xB {
                        DecodedOp::new(OpKind::Frchg, 0, 0, 0, raw)
                    } else {
                        DecodedOp::new(OpKind::Illegal, 0, 0, 0, raw)
                    }
                }
                _ => DecodedOp::new(OpKind::Illegal, 0, 0, 0, raw),
            },
            0xE => DecodedOp::new(OpKind::Fmac, n, m, 0, raw),
            _ => DecodedOp::new(OpKind::Illegal, 0, 0, 0, raw),
        },
        _ => DecodedOp::new(OpKind::Illegal, 0, 0, 0, raw),
    }
}

// ============================================================================
// Virtual Memory Read/Write Helpers & On-Chip Peripheral I/O
// ============================================================================

#[inline]
fn finish_insn(state: &mut Sh4State, insn_pc: u32, in_delay_slot: bool) {
    if in_delay_slot {
        state.pc = state.delay_slot_pc;
        state.in_delay_slot = false;
        state.rte_delay_slot = false;
        state.delay_slot_pc = 0;
    } else {
        state.pc = insn_pc.wrapping_add(2);
    }
}

#[inline]
fn raise_mmu_fault(state: &mut Sh4State, fault: MmuFault, insn_pc: u32, in_delay_slot: bool) -> ExecResult {
    state.mmu.record_fault(fault);
    if fault.is_multi_hit {
        state.raise_reset(expevt::TLB_MULTI_HIT);
    } else {
        let saved_pc = if in_delay_slot {
            insn_pc.wrapping_sub(2)
        } else {
            insn_pc
        };
        state.raise_exception(fault.expevt, saved_pc, fault.is_tlb_miss);
    }
    state.advance_cycles(1);
    ExecResult::control(false)
}

#[inline]
fn raise_illegal(state: &mut Sh4State, insn_pc: u32, in_delay_slot: bool) -> ExecResult {
    let (evt, saved_pc) = if in_delay_slot {
        (expevt::SLOT_ILLEGAL_INSN, insn_pc.wrapping_sub(2))
    } else {
        (expevt::ILLEGAL_INSN, insn_pc)
    };
    state.raise_exception(evt, saved_pc, false);
    state.advance_cycles(1);
    ExecResult::control(false)
}

#[inline]
fn raise_fpu_disable(state: &mut Sh4State, insn_pc: u32, in_delay_slot: bool) -> ExecResult {
    let (evt, saved_pc) = if in_delay_slot {
        (expevt::SLOT_FPU_DISABLE, insn_pc.wrapping_sub(2))
    } else {
        (expevt::FPU_DISABLE, insn_pc)
    };
    state.raise_exception(evt, saved_pc, false);
    state.advance_cycles(1);
    ExecResult::control(false)
}

#[inline]
fn raise_fpu_exception(state: &mut Sh4State, insn_pc: u32, in_delay_slot: bool) -> ExecResult {
    let saved_pc = if in_delay_slot {
        insn_pc.wrapping_sub(2)
    } else {
        insn_pc
    };
    state.raise_exception(expevt::FPU_EXCEPTION, saved_pc, false);
    state.advance_cycles(1);
    ExecResult::control(false)
}

#[inline]
fn read_vaddr8<B: BusSh4>(state: &mut Sh4State, bus: &mut B, vaddr: u32) -> Result<u8, MmuFault> {
    let priv_mode = state.is_privileged();
    if priv_mode && !state.mmu.mmu_enabled() && !state.mmu.oc_ram_enabled() && vaddr < 0xE000_0000 {
        let paddr = vaddr & 0x1FFF_FFFF;
        if paddr < 0x1C00_0000 {
            return Ok(bus.read8(paddr));
        }
    }
    match state.mmu.translate(vaddr, AccessType::Read, 0, priv_mode)? {
        ResolvedAddr::External(paddr) => Ok(bus.read8(paddr)),
        ResolvedAddr::OcRam(off) => Ok(state.mmu.oc_ram_read8(off)),
        ResolvedAddr::StoreQueue { queue, offset } => Ok(state.mmu.sq_read8(queue, offset)),
        ResolvedAddr::CacheTlbArray(a) => Ok(state.mmu.read_cache_tlb_array(a) as u8),
        ResolvedAddr::OnChipPeriph(a) => Ok(read_onchip(state, bus, a, 1) as u8),
    }
}

#[inline]
fn read_vaddr16<B: BusSh4>(state: &mut Sh4State, bus: &mut B, vaddr: u32) -> Result<u16, MmuFault> {
    let priv_mode = state.is_privileged();
    if priv_mode
        && !state.mmu.mmu_enabled()
        && !state.mmu.oc_ram_enabled()
        && (vaddr & 1) == 0
        && vaddr < 0xE000_0000
    {
        let paddr = vaddr & 0x1FFF_FFFF;
        if paddr < 0x1C00_0000 {
            return Ok(bus.read16(paddr));
        }
    }
    match state.mmu.translate(vaddr, AccessType::Read, 1, priv_mode)? {
        ResolvedAddr::External(paddr) => Ok(bus.read16(paddr)),
        ResolvedAddr::OcRam(off) => Ok(state.mmu.oc_ram_read16(off)),
        ResolvedAddr::StoreQueue { queue, offset } => Ok(state.mmu.sq_read16(queue, offset)),
        ResolvedAddr::CacheTlbArray(a) => Ok(state.mmu.read_cache_tlb_array(a) as u16),
        ResolvedAddr::OnChipPeriph(a) => Ok(read_onchip(state, bus, a, 2) as u16),
    }
}

#[inline]
fn read_vaddr32<B: BusSh4>(state: &mut Sh4State, bus: &mut B, vaddr: u32) -> Result<u32, MmuFault> {
    let priv_mode = state.is_privileged();
    if priv_mode
        && !state.mmu.mmu_enabled()
        && !state.mmu.oc_ram_enabled()
        && (vaddr & 3) == 0
        && vaddr < 0xE000_0000
    {
        let paddr = vaddr & 0x1FFF_FFFF;
        if paddr < 0x1C00_0000 {
            return Ok(bus.read32(paddr));
        }
    }
    match state.mmu.translate(vaddr, AccessType::Read, 3, priv_mode)? {
        ResolvedAddr::External(paddr) => Ok(bus.read32(paddr)),
        ResolvedAddr::OcRam(off) => Ok(state.mmu.oc_ram_read32(off)),
        ResolvedAddr::StoreQueue { queue, offset } => Ok(state.mmu.sq_read32(queue, offset)),
        ResolvedAddr::CacheTlbArray(a) => Ok(state.mmu.read_cache_tlb_array(a)),
        ResolvedAddr::OnChipPeriph(a) => Ok(read_onchip(state, bus, a, 4)),
    }
}

/// Read an 8-byte aligned quadword (`align_mask = 7`) returning `(word_at_addr, word_at_addr_plus_4)`.
#[inline]
fn read_vaddr64<B: BusSh4>(
    state: &mut Sh4State,
    bus: &mut B,
    vaddr: u32,
) -> Result<(u32, u32), MmuFault> {
    let priv_mode = state.is_privileged();
    if priv_mode
        && !state.mmu.mmu_enabled()
        && !state.mmu.oc_ram_enabled()
        && (vaddr & 7) == 0
        && vaddr < 0xE000_0000
    {
        let paddr = vaddr & 0x1FFF_FFFF;
        if paddr < 0x1C00_0000 {
            let raw = bus.read64(paddr);
            return Ok((raw as u32, (raw >> 32) as u32));
        }
    }
    match state.mmu.translate(vaddr, AccessType::Read, 7, priv_mode)? {
        ResolvedAddr::External(paddr) => {
            let raw = bus.read64(paddr);
            Ok((raw as u32, (raw >> 32) as u32))
        }
        ResolvedAddr::OcRam(off) => Ok((
            state.mmu.oc_ram_read32(off),
            state.mmu.oc_ram_read32(off.wrapping_add(4)),
        )),
        ResolvedAddr::StoreQueue { queue, offset } => Ok((
            state.mmu.sq_read32(queue, offset),
            state.mmu.sq_read32(queue, offset.wrapping_add(4)),
        )),
        ResolvedAddr::CacheTlbArray(a) => Ok((
            state.mmu.read_cache_tlb_array(a),
            state.mmu.read_cache_tlb_array(a.wrapping_add(4)),
        )),
        ResolvedAddr::OnChipPeriph(a) => Ok((
            read_onchip(state, bus, a, 4),
            read_onchip(state, bus, a.wrapping_add(4), 4),
        )),
    }
}

#[inline]
fn write_vaddr8<B: BusSh4>(
    state: &mut Sh4State,
    bus: &mut B,
    vaddr: u32,
    val: u8,
) -> Result<Option<StoreSpan>, MmuFault> {
    let priv_mode = state.is_privileged();
    if priv_mode && !state.mmu.mmu_enabled() && !state.mmu.oc_ram_enabled() && vaddr < 0xE000_0000 {
        let paddr = vaddr & 0x1FFF_FFFF;
        if paddr < 0x1C00_0000 {
            bus.write8(paddr, val);
            return Ok(Some(StoreSpan::single(paddr, 1)));
        }
    }
    match state.mmu.translate(vaddr, AccessType::Write, 0, priv_mode)? {
        ResolvedAddr::External(paddr) => {
            bus.write8(paddr, val);
            Ok(Some(StoreSpan::single(paddr, 1)))
        }
        ResolvedAddr::OcRam(off) => {
            state.mmu.oc_ram_write8(off, val);
            Ok(None)
        }
        ResolvedAddr::StoreQueue { queue, offset } => {
            state.mmu.sq_write8(queue, offset, val);
            Ok(None)
        }
        ResolvedAddr::CacheTlbArray(a) => {
            write_cache_tlb_with_hooks(state, bus, a, u32::from(val));
            Ok(None)
        }
        ResolvedAddr::OnChipPeriph(a) => Ok(write_onchip(state, bus, a, u32::from(val), 1)),
    }
}

#[inline]
fn write_vaddr16<B: BusSh4>(
    state: &mut Sh4State,
    bus: &mut B,
    vaddr: u32,
    val: u16,
) -> Result<Option<StoreSpan>, MmuFault> {
    let priv_mode = state.is_privileged();
    if priv_mode
        && !state.mmu.mmu_enabled()
        && !state.mmu.oc_ram_enabled()
        && (vaddr & 1) == 0
        && vaddr < 0xE000_0000
    {
        let paddr = vaddr & 0x1FFF_FFFF;
        if paddr < 0x1C00_0000 {
            bus.write16(paddr, val);
            return Ok(Some(StoreSpan::single(paddr, 2)));
        }
    }
    match state.mmu.translate(vaddr, AccessType::Write, 1, priv_mode)? {
        ResolvedAddr::External(paddr) => {
            bus.write16(paddr, val);
            Ok(Some(StoreSpan::single(paddr, 2)))
        }
        ResolvedAddr::OcRam(off) => {
            state.mmu.oc_ram_write16(off, val);
            Ok(None)
        }
        ResolvedAddr::StoreQueue { queue, offset } => {
            state.mmu.sq_write16(queue, offset, val);
            Ok(None)
        }
        ResolvedAddr::CacheTlbArray(a) => {
            write_cache_tlb_with_hooks(state, bus, a, u32::from(val));
            Ok(None)
        }
        ResolvedAddr::OnChipPeriph(a) => Ok(write_onchip(state, bus, a, u32::from(val), 2)),
    }
}

#[inline]
fn write_vaddr32<B: BusSh4>(
    state: &mut Sh4State,
    bus: &mut B,
    vaddr: u32,
    val: u32,
) -> Result<Option<StoreSpan>, MmuFault> {
    let priv_mode = state.is_privileged();
    if priv_mode
        && !state.mmu.mmu_enabled()
        && !state.mmu.oc_ram_enabled()
        && (vaddr & 3) == 0
        && vaddr < 0xE000_0000
    {
        let paddr = vaddr & 0x1FFF_FFFF;
        if paddr < 0x1C00_0000 {
            bus.write32(paddr, val);
            return Ok(Some(StoreSpan::single(paddr, 4)));
        }
    }
    match state.mmu.translate(vaddr, AccessType::Write, 3, priv_mode)? {
        ResolvedAddr::External(paddr) => {
            bus.write32(paddr, val);
            Ok(Some(StoreSpan::single(paddr, 4)))
        }
        ResolvedAddr::OcRam(off) => {
            state.mmu.oc_ram_write32(off, val);
            Ok(None)
        }
        ResolvedAddr::StoreQueue { queue, offset } => {
            state.mmu.sq_write32(queue, offset, val);
            Ok(None)
        }
        ResolvedAddr::CacheTlbArray(a) => {
            write_cache_tlb_with_hooks(state, bus, a, val);
            Ok(None)
        }
        ResolvedAddr::OnChipPeriph(a) => Ok(write_onchip(state, bus, a, val, 4)),
    }
}

/// Write an 8-byte aligned quadword (`align_mask = 7`) placing `w0` at `vaddr + 0`
/// and `w1` at `vaddr + 4`.
#[inline]
fn write_vaddr64<B: BusSh4>(
    state: &mut Sh4State,
    bus: &mut B,
    vaddr: u32,
    w0: u32,
    w1: u32,
) -> Result<Option<StoreSpan>, MmuFault> {
    let priv_mode = state.is_privileged();
    if priv_mode
        && !state.mmu.mmu_enabled()
        && !state.mmu.oc_ram_enabled()
        && (vaddr & 7) == 0
        && vaddr < 0xE000_0000
    {
        let paddr = vaddr & 0x1FFF_FFFF;
        if paddr < 0x1C00_0000 {
            bus.write64(paddr, u64::from(w0) | (u64::from(w1) << 32));
            return Ok(Some(StoreSpan::single(paddr, 8)));
        }
    }
    match state.mmu.translate(vaddr, AccessType::Write, 7, priv_mode)? {
        ResolvedAddr::External(paddr) => {
            bus.write64(paddr, u64::from(w0) | (u64::from(w1) << 32));
            Ok(Some(StoreSpan::single(paddr, 8)))
        }
        ResolvedAddr::OcRam(off) => {
            state.mmu.oc_ram_write32(off, w0);
            state.mmu.oc_ram_write32(off.wrapping_add(4), w1);
            Ok(None)
        }
        ResolvedAddr::StoreQueue { queue, offset } => {
            state.mmu.sq_write32(queue, offset, w0);
            state.mmu.sq_write32(queue, offset.wrapping_add(4), w1);
            Ok(None)
        }
        ResolvedAddr::CacheTlbArray(a) => {
            write_cache_tlb_with_hooks(state, bus, a, w0);
            write_cache_tlb_with_hooks(state, bus, a.wrapping_add(4), w1);
            Ok(None)
        }
        ResolvedAddr::OnChipPeriph(a) => {
            let s0 = write_onchip(state, bus, a, w0, 4);
            let s1 = write_onchip(state, bus, a.wrapping_add(4), w1, 4);
            Ok(merge_spans(s0, s1))
        }
    }
}

#[inline]
fn write_cache_tlb_with_hooks<B: BusSh4>(state: &mut Sh4State, bus: &mut B, vaddr: u32, val: u32) {
    let (icache_dirty, tlb_dirty) = state.mmu.write_cache_tlb_array(vaddr, val);
    if icache_dirty {
        state.icache_epoch = state.icache_epoch.wrapping_add(1);
    }
    if tlb_dirty {
        bus.on_tlb_change(state.mmu.tlb_epoch);
    }
}

/// Read an SH-4 on-chip peripheral register at P4 address `addr` (`0xFC00_0000..=0xFFFF_FFFF`).
pub fn read_onchip<B: BusSh4>(state: &mut Sh4State, bus: &mut B, addr: u32, _width: u8) -> u32 {
    match addr {
        // ---- CCN (0xFF00_0000..=0xFF00_003F) ----
        0xFF00_0000 => state.mmu.pteh,
        0xFF00_0004 => state.mmu.ptel,
        0xFF00_0008 => state.mmu.ttb,
        0xFF00_000C => state.mmu.tea,
        0xFF00_0010 => state.mmu.mmucr,
        0xFF00_0014 => u32::from(state.mmu.basra),
        0xFF00_0018 => u32::from(state.mmu.basrb),
        0xFF00_001C => state.mmu.ccr,
        0xFF00_0020 => state.mmu.tra,
        0xFF00_0024 => state.mmu.expevt,
        0xFF00_0028 => state.mmu.intevt,
        0xFF00_0030 => SH4_PVR_DREAMCAST,
        0xFF00_0034 => state.mmu.ptea,
        0xFF00_0038 => state.mmu.qacr[0],
        0xFF00_003C => state.mmu.qacr[1],

        // ---- BSC (0xFF80_0000..=0xFF80_004B) ----
        0xFF80_0000 => state.periph.bsc.bcr1,
        0xFF80_0004 => u32::from(state.periph.bsc.bcr2),
        0xFF80_0008 => state.periph.bsc.wcr1,
        0xFF80_000C => state.periph.bsc.wcr2,
        0xFF80_0010 => state.periph.bsc.wcr3,
        0xFF80_0014 => state.periph.bsc.mcr,
        0xFF80_0018 => u32::from(state.periph.bsc.pcr),
        0xFF80_001C => u32::from(state.periph.bsc.rtcsr),
        0xFF80_0020 => u32::from(state.periph.bsc.rtcnt),
        0xFF80_0024 => u32::from(state.periph.bsc.rtcor),
        0xFF80_0028 => u32::from(state.periph.bsc.rfcr),
        0xFF80_002C => state.periph.bsc.pctra,
        0xFF80_0030 => u32::from(bus.read_pdtra().unwrap_or(state.periph.bsc.pdtra)),
        0xFF80_0040 => state.periph.bsc.pctrb,
        0xFF80_0044 => u32::from(state.periph.bsc.pdtrb),
        0xFF80_0048 => u32::from(state.periph.bsc.gpioic),

        // ---- DMAC (0xFFA0_0000..=0xFFA0_0043) ----
        0xFFA0_0000..=0xFFA0_003F => {
            let ch = ((addr >> 4) & 3) as usize;
            match addr & 0xF {
                0x0 => state.periph.dmac.channels[ch].sar,
                0x4 => state.periph.dmac.channels[ch].dar,
                0x8 => state.periph.dmac.channels[ch].dmatcr,
                0xC => state.periph.dmac.channels[ch].chcr,
                _ => 0,
            }
        }
        0xFFA0_0040 => state.periph.dmac.dmaor,

        // ---- CPG / RTC (0xFFC0_0000..=0xFFC8_003F) ----
        0xFFC0_0000 => u32::from(state.periph.cpg_rtc.frqcr),
        0xFFC0_0004 => u32::from(state.periph.cpg_rtc.stbcr),
        0xFFC0_0008 => u32::from(state.periph.cpg_rtc.wtcnt),
        0xFFC0_000C => u32::from(state.periph.cpg_rtc.wtcsr),
        0xFFC0_0010 => u32::from(state.periph.cpg_rtc.stbcr2),
        0xFFC8_0000 => u32::from(state.periph.cpg_rtc.r64cnt),
        0xFFC8_0038 => u32::from(state.periph.cpg_rtc.rcr1),
        0xFFC8_003C => u32::from(state.periph.cpg_rtc.rcr2),

        // ---- INTC (0xFFD0_0000..=0xFFD0_0013) ----
        0xFFD0_0000 => u32::from(state.periph.intc.icr),
        0xFFD0_0004 => u32::from(state.periph.intc.ipra),
        0xFFD0_0008 => u32::from(state.periph.intc.iprb),
        0xFFD0_000C => u32::from(state.periph.intc.iprc),
        0xFFD0_0010 => u32::from(state.periph.intc.iprd),

        // ---- TMU (0xFFD8_0000..=0xFFD8_002F) ----
        0xFFD8_0000 => u32::from(state.periph.tmu.tocr),
        0xFFD8_0004 => u32::from(state.periph.tmu.tstr),
        0xFFD8_0008 => state.periph.tmu.channels[0].tcor,
        0xFFD8_000C => state.periph.tmu.channels[0].tcnt,
        0xFFD8_0010 => u32::from(state.periph.tmu.channels[0].tcr),
        0xFFD8_0014 => state.periph.tmu.channels[1].tcor,
        0xFFD8_0018 => state.periph.tmu.channels[1].tcnt,
        0xFFD8_001C => u32::from(state.periph.tmu.channels[1].tcr),
        0xFFD8_0020 => state.periph.tmu.channels[2].tcor,
        0xFFD8_0024 => state.periph.tmu.channels[2].tcnt,
        0xFFD8_0028 => u32::from(state.periph.tmu.channels[2].tcr),
        0xFFD8_002C => state.periph.tmu.tcpr2,

        // ---- SCIF (0xFFE8_0000..=0xFFE8_0027) ----
        0xFFE8_0000 => u32::from(state.periph.scif.scsmr2),
        0xFFE8_0004 => u32::from(state.periph.scif.scbrr2),
        0xFFE8_0008 => u32::from(state.periph.scif.scscr2),
        0xFFE8_0010 => u32::from(state.periph.scif.scfsr2),
        0xFFE8_0014 => u32::from(state.periph.scif.pop_rx()),
        0xFFE8_0018 => u32::from(state.periph.scif.scfcr2),
        0xFFE8_001C => u32::from(state.periph.scif.rx_len),
        0xFFE8_0020 => u32::from(state.periph.scif.scsptr2),
        0xFFE8_0024 => u32::from(state.periph.scif.sclsr2),

        _ => 0,
    }
}

/// Write an SH-4 on-chip peripheral register at P4 address `addr`.
///
/// Returns an optional [`StoreSpan`] if a DMAC auto-request transfer wrote to external RAM.
pub fn write_onchip<B: BusSh4>(
    state: &mut Sh4State,
    bus: &mut B,
    addr: u32,
    val: u32,
    _width: u8,
) -> Option<StoreSpan> {
    match addr {
        // ---- CCN (0xFF00_0000..=0xFF00_003F) ----
        0xFF00_0000 => {
            let prev = state.mmu.tlb_epoch;
            state.mmu.write_pteh(val);
            if state.mmu.tlb_epoch != prev {
                bus.on_tlb_change(state.mmu.tlb_epoch);
            }
        }
        0xFF00_0004 => state.mmu.ptel = val & 0x1FFF_FDFF,
        0xFF00_0008 => state.mmu.ttb = val,
        0xFF00_000C => state.mmu.tea = val,
        0xFF00_0010 => {
            let prev = state.mmu.tlb_epoch;
            state.mmu.write_mmucr(val);
            if state.mmu.tlb_epoch != prev {
                bus.on_tlb_change(state.mmu.tlb_epoch);
            }
        }
        0xFF00_0014 => state.mmu.basra = val as u8,
        0xFF00_0018 => state.mmu.basrb = val as u8,
        0xFF00_001C => {
            if state.mmu.write_ccr(val) {
                state.icache_epoch = state.icache_epoch.wrapping_add(1);
            }
        }
        0xFF00_0020 => state.mmu.tra = val & 0x03FC,
        0xFF00_0024 => state.mmu.expevt = val & 0x0FFF,
        0xFF00_0028 => state.mmu.intevt = val & 0x0FFF,
        0xFF00_0034 => state.mmu.ptea = val & 0x0F,
        0xFF00_0038 => state.mmu.write_qacr(0, val),
        0xFF00_003C => state.mmu.write_qacr(1, val),

        // ---- BSC (0xFF80_0000..=0xFF80_004B) ----
        0xFF80_0000 => state.periph.bsc.bcr1 = val,
        0xFF80_0004 => state.periph.bsc.bcr2 = val as u16,
        0xFF80_0008 => state.periph.bsc.wcr1 = val,
        0xFF80_000C => state.periph.bsc.wcr2 = val,
        0xFF80_0010 => state.periph.bsc.wcr3 = val,
        0xFF80_0014 => state.periph.bsc.mcr = val,
        0xFF80_0018 => state.periph.bsc.pcr = val as u16,
        0xFF80_001C => state.periph.bsc.rtcsr = (val & 0xFF) as u16,
        0xFF80_0020 => state.periph.bsc.rtcnt = (val & 0xFF) as u16,
        0xFF80_0024 => state.periph.bsc.rtcor = (val & 0xFF) as u16,
        0xFF80_0028 => state.periph.bsc.rfcr = (val & 0x3FF) as u16,
        0xFF80_002C => state.periph.bsc.pctra = val,
        0xFF80_0030 => state.periph.bsc.pdtra = val as u16,
        0xFF80_0040 => state.periph.bsc.pctrb = val,
        0xFF80_0044 => state.periph.bsc.pdtrb = val as u16,
        0xFF80_0048 => state.periph.bsc.gpioic = val as u16,

        // ---- DMAC (0xFFA0_0000..=0xFFA0_0043) ----
        0xFFA0_0000..=0xFFA0_003F => {
            let ch = ((addr >> 4) & 3) as usize;
            match addr & 0xF {
                0x0 => state.periph.dmac.channels[ch].sar = val,
                0x4 => state.periph.dmac.channels[ch].dar = val,
                0x8 => state.periph.dmac.channels[ch].dmatcr = val & 0x00FF_FFFF,
                0xC => {
                    state.periph.dmac.channels[ch].chcr = val;
                    return run_dmac_if_armed(state, bus, Some(ch));
                }
                _ => {}
            }
        }
        0xFFA0_0040 => {
            state.periph.dmac.dmaor = val & 0xFFFF;
            return run_dmac_if_armed(state, bus, None);
        }

        // ---- CPG / RTC (0xFFC0_0000..=0xFFC8_003F) ----
        0xFFC0_0000 => state.periph.cpg_rtc.frqcr = val as u16,
        0xFFC0_0004 => state.periph.cpg_rtc.stbcr = val as u8,
        0xFFC0_0008 => state.periph.cpg_rtc.wtcnt = val as u8,
        0xFFC0_000C => state.periph.cpg_rtc.wtcsr = val as u8,
        0xFFC0_0010 => state.periph.cpg_rtc.stbcr2 = val as u8,
        0xFFC8_0038 => state.periph.cpg_rtc.rcr1 = val as u8,
        0xFFC8_003C => state.periph.cpg_rtc.rcr2 = val as u8,

        // ---- INTC (0xFFD0_0000..=0xFFD0_0013) ----
        0xFFD0_0000 => state.periph.intc.icr = val as u16,
        0xFFD0_0004 => state.periph.intc.ipra = val as u16,
        0xFFD0_0008 => state.periph.intc.iprb = val as u16,
        0xFFD0_000C => state.periph.intc.iprc = val as u16,
        0xFFD0_0010 => state.periph.intc.iprd = val as u16,

        // ---- TMU (0xFFD8_0000..=0xFFD8_002F) ----
        0xFFD8_0000 => state.periph.tmu.tocr = (val & 1) as u8,
        0xFFD8_0004 => state.periph.tmu.tstr = (val & 7) as u8,
        0xFFD8_0008 => state.periph.tmu.channels[0].tcor = val,
        0xFFD8_000C => {
            state.periph.tmu.channels[0].tcnt = val;
            state.periph.tmu.channels[0].sub_cycles = 0;
        }
        0xFFD8_0010 => write_tcr(&mut state.periph.tmu.channels[0], val as u16),
        0xFFD8_0014 => state.periph.tmu.channels[1].tcor = val,
        0xFFD8_0018 => {
            state.periph.tmu.channels[1].tcnt = val;
            state.periph.tmu.channels[1].sub_cycles = 0;
        }
        0xFFD8_001C => write_tcr(&mut state.periph.tmu.channels[1], val as u16),
        0xFFD8_0020 => state.periph.tmu.channels[2].tcor = val,
        0xFFD8_0024 => {
            state.periph.tmu.channels[2].tcnt = val;
            state.periph.tmu.channels[2].sub_cycles = 0;
        }
        0xFFD8_0028 => write_tcr(&mut state.periph.tmu.channels[2], val as u16),
        0xFFD8_002C => state.periph.tmu.tcpr2 = val,

        // ---- SCIF (0xFFE8_0000..=0xFFE8_0027) ----
        0xFFE8_0000 => state.periph.scif.scsmr2 = val as u16,
        0xFFE8_0004 => state.periph.scif.scbrr2 = val as u8,
        0xFFE8_0008 => state.periph.scif.scscr2 = val as u16,
        0xFFE8_000C => {
            let b = val as u8;
            state.periph.scif.tx_bytes = state.periph.scif.tx_bytes.wrapping_add(1);
            bus.on_scif_tx(b);
            state.periph.scif.scfsr2 |= ScifState::SCFSR_TDFE | ScifState::SCFSR_TEND;
        }
        0xFFE8_0010 => {
            // Clearing status bits by writing 0; keep TX empty/end asserted since TX drains immediately.
            let cleared = state.periph.scif.scfsr2 & (val as u16);
            state.periph.scif.scfsr2 = cleared | ScifState::SCFSR_TDFE | ScifState::SCFSR_TEND;
        }
        0xFFE8_0018 => {
            let fcr = val as u16;
            state.periph.scif.scfcr2 = fcr;
            if (fcr & (1 << 1)) != 0 {
                // RFRST: clear RX FIFO.
                state.periph.scif.rx_head = 0;
                state.periph.scif.rx_len = 0;
                state.periph.scif.scfsr2 &= !ScifState::SCFSR_RDF;
            }
        }
        0xFFE8_0020 => state.periph.scif.scsptr2 = val as u16,
        0xFFE8_0024 => state.periph.scif.sclsr2 &= val as u16,

        _ => {}
    }
    None
}

#[inline]
fn write_tcr(ch: &mut TmuChannel, val: u16) {
    // Bit 8 (`UNF`) can only be cleared by writing `0`, never set by software.
    let kept_unf = ch.tcr & val & TmuChannel::TCR_UNF;
    ch.tcr = (val & !TmuChannel::TCR_UNF) | kept_unf;
}

/// Execute armed DMAC channel(s) when `DMAOR.DME == 1 && CHCR.DE == 1 && CHCR.TE == 0`.
fn run_dmac_if_armed<B: BusSh4>(
    state: &mut Sh4State,
    bus: &mut B,
    only_ch: Option<usize>,
) -> Option<StoreSpan> {
    if !state.periph.dmac.master_enabled() {
        return None;
    }
    let mut dirty_min = u32::MAX;
    let mut dirty_max = 0u32;
    let mut any_write = false;

    let start = only_ch.unwrap_or(0);
    let end = only_ch.map_or(4, |c| c + 1);

    for ch_idx in start..end {
        let ch = state.periph.dmac.channels[ch_idx];
        if !ch.is_armed() {
            continue;
        }
        let unit = ch.unit_bytes();
        let raw_count = ch.dmatcr & 0x00FF_FFFF;
        let count = if raw_count == 0 { 0x0100_0000u32 } else { raw_count };
        let total_bytes = count.saturating_mul(unit);

        if !ch.is_auto_request() {
            // External DREQ (e.g., Dreamcast PVR2 TA DMA ch 2).
            if bus.on_dmac_transfer(ch_idx as u8, ch.sar, ch.dar, total_bytes) {
                let c = &mut state.periph.dmac.channels[ch_idx];
                match c.src_mode() {
                    1 => c.sar = c.sar.wrapping_add(total_bytes),
                    2 => c.sar = c.sar.wrapping_sub(total_bytes),
                    _ => {}
                }
                match c.dst_mode() {
                    1 => c.dar = c.dar.wrapping_add(total_bytes),
                    2 => c.dar = c.dar.wrapping_sub(total_bytes),
                    _ => {}
                }
                c.dmatcr = 0;
                c.chcr |= DmacChannel::CHCR_TE;
            }
            continue;
        }

        // Auto-request memory-to-memory DMA transfer.
        let mut sar = ch.sar;
        let mut dar = ch.dar;
        let sm = ch.src_mode();
        let dm = ch.dst_mode();
        // Guard against pathological 16M-word accidental transfers; still executes normal blocks completely.
        let steps = count.min(0x0040_0000);
        for _ in 0..steps {
            let s_paddr = sar & 0x1FFF_FFFF;
            let d_paddr = dar & 0x1FFF_FFFF;
            match unit {
                1 => {
                    let v = bus.read8(s_paddr);
                    bus.write8(d_paddr, v);
                }
                2 => {
                    let v = bus.read16(s_paddr & !1);
                    bus.write16(d_paddr & !1, v);
                }
                4 => {
                    let v = bus.read32(s_paddr & !3);
                    bus.write32(d_paddr & !3, v);
                }
                8 => {
                    let v = bus.read64(s_paddr & !3);
                    bus.write64(d_paddr & !3, v);
                }
                32 => {
                    let mut buf = [0u8; 32];
                    let sb = s_paddr & !3;
                    for w in 0..8 {
                        let word = bus.read32(sb.wrapping_add((w * 4) as u32));
                        buf[w * 4..w * 4 + 4].copy_from_slice(&word.to_le_bytes());
                    }
                    bus.write_store_queue(d_paddr & !0x1F, &buf);
                }
                _ => {}
            }
            let d_start = d_paddr;
            let d_end = d_paddr.wrapping_add(unit.saturating_sub(1));
            dirty_min = dirty_min.min(d_start);
            dirty_max = dirty_max.max(d_end);
            any_write = true;

            match sm {
                1 => sar = sar.wrapping_add(unit),
                2 => sar = sar.wrapping_sub(unit),
                _ => {}
            }
            match dm {
                1 => dar = dar.wrapping_add(unit),
                2 => dar = dar.wrapping_sub(unit),
                _ => {}
            }
        }

        let c = &mut state.periph.dmac.channels[ch_idx];
        c.sar = sar;
        c.dar = dar;
        c.dmatcr = count.saturating_sub(steps);
        if c.dmatcr == 0 {
            c.chcr |= DmacChannel::CHCR_TE;
        }
    }

    if any_write {
        Some(StoreSpan {
            first_paddr: dirty_min,
            last_paddr: dirty_max,
        })
    } else {
        None
    }
}

/// Helper: execute one 32-bit or 64-bit `FMOV` memory load according to `FPSCR.SZ`.
///
/// On Little-Endian SH-4 with `SZ == 1`, `vaddr` must be 8-byte aligned; `vaddr + 0`
/// loads into even `FR[n & 0xE]` / `XF[n & 0xE]` and `vaddr + 4` loads into odd
/// `FR[(n & 0xE) + 1]` / `XF[(n & 0xE) + 1]`.
fn fmov_load_at<B: BusSh4>(
    state: &mut Sh4State,
    bus: &mut B,
    vaddr: u32,
    reg_n: usize,
) -> Result<(), MmuFault> {
    if !state.fpu.sz() {
        let w = read_vaddr32(state, bus, vaddr)?;
        state.fpu.fr[reg_n & 15] = w;
    } else {
        let (w0, w1) = read_vaddr64(state, bus, vaddr)?;
        state.fpu.write_fmov_pair(reg_n, w0, w1);
    }
    Ok(())
}

/// Helper: execute one 32-bit or 64-bit `FMOV` memory store according to `FPSCR.SZ`.
///
/// On Little-Endian SH-4 with `SZ == 1`, `vaddr` must be 8-byte aligned; even
/// `FR/XF[m & 0xE]` stores to `vaddr + 0` and odd `FR/XF[(m & 0xE) + 1]` stores
/// to `vaddr + 4`.
fn fmov_store_at<B: BusSh4>(
    state: &mut Sh4State,
    bus: &mut B,
    vaddr: u32,
    reg_m: usize,
) -> Result<Option<StoreSpan>, MmuFault> {
    if !state.fpu.sz() {
        let w = state.fpu.fr[reg_m & 15];
        write_vaddr32(state, bus, vaddr, w)
    } else {
        let (w0, w1) = state.fpu.read_fmov_pair(reg_m);
        write_vaddr64(state, bus, vaddr, w0, w1)
    }
}

#[inline]
fn merge_spans(a: Option<StoreSpan>, b: Option<StoreSpan>) -> Option<StoreSpan> {
    match (a, b) {
        (Some(x), Some(y)) => Some(StoreSpan {
            first_paddr: x.first_paddr.min(y.first_paddr),
            last_paddr: x.last_paddr.max(y.last_paddr),
        }),
        (Some(x), None) | (None, Some(x)) => Some(x),
        (None, None) => None,
    }
}

/// Read control register `sel` (`ctrl_reg::*`); returns `None` if privileged in User mode.
#[inline]
fn read_ctrl_reg(state: &Sh4State, sel: u8) -> Option<u32> {
    if sel == ctrl_reg::GBR {
        return Some(state.gbr);
    }
    if !state.is_privileged() {
        return None;
    }
    Some(match sel {
        ctrl_reg::SR => state.sr,
        ctrl_reg::VBR => state.vbr,
        ctrl_reg::SSR => state.ssr,
        ctrl_reg::SPC => state.spc,
        ctrl_reg::SGR => state.sgr,
        ctrl_reg::DBR => state.dbr,
        8..=15 => state.r_bank[(sel & 7) as usize],
        _ => return None,
    })
}

/// Write control register `sel` (`ctrl_reg::*`); returns `Err(())` if privileged in User mode.
#[inline]
fn write_ctrl_reg(state: &mut Sh4State, sel: u8, val: u32) -> Result<bool, ()> {
    if sel == ctrl_reg::GBR {
        state.gbr = val;
        return Ok(false);
    }
    if !state.is_privileged() {
        return Err(());
    }
    match sel {
        ctrl_reg::SR => {
            state.set_sr(val);
            Ok(true) // SR change breaks block (privilege / IMASK / BL / RB / FD)
        }
        ctrl_reg::VBR => {
            state.vbr = val;
            Ok(false)
        }
        ctrl_reg::SSR => {
            state.ssr = val;
            Ok(false)
        }
        ctrl_reg::SPC => {
            state.spc = val;
            Ok(false)
        }
        ctrl_reg::DBR => {
            state.dbr = val;
            Ok(false)
        }
        8..=15 => {
            state.r_bank[(sel & 7) as usize] = val;
            Ok(false)
        }
        _ => Err(()),
    }
}

// ============================================================================
// Complete SH-4 Architectural Instruction Executor
// ============================================================================

/// Execute one pre-decoded Hitachi SH-4 instruction against `state` and `bus`.
pub fn execute_op<B: BusSh4>(state: &mut Sh4State, bus: &mut B, op: DecodedOp) -> ExecResult {
    let insn_pc = state.pc;
    let in_delay_slot = state.in_delay_slot;

    // Enforce SH-4 branch delay-slot illegal instruction rule first!
    if in_delay_slot && op.is_slot_illegal() {
        return raise_illegal(state, insn_pc, true);
    }

    let n = op.n as usize;
    let m = op.m as usize;

    match op.kind {
        // ====================================================================
        // Data Transfer
        // ====================================================================
        OpKind::MovImm => {
            state.r[n] = (op.imm as i32) as u32;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::MovReg => {
            state.r[n] = state.r[m];
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::MovBLoad => {
            let v = match read_vaddr8(state, bus, state.r[m]) {
                Ok(b) => b as i8 as i32 as u32,
                Err(f) => return raise_mmu_fault(state, f, insn_pc, in_delay_slot),
            };
            state.r[n] = v;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::MovWLoad => {
            let v = match read_vaddr16(state, bus, state.r[m]) {
                Ok(w) => w as i16 as i32 as u32,
                Err(f) => return raise_mmu_fault(state, f, insn_pc, in_delay_slot),
            };
            state.r[n] = v;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::MovLLoad => {
            let v = match read_vaddr32(state, bus, state.r[m]) {
                Ok(l) => l,
                Err(f) => return raise_mmu_fault(state, f, insn_pc, in_delay_slot),
            };
            state.r[n] = v;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::MovBLoadPost => {
            let addr = state.r[m];
            let v = match read_vaddr8(state, bus, addr) {
                Ok(b) => b as i8 as i32 as u32,
                Err(f) => return raise_mmu_fault(state, f, insn_pc, in_delay_slot),
            };
            state.r[n] = v;
            if n != m {
                state.r[m] = addr.wrapping_add(1);
            }
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::MovWLoadPost => {
            let addr = state.r[m];
            let v = match read_vaddr16(state, bus, addr) {
                Ok(w) => w as i16 as i32 as u32,
                Err(f) => return raise_mmu_fault(state, f, insn_pc, in_delay_slot),
            };
            state.r[n] = v;
            if n != m {
                state.r[m] = addr.wrapping_add(2);
            }
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::MovLLoadPost => {
            let addr = state.r[m];
            let v = match read_vaddr32(state, bus, addr) {
                Ok(l) => l,
                Err(f) => return raise_mmu_fault(state, f, insn_pc, in_delay_slot),
            };
            state.r[n] = v;
            if n != m {
                state.r[m] = addr.wrapping_add(4);
            }
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::MovBStore => {
            let span = match write_vaddr8(state, bus, state.r[n], state.r[m] as u8) {
                Ok(s) => s,
                Err(f) => return raise_mmu_fault(state, f, insn_pc, in_delay_slot),
            };
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(span)
        }
        OpKind::MovWStore => {
            let span = match write_vaddr16(state, bus, state.r[n], state.r[m] as u16) {
                Ok(s) => s,
                Err(f) => return raise_mmu_fault(state, f, insn_pc, in_delay_slot),
            };
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(span)
        }
        OpKind::MovLStore => {
            let span = match write_vaddr32(state, bus, state.r[n], state.r[m]) {
                Ok(s) => s,
                Err(f) => return raise_mmu_fault(state, f, insn_pc, in_delay_slot),
            };
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(span)
        }
        OpKind::MovBStorePre => {
            let addr = state.r[n].wrapping_sub(1);
            let val = if m == n { addr as u8 } else { state.r[m] as u8 };
            let span = match write_vaddr8(state, bus, addr, val) {
                Ok(s) => s,
                Err(f) => return raise_mmu_fault(state, f, insn_pc, in_delay_slot),
            };
            state.r[n] = addr;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(span)
        }
        OpKind::MovWStorePre => {
            let addr = state.r[n].wrapping_sub(2);
            let val = if m == n { addr as u16 } else { state.r[m] as u16 };
            let span = match write_vaddr16(state, bus, addr, val) {
                Ok(s) => s,
                Err(f) => return raise_mmu_fault(state, f, insn_pc, in_delay_slot),
            };
            state.r[n] = addr;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(span)
        }
        OpKind::MovLStorePre => {
            let addr = state.r[n].wrapping_sub(4);
            let val = if m == n { addr } else { state.r[m] };
            let span = match write_vaddr32(state, bus, addr, val) {
                Ok(s) => s,
                Err(f) => return raise_mmu_fault(state, f, insn_pc, in_delay_slot),
            };
            state.r[n] = addr;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(span)
        }
        OpKind::MovBLoadR0 => {
            let addr = state.r[0].wrapping_add(state.r[m]);
            let v = match read_vaddr8(state, bus, addr) {
                Ok(b) => b as i8 as i32 as u32,
                Err(f) => return raise_mmu_fault(state, f, insn_pc, in_delay_slot),
            };
            state.r[n] = v;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::MovWLoadR0 => {
            let addr = state.r[0].wrapping_add(state.r[m]);
            let v = match read_vaddr16(state, bus, addr) {
                Ok(w) => w as i16 as i32 as u32,
                Err(f) => return raise_mmu_fault(state, f, insn_pc, in_delay_slot),
            };
            state.r[n] = v;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::MovLLoadR0 => {
            let addr = state.r[0].wrapping_add(state.r[m]);
            let v = match read_vaddr32(state, bus, addr) {
                Ok(l) => l,
                Err(f) => return raise_mmu_fault(state, f, insn_pc, in_delay_slot),
            };
            state.r[n] = v;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::MovBStoreR0 => {
            let addr = state.r[0].wrapping_add(state.r[n]);
            let span = match write_vaddr8(state, bus, addr, state.r[m] as u8) {
                Ok(s) => s,
                Err(f) => return raise_mmu_fault(state, f, insn_pc, in_delay_slot),
            };
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(span)
        }
        OpKind::MovWStoreR0 => {
            let addr = state.r[0].wrapping_add(state.r[n]);
            let span = match write_vaddr16(state, bus, addr, state.r[m] as u16) {
                Ok(s) => s,
                Err(f) => return raise_mmu_fault(state, f, insn_pc, in_delay_slot),
            };
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(span)
        }
        OpKind::MovLStoreR0 => {
            let addr = state.r[0].wrapping_add(state.r[n]);
            let span = match write_vaddr32(state, bus, addr, state.r[m]) {
                Ok(s) => s,
                Err(f) => return raise_mmu_fault(state, f, insn_pc, in_delay_slot),
            };
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(span)
        }
        OpKind::MovBLoadDisp => {
            let addr = state.r[m].wrapping_add(op.imm as u16 as u32);
            let v = match read_vaddr8(state, bus, addr) {
                Ok(b) => b as i8 as i32 as u32,
                Err(f) => return raise_mmu_fault(state, f, insn_pc, in_delay_slot),
            };
            state.r[0] = v;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::MovWLoadDisp => {
            let addr = state.r[m].wrapping_add((op.imm as u16 as u32) << 1);
            let v = match read_vaddr16(state, bus, addr) {
                Ok(w) => w as i16 as i32 as u32,
                Err(f) => return raise_mmu_fault(state, f, insn_pc, in_delay_slot),
            };
            state.r[0] = v;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::MovLLoadDisp => {
            let addr = state.r[m].wrapping_add((op.imm as u16 as u32) << 2);
            let v = match read_vaddr32(state, bus, addr) {
                Ok(l) => l,
                Err(f) => return raise_mmu_fault(state, f, insn_pc, in_delay_slot),
            };
            state.r[n] = v;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::MovBStoreDisp => {
            let addr = state.r[n].wrapping_add(op.imm as u16 as u32);
            let span = match write_vaddr8(state, bus, addr, state.r[0] as u8) {
                Ok(s) => s,
                Err(f) => return raise_mmu_fault(state, f, insn_pc, in_delay_slot),
            };
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(span)
        }
        OpKind::MovWStoreDisp => {
            let addr = state.r[n].wrapping_add((op.imm as u16 as u32) << 1);
            let span = match write_vaddr16(state, bus, addr, state.r[0] as u16) {
                Ok(s) => s,
                Err(f) => return raise_mmu_fault(state, f, insn_pc, in_delay_slot),
            };
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(span)
        }
        OpKind::MovLStoreDisp => {
            let addr = state.r[n].wrapping_add((op.imm as u16 as u32) << 2);
            let span = match write_vaddr32(state, bus, addr, state.r[m]) {
                Ok(s) => s,
                Err(f) => return raise_mmu_fault(state, f, insn_pc, in_delay_slot),
            };
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(span)
        }
        OpKind::MovBLoadGbr => {
            let addr = state.gbr.wrapping_add(op.imm as u16 as u32);
            let v = match read_vaddr8(state, bus, addr) {
                Ok(b) => b as i8 as i32 as u32,
                Err(f) => return raise_mmu_fault(state, f, insn_pc, in_delay_slot),
            };
            state.r[0] = v;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::MovWLoadGbr => {
            let addr = state.gbr.wrapping_add((op.imm as u16 as u32) << 1);
            let v = match read_vaddr16(state, bus, addr) {
                Ok(w) => w as i16 as i32 as u32,
                Err(f) => return raise_mmu_fault(state, f, insn_pc, in_delay_slot),
            };
            state.r[0] = v;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::MovLLoadGbr => {
            let addr = state.gbr.wrapping_add((op.imm as u16 as u32) << 2);
            let v = match read_vaddr32(state, bus, addr) {
                Ok(l) => l,
                Err(f) => return raise_mmu_fault(state, f, insn_pc, in_delay_slot),
            };
            state.r[0] = v;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::MovBStoreGbr => {
            let addr = state.gbr.wrapping_add(op.imm as u16 as u32);
            let span = match write_vaddr8(state, bus, addr, state.r[0] as u8) {
                Ok(s) => s,
                Err(f) => return raise_mmu_fault(state, f, insn_pc, in_delay_slot),
            };
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(span)
        }
        OpKind::MovWStoreGbr => {
            let addr = state.gbr.wrapping_add((op.imm as u16 as u32) << 1);
            let span = match write_vaddr16(state, bus, addr, state.r[0] as u16) {
                Ok(s) => s,
                Err(f) => return raise_mmu_fault(state, f, insn_pc, in_delay_slot),
            };
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(span)
        }
        OpKind::MovLStoreGbr => {
            let addr = state.gbr.wrapping_add((op.imm as u16 as u32) << 2);
            let span = match write_vaddr32(state, bus, addr, state.r[0]) {
                Ok(s) => s,
                Err(f) => return raise_mmu_fault(state, f, insn_pc, in_delay_slot),
            };
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(span)
        }
        OpKind::MovWLoadPc => {
            let addr = insn_pc.wrapping_add(4).wrapping_add((op.imm as u16 as u32) << 1);
            let v = match read_vaddr16(state, bus, addr) {
                Ok(w) => w as i16 as i32 as u32,
                Err(f) => return raise_mmu_fault(state, f, insn_pc, in_delay_slot),
            };
            state.r[n] = v;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::MovLLoadPc => {
            let addr = (insn_pc.wrapping_add(4) & !3).wrapping_add((op.imm as u16 as u32) << 2);
            let v = match read_vaddr32(state, bus, addr) {
                Ok(l) => l,
                Err(f) => return raise_mmu_fault(state, f, insn_pc, in_delay_slot),
            };
            state.r[n] = v;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::Mova => {
            state.r[0] = (insn_pc.wrapping_add(4) & !3).wrapping_add((op.imm as u16 as u32) << 2);
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::Movt => {
            state.r[n] = u32::from(state.t_flag());
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::SwapB => {
            let v = state.r[m];
            state.r[n] = (v & 0xFFFF_0000) | ((v & 0x00FF) << 8) | ((v >> 8) & 0x00FF);
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::SwapW => {
            state.r[n] = state.r[m].rotate_left(16);
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::Xtrct => {
            state.r[n] = ((state.r[m] & 0xFFFF) << 16) | ((state.r[n] >> 16) & 0xFFFF);
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }

        // ====================================================================
        // Integer Arithmetic, Multiply & Divide
        // ====================================================================
        OpKind::Add => {
            state.r[n] = state.r[n].wrapping_add(state.r[m]);
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::AddImm => {
            state.r[n] = state.r[n].wrapping_add((op.imm as i32) as u32);
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::Addc => {
            let a = state.r[n];
            let b = state.r[m];
            let t = u32::from(state.t_flag());
            let tmp1 = a.wrapping_add(b);
            let res = tmp1.wrapping_add(t);
            let carry = (a > tmp1) || (tmp1 > res);
            state.r[n] = res;
            state.set_t_flag(carry);
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::Addv => {
            let (res, ovf) = (state.r[n] as i32).overflowing_add(state.r[m] as i32);
            state.r[n] = res as u32;
            state.set_t_flag(ovf);
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::Sub => {
            state.r[n] = state.r[n].wrapping_sub(state.r[m]);
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::Subc => {
            let a = state.r[n];
            let b = state.r[m];
            let t = u32::from(state.t_flag());
            let tmp1 = a.wrapping_sub(b);
            let res = tmp1.wrapping_sub(t);
            let borrow = (a < tmp1) || (tmp1 < res);
            state.r[n] = res;
            state.set_t_flag(borrow);
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::Subv => {
            let (res, ovf) = (state.r[n] as i32).overflowing_sub(state.r[m] as i32);
            state.r[n] = res as u32;
            state.set_t_flag(ovf);
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::Neg => {
            state.r[n] = 0u32.wrapping_sub(state.r[m]);
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::Negc => {
            let tmp = 0u32.wrapping_sub(state.r[m]);
            let res = tmp.wrapping_sub(u32::from(state.t_flag()));
            let borrow = (0 < tmp) || (tmp < res);
            state.r[n] = res;
            state.set_t_flag(borrow);
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::Dt => {
            let v = state.r[n].wrapping_sub(1);
            state.r[n] = v;
            state.set_t_flag(v == 0);
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::MulL => {
            state.macl = state.r[n].wrapping_mul(state.r[m]);
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::MuluW => {
            state.macl = (state.r[n] & 0xFFFF).wrapping_mul(state.r[m] & 0xFFFF);
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::MulsW => {
            let a = (state.r[n] as i16) as i32;
            let b = (state.r[m] as i16) as i32;
            state.macl = a.wrapping_mul(b) as u32;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::DmulsL => {
            let prod = i64::from(state.r[n] as i32) * i64::from(state.r[m] as i32);
            state.mach = (prod >> 32) as u32;
            state.macl = prod as u32;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::DmuluL => {
            let prod = u64::from(state.r[n]) * u64::from(state.r[m]);
            state.mach = (prod >> 32) as u32;
            state.macl = prod as u32;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::MacL => {
            let addr_n = state.r[n];
            let a = match read_vaddr32(state, bus, addr_n) {
                Ok(v) => i128::from(v as i32),
                Err(f) => return raise_mmu_fault(state, f, insn_pc, in_delay_slot),
            };
            let addr_m = if m == n {
                addr_n.wrapping_add(4)
            } else {
                state.r[m]
            };
            let b = match read_vaddr32(state, bus, addr_m) {
                Ok(v) => i128::from(v as i32),
                Err(f) => return raise_mmu_fault(state, f, insn_pc, in_delay_slot),
            };
            if m == n {
                state.r[n] = addr_n.wrapping_add(8);
            } else {
                state.r[n] = addr_n.wrapping_add(4);
                state.r[m] = addr_m.wrapping_add(4);
            }
            let acc = ((i128::from(state.mach as i32)) << 32) | i128::from(state.macl);
            let sum = acc + a * b;
            if (state.sr & sr_bit::S) != 0 {
                const MIN48: i128 = -0x0000_8000_0000_0000;
                const MAX48: i128 = 0x0000_7FFF_FFFF_FFFF;
                let sat = sum.clamp(MIN48, MAX48) as i64;
                state.mach = (sat >> 32) as u32;
                state.macl = sat as u32;
            } else {
                let w = sum as u64;
                state.mach = (w >> 32) as u32;
                state.macl = w as u32;
            }
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::MacW => {
            let addr_n = state.r[n];
            let a = match read_vaddr16(state, bus, addr_n) {
                Ok(v) => i64::from(v as i16),
                Err(f) => return raise_mmu_fault(state, f, insn_pc, in_delay_slot),
            };
            let addr_m = if m == n {
                addr_n.wrapping_add(2)
            } else {
                state.r[m]
            };
            let b = match read_vaddr16(state, bus, addr_m) {
                Ok(v) => i64::from(v as i16),
                Err(f) => return raise_mmu_fault(state, f, insn_pc, in_delay_slot),
            };
            if m == n {
                state.r[n] = addr_n.wrapping_add(4);
            } else {
                state.r[n] = addr_n.wrapping_add(2);
                state.r[m] = addr_m.wrapping_add(2);
            }
            let prod = a * b;
            if (state.sr & sr_bit::S) != 0 {
                let sum = i64::from(state.macl as i32) + prod;
                if sum > i64::from(i32::MAX) {
                    state.macl = 0x7FFF_FFFF;
                    state.mach |= 1;
                } else if sum < i64::from(i32::MIN) {
                    state.macl = 0x8000_0000;
                    state.mach |= 1;
                } else {
                    state.macl = (sum as i32) as u32;
                }
            } else {
                let acc = ((i64::from(state.mach as i32)) << 32) | i64::from(state.macl);
                let sum = acc.wrapping_add(prod);
                state.mach = (sum >> 32) as u32;
                state.macl = sum as u32;
            }
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::Div0U => {
            state.sr &= !(sr_bit::M | sr_bit::Q | sr_bit::T);
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::Div0S => {
            let q = (state.r[n] & 0x8000_0000) != 0;
            let mf = (state.r[m] & 0x8000_0000) != 0;
            state.set_q_flag(q);
            state.set_m_flag(mf);
            state.set_t_flag(q ^ mf);
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::Div1 => {
            let old_q = state.q_flag();
            let mf = state.m_flag();
            let old_t = state.t_flag();
            let rn = state.r[n];
            let rm = state.r[m];

            let mut new_q = (rn & 0x8000_0000) != 0;
            let shifted = (rn << 1) | u32::from(old_t);
            let (val, carry_or_borrow) = if old_q == mf {
                let v = shifted.wrapping_sub(rm);
                (v, v > shifted)
            } else {
                let v = shifted.wrapping_add(rm);
                (v, v < shifted)
            };
            new_q = new_q ^ carry_or_borrow ^ mf;
            state.r[n] = val;
            state.set_q_flag(new_q);
            state.set_t_flag(new_q == mf);
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::ExtuB => {
            state.r[n] = state.r[m] & 0x0000_00FF;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::ExtuW => {
            state.r[n] = state.r[m] & 0x0000_FFFF;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::ExtsB => {
            state.r[n] = ((state.r[m] as i8) as i32) as u32;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::ExtsW => {
            state.r[n] = ((state.r[m] as i16) as i32) as u32;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }

        // ====================================================================
        // Comparisons
        // ====================================================================
        OpKind::CmpEq => {
            state.set_t_flag(state.r[n] == state.r[m]);
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::CmpEqImm => {
            state.set_t_flag(state.r[0] == (op.imm as i32) as u32);
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::CmpHs => {
            state.set_t_flag(state.r[n] >= state.r[m]);
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::CmpGe => {
            state.set_t_flag((state.r[n] as i32) >= (state.r[m] as i32));
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::CmpHi => {
            state.set_t_flag(state.r[n] > state.r[m]);
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::CmpGt => {
            state.set_t_flag((state.r[n] as i32) > (state.r[m] as i32));
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::CmpPz => {
            state.set_t_flag((state.r[n] as i32) >= 0);
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::CmpPl => {
            state.set_t_flag((state.r[n] as i32) > 0);
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::CmpStr => {
            let x = state.r[n] ^ state.r[m];
            let hit = (x & 0x0000_00FF) == 0
                || (x & 0x0000_FF00) == 0
                || (x & 0x00FF_0000) == 0
                || (x & 0xFF00_0000) == 0;
            state.set_t_flag(hit);
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }

        // ====================================================================
        // Logical
        // ====================================================================
        OpKind::And => {
            state.r[n] &= state.r[m];
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::AndImm => {
            state.r[0] &= op.imm as u16 as u32;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::AndB => {
            let addr = state.gbr.wrapping_add(state.r[0]);
            let b = match read_vaddr8(state, bus, addr) {
                Ok(v) => v,
                Err(f) => return raise_mmu_fault(state, f, insn_pc, in_delay_slot),
            };
            let span = match write_vaddr8(state, bus, addr, b & (op.imm as u8)) {
                Ok(s) => s,
                Err(f) => return raise_mmu_fault(state, f, insn_pc, in_delay_slot),
            };
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(span)
        }
        OpKind::Or => {
            state.r[n] |= state.r[m];
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::OrImm => {
            state.r[0] |= op.imm as u16 as u32;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::OrB => {
            let addr = state.gbr.wrapping_add(state.r[0]);
            let b = match read_vaddr8(state, bus, addr) {
                Ok(v) => v,
                Err(f) => return raise_mmu_fault(state, f, insn_pc, in_delay_slot),
            };
            let span = match write_vaddr8(state, bus, addr, b | (op.imm as u8)) {
                Ok(s) => s,
                Err(f) => return raise_mmu_fault(state, f, insn_pc, in_delay_slot),
            };
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(span)
        }
        OpKind::Xor => {
            state.r[n] ^= state.r[m];
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::XorImm => {
            state.r[0] ^= op.imm as u16 as u32;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::XorB => {
            let addr = state.gbr.wrapping_add(state.r[0]);
            let b = match read_vaddr8(state, bus, addr) {
                Ok(v) => v,
                Err(f) => return raise_mmu_fault(state, f, insn_pc, in_delay_slot),
            };
            let span = match write_vaddr8(state, bus, addr, b ^ (op.imm as u8)) {
                Ok(s) => s,
                Err(f) => return raise_mmu_fault(state, f, insn_pc, in_delay_slot),
            };
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(span)
        }
        OpKind::Not => {
            state.r[n] = !state.r[m];
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::Tst => {
            state.set_t_flag((state.r[n] & state.r[m]) == 0);
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::TstImm => {
            state.set_t_flag((state.r[0] & (op.imm as u16 as u32)) == 0);
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::TstB => {
            let addr = state.gbr.wrapping_add(state.r[0]);
            let b = match read_vaddr8(state, bus, addr) {
                Ok(v) => v,
                Err(f) => return raise_mmu_fault(state, f, insn_pc, in_delay_slot),
            };
            state.set_t_flag((b & (op.imm as u8)) == 0);
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }

        // ====================================================================
        // Shifts & Rotates
        // ====================================================================
        OpKind::Shll | OpKind::Shal => {
            let v = state.r[n];
            state.set_t_flag((v & 0x8000_0000) != 0);
            state.r[n] = v << 1;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::Shlr => {
            let v = state.r[n];
            state.set_t_flag((v & 1) != 0);
            state.r[n] = v >> 1;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::Shar => {
            let v = state.r[n];
            state.set_t_flag((v & 1) != 0);
            state.r[n] = ((v as i32) >> 1) as u32;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::Rotl => {
            let v = state.r[n];
            state.set_t_flag((v & 0x8000_0000) != 0);
            state.r[n] = v.rotate_left(1);
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::Rotr => {
            let v = state.r[n];
            state.set_t_flag((v & 1) != 0);
            state.r[n] = v.rotate_right(1);
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::Rotcl => {
            let v = state.r[n];
            let old_t = u32::from(state.t_flag());
            state.set_t_flag((v & 0x8000_0000) != 0);
            state.r[n] = (v << 1) | old_t;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::Rotcr => {
            let v = state.r[n];
            let old_t = u32::from(state.t_flag());
            state.set_t_flag((v & 1) != 0);
            state.r[n] = (v >> 1) | (old_t << 31);
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::Shll2 => {
            state.r[n] <<= 2;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::Shlr2 => {
            state.r[n] >>= 2;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::Shll8 => {
            state.r[n] <<= 8;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::Shlr8 => {
            state.r[n] >>= 8;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::Shll16 => {
            state.r[n] <<= 16;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::Shlr16 => {
            state.r[n] >>= 16;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::Shad => {
            let s = state.r[m] as i32;
            let v = state.r[n];
            state.r[n] = if s >= 0 {
                v << (s as u32 & 31)
            } else if (s & 31) == 0 {
                if (v as i32) < 0 {
                    0xFFFF_FFFF
                } else {
                    0
                }
            } else {
                ((v as i32) >> (32 - ((s as u32) & 31))) as u32
            };
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::Shld => {
            let s = state.r[m] as i32;
            let v = state.r[n];
            state.r[n] = if s >= 0 {
                v << (s as u32 & 31)
            } else if (s & 31) == 0 {
                0
            } else {
                v >> (32 - ((s as u32) & 31))
            };
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }

        // ====================================================================
        // Branches & Flow Control
        // ====================================================================
        OpKind::Bt => {
            if state.t_flag() {
                let disp = ((op.imm as i32) << 1) as u32;
                state.pc = insn_pc.wrapping_add(4).wrapping_add(disp);
            } else {
                state.pc = insn_pc.wrapping_add(2);
            }
            state.advance_cycles(1);
            ExecResult::control(false)
        }
        OpKind::Bf => {
            if !state.t_flag() {
                let disp = ((op.imm as i32) << 1) as u32;
                state.pc = insn_pc.wrapping_add(4).wrapping_add(disp);
            } else {
                state.pc = insn_pc.wrapping_add(2);
            }
            state.advance_cycles(1);
            ExecResult::control(false)
        }
        OpKind::Bts => {
            if state.t_flag() {
                let disp = ((op.imm as i32) << 1) as u32;
                state.delay_slot_pc = insn_pc.wrapping_add(4).wrapping_add(disp);
                state.in_delay_slot = true;
            }
            state.pc = insn_pc.wrapping_add(2);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::Bfs => {
            if !state.t_flag() {
                let disp = ((op.imm as i32) << 1) as u32;
                state.delay_slot_pc = insn_pc.wrapping_add(4).wrapping_add(disp);
                state.in_delay_slot = true;
            }
            state.pc = insn_pc.wrapping_add(2);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::Bra => {
            let disp = ((op.imm as i32) << 1) as u32;
            state.delay_slot_pc = insn_pc.wrapping_add(4).wrapping_add(disp);
            state.in_delay_slot = true;
            state.pc = insn_pc.wrapping_add(2);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::Bsr => {
            let disp = ((op.imm as i32) << 1) as u32;
            let ret = insn_pc.wrapping_add(4);
            state.pr = ret;
            state.delay_slot_pc = ret.wrapping_add(disp);
            state.in_delay_slot = true;
            state.pc = insn_pc.wrapping_add(2);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::Braf => {
            state.delay_slot_pc = insn_pc.wrapping_add(4).wrapping_add(state.r[n]);
            state.in_delay_slot = true;
            state.pc = insn_pc.wrapping_add(2);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::Bsrf => {
            let ret = insn_pc.wrapping_add(4);
            let target = ret.wrapping_add(state.r[n]);
            state.pr = ret;
            state.delay_slot_pc = target;
            state.in_delay_slot = true;
            state.pc = insn_pc.wrapping_add(2);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::Jmp => {
            state.delay_slot_pc = state.r[n];
            state.in_delay_slot = true;
            state.pc = insn_pc.wrapping_add(2);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::Jsr => {
            let target = state.r[n];
            state.pr = insn_pc.wrapping_add(4);
            state.delay_slot_pc = target;
            state.in_delay_slot = true;
            state.pc = insn_pc.wrapping_add(2);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::Rts => {
            state.delay_slot_pc = state.pr;
            state.in_delay_slot = true;
            state.pc = insn_pc.wrapping_add(2);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::Rte => {
            if !state.is_privileged() {
                return raise_illegal(state, insn_pc, false);
            }
            let target = state.spc;
            let new_sr = state.ssr;
            state.set_sr(new_sr);
            state.delay_slot_pc = target;
            state.in_delay_slot = true;
            state.rte_delay_slot = true;
            state.pc = insn_pc.wrapping_add(2);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::Trapa => {
            state.mmu.tra = (op.imm as u16 as u32) << 2;
            state.raise_exception(expevt::TRAPA, insn_pc.wrapping_add(2), false);
            state.advance_cycles(1);
            ExecResult::control(false)
        }
        OpKind::Sleep => {
            if !state.is_privileged() {
                return raise_illegal(state, insn_pc, in_delay_slot);
            }
            state.sleeping = true;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::control(false)
        }

        // ====================================================================
        // System, Control, Cache & Sync
        // ====================================================================
        OpKind::Nop => {
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::Clrt => {
            state.set_t_flag(false);
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::Sett => {
            state.set_t_flag(true);
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::Clrs => {
            state.sr &= !sr_bit::S;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::Sets => {
            state.sr |= sr_bit::S;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::Clrmac => {
            state.mach = 0;
            state.macl = 0;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::Ldtlb => {
            if !state.is_privileged() {
                return raise_illegal(state, insn_pc, in_delay_slot);
            }
            state.mmu.ldtlb();
            bus.on_tlb_change(state.mmu.tlb_epoch);
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::control(false)
        }
        OpKind::Pref => {
            let vaddr = state.r[n];
            if (vaddr & 0xFC00_0000) == 0xE000_0000 {
                // Store Queue 32-byte burst flush (`SQ0`/`SQ1`).
                let (q, dest_paddr) = match state.mmu.resolve_sq_pref(vaddr, state.is_privileged())
                {
                    Ok(pair) => pair,
                    Err(f) => return raise_mmu_fault(state, f, insn_pc, in_delay_slot),
                };
                let burst = state.mmu.sq[q];
                bus.write_store_queue(dest_paddr, &burst);
                finish_insn(state, insn_pc, in_delay_slot);
                state.advance_cycles(1);
                return ExecResult::normal(Some(StoreSpan::single(dest_paddr, 32)));
            }
            // Non-SQ prefetch hint (never faults).
            if let Ok(ResolvedAddr::External(paddr)) =
                state
                    .mmu
                    .translate(vaddr, AccessType::Read, 0, state.is_privileged())
            {
                bus.on_cache_op(CacheOp::Prefetch, vaddr, paddr);
            }
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::Ocbi | OpKind::Ocbp | OpKind::Ocbwb => {
            let vaddr = state.r[n];
            let cache_op = match op.kind {
                OpKind::Ocbi => CacheOp::Ocbi,
                OpKind::Ocbp => CacheOp::Ocbp,
                _ => CacheOp::Ocbwb,
            };
            if let Ok(ResolvedAddr::External(paddr)) =
                state
                    .mmu
                    .translate(vaddr, AccessType::Read, 0, state.is_privileged())
            {
                bus.on_cache_op(cache_op, vaddr, paddr);
            }
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::MovcaL => {
            let vaddr = state.r[n];
            let span = match write_vaddr32(state, bus, vaddr, state.r[0]) {
                Ok(s) => s,
                Err(f) => return raise_mmu_fault(state, f, insn_pc, in_delay_slot),
            };
            if let Some(s) = span {
                bus.on_cache_op(CacheOp::Movca, vaddr, s.first_paddr);
            }
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(span)
        }
        OpKind::TasB => {
            let addr = state.r[n];
            let b = match read_vaddr8(state, bus, addr) {
                Ok(v) => v,
                Err(f) => return raise_mmu_fault(state, f, insn_pc, in_delay_slot),
            };
            let span = match write_vaddr8(state, bus, addr, b | 0x80) {
                Ok(s) => s,
                Err(f) => return raise_mmu_fault(state, f, insn_pc, in_delay_slot),
            };
            state.set_t_flag(b == 0);
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(span)
        }
        OpKind::Stc => {
            let Some(val) = read_ctrl_reg(state, op.m) else {
                return raise_illegal(state, insn_pc, in_delay_slot);
            };
            state.r[n] = val;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::StcL => {
            let Some(val) = read_ctrl_reg(state, op.m) else {
                return raise_illegal(state, insn_pc, in_delay_slot);
            };
            let addr = state.r[n].wrapping_sub(4);
            let span = match write_vaddr32(state, bus, addr, val) {
                Ok(s) => s,
                Err(f) => return raise_mmu_fault(state, f, insn_pc, in_delay_slot),
            };
            state.r[n] = addr;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(span)
        }
        OpKind::Ldc => {
            let val = state.r[m];
            let Ok(broke) = write_ctrl_reg(state, op.n, val) else {
                return raise_illegal(state, insn_pc, in_delay_slot);
            };
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            if broke {
                ExecResult::control(false)
            } else {
                ExecResult::normal(None)
            }
        }
        OpKind::LdcL => {
            if op.n != ctrl_reg::GBR && !state.is_privileged() {
                return raise_illegal(state, insn_pc, in_delay_slot);
            }
            let addr = state.r[m];
            let val = match read_vaddr32(state, bus, addr) {
                Ok(v) => v,
                Err(f) => return raise_mmu_fault(state, f, insn_pc, in_delay_slot),
            };
            // Increment active Rm BEFORE potential SR.RB bank swap!
            state.r[m] = addr.wrapping_add(4);
            let Ok(broke) = write_ctrl_reg(state, op.n, val) else {
                return raise_illegal(state, insn_pc, in_delay_slot);
            };
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            if broke {
                ExecResult::control(false)
            } else {
                ExecResult::normal(None)
            }
        }
        OpKind::Sts => {
            if matches!(op.m, sys_reg::FPUL | sys_reg::FPSCR) && state.fpu_disabled() {
                return raise_fpu_disable(state, insn_pc, in_delay_slot);
            }
            let val = match op.m {
                sys_reg::MACH => state.mach,
                sys_reg::MACL => state.macl,
                sys_reg::PR => state.pr,
                sys_reg::FPUL => state.fpu.fpul,
                sys_reg::FPSCR => state.fpu.fpscr,
                _ => return raise_illegal(state, insn_pc, in_delay_slot),
            };
            state.r[n] = val;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::StsL => {
            if matches!(op.m, sys_reg::FPUL | sys_reg::FPSCR) && state.fpu_disabled() {
                return raise_fpu_disable(state, insn_pc, in_delay_slot);
            }
            let val = match op.m {
                sys_reg::MACH => state.mach,
                sys_reg::MACL => state.macl,
                sys_reg::PR => state.pr,
                sys_reg::FPUL => state.fpu.fpul,
                sys_reg::FPSCR => state.fpu.fpscr,
                _ => return raise_illegal(state, insn_pc, in_delay_slot),
            };
            let addr = state.r[n].wrapping_sub(4);
            let span = match write_vaddr32(state, bus, addr, val) {
                Ok(s) => s,
                Err(f) => return raise_mmu_fault(state, f, insn_pc, in_delay_slot),
            };
            state.r[n] = addr;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(span)
        }
        OpKind::Lds => {
            if matches!(op.n, sys_reg::FPUL | sys_reg::FPSCR) && state.fpu_disabled() {
                return raise_fpu_disable(state, insn_pc, in_delay_slot);
            }
            let val = state.r[m];
            match op.n {
                sys_reg::MACH => state.mach = val,
                sys_reg::MACL => state.macl = val,
                sys_reg::PR => state.pr = val,
                sys_reg::FPUL => state.fpu.fpul = val,
                sys_reg::FPSCR => state.fpu.set_fpscr(val),
                _ => return raise_illegal(state, insn_pc, in_delay_slot),
            }
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }
        OpKind::LdsL => {
            if matches!(op.n, sys_reg::FPUL | sys_reg::FPSCR) && state.fpu_disabled() {
                return raise_fpu_disable(state, insn_pc, in_delay_slot);
            }
            let addr = state.r[m];
            let val = match read_vaddr32(state, bus, addr) {
                Ok(v) => v,
                Err(f) => return raise_mmu_fault(state, f, insn_pc, in_delay_slot),
            };
            state.r[m] = addr.wrapping_add(4);
            match op.n {
                sys_reg::MACH => state.mach = val,
                sys_reg::MACL => state.macl = val,
                sys_reg::PR => state.pr = val,
                sys_reg::FPUL => state.fpu.fpul = val,
                sys_reg::FPSCR => state.fpu.set_fpscr(val),
                _ => return raise_illegal(state, insn_pc, in_delay_slot),
            }
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }

        // ====================================================================
        // Dual-Bank FPU & SIMD (`0xFxxx`)
        // ====================================================================
        OpKind::Fadd
        | OpKind::Fsub
        | OpKind::Fmul
        | OpKind::Fdiv
        | OpKind::Fmac
        | OpKind::Fsqrt
        | OpKind::Fabs
        | OpKind::Fneg
        | OpKind::FcmpEq
        | OpKind::FcmpGt
        | OpKind::FmovReg
        | OpKind::FmovLoad
        | OpKind::FmovLoadPost
        | OpKind::FmovLoadR0
        | OpKind::FmovStore
        | OpKind::FmovStorePre
        | OpKind::FmovStoreR0
        | OpKind::Fldi0
        | OpKind::Fldi1
        | OpKind::Flds
        | OpKind::Fsts
        | OpKind::Float
        | OpKind::Ftrc
        | OpKind::Fcnvsd
        | OpKind::Fcnvds
        | OpKind::Fsca
        | OpKind::Fsrra
        | OpKind::Fipr
        | OpKind::Ftrv
        | OpKind::Fschg
        | OpKind::Frchg => {
            if state.fpu_disabled() {
                return raise_fpu_disable(state, insn_pc, in_delay_slot);
            }
            match op.kind {
                OpKind::Fadd => {
                    if let FpuExecOutcome::Trap = state.fpu.fadd(n, m) {
                        return raise_fpu_exception(state, insn_pc, in_delay_slot);
                    }
                }
                OpKind::Fsub => {
                    if let FpuExecOutcome::Trap = state.fpu.fsub(n, m) {
                        return raise_fpu_exception(state, insn_pc, in_delay_slot);
                    }
                }
                OpKind::Fmul => {
                    if let FpuExecOutcome::Trap = state.fpu.fmul(n, m) {
                        return raise_fpu_exception(state, insn_pc, in_delay_slot);
                    }
                }
                OpKind::Fdiv => {
                    if let FpuExecOutcome::Trap = state.fpu.fdiv(n, m) {
                        return raise_fpu_exception(state, insn_pc, in_delay_slot);
                    }
                }
                OpKind::Fmac => {
                    if let FpuExecOutcome::Trap = state.fpu.fmac(n, m) {
                        return raise_fpu_exception(state, insn_pc, in_delay_slot);
                    }
                }
                OpKind::Fsqrt => {
                    if let FpuExecOutcome::Trap = state.fpu.fsqrt(n) {
                        return raise_fpu_exception(state, insn_pc, in_delay_slot);
                    }
                }
                OpKind::Fabs => state.fpu.fabs(n),
                OpKind::Fneg => state.fpu.fneg(n),
                OpKind::FcmpEq => match state.fpu.fcmp_eq(n, m) {
                    FpuExecOutcome::Compare(t) => state.set_t_flag(t),
                    FpuExecOutcome::Trap => {
                        return raise_fpu_exception(state, insn_pc, in_delay_slot)
                    }
                    FpuExecOutcome::Ok => {}
                },
                OpKind::FcmpGt => match state.fpu.fcmp_gt(n, m) {
                    FpuExecOutcome::Compare(t) => state.set_t_flag(t),
                    FpuExecOutcome::Trap => {
                        return raise_fpu_exception(state, insn_pc, in_delay_slot)
                    }
                    FpuExecOutcome::Ok => {}
                },
                OpKind::FmovReg => state.fpu.fmov_reg(n, m),
                OpKind::FmovLoad => {
                    if let Err(f) = fmov_load_at(state, bus, state.r[m], n) {
                        return raise_mmu_fault(state, f, insn_pc, in_delay_slot);
                    }
                }
                OpKind::FmovLoadPost => {
                    let addr = state.r[m];
                    if let Err(f) = fmov_load_at(state, bus, addr, n) {
                        return raise_mmu_fault(state, f, insn_pc, in_delay_slot);
                    }
                    let step = if state.fpu.sz() { 8 } else { 4 };
                    state.r[m] = addr.wrapping_add(step);
                }
                OpKind::FmovLoadR0 => {
                    let addr = state.r[0].wrapping_add(state.r[m]);
                    if let Err(f) = fmov_load_at(state, bus, addr, n) {
                        return raise_mmu_fault(state, f, insn_pc, in_delay_slot);
                    }
                }
                OpKind::FmovStore => {
                    let span = match fmov_store_at(state, bus, state.r[n], m) {
                        Ok(s) => s,
                        Err(f) => return raise_mmu_fault(state, f, insn_pc, in_delay_slot),
                    };
                    finish_insn(state, insn_pc, in_delay_slot);
                    state.advance_cycles(1);
                    return ExecResult::normal(span);
                }
                OpKind::FmovStorePre => {
                    let step = if state.fpu.sz() { 8 } else { 4 };
                    let addr = state.r[n].wrapping_sub(step);
                    let span = match fmov_store_at(state, bus, addr, m) {
                        Ok(s) => s,
                        Err(f) => return raise_mmu_fault(state, f, insn_pc, in_delay_slot),
                    };
                    state.r[n] = addr;
                    finish_insn(state, insn_pc, in_delay_slot);
                    state.advance_cycles(1);
                    return ExecResult::normal(span);
                }
                OpKind::FmovStoreR0 => {
                    let addr = state.r[0].wrapping_add(state.r[n]);
                    let span = match fmov_store_at(state, bus, addr, m) {
                        Ok(s) => s,
                        Err(f) => return raise_mmu_fault(state, f, insn_pc, in_delay_slot),
                    };
                    finish_insn(state, insn_pc, in_delay_slot);
                    state.advance_cycles(1);
                    return ExecResult::normal(span);
                }
                OpKind::Fldi0 => state.fpu.fldi0(n),
                OpKind::Fldi1 => state.fpu.fldi1(n),
                OpKind::Flds => state.fpu.flds(n),
                OpKind::Fsts => state.fpu.fsts(n),
                OpKind::Float => {
                    if let FpuExecOutcome::Trap = state.fpu.float_op(n) {
                        return raise_fpu_exception(state, insn_pc, in_delay_slot);
                    }
                }
                OpKind::Ftrc => {
                    if let FpuExecOutcome::Trap = state.fpu.ftrc(n) {
                        return raise_fpu_exception(state, insn_pc, in_delay_slot);
                    }
                }
                OpKind::Fcnvsd => {
                    if let FpuExecOutcome::Trap = state.fpu.fcnvsd(n) {
                        return raise_fpu_exception(state, insn_pc, in_delay_slot);
                    }
                }
                OpKind::Fcnvds => {
                    if let FpuExecOutcome::Trap = state.fpu.fcnvds(n) {
                        return raise_fpu_exception(state, insn_pc, in_delay_slot);
                    }
                }
                OpKind::Fsca => state.fpu.fsca(n),
                OpKind::Fsrra => state.fpu.fsrra(n),
                OpKind::Fipr => state.fpu.fipr(n, m),
                OpKind::Ftrv => state.fpu.ftrv(n),
                OpKind::Fschg => state.fpu.fschg(),
                OpKind::Frchg => state.fpu.frchg(),
                _ => unreachable!(),
            }
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(None)
        }

        OpKind::Illegal => raise_illegal(state, insn_pc, in_delay_slot),
    }
}
