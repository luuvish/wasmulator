// SPDX-License-Identifier: MIT
//! Complete Hitachi SH-2 (SH7604) 16-bit fixed-width instruction decoder,
//! architectural execution engine, SH7604 address-space router (`4 KiB` cache,
//! cache-through, associative purge, address/data arrays, `2 KiB` scratchpad),
//! on-chip peripheral register bus (`DIVU`, `DMAC`, `FRT`, `WDT`, `SCI`, `INTC`,
//! `BSC`), and synchronous/external-DREQ DMAC transfer engine.

use crate::ir::{ctrl_reg, sys_reg, DecodedOp, ExecResult, OpKind, StoreSpan};
use crate::periph::DmacChannel;
use crate::{sr_bit, vec_num, Sh2Bus, Sh2State};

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

/// Decode one 16-bit Hitachi SH-2 (SH7604) instruction word into a compact [`DecodedOp`].
///
/// Strictly implements the SH-2 ISA: SH-3/SH-4-only extensions (`FPU 0xFxxx`,
/// `SHAD`/`SHLD`, `CLRS`/`SETS`, `LDTLB`, `PREF`/`OCBI`/`OCBP`/`OCBWB`/`MOVCA.L`,
/// banked `R0_BANK..R7_BANK`, `SSR`/`SPC`/`SGR`/`DBR`/`FPUL`/`FPSCR`) decode as
/// [`OpKind::Illegal`].
pub const fn decode_sh2(raw: u16) -> DecodedOp {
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
                _ => DecodedOp::new(OpKind::Illegal, 0, 0, 0, raw),
            },
            0x3 => match m {
                0x0 => DecodedOp::new(OpKind::Bsrf, n, 0, 0, raw),
                0x2 => DecodedOp::new(OpKind::Braf, n, 0, 0, raw),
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
                _ => DecodedOp::new(OpKind::Illegal, 0, 0, 0, raw),
            },
            0x3 => match m {
                0x0 => DecodedOp::new(OpKind::StcL, n, ctrl_reg::SR, 0, raw),
                0x1 => DecodedOp::new(OpKind::StcL, n, ctrl_reg::GBR, 0, raw),
                0x2 => DecodedOp::new(OpKind::StcL, n, ctrl_reg::VBR, 0, raw),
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
                _ => DecodedOp::new(OpKind::Illegal, 0, 0, 0, raw),
            },
            0x7 => match m {
                0x0 => DecodedOp::new(OpKind::LdcL, ctrl_reg::SR, n, 0, raw),
                0x1 => DecodedOp::new(OpKind::LdcL, ctrl_reg::GBR, n, 0, raw),
                0x2 => DecodedOp::new(OpKind::LdcL, ctrl_reg::VBR, n, 0, raw),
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
                _ => DecodedOp::new(OpKind::Illegal, 0, 0, 0, raw),
            },
            0xB => match m {
                0x0 => DecodedOp::new(OpKind::Jsr, n, 0, 0, raw),
                0x1 => DecodedOp::new(OpKind::TasB, n, 0, 0, raw),
                0x2 => DecodedOp::new(OpKind::Jmp, n, 0, 0, raw),
                _ => DecodedOp::new(OpKind::Illegal, 0, 0, 0, raw),
            },
            0xE => match m {
                0x0 => DecodedOp::new(OpKind::Ldc, ctrl_reg::SR, n, 0, raw),
                0x1 => DecodedOp::new(OpKind::Ldc, ctrl_reg::GBR, n, 0, raw),
                0x2 => DecodedOp::new(OpKind::Ldc, ctrl_reg::VBR, n, 0, raw),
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
        _ => DecodedOp::new(OpKind::Illegal, 0, 0, 0, raw),
    }
}

// ============================================================================
// SH7604 On-Chip Peripheral Register Bus (`0xFFFF_FE00..=0xFFFF_FFFF`)
// ============================================================================

fn read_onchip8<B: Sh2Bus>(state: &mut Sh2State, bus: &B, addr: u32) -> u8 {
    let off = addr & 0x1FF;
    match off {
        // SCI (`0xFFFF_FE00..=0xFFFF_FE05`)
        0x000 => state.periph.sci.smr,
        0x001 => state.periph.sci.brr,
        0x002 => state.periph.sci.scr,
        0x003 => state.periph.sci.tdr,
        0x004 => state.periph.sci.ssr,
        0x005 => state.periph.sci.read_rdr(),
        // FRT (`0xFFFF_FE10..=0xFFFF_FE19`)
        0x010 => state.periph.frt.tier,
        0x011 => state.periph.frt.ftcsr,
        0x012 => (state.periph.frt.frc >> 8) as u8,
        0x013 => state.periph.frt.frc as u8,
        0x014 => (state.periph.frt.active_ocr() >> 8) as u8,
        0x015 => state.periph.frt.active_ocr() as u8,
        0x016 => state.periph.frt.tcr,
        0x017 => state.periph.frt.tocr,
        0x018 => (state.periph.frt.icr >> 8) as u8,
        0x019 => state.periph.frt.icr as u8,
        // INTC 16-bit regs byte-accessible (`0xFFFF_FE60..=0xFFFF_FE69`, `0xFFFF_FEE0..=0xFFFF_FEE5`)
        0x060 => (state.periph.intc.iprb >> 8) as u8,
        0x061 => state.periph.intc.iprb as u8,
        0x062 => (state.periph.intc.vcra >> 8) as u8,
        0x063 => state.periph.intc.vcra as u8,
        0x064 => (state.periph.intc.vcrb >> 8) as u8,
        0x065 => state.periph.intc.vcrb as u8,
        0x066 => (state.periph.intc.vcrc >> 8) as u8,
        0x067 => state.periph.intc.vcrc as u8,
        0x068 => (state.periph.intc.vcrd >> 8) as u8,
        0x069 => state.periph.intc.vcrd as u8,
        // DMAC DRCR0/1 (`0xFFFF_FE71..=0xFFFF_FE72`)
        0x071 => state.periph.dmac.channels[0].drcr,
        0x072 => state.periph.dmac.channels[1].drcr,
        // WDT (`0xFFFF_FE80..=0xFFFF_FE83`)
        0x080 => state.periph.wdt.wtcsr,
        0x081 => state.periph.wdt.wtcnt,
        0x083 => state.periph.wdt.rstcsr,
        // SBYCR & CCR (`0xFFFF_FE91..=0xFFFF_FE92`)
        0x091 => state.periph.bsc.sbycr,
        0x092 => state.cache.ccr,
        // INTC upper (`0xFFFF_FEE0` = ICR, `0xFFFF_FEE2` = IPRA, `0xFFFF_FEE4` = VCRWDT)
        0x0E0 => {
            let icr = read_intc_icr(state, bus);
            (icr >> 8) as u8
        }
        0x0E1 => read_intc_icr(state, bus) as u8,
        0x0E2 => (state.periph.intc.ipra >> 8) as u8,
        0x0E3 => state.periph.intc.ipra as u8,
        0x0E4 => (state.periph.intc.vcrwdt >> 8) as u8,
        0x0E5 => state.periph.intc.vcrwdt as u8,
        // 32-bit peripheral space (`0xFFFF_FF00..=0xFFFF_FFFF`)
        0x100..=0x1FF => {
            let word = read_onchip32(state, addr & !3);
            let shift = (3 - (addr & 3)) * 8;
            (word >> shift) as u8
        }
        _ => 0,
    }
}

#[inline]
fn read_intc_icr<B: Sh2Bus>(state: &Sh2State, bus: &B) -> u16 {
    let mut icr = state.periph.intc.icr & !crate::periph::IntcState::ICR_NMIL;
    if bus.nmi_pending() {
        icr |= crate::periph::IntcState::ICR_NMIL;
    }
    icr
}

fn read_onchip16<B: Sh2Bus>(state: &mut Sh2State, bus: &B, addr: u32) -> u16 {
    let off = addr & 0x1FF;
    match off {
        0x012 => state.periph.frt.frc,
        0x014 => state.periph.frt.active_ocr(),
        0x018 => state.periph.frt.icr,
        0x060 => state.periph.intc.iprb,
        0x062 => state.periph.intc.vcra,
        0x064 => state.periph.intc.vcrb,
        0x066 => state.periph.intc.vcrc,
        0x068 => state.periph.intc.vcrd,
        0x080 => (u16::from(state.periph.wdt.wtcsr) << 8) | u16::from(state.periph.wdt.wtcnt),
        0x082 => 0xFF00 | u16::from(state.periph.wdt.rstcsr),
        0x0E0 => read_intc_icr(state, bus),
        0x0E2 => state.periph.intc.ipra,
        0x0E4 => state.periph.intc.vcrwdt,
        0x100..=0x1FF => {
            let word = read_onchip32(state, addr & !3);
            if (addr & 2) == 0 {
                (word >> 16) as u16
            } else {
                word as u16
            }
        }
        _ => {
            let hi = read_onchip8(state, bus, addr);
            let lo = read_onchip8(state, bus, addr.wrapping_add(1));
            (u16::from(hi) << 8) | u16::from(lo)
        }
    }
}

fn read_onchip32(state: &Sh2State, addr: u32) -> u32 {
    let off = addr & 0x1FC;
    match off {
        // DIVU (`0xFFFF_FF00..=0xFFFF_FF1F`)
        0x100 => state.periph.divu.dvsr,
        0x104 => state.periph.divu.dvdntl,
        0x108 => state.periph.divu.dvcr,
        0x10C => state.periph.divu.vcrdiv,
        0x110 => state.periph.divu.dvdnth,
        0x114 => state.periph.divu.dvdntl,
        0x118 => state.periph.divu.dvdnth,
        0x11C => state.periph.divu.dvdntl,
        // DMAC (`0xFFFF_FF80..=0xFFFF_FFB3`)
        0x180 => state.periph.dmac.channels[0].sar,
        0x184 => state.periph.dmac.channels[0].dar,
        0x188 => state.periph.dmac.channels[0].tcr & 0x00FF_FFFF,
        0x18C => state.periph.dmac.channels[0].chcr,
        0x190 => state.periph.dmac.channels[1].sar,
        0x194 => state.periph.dmac.channels[1].dar,
        0x198 => state.periph.dmac.channels[1].tcr & 0x00FF_FFFF,
        0x19C => state.periph.dmac.channels[1].chcr,
        0x1A0 => state.periph.dmac.channels[0].vcrdma,
        0x1A8 => state.periph.dmac.channels[1].vcrdma,
        0x1B0 => state.periph.dmac.dmaor,
        // BSC (`0xFFFF_FFE0..=0xFFFF_FFFF`)
        0x1E0 => state.periph.bsc.read_bcr1(),
        0x1E4 => u32::from(state.periph.bsc.bcr2),
        0x1E8 => u32::from(state.periph.bsc.wcr),
        0x1EC => u32::from(state.periph.bsc.mcr),
        0x1F0 => u32::from(state.periph.bsc.rtcsr),
        0x1F4 => u32::from(state.periph.bsc.rtcnt),
        0x1F8 => u32::from(state.periph.bsc.rtcor),
        _ => 0,
    }
}

fn write_onchip8<B: Sh2Bus>(
    state: &mut Sh2State,
    bus: &mut B,
    addr: u32,
    val: u8,
) -> Option<StoreSpan> {
    let off = addr & 0x1FF;
    match off {
        // SCI
        0x000 => state.periph.sci.smr = val,
        0x001 => state.periph.sci.brr = val,
        0x002 => state.periph.sci.scr = val,
        0x003 => {
            state.periph.sci.tdr = val;
            state.periph.sci.tx_bytes = state.periph.sci.tx_bytes.wrapping_add(1);
            bus.on_sci_tx(val);
            state.periph.sci.ssr |=
                crate::periph::SciState::SSR_TDRE | crate::periph::SciState::SSR_TEND;
        }
        0x004 => state.periph.sci.write_ssr(val),
        // FRT
        0x010 => state.periph.frt.write_tier(val),
        0x011 => state.periph.frt.write_ftcsr(val),
        0x012 => {
            state.periph.frt.frc = (state.periph.frt.frc & 0x00FF) | (u16::from(val) << 8);
        }
        0x013 => {
            state.periph.frt.frc = (state.periph.frt.frc & 0xFF00) | u16::from(val);
        }
        0x014 => state.periph.frt.write_active_ocr_hi(val),
        0x015 => state.periph.frt.write_active_ocr_lo(val),
        0x016 => state.periph.frt.tcr = val & 0x83,
        0x017 => state.periph.frt.write_tocr(val),
        // INTC byte-wise
        0x060 => state.periph.intc.iprb = (state.periph.intc.iprb & 0x00FF) | (u16::from(val) << 8),
        0x061 => state.periph.intc.iprb &= 0xFF00,
        0x062 => {
            state.periph.intc.vcra =
                (state.periph.intc.vcra & 0x00FF) | (u16::from(val & 0x7F) << 8);
        }
        0x063 => {
            state.periph.intc.vcra = (state.periph.intc.vcra & 0xFF00) | u16::from(val & 0x7F);
        }
        0x064 => {
            state.periph.intc.vcrb =
                (state.periph.intc.vcrb & 0x00FF) | (u16::from(val & 0x7F) << 8);
        }
        0x065 => {
            state.periph.intc.vcrb = (state.periph.intc.vcrb & 0xFF00) | u16::from(val & 0x7F);
        }
        0x066 => {
            state.periph.intc.vcrc =
                (state.periph.intc.vcrc & 0x00FF) | (u16::from(val & 0x7F) << 8);
        }
        0x067 => {
            state.periph.intc.vcrc = (state.periph.intc.vcrc & 0xFF00) | u16::from(val & 0x7F);
        }
        0x068 => {
            state.periph.intc.vcrd = u16::from(val & 0x7F) << 8;
        }
        // DMAC DRCR0/1
        0x071 => state.periph.dmac.channels[0].drcr = val & 3,
        0x072 => state.periph.dmac.channels[1].drcr = val & 3,
        // SBYCR & CCR
        0x091 => state.periph.bsc.sbycr = val,
        0x092 => {
            if state.cache.write_ccr(val) {
                state.icache_epoch = state.icache_epoch.wrapping_add(1);
            }
        }
        // INTC upper byte-wise (`0xFFFF_FEE0` = ICR, `0xFFFF_FEE2` = IPRA, `0xFFFF_FEE4` = VCRWDT)
        0x0E0 => {
            state.periph.intc.icr =
                (state.periph.intc.icr & 0x0001) | (u16::from(val & 0x01) << 8);
        }
        0x0E1 => {
            state.periph.intc.icr = (state.periph.intc.icr & 0x0100) | u16::from(val & 0x01);
        }
        0x0E2 => state.periph.intc.ipra = (state.periph.intc.ipra & 0x00FF) | (u16::from(val) << 8),
        0x0E3 => state.periph.intc.ipra = (state.periph.intc.ipra & 0xFF00) | u16::from(val & 0xF0),
        0x0E4 => {
            state.periph.intc.vcrwdt =
                (state.periph.intc.vcrwdt & 0x00FF) | (u16::from(val & 0x7F) << 8);
        }
        0x0E5 => {
            state.periph.intc.vcrwdt = (state.periph.intc.vcrwdt & 0xFF00) | u16::from(val & 0x7F);
        }
        // 32-bit area byte RMW
        0x100..=0x1FF => {
            let aligned = addr & !3;
            let shift = (3 - (addr & 3)) * 8;
            let cur = read_onchip32(state, aligned);
            let merged = (cur & !(0xFFu32 << shift)) | (u32::from(val) << shift);
            return write_onchip32(state, bus, aligned, merged);
        }
        _ => {}
    }
    None
}

fn write_onchip16<B: Sh2Bus>(
    state: &mut Sh2State,
    bus: &mut B,
    addr: u32,
    val: u16,
) -> Option<StoreSpan> {
    let off = addr & 0x1FF;
    match off {
        0x012 => state.periph.frt.frc = val,
        0x014 => {
            state.periph.frt.write_active_ocr_hi((val >> 8) as u8);
            state.periph.frt.write_active_ocr_lo(val as u8);
        }
        0x060 => state.periph.intc.iprb = val & 0xFF00,
        0x062 => state.periph.intc.vcra = val & 0x7F7F,
        0x064 => state.periph.intc.vcrb = val & 0x7F7F,
        0x066 => state.periph.intc.vcrc = val & 0x7F7F,
        0x068 => state.periph.intc.vcrd = val & 0x7F00,
        // WDT 16-bit password-protected registers (`0xA5`/`0x5A` in upper byte)
        0x080 => state.periph.wdt.write_wtcsr_or_wtcnt(val),
        0x082 => state.periph.wdt.write_rstcsr(val),
        0x0E0 => state.periph.intc.icr = val & 0x0101,
        0x0E2 => state.periph.intc.ipra = val & 0xFFF0,
        0x0E4 => state.periph.intc.vcrwdt = val & 0x7F7F,
        0x100..=0x1FF => {
            let aligned = addr & !3;
            let cur = read_onchip32(state, aligned);
            let merged = if (addr & 2) == 0 {
                (u32::from(val) << 16) | (cur & 0x0000_FFFF)
            } else {
                (cur & 0xFFFF_0000) | u32::from(val)
            };
            return write_onchip32(state, bus, aligned, merged);
        }
        _ => {
            let s0 = write_onchip8(state, bus, addr, (val >> 8) as u8);
            let s1 = write_onchip8(state, bus, addr.wrapping_add(1), val as u8);
            return StoreSpan::merge(s0, s1);
        }
    }
    None
}

fn write_onchip32<B: Sh2Bus>(
    state: &mut Sh2State,
    bus: &mut B,
    addr: u32,
    val: u32,
) -> Option<StoreSpan> {
    let off = addr & 0x1FC;
    match off {
        // DIVU (`0xFFFF_FF00..=0xFFFF_FF1F`)
        0x100 => state.periph.divu.dvsr = val,
        0x104 => state.periph.divu.div_32(val),
        0x108 => state.periph.divu.write_dvcr(val),
        0x10C => state.periph.divu.vcrdiv = val & 0xFFFF,
        0x110 => state.periph.divu.dvdnth = val,
        0x114 => state.periph.divu.div_64(val),
        0x118 => state.periph.divu.dvdnth = val,
        0x11C => state.periph.divu.dvdntl = val,
        // DMAC (`0xFFFF_FF80..=0xFFFF_FFB3`)
        0x180 => state.periph.dmac.channels[0].sar = val,
        0x184 => state.periph.dmac.channels[0].dar = val,
        0x188 => state.periph.dmac.channels[0].tcr = val & 0x00FF_FFFF,
        0x18C => {
            state.periph.dmac.channels[0].write_chcr(val);
            return try_trigger_dmac_channel(state, bus, 0);
        }
        0x190 => state.periph.dmac.channels[1].sar = val,
        0x194 => state.periph.dmac.channels[1].dar = val,
        0x198 => state.periph.dmac.channels[1].tcr = val & 0x00FF_FFFF,
        0x19C => {
            state.periph.dmac.channels[1].write_chcr(val);
            return try_trigger_dmac_channel(state, bus, 1);
        }
        0x1A0 => state.periph.dmac.channels[0].vcrdma = val & 0xFFFF,
        0x1A8 => state.periph.dmac.channels[1].vcrdma = val & 0xFFFF,
        0x1B0 => {
            state.periph.dmac.write_dmaor(val);
            if state.periph.dmac.master_enabled() {
                let s0 = try_trigger_dmac_channel(state, bus, 0);
                let s1 = try_trigger_dmac_channel(state, bus, 1);
                return StoreSpan::merge(s0, s1);
            }
        }
        // BSC (`0xFFFF_FFE0..=0xFFFF_FFFF`)
        0x1E0 => state.periph.bsc.write_bcr1(val),
        0x1E4 => state.periph.bsc.bcr2 = val as u16,
        0x1E8 => state.periph.bsc.wcr = val as u16,
        0x1EC => state.periph.bsc.mcr = val as u16,
        0x1F0 => {
            let hi = (val >> 16) as u16;
            if hi == 0xA55A || hi == 0x0000 {
                state.periph.bsc.rtcsr = (val as u16) & 0x00FF;
            }
        }
        0x1F4 => {
            let hi = (val >> 16) as u16;
            if hi == 0xA55A || hi == 0x0000 {
                state.periph.bsc.rtcnt = (val as u16) & 0x00FF;
            }
        }
        0x1F8 => {
            let hi = (val >> 16) as u16;
            if hi == 0xA55A || hi == 0x0000 {
                state.periph.bsc.rtcor = (val as u16) & 0x00FF;
            }
        }
        // Fallback for 32-bit writes to 0xFFFF_FE00..0xFFFF_FEFF
        0x000..=0x0FC => {
            let s0 = write_onchip16(state, bus, addr, (val >> 16) as u16);
            let s1 = write_onchip16(state, bus, addr.wrapping_add(2), val as u16);
            return StoreSpan::merge(s0, s1);
        }
        _ => {}
    }
    None
}

// ============================================================================
// DMAC Transfer Engine (Auto-Request & External DREQ0/DREQ1)
// ============================================================================

#[inline]
fn step_dma_addr(addr: u32, mode: u32, step: u32) -> u32 {
    match mode {
        1 => addr.wrapping_add(step),
        2 => addr.wrapping_sub(step),
        _ => addr,
    }
}

/// Transfer ONE DMA unit (1, 2, 4, or 16 bytes — 4 × 32-bit for 16-byte burst) on channel `ch`.
/// Returns `(transferred, dirty_span)`.
fn transfer_one_dmac_unit<B: Sh2Bus>(
    state: &mut Sh2State,
    bus: &mut B,
    ch: usize,
) -> (bool, Option<StoreSpan>) {
    let channel = state.periph.dmac.channels[ch];
    if !state.periph.dmac.master_enabled() || !channel.is_armed() {
        return (false, None);
    }

    let unit = channel.unit_bytes();
    let sm = channel.src_mode();
    let dm = channel.dst_mode();
    let mut sar = channel.sar;
    let mut dar = channel.dar;
    let mut rem = channel.effective_count();
    let mut dirty: Option<StoreSpan> = None;

    match unit {
        1 => {
            let v = dma_read8(state, bus, sar);
            dirty = StoreSpan::merge(dirty, dma_write8(state, bus, dar, v));
            sar = step_dma_addr(sar, sm, 1);
            dar = step_dma_addr(dar, dm, 1);
            rem = rem.saturating_sub(1);
        }
        2 => {
            let v = dma_read16(state, bus, sar & !1);
            dirty = StoreSpan::merge(dirty, dma_write16(state, bus, dar & !1, v));
            sar = step_dma_addr(sar, sm, 2);
            dar = step_dma_addr(dar, dm, 2);
            rem = rem.saturating_sub(1);
        }
        4 => {
            let v = dma_read32(state, bus, sar & !3);
            dirty = StoreSpan::merge(dirty, dma_write32(state, bus, dar & !3, v));
            sar = step_dma_addr(sar, sm, 4);
            dar = step_dma_addr(dar, dm, 4);
            rem = rem.saturating_sub(1);
        }
        _ => {
            // 16-byte burst = 4 × 32-bit longwords (`TCR` counts longwords on SH7604!).
            let burst_words = rem.min(4);
            let mut buf = [0u32; 4];
            for item in buf.iter_mut().take(burst_words as usize) {
                *item = dma_read32(state, bus, sar & !3);
                sar = step_dma_addr(sar, sm, 4);
            }
            for &word in buf.iter().take(burst_words as usize) {
                dirty = StoreSpan::merge(dirty, dma_write32(state, bus, dar & !3, word));
                dar = step_dma_addr(dar, dm, 4);
            }
            rem = rem.saturating_sub(burst_words);
        }
    }

    let c = &mut state.periph.dmac.channels[ch];
    c.sar = sar;
    c.dar = dar;
    c.tcr = rem & 0x00FF_FFFF;
    if rem == 0 {
        c.chcr |= DmacChannel::CHCR_TE;
    }
    (true, dirty)
}

/// Trigger DMAC channel `ch` immediately when `DMAOR.DME == 1` and channel is armed.
///
/// - For Auto-Request (`CHCR.AR == 1`): completes all `TCR` transfers synchronously.
/// - For External DREQ (`CHCR.AR == 0`): queries `bus.on_dmac_transfer(...)`; if it
///   returns `false` and `bus.dreq_asserted(ch)` is `false`, leaves the channel armed
///   (`TE == 0`, `TCR` unchanged) until external hardware calls `service_external_dma`.
fn try_trigger_dmac_channel<B: Sh2Bus>(
    state: &mut Sh2State,
    bus: &mut B,
    ch: usize,
) -> Option<StoreSpan> {
    if ch >= 2 || !state.periph.dmac.master_enabled() {
        return None;
    }
    let channel = state.periph.dmac.channels[ch];
    if !channel.is_armed() {
        return None;
    }

    if channel.is_auto_request() {
        let mut dirty: Option<StoreSpan> = None;
        while state.periph.dmac.channels[ch].is_armed() {
            let (moved, span) = transfer_one_dmac_unit(state, bus, ch);
            dirty = StoreSpan::merge(dirty, span);
            if !moved {
                break;
            }
        }
        return dirty;
    }

    // External DREQ channel (`CHCR.AR == 0`): ask bus first.
    let count = channel.effective_count();
    let unit = channel.unit_bytes();
    if bus.on_dmac_transfer(ch as u8, channel.sar, channel.dar, count, unit) {
        let bytes = if unit == 16 {
            count.saturating_mul(4)
        } else {
            count.saturating_mul(unit)
        };
        let dar = channel.dar;
        let c = &mut state.periph.dmac.channels[ch];
        c.sar = step_dma_addr(c.sar, c.src_mode(), bytes);
        c.dar = step_dma_addr(c.dar, c.dst_mode(), bytes);
        c.tcr = 0;
        c.chcr |= DmacChannel::CHCR_TE;
        return dma_dest_span(dar, channel.dst_mode(), bytes);
    }

    if bus.dreq_asserted(ch as u8) {
        let mut dirty: Option<StoreSpan> = None;
        while state.periph.dmac.channels[ch].is_armed() && bus.dreq_asserted(ch as u8) {
            let (moved, span) = transfer_one_dmac_unit(state, bus, ch);
            dirty = StoreSpan::merge(dirty, span);
            if !moved {
                break;
            }
        }
        return dirty;
    }

    // External DREQ not yet asserted: stay armed with TE = 0!
    None
}

#[inline]
fn dma_dest_span(dar: u32, dst_mode: u32, bytes: u32) -> Option<StoreSpan> {
    if bytes == 0 {
        return None;
    }
    let phys_base = if dar < 0x4000_0000 {
        dar & 0x1FFF_FFFF
    } else if (dar & 0xE000_0000) == 0xC000_0000 {
        0xC000_0000 | (dar & 0xFFF)
    } else {
        return None;
    };
    match dst_mode {
        1 => Some(StoreSpan::single(phys_base, bytes)),
        2 => Some(StoreSpan::single(
            phys_base.wrapping_sub(bytes.saturating_sub(1)),
            bytes,
        )),
        _ => Some(StoreSpan::single(phys_base, 4)),
    }
}

/// Service an armed external-DREQ (`CHCR.AR == 0`) DMAC channel (`0` or `1`) when
/// external hardware (Saturn SCU or Sega 32X 68k→SH-2 FIFO) asserts `DREQ`.
///
/// Returns `(serviced, dirty_span)`.
pub(crate) fn service_external_dma_inner<B: Sh2Bus>(
    state: &mut Sh2State,
    bus: &mut B,
    ch: usize,
) -> (bool, Option<StoreSpan>) {
    if ch >= 2 || !state.periph.dmac.master_enabled() {
        return (false, None);
    }
    let channel = state.periph.dmac.channels[ch];
    if !channel.is_armed() || channel.is_auto_request() {
        return (false, None);
    }

    let count = channel.effective_count();
    let unit = channel.unit_bytes();
    if bus.on_dmac_transfer(ch as u8, channel.sar, channel.dar, count, unit) {
        let bytes = if unit == 16 {
            count.saturating_mul(4)
        } else {
            count.saturating_mul(unit)
        };
        let dar = channel.dar;
        let c = &mut state.periph.dmac.channels[ch];
        c.sar = step_dma_addr(c.sar, c.src_mode(), bytes);
        c.dar = step_dma_addr(c.dar, c.dst_mode(), bytes);
        c.tcr = 0;
        c.chcr |= DmacChannel::CHCR_TE;
        return (true, dma_dest_span(dar, channel.dst_mode(), bytes));
    }

    let mut dirty: Option<StoreSpan> = None;
    let mut moved_any = false;
    while state.periph.dmac.channels[ch].is_armed() {
        let (moved, span) = transfer_one_dmac_unit(state, bus, ch);
        dirty = StoreSpan::merge(dirty, span);
        if !moved {
            break;
        }
        moved_any = true;
    }
    (moved_any, dirty)
}

/// Service ONE unit (1/2/4/16 bytes) on an armed external-DREQ DMAC channel (`0` or `1`),
/// matching Sega 32X 68k→SH-2 FIFO word-by-word pumping.
pub(crate) fn service_external_dma_unit_inner<B: Sh2Bus>(
    state: &mut Sh2State,
    bus: &mut B,
    ch: usize,
) -> (bool, Option<StoreSpan>) {
    if ch >= 2 || !state.periph.dmac.master_enabled() {
        return (false, None);
    }
    let channel = state.periph.dmac.channels[ch];
    if !channel.is_armed() || channel.is_auto_request() {
        return (false, None);
    }
    transfer_one_dmac_unit(state, bus, ch)
}

// DMAC bus access bypasses the CPU cache (per SH7604 hardware spec, DMAC accesses
// external bus directly, plus on-chip peripherals and scratchpad RAM).
#[inline]
fn dma_read8<B: Sh2Bus>(state: &mut Sh2State, bus: &mut B, addr: u32) -> u8 {
    match addr >> 29 {
        0 | 1 => bus.read8(addr & 0x1FFF_FFFF),
        6 => state.cache.data_array_read8(addr & 0xFFF),
        7 if addr >= 0xFFFF_FE00 => read_onchip8(state, bus, addr),
        _ => 0,
    }
}

#[inline]
fn dma_read16<B: Sh2Bus>(state: &mut Sh2State, bus: &mut B, addr: u32) -> u16 {
    match addr >> 29 {
        0 | 1 => bus.read16(addr & 0x1FFF_FFFF),
        6 => state.cache.data_array_read16(addr & 0xFFF),
        7 if addr >= 0xFFFF_FE00 => read_onchip16(state, bus, addr),
        _ => 0,
    }
}

#[inline]
fn dma_read32<B: Sh2Bus>(state: &mut Sh2State, bus: &mut B, addr: u32) -> u32 {
    match addr >> 29 {
        0 | 1 => bus.read32(addr & 0x1FFF_FFFF),
        6 => state.cache.data_array_read32(addr & 0xFFF),
        7 if addr >= 0xFFFF_FE00 => read_onchip32(state, addr),
        _ => 0,
    }
}

#[inline]
fn dma_write8<B: Sh2Bus>(state: &mut Sh2State, bus: &mut B, addr: u32, val: u8) -> Option<StoreSpan> {
    match addr >> 29 {
        0 | 1 => {
            let p = addr & 0x1FFF_FFFF;
            bus.write8(p, val);
            Some(StoreSpan::single(p, 1))
        }
        6 => {
            let off = addr & 0xFFF;
            state.cache.data_array_write8(off, val);
            Some(StoreSpan::single(0xC000_0000 | off, 1))
        }
        7 if addr >= 0xFFFF_FE00 => write_onchip8(state, bus, addr, val),
        _ => None,
    }
}

#[inline]
fn dma_write16<B: Sh2Bus>(
    state: &mut Sh2State,
    bus: &mut B,
    addr: u32,
    val: u16,
) -> Option<StoreSpan> {
    match addr >> 29 {
        0 | 1 => {
            let p = addr & 0x1FFF_FFFF;
            bus.write16(p, val);
            Some(StoreSpan::single(p, 2))
        }
        6 => {
            let off = addr & 0xFFF;
            state.cache.data_array_write16(off, val);
            Some(StoreSpan::single(0xC000_0000 | off, 2))
        }
        7 if addr >= 0xFFFF_FE00 => write_onchip16(state, bus, addr, val),
        _ => None,
    }
}

#[inline]
fn dma_write32<B: Sh2Bus>(
    state: &mut Sh2State,
    bus: &mut B,
    addr: u32,
    val: u32,
) -> Option<StoreSpan> {
    match addr >> 29 {
        0 | 1 => {
            let p = addr & 0x1FFF_FFFF;
            bus.write32(p, val);
            Some(StoreSpan::single(p, 4))
        }
        6 => {
            let off = addr & 0xFFF;
            state.cache.data_array_write32(off, val);
            Some(StoreSpan::single(0xC000_0000 | off, 4))
        }
        7 if addr >= 0xFFFF_FE00 => write_onchip32(state, bus, addr, val),
        _ => None,
    }
}

// ============================================================================
// SH7604 CPU Memory Space Router (`read_addr*` / `write_addr*`)
// ============================================================================

/// Read 8-bit byte through SH7604 32-bit address space.
#[inline]
pub(crate) fn read_addr8<B: Sh2Bus>(state: &mut Sh2State, bus: &mut B, addr: u32) -> u8 {
    match addr >> 29 {
        // 0x0000_0000..=0x1FFF_FFFF: Cache area
        0 => {
            if state.cache.enabled() {
                state.cache.read8(addr, bus)
            } else {
                bus.read8(addr & 0x1FFF_FFFF)
            }
        }
        // 0x2000_0000..=0x3FFF_FFFF: Cache-through area
        1 => bus.read8(addr & 0x1FFF_FFFF),
        // 0x4000_0000..=0x5FFF_FFFF: Associative purge (reads return 0)
        2 => 0,
        // 0x6000_0000..=0x7FFF_FFFF: Cache Address Array
        3 => {
            let w = state.cache.read_addr_array(addr);
            let shift = (3 - (addr & 3)) * 8;
            (w >> shift) as u8
        }
        // 0xC000_0000..=0xDFFF_FFFF: Cache Data Array / 2 KiB Scratchpad RAM
        6 => state.cache.data_array_read8(addr & 0xFFF),
        // 0xE000_0000..=0xFFFF_FFFF: On-chip peripherals (`0xFFFF_FE00..=0xFFFF_FFFF`)
        7 if addr >= 0xFFFF_FE00 => read_onchip8(state, bus, addr),
        _ => 0,
    }
}

/// Read 16-bit big-endian halfword through SH7604 address space; `Err(())` on misalignment.
#[inline]
pub(crate) fn read_addr16<B: Sh2Bus>(
    state: &mut Sh2State,
    bus: &mut B,
    addr: u32,
) -> Result<u16, ()> {
    if (addr & 1) != 0 {
        return Err(());
    }
    Ok(match addr >> 29 {
        0 => {
            if state.cache.enabled() {
                state.cache.read16(addr, bus)
            } else {
                bus.read16(addr & 0x1FFF_FFFF)
            }
        }
        1 => bus.read16(addr & 0x1FFF_FFFF),
        2 => 0,
        3 => {
            let w = state.cache.read_addr_array(addr);
            if (addr & 2) == 0 {
                (w >> 16) as u16
            } else {
                w as u16
            }
        }
        6 => state.cache.data_array_read16(addr & 0xFFF),
        7 if addr >= 0xFFFF_FE00 => read_onchip16(state, bus, addr),
        _ => 0,
    })
}

/// Read 32-bit big-endian word through SH7604 address space; `Err(())` on misalignment.
#[inline]
pub(crate) fn read_addr32<B: Sh2Bus>(
    state: &mut Sh2State,
    bus: &mut B,
    addr: u32,
) -> Result<u32, ()> {
    if (addr & 3) != 0 {
        return Err(());
    }
    Ok(match addr >> 29 {
        0 => {
            if state.cache.enabled() {
                state.cache.read32(addr, bus)
            } else {
                bus.read32(addr & 0x1FFF_FFFF)
            }
        }
        1 => bus.read32(addr & 0x1FFF_FFFF),
        2 => 0,
        3 => state.cache.read_addr_array(addr),
        6 => state.cache.data_array_read32(addr & 0xFFF),
        7 if addr >= 0xFFFF_FE00 => {
            if addr >= 0xFFFF_FF00 {
                read_onchip32(state, addr)
            } else {
                let hi = read_onchip16(state, bus, addr);
                let lo = read_onchip16(state, bus, addr.wrapping_add(2));
                (u32::from(hi) << 16) | u32::from(lo)
            }
        }
        _ => 0,
    })
}

/// Write 8-bit byte through SH7604 32-bit address space; returns optional SMC [`StoreSpan`].
#[inline]
pub(crate) fn write_addr8<B: Sh2Bus>(
    state: &mut Sh2State,
    bus: &mut B,
    addr: u32,
    val: u8,
) -> Option<StoreSpan> {
    match addr >> 29 {
        0 => {
            let p = addr & 0x1FFF_FFFF;
            if state.cache.enabled() {
                state.cache.write8(p, val, bus);
            } else {
                bus.write8(p, val);
            }
            Some(StoreSpan::single(p, 1))
        }
        1 => {
            let p = addr & 0x1FFF_FFFF;
            bus.write8(p, val);
            Some(StoreSpan::single(p, 1))
        }
        2 => {
            state.cache.associative_purge(addr);
            Some(StoreSpan::single(addr & 0x1FFF_FFF0, 16))
        }
        3 => {
            let cur = state.cache.read_addr_array(addr);
            let shift = (3 - (addr & 3)) * 8;
            let merged = (cur & !(0xFFu32 << shift)) | (u32::from(val) << shift);
            state.cache.write_addr_array(addr, merged);
            state.icache_epoch = state.icache_epoch.wrapping_add(1);
            None
        }
        6 => {
            let off = addr & 0xFFF;
            state.cache.data_array_write8(off, val);
            Some(StoreSpan::single(0xC000_0000 | off, 1))
        }
        7 if addr >= 0xFFFF_FE00 => write_onchip8(state, bus, addr, val),
        _ => None,
    }
}

/// Write 16-bit big-endian halfword through SH7604 address space; `Err(())` on misalignment.
#[inline]
pub(crate) fn write_addr16<B: Sh2Bus>(
    state: &mut Sh2State,
    bus: &mut B,
    addr: u32,
    val: u16,
) -> Result<Option<StoreSpan>, ()> {
    if (addr & 1) != 0 {
        return Err(());
    }
    Ok(match addr >> 29 {
        0 => {
            let p = addr & 0x1FFF_FFFF;
            if state.cache.enabled() {
                state.cache.write16(p, val, bus);
            } else {
                bus.write16(p, val);
            }
            Some(StoreSpan::single(p, 2))
        }
        1 => {
            let p = addr & 0x1FFF_FFFF;
            bus.write16(p, val);
            Some(StoreSpan::single(p, 2))
        }
        2 => {
            state.cache.associative_purge(addr);
            Some(StoreSpan::single(addr & 0x1FFF_FFF0, 16))
        }
        3 => {
            let cur = state.cache.read_addr_array(addr);
            let merged = if (addr & 2) == 0 {
                (u32::from(val) << 16) | (cur & 0xFFFF)
            } else {
                (cur & 0xFFFF_0000) | u32::from(val)
            };
            state.cache.write_addr_array(addr, merged);
            state.icache_epoch = state.icache_epoch.wrapping_add(1);
            None
        }
        6 => {
            let off = addr & 0xFFF;
            state.cache.data_array_write16(off, val);
            Some(StoreSpan::single(0xC000_0000 | off, 2))
        }
        7 if addr >= 0xFFFF_FE00 => write_onchip16(state, bus, addr, val),
        _ => None,
    })
}

/// Write 32-bit big-endian word through SH7604 address space; `Err(())` on misalignment.
#[inline]
pub(crate) fn write_addr32<B: Sh2Bus>(
    state: &mut Sh2State,
    bus: &mut B,
    addr: u32,
    val: u32,
) -> Result<Option<StoreSpan>, ()> {
    if (addr & 3) != 0 {
        return Err(());
    }
    Ok(match addr >> 29 {
        0 => {
            let p = addr & 0x1FFF_FFFF;
            if state.cache.enabled() {
                state.cache.write32(p, val, bus);
            } else {
                bus.write32(p, val);
            }
            Some(StoreSpan::single(p, 4))
        }
        1 => {
            let p = addr & 0x1FFF_FFFF;
            bus.write32(p, val);
            Some(StoreSpan::single(p, 4))
        }
        2 => {
            state.cache.associative_purge(addr);
            Some(StoreSpan::single(addr & 0x1FFF_FFF0, 16))
        }
        3 => {
            state.cache.write_addr_array(addr, val);
            state.icache_epoch = state.icache_epoch.wrapping_add(1);
            None
        }
        6 => {
            let off = addr & 0xFFF;
            state.cache.data_array_write32(off, val);
            Some(StoreSpan::single(0xC000_0000 | off, 4))
        }
        7 if addr >= 0xFFFF_FE00 => write_onchip32(state, bus, addr, val),
        _ => None,
    })
}

// ============================================================================
// Instruction Completion & Exception Helpers
// ============================================================================

/// Complete an instruction, advancing `PC` and committing any pending `RTE` `SR`
/// AFTER delay-slot execution completes!
#[inline(always)]
fn finish_insn(state: &mut Sh2State, insn_pc: u32, in_delay_slot: bool) {
    if in_delay_slot {
        state.pc = state.delay_slot_pc;
        state.in_delay_slot = false;
        state.delay_slot_pc = 0;
        if let Some(pending_sr) = state.rte_pending_sr.take() {
            state.sr = pending_sr & sr_bit::VALID_MASK;
        }
    } else {
        state.pc = insn_pc.wrapping_add(2);
    }
}

#[inline]
fn raise_addr_error<B: Sh2Bus>(
    state: &mut Sh2State,
    bus: &mut B,
    insn_pc: u32,
    in_delay_slot: bool,
) -> ExecResult {
    let saved_pc = if in_delay_slot {
        insn_pc.wrapping_sub(2)
    } else {
        insn_pc
    };
    let span = state.enter_exception(bus, vec_num::CPU_ADDR_ERROR, saved_pc, None);
    state.advance_cycles(5);
    ExecResult::control_store(5, span)
}

#[inline]
fn raise_illegal<B: Sh2Bus>(
    state: &mut Sh2State,
    bus: &mut B,
    insn_pc: u32,
    in_delay_slot: bool,
) -> ExecResult {
    let (vector, saved_pc) = if in_delay_slot {
        (vec_num::SLOT_ILLEGAL_INSN, insn_pc.wrapping_sub(2))
    } else {
        (vec_num::ILLEGAL_INSN, insn_pc)
    };
    let span = state.enter_exception(bus, vector, saved_pc, None);
    state.advance_cycles(5);
    ExecResult::control_store(5, span)
}

// ============================================================================
// Complete SH-2 Architectural Instruction Executor
// ============================================================================

/// Execute one pre-decoded Hitachi SH-2 instruction against `state` and `bus`.
pub fn execute_op<B: Sh2Bus>(state: &mut Sh2State, bus: &mut B, op: DecodedOp) -> ExecResult {
    let insn_pc = state.pc;
    let in_delay_slot = state.in_delay_slot;

    // Enforce SH-2 branch delay-slot illegal instruction rule first!
    if in_delay_slot && op.is_slot_illegal() {
        return raise_illegal(state, bus, insn_pc, true);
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
            ExecResult::normal(1, None)
        }
        OpKind::MovReg => {
            state.r[n] = state.r[m];
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
        }
        OpKind::MovBLoad => {
            let v = read_addr8(state, bus, state.r[m]) as i8 as i32 as u32;
            state.r[n] = v;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
        }
        OpKind::MovWLoad => {
            let v = match read_addr16(state, bus, state.r[m]) {
                Ok(w) => w as i16 as i32 as u32,
                Err(()) => return raise_addr_error(state, bus, insn_pc, in_delay_slot),
            };
            state.r[n] = v;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
        }
        OpKind::MovLLoad => {
            let v = match read_addr32(state, bus, state.r[m]) {
                Ok(l) => l,
                Err(()) => return raise_addr_error(state, bus, insn_pc, in_delay_slot),
            };
            state.r[n] = v;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
        }
        OpKind::MovBLoadPost => {
            let addr = state.r[m];
            let v = read_addr8(state, bus, addr) as i8 as i32 as u32;
            state.r[n] = v;
            if n != m {
                state.r[m] = addr.wrapping_add(1);
            }
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
        }
        OpKind::MovWLoadPost => {
            let addr = state.r[m];
            let v = match read_addr16(state, bus, addr) {
                Ok(w) => w as i16 as i32 as u32,
                Err(()) => return raise_addr_error(state, bus, insn_pc, in_delay_slot),
            };
            state.r[n] = v;
            if n != m {
                state.r[m] = addr.wrapping_add(2);
            }
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
        }
        OpKind::MovLLoadPost => {
            let addr = state.r[m];
            let v = match read_addr32(state, bus, addr) {
                Ok(l) => l,
                Err(()) => return raise_addr_error(state, bus, insn_pc, in_delay_slot),
            };
            state.r[n] = v;
            if n != m {
                state.r[m] = addr.wrapping_add(4);
            }
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
        }
        OpKind::MovBStore => {
            let span = write_addr8(state, bus, state.r[n], state.r[m] as u8);
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, span)
        }
        OpKind::MovWStore => {
            let span = match write_addr16(state, bus, state.r[n], state.r[m] as u16) {
                Ok(s) => s,
                Err(()) => return raise_addr_error(state, bus, insn_pc, in_delay_slot),
            };
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, span)
        }
        OpKind::MovLStore => {
            let span = match write_addr32(state, bus, state.r[n], state.r[m]) {
                Ok(s) => s,
                Err(()) => return raise_addr_error(state, bus, insn_pc, in_delay_slot),
            };
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, span)
        }
        OpKind::MovBStorePre => {
            let addr = state.r[n].wrapping_sub(1);
            let val = if m == n { addr as u8 } else { state.r[m] as u8 };
            let span = write_addr8(state, bus, addr, val);
            state.r[n] = addr;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, span)
        }
        OpKind::MovWStorePre => {
            let addr = state.r[n].wrapping_sub(2);
            let val = if m == n { addr as u16 } else { state.r[m] as u16 };
            let span = match write_addr16(state, bus, addr, val) {
                Ok(s) => s,
                Err(()) => return raise_addr_error(state, bus, insn_pc, in_delay_slot),
            };
            state.r[n] = addr;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, span)
        }
        OpKind::MovLStorePre => {
            let addr = state.r[n].wrapping_sub(4);
            let val = if m == n { addr } else { state.r[m] };
            let span = match write_addr32(state, bus, addr, val) {
                Ok(s) => s,
                Err(()) => return raise_addr_error(state, bus, insn_pc, in_delay_slot),
            };
            state.r[n] = addr;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, span)
        }
        OpKind::MovBLoadR0 => {
            let addr = state.r[0].wrapping_add(state.r[m]);
            state.r[n] = read_addr8(state, bus, addr) as i8 as i32 as u32;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
        }
        OpKind::MovWLoadR0 => {
            let addr = state.r[0].wrapping_add(state.r[m]);
            let v = match read_addr16(state, bus, addr) {
                Ok(w) => w as i16 as i32 as u32,
                Err(()) => return raise_addr_error(state, bus, insn_pc, in_delay_slot),
            };
            state.r[n] = v;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
        }
        OpKind::MovLLoadR0 => {
            let addr = state.r[0].wrapping_add(state.r[m]);
            let v = match read_addr32(state, bus, addr) {
                Ok(l) => l,
                Err(()) => return raise_addr_error(state, bus, insn_pc, in_delay_slot),
            };
            state.r[n] = v;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
        }
        OpKind::MovBStoreR0 => {
            let addr = state.r[0].wrapping_add(state.r[n]);
            let span = write_addr8(state, bus, addr, state.r[m] as u8);
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, span)
        }
        OpKind::MovWStoreR0 => {
            let addr = state.r[0].wrapping_add(state.r[n]);
            let span = match write_addr16(state, bus, addr, state.r[m] as u16) {
                Ok(s) => s,
                Err(()) => return raise_addr_error(state, bus, insn_pc, in_delay_slot),
            };
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, span)
        }
        OpKind::MovLStoreR0 => {
            let addr = state.r[0].wrapping_add(state.r[n]);
            let span = match write_addr32(state, bus, addr, state.r[m]) {
                Ok(s) => s,
                Err(()) => return raise_addr_error(state, bus, insn_pc, in_delay_slot),
            };
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, span)
        }
        OpKind::MovBLoadDisp => {
            let addr = state.r[m].wrapping_add(op.imm as u16 as u32);
            state.r[0] = read_addr8(state, bus, addr) as i8 as i32 as u32;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
        }
        OpKind::MovWLoadDisp => {
            let addr = state.r[m].wrapping_add((op.imm as u16 as u32) << 1);
            let v = match read_addr16(state, bus, addr) {
                Ok(w) => w as i16 as i32 as u32,
                Err(()) => return raise_addr_error(state, bus, insn_pc, in_delay_slot),
            };
            state.r[0] = v;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
        }
        OpKind::MovLLoadDisp => {
            let addr = state.r[m].wrapping_add((op.imm as u16 as u32) << 2);
            let v = match read_addr32(state, bus, addr) {
                Ok(l) => l,
                Err(()) => return raise_addr_error(state, bus, insn_pc, in_delay_slot),
            };
            state.r[n] = v;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
        }
        OpKind::MovBStoreDisp => {
            let addr = state.r[n].wrapping_add(op.imm as u16 as u32);
            let span = write_addr8(state, bus, addr, state.r[0] as u8);
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, span)
        }
        OpKind::MovWStoreDisp => {
            let addr = state.r[n].wrapping_add((op.imm as u16 as u32) << 1);
            let span = match write_addr16(state, bus, addr, state.r[0] as u16) {
                Ok(s) => s,
                Err(()) => return raise_addr_error(state, bus, insn_pc, in_delay_slot),
            };
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, span)
        }
        OpKind::MovLStoreDisp => {
            let addr = state.r[n].wrapping_add((op.imm as u16 as u32) << 2);
            let span = match write_addr32(state, bus, addr, state.r[m]) {
                Ok(s) => s,
                Err(()) => return raise_addr_error(state, bus, insn_pc, in_delay_slot),
            };
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, span)
        }
        OpKind::MovBLoadGbr => {
            let addr = state.gbr.wrapping_add(op.imm as u16 as u32);
            state.r[0] = read_addr8(state, bus, addr) as i8 as i32 as u32;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
        }
        OpKind::MovWLoadGbr => {
            let addr = state.gbr.wrapping_add((op.imm as u16 as u32) << 1);
            let v = match read_addr16(state, bus, addr) {
                Ok(w) => w as i16 as i32 as u32,
                Err(()) => return raise_addr_error(state, bus, insn_pc, in_delay_slot),
            };
            state.r[0] = v;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
        }
        OpKind::MovLLoadGbr => {
            let addr = state.gbr.wrapping_add((op.imm as u16 as u32) << 2);
            let v = match read_addr32(state, bus, addr) {
                Ok(l) => l,
                Err(()) => return raise_addr_error(state, bus, insn_pc, in_delay_slot),
            };
            state.r[0] = v;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
        }
        OpKind::MovBStoreGbr => {
            let addr = state.gbr.wrapping_add(op.imm as u16 as u32);
            let span = write_addr8(state, bus, addr, state.r[0] as u8);
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, span)
        }
        OpKind::MovWStoreGbr => {
            let addr = state.gbr.wrapping_add((op.imm as u16 as u32) << 1);
            let span = match write_addr16(state, bus, addr, state.r[0] as u16) {
                Ok(s) => s,
                Err(()) => return raise_addr_error(state, bus, insn_pc, in_delay_slot),
            };
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, span)
        }
        OpKind::MovLStoreGbr => {
            let addr = state.gbr.wrapping_add((op.imm as u16 as u32) << 2);
            let span = match write_addr32(state, bus, addr, state.r[0]) {
                Ok(s) => s,
                Err(()) => return raise_addr_error(state, bus, insn_pc, in_delay_slot),
            };
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, span)
        }
        OpKind::MovWLoadPc => {
            let addr = insn_pc
                .wrapping_add(4)
                .wrapping_add((op.imm as u16 as u32) << 1);
            let v = match read_addr16(state, bus, addr) {
                Ok(w) => w as i16 as i32 as u32,
                Err(()) => return raise_addr_error(state, bus, insn_pc, in_delay_slot),
            };
            state.r[n] = v;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
        }
        OpKind::MovLLoadPc => {
            let addr = (insn_pc.wrapping_add(4) & !3).wrapping_add((op.imm as u16 as u32) << 2);
            let v = match read_addr32(state, bus, addr) {
                Ok(l) => l,
                Err(()) => return raise_addr_error(state, bus, insn_pc, in_delay_slot),
            };
            state.r[n] = v;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
        }
        OpKind::Mova => {
            state.r[0] = (insn_pc.wrapping_add(4) & !3).wrapping_add((op.imm as u16 as u32) << 2);
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
        }
        OpKind::Movt => {
            state.r[n] = u32::from(state.t_flag());
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
        }
        OpKind::SwapB => {
            let v = state.r[m];
            state.r[n] = (v & 0xFFFF_0000) | ((v & 0x00FF) << 8) | ((v >> 8) & 0x00FF);
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
        }
        OpKind::SwapW => {
            state.r[n] = state.r[m].rotate_left(16);
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
        }
        OpKind::Xtrct => {
            state.r[n] = ((state.r[m] & 0xFFFF) << 16) | ((state.r[n] >> 16) & 0xFFFF);
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
        }

        // ====================================================================
        // Integer Arithmetic, Multiply & Divide
        // ====================================================================
        OpKind::Add => {
            state.r[n] = state.r[n].wrapping_add(state.r[m]);
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
        }
        OpKind::AddImm => {
            state.r[n] = state.r[n].wrapping_add((op.imm as i32) as u32);
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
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
            ExecResult::normal(1, None)
        }
        OpKind::Addv => {
            let (res, ovf) = (state.r[n] as i32).overflowing_add(state.r[m] as i32);
            state.r[n] = res as u32;
            state.set_t_flag(ovf);
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
        }
        OpKind::Sub => {
            state.r[n] = state.r[n].wrapping_sub(state.r[m]);
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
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
            ExecResult::normal(1, None)
        }
        OpKind::Subv => {
            let (res, ovf) = (state.r[n] as i32).overflowing_sub(state.r[m] as i32);
            state.r[n] = res as u32;
            state.set_t_flag(ovf);
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
        }
        OpKind::Neg => {
            state.r[n] = 0u32.wrapping_sub(state.r[m]);
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
        }
        OpKind::Negc => {
            let tmp = 0u32.wrapping_sub(state.r[m]);
            let res = tmp.wrapping_sub(u32::from(state.t_flag()));
            let borrow = (0 < tmp) || (tmp < res);
            state.r[n] = res;
            state.set_t_flag(borrow);
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
        }
        OpKind::Dt => {
            let v = state.r[n].wrapping_sub(1);
            state.r[n] = v;
            state.set_t_flag(v == 0);
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
        }
        OpKind::MulL => {
            state.macl = state.r[n].wrapping_mul(state.r[m]);
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(2);
            ExecResult::normal(2, None)
        }
        OpKind::MuluW => {
            state.macl = (state.r[n] & 0xFFFF).wrapping_mul(state.r[m] & 0xFFFF);
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(2);
            ExecResult::normal(2, None)
        }
        OpKind::MulsW => {
            let a = (state.r[n] as i16) as i32;
            let b = (state.r[m] as i16) as i32;
            state.macl = a.wrapping_mul(b) as u32;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(2);
            ExecResult::normal(2, None)
        }
        OpKind::DmulsL => {
            let prod = i64::from(state.r[n] as i32) * i64::from(state.r[m] as i32);
            state.mach = (prod >> 32) as u32;
            state.macl = prod as u32;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(2);
            ExecResult::normal(2, None)
        }
        OpKind::DmuluL => {
            let prod = u64::from(state.r[n]) * u64::from(state.r[m]);
            state.mach = (prod >> 32) as u32;
            state.macl = prod as u32;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(2);
            ExecResult::normal(2, None)
        }
        OpKind::MacL => {
            let addr_m = state.r[m];
            let b = match read_addr32(state, bus, addr_m) {
                Ok(v) => i128::from(v as i32),
                Err(()) => return raise_addr_error(state, bus, insn_pc, in_delay_slot),
            };
            let addr_n = if m == n {
                addr_m.wrapping_add(4)
            } else {
                state.r[n]
            };
            let a = match read_addr32(state, bus, addr_n) {
                Ok(v) => i128::from(v as i32),
                Err(()) => return raise_addr_error(state, bus, insn_pc, in_delay_slot),
            };
            if m == n {
                state.r[n] = addr_m.wrapping_add(8);
            } else {
                state.r[m] = addr_m.wrapping_add(4);
                state.r[n] = addr_n.wrapping_add(4);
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
            state.advance_cycles(3);
            ExecResult::normal(3, None)
        }
        OpKind::MacW => {
            let addr_m = state.r[m];
            let b = match read_addr16(state, bus, addr_m) {
                Ok(v) => i64::from(v as i16),
                Err(()) => return raise_addr_error(state, bus, insn_pc, in_delay_slot),
            };
            let addr_n = if m == n {
                addr_m.wrapping_add(2)
            } else {
                state.r[n]
            };
            let a = match read_addr16(state, bus, addr_n) {
                Ok(v) => i64::from(v as i16),
                Err(()) => return raise_addr_error(state, bus, insn_pc, in_delay_slot),
            };
            if m == n {
                state.r[n] = addr_m.wrapping_add(4);
            } else {
                state.r[m] = addr_m.wrapping_add(2);
                state.r[n] = addr_n.wrapping_add(2);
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
            state.advance_cycles(3);
            ExecResult::normal(3, None)
        }
        OpKind::Div0U => {
            state.sr &= !(sr_bit::M | sr_bit::Q | sr_bit::T);
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
        }
        OpKind::Div0S => {
            let q = (state.r[n] & 0x8000_0000) != 0;
            let mf = (state.r[m] & 0x8000_0000) != 0;
            state.set_q_flag(q);
            state.set_m_flag(mf);
            state.set_t_flag(q ^ mf);
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
        }
        OpKind::Div1 => {
            // Renesas SH-2 specification: capture `tmp2 = R[m]` BEFORE shifting `R[n]`
            // so `DIV1 Rn, Rn` (m == n) uses the pre-shift divisor!
            let old_q = state.q_flag();
            let mf = state.m_flag();
            let old_t = state.t_flag();
            let rn = state.r[n];
            let tmp2 = state.r[m];

            let msb = (rn & 0x8000_0000) != 0;
            let shifted = (rn << 1) | u32::from(old_t);
            let (val, carry_or_borrow) = if old_q == mf {
                let v = shifted.wrapping_sub(tmp2);
                (v, v > shifted)
            } else {
                let v = shifted.wrapping_add(tmp2);
                (v, v < shifted)
            };
            let new_q = msb ^ carry_or_borrow ^ mf;
            state.r[n] = val;
            state.set_q_flag(new_q);
            state.set_t_flag(new_q == mf);
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
        }
        OpKind::ExtuB => {
            state.r[n] = state.r[m] & 0x0000_00FF;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
        }
        OpKind::ExtuW => {
            state.r[n] = state.r[m] & 0x0000_FFFF;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
        }
        OpKind::ExtsB => {
            state.r[n] = ((state.r[m] as i8) as i32) as u32;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
        }
        OpKind::ExtsW => {
            state.r[n] = ((state.r[m] as i16) as i32) as u32;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
        }

        // ====================================================================
        // Comparisons
        // ====================================================================
        OpKind::CmpEq => {
            state.set_t_flag(state.r[n] == state.r[m]);
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
        }
        OpKind::CmpEqImm => {
            state.set_t_flag(state.r[0] == (op.imm as i32) as u32);
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
        }
        OpKind::CmpHs => {
            state.set_t_flag(state.r[n] >= state.r[m]);
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
        }
        OpKind::CmpGe => {
            state.set_t_flag((state.r[n] as i32) >= (state.r[m] as i32));
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
        }
        OpKind::CmpHi => {
            state.set_t_flag(state.r[n] > state.r[m]);
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
        }
        OpKind::CmpGt => {
            state.set_t_flag((state.r[n] as i32) > (state.r[m] as i32));
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
        }
        OpKind::CmpPz => {
            state.set_t_flag((state.r[n] as i32) >= 0);
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
        }
        OpKind::CmpPl => {
            state.set_t_flag((state.r[n] as i32) > 0);
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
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
            ExecResult::normal(1, None)
        }

        // ====================================================================
        // Logical
        // ====================================================================
        OpKind::And => {
            state.r[n] &= state.r[m];
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
        }
        OpKind::AndImm => {
            state.r[0] &= op.imm as u16 as u32;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
        }
        OpKind::AndB => {
            let addr = state.gbr.wrapping_add(state.r[0]);
            let b = read_addr8(state, bus, addr);
            let span = write_addr8(state, bus, addr, b & (op.imm as u8));
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(3);
            ExecResult::normal(3, span)
        }
        OpKind::Or => {
            state.r[n] |= state.r[m];
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
        }
        OpKind::OrImm => {
            state.r[0] |= op.imm as u16 as u32;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
        }
        OpKind::OrB => {
            let addr = state.gbr.wrapping_add(state.r[0]);
            let b = read_addr8(state, bus, addr);
            let span = write_addr8(state, bus, addr, b | (op.imm as u8));
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(3);
            ExecResult::normal(3, span)
        }
        OpKind::Xor => {
            state.r[n] ^= state.r[m];
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
        }
        OpKind::XorImm => {
            state.r[0] ^= op.imm as u16 as u32;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
        }
        OpKind::XorB => {
            let addr = state.gbr.wrapping_add(state.r[0]);
            let b = read_addr8(state, bus, addr);
            let span = write_addr8(state, bus, addr, b ^ (op.imm as u8));
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(3);
            ExecResult::normal(3, span)
        }
        OpKind::Not => {
            state.r[n] = !state.r[m];
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
        }
        OpKind::Tst => {
            state.set_t_flag((state.r[n] & state.r[m]) == 0);
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
        }
        OpKind::TstImm => {
            state.set_t_flag((state.r[0] & (op.imm as u16 as u32)) == 0);
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
        }
        OpKind::TstB => {
            let addr = state.gbr.wrapping_add(state.r[0]);
            let b = read_addr8(state, bus, addr);
            state.set_t_flag((b & (op.imm as u8)) == 0);
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(3);
            ExecResult::normal(3, None)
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
            ExecResult::normal(1, None)
        }
        OpKind::Shlr => {
            let v = state.r[n];
            state.set_t_flag((v & 1) != 0);
            state.r[n] = v >> 1;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
        }
        OpKind::Shar => {
            let v = state.r[n];
            state.set_t_flag((v & 1) != 0);
            state.r[n] = ((v as i32) >> 1) as u32;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
        }
        OpKind::Rotl => {
            let v = state.r[n];
            state.set_t_flag((v & 0x8000_0000) != 0);
            state.r[n] = v.rotate_left(1);
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
        }
        OpKind::Rotr => {
            let v = state.r[n];
            state.set_t_flag((v & 1) != 0);
            state.r[n] = v.rotate_right(1);
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
        }
        OpKind::Rotcl => {
            let v = state.r[n];
            let old_t = u32::from(state.t_flag());
            state.set_t_flag((v & 0x8000_0000) != 0);
            state.r[n] = (v << 1) | old_t;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
        }
        OpKind::Rotcr => {
            let v = state.r[n];
            let old_t = u32::from(state.t_flag());
            state.set_t_flag((v & 1) != 0);
            state.r[n] = (v >> 1) | (old_t << 31);
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
        }
        OpKind::Shll2 => {
            state.r[n] <<= 2;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
        }
        OpKind::Shlr2 => {
            state.r[n] >>= 2;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
        }
        OpKind::Shll8 => {
            state.r[n] <<= 8;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
        }
        OpKind::Shlr8 => {
            state.r[n] >>= 8;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
        }
        OpKind::Shll16 => {
            state.r[n] <<= 16;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
        }
        OpKind::Shlr16 => {
            state.r[n] >>= 16;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
        }

        // ====================================================================
        // Branches & Flow Control (Exact SH-2 Cycle Counts)
        // ====================================================================
        OpKind::Bt => {
            let cyc = if state.t_flag() {
                let disp = ((op.imm as i32) << 1) as u32;
                state.pc = insn_pc.wrapping_add(4).wrapping_add(disp);
                3
            } else {
                state.pc = insn_pc.wrapping_add(2);
                1
            };
            state.advance_cycles(cyc);
            ExecResult::control(cyc, false)
        }
        OpKind::Bf => {
            let cyc = if !state.t_flag() {
                let disp = ((op.imm as i32) << 1) as u32;
                state.pc = insn_pc.wrapping_add(4).wrapping_add(disp);
                3
            } else {
                state.pc = insn_pc.wrapping_add(2);
                1
            };
            state.advance_cycles(cyc);
            ExecResult::control(cyc, false)
        }
        OpKind::Bts => {
            let cyc = if state.t_flag() {
                let disp = ((op.imm as i32) << 1) as u32;
                state.delay_slot_pc = insn_pc.wrapping_add(4).wrapping_add(disp);
                state.in_delay_slot = true;
                2
            } else {
                1
            };
            state.pc = insn_pc.wrapping_add(2);
            state.advance_cycles(cyc);
            ExecResult::normal(cyc, None)
        }
        OpKind::Bfs => {
            let cyc = if !state.t_flag() {
                let disp = ((op.imm as i32) << 1) as u32;
                state.delay_slot_pc = insn_pc.wrapping_add(4).wrapping_add(disp);
                state.in_delay_slot = true;
                2
            } else {
                1
            };
            state.pc = insn_pc.wrapping_add(2);
            state.advance_cycles(cyc);
            ExecResult::normal(cyc, None)
        }
        OpKind::Bra => {
            let disp = ((op.imm as i32) << 1) as u32;
            state.delay_slot_pc = insn_pc.wrapping_add(4).wrapping_add(disp);
            state.in_delay_slot = true;
            state.pc = insn_pc.wrapping_add(2);
            state.advance_cycles(2);
            ExecResult::normal(2, None)
        }
        OpKind::Bsr => {
            let disp = ((op.imm as i32) << 1) as u32;
            let ret = insn_pc.wrapping_add(4);
            state.pr = ret;
            state.delay_slot_pc = ret.wrapping_add(disp);
            state.in_delay_slot = true;
            state.pc = insn_pc.wrapping_add(2);
            state.advance_cycles(2);
            ExecResult::normal(2, None)
        }
        OpKind::Braf => {
            state.delay_slot_pc = insn_pc.wrapping_add(4).wrapping_add(state.r[n]);
            state.in_delay_slot = true;
            state.pc = insn_pc.wrapping_add(2);
            state.advance_cycles(2);
            ExecResult::normal(2, None)
        }
        OpKind::Bsrf => {
            let ret = insn_pc.wrapping_add(4);
            let target = ret.wrapping_add(state.r[n]);
            state.pr = ret;
            state.delay_slot_pc = target;
            state.in_delay_slot = true;
            state.pc = insn_pc.wrapping_add(2);
            state.advance_cycles(2);
            ExecResult::normal(2, None)
        }
        OpKind::Jmp => {
            state.delay_slot_pc = state.r[n];
            state.in_delay_slot = true;
            state.pc = insn_pc.wrapping_add(2);
            state.advance_cycles(2);
            ExecResult::normal(2, None)
        }
        OpKind::Jsr => {
            let target = state.r[n];
            state.pr = insn_pc.wrapping_add(4);
            state.delay_slot_pc = target;
            state.in_delay_slot = true;
            state.pc = insn_pc.wrapping_add(2);
            state.advance_cycles(2);
            ExecResult::normal(2, None)
        }
        OpKind::Rts => {
            state.delay_slot_pc = state.pr;
            state.in_delay_slot = true;
            state.pc = insn_pc.wrapping_add(2);
            state.advance_cycles(2);
            ExecResult::normal(2, None)
        }
        OpKind::Rte => {
            // SH-2 RTE: pop PC and SR from stack, then commit popped SR AFTER
            // the delay-slot instruction fetches and executes!
            let sp = state.r[15];
            let Ok(new_pc) = read_addr32(state, bus, sp) else {
                return raise_addr_error(state, bus, insn_pc, false);
            };
            let Ok(new_sr) = read_addr32(state, bus, sp.wrapping_add(4)) else {
                return raise_addr_error(state, bus, insn_pc, false);
            };
            state.r[15] = sp.wrapping_add(8);
            state.delay_slot_pc = new_pc;
            state.in_delay_slot = true;
            state.rte_pending_sr = Some(new_sr & sr_bit::VALID_MASK);
            state.pc = insn_pc.wrapping_add(2);
            state.advance_cycles(4);
            ExecResult::normal(4, None)
        }
        OpKind::Trapa => {
            let vector = (op.imm as u16) as u8;
            let span = state.enter_exception(bus, vector, insn_pc.wrapping_add(2), None);
            state.advance_cycles(8);
            ExecResult::control_store(8, span)
        }
        OpKind::Sleep => {
            state.sleeping = true;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(3);
            ExecResult::control(3, false)
        }

        // ====================================================================
        // System & Control
        // ====================================================================
        OpKind::Nop => {
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
        }
        OpKind::Clrt => {
            state.set_t_flag(false);
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
        }
        OpKind::Sett => {
            state.set_t_flag(true);
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
        }
        OpKind::Clrmac => {
            state.mach = 0;
            state.macl = 0;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
        }
        OpKind::TasB => {
            // SH7604 atomic Test-and-Set: bypasses CPU cache directly to external bus
            // (also supports 2 KiB Scratchpad RAM `0xC000_0000..=0xDFFF_FFFF`).
            let addr = state.r[n];
            let (b, span) = match addr >> 29 {
                0 | 1 => {
                    let p = addr & 0x1FFF_FFFF;
                    let v = bus.read8(p);
                    bus.write8(p, v | 0x80);
                    (v, Some(StoreSpan::single(p, 1)))
                }
                6 => {
                    let off = addr & 0xFFF;
                    let v = state.cache.data_array_read8(off);
                    state.cache.data_array_write8(off, v | 0x80);
                    (v, Some(StoreSpan::single(0xC000_0000 | off, 1)))
                }
                _ => {
                    let v = read_addr8(state, bus, addr);
                    let s = write_addr8(state, bus, addr, v | 0x80);
                    (v, s)
                }
            };
            state.set_t_flag(b == 0);
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(4);
            ExecResult::normal(4, span)
        }
        OpKind::Stc => {
            state.r[n] = match op.m {
                ctrl_reg::SR => state.sr & sr_bit::VALID_MASK,
                ctrl_reg::GBR => state.gbr,
                ctrl_reg::VBR => state.vbr,
                _ => return raise_illegal(state, bus, insn_pc, in_delay_slot),
            };
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
        }
        OpKind::StcL => {
            let val = match op.m {
                ctrl_reg::SR => state.sr & sr_bit::VALID_MASK,
                ctrl_reg::GBR => state.gbr,
                ctrl_reg::VBR => state.vbr,
                _ => return raise_illegal(state, bus, insn_pc, in_delay_slot),
            };
            let addr = state.r[n].wrapping_sub(4);
            let span = match write_addr32(state, bus, addr, val) {
                Ok(s) => s,
                Err(()) => return raise_addr_error(state, bus, insn_pc, in_delay_slot),
            };
            state.r[n] = addr;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(2);
            ExecResult::normal(2, span)
        }
        OpKind::Ldc => {
            let val = state.r[m];
            let breaks = match op.n {
                ctrl_reg::SR => {
                    state.set_sr(val);
                    true
                }
                ctrl_reg::GBR => {
                    state.gbr = val;
                    false
                }
                ctrl_reg::VBR => {
                    state.vbr = val;
                    false
                }
                _ => return raise_illegal(state, bus, insn_pc, in_delay_slot),
            };
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            if breaks {
                ExecResult::control(1, false)
            } else {
                ExecResult::normal(1, None)
            }
        }
        OpKind::LdcL => {
            let addr = state.r[m];
            let val = match read_addr32(state, bus, addr) {
                Ok(v) => v,
                Err(()) => return raise_addr_error(state, bus, insn_pc, in_delay_slot),
            };
            let breaks = match op.n {
                ctrl_reg::SR => {
                    state.set_sr(val);
                    true
                }
                ctrl_reg::GBR => {
                    state.gbr = val;
                    false
                }
                ctrl_reg::VBR => {
                    state.vbr = val;
                    false
                }
                _ => return raise_illegal(state, bus, insn_pc, in_delay_slot),
            };
            state.r[m] = addr.wrapping_add(4);
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(3);
            if breaks {
                ExecResult::control(3, false)
            } else {
                ExecResult::normal(3, None)
            }
        }
        OpKind::Sts => {
            state.r[n] = match op.m {
                sys_reg::MACH => state.mach,
                sys_reg::MACL => state.macl,
                sys_reg::PR => state.pr,
                _ => return raise_illegal(state, bus, insn_pc, in_delay_slot),
            };
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
        }
        OpKind::StsL => {
            let val = match op.m {
                sys_reg::MACH => state.mach,
                sys_reg::MACL => state.macl,
                sys_reg::PR => state.pr,
                _ => return raise_illegal(state, bus, insn_pc, in_delay_slot),
            };
            let addr = state.r[n].wrapping_sub(4);
            let span = match write_addr32(state, bus, addr, val) {
                Ok(s) => s,
                Err(()) => return raise_addr_error(state, bus, insn_pc, in_delay_slot),
            };
            state.r[n] = addr;
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(2);
            ExecResult::normal(2, span)
        }
        OpKind::Lds => {
            let val = state.r[m];
            match op.n {
                sys_reg::MACH => state.mach = val,
                sys_reg::MACL => state.macl = val,
                sys_reg::PR => state.pr = val,
                _ => return raise_illegal(state, bus, insn_pc, in_delay_slot),
            }
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
        }
        OpKind::LdsL => {
            let addr = state.r[m];
            let val = match read_addr32(state, bus, addr) {
                Ok(v) => v,
                Err(()) => return raise_addr_error(state, bus, insn_pc, in_delay_slot),
            };
            match op.n {
                sys_reg::MACH => state.mach = val,
                sys_reg::MACL => state.macl = val,
                sys_reg::PR => state.pr = val,
                _ => return raise_illegal(state, bus, insn_pc, in_delay_slot),
            }
            state.r[m] = addr.wrapping_add(4);
            finish_insn(state, insn_pc, in_delay_slot);
            state.advance_cycles(1);
            ExecResult::normal(1, None)
        }
        OpKind::Illegal => raise_illegal(state, bus, insn_pc, in_delay_slot),
    }
}
