// SPDX-License-Identifier: MIT
//! Motorola 68000 integer, BCD, multiply/divide, and shift/rotate ALU operations.
//!
//! All flag calculations (`X`, `N`, `Z`, `V`, `C`) follow exact Motorola 68000
//! hardware behavior, including undocumented `ABCD`/`SBCD`/`NBCD` `N`/`V`/`C`/`X`
//! rules, `MULU`/`MULS` bit-transition cycle counts, and `DIVU`/`DIVS` overflow
//! flags and exact microcode cycle counts.

use crate::decode::Size;
use crate::sr;

/// Result of an ALU operation returning a masked value and updated CCR (`XNZVC`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct AluResult {
    /// Result value masked to the operation width.
    pub value: u32,
    /// Updated lower 5 bits of SR (`XNZVC`).
    pub ccr: u16,
}

/// Result of `DIVU` or `DIVS` (either normal quotient/remainder, overflow, or div-by-zero).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum DivResult {
    /// Normal completion: `dn = (remainder << 16) | quotient`, updated CCR, and instruction cycles.
    Ok { dn: u32, ccr: u16, cycles: u32 },
    /// Quotient overflow: `Dn` unchanged, `V=1, N=1, Z=0, C=0` (`X` unchanged), and cycles.
    Overflow { ccr: u16, cycles: u32 },
    /// Division by zero: triggers vector 5 trap (`N=0, Z=0, V=0, C=0`, `X` unchanged).
    ZeroDivide { ccr: u16 },
}

/// Shift/rotate operation kind (encoded in bits 4..3 for register or 10..9 for memory).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum ShiftKind {
    /// Arithmetic shift (`ASL`/`ASR`).
    Arith = 0,
    /// Logical shift (`LSL`/`LSR`).
    Logic = 1,
    /// Rotate with extend (`ROXL`/`ROXR`).
    RotX = 2,
    /// Rotate without extend (`ROL`/`ROR`).
    Rot = 3,
}

impl ShiftKind {
    /// Decode 2-bit shift/rotate kind.
    #[inline]
    pub const fn from_bits(bits: u16) -> Self {
        match bits & 3 {
            0 => Self::Arith,
            1 => Self::Logic,
            2 => Self::RotX,
            _ => Self::Rot,
        }
    }
}

/// Compute `N` and `Z` flags for `val` of width `size`, clearing `V` and `C` while preserving `X`.
#[inline]
pub const fn nz_flags(val: u32, size: Size, old_ccr: u16) -> u16 {
    let masked = val & size.mask();
    let mut ccr = old_ccr & sr::X;
    if (masked & size.sign_bit()) != 0 {
        ccr |= sr::N;
    }
    if masked == 0 {
        ccr |= sr::Z;
    }
    ccr
}

/// Binary addition: `dst + src` (`ADD`, `ADDI`, `ADDQ`). Sets `X, N, Z, V, C`.
#[inline]
pub const fn add(dst: u32, src: u32, size: Size) -> AluResult {
    let mask = size.mask();
    let sign = size.sign_bit();
    let s = src & mask;
    let d = dst & mask;
    let sum = (d as u64) + (s as u64);
    let res = (sum as u32) & mask;
    let carry = sum > (mask as u64);
    let overflow = ((!(d ^ s) & (d ^ res)) & sign) != 0;

    let mut ccr = 0u16;
    if carry {
        ccr |= sr::C | sr::X;
    }
    if overflow {
        ccr |= sr::V;
    }
    if res == 0 {
        ccr |= sr::Z;
    }
    if (res & sign) != 0 {
        ccr |= sr::N;
    }
    AluResult { value: res, ccr }
}

/// Extended addition: `dst + src + X` (`ADDX`). `Z` is cleared if non-zero, else unchanged.
#[inline]
pub const fn addx(dst: u32, src: u32, size: Size, old_ccr: u16) -> AluResult {
    let mask = size.mask();
    let sign = size.sign_bit();
    let s = src & mask;
    let d = dst & mask;
    let x = if (old_ccr & sr::X) != 0 { 1u64 } else { 0u64 };
    let sum = (d as u64) + (s as u64) + x;
    let res = (sum as u32) & mask;
    let carry = sum > (mask as u64);
    let overflow = ((!(d ^ s) & (d ^ res)) & sign) != 0;

    let mut ccr = 0u16;
    if carry {
        ccr |= sr::C | sr::X;
    }
    if overflow {
        ccr |= sr::V;
    }
    if res == 0 {
        ccr |= old_ccr & sr::Z;
    }
    if (res & sign) != 0 {
        ccr |= sr::N;
    }
    AluResult { value: res, ccr }
}

/// Binary subtraction: `dst - src` (`SUB`, `SUBI`, `SUBQ`). Sets `X, N, Z, V, C`.
#[inline]
pub const fn sub(dst: u32, src: u32, size: Size) -> AluResult {
    let mask = size.mask();
    let sign = size.sign_bit();
    let s = src & mask;
    let d = dst & mask;
    let diff = (d as u64).wrapping_sub(s as u64);
    let res = (diff as u32) & mask;
    let borrow = s > d;
    let overflow = (((d ^ s) & (d ^ res)) & sign) != 0;

    let mut ccr = 0u16;
    if borrow {
        ccr |= sr::C | sr::X;
    }
    if overflow {
        ccr |= sr::V;
    }
    if res == 0 {
        ccr |= sr::Z;
    }
    if (res & sign) != 0 {
        ccr |= sr::N;
    }
    AluResult { value: res, ccr }
}

/// Compare: `dst - src` (`CMP`, `CMPA`, `CMPI`, `CMPM`). Sets `N, Z, V, C`; preserves `X`.
#[inline]
pub const fn cmp(dst: u32, src: u32, size: Size, old_ccr: u16) -> u16 {
    let r = sub(dst, src, size);
    (r.ccr & !sr::X) | (old_ccr & sr::X)
}

/// Extended subtraction: `dst - src - X` (`SUBX`, `NEGX`). `Z` is cleared if non-zero, else unchanged.
#[inline]
pub const fn subx(dst: u32, src: u32, size: Size, old_ccr: u16) -> AluResult {
    let mask = size.mask();
    let sign = size.sign_bit();
    let s = src & mask;
    let d = dst & mask;
    let x = if (old_ccr & sr::X) != 0 { 1u64 } else { 0u64 };
    let total_sub = (s as u64) + x;
    let diff = (d as u64).wrapping_sub(total_sub);
    let res = (diff as u32) & mask;
    let borrow = total_sub > (d as u64);
    let overflow = (((d ^ s) & (d ^ res)) & sign) != 0;

    let mut ccr = 0u16;
    if borrow {
        ccr |= sr::C | sr::X;
    }
    if overflow {
        ccr |= sr::V;
    }
    if res == 0 {
        ccr |= old_ccr & sr::Z;
    }
    if (res & sign) != 0 {
        ccr |= sr::N;
    }
    AluResult { value: res, ccr }
}

/// Two's complement negation: `0 - dst` (`NEG`). Sets `X, N, Z, V, C`.
#[inline]
pub const fn neg(dst: u32, size: Size) -> AluResult {
    sub(0, dst, size)
}

/// Negate with extend: `0 - dst - X` (`NEGX`).
#[inline]
pub const fn negx(dst: u32, size: Size, old_ccr: u16) -> AluResult {
    subx(0, dst, size, old_ccr)
}

/// Exact Motorola 68000 `ABCD`: `dst + src + X` (packed 2-digit BCD).
///
/// Implements exact MC68000 2-pass ALU behavior for all 131,072 `(dst, src, X)` inputs,
/// including undocumented `N` and `V` (`(!ss & res) & 0x80`) flags and sticky `Z`.
#[inline]
pub const fn abcd(dst: u8, src: u8, old_ccr: u16) -> AluResult {
    let x = if (old_ccr & sr::X) != 0 { 1u16 } else { 0u16 };
    let uncorrected = (dst as u16) + (src as u16) + x;
    let ss = uncorrected as u8;
    let lo_corr = if ((dst & 0x0F) as u16) + ((src & 0x0F) as u16) + x > 9 {
        0x06u16
    } else {
        0u16
    };
    let hi_corr = if uncorrected + lo_corr > 0x9F {
        0x60u16
    } else {
        0u16
    };
    let corf = lo_corr + hi_corr;
    let res16 = (ss as u16) + corf;
    let res = res16 as u8;

    let carry = (uncorrected > 0xFF) || (res16 > 0xFF);
    let overflow = ((!ss) & res & 0x80) != 0;

    let mut ccr = 0u16;
    if carry {
        ccr |= sr::C | sr::X;
    }
    if overflow {
        ccr |= sr::V;
    }
    if res == 0 {
        ccr |= old_ccr & sr::Z;
    }
    if (res & 0x80) != 0 {
        ccr |= sr::N;
    }
    AluResult {
        value: res as u32,
        ccr,
    }
}

/// Exact Motorola 68000 `SBCD`: `dst - src - X` (packed 2-digit BCD).
///
/// Implements exact MC68000 2-pass ALU behavior for all 131,072 `(dst, src, X)` inputs,
/// including undocumented `N` and `V` (`(ss & !res) & 0x80`) flags, borrow propagation
/// from the `-0x06` correction pass, and sticky `Z`.
#[inline]
pub const fn sbcd(dst: u8, src: u8, old_ccr: u16) -> AluResult {
    let x = if (old_ccr & sr::X) != 0 { 1i16 } else { 0i16 };
    let diff = (dst as i16) - (src as i16) - x;
    let ss = diff as u8;
    let b_lo = ((dst & 0x0F) as i16) - ((src & 0x0F) as i16) - x < 0;
    let b_hi = diff < 0;

    let corf = (if b_lo { 0x06i16 } else { 0 }) + (if b_hi { 0x60i16 } else { 0 });
    let res_i16 = (ss as i16) - corf;
    let res = res_i16 as u8;

    let borrow = b_hi || (res_i16 < 0);
    let overflow = (ss & (!res) & 0x80) != 0;

    let mut ccr = 0u16;
    if borrow {
        ccr |= sr::C | sr::X;
    }
    if overflow {
        ccr |= sr::V;
    }
    if res == 0 {
        ccr |= old_ccr & sr::Z;
    }
    if (res & 0x80) != 0 {
        ccr |= sr::N;
    }
    AluResult {
        value: res as u32,
        ccr,
    }
}

/// Exact Motorola 68000 `NBCD`: `0 - dst - X` (packed 2-digit BCD).
#[inline]
pub const fn nbcd(dst: u8, old_ccr: u16) -> AluResult {
    sbcd(0, dst, old_ccr)
}

/// Unsigned 16×16→32 multiply (`MULU.W`): returns `(product, ccr, base_cycles)`.
///
/// Exact Motorola 68000 cycle count: `38 + 2 * popcount(src)` (excluding EA cycles).
#[inline]
pub const fn mulu(dn: u32, src: u16, old_ccr: u16) -> (u32, u16, u32) {
    let prod = (dn & 0xFFFF) * (src as u32);
    let ccr = nz_flags(prod, Size::Long, old_ccr);
    let cycles = 38 + 2 * src.count_ones();
    (prod, ccr, cycles)
}

/// Signed 16×16→32 multiply (`MULS.W`): returns `(product, ccr, base_cycles)`.
///
/// Exact Motorola 68000 Booth recoding cycle count: `38 + 2 * transitions(src, 0)` (excluding EA).
#[inline]
pub const fn muls(dn: u32, src: u16, old_ccr: u16) -> (u32, u16, u32) {
    let a = (dn as i16) as i32;
    let b = (src as i16) as i32;
    let prod = a.wrapping_mul(b) as u32;
    let ccr = nz_flags(prod, Size::Long, old_ccr);
    let v = src as u32;
    let transitions = ((v ^ (v << 1)) & 0xFFFF).count_ones();
    let cycles = 38 + 2 * transitions;
    (prod, ccr, cycles)
}

/// Unsigned 32÷16→(16 rem, 16 quot) divide (`DIVU.W`) with exact MC68000 timing & flags.
pub const fn divu(dividend: u32, divisor: u16, old_ccr: u16) -> DivResult {
    let x = old_ccr & sr::X;
    if divisor == 0 {
        return DivResult::ZeroDivide { ccr: x };
    }
    let div32 = divisor as u32;
    if (dividend >> 16) >= div32 {
        // Real MC68000 silicon sets V=1, N=1, Z=0, C=0 on DIVU overflow (10 base cycles).
        return DivResult::Overflow {
            ccr: x | sr::V | sr::N,
            cycles: 10,
        };
    }

    let quot = (dividend / div32) as u16;
    let rem = (dividend % div32) as u16;
    let dn = ((rem as u32) << 16) | (quot as u32);
    let ccr = nz_flags(quot as u32, Size::Word, old_ccr);

    // Exact MC68000 restoring-division cycle timing (76..136 base cycles).
    let hdivisor = div32 << 16;
    let mut work = dividend;
    let mut cycles = 76u32;
    let mut i = 0;
    while i < 15 {
        let old_msb = (work & 0x8000_0000) != 0;
        work <<= 1;
        if old_msb {
            work = work.wrapping_sub(hdivisor);
        } else if work >= hdivisor {
            work = work.wrapping_sub(hdivisor);
            cycles += 2;
        } else {
            cycles += 4;
        }
        i += 1;
    }

    DivResult::Ok { dn, ccr, cycles }
}

/// Signed 32÷16→(16 rem, 16 quot) divide (`DIVS.W`) with exact MC68000 timing & flags.
pub const fn divs(dividend: u32, divisor: u16, old_ccr: u16) -> DivResult {
    let x = old_ccr & sr::X;
    if divisor == 0 {
        return DivResult::ZeroDivide { ccr: x };
    }

    let dvd_s = dividend as i32;
    let dvs_s = (divisor as i16) as i32;
    let abs_dvd = dvd_s.unsigned_abs();
    let abs_dvs = dvs_s.unsigned_abs();

    // Early overflow check before division loop.
    if (abs_dvd >> 16) >= abs_dvs {
        let cycles = if dvd_s < 0 { 18 } else { 16 };
        return DivResult::Overflow {
            ccr: x | sr::V | sr::N,
            cycles,
        };
    }

    let quot64 = (dvd_s as i64) / (dvs_s as i64);
    let rem64 = (dvd_s as i64) % (dvs_s as i64);
    let abs_quot = abs_dvd / abs_dvs;

    // Exact MC68000 DIVS microcode cycle calculation (120..156 base cycles).
    let mut mcycles = 6u32;
    if dvd_s < 0 {
        mcycles += 1;
    }
    mcycles += 55;
    if dvs_s >= 0 {
        if dvd_s >= 0 {
            mcycles -= 1;
        } else {
            mcycles += 1;
        }
    }
    let mut q = (abs_quot as u16) << 1;
    let mut i = 0;
    while i < 15 {
        if (q & 0x8000) == 0 {
            mcycles += 1;
        }
        q <<= 1;
        i += 1;
    }
    let cycles = mcycles * 2;

    if quot64 < -32768 || quot64 > 32767 {
        // Late overflow (e.g., +32768 when dividend/divisor have same sign).
        return DivResult::Overflow {
            ccr: x | sr::V | sr::N,
            cycles,
        };
    }

    let quot = (quot64 as i16) as u16;
    let rem = (rem64 as i16) as u16;
    let dn = ((rem as u32) << 16) | (quot as u32);
    let ccr = nz_flags(quot as u32, Size::Word, old_ccr);

    DivResult::Ok { dn, ccr, cycles }
}

/// Shift or rotate `val` of width `size` by `count` (`0..=63`) in `left` (`true`) or right (`false`).
///
/// Implements exact Motorola 68000 flag rules for `ASL`/`ASR`/`LSL`/`LSR`/`ROL`/`ROR`/`ROXL`/`ROXR`,
/// including `count == 0` (`ROXL`/`ROXR` copies `X` to `C`, all others clear `C`), `ASL` sticky MSB
/// change `V` flag, and `count > width` behavior.
pub const fn shift_rotate(
    kind: ShiftKind,
    left: bool,
    val: u32,
    size: Size,
    count: u32,
    old_ccr: u16,
) -> AluResult {
    let mask = size.mask();
    let sign = size.sign_bit();
    let bits = size.bits();
    let mut v = val & mask;
    let old_x = (old_ccr & sr::X) != 0;

    if count == 0 {
        let mut ccr = old_ccr & sr::X;
        if (v & sign) != 0 {
            ccr |= sr::N;
        }
        if v == 0 {
            ccr |= sr::Z;
        }
        if matches!(kind, ShiftKind::RotX) && old_x {
            ccr |= sr::C;
        }
        return AluResult { value: v, ccr };
    }

    let mut x = old_x;
    let mut c = false;
    let mut overflow = false;

    match (kind, left) {
        (ShiftKind::Arith, true) => {
            // ASL: V is set if MSB changes at any point during the shift.
            let mut i = 0;
            while i < count {
                let old_msb = (v & sign) != 0;
                c = old_msb;
                x = old_msb;
                v = (v << 1) & mask;
                let new_msb = (v & sign) != 0;
                if new_msb != old_msb {
                    overflow = true;
                }
                i += 1;
            }
        }
        (ShiftKind::Arith, false) => {
            // ASR: sign bit replicated; V always 0.
            let sign_fill = v & sign;
            let mut i = 0;
            while i < count {
                let lsb = (v & 1) != 0;
                c = lsb;
                x = lsb;
                v = (v >> 1) | sign_fill;
                i += 1;
            }
        }
        (ShiftKind::Logic, true) => {
            // LSL
            let mut i = 0;
            while i < count {
                let msb = (v & sign) != 0;
                c = msb;
                x = msb;
                v = (v << 1) & mask;
                i += 1;
            }
        }
        (ShiftKind::Logic, false) => {
            // LSR
            let mut i = 0;
            while i < count {
                let lsb = (v & 1) != 0;
                c = lsb;
                x = lsb;
                v >>= 1;
                i += 1;
            }
        }
        (ShiftKind::Rot, true) => {
            // ROL: X unchanged, C = last bit shifted out.
            let mut i = 0;
            while i < count {
                let msb = (v & sign) != 0;
                c = msb;
                v = ((v << 1) & mask) | (msb as u32);
                i += 1;
            }
        }
        (ShiftKind::Rot, false) => {
            // ROR: X unchanged, C = last bit shifted out.
            let mut i = 0;
            while i < count {
                let lsb = (v & 1) != 0;
                c = lsb;
                v = (v >> 1) | if lsb { sign } else { 0 };
                i += 1;
            }
        }
        (ShiftKind::RotX, true) => {
            // ROXL: (bits + 1)-bit rotate through X.
            let effective = count % (bits + 1);
            let mut i = 0;
            while i < effective {
                let msb = (v & sign) != 0;
                v = ((v << 1) & mask) | (x as u32);
                x = msb;
                i += 1;
            }
            c = x;
        }
        (ShiftKind::RotX, false) => {
            // ROXR: (bits + 1)-bit rotate through X.
            let effective = count % (bits + 1);
            let mut i = 0;
            while i < effective {
                let lsb = (v & 1) != 0;
                v = (v >> 1) | if x { sign } else { 0 };
                x = lsb;
                i += 1;
            }
            c = x;
        }
    }

    let mut ccr = 0u16;
    if x {
        ccr |= sr::X;
    }
    if (v & sign) != 0 {
        ccr |= sr::N;
    }
    if v == 0 {
        ccr |= sr::Z;
    }
    if overflow {
        ccr |= sr::V;
    }
    if c {
        ccr |= sr::C;
    }
    AluResult { value: v, ccr }
}
