// SPDX-License-Identifier: MIT
//! Pure 8/16/32-bit ALU, multiply/divide, shift/rotate, BCD, and bit-search helpers
//! for the Toshiba TLCS-900/H CPU core.

use crate::flags;
use crate::regs::Width;

/// Return `true` if `val` has even parity across its lowest `width` bits.
#[inline]
pub const fn even_parity(width: Width, val: u32) -> bool {
    let masked = match width {
        Width::Byte => val & 0xFF,
        Width::Word => val & 0xFFFF,
        Width::Long => val,
    };
    (masked.count_ones() & 1) == 0
}

/// Mask `val` to the bit width of `width`.
#[inline]
pub const fn mask_width(width: Width, val: u32) -> u32 {
    match width {
        Width::Byte => val & 0xFF,
        Width::Word => val & 0xFFFF,
        Width::Long => val,
    }
}

/// Sign bit mask for `width`.
#[inline]
const fn sign_bit(width: Width) -> u32 {
    match width {
        Width::Byte => 0x80,
        Width::Word => 0x8000,
        Width::Long => 0x8000_0000,
    }
}

/// Half-carry toggle bit mask for `width` (bit 4 for 8-bit, bit 12 for 16-bit, bit 28 for 32-bit).
#[inline]
const fn half_carry_bit(width: Width) -> u32 {
    match width {
        Width::Byte => 0x10,
        Width::Word => 0x1000,
        Width::Long => 0x1000_0000,
    }
}

/// `ADD` / `ADC` (8/16/32-bit). Updates `S, Z, H, V, N=0, C`.
#[inline]
pub const fn add_with_carry(width: Width, a: u32, b: u32, carry_in: bool) -> (u32, u8) {
    let a = mask_width(width, a);
    let b = mask_width(width, b);
    let cin = carry_in as u64;
    let sum64 = (a as u64) + (b as u64) + cin;
    let res = mask_width(width, sum64 as u32);
    let sign = sign_bit(width);
    let mut f = 0u8;
    if (res & sign) != 0 {
        f |= flags::S;
    }
    if res == 0 {
        f |= flags::Z;
    }
    if ((a ^ b ^ res) & half_carry_bit(width)) != 0 {
        f |= flags::H;
    }
    if ((!(a ^ b) & (a ^ res)) & sign) != 0 {
        f |= flags::V;
    }
    let carry_out = match width {
        Width::Byte => sum64 > 0xFF,
        Width::Word => sum64 > 0xFFFF,
        Width::Long => sum64 > 0xFFFF_FFFF,
    };
    if carry_out {
        f |= flags::C;
    }
    (res, f)
}

/// `SUB` / `SBC` / `CP` (8/16/32-bit). Updates `S, Z, H, V, N=1, C`.
#[inline]
pub const fn sub_with_borrow(width: Width, a: u32, b: u32, borrow_in: bool) -> (u32, u8) {
    let a = mask_width(width, a);
    let b = mask_width(width, b);
    let bin = borrow_in as u64;
    let diff64 = (a as u64).wrapping_sub((b as u64) + bin);
    let res = mask_width(width, diff64 as u32);
    let sign = sign_bit(width);
    let mut f = flags::N;
    if (res & sign) != 0 {
        f |= flags::S;
    }
    if res == 0 {
        f |= flags::Z;
    }
    if ((a ^ b ^ res) & half_carry_bit(width)) != 0 {
        f |= flags::H;
    }
    if (((a ^ b) & (a ^ res)) & sign) != 0 {
        f |= flags::V;
    }
    if (a as u64) < (b as u64) + bin {
        f |= flags::C;
    }
    (res, f)
}

/// `INC #3, dst` returning `(result, new_flags)` while preserving `C`.
/// Callers omit flag update for 16-bit and 32-bit register destinations per TLCS-900/H rules.
#[inline]
pub const fn inc_flags(width: Width, a: u32, step: u32, old_flags: u8) -> (u32, u8) {
    let (res, f) = add_with_carry(width, a, step, false);
    let preserved_c = old_flags & flags::C;
    (res, (f & !flags::C) | preserved_c)
}

/// `DEC #3, dst` returning `(result, new_flags)` while preserving `C`.
/// Callers omit flag update for 16-bit and 32-bit register destinations per TLCS-900/H rules.
#[inline]
pub const fn dec_flags(width: Width, a: u32, step: u32, old_flags: u8) -> (u32, u8) {
    let (res, f) = sub_with_borrow(width, a, step, false);
    let preserved_c = old_flags & flags::C;
    (res, (f & !flags::C) | preserved_c)
}

/// `AND` (8/16/32-bit). Sets `S, Z, H=1, V=parity, N=0, C=0`.
#[inline]
pub const fn logic_and(width: Width, a: u32, b: u32) -> (u32, u8) {
    let res = mask_width(width, a & b);
    let mut f = flags::H;
    if (res & sign_bit(width)) != 0 {
        f |= flags::S;
    }
    if res == 0 {
        f |= flags::Z;
    }
    if even_parity(width, res) {
        f |= flags::V;
    }
    (res, f)
}

/// `XOR` (8/16/32-bit). Sets `S, Z, H=0, V=parity, N=0, C=0`.
#[inline]
pub const fn logic_xor(width: Width, a: u32, b: u32) -> (u32, u8) {
    let res = mask_width(width, a ^ b);
    let mut f = 0u8;
    if (res & sign_bit(width)) != 0 {
        f |= flags::S;
    }
    if res == 0 {
        f |= flags::Z;
    }
    if even_parity(width, res) {
        f |= flags::V;
    }
    (res, f)
}

/// `OR` (8/16/32-bit). Sets `S, Z, H=0, V=parity, N=0, C=0`.
#[inline]
pub const fn logic_or(width: Width, a: u32, b: u32) -> (u32, u8) {
    let res = mask_width(width, a | b);
    let mut f = 0u8;
    if (res & sign_bit(width)) != 0 {
        f |= flags::S;
    }
    if res == 0 {
        f |= flags::Z;
    }
    if even_parity(width, res) {
        f |= flags::V;
    }
    (res, f)
}

/// `CPL` (bitwise complement). Sets `H=1, N=1`, leaves `S, Z, V, C` unchanged.
#[inline]
pub const fn cpl(width: Width, a: u32, old_flags: u8) -> (u32, u8) {
    (mask_width(width, !a), old_flags | flags::H | flags::N)
}

/// `NEG` (`0 - a`). Sets `S, Z, H, V, N=1, C`.
#[inline]
pub const fn neg(width: Width, a: u32) -> (u32, u8) {
    sub_with_borrow(width, 0, a, false)
}

/// `DAA` (8-bit Decimal Adjust Accumulator / register).
/// Preserves `N`, updates `S, Z, H, V(parity), C`.
#[inline]
pub const fn daa(a: u8, old_flags: u8) -> (u8, u8) {
    let old_n = (old_flags & flags::N) != 0;
    let old_c = (old_flags & flags::C) != 0;
    let old_h = (old_flags & flags::H) != 0;

    let mut corr = 0u8;
    let mut new_c = old_c;
    if old_h || (a & 0x0F) > 9 {
        corr |= 0x06;
    }
    if old_c || a > 0x99 {
        corr |= 0x60;
        new_c = true;
    }

    let res = if old_n {
        a.wrapping_sub(corr)
    } else {
        a.wrapping_add(corr)
    };

    let mut f = old_flags & flags::N;
    if (res & 0x80) != 0 {
        f |= flags::S;
    }
    if res == 0 {
        f |= flags::Z;
    }
    if ((a ^ res) & 0x10) != 0 {
        f |= flags::H;
    }
    if (res.count_ones() & 1) == 0 {
        f |= flags::V;
    }
    if new_c {
        f |= flags::C;
    }
    (res, f)
}

/// Shift/rotate operation kind (`0..=7` matching sub-opcodes `0x78..=0x7F`, `0xE8..=0xEF`, `0xF8..=0xFF`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ShiftOp {
    Rlc = 0,
    Rrc = 1,
    Rl = 2,
    Rr = 3,
    Sla = 4,
    Sra = 5,
    Sll = 6,
    Srl = 7,
}

impl ShiftOp {
    /// Decode low 3 bits (`0..=7`) into a [`ShiftOp`].
    #[inline]
    pub const fn from_low3(v: u8) -> Self {
        match v & 7 {
            0 => Self::Rlc,
            1 => Self::Rrc,
            2 => Self::Rl,
            3 => Self::Rr,
            4 => Self::Sla,
            5 => Self::Sra,
            6 => Self::Sll,
            _ => Self::Srl,
        }
    }
}

/// Perform `count` (`1..=16`) single-bit shift/rotate steps on an 8/16/32-bit operand.
/// Updates `S, Z, H=0, V=even_parity, N=0, C=last_bit_out`.
pub fn shift_rotate(op: ShiftOp, width: Width, val: u32, count: u8, old_flags: u8) -> (u32, u8) {
    let bits = width.bits();
    let msb_shift = bits - 1;
    let msb_mask = 1u32 << msb_shift;
    let mask = mask_width(width, u32::MAX);

    let mut v = val & mask;
    let mut c = (old_flags & flags::C) != 0;
    let steps = if count == 0 { 16 } else { count };

    for _ in 0..steps {
        match op {
            ShiftOp::Rlc => {
                let out = (v & msb_mask) != 0;
                v = ((v << 1) | u32::from(out)) & mask;
                c = out;
            }
            ShiftOp::Rrc => {
                let out = (v & 1) != 0;
                v = (v >> 1) | if out { msb_mask } else { 0 };
                c = out;
            }
            ShiftOp::Rl => {
                let out = (v & msb_mask) != 0;
                v = ((v << 1) | u32::from(c)) & mask;
                c = out;
            }
            ShiftOp::Rr => {
                let out = (v & 1) != 0;
                v = (v >> 1) | if c { msb_mask } else { 0 };
                c = out;
            }
            ShiftOp::Sla | ShiftOp::Sll => {
                let out = (v & msb_mask) != 0;
                v = (v << 1) & mask;
                c = out;
            }
            ShiftOp::Sra => {
                let out = (v & 1) != 0;
                let sign = v & msb_mask;
                v = (v >> 1) | sign;
                c = out;
            }
            ShiftOp::Srl => {
                let out = (v & 1) != 0;
                v >>= 1;
                c = out;
            }
        }
    }

    let mut f = 0u8;
    if (v & msb_mask) != 0 {
        f |= flags::S;
    }
    if v == 0 {
        f |= flags::Z;
    }
    if even_parity(width, v) {
        f |= flags::V;
    }
    if c {
        f |= flags::C;
    }
    (v, f)
}

/// Unsigned 8×8 -> 16-bit multiply (low byte of `dst` × `src`). Flags unchanged.
#[inline]
pub const fn mul_u8(dst16: u16, src8: u8) -> u16 {
    (dst16 & 0x00FF).wrapping_mul(src8 as u16)
}

/// Signed 8×8 -> 16-bit multiply (low byte of `dst` × `src`). Flags unchanged.
#[inline]
pub const fn muls_i8(dst16: u16, src8: u8) -> u16 {
    let a = (dst16 as u8) as i8 as i16;
    let b = src8 as i8 as i16;
    a.wrapping_mul(b) as u16
}

/// Unsigned 16×16 -> 32-bit multiply (low word of `dst` × `src`). Flags unchanged.
#[inline]
pub const fn mul_u16(dst32: u32, src16: u16) -> u32 {
    (dst32 & 0xFFFF).wrapping_mul(src16 as u32)
}

/// Signed 16×16 -> 32-bit multiply (low word of `dst` × `src`). Flags unchanged.
#[inline]
pub const fn muls_i16(dst32: u32, src16: u16) -> u32 {
    let a = (dst32 as u16) as i16 as i32;
    let b = src16 as i16 as i32;
    a.wrapping_mul(b) as u32
}

/// Unsigned 16÷8 -> `(rem << 8) | quot`. Updates only `V` (1 on div-by-zero or quotient > 255).
#[inline]
pub const fn div_u16_u8(dividend: u16, divisor: u8, old_flags: u8) -> (u16, u8) {
    if divisor == 0 {
        return (dividend, old_flags | flags::V);
    }
    let d = divisor as u16;
    let q = dividend / d;
    let r = dividend % d;
    if q > 0xFF {
        (dividend, old_flags | flags::V)
    } else {
        ((r << 8) | q, old_flags & !flags::V)
    }
}

/// Signed 16÷8 -> `(rem << 8) | quot`. Updates only `V` (1 on div-by-zero or quotient outside `-128..=127`).
#[inline]
pub const fn divs_i16_i8(dividend: u16, divisor: u8, old_flags: u8) -> (u16, u8) {
    let d = (divisor as i8) as i32;
    if d == 0 {
        return (dividend, old_flags | flags::V);
    }
    let n = (dividend as i16) as i32;
    let q = n / d;
    let r = n % d;
    if q < -128 || q > 127 {
        (dividend, old_flags | flags::V)
    } else {
        let q_lo = (q as i8) as u8 as u16;
        let r_hi = (r as i8) as u8 as u16;
        ((r_hi << 8) | q_lo, old_flags & !flags::V)
    }
}

/// Unsigned 32÷16 -> `(rem << 16) | quot`. Updates only `V` (1 on div-by-zero or quotient > 65535).
#[inline]
pub const fn div_u32_u16(dividend: u32, divisor: u16, old_flags: u8) -> (u32, u8) {
    if divisor == 0 {
        return (dividend, old_flags | flags::V);
    }
    let d = divisor as u32;
    let q = dividend / d;
    let r = dividend % d;
    if q > 0xFFFF {
        (dividend, old_flags | flags::V)
    } else {
        ((r << 16) | q, old_flags & !flags::V)
    }
}

/// Signed 32÷16 -> `(rem << 16) | quot`. Updates only `V` (1 on div-by-zero or quotient outside `-32768..=32767`).
#[inline]
pub const fn divs_i32_i16(dividend: u32, divisor: u16, old_flags: u8) -> (u32, u8) {
    let d = (divisor as i16) as i64;
    if d == 0 {
        return (dividend, old_flags | flags::V);
    }
    let n = (dividend as i32) as i64;
    let q = n / d;
    let r = n % d;
    if q < -32768 || q > 32767 {
        (dividend, old_flags | flags::V)
    } else {
        let q_lo = (q as i16) as u16 as u32;
        let r_hi = (r as i16) as u16 as u32;
        ((r_hi << 16) | q_lo, old_flags & !flags::V)
    }
}

/// `MULA` signed 16×16 multiply-accumulate into 32-bit `acc`.
/// Updates `S, Z, V`; preserves `H, N, C`.
#[inline]
pub const fn mula(acc: u32, m1: u16, m2: u16, old_flags: u8) -> (u32, u8) {
    let prod = ((m1 as i16) as i32).wrapping_mul((m2 as i16) as i32) as u32;
    let res = acc.wrapping_add(prod);
    let mut f = old_flags & !(flags::S | flags::Z | flags::V);
    if (res & 0x8000_0000) != 0 {
        f |= flags::S;
    }
    if res == 0 {
        f |= flags::Z;
    }
    if ((!(acc ^ prod) & (acc ^ res)) & 0x8000_0000) != 0 {
        f |= flags::V;
    }
    (res, f)
}

/// Modulo increment `MINC1`/`MINC2`/`MINC4`: `step` is 1, 2, or 4, and `imm` is `2^n - step`.
#[inline]
pub const fn minc(val: u16, imm: u16, step: u16) -> u16 {
    let mask = imm.wrapping_add(step.wrapping_sub(1));
    (val & !mask) | (val.wrapping_add(step) & mask)
}

/// Modulo decrement `MDEC1`/`MDEC2`/`MDEC4`: `step` is 1, 2, or 4, and `imm` is `2^n - step`.
#[inline]
pub const fn mdec(val: u16, imm: u16, step: u16) -> u16 {
    let mask = imm.wrapping_add(step.wrapping_sub(1));
    (val & !mask) | (val.wrapping_sub(step) & mask)
}

/// `BS1F A, RR`: search forward from bit 0 to bit 15 for the lowest `1` bit.
/// Returns `(Option<bit_index>, new_flags)` where `V=1` iff `val == 0`.
#[inline]
pub const fn bs1f(val: u16, old_flags: u8) -> (Option<u8>, u8) {
    if val == 0 {
        (None, old_flags | flags::V)
    } else {
        (Some(val.trailing_zeros() as u8), old_flags & !flags::V)
    }
}

/// `BS1B A, RR`: search backward from bit 15 to bit 0 for the highest `1` bit.
/// Returns `(Option<bit_index>, new_flags)` where `V=1` iff `val == 0`.
#[inline]
pub const fn bs1b(val: u16, old_flags: u8) -> (Option<u8>, u8) {
    if val == 0 {
        (None, old_flags | flags::V)
    } else {
        (
            Some(15 - (val.leading_zeros() as u8)),
            old_flags & !flags::V,
        )
    }
}

/// `BIT` / `TSET` flag update: `Z = !bit_is_set`, `H = 1`, `N = 0`; preserves `S, V, C`.
#[inline]
pub const fn bit_test_flags(bit_is_set: bool, old_flags: u8) -> u8 {
    let mut f = (old_flags & !(flags::Z | flags::N)) | flags::H;
    if !bit_is_set {
        f |= flags::Z;
    }
    f
}
