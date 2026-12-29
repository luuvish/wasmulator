// SPDX-License-Identifier: MIT
//! Pure HuC6280 ALU operations (binary and silicon-exact HuC6280 CMOS BCD decimal mode).
//!
//! Sharing these pure helpers between standard accumulator operations (`T = 0`) and
//! `SET` zero-page `(X)` operations (`T = 1`) keeps arithmetic and flag semantics
//! identical across both execution modes.

/// Result of an 8-bit `ADC` or `SBC` ALU computation.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct ArithResult {
    /// Final 8-bit result value (decimal-adjusted when `decimal == true`).
    pub value: u8,
    /// Carry output (`C`).
    pub carry: bool,
    /// Signed overflow output (`V`).
    ///
    /// On Hudson HuC6280 silicon, `V` is computed in binary mode (`D = 0`) and left
    /// **unchanged** in decimal mode (`D = 1`), verified against `SingleStepTests/huc6280`.
    pub overflow: Option<bool>,
}

/// 8-bit `ADC` (`lhs + rhs + carry_in`) in binary or HuC6280 CMOS BCD mode.
///
/// In decimal mode (`D = 1`):
/// - `N` and `Z` are computed by the caller from `ArithResult::value` (the final adjusted byte).
/// - `C` reflects decimal carry (`>= 0x100` after high-nibble adjustment).
/// - `V` is left unchanged (`overflow: None`), matching real Hudson HuC6280 silicon.
#[inline]
pub(crate) const fn alu_adc(lhs: u8, rhs: u8, carry_in: bool, decimal: bool) -> ArithResult {
    let a = lhs as u16;
    let b = rhs as u16;
    let c = carry_in as u16;

    if decimal {
        let mut lo = (a & 0x0F) + (b & 0x0F) + c;
        if lo >= 0x0A {
            lo = ((lo + 0x06) & 0x0F) + 0x10;
        }
        let mut sum = (a & 0xF0) + (b & 0xF0) + lo;
        if sum >= 0xA0 {
            sum += 0x60;
        }
        ArithResult {
            value: (sum & 0xFF) as u8,
            carry: sum >= 0x100,
            overflow: None,
        }
    } else {
        let sum = a + b + c;
        let overflow = ((!(a ^ b) & (a ^ sum)) & 0x80) != 0;
        ArithResult {
            value: (sum & 0xFF) as u8,
            carry: sum >= 0x100,
            overflow: Some(overflow),
        }
    }
}

/// 8-bit `SBC` (`lhs - rhs - !carry_in`) in binary or HuC6280 CMOS BCD mode.
///
/// In decimal mode (`D = 1`):
/// - Performs independent 4-bit nibble borrow adjustment (low nibble adjusts by `-6` masked
///   to `& 0x0F` with single borrow `1` into high nibble; high nibble adjusts by `-6` on
///   borrow), matching real Hudson HuC6280 silicon across all valid and invalid BCD inputs.
/// - `C` is set when no high-nibble borrow occurs (`hi >= 0`).
/// - `N` and `Z` are computed by the caller from `ArithResult::value`.
/// - `V` is left unchanged (`overflow: None`), matching real Hudson HuC6280 silicon.
#[inline]
pub(crate) const fn alu_sbc(lhs: u8, rhs: u8, carry_in: bool, decimal: bool) -> ArithResult {
    let a = lhs as i32;
    let b = rhs as i32;
    let borrow = if carry_in { 0 } else { 1 };

    if decimal {
        let mut lo = (a & 0x0F) - (b & 0x0F) - borrow;
        let mut nibble_borrow = 0;
        if lo < 0 {
            lo = (lo - 6) & 0x0F;
            nibble_borrow = 1;
        }
        let mut hi = (a >> 4) - (b >> 4) - nibble_borrow;
        let carry = hi >= 0;
        if hi < 0 {
            hi = (hi - 6) & 0x0F;
        }
        let value = (((hi & 0x0F) << 4) | (lo & 0x0F)) as u8;
        ArithResult {
            value,
            carry,
            overflow: None,
        }
    } else {
        let bin = a - b - borrow;
        let overflow = (((a ^ b) & (a ^ bin)) & 0x80) != 0;
        ArithResult {
            value: (bin & 0xFF) as u8,
            carry: bin >= 0,
            overflow: Some(overflow),
        }
    }
}

/// Arithmetic shift left by 1 bit, returning `(result, carry_out)`.
#[inline]
pub(crate) const fn alu_asl(val: u8) -> (u8, bool) {
    (val << 1, (val & 0x80) != 0)
}

/// Logical shift right by 1 bit, returning `(result, carry_out)`.
#[inline]
pub(crate) const fn alu_lsr(val: u8) -> (u8, bool) {
    (val >> 1, (val & 0x01) != 0)
}

/// Rotate left through carry, returning `(result, carry_out)`.
#[inline]
pub(crate) const fn alu_rol(val: u8, carry_in: bool) -> (u8, bool) {
    let out = (val << 1) | (carry_in as u8);
    (out, (val & 0x80) != 0)
}

/// Rotate right through carry, returning `(result, carry_out)`.
#[inline]
pub(crate) const fn alu_ror(val: u8, carry_in: bool) -> (u8, bool) {
    let out = (val >> 1) | ((carry_in as u8) << 7);
    (out, (val & 0x01) != 0)
}
