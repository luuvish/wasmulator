// SPDX-License-Identifier: MIT
//! ARM barrel shifter, condition-code LUT, ALU flag helpers, and ARMv5TE DSP math.

/// Condition code lookup table indexed by `cond (0..16)`.
///
/// Bit `nzcv` (`(cpsr >> 28) & 0xF`, where bit 3 = N, bit 2 = Z, bit 1 = C, bit 0 = V)
/// is `1` iff condition `cond` evaluates to `true`.
/// Entry `15` (`NV`) is `0x0000` (always false on ARMv4T; ARMv5TE unconditional
/// extensions are decoded explicitly before checking `cond_passed`).
pub const COND_TABLE: [u16; 16] = [
    0xF0F0, // 0x0 EQ: Z == 1
    0x0F0F, // 0x1 NE: Z == 0
    0xCCCC, // 0x2 CS/HS: C == 1
    0x3333, // 0x3 CC/LO: C == 0
    0xFF00, // 0x4 MI: N == 1
    0x00FF, // 0x5 PL: N == 0
    0xAAAA, // 0x6 VS: V == 1
    0x5555, // 0x7 VC: V == 0
    0x0C0C, // 0x8 HI: C == 1 && Z == 0
    0xF3F3, // 0x9 LS: C == 0 || Z == 1
    0xAA55, // 0xA GE: N == V
    0x55AA, // 0xB LT: N != V
    0x0A05, // 0xC GT: Z == 0 && N == V
    0xF5FA, // 0xD LE: Z == 1 || N != V
    0xFFFF, // 0xE AL: always
    0x0000, // 0xF NV: never (ARMv4T)
];

/// Evaluate a 4-bit ARM condition code against `cpsr` in a single table lookup.
#[inline(always)]
pub const fn cond_passed(cond: u8, cpsr: u32) -> bool {
    let nzcv = (cpsr >> 28) & 0xF;
    ((COND_TABLE[(cond & 0xF) as usize] >> nzcv) & 1) != 0
}

/// Immediate-specified barrel shift (`imm5` in `0..=31`).
///
/// Exact ARM architectural carry-out rules:
/// - `LSL #0`: `(val, carry_in)` (carry unchanged)
/// - `LSL #1..31`: `(val << n, bit (32 - n) of val)`
/// - `LSR #0` (encodes `#32`): `(0, bit 31 of val)`
/// - `LSR #1..31`: `(val >> n, bit (n - 1) of val)`
/// - `ASR #0` (encodes `#32`): `(sign_ext(bit 31), bit 31 of val)`
/// - `ASR #1..31`: `((val as i32 >> n) as u32, bit (n - 1) of val)`
/// - `ROR #0` (encodes `RRX`): `((carry_in << 31) | (val >> 1), bit 0 of val)`
/// - `ROR #1..31`: `(val.rotate_right(n), bit (n - 1) of val)`
#[inline]
pub const fn shift_imm(val: u32, shift_type: u8, imm5: u8, carry_in: bool) -> (u32, bool) {
    match shift_type & 3 {
        // LSL
        0 => {
            if imm5 == 0 {
                (val, carry_in)
            } else {
                let c = ((val >> (32 - imm5)) & 1) != 0;
                (val << imm5, c)
            }
        }
        // LSR
        1 => {
            if imm5 == 0 {
                (0, (val >> 31) != 0)
            } else {
                let c = ((val >> (imm5 - 1)) & 1) != 0;
                (val >> imm5, c)
            }
        }
        // ASR
        2 => {
            if imm5 == 0 {
                let sign = (val as i32) >> 31;
                (sign as u32, (val >> 31) != 0)
            } else {
                let c = ((val >> (imm5 - 1)) & 1) != 0;
                (((val as i32) >> imm5) as u32, c)
            }
        }
        // ROR / RRX
        _ => {
            if imm5 == 0 {
                let c = (val & 1) != 0;
                let res = ((carry_in as u32) << 31) | (val >> 1);
                (res, c)
            } else {
                let c = ((val >> (imm5 - 1)) & 1) != 0;
                (val.rotate_right(imm5 as u32), c)
            }
        }
    }
}

/// Register-specified barrel shift (`amount = Rs & 0xFF`).
///
/// Exact ARM architectural edge cases for `amount == 0`, `1..=31`, `32`, and `> 32`:
/// - `amount == 0`: `(val, carry_in)` for ALL shift types (no RRX, no shift-by-32!)
/// - `LSL`: `32 => (0, bit 0)`, `> 32 => (0, false)`
/// - `LSR`: `32 => (0, bit 31)`, `> 32 => (0, false)`
/// - `ASR`: `>= 32 => (sign_ext(bit 31), bit 31)`
/// - `ROR`: `amount & 31 == 0 => (val, bit 31)`, else `(val.rotate_right(r), bit (r - 1))`
#[inline]
pub const fn shift_reg(val: u32, shift_type: u8, amount: u8, carry_in: bool) -> (u32, bool) {
    if amount == 0 {
        return (val, carry_in);
    }
    match shift_type & 3 {
        // LSL
        0 => {
            if amount < 32 {
                let c = ((val >> (32 - amount)) & 1) != 0;
                (val << amount, c)
            } else if amount == 32 {
                (0, (val & 1) != 0)
            } else {
                (0, false)
            }
        }
        // LSR
        1 => {
            if amount < 32 {
                let c = ((val >> (amount - 1)) & 1) != 0;
                (val >> amount, c)
            } else if amount == 32 {
                (0, (val >> 31) != 0)
            } else {
                (0, false)
            }
        }
        // ASR
        2 => {
            if amount < 32 {
                let c = ((val >> (amount - 1)) & 1) != 0;
                (((val as i32) >> amount) as u32, c)
            } else {
                let sign = (val as i32) >> 31;
                (sign as u32, (val >> 31) != 0)
            }
        }
        // ROR
        _ => {
            let r = amount & 31;
            if r == 0 {
                (val, (val >> 31) != 0)
            } else {
                let c = ((val >> (r - 1)) & 1) != 0;
                (val.rotate_right(r as u32), c)
            }
        }
    }
}

/// Decode rotated 8-bit immediate (`rot = rot4 * 2`) and return `(value, rot_nonzero)`.
#[inline]
pub const fn decode_rot_imm(imm8: u8, rot4: u8) -> (u32, bool) {
    let rot = ((rot4 & 0xF) as u32) * 2;
    let val = (imm8 as u32).rotate_right(rot);
    (val, rot != 0)
}

/// 32-bit addition `a + b` returning `(result, carry, overflow)`.
#[inline(always)]
pub const fn add_with_flags(a: u32, b: u32) -> (u32, bool, bool) {
    let sum = (a as u64) + (b as u64);
    let res = sum as u32;
    let carry = (sum >> 32) != 0;
    let overflow = ((!(a ^ b)) & (a ^ res) & 0x8000_0000) != 0;
    (res, carry, overflow)
}

/// 32-bit addition with carry `a + b + carry_in` returning `(result, carry, overflow)`.
#[inline(always)]
pub const fn adc_with_flags(a: u32, b: u32, carry_in: bool) -> (u32, bool, bool) {
    let sum = (a as u64) + (b as u64) + (carry_in as u64);
    let res = sum as u32;
    let carry = (sum >> 32) != 0;
    let overflow = ((!(a ^ b)) & (a ^ res) & 0x8000_0000) != 0;
    (res, carry, overflow)
}

/// 32-bit subtraction `a - b` returning `(result, not_borrow_carry, overflow)`.
#[inline(always)]
pub const fn sub_with_flags(a: u32, b: u32) -> (u32, bool, bool) {
    let res = a.wrapping_sub(b);
    let carry = a >= b;
    let overflow = ((a ^ b) & (a ^ res) & 0x8000_0000) != 0;
    (res, carry, overflow)
}

/// 32-bit subtraction with borrow `a - b - !carry_in` returning `(result, not_borrow_carry, overflow)`.
#[inline(always)]
pub const fn sbc_with_flags(a: u32, b: u32, carry_in: bool) -> (u32, bool, bool) {
    let borrow = (!carry_in) as u64;
    let diff = (a as u64).wrapping_sub(b as u64).wrapping_sub(borrow);
    let res = diff as u32;
    let carry = (a as u64) >= (b as u64) + borrow;
    let overflow = ((a ^ b) & (a ^ res) & 0x8000_0000) != 0;
    (res, carry, overflow)
}

/// Signed 32-bit saturating addition (`QADD`): returns `(saturated_result, saturated)`.
#[inline]
pub const fn sat_add32(a: i32, b: i32) -> (u32, bool) {
    let sum = (a as i64) + (b as i64);
    if sum > (i32::MAX as i64) {
        (i32::MAX as u32, true)
    } else if sum < (i32::MIN as i64) {
        (i32::MIN as u32, true)
    } else {
        (sum as i32 as u32, false)
    }
}

/// Signed 32-bit saturating subtraction (`QSUB`): returns `(saturated_result, saturated)`.
#[inline]
pub const fn sat_sub32(a: i32, b: i32) -> (u32, bool) {
    let diff = (a as i64) - (b as i64);
    if diff > (i32::MAX as i64) {
        (i32::MAX as u32, true)
    } else if diff < (i32::MIN as i64) {
        (i32::MIN as u32, true)
    } else {
        (diff as i32 as u32, false)
    }
}

/// Signed 32-bit saturating double (`2 * x` for `QDADD`/`QDSUB`).
#[inline]
pub const fn sat_double32(x: i32) -> (i32, bool) {
    let doubled = (x as i64) * 2;
    if doubled > (i32::MAX as i64) {
        (i32::MAX, true)
    } else if doubled < (i32::MIN as i64) {
        (i32::MIN, true)
    } else {
        (doubled as i32, false)
    }
}

/// Booth multiplier early-termination internal cycles `m` (`1..=4`) for signed/32-bit `Rs`.
#[inline]
pub const fn mul_booth_cycles_signed(rs: u32) -> u32 {
    if (rs & 0xFFFF_FF00) == 0 || (rs & 0xFFFF_FF00) == 0xFFFF_FF00 {
        1
    } else if (rs & 0xFFFF_0000) == 0 || (rs & 0xFFFF_0000) == 0xFFFF_0000 {
        2
    } else if (rs & 0xFF00_0000) == 0 || (rs & 0xFF00_0000) == 0xFF00_0000 {
        3
    } else {
        4
    }
}

/// Booth multiplier early-termination internal cycles `m` (`1..=4`) for unsigned `UMULL`/`UMLAL`.
#[inline]
pub const fn mul_booth_cycles_unsigned(rs: u32) -> u32 {
    if (rs & 0xFFFF_FF00) == 0 {
        1
    } else if (rs & 0xFFFF_0000) == 0 {
        2
    } else if (rs & 0xFF00_0000) == 0 {
        3
    } else {
        4
    }
}

/// ARM9E-S (ARMv5TE) 32×16 early-terminated multiplier internal cycles (`1` or `2`)
/// for signed `Rs` (`MUL`, `MLA`, `SMULL`, `SMLAL`, Thumb `MUL`).
///
/// Returns `1` when `Rs` fits in signed 16-bit (`-32768..=32767`), else `2`.
#[inline]
pub const fn mul_arm9e_cycles_signed(rs: u32) -> u32 {
    if (rs & 0xFFFF_8000) == 0 || (rs & 0xFFFF_8000) == 0xFFFF_8000 {
        1
    } else {
        2
    }
}

/// ARM9E-S (ARMv5TE) 32×16 early-terminated multiplier internal cycles (`1` or `2`)
/// for unsigned `Rs` (`UMULL`, `UMLAL`).
///
/// Returns `1` when `Rs` fits in unsigned 16-bit (`0..=65535`), else `2`.
#[inline]
pub const fn mul_arm9e_cycles_unsigned(rs: u32) -> u32 {
    if (rs & 0xFFFF_0000) == 0 {
        1
    } else {
        2
    }
}
