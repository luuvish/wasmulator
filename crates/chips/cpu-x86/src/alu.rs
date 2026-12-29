// SPDX-License-Identifier: MIT
//! Integer ALU, flag computation, shift/rotate, BCD (`DAA`/`DAS`/`AAA`/`AAS`/`AAM`/`AAD`),
//! multiply/divide, bit scan/test, and double-precision shift helpers for x86.

use crate::state::{eflags, CpuModel};

/// Precomputed even-parity table for the low 8 bits of any result (`PF`).
const fn make_parity_table() -> [bool; 256] {
    let mut table = [false; 256];
    let mut i = 0usize;
    while i < 256 {
        table[i] = (i.count_ones() & 1) == 0;
        i += 1;
    }
    table
}

pub static PARITY_TABLE: [bool; 256] = make_parity_table();

/// Compute `SF | ZF | PF` for an 8-bit value.
#[inline(always)]
pub fn szp8(val: u8) -> u32 {
    let mut f = 0u32;
    if (val & 0x80) != 0 {
        f |= eflags::SF;
    }
    if val == 0 {
        f |= eflags::ZF;
    }
    if PARITY_TABLE[val as usize] {
        f |= eflags::PF;
    }
    f
}

/// Compute `SF | ZF | PF` for a 16-bit value.
#[inline(always)]
pub fn szp16(val: u16) -> u32 {
    let mut f = 0u32;
    if (val & 0x8000) != 0 {
        f |= eflags::SF;
    }
    if val == 0 {
        f |= eflags::ZF;
    }
    if PARITY_TABLE[(val & 0xFF) as usize] {
        f |= eflags::PF;
    }
    f
}

/// Compute `SF | ZF | PF` for a 32-bit value.
#[inline(always)]
pub fn szp32(val: u32) -> u32 {
    let mut f = 0u32;
    if (val & 0x8000_0000) != 0 {
        f |= eflags::SF;
    }
    if val == 0 {
        f |= eflags::ZF;
    }
    if PARITY_TABLE[(val & 0xFF) as usize] {
        f |= eflags::PF;
    }
    f
}

/// Evaluate x86 4-bit condition code (`0x0..=0xF`) against `eflags`.
#[inline(always)]
pub const fn eval_cc(cc: u8, flags: u32) -> bool {
    let cf = (flags & eflags::CF) != 0;
    let pf = (flags & eflags::PF) != 0;
    let zf = (flags & eflags::ZF) != 0;
    let sf = (flags & eflags::SF) != 0;
    let of = (flags & eflags::OF) != 0;
    let base = match cc & 0x0E {
        0x0 => of,
        0x2 => cf,
        0x4 => zf,
        0x6 => cf || zf,
        0x8 => sf,
        0xA => pf,
        0xC => sf != of,
        _ => zf || (sf != of),
    };
    if (cc & 1) != 0 {
        !base
    } else {
        base
    }
}

/// Update arithmetic flags on `flags` with `new_arith`.
#[inline(always)]
fn replace_arith(flags: u32, new_arith: u32) -> u32 {
    (flags & !eflags::ARITH_MASK) | new_arith
}

/// 8-bit `ADD`/`ADC`.
#[inline]
pub fn add8(a: u8, b: u8, carry_in: bool, flags: u32) -> (u8, u32) {
    let c = u16::from(carry_in);
    let sum = u16::from(a) + u16::from(b) + c;
    let res = sum as u8;
    let mut f = szp8(res);
    if sum > 0xFF {
        f |= eflags::CF;
    }
    if ((a ^ b ^ res) & 0x10) != 0 {
        f |= eflags::AF;
    }
    if (((a ^ res) & (b ^ res)) & 0x80) != 0 {
        f |= eflags::OF;
    }
    (res, replace_arith(flags, f))
}

/// 16-bit `ADD`/`ADC`.
#[inline]
pub fn add16(a: u16, b: u16, carry_in: bool, flags: u32) -> (u16, u32) {
    let c = u32::from(carry_in);
    let sum = u32::from(a) + u32::from(b) + c;
    let res = sum as u16;
    let mut f = szp16(res);
    if sum > 0xFFFF {
        f |= eflags::CF;
    }
    if ((a ^ b ^ res) & 0x10) != 0 {
        f |= eflags::AF;
    }
    if (((a ^ res) & (b ^ res)) & 0x8000) != 0 {
        f |= eflags::OF;
    }
    (res, replace_arith(flags, f))
}

/// 32-bit `ADD`/`ADC`.
#[inline]
pub fn add32(a: u32, b: u32, carry_in: bool, flags: u32) -> (u32, u32) {
    let c = u64::from(carry_in);
    let sum = u64::from(a) + u64::from(b) + c;
    let res = sum as u32;
    let mut f = szp32(res);
    if sum > 0xFFFF_FFFF {
        f |= eflags::CF;
    }
    if ((a ^ b ^ res) & 0x10) != 0 {
        f |= eflags::AF;
    }
    if (((a ^ res) & (b ^ res)) & 0x8000_0000) != 0 {
        f |= eflags::OF;
    }
    (res, replace_arith(flags, f))
}

/// 8-bit `SUB`/`SBB`/`CMP`.
#[inline]
pub fn sub8(a: u8, b: u8, borrow_in: bool, flags: u32) -> (u8, u32) {
    let c = u16::from(borrow_in);
    let diff = u16::from(a).wrapping_sub(u16::from(b)).wrapping_sub(c);
    let res = diff as u8;
    let mut f = szp8(res);
    if diff > 0xFF {
        f |= eflags::CF;
    }
    if ((a ^ b ^ res) & 0x10) != 0 {
        f |= eflags::AF;
    }
    if (((a ^ b) & (a ^ res)) & 0x80) != 0 {
        f |= eflags::OF;
    }
    (res, replace_arith(flags, f))
}

/// 16-bit `SUB`/`SBB`/`CMP`.
#[inline]
pub fn sub16(a: u16, b: u16, borrow_in: bool, flags: u32) -> (u16, u32) {
    let c = u32::from(borrow_in);
    let diff = u32::from(a).wrapping_sub(u32::from(b)).wrapping_sub(c);
    let res = diff as u16;
    let mut f = szp16(res);
    if diff > 0xFFFF {
        f |= eflags::CF;
    }
    if ((a ^ b ^ res) & 0x10) != 0 {
        f |= eflags::AF;
    }
    if (((a ^ b) & (a ^ res)) & 0x8000) != 0 {
        f |= eflags::OF;
    }
    (res, replace_arith(flags, f))
}

/// 32-bit `SUB`/`SBB`/`CMP`.
#[inline]
pub fn sub32(a: u32, b: u32, borrow_in: bool, flags: u32) -> (u32, u32) {
    let c = u64::from(borrow_in);
    let diff = u64::from(a).wrapping_sub(u64::from(b)).wrapping_sub(c);
    let res = diff as u32;
    let mut f = szp32(res);
    if diff > 0xFFFF_FFFF {
        f |= eflags::CF;
    }
    if ((a ^ b ^ res) & 0x10) != 0 {
        f |= eflags::AF;
    }
    if (((a ^ b) & (a ^ res)) & 0x8000_0000) != 0 {
        f |= eflags::OF;
    }
    (res, replace_arith(flags, f))
}

/// Logical 8-bit (`AND`/`OR`/`XOR`/`TEST`): sets SF/ZF/PF, clears CF/OF/AF.
#[inline]
pub fn logic8(res: u8, flags: u32) -> (u8, u32) {
    (res, replace_arith(flags, szp8(res)))
}

/// Logical 16-bit (`AND`/`OR`/`XOR`/`TEST`).
#[inline]
pub fn logic16(res: u16, flags: u32) -> (u16, u32) {
    (res, replace_arith(flags, szp16(res)))
}

/// Logical 32-bit (`AND`/`OR`/`XOR`/`TEST`).
#[inline]
pub fn logic32(res: u32, flags: u32) -> (u32, u32) {
    (res, replace_arith(flags, szp32(res)))
}

/// 8-bit `INC` (preserves `CF`).
#[inline]
pub fn inc8(a: u8, flags: u32) -> (u8, u32) {
    let cf = flags & eflags::CF;
    let (res, f) = add8(a, 1, false, flags);
    (res, (f & !eflags::CF) | cf)
}

/// 16-bit `INC` (preserves `CF`).
#[inline]
pub fn inc16(a: u16, flags: u32) -> (u16, u32) {
    let cf = flags & eflags::CF;
    let (res, f) = add16(a, 1, false, flags);
    (res, (f & !eflags::CF) | cf)
}

/// 32-bit `INC` (preserves `CF`).
#[inline]
pub fn inc32(a: u32, flags: u32) -> (u32, u32) {
    let cf = flags & eflags::CF;
    let (res, f) = add32(a, 1, false, flags);
    (res, (f & !eflags::CF) | cf)
}

/// 8-bit `DEC` (preserves `CF`).
#[inline]
pub fn dec8(a: u8, flags: u32) -> (u8, u32) {
    let cf = flags & eflags::CF;
    let (res, f) = sub8(a, 1, false, flags);
    (res, (f & !eflags::CF) | cf)
}

/// 16-bit `DEC` (preserves `CF`).
#[inline]
pub fn dec16(a: u16, flags: u32) -> (u16, u32) {
    let cf = flags & eflags::CF;
    let (res, f) = sub16(a, 1, false, flags);
    (res, (f & !eflags::CF) | cf)
}

/// 32-bit `DEC` (preserves `CF`).
#[inline]
pub fn dec32(a: u32, flags: u32) -> (u32, u32) {
    let cf = flags & eflags::CF;
    let (res, f) = sub32(a, 1, false, flags);
    (res, (f & !eflags::CF) | cf)
}

/// Execute standard 8-bit ALU op `op` (`0=ADD,1=OR,2=ADC,3=SBB,4=AND,5=SUB,6=XOR,7=CMP`).
#[inline]
pub fn alu8(op: u8, dst: u8, src: u8, flags: u32) -> (u8, u32) {
    let cf = (flags & eflags::CF) != 0;
    match op & 7 {
        0 => add8(dst, src, false, flags),
        1 => logic8(dst | src, flags),
        2 => add8(dst, src, cf, flags),
        3 => sub8(dst, src, cf, flags),
        4 => logic8(dst & src, flags),
        5 | 7 => sub8(dst, src, false, flags),
        _ => logic8(dst ^ src, flags),
    }
}

/// Execute standard 16-bit ALU op `op` (`0=ADD..7=CMP`).
#[inline]
pub fn alu16(op: u8, dst: u16, src: u16, flags: u32) -> (u16, u32) {
    let cf = (flags & eflags::CF) != 0;
    match op & 7 {
        0 => add16(dst, src, false, flags),
        1 => logic16(dst | src, flags),
        2 => add16(dst, src, cf, flags),
        3 => sub16(dst, src, cf, flags),
        4 => logic16(dst & src, flags),
        5 | 7 => sub16(dst, src, false, flags),
        _ => logic16(dst ^ src, flags),
    }
}

/// Execute standard 32-bit ALU op `op` (`0=ADD..7=CMP`).
#[inline]
pub fn alu32(op: u8, dst: u32, src: u32, flags: u32) -> (u32, u32) {
    let cf = (flags & eflags::CF) != 0;
    match op & 7 {
        0 => add32(dst, src, false, flags),
        1 => logic32(dst | src, flags),
        2 => add32(dst, src, cf, flags),
        3 => sub32(dst, src, cf, flags),
        4 => logic32(dst & src, flags),
        5 | 7 => sub32(dst, src, false, flags),
        _ => logic32(dst ^ src, flags),
    }
}

/// 8-bit shift/rotate (`0=ROL,1=ROR,2=RCL,3=RCR,4=SHL,5=SHR,6=SAL/SETMO,7=SAR`).
pub fn shift8(op: u8, val: u8, raw_count: u8, flags: u32, model: CpuModel) -> (u8, u32) {
    let count = if model.is_8086_class() {
        raw_count
    } else {
        raw_count & 0x1F
    };
    if count == 0 {
        return (val, flags);
    }
    let old_cf = (flags & eflags::CF) != 0;
    match op & 7 {
        0 => {
            // ROL
            let rot = u32::from(count) & 7;
            let res = val.rotate_left(rot);
            let cf = (res & 1) != 0;
            let of = ((res & 0x80) != 0) ^ cf;
            let mut f = flags & !(eflags::CF | eflags::OF);
            if cf {
                f |= eflags::CF;
            }
            if of {
                f |= eflags::OF;
            }
            (res, f)
        }
        1 => {
            // ROR
            let rot = u32::from(count) & 7;
            let res = val.rotate_right(rot);
            let cf = (res & 0x80) != 0;
            let of = ((res & 0x80) != 0) ^ ((res & 0x40) != 0);
            let mut f = flags & !(eflags::CF | eflags::OF);
            if cf {
                f |= eflags::CF;
            }
            if of {
                f |= eflags::OF;
            }
            (res, f)
        }
        2 => {
            // RCL (9-bit rotate through CF)
            let steps = count % 9;
            let mut res = val;
            let mut cf = old_cf;
            for _ in 0..steps {
                let next_cf = (res & 0x80) != 0;
                res = (res << 1) | u8::from(cf);
                cf = next_cf;
            }
            let of = ((res & 0x80) != 0) ^ cf;
            let mut f = flags & !(eflags::CF | eflags::OF);
            if cf {
                f |= eflags::CF;
            }
            if of {
                f |= eflags::OF;
            }
            (res, f)
        }
        3 => {
            // RCR (9-bit rotate through CF)
            let steps = count % 9;
            let mut res = val;
            let mut cf = old_cf;
            let mut of = ((res & 0x80) != 0) ^ cf;
            for _ in 0..steps {
                let next_cf = (res & 1) != 0;
                res = (res >> 1) | (u8::from(cf) << 7);
                cf = next_cf;
                of = ((res & 0x80) != 0) ^ ((res & 0x40) != 0);
            }
            let mut f = flags & !(eflags::CF | eflags::OF);
            if cf {
                f |= eflags::CF;
            }
            if of {
                f |= eflags::OF;
            }
            (res, f)
        }
        4 | 6 => {
            // SHL / SAL (8086 opcode /6 is SETMO on 8086 hardware -> all-ones if count != 0)
            if (op & 7) == 6 && model.is_8086_class() {
                let res = 0xFFu8;
                let f = replace_arith(flags, szp8(res));
                return (res, f);
            }
            let (res, cf) = if count < 8 {
                (val << count, ((val >> (8 - count)) & 1) != 0)
            } else if count == 8 {
                (0, (val & 1) != 0)
            } else {
                (0, false)
            };
            let of = ((res & 0x80) != 0) ^ cf;
            let mut f = szp8(res);
            if cf {
                f |= eflags::CF;
            }
            if of {
                f |= eflags::OF;
            }
            if model.is_8086_class() && (res & 0x10) != 0 {
                f |= eflags::AF;
            }
            (res, replace_arith(flags, f))
        }
        5 => {
            // SHR
            let (res, cf) = if count < 8 {
                (val >> count, ((val >> (count - 1)) & 1) != 0)
            } else if count == 8 {
                (0, (val & 0x80) != 0)
            } else {
                (0, false)
            };
            let of = if count == 1 {
                (val & 0x80) != 0
            } else {
                ((res & 0x80) != 0) ^ ((res & 0x40) != 0)
            };
            let mut f = szp8(res);
            if cf {
                f |= eflags::CF;
            }
            if of {
                f |= eflags::OF;
            }
            (res, replace_arith(flags, f))
        }
        _ => {
            // SAR
            let sign = (val & 0x80) != 0;
            let (res, cf) = if count < 8 {
                (
                    ((val as i8) >> count) as u8,
                    ((val >> (count - 1)) & 1) != 0,
                )
            } else {
                (if sign { 0xFF } else { 0x00 }, sign)
            };
            let mut f = szp8(res);
            if cf {
                f |= eflags::CF;
            }
            (res, replace_arith(flags, f))
        }
    }
}

/// 16-bit shift/rotate (`0=ROL..7=SAR`).
pub fn shift16(op: u8, val: u16, raw_count: u8, flags: u32, model: CpuModel) -> (u16, u32) {
    let count = if model.is_8086_class() {
        raw_count
    } else {
        raw_count & 0x1F
    };
    if count == 0 {
        return (val, flags);
    }
    let old_cf = (flags & eflags::CF) != 0;
    match op & 7 {
        0 => {
            let rot = u32::from(count) & 15;
            let res = val.rotate_left(rot);
            let cf = (res & 1) != 0;
            let of = ((res & 0x8000) != 0) ^ cf;
            let mut f = flags & !(eflags::CF | eflags::OF);
            if cf {
                f |= eflags::CF;
            }
            if of {
                f |= eflags::OF;
            }
            (res, f)
        }
        1 => {
            let rot = u32::from(count) & 15;
            let res = val.rotate_right(rot);
            let cf = (res & 0x8000) != 0;
            let of = ((res & 0x8000) != 0) ^ ((res & 0x4000) != 0);
            let mut f = flags & !(eflags::CF | eflags::OF);
            if cf {
                f |= eflags::CF;
            }
            if of {
                f |= eflags::OF;
            }
            (res, f)
        }
        2 => {
            let steps = count % 17;
            let mut res = val;
            let mut cf = old_cf;
            for _ in 0..steps {
                let next_cf = (res & 0x8000) != 0;
                res = (res << 1) | u16::from(cf);
                cf = next_cf;
            }
            let of = ((res & 0x8000) != 0) ^ cf;
            let mut f = flags & !(eflags::CF | eflags::OF);
            if cf {
                f |= eflags::CF;
            }
            if of {
                f |= eflags::OF;
            }
            (res, f)
        }
        3 => {
            let steps = count % 17;
            let mut res = val;
            let mut cf = old_cf;
            let mut of = ((res & 0x8000) != 0) ^ cf;
            for _ in 0..steps {
                let next_cf = (res & 1) != 0;
                res = (res >> 1) | (u16::from(cf) << 15);
                cf = next_cf;
                of = ((res & 0x8000) != 0) ^ ((res & 0x4000) != 0);
            }
            let mut f = flags & !(eflags::CF | eflags::OF);
            if cf {
                f |= eflags::CF;
            }
            if of {
                f |= eflags::OF;
            }
            (res, f)
        }
        4 | 6 => {
            if (op & 7) == 6 && model.is_8086_class() {
                let res = 0xFFFFu16;
                let f = replace_arith(flags, szp16(res));
                return (res, f);
            }
            let (res, cf) = if count < 16 {
                (val << count, ((val >> (16 - count)) & 1) != 0)
            } else if count == 16 {
                (0, (val & 1) != 0)
            } else {
                (0, false)
            };
            let of = ((res & 0x8000) != 0) ^ cf;
            let mut f = szp16(res);
            if cf {
                f |= eflags::CF;
            }
            if of {
                f |= eflags::OF;
            }
            if model.is_8086_class() && (res & 0x10) != 0 {
                f |= eflags::AF;
            }
            (res, replace_arith(flags, f))
        }
        5 => {
            let (res, cf) = if count < 16 {
                (val >> count, ((val >> (count - 1)) & 1) != 0)
            } else if count == 16 {
                (0, (val & 0x8000) != 0)
            } else {
                (0, false)
            };
            let of = if count == 1 {
                (val & 0x8000) != 0
            } else {
                ((res & 0x8000) != 0) ^ ((res & 0x4000) != 0)
            };
            let mut f = szp16(res);
            if cf {
                f |= eflags::CF;
            }
            if of {
                f |= eflags::OF;
            }
            (res, replace_arith(flags, f))
        }
        _ => {
            let sign = (val & 0x8000) != 0;
            let (res, cf) = if count < 16 {
                (
                    ((val as i16) >> count) as u16,
                    ((val >> (count - 1)) & 1) != 0,
                )
            } else {
                (if sign { 0xFFFF } else { 0x0000 }, sign)
            };
            let mut f = szp16(res);
            if cf {
                f |= eflags::CF;
            }
            (res, replace_arith(flags, f))
        }
    }
}

/// 32-bit shift/rotate (`0=ROL..7=SAR`, 80386+).
pub fn shift32(op: u8, val: u32, raw_count: u8, flags: u32) -> (u32, u32) {
    let count = raw_count & 0x1F;
    if count == 0 {
        return (val, flags);
    }
    let old_cf = (flags & eflags::CF) != 0;
    match op & 7 {
        0 => {
            let res = val.rotate_left(u32::from(count));
            let cf = (res & 1) != 0;
            let of = ((res & 0x8000_0000) != 0) ^ cf;
            let mut f = flags & !(eflags::CF | eflags::OF);
            if cf {
                f |= eflags::CF;
            }
            if of {
                f |= eflags::OF;
            }
            (res, f)
        }
        1 => {
            let res = val.rotate_right(u32::from(count));
            let cf = (res & 0x8000_0000) != 0;
            let of = ((res & 0x8000_0000) != 0) ^ ((res & 0x4000_0000) != 0);
            let mut f = flags & !(eflags::CF | eflags::OF);
            if cf {
                f |= eflags::CF;
            }
            if of {
                f |= eflags::OF;
            }
            (res, f)
        }
        2 => {
            let mut res = val;
            let mut cf = old_cf;
            for _ in 0..count {
                let next_cf = (res & 0x8000_0000) != 0;
                res = (res << 1) | u32::from(cf);
                cf = next_cf;
            }
            let of = ((res & 0x8000_0000) != 0) ^ cf;
            let mut f = flags & !(eflags::CF | eflags::OF);
            if cf {
                f |= eflags::CF;
            }
            if of {
                f |= eflags::OF;
            }
            (res, f)
        }
        3 => {
            let mut res = val;
            let mut cf = old_cf;
            let mut of = ((res & 0x8000_0000) != 0) ^ cf;
            for _ in 0..count {
                let next_cf = (res & 1) != 0;
                res = (res >> 1) | (u32::from(cf) << 31);
                cf = next_cf;
                of = ((res & 0x8000_0000) != 0) ^ ((res & 0x4000_0000) != 0);
            }
            let mut f = flags & !(eflags::CF | eflags::OF);
            if cf {
                f |= eflags::CF;
            }
            if of {
                f |= eflags::OF;
            }
            (res, f)
        }
        4 | 6 => {
            let res = val << count;
            let cf = ((val >> (32 - count)) & 1) != 0;
            let of = ((res & 0x8000_0000) != 0) ^ cf;
            let mut f = szp32(res);
            if cf {
                f |= eflags::CF;
            }
            if of {
                f |= eflags::OF;
            }
            (res, replace_arith(flags, f))
        }
        5 => {
            let res = val >> count;
            let cf = ((val >> (count - 1)) & 1) != 0;
            let of = (val & 0x8000_0000) != 0;
            let mut f = szp32(res);
            if cf {
                f |= eflags::CF;
            }
            if of && count == 1 {
                f |= eflags::OF;
            }
            (res, replace_arith(flags, f))
        }
        _ => {
            let res = ((val as i32) >> count) as u32;
            let cf = ((val >> (count - 1)) & 1) != 0;
            let mut f = szp32(res);
            if cf {
                f |= eflags::CF;
            }
            (res, replace_arith(flags, f))
        }
    }
}

/// 16-bit `SHLD` (80386).
pub fn shld16(dst: u16, src: u16, raw_count: u8, flags: u32) -> (u16, u32) {
    let count = raw_count & 0x1F;
    if count == 0 {
        return (dst, flags);
    }
    let (res, cf) = if count < 16 {
        let r = (dst << count) | (src >> (16 - count));
        let c = ((dst >> (16 - count)) & 1) != 0;
        (r, c)
    } else if count == 16 {
        (src, (dst & 1) != 0)
    } else {
        let c2 = count - 16;
        let r = (src << c2) | (dst >> (16 - c2));
        let c = ((src >> (16 - c2)) & 1) != 0;
        (r, c)
    };
    let of = ((res ^ dst) & 0x8000) != 0;
    let mut f = szp16(res);
    if cf {
        f |= eflags::CF;
    }
    if of {
        f |= eflags::OF;
    }
    (res, replace_arith(flags, f))
}

/// 32-bit `SHLD` (80386).
pub fn shld32(dst: u32, src: u32, raw_count: u8, flags: u32) -> (u32, u32) {
    let count = raw_count & 0x1F;
    if count == 0 {
        return (dst, flags);
    }
    let res = (dst << count) | (src >> (32 - count));
    let cf = ((dst >> (32 - count)) & 1) != 0;
    let of = ((res ^ dst) & 0x8000_0000) != 0;
    let mut f = szp32(res);
    if cf {
        f |= eflags::CF;
    }
    if of {
        f |= eflags::OF;
    }
    (res, replace_arith(flags, f))
}

/// 16-bit `SHRD` (80386).
pub fn shrd16(dst: u16, src: u16, raw_count: u8, flags: u32) -> (u16, u32) {
    let count = raw_count & 0x1F;
    if count == 0 {
        return (dst, flags);
    }
    let (res, cf) = if count < 16 {
        let r = (dst >> count) | (src << (16 - count));
        let c = ((dst >> (count - 1)) & 1) != 0;
        (r, c)
    } else if count == 16 {
        (src, (dst & 0x8000) != 0)
    } else {
        let c2 = count - 16;
        let r = (src >> c2) | (dst << (16 - c2));
        let c = ((src >> (c2 - 1)) & 1) != 0;
        (r, c)
    };
    let of = ((res ^ dst) & 0x8000) != 0;
    let mut f = szp16(res);
    if cf {
        f |= eflags::CF;
    }
    if of {
        f |= eflags::OF;
    }
    (res, replace_arith(flags, f))
}

/// 32-bit `SHRD` (80386).
pub fn shrd32(dst: u32, src: u32, raw_count: u8, flags: u32) -> (u32, u32) {
    let count = raw_count & 0x1F;
    if count == 0 {
        return (dst, flags);
    }
    let res = (dst >> count) | (src << (32 - count));
    let cf = ((dst >> (count - 1)) & 1) != 0;
    let of = ((res ^ dst) & 0x8000_0000) != 0;
    let mut f = szp32(res);
    if cf {
        f |= eflags::CF;
    }
    if of {
        f |= eflags::OF;
    }
    (res, replace_arith(flags, f))
}

/// `DAA` (Decimal Adjust AL after Addition).
pub fn daa(mut al: u8, flags: u32) -> (u8, u32) {
    let old_al = al;
    let old_cf = (flags & eflags::CF) != 0;
    let old_af = (flags & eflags::AF) != 0;
    let mut cf = false;
    let af;
    if (al & 0x0F) > 9 || old_af {
        let (n, c) = al.overflowing_add(6);
        al = n;
        cf = old_cf || c;
        af = true;
    } else {
        af = false;
    }
    if old_al > 0x99 || old_cf {
        al = al.wrapping_add(0x60);
        cf = true;
    }
    let mut f = szp8(al);
    if cf {
        f |= eflags::CF;
    }
    if af {
        f |= eflags::AF;
    }
    // Preserve OF? On 8086/386 OF is undefined; setting based on sign change of +0x60 is clean.
    if (old_al & 0x80) == 0 && (al & 0x80) != 0 && (old_al > 0x99 || old_cf) {
        f |= eflags::OF;
    }
    (al, replace_arith(flags, f))
}

/// `DAS` (Decimal Adjust AL after Subtraction).
pub fn das(mut al: u8, flags: u32) -> (u8, u32) {
    let old_al = al;
    let old_cf = (flags & eflags::CF) != 0;
    let old_af = (flags & eflags::AF) != 0;
    let mut cf = false;
    let af;
    if (al & 0x0F) > 9 || old_af {
        let (n, b) = al.overflowing_sub(6);
        al = n;
        cf = old_cf || b;
        af = true;
    } else {
        af = false;
    }
    if old_al > 0x99 || old_cf {
        al = al.wrapping_sub(0x60);
        cf = true;
    }
    let mut f = szp8(al);
    if cf {
        f |= eflags::CF;
    }
    if af {
        f |= eflags::AF;
    }
    (al, replace_arith(flags, f))
}

/// `AAA` (ASCII Adjust AL after Addition).
pub fn aaa(ax: u16, flags: u32, model: CpuModel) -> (u16, u32) {
    let old_al = ax as u8;
    let mut ah = (ax >> 8) as u8;
    let old_af = (flags & eflags::AF) != 0;
    let (al_unmasked, af_cf) = if (old_al & 0x0F) > 9 || old_af {
        let (al_plus6, carry) = old_al.overflowing_add(6);
        ah = ah.wrapping_add(1).wrapping_add(if model.is_8086_class() {
            0
        } else {
            u8::from(carry)
        });
        (al_plus6, true)
    } else {
        (old_al, false)
    };
    let al = al_unmasked & 0x0F;
    let mut f = if model.is_8086_class() {
        let mut ff = szp8(al_unmasked);
        if af_cf && ((old_al ^ al_unmasked) & 0x80) != 0 && (old_al & 0x80) == 0 {
            ff |= eflags::OF;
        }
        ff
    } else {
        szp8(al)
    };
    if af_cf {
        f |= eflags::AF | eflags::CF;
    }
    (
        ((u16::from(ah)) << 8) | u16::from(al),
        replace_arith(flags, f),
    )
}

/// `AAS` (ASCII Adjust AL after Subtraction).
pub fn aas(ax: u16, flags: u32, model: CpuModel) -> (u16, u32) {
    let old_al = ax as u8;
    let mut ah = (ax >> 8) as u8;
    let old_af = (flags & eflags::AF) != 0;
    let (al_unmasked, af_cf) = if (old_al & 0x0F) > 9 || old_af {
        let (al_sub6, borrow) = old_al.overflowing_sub(6);
        ah = ah.wrapping_sub(1).wrapping_sub(if model.is_8086_class() {
            0
        } else {
            u8::from(borrow)
        });
        (al_sub6, true)
    } else {
        (old_al, false)
    };
    let al = al_unmasked & 0x0F;
    let mut f = if model.is_8086_class() {
        let mut ff = szp8(al_unmasked);
        if af_cf && (old_al & 0x80) != 0 && (al_unmasked & 0x80) == 0 {
            ff |= eflags::OF;
        }
        ff
    } else {
        szp8(al)
    };
    if af_cf {
        f |= eflags::AF | eflags::CF;
    }
    (
        ((u16::from(ah)) << 8) | u16::from(al),
        replace_arith(flags, f),
    )
}

/// `AAM imm8` -> returns `None` on divide-by-zero (`imm8 == 0`).
pub fn aam(al: u8, base: u8, flags: u32) -> Option<(u16, u32)> {
    if base == 0 {
        return None;
    }
    let ah = al / base;
    let rem = al % base;
    let f = replace_arith(flags, szp8(rem));
    Some(((u16::from(ah) << 8) | u16::from(rem), f))
}

/// `AAD imm8`.
pub fn aad(ax: u16, base: u8, flags: u32) -> (u16, u32) {
    let al = ax as u8;
    let ah = (ax >> 8) as u8;
    let prod = ah.wrapping_mul(base);
    let (res, f) = add8(al, prod, false, flags);
    (u16::from(res), f)
}
