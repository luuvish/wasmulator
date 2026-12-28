// SPDX-License-Identifier: MIT
//! Clean-room Zilog Z80A ALU, flag computation, rotate/shift, and bit operations.
//!
//! Includes precomputed `S/Z/Y/X/P` lookup tables for hot-loop performance and
//! exact hardware behavior for `DAA`, `CP`, `SCF`/`CCF` (`Q` latch), `BIT`
//! (`WZ`/`MEMPTR`), and 16-bit arithmetic (`ADD`/`ADC`/`SBC`).

use crate::{flags, CpuZ80};

/// Precomputed `S | Z | Y | X | P` flags for every 8-bit value (`0x00..=0xFF`).
pub(crate) const SZXYP_TABLE: [u8; 256] = {
    let mut table = [0u8; 256];
    let mut i = 0usize;
    while i < 256 {
        let v = i as u8;
        let mut f = v & (flags::S | flags::Y | flags::X);
        if v == 0 {
            f |= flags::Z;
        }
        if (v.count_ones() & 1) == 0 {
            f |= flags::PV;
        }
        table[i] = f;
        i += 1;
    }
    table
};

/// Precomputed `S | Z | Y | X` flags (without parity) for every 8-bit value.
pub(crate) const SZXY_TABLE: [u8; 256] = {
    let mut table = [0u8; 256];
    let mut i = 0usize;
    while i < 256 {
        let v = i as u8;
        let mut f = v & (flags::S | flags::Y | flags::X);
        if v == 0 {
            f |= flags::Z;
        }
        table[i] = f;
        i += 1;
    }
    table
};

/// Return `flags::PV` if `val` has even parity (even number of 1-bits), else `0`.
#[inline]
pub(crate) const fn parity_flag(val: u8) -> u8 {
    SZXYP_TABLE[val as usize] & flags::PV
}

impl CpuZ80 {
    /// Update `F` and latch `Q = new_f` (`q_modified = true`).
    #[inline]
    pub(crate) fn write_flags(&mut self, new_f: u8) {
        self.f = new_f;
        self.q = new_f;
        self.q_modified = true;
    }

    // ---- 8-bit ALU operations ----

    #[inline]
    pub(crate) fn alu_add(&mut self, val: u8, carry_in: u8) {
        let a = self.a;
        let sum = u16::from(a) + u16::from(val) + u16::from(carry_in);
        let res = sum as u8;
        let mut f = SZXY_TABLE[usize::from(res)];
        if ((a ^ val ^ res) & 0x10) != 0 {
            f |= flags::H;
        }
        if (!(a ^ val) & (a ^ res) & 0x80) != 0 {
            f |= flags::PV;
        }
        if sum > 0xFF {
            f |= flags::C;
        }
        self.a = res;
        self.write_flags(f);
    }

    #[inline]
    pub(crate) fn alu_sub(&mut self, val: u8, carry_in: u8) {
        let a = self.a;
        let diff = i16::from(a) - i16::from(val) - i16::from(carry_in);
        let res = diff as u8;
        let mut f = SZXY_TABLE[usize::from(res)] | flags::N;
        if ((a ^ val ^ res) & 0x10) != 0 {
            f |= flags::H;
        }
        if ((a ^ val) & (a ^ res) & 0x80) != 0 {
            f |= flags::PV;
        }
        if diff < 0 {
            f |= flags::C;
        }
        self.a = res;
        self.write_flags(f);
    }

    #[inline]
    pub(crate) fn alu_and(&mut self, val: u8) {
        self.a &= val;
        self.write_flags(SZXYP_TABLE[usize::from(self.a)] | flags::H);
    }

    #[inline]
    pub(crate) fn alu_xor(&mut self, val: u8) {
        self.a ^= val;
        self.write_flags(SZXYP_TABLE[usize::from(self.a)]);
    }

    #[inline]
    pub(crate) fn alu_or(&mut self, val: u8) {
        self.a |= val;
        self.write_flags(SZXYP_TABLE[usize::from(self.a)]);
    }

    /// `CP val`: subtract `val` from `A` without modifying `A`.
    /// Undocumented `X`/`Y` flags come from the operand `val`, not the difference.
    #[inline]
    pub(crate) fn alu_cp(&mut self, val: u8) {
        let a = self.a;
        let diff = i16::from(a) - i16::from(val);
        let res = diff as u8;
        let mut f = (res & flags::S) | (val & flags::XY) | flags::N;
        if res == 0 {
            f |= flags::Z;
        }
        if ((a ^ val ^ res) & 0x10) != 0 {
            f |= flags::H;
        }
        if ((a ^ val) & (a ^ res) & 0x80) != 0 {
            f |= flags::PV;
        }
        if diff < 0 {
            f |= flags::C;
        }
        self.write_flags(f);
    }

    #[inline]
    pub(crate) fn alu_inc8(&mut self, val: u8) -> u8 {
        let res = val.wrapping_add(1);
        let mut f = SZXY_TABLE[usize::from(res)] | (self.f & flags::C);
        if (val & 0x0F) == 0x0F {
            f |= flags::H;
        }
        if val == 0x7F {
            f |= flags::PV;
        }
        self.write_flags(f);
        res
    }

    #[inline]
    pub(crate) fn alu_dec8(&mut self, val: u8) -> u8 {
        let res = val.wrapping_sub(1);
        let mut f = SZXY_TABLE[usize::from(res)] | (self.f & flags::C) | flags::N;
        if (val & 0x0F) == 0x00 {
            f |= flags::H;
        }
        if val == 0x80 {
            f |= flags::PV;
        }
        self.write_flags(f);
        res
    }

    #[inline]
    pub(crate) fn alu_neg(&mut self) {
        let old = self.a;
        self.a = 0;
        self.alu_sub(old, 0);
    }

    #[inline]
    pub(crate) fn alu_daa(&mut self) {
        let old_a = self.a;
        let c_flag = (self.f & flags::C) != 0;
        let h_flag = (self.f & flags::H) != 0;
        let n_flag = (self.f & flags::N) != 0;

        let mut correction = 0u8;
        if h_flag || (old_a & 0x0F) > 9 {
            correction |= 0x06;
        }
        let new_c = c_flag || old_a > 0x99;
        if new_c {
            correction |= 0x60;
        }

        let res = if n_flag {
            old_a.wrapping_sub(correction)
        } else {
            old_a.wrapping_add(correction)
        };

        let mut f = SZXYP_TABLE[usize::from(res)];
        if n_flag {
            f |= flags::N;
        }
        if ((old_a ^ res) & 0x10) != 0 {
            f |= flags::H;
        }
        if new_c {
            f |= flags::C;
        }
        self.a = res;
        self.write_flags(f);
    }

    #[inline]
    pub(crate) fn alu_cpl(&mut self) {
        self.a = !self.a;
        let f = (self.f & (flags::S | flags::Z | flags::PV | flags::C))
            | (self.a & flags::XY)
            | flags::H
            | flags::N;
        self.write_flags(f);
    }

    /// `SCF` (`0x37`): sets `C=1`, `H=0`, `N=0`; sets `X`/`Y` from `((F ^ prev_q) | A)`.
    #[inline]
    pub(crate) fn alu_scf(&mut self, prev_q: u8) {
        let xy = ((self.f ^ prev_q) | self.a) & flags::XY;
        let f = (self.f & (flags::S | flags::Z | flags::PV)) | xy | flags::C;
        self.write_flags(f);
    }

    /// `CCF` (`0x3F`): inverts `C`, copies old `C` into `H`, clears `N`; sets `X`/`Y` from `((F ^ prev_q) | A)`.
    #[inline]
    pub(crate) fn alu_ccf(&mut self, prev_q: u8) {
        let old_c = (self.f & flags::C) != 0;
        let xy = ((self.f ^ prev_q) | self.a) & flags::XY;
        let mut f = (self.f & (flags::S | flags::Z | flags::PV)) | xy;
        if old_c {
            f |= flags::H;
        } else {
            f |= flags::C;
        }
        self.write_flags(f);
    }

    // ---- Accumulator fast rotates (`RLCA`, `RRCA`, `RLA`, `RRA`) ----

    #[inline]
    pub(crate) fn alu_rlca(&mut self) {
        let carry = self.a >> 7;
        self.a = (self.a << 1) | carry;
        let f = (self.f & (flags::S | flags::Z | flags::PV)) | (self.a & flags::XY) | carry;
        self.write_flags(f);
    }

    #[inline]
    pub(crate) fn alu_rrca(&mut self) {
        let carry = self.a & 1;
        self.a = (self.a >> 1) | (carry << 7);
        let f = (self.f & (flags::S | flags::Z | flags::PV)) | (self.a & flags::XY) | carry;
        self.write_flags(f);
    }

    #[inline]
    pub(crate) fn alu_rla(&mut self) {
        let old_c = self.f & flags::C;
        let new_c = self.a >> 7;
        self.a = (self.a << 1) | old_c;
        let f = (self.f & (flags::S | flags::Z | flags::PV)) | (self.a & flags::XY) | new_c;
        self.write_flags(f);
    }

    #[inline]
    pub(crate) fn alu_rra(&mut self) {
        let old_c = self.f & flags::C;
        let new_c = self.a & 1;
        self.a = (self.a >> 1) | (old_c << 7);
        let f = (self.f & (flags::S | flags::Z | flags::PV)) | (self.a & flags::XY) | new_c;
        self.write_flags(f);
    }

    // ---- 16-bit ALU operations ----

    /// `ADD HL/IX/IY, rr`: updates `WZ = dst + 1`, preserves `S/Z/PV`, sets `H/C/XY`, clears `N`.
    #[inline]
    pub(crate) fn alu_add16(&mut self, dst: u16, src: u16) -> u16 {
        self.wz = dst.wrapping_add(1);
        let sum = u32::from(dst) + u32::from(src);
        let res = sum as u16;
        let mut f = (self.f & (flags::S | flags::Z | flags::PV)) | (((res >> 8) as u8) & flags::XY);
        if ((dst ^ src ^ res) & 0x1000) != 0 {
            f |= flags::H;
        }
        if sum > 0xFFFF {
            f |= flags::C;
        }
        self.write_flags(f);
        res
    }

    /// `ADC HL, rr`: updates `WZ = hl + 1`, computes full 16-bit flags.
    #[inline]
    pub(crate) fn alu_adc16(&mut self, src: u16) {
        let hl = self.hl();
        self.wz = hl.wrapping_add(1);
        let carry_in = u32::from(self.f & flags::C);
        let sum = u32::from(hl) + u32::from(src) + carry_in;
        let res = sum as u16;
        let hi = (res >> 8) as u8;
        let mut f = hi & (flags::S | flags::XY);
        if res == 0 {
            f |= flags::Z;
        }
        if ((hl ^ src ^ res) & 0x1000) != 0 {
            f |= flags::H;
        }
        if (!(hl ^ src) & (hl ^ res) & 0x8000) != 0 {
            f |= flags::PV;
        }
        if sum > 0xFFFF {
            f |= flags::C;
        }
        self.set_hl(res);
        self.write_flags(f);
    }

    /// `SBC HL, rr`: updates `WZ = hl + 1`, computes full 16-bit flags.
    #[inline]
    pub(crate) fn alu_sbc16(&mut self, src: u16) {
        let hl = self.hl();
        self.wz = hl.wrapping_add(1);
        let carry_in = i32::from(self.f & flags::C);
        let diff = i32::from(hl) - i32::from(src) - carry_in;
        let res = diff as u16;
        let hi = (res >> 8) as u8;
        let mut f = (hi & (flags::S | flags::XY)) | flags::N;
        if res == 0 {
            f |= flags::Z;
        }
        if ((hl ^ src ^ res) & 0x1000) != 0 {
            f |= flags::H;
        }
        if ((hl ^ src) & (hl ^ res) & 0x8000) != 0 {
            f |= flags::PV;
        }
        if diff < 0 {
            f |= flags::C;
        }
        self.set_hl(res);
        self.write_flags(f);
    }

    // ---- CB-prefix rotate / shift / bit operations ----

    #[inline]
    pub(crate) fn cb_rot_shift(&mut self, kind: u8, val: u8) -> u8 {
        let (res, carry) = match kind {
            0 => {
                // RLC
                let c = val >> 7;
                ((val << 1) | c, c)
            }
            1 => {
                // RRC
                let c = val & 1;
                ((val >> 1) | (c << 7), c)
            }
            2 => {
                // RL
                let old_c = self.f & flags::C;
                let c = val >> 7;
                ((val << 1) | old_c, c)
            }
            3 => {
                // RR
                let old_c = self.f & flags::C;
                let c = val & 1;
                ((val >> 1) | (old_c << 7), c)
            }
            4 => {
                // SLA
                let c = val >> 7;
                (val << 1, c)
            }
            5 => {
                // SRA
                let c = val & 1;
                (((val as i8) >> 1) as u8, c)
            }
            6 => {
                // SLL / SL1 (undocumented: shifts 1 into bit 0)
                let c = val >> 7;
                ((val << 1) | 1, c)
            }
            _ => {
                // SRL
                let c = val & 1;
                (val >> 1, c)
            }
        };
        self.write_flags(SZXYP_TABLE[usize::from(res)] | carry);
        res
    }

    /// `BIT bit, val` where `xy_src` supplies undocumented `X`/`Y` bits
    /// (`val` for register operands, `(self.wz >> 8) as u8` for `(HL)` and `(IX/IY+d)`).
    #[inline]
    pub(crate) fn cb_bit(&mut self, bit: u8, val: u8, xy_src: u8) {
        let masked = val & (1u8 << bit);
        let mut f = (self.f & flags::C) | flags::H | (xy_src & flags::XY);
        if masked == 0 {
            f |= flags::Z | flags::PV;
        }
        if (masked & 0x80) != 0 {
            f |= flags::S;
        }
        self.write_flags(f);
    }
}
