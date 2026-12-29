// SPDX-License-Identifier: MIT
//! Clean-room Sharp SM83 ALU, flag computation, `DAA`, 16-bit signed SP arithmetic,
//! and `CB`-prefixed rotate/shift/swap/bit operations.

use crate::{flags, CpuSm83};

impl CpuSm83 {
    // ---- 8-bit ALU operations ----

    #[inline]
    pub(crate) fn alu_add(&mut self, val: u8, carry_in: u8) {
        let a = self.a;
        let sum = u16::from(a) + u16::from(val) + u16::from(carry_in);
        let res = sum as u8;
        let mut f = 0u8;
        if res == 0 {
            f |= flags::Z;
        }
        if (a & 0x0F) + (val & 0x0F) + carry_in > 0x0F {
            f |= flags::H;
        }
        if sum > 0xFF {
            f |= flags::C;
        }
        self.a = res;
        self.f = f;
    }

    #[inline]
    pub(crate) fn alu_sub(&mut self, val: u8, carry_in: u8) {
        let a = self.a;
        let sub = u16::from(val) + u16::from(carry_in);
        let res = a.wrapping_sub(val).wrapping_sub(carry_in);
        let mut f = flags::N;
        if res == 0 {
            f |= flags::Z;
        }
        if u16::from(a & 0x0F) < u16::from(val & 0x0F) + u16::from(carry_in) {
            f |= flags::H;
        }
        if u16::from(a) < sub {
            f |= flags::C;
        }
        self.a = res;
        self.f = f;
    }

    #[inline]
    pub(crate) fn alu_and(&mut self, val: u8) {
        self.a &= val;
        self.f = flags::H | if self.a == 0 { flags::Z } else { 0 };
    }

    #[inline]
    pub(crate) fn alu_xor(&mut self, val: u8) {
        self.a ^= val;
        self.f = if self.a == 0 { flags::Z } else { 0 };
    }

    #[inline]
    pub(crate) fn alu_or(&mut self, val: u8) {
        self.a |= val;
        self.f = if self.a == 0 { flags::Z } else { 0 };
    }

    #[inline]
    pub(crate) fn alu_cp(&mut self, val: u8) {
        let a = self.a;
        let res = a.wrapping_sub(val);
        let mut f = flags::N;
        if res == 0 {
            f |= flags::Z;
        }
        if (a & 0x0F) < (val & 0x0F) {
            f |= flags::H;
        }
        if a < val {
            f |= flags::C;
        }
        self.f = f;
    }

    /// Dispatch one of the 8 standard ALU ops (`0=ADD, 1=ADC, 2=SUB, 3=SBC, 4=AND, 5=XOR, 6=OR, 7=CP`).
    #[inline]
    pub(crate) fn alu_op(&mut self, op: u8, val: u8) {
        match op {
            0 => self.alu_add(val, 0),
            1 => self.alu_add(val, u8::from((self.f & flags::C) != 0)),
            2 => self.alu_sub(val, 0),
            3 => self.alu_sub(val, u8::from((self.f & flags::C) != 0)),
            4 => self.alu_and(val),
            5 => self.alu_xor(val),
            6 => self.alu_or(val),
            _ => self.alu_cp(val),
        }
    }

    #[inline]
    pub(crate) fn alu_inc8(&mut self, val: u8) -> u8 {
        let res = val.wrapping_add(1);
        let mut f = self.f & flags::C;
        if res == 0 {
            f |= flags::Z;
        }
        if (val & 0x0F) == 0x0F {
            f |= flags::H;
        }
        self.f = f;
        res
    }

    #[inline]
    pub(crate) fn alu_dec8(&mut self, val: u8) -> u8 {
        let res = val.wrapping_sub(1);
        let mut f = (self.f & flags::C) | flags::N;
        if res == 0 {
            f |= flags::Z;
        }
        if (val & 0x0F) == 0x00 {
            f |= flags::H;
        }
        self.f = f;
        res
    }

    /// `DAA` (`0x27`): Decimal Adjust Accumulator.
    ///
    /// Exact Sharp SM83 behavior across all 256 × 16 `(A, F)` combinations:
    /// - Preserves `N`, always clears `H`, sets `Z = (A == 0)`, updates `C` only on addition (`N == 0`).
    #[inline]
    pub(crate) fn alu_daa(&mut self) {
        let mut a = self.a;
        let n = (self.f & flags::N) != 0;
        let h = (self.f & flags::H) != 0;
        let mut c = (self.f & flags::C) != 0;

        if !n {
            let mut adj = 0u8;
            if c || a > 0x99 {
                adj |= 0x60;
                c = true;
            }
            if h || (a & 0x0F) > 0x09 {
                adj |= 0x06;
            }
            a = a.wrapping_add(adj);
        } else {
            let mut adj = 0u8;
            if c {
                adj |= 0x60;
            }
            if h {
                adj |= 0x06;
            }
            a = a.wrapping_sub(adj);
        }

        self.a = a;
        let mut f = self.f & flags::N;
        if a == 0 {
            f |= flags::Z;
        }
        if c {
            f |= flags::C;
        }
        self.f = f;
    }

    #[inline]
    pub(crate) fn alu_cpl(&mut self) {
        self.a = !self.a;
        self.f = (self.f & (flags::Z | flags::C)) | flags::N | flags::H;
    }

    #[inline]
    pub(crate) fn alu_scf(&mut self) {
        self.f = (self.f & flags::Z) | flags::C;
    }

    #[inline]
    pub(crate) fn alu_ccf(&mut self) {
        self.f = (self.f & (flags::Z | flags::C)) ^ flags::C;
    }

    // ---- Accumulator fast rotates (SM83 always clears Z, N, H) ----

    #[inline]
    pub(crate) fn alu_rlca(&mut self) {
        let bit7 = self.a >> 7;
        self.a = (self.a << 1) | bit7;
        self.f = if bit7 != 0 { flags::C } else { 0 };
    }

    #[inline]
    pub(crate) fn alu_rrca(&mut self) {
        let bit0 = self.a & 1;
        self.a = (self.a >> 1) | (bit0 << 7);
        self.f = if bit0 != 0 { flags::C } else { 0 };
    }

    #[inline]
    pub(crate) fn alu_rla(&mut self) {
        let old_c = u8::from((self.f & flags::C) != 0);
        let bit7 = self.a >> 7;
        self.a = (self.a << 1) | old_c;
        self.f = if bit7 != 0 { flags::C } else { 0 };
    }

    #[inline]
    pub(crate) fn alu_rra(&mut self) {
        let old_c = u8::from((self.f & flags::C) != 0);
        let bit0 = self.a & 1;
        self.a = (self.a >> 1) | (old_c << 7);
        self.f = if bit0 != 0 { flags::C } else { 0 };
    }

    // ---- 16-bit ALU operations ----

    /// `ADD HL, rr`: preserves `Z`, clears `N`, sets `H` (bit 11 carry) and `C` (bit 15 carry).
    #[inline]
    pub(crate) fn alu_add_hl(&mut self, rhs: u16) {
        let hl = self.hl();
        let sum = u32::from(hl) + u32::from(rhs);
        let mut f = self.f & flags::Z;
        if (hl & 0x0FFF) + (rhs & 0x0FFF) > 0x0FFF {
            f |= flags::H;
        }
        if sum > 0xFFFF {
            f |= flags::C;
        }
        self.set_hl(sum as u16);
        self.f = f;
    }

    /// Compute `SP + (e8 as i8)` for `ADD SP, e8` (`0xE8`) and `LD HL, SP+e8` (`0xF8`).
    ///
    /// Both instructions clear `Z` and `N`, and compute `H` (bit 3 carry) and `C` (bit 7 carry)
    /// from the unsigned low-byte addition `(SP & 0xFF) + e8`.
    #[inline]
    pub(crate) fn alu_add_sp_e8(&mut self, e8: u8) -> u16 {
        let sp = self.sp;
        let offset = u16::from(e8);
        let mut f = 0u8;
        if (sp & 0x000F) + (offset & 0x000F) > 0x000F {
            f |= flags::H;
        }
        if (sp & 0x00FF) + offset > 0x00FF {
            f |= flags::C;
        }
        self.f = f;
        sp.wrapping_add(i16::from(e8 as i8) as u16)
    }

    // ---- CB-prefixed rotate / shift / SWAP / BIT operations ----

    /// Execute one of the 8 `CB 0x00..=0x3F` operations (`RLC/RRC/RL/RR/SLA/SRA/SWAP/SRL`).
    #[inline]
    pub(crate) fn cb_rot_shift(&mut self, op: u8, val: u8) -> u8 {
        let (res, carry) = match op {
            // RLC
            0 => {
                let c = (val & 0x80) != 0;
                ((val << 1) | u8::from(c), c)
            }
            // RRC
            1 => {
                let c = (val & 0x01) != 0;
                ((val >> 1) | (u8::from(c) << 7), c)
            }
            // RL
            2 => {
                let old_c = u8::from((self.f & flags::C) != 0);
                let c = (val & 0x80) != 0;
                ((val << 1) | old_c, c)
            }
            // RR
            3 => {
                let old_c = u8::from((self.f & flags::C) != 0);
                let c = (val & 0x01) != 0;
                ((val >> 1) | (old_c << 7), c)
            }
            // SLA
            4 => {
                let c = (val & 0x80) != 0;
                (val << 1, c)
            }
            // SRA
            5 => {
                let c = (val & 0x01) != 0;
                ((val >> 1) | (val & 0x80), c)
            }
            // SWAP
            6 => (val.rotate_left(4), false),
            // SRL
            _ => {
                let c = (val & 0x01) != 0;
                (val >> 1, c)
            }
        };

        let mut f = 0u8;
        if res == 0 {
            f |= flags::Z;
        }
        if carry {
            f |= flags::C;
        }
        self.f = f;
        res
    }

    /// `CB BIT bit, val`: sets `Z` if bit is 0, clears `N`, sets `H`, preserves `C`.
    #[inline]
    pub(crate) fn cb_bit(&mut self, bit: u8, val: u8) {
        let mut f = (self.f & flags::C) | flags::H;
        if (val & (1u8 << bit)) == 0 {
            f |= flags::Z;
        }
        self.f = f;
    }
}
