// SPDX-License-Identifier: MIT
//! Clean-room WDC 65C816 ALU operations (8-bit and 16-bit binary & CMOS BCD).

use crate::{flags, Cpu65816};

impl Cpu65816 {
    #[inline]
    pub(crate) fn set_nz8(&mut self, val: u8) {
        self.set_flag(flags::Z, val == 0);
        self.set_flag(flags::N, (val & 0x80) != 0);
    }

    #[inline]
    pub(crate) fn set_nz16(&mut self, val: u16) {
        self.set_flag(flags::Z, val == 0);
        self.set_flag(flags::N, (val & 0x8000) != 0);
    }

    #[inline]
    pub(crate) fn alu_ora8(&mut self, val: u8) {
        let res = (self.a as u8) | val;
        self.a = (self.a & 0xFF00) | u16::from(res);
        self.set_nz8(res);
    }

    #[inline]
    pub(crate) fn alu_ora16(&mut self, val: u16) {
        self.a |= val;
        self.set_nz16(self.a);
    }

    #[inline]
    pub(crate) fn alu_and8(&mut self, val: u8) {
        let res = (self.a as u8) & val;
        self.a = (self.a & 0xFF00) | u16::from(res);
        self.set_nz8(res);
    }

    #[inline]
    pub(crate) fn alu_and16(&mut self, val: u16) {
        self.a &= val;
        self.set_nz16(self.a);
    }

    #[inline]
    pub(crate) fn alu_eor8(&mut self, val: u8) {
        let res = (self.a as u8) ^ val;
        self.a = (self.a & 0xFF00) | u16::from(res);
        self.set_nz8(res);
    }

    #[inline]
    pub(crate) fn alu_eor16(&mut self, val: u16) {
        self.a ^= val;
        self.set_nz16(self.a);
    }

    /// 8-bit `ADC` supporting both binary and WDC 65C816 CMOS BCD modes.
    #[inline]
    pub(crate) fn alu_adc8(&mut self, val: u8) {
        let a = u32::from(self.a as u8);
        let v = u32::from(val);
        let c_in = u32::from(self.flag_c());

        if self.flag_d() {
            let mut n0 = (a & 0x0F) + (v & 0x0F) + c_in;
            if n0 > 0x09 {
                n0 += 0x06;
            }
            let c0 = u32::from(n0 > 0x0F);
            let mut n1 = (a & 0xF0) + (v & 0xF0) + (c0 << 4);
            let pre_adjust = n1 | (n0 & 0x0F);
            let v_flag = (!(a ^ v) & (a ^ pre_adjust) & 0x80) != 0;
            if n1 > 0x90 {
                n1 += 0x60;
            }
            let c_flag = n1 > 0xFF;
            let out = ((n1 & 0xF0) | (n0 & 0x0F)) as u8;
            self.set_flag(flags::C, c_flag);
            self.set_flag(flags::V, v_flag);
            self.a = (self.a & 0xFF00) | u16::from(out);
            self.set_nz8(out);
        } else {
            let sum = a + v + c_in;
            let out = sum as u8;
            self.set_flag(flags::C, sum > 0xFF);
            self.set_flag(flags::V, (!(a ^ v) & (a ^ sum) & 0x80) != 0);
            self.a = (self.a & 0xFF00) | u16::from(out);
            self.set_nz8(out);
        }
    }

    /// 16-bit `ADC` supporting both binary and WDC 65C816 CMOS BCD modes.
    #[inline]
    pub(crate) fn alu_adc16(&mut self, val: u16) {
        let a = u32::from(self.a);
        let v = u32::from(val);
        let c_in = u32::from(self.flag_c());

        if self.flag_d() {
            let mut n0 = (a & 0x000F) + (v & 0x000F) + c_in;
            if n0 > 0x0009 {
                n0 += 0x0006;
            }
            let c0 = u32::from(n0 > 0x000F);

            let mut n1 = ((a >> 4) & 0x0F) + ((v >> 4) & 0x0F) + c0;
            if n1 > 0x09 {
                n1 += 0x06;
            }
            let c1 = u32::from(n1 > 0x0F);

            let mut n2 = ((a >> 8) & 0x0F) + ((v >> 8) & 0x0F) + c1;
            if n2 > 0x09 {
                n2 += 0x06;
            }
            let c2 = u32::from(n2 > 0x0F);

            let mut n3 = ((a >> 12) & 0x0F) + ((v >> 12) & 0x0F) + c2;
            let pre_adjust =
                ((n3 & 0x0F) << 12) | ((n2 & 0x0F) << 8) | ((n1 & 0x0F) << 4) | (n0 & 0x0F);
            let v_flag = (!(a ^ v) & (a ^ pre_adjust) & 0x8000) != 0;
            if n3 > 0x09 {
                n3 += 0x06;
            }
            let c_flag = n3 > 0x0F;

            let out = (((n3 & 0x0F) << 12) | ((n2 & 0x0F) << 8) | ((n1 & 0x0F) << 4) | (n0 & 0x0F))
                as u16;
            self.set_flag(flags::C, c_flag);
            self.set_flag(flags::V, v_flag);
            self.a = out;
            self.set_nz16(out);
        } else {
            let sum = a + v + c_in;
            let out = sum as u16;
            self.set_flag(flags::C, sum > 0xFFFF);
            self.set_flag(flags::V, (!(a ^ v) & (a ^ sum) & 0x8000) != 0);
            self.a = out;
            self.set_nz16(out);
        }
    }

    /// 8-bit `SBC` supporting both binary and WDC 65C816 CMOS BCD modes.
    #[inline]
    pub(crate) fn alu_sbc8(&mut self, val: u8) {
        let a = i32::from(self.a as u8);
        let v = i32::from(!val);
        let c_in = i32::from(self.flag_c());

        if self.flag_d() {
            let mut n0 = (a & 0x0F) + (v & 0x0F) + c_in;
            if n0 <= 0x0F {
                n0 -= 0x06;
            }
            let c0 = i32::from(n0 > 0x0F);
            let mut n1 = (a & 0xF0) + (v & 0xF0) + (c0 << 4);
            let pre_adjust = n1 | (n0 & 0x0F);
            let v_flag = (!(a ^ v) & (a ^ pre_adjust) & 0x80) != 0;
            let c_flag = n1 > 0xFF;
            if !c_flag {
                n1 -= 0x60;
            }
            let out = ((n1 & 0xF0) | (n0 & 0x0F)) as u8;
            self.set_flag(flags::C, c_flag);
            self.set_flag(flags::V, v_flag);
            self.a = (self.a & 0xFF00) | u16::from(out);
            self.set_nz8(out);
        } else {
            let sum = a + v + c_in;
            let out = sum as u8;
            self.set_flag(flags::C, sum > 0xFF);
            self.set_flag(flags::V, (!(a ^ v) & (a ^ sum) & 0x80) != 0);
            self.a = (self.a & 0xFF00) | u16::from(out);
            self.set_nz8(out);
        }
    }

    /// 16-bit `SBC` supporting both binary and WDC 65C816 CMOS BCD modes.
    #[inline]
    pub(crate) fn alu_sbc16(&mut self, val: u16) {
        let a = i32::from(self.a);
        let v = i32::from(!val);
        let c_in = i32::from(self.flag_c());

        if self.flag_d() {
            let mut n0 = (a & 0x000F) + (v & 0x000F) + c_in;
            if n0 <= 0x000F {
                n0 -= 0x0006;
            }
            let c0 = i32::from(n0 > 0x000F);

            let mut n1 = ((a >> 4) & 0x0F) + ((v >> 4) & 0x0F) + c0;
            if n1 <= 0x0F {
                n1 -= 0x06;
            }
            let c1 = i32::from(n1 > 0x0F);

            let mut n2 = ((a >> 8) & 0x0F) + ((v >> 8) & 0x0F) + c1;
            if n2 <= 0x0F {
                n2 -= 0x06;
            }
            let c2 = i32::from(n2 > 0x0F);

            let mut n3 = ((a >> 12) & 0x0F) + ((v >> 12) & 0x0F) + c2;
            let pre_adjust =
                ((n3 & 0x0F) << 12) | ((n2 & 0x0F) << 8) | ((n1 & 0x0F) << 4) | (n0 & 0x0F);
            let v_flag = (!(a ^ v) & (a ^ pre_adjust) & 0x8000) != 0;
            let c_flag = n3 > 0x0F;
            if !c_flag {
                n3 -= 0x06;
            }

            let out = (((n3 & 0x0F) << 12) | ((n2 & 0x0F) << 8) | ((n1 & 0x0F) << 4) | (n0 & 0x0F))
                as u16;
            self.set_flag(flags::C, c_flag);
            self.set_flag(flags::V, v_flag);
            self.a = out;
            self.set_nz16(out);
        } else {
            let sum = a + v + c_in;
            let out = sum as u16;
            self.set_flag(flags::C, sum > 0xFFFF);
            self.set_flag(flags::V, (!(a ^ v) & (a ^ sum) & 0x8000) != 0);
            self.a = out;
            self.set_nz16(out);
        }
    }

    #[inline]
    pub(crate) fn alu_cmp8(&mut self, reg: u8, val: u8) {
        let diff = reg.wrapping_sub(val);
        self.set_flag(flags::C, reg >= val);
        self.set_nz8(diff);
    }

    #[inline]
    pub(crate) fn alu_cmp16(&mut self, reg: u16, val: u16) {
        let diff = reg.wrapping_sub(val);
        self.set_flag(flags::C, reg >= val);
        self.set_nz16(diff);
    }

    #[inline]
    pub(crate) fn alu_bit8(&mut self, val: u8) {
        self.set_flag(flags::Z, ((self.a as u8) & val) == 0);
        self.set_flag(flags::V, (val & 0x40) != 0);
        self.set_flag(flags::N, (val & 0x80) != 0);
    }

    #[inline]
    pub(crate) fn alu_bit16(&mut self, val: u16) {
        self.set_flag(flags::Z, (self.a & val) == 0);
        self.set_flag(flags::V, (val & 0x4000) != 0);
        self.set_flag(flags::N, (val & 0x8000) != 0);
    }

    #[inline]
    pub(crate) fn alu_asl8(&mut self, val: u8) -> u8 {
        self.set_flag(flags::C, (val & 0x80) != 0);
        let res = val << 1;
        self.set_nz8(res);
        res
    }

    #[inline]
    pub(crate) fn alu_asl16(&mut self, val: u16) -> u16 {
        self.set_flag(flags::C, (val & 0x8000) != 0);
        let res = val << 1;
        self.set_nz16(res);
        res
    }

    #[inline]
    pub(crate) fn alu_lsr8(&mut self, val: u8) -> u8 {
        self.set_flag(flags::C, (val & 0x01) != 0);
        let res = val >> 1;
        self.set_nz8(res);
        res
    }

    #[inline]
    pub(crate) fn alu_lsr16(&mut self, val: u16) -> u16 {
        self.set_flag(flags::C, (val & 0x0001) != 0);
        let res = val >> 1;
        self.set_nz16(res);
        res
    }

    #[inline]
    pub(crate) fn alu_rol8(&mut self, val: u8) -> u8 {
        let old_c = u8::from(self.flag_c());
        self.set_flag(flags::C, (val & 0x80) != 0);
        let res = (val << 1) | old_c;
        self.set_nz8(res);
        res
    }

    #[inline]
    pub(crate) fn alu_rol16(&mut self, val: u16) -> u16 {
        let old_c = u16::from(self.flag_c());
        self.set_flag(flags::C, (val & 0x8000) != 0);
        let res = (val << 1) | old_c;
        self.set_nz16(res);
        res
    }

    #[inline]
    pub(crate) fn alu_ror8(&mut self, val: u8) -> u8 {
        let old_c = u8::from(self.flag_c()) << 7;
        self.set_flag(flags::C, (val & 0x01) != 0);
        let res = (val >> 1) | old_c;
        self.set_nz8(res);
        res
    }

    #[inline]
    pub(crate) fn alu_ror16(&mut self, val: u16) -> u16 {
        let old_c = u16::from(self.flag_c()) << 15;
        self.set_flag(flags::C, (val & 0x0001) != 0);
        let res = (val >> 1) | old_c;
        self.set_nz16(res);
        res
    }

    #[inline]
    pub(crate) fn alu_inc8(&mut self, val: u8) -> u8 {
        let res = val.wrapping_add(1);
        self.set_nz8(res);
        res
    }

    #[inline]
    pub(crate) fn alu_inc16(&mut self, val: u16) -> u16 {
        let res = val.wrapping_add(1);
        self.set_nz16(res);
        res
    }

    #[inline]
    pub(crate) fn alu_dec8(&mut self, val: u8) -> u8 {
        let res = val.wrapping_sub(1);
        self.set_nz8(res);
        res
    }

    #[inline]
    pub(crate) fn alu_dec16(&mut self, val: u16) -> u16 {
        let res = val.wrapping_sub(1);
        self.set_nz16(res);
        res
    }

    #[inline]
    pub(crate) fn alu_tsb8(&mut self, val: u8) -> u8 {
        let a = self.a as u8;
        self.set_flag(flags::Z, (val & a) == 0);
        val | a
    }

    #[inline]
    pub(crate) fn alu_tsb16(&mut self, val: u16) -> u16 {
        self.set_flag(flags::Z, (val & self.a) == 0);
        val | self.a
    }

    #[inline]
    pub(crate) fn alu_trb8(&mut self, val: u8) -> u8 {
        let a = self.a as u8;
        self.set_flag(flags::Z, (val & a) == 0);
        val & !a
    }

    #[inline]
    pub(crate) fn alu_trb16(&mut self, val: u16) -> u16 {
        self.set_flag(flags::Z, (val & self.a) == 0);
        val & !self.a
    }
}
