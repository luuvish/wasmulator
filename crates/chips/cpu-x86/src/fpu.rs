// SPDX-License-Identifier: MIT
//! Complete Intel 80387 x87 Floating-Point Unit (`X87Fpu`):
//! 8-register stack (`ST(0)..ST(7)`), Control/Status/Tag words (`CW`/`SW`/`TW`),
//! `FIP`/`FDP`/`FOP`, full `D8..DF` escape instruction set, 16-bit & 32-bit
//! `FSTENV`/`FLDENV`/`FSAVE`/`FRSTOR`, and deterministic SaveState snapshot.

use serde::{Deserialize, Serialize};

use crate::bus::X86Bus;
use crate::fpu_math::{
    f64_atan2, f64_exp2m1, f64_log2, f64_log2p1, f64_sin_cos, Ext80, FpuPrec, FpuRound,
};
use crate::mmu::CpuResult;
use crate::state::{reg, X86State};

/// x87 Status Word (`SW`) flag bits.
pub mod sw {
    pub const IE: u16 = 1 << 0;
    pub const DE: u16 = 1 << 1;
    pub const ZE: u16 = 1 << 2;
    pub const OE: u16 = 1 << 3;
    pub const UE: u16 = 1 << 4;
    pub const PE: u16 = 1 << 5;
    pub const SF: u16 = 1 << 6;
    pub const ES: u16 = 1 << 7;
    pub const C0: u16 = 1 << 8;
    pub const C1: u16 = 1 << 9;
    pub const C2: u16 = 1 << 10;
    pub const TOP_MASK: u16 = 7 << 11;
    pub const TOP_SHIFT: u16 = 11;
    pub const C3: u16 = 1 << 14;
    pub const B: u16 = 1 << 15;
}

/// x87 Tag Word 2-bit tag encodings.
pub mod tag {
    pub const VALID: u8 = 0b00;
    pub const ZERO: u8 = 0b01;
    pub const SPECIAL: u8 = 0b10;
    pub const EMPTY: u8 = 0b11;
}

/// Complete architectural 80387 x87 FPU state.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct X87Fpu {
    /// Physical register file (`R0..R7`), indexed via `(top + i) & 7`.
    pub regs: [Ext80; 8],
    /// Control Word (`CW`, resets to `0x037F`).
    pub cw: u16,
    /// Status Word (`SW`, includes `TOP` in bits 13..=11).
    pub sw: u16,
    /// Tag Word (`TW`, 2 bits per physical register `R0..R7`, resets to `0xFFFF`).
    pub tw: u16,
    /// Last FPU instruction pointer offset (`FIP`).
    pub fip: u32,
    /// Last FPU instruction code segment selector (`FCS`).
    pub fcs: u16,
    /// Last FPU data operand offset (`FDP`).
    pub fdp: u32,
    /// Last FPU data operand segment selector (`FDS`).
    pub fds: u16,
    /// Last FPU 11-bit opcode (`FOP`).
    pub fop: u16,
}

/// Compact `serde` SaveState snapshot of [`X87Fpu`].
pub type X87Snapshot = X87Fpu;

impl Default for X87Fpu {
    fn default() -> Self {
        Self::new()
    }
}

impl X87Fpu {
    #[inline]
    pub fn new() -> Self {
        Self {
            regs: [Ext80::ZERO; 8],
            cw: 0x037F,
            sw: 0x0000,
            tw: 0xFFFF,
            fip: 0,
            fcs: 0,
            fdp: 0,
            fds: 0,
            fop: 0,
        }
    }

    /// Architectural `FINIT`/`FNINIT` hardware reset.
    pub fn reset(&mut self) {
        self.cw = 0x037F;
        self.sw = 0x0000;
        self.tw = 0xFFFF;
        self.fip = 0;
        self.fcs = 0;
        self.fdp = 0;
        self.fds = 0;
        self.fop = 0;
    }

    #[inline]
    pub fn snapshot(&self) -> X87Snapshot {
        self.clone()
    }

    #[inline]
    pub fn restore(&mut self, snap: &X87Snapshot) {
        *self = snap.clone();
    }

    /// Current stack-top pointer (`0..=7`).
    #[inline(always)]
    pub const fn top(&self) -> u8 {
        ((self.sw >> sw::TOP_SHIFT) & 7) as u8
    }

    #[inline(always)]
    pub fn set_top(&mut self, top: u8) {
        self.sw = (self.sw & !sw::TOP_MASK) | (u16::from(top & 7) << sw::TOP_SHIFT);
    }

    #[inline(always)]
    pub const fn phys_index(&self, st_i: u8) -> usize {
        ((self.top().wrapping_add(st_i)) & 7) as usize
    }

    #[inline(always)]
    pub const fn get_tag_phys(&self, phys: usize) -> u8 {
        ((self.tw >> ((phys & 7) * 2)) & 3) as u8
    }

    #[inline(always)]
    pub fn set_tag_phys(&mut self, phys: usize, t: u8) {
        let shift = (phys & 7) * 2;
        self.tw = (self.tw & !(3u16 << shift)) | (u16::from(t & 3) << shift);
    }

    #[inline(always)]
    pub const fn is_empty_st(&self, st_i: u8) -> bool {
        self.get_tag_phys(self.phys_index(st_i)) == tag::EMPTY
    }

    #[inline(always)]
    pub const fn st(&self, st_i: u8) -> Ext80 {
        self.regs[self.phys_index(st_i)]
    }

    #[inline]
    pub fn set_st(&mut self, st_i: u8, val: Ext80) {
        let p = self.phys_index(st_i);
        self.regs[p] = val;
        self.set_tag_phys(p, val.tag_bits());
    }

    #[inline(always)]
    pub const fn rounding(&self) -> FpuRound {
        FpuRound::from_cw(self.cw)
    }

    #[inline(always)]
    pub const fn precision(&self) -> FpuPrec {
        FpuPrec::from_cw(self.cw)
    }

    #[inline]
    pub fn set_exception(&mut self, exc_bits: u16) {
        self.sw |= exc_bits;
        let unmasked = (self.sw & 0x003F) & !(self.cw & 0x003F);
        if unmasked != 0 {
            self.sw |= sw::ES | sw::B;
        }
    }

    #[inline]
    pub fn clear_exceptions(&mut self) {
        self.sw &= !(0x00FF | sw::B);
    }

    #[inline]
    pub fn set_cc(&mut self, c3: bool, c2: bool, c1: bool, c0: bool) {
        self.sw &= !(sw::C3 | sw::C2 | sw::C1 | sw::C0);
        if c3 {
            self.sw |= sw::C3;
        }
        if c2 {
            self.sw |= sw::C2;
        }
        if c1 {
            self.sw |= sw::C1;
        }
        if c0 {
            self.sw |= sw::C0;
        }
    }

    /// Push `val` onto the x87 stack (decrementing `TOP` mod 8).
    /// Raises `IE | SF | C1` stack overflow and stores `INDEFINITE` if target slot is non-empty.
    pub fn push(&mut self, val: Ext80) {
        let new_top = self.top().wrapping_sub(1) & 7;
        self.set_top(new_top);
        let p = new_top as usize;
        if self.get_tag_phys(p) != tag::EMPTY {
            self.sw |= sw::C1;
            self.set_exception(sw::IE | sw::SF);
            self.regs[p] = Ext80::INDEFINITE;
            self.set_tag_phys(p, tag::SPECIAL);
        } else {
            self.sw &= !sw::C1;
            self.regs[p] = val;
            self.set_tag_phys(p, val.tag_bits());
        }
    }

    /// Read `ST(i)`, flagging stack underflow (`IE | SF`, `C1 = 0`) and returning `INDEFINITE`
    /// if the slot is marked empty.
    pub fn read_st(&mut self, st_i: u8) -> Ext80 {
        if self.is_empty_st(st_i) {
            self.sw &= !sw::C1;
            self.set_exception(sw::IE | sw::SF);
            Ext80::INDEFINITE
        } else {
            self.st(st_i)
        }
    }

    /// Pop the top element off the x87 stack (marking it `EMPTY` and incrementing `TOP` mod 8).
    pub fn pop(&mut self) {
        let p = self.top() as usize;
        self.set_tag_phys(p, tag::EMPTY);
        self.set_top(self.top().wrapping_add(1) & 7);
    }

    /// Read top element and pop.
    pub fn pop_val(&mut self) -> Ext80 {
        let v = self.read_st(0);
        self.pop();
        v
    }

    /// Execute an x87 binary arithmetic operation `op` (`0=ADD, 1=MUL, 2=COM, 3=COMP, 4=SUB, 5=SUBR, 6=DIV, 7=DIVR`).
    fn exec_arith(&mut self, op: u8, a: Ext80, b: Ext80) -> Option<Ext80> {
        let r = self.rounding();
        let p = self.precision();
        match op & 7 {
            0 => Some(a.add(b, r, p)),
            1 => Some(a.mul(b, r, p)),
            2 | 3 => {
                let (c3, c2, c0) = a.compare(b);
                if a.is_nan() || b.is_nan() {
                    self.set_exception(sw::IE);
                }
                self.set_cc(c3, c2, false, c0);
                None
            }
            4 => Some(a.sub(b, r, p)),
            5 => Some(b.sub(a, r, p)),
            6 => {
                if b.is_zero() && !a.is_zero() && !a.is_nan() && !a.is_inf() {
                    self.set_exception(sw::ZE);
                }
                Some(a.div(b, r, p))
            }
            _ => {
                if a.is_zero() && !b.is_zero() && !b.is_nan() && !b.is_inf() {
                    self.set_exception(sw::ZE);
                }
                Some(b.div(a, r, p))
            }
        }
    }
}

/// Execute an x87 escape instruction (`opcode` in `0xD8..=0xDF`).
///
/// `ea` is `Some((seg_idx, offset))` when `modrm < 0xC0`, or `None` for register forms.
pub fn exec_x87<B: X86Bus>(
    cpu: &mut X86State,
    bus: &mut B,
    opcode: u8,
    modrm: u8,
    ea: Option<(usize, u32)>,
    op32: bool,
    insn_eip: u32,
) -> CpuResult<u32> {
    let reg_op = (modrm >> 3) & 7;
    let rm = modrm & 7;

    // Non-control instructions update FIP/FCS/FOP (and FDP/FDS for memory operands).
    let is_no_wait_ctrl = matches!(
        (opcode, modrm),
        (0xD9, 0xD0) | (0xDB, 0xE2..=0xE4) | (0xDF, 0xE0)
    ) || (ea.is_some()
        && matches!(
            (opcode, reg_op),
            (0xD9, 6) | (0xD9, 7) | (0xDD, 6) | (0xDD, 7)
        ));

    if !is_no_wait_ctrl {
        cpu.fpu.fip = insn_eip;
        cpu.fpu.fcs = cpu.segs[crate::state::seg::CS].selector;
        cpu.fpu.fop = ((u16::from(opcode & 7)) << 8) | u16::from(modrm);
        if let Some((seg_idx, off)) = ea {
            cpu.fpu.fdp = off;
            cpu.fpu.fds = cpu.segs[seg_idx].selector;
        }
    }

    match (opcode, ea) {
        // ---- 0xD8 memory: m32fp arithmetic ----
        (0xD8, Some((seg_idx, off))) => {
            let bits = cpu.read_mem32(bus, seg_idx, off)?;
            let src = Ext80::from_f32(f32::from_bits(bits));
            let st0 = cpu.fpu.read_st(0);
            if let Some(res) = cpu.fpu.exec_arith(reg_op, st0, src) {
                cpu.fpu.set_st(0, res);
            } else if reg_op == 3 {
                cpu.fpu.pop();
            }
            Ok(24)
        }
        // ---- 0xD8 register: ST(0) op ST(i) ----
        (0xD8, None) => {
            let st0 = cpu.fpu.read_st(0);
            let sti = cpu.fpu.read_st(rm);
            if let Some(res) = cpu.fpu.exec_arith(reg_op, st0, sti) {
                cpu.fpu.set_st(0, res);
            } else if reg_op == 3 {
                cpu.fpu.pop();
            }
            Ok(18)
        }

        // ---- 0xD9 memory: FLD/FST/FSTP m32fp, FLDENV/FLDCW/FSTENV/FSTCW ----
        (0xD9, Some((seg_idx, off))) => match reg_op {
            0 => {
                // FLD m32fp
                let bits = cpu.read_mem32(bus, seg_idx, off)?;
                cpu.fpu.push(Ext80::from_f32(f32::from_bits(bits)));
                Ok(20)
            }
            2 | 3 => {
                // FST / FSTP m32fp
                let val = cpu.fpu.read_st(0);
                let f = val.to_f32(cpu.fpu.rounding());
                cpu.write_mem32(bus, seg_idx, off, f.to_bits())?;
                if reg_op == 3 {
                    cpu.fpu.pop();
                }
                Ok(24)
            }
            4 => {
                // FLDENV
                load_env(cpu, bus, seg_idx, off, op32)?;
                Ok(40)
            }
            5 => {
                // FLDCW
                cpu.fpu.cw = cpu.read_mem16(bus, seg_idx, off)?;
                Ok(19)
            }
            6 => {
                // FNSTENV
                store_env(cpu, bus, seg_idx, off, op32)?;
                cpu.fpu.cw |= 0x003F; // mask all exceptions after FNSTENV
                Ok(45)
            }
            7 => {
                // FNSTCW
                let cw = cpu.fpu.cw;
                cpu.write_mem16(bus, seg_idx, off, cw)?;
                Ok(15)
            }
            _ => Ok(10),
        },
        // ---- 0xD9 register: FLD ST(i), FXCH, constants, transcendentals ----
        (0xD9, None) => {
            exec_d9_reg(cpu, modrm)?;
            Ok(24)
        }

        // ---- 0xDA memory: m32int arithmetic ----
        (0xDA, Some((seg_idx, off))) => {
            let v = cpu.read_mem32(bus, seg_idx, off)? as i32;
            let src = Ext80::from_i64(i64::from(v));
            let st0 = cpu.fpu.read_st(0);
            if let Some(res) = cpu.fpu.exec_arith(reg_op, st0, src) {
                cpu.fpu.set_st(0, res);
            } else if reg_op == 3 {
                cpu.fpu.pop();
            }
            Ok(28)
        }
        // ---- 0xDA register: FUCOMPP (DA E9) ----
        (0xDA, None) => {
            if modrm == 0xE9 {
                let st0 = cpu.fpu.read_st(0);
                let st1 = cpu.fpu.read_st(1);
                let (c3, c2, c0) = st0.compare(st1);
                if st0.is_snan() || st1.is_snan() {
                    cpu.fpu.set_exception(sw::IE);
                }
                cpu.fpu.set_cc(c3, c2, false, c0);
                cpu.fpu.pop();
                cpu.fpu.pop();
            }
            Ok(18)
        }

        // ---- 0xDB memory: FILD/FIST/FISTP m32int, FLD/FSTP m80fp ----
        (0xDB, Some((seg_idx, off))) => match reg_op {
            0 => {
                // FILD m32int
                let v = cpu.read_mem32(bus, seg_idx, off)? as i32;
                cpu.fpu.push(Ext80::from_i64(i64::from(v)));
                Ok(22)
            }
            2 | 3 => {
                // FIST / FISTP m32int
                let val = cpu.fpu.read_st(0);
                let (i, inv) = val.to_i64(cpu.fpu.rounding());
                let out = if inv || i < i64::from(i32::MIN) || i > i64::from(i32::MAX) {
                    cpu.fpu.set_exception(sw::IE);
                    i32::MIN as u32
                } else {
                    (i as i32) as u32
                };
                cpu.write_mem32(bus, seg_idx, off, out)?;
                if reg_op == 3 {
                    cpu.fpu.pop();
                }
                Ok(26)
            }
            5 => {
                // FLD m80fp (exact 80-bit extended load!)
                let mut b = [0u8; 10];
                for (i, slot) in b.iter_mut().enumerate() {
                    *slot = cpu.read_mem8(bus, seg_idx, off.wrapping_add(i as u32))?;
                }
                cpu.fpu.push(Ext80::from_bytes(b));
                Ok(28)
            }
            7 => {
                // FSTP m80fp (exact 80-bit extended store!)
                let val = cpu.fpu.read_st(0);
                let b = val.to_bytes();
                for (i, &byte) in b.iter().enumerate() {
                    cpu.write_mem8(bus, seg_idx, off.wrapping_add(i as u32), byte)?;
                }
                cpu.fpu.pop();
                Ok(30)
            }
            _ => Ok(10),
        },
        // ---- 0xDB register: FCLEX (DB E2), FINIT (DB E3), FSETPM (DB E4) ----
        (0xDB, None) => {
            match modrm {
                0xE2 => cpu.fpu.clear_exceptions(),
                0xE3 => cpu.fpu.reset(),
                0xE0 | 0xE1 | 0xE4 => {} // FNENI/FNDISI/FSETPM no-ops on 387
                _ => {}
            }
            Ok(16)
        }

        // ---- 0xDC memory: m64fp arithmetic ----
        (0xDC, Some((seg_idx, off))) => {
            let lo = cpu.read_mem32(bus, seg_idx, off)?;
            let hi = cpu.read_mem32(bus, seg_idx, off.wrapping_add(4))?;
            let src = Ext80::from_f64(f64::from_bits(u64::from(lo) | (u64::from(hi) << 32)));
            let st0 = cpu.fpu.read_st(0);
            if let Some(res) = cpu.fpu.exec_arith(reg_op, st0, src) {
                cpu.fpu.set_st(0, res);
            } else if reg_op == 3 {
                cpu.fpu.pop();
            }
            Ok(26)
        }
        // ---- 0xDC register: ST(i) op ST(0) + undocumented FCOM/FCOMP ST(0), ST(i) aliases ----
        (0xDC, None) => {
            let st0 = cpu.fpu.read_st(0);
            let sti = cpu.fpu.read_st(rm);
            if reg_op == 2 || reg_op == 3 {
                // Undocumented 8087/287/387 aliases:
                // DC D0..D7 = FCOM ST(0), ST(i); DC D8..DF = FCOMP ST(0), ST(i).
                let _ = cpu.fpu.exec_arith(reg_op, st0, sti);
                if reg_op == 3 {
                    cpu.fpu.pop();
                }
            } else {
                // Intel encoding: DC E0..E7 is FSUBR ST(i), ST(0) = ST(0) - ST(i);
                // DC E8..EF is FSUB ST(i), ST(0) = ST(i) - ST(0);
                // DC F0..F7 is FDIVR ST(i), ST(0) = ST(0) / ST(i);
                // DC F8..FF is FDIV ST(i), ST(0) = ST(i) / ST(0).
                let mapped_op = match reg_op {
                    4 => 5,
                    5 => 4,
                    6 => 7,
                    7 => 6,
                    x => x,
                };
                if let Some(res) = cpu.fpu.exec_arith(mapped_op, sti, st0) {
                    cpu.fpu.set_st(rm, res);
                }
            }
            Ok(18)
        }

        // ---- 0xDD memory: FLD/FST/FSTP m64fp, FRSTOR/FNSAVE/FNSTSW ----
        (0xDD, Some((seg_idx, off))) => match reg_op {
            0 => {
                // FLD m64fp
                let lo = cpu.read_mem32(bus, seg_idx, off)?;
                let hi = cpu.read_mem32(bus, seg_idx, off.wrapping_add(4))?;
                let val = Ext80::from_f64(f64::from_bits(u64::from(lo) | (u64::from(hi) << 32)));
                cpu.fpu.push(val);
                Ok(22)
            }
            2 | 3 => {
                // FST / FSTP m64fp
                let val = cpu.fpu.read_st(0);
                let bits = val.to_f64(cpu.fpu.rounding()).to_bits();
                cpu.write_mem32(bus, seg_idx, off, bits as u32)?;
                cpu.write_mem32(bus, seg_idx, off.wrapping_add(4), (bits >> 32) as u32)?;
                if reg_op == 3 {
                    cpu.fpu.pop();
                }
                Ok(28)
            }
            4 => {
                // FRSTOR
                let env_len = load_env(cpu, bus, seg_idx, off, op32)?;
                let top = cpu.fpu.top();
                for i in 0..8u8 {
                    let mut b = [0u8; 10];
                    let base = off.wrapping_add(env_len + u32::from(i) * 10);
                    for (j, slot) in b.iter_mut().enumerate() {
                        *slot = cpu.read_mem8(bus, seg_idx, base.wrapping_add(j as u32))?;
                    }
                    let phys = ((top.wrapping_add(i)) & 7) as usize;
                    cpu.fpu.regs[phys] = Ext80::from_bytes(b);
                }
                Ok(95)
            }
            6 => {
                // FNSAVE
                let env_len = store_env(cpu, bus, seg_idx, off, op32)?;
                let top = cpu.fpu.top();
                for i in 0..8u8 {
                    let phys = ((top.wrapping_add(i)) & 7) as usize;
                    let b = cpu.fpu.regs[phys].to_bytes();
                    let base = off.wrapping_add(env_len + u32::from(i) * 10);
                    for (j, &byte) in b.iter().enumerate() {
                        cpu.write_mem8(bus, seg_idx, base.wrapping_add(j as u32), byte)?;
                    }
                }
                cpu.fpu.reset();
                Ok(110)
            }
            7 => {
                // FNSTSW m16
                let sw = cpu.fpu.sw;
                cpu.write_mem16(bus, seg_idx, off, sw)?;
                Ok(15)
            }
            _ => Ok(10),
        },
        // ---- 0xDD register: FFREE, FST/FSTP ST(i), FUCOM/FUCOMP ST(i) ----
        (0xDD, None) => {
            match reg_op {
                0 => {
                    // FFREE ST(i)
                    let p = cpu.fpu.phys_index(rm);
                    cpu.fpu.set_tag_phys(p, tag::EMPTY);
                }
                2 => {
                    // FST ST(i)
                    let v = cpu.fpu.read_st(0);
                    cpu.fpu.set_st(rm, v);
                }
                3 => {
                    // FSTP ST(i)
                    let v = cpu.fpu.read_st(0);
                    cpu.fpu.set_st(rm, v);
                    cpu.fpu.pop();
                }
                4 | 5 => {
                    // FUCOM / FUCOMP ST(i)
                    let st0 = cpu.fpu.read_st(0);
                    let sti = cpu.fpu.read_st(rm);
                    let (c3, c2, c0) = st0.compare(sti);
                    if st0.is_snan() || sti.is_snan() {
                        cpu.fpu.set_exception(sw::IE);
                    }
                    cpu.fpu.set_cc(c3, c2, false, c0);
                    if reg_op == 5 {
                        cpu.fpu.pop();
                    }
                }
                _ => {}
            }
            Ok(14)
        }

        // ---- 0xDE memory: m16int arithmetic ----
        (0xDE, Some((seg_idx, off))) => {
            let v = cpu.read_mem16(bus, seg_idx, off)? as i16;
            let src = Ext80::from_i64(i64::from(v));
            let st0 = cpu.fpu.read_st(0);
            if let Some(res) = cpu.fpu.exec_arith(reg_op, st0, src) {
                cpu.fpu.set_st(0, res);
            } else if reg_op == 3 {
                cpu.fpu.pop();
            }
            Ok(26)
        }
        // ---- 0xDE register: FADDP/FMULP/FCOMPP/FSUBRP/FSUBP/FDIVRP/FDIVP ----
        (0xDE, None) => {
            if modrm == 0xD9 {
                // FCOMPP
                let st0 = cpu.fpu.read_st(0);
                let st1 = cpu.fpu.read_st(1);
                let (c3, c2, c0) = st0.compare(st1);
                if st0.is_nan() || st1.is_nan() {
                    cpu.fpu.set_exception(sw::IE);
                }
                cpu.fpu.set_cc(c3, c2, false, c0);
                cpu.fpu.pop();
                cpu.fpu.pop();
            } else if reg_op == 2 {
                // Undocumented alias: DE D0..D7 = FCOMP ST(0), ST(i).
                let st0 = cpu.fpu.read_st(0);
                let sti = cpu.fpu.read_st(rm);
                let _ = cpu.fpu.exec_arith(2, st0, sti);
                cpu.fpu.pop();
            } else {
                let st0 = cpu.fpu.read_st(0);
                let sti = cpu.fpu.read_st(rm);
                let mapped_op = match reg_op {
                    4 => 5,
                    5 => 4,
                    6 => 7,
                    7 => 6,
                    x => x,
                };
                if let Some(res) = cpu.fpu.exec_arith(mapped_op, sti, st0) {
                    cpu.fpu.set_st(rm, res);
                }
                cpu.fpu.pop();
            }
            Ok(20)
        }

        // ---- 0xDF memory: FILD/FIST/FISTP m16int, FBLD/FBSTP, FILD/FISTP m64int ----
        (0xDF, Some((seg_idx, off))) => match reg_op {
            0 => {
                // FILD m16int
                let v = cpu.read_mem16(bus, seg_idx, off)? as i16;
                cpu.fpu.push(Ext80::from_i64(i64::from(v)));
                Ok(22)
            }
            2 | 3 => {
                // FIST / FISTP m16int
                let val = cpu.fpu.read_st(0);
                let (i, inv) = val.to_i64(cpu.fpu.rounding());
                let out = if inv || i < i64::from(i16::MIN) || i > i64::from(i16::MAX) {
                    cpu.fpu.set_exception(sw::IE);
                    i16::MIN as u16
                } else {
                    (i as i16) as u16
                };
                cpu.write_mem16(bus, seg_idx, off, out)?;
                if reg_op == 3 {
                    cpu.fpu.pop();
                }
                Ok(26)
            }
            4 => {
                // FBLD m80bcd
                let mut b = [0u8; 10];
                for (i, slot) in b.iter_mut().enumerate() {
                    *slot = cpu.read_mem8(bus, seg_idx, off.wrapping_add(i as u32))?;
                }
                cpu.fpu.push(Ext80::from_bcd80(b));
                Ok(48)
            }
            5 => {
                // FILD m64int
                let lo = cpu.read_mem32(bus, seg_idx, off)?;
                let hi = cpu.read_mem32(bus, seg_idx, off.wrapping_add(4))?;
                let v = (u64::from(lo) | (u64::from(hi) << 32)) as i64;
                cpu.fpu.push(Ext80::from_i64(v));
                Ok(28)
            }
            6 => {
                // FBSTP m80bcd
                let val = cpu.fpu.read_st(0);
                let (b, inv) = val.to_bcd80(cpu.fpu.rounding());
                if inv {
                    cpu.fpu.set_exception(sw::IE);
                }
                for (i, &byte) in b.iter().enumerate() {
                    cpu.write_mem8(bus, seg_idx, off.wrapping_add(i as u32), byte)?;
                }
                cpu.fpu.pop();
                Ok(60)
            }
            7 => {
                // FISTP m64int
                let val = cpu.fpu.read_st(0);
                let (i, inv) = val.to_i64(cpu.fpu.rounding());
                if inv {
                    cpu.fpu.set_exception(sw::IE);
                }
                let bits = i as u64;
                cpu.write_mem32(bus, seg_idx, off, bits as u32)?;
                cpu.write_mem32(bus, seg_idx, off.wrapping_add(4), (bits >> 32) as u32)?;
                cpu.fpu.pop();
                Ok(32)
            }
            _ => Ok(10),
        },
        // ---- 0xDF register: FFREEP ST(i) (DF C0..C7), FNSTSW AX (DF E0) ----
        (0xDF, None) => {
            if (0xC0..=0xC7).contains(&modrm) {
                let p = cpu.fpu.phys_index(rm);
                cpu.fpu.set_tag_phys(p, tag::EMPTY);
                cpu.fpu.pop();
            } else if modrm == 0xE0 {
                let sw = cpu.fpu.sw;
                cpu.set_reg16(reg::AX, sw);
            }
            Ok(14)
        }
        _ => Ok(10),
    }
}

fn exec_d9_reg(cpu: &mut X86State, modrm: u8) -> CpuResult<()> {
    let fpu = &mut cpu.fpu;
    match modrm {
        0xC0..=0xC7 => {
            // FLD ST(i)
            let v = fpu.read_st(modrm & 7);
            fpu.push(v);
        }
        0xC8..=0xCF => {
            // FXCH ST(i)
            let i = modrm & 7;
            let a = fpu.read_st(0);
            let b = fpu.read_st(i);
            fpu.set_st(0, b);
            fpu.set_st(i, a);
        }
        0xD0 => {} // FNOP
        0xE0 => {
            // FCHS
            let v = fpu.read_st(0);
            fpu.set_st(0, v.neg());
        }
        0xE1 => {
            // FABS
            let v = fpu.read_st(0);
            fpu.set_st(0, v.abs());
        }
        0xE4 => {
            // FTST
            let v = fpu.read_st(0);
            let (c3, c2, c0) = v.compare(Ext80::ZERO);
            if v.is_nan() {
                fpu.set_exception(sw::IE);
            }
            fpu.set_cc(c3, c2, false, c0);
        }
        0xE5 => {
            // FXAM
            let p = fpu.phys_index(0);
            let t = fpu.get_tag_phys(p);
            let v = fpu.regs[p];
            let c1 = v.sign;
            if t == tag::EMPTY {
                fpu.set_cc(true, false, c1, true); // 101 Empty
            } else if v.is_nan() {
                fpu.set_cc(false, false, c1, true); // 001 NaN
            } else if v.is_inf() {
                fpu.set_cc(false, true, c1, true); // 011 Infinity
            } else if v.is_zero() {
                fpu.set_cc(true, false, c1, false); // 100 Zero
            } else if v.is_denormal() {
                fpu.set_cc(true, true, c1, false); // 110 Denormal
            } else if v.is_unsupported() {
                fpu.set_cc(false, false, c1, false); // 000 Unsupported
            } else {
                fpu.set_cc(false, true, c1, false); // 010 Normal finite
            }
        }
        0xE8 => fpu.push(Ext80::ONE),  // FLD1
        0xE9 => fpu.push(Ext80::L2T),  // FLDL2T
        0xEA => fpu.push(Ext80::L2E),  // FLDL2E
        0xEB => fpu.push(Ext80::PI),   // FLDPI
        0xEC => fpu.push(Ext80::LG2),  // FLDLG2
        0xED => fpu.push(Ext80::LN2),  // FLDLN2
        0xEE => fpu.push(Ext80::ZERO), // FLDZ
        0xF0 => {
            // F2XM1: ST(0) = 2^ST(0) - 1
            let v = fpu.read_st(0);
            if v.is_nan() {
                fpu.set_st(0, Ext80::INDEFINITE);
            } else {
                let x = v.to_f64(FpuRound::NearestEven);
                let res = Ext80::from_f64(f64_exp2m1(x));
                fpu.set_st(0, res);
            }
        }
        0xF1 => {
            // FYL2X: ST(1) = ST(1) * log2(ST(0)), pop
            let x = fpu.read_st(0);
            let y = fpu.read_st(1);
            let r = fpu.rounding();
            let p = fpu.precision();
            let res = if x.is_nan() || y.is_nan() {
                Ext80::INDEFINITE
            } else if x.sign && !x.is_zero() {
                fpu.set_exception(sw::IE);
                Ext80::INDEFINITE
            } else {
                let lx = Ext80::from_f64(f64_log2(x.to_f64(FpuRound::NearestEven)));
                y.mul(lx, r, p)
            };
            fpu.set_st(1, res);
            fpu.pop();
        }
        0xF2 => {
            // FPTAN: ST(0) = tan(ST(0)), push 1.0
            let v = fpu.read_st(0);
            let x = v.to_f64(FpuRound::NearestEven);
            if x.abs() >= 9.223372036854776e18 {
                fpu.sw |= sw::C2;
            } else {
                fpu.sw &= !sw::C2;
                let (s, c) = f64_sin_cos(x);
                let res = if c == 0.0 {
                    if s.is_sign_negative() {
                        Ext80::NEG_INF
                    } else {
                        Ext80::POS_INF
                    }
                } else {
                    Ext80::from_f64(s / c)
                };
                fpu.set_st(0, res);
                fpu.push(Ext80::ONE);
            }
        }
        0xF3 => {
            // FPATAN: ST(1) = atan2(ST(1), ST(0)), pop
            let x = fpu.read_st(0).to_f64(FpuRound::NearestEven);
            let y = fpu.read_st(1).to_f64(FpuRound::NearestEven);
            let res = Ext80::from_f64(f64_atan2(y, x));
            fpu.set_st(1, res);
            fpu.pop();
        }
        0xF4 => {
            // FXTRACT
            let v = fpu.read_st(0);
            let (exp_v, sig_v) = v.extract();
            if v.is_zero() {
                fpu.set_exception(sw::ZE);
            }
            fpu.set_st(0, exp_v);
            fpu.push(sig_v);
        }
        0xF5 => {
            // FPREM1 (IEEE)
            let a = fpu.read_st(0);
            let b = fpu.read_st(1);
            if a.is_inf() || b.is_zero() || a.is_snan() || b.is_snan() {
                fpu.set_exception(sw::IE);
            }
            let (rem, q, complete) = a.partial_rem(b, true);
            fpu.set_st(0, rem);
            fpu.set_cc((q & 2) != 0, !complete, (q & 1) != 0, (q & 4) != 0);
        }
        0xF6 => {
            // FDECSTP
            fpu.sw &= !sw::C1;
            fpu.set_top(fpu.top().wrapping_sub(1) & 7);
        }
        0xF7 => {
            // FINCSTP
            fpu.sw &= !sw::C1;
            fpu.set_top(fpu.top().wrapping_add(1) & 7);
        }
        0xF8 => {
            // FPREM (truncated)
            let a = fpu.read_st(0);
            let b = fpu.read_st(1);
            if a.is_inf() || b.is_zero() || a.is_snan() || b.is_snan() {
                fpu.set_exception(sw::IE);
            }
            let (rem, q, complete) = a.partial_rem(b, false);
            fpu.set_st(0, rem);
            fpu.set_cc((q & 2) != 0, !complete, (q & 1) != 0, (q & 4) != 0);
        }
        0xF9 => {
            // FYL2XP1: ST(1) = ST(1) * log2(1 + ST(0)), pop
            let x = fpu.read_st(0);
            let y = fpu.read_st(1);
            let r = fpu.rounding();
            let p = fpu.precision();
            let lx = Ext80::from_f64(f64_log2p1(x.to_f64(FpuRound::NearestEven)));
            let res = y.mul(lx, r, p);
            fpu.set_st(1, res);
            fpu.pop();
        }
        0xFA => {
            // FSQRT
            let v = fpu.read_st(0);
            if v.sign && !v.is_zero() && !v.is_nan() {
                fpu.set_exception(sw::IE);
            }
            let r = fpu.rounding();
            let p = fpu.precision();
            fpu.set_st(0, v.sqrt(r, p));
        }
        0xFB => {
            // FSINCOS: ST(0) = sin(x), push cos(x)
            let v = fpu.read_st(0);
            let x = v.to_f64(FpuRound::NearestEven);
            if x.abs() >= 9.223372036854776e18 {
                fpu.sw |= sw::C2;
            } else {
                fpu.sw &= !sw::C2;
                let (s, c) = f64_sin_cos(x);
                fpu.set_st(0, Ext80::from_f64(s));
                fpu.push(Ext80::from_f64(c));
            }
        }
        0xFC => {
            // FRNDINT
            let v = fpu.read_st(0);
            let r = fpu.rounding();
            fpu.set_st(0, v.round_to_int(r));
        }
        0xFD => {
            // FSCALE
            let st0 = fpu.read_st(0);
            let st1 = fpu.read_st(1);
            let r = fpu.rounding();
            let p = fpu.precision();
            fpu.set_st(0, st0.scale(st1, r, p));
        }
        0xFE => {
            // FSIN
            let v = fpu.read_st(0);
            let x = v.to_f64(FpuRound::NearestEven);
            if x.abs() >= 9.223372036854776e18 {
                fpu.sw |= sw::C2;
            } else {
                fpu.sw &= !sw::C2;
                let (s, _) = f64_sin_cos(x);
                fpu.set_st(0, Ext80::from_f64(s));
            }
        }
        0xFF => {
            // FCOS
            let v = fpu.read_st(0);
            let x = v.to_f64(FpuRound::NearestEven);
            if x.abs() >= 9.223372036854776e18 {
                fpu.sw |= sw::C2;
            } else {
                fpu.sw &= !sw::C2;
                let (_, c) = f64_sin_cos(x);
                fpu.set_st(0, Ext80::from_f64(c));
            }
        }
        _ => {}
    }
    Ok(())
}

/// Store x87 environment (`FSTENV` / `FSAVE`), returning byte size written (`14` or `28`).
fn store_env<B: X86Bus>(
    cpu: &mut X86State,
    bus: &mut B,
    seg_idx: usize,
    off: u32,
    op32: bool,
) -> CpuResult<u32> {
    let cw = cpu.fpu.cw;
    let sw = cpu.fpu.sw;
    let tw = cpu.fpu.tw;
    let fip = cpu.fpu.fip;
    let fcs = cpu.fpu.fcs;
    let fdp = cpu.fpu.fdp;
    let fds = cpu.fpu.fds;
    let fop = cpu.fpu.fop;
    let pm = cpu.is_pm() && !cpu.is_v86();

    if op32 {
        cpu.write_mem32(bus, seg_idx, off, u32::from(cw) | 0xFFFF_0000)?;
        cpu.write_mem32(
            bus,
            seg_idx,
            off.wrapping_add(4),
            u32::from(sw) | 0xFFFF_0000,
        )?;
        cpu.write_mem32(
            bus,
            seg_idx,
            off.wrapping_add(8),
            u32::from(tw) | 0xFFFF_0000,
        )?;
        if pm {
            cpu.write_mem32(bus, seg_idx, off.wrapping_add(12), fip)?;
            cpu.write_mem32(
                bus,
                seg_idx,
                off.wrapping_add(16),
                u32::from(fcs) | (u32::from(fop & 0x7FF) << 16),
            )?;
            cpu.write_mem32(bus, seg_idx, off.wrapping_add(20), fdp)?;
            cpu.write_mem32(bus, seg_idx, off.wrapping_add(24), u32::from(fds))?;
        } else {
            let lin_ip = (u32::from(fcs) << 4).wrapping_add(fip);
            let lin_dp = (u32::from(fds) << 4).wrapping_add(fdp);
            cpu.write_mem32(bus, seg_idx, off.wrapping_add(12), lin_ip & 0xFFFF)?;
            cpu.write_mem32(
                bus,
                seg_idx,
                off.wrapping_add(16),
                ((lin_ip & 0x0FFF_0000) >> 4) | u32::from(fop & 0x7FF),
            )?;
            cpu.write_mem32(bus, seg_idx, off.wrapping_add(20), lin_dp & 0xFFFF)?;
            cpu.write_mem32(
                bus,
                seg_idx,
                off.wrapping_add(24),
                (lin_dp & 0x0FFF_0000) >> 4,
            )?;
        }
        Ok(28)
    } else {
        cpu.write_mem16(bus, seg_idx, off, cw)?;
        cpu.write_mem16(bus, seg_idx, off.wrapping_add(2), sw)?;
        cpu.write_mem16(bus, seg_idx, off.wrapping_add(4), tw)?;
        if pm {
            cpu.write_mem16(bus, seg_idx, off.wrapping_add(6), fip as u16)?;
            cpu.write_mem16(bus, seg_idx, off.wrapping_add(8), fcs)?;
            cpu.write_mem16(bus, seg_idx, off.wrapping_add(10), fdp as u16)?;
            cpu.write_mem16(bus, seg_idx, off.wrapping_add(12), fds)?;
        } else {
            let lin_ip = (u32::from(fcs) << 4).wrapping_add(fip);
            let lin_dp = (u32::from(fds) << 4).wrapping_add(fdp);
            cpu.write_mem16(bus, seg_idx, off.wrapping_add(6), lin_ip as u16)?;
            cpu.write_mem16(
                bus,
                seg_idx,
                off.wrapping_add(8),
                (((lin_ip >> 4) as u16) & 0xF000) | (fop & 0x7FF),
            )?;
            cpu.write_mem16(bus, seg_idx, off.wrapping_add(10), lin_dp as u16)?;
            cpu.write_mem16(
                bus,
                seg_idx,
                off.wrapping_add(12),
                ((lin_dp >> 4) as u16) & 0xF000,
            )?;
        }
        Ok(14)
    }
}

/// Load x87 environment (`FLDENV` / `FRSTOR`), returning byte size read (`14` or `28`).
fn load_env<B: X86Bus>(
    cpu: &mut X86State,
    bus: &mut B,
    seg_idx: usize,
    off: u32,
    op32: bool,
) -> CpuResult<u32> {
    let pm = cpu.is_pm() && !cpu.is_v86();
    if op32 {
        let cw = cpu.read_mem32(bus, seg_idx, off)? as u16;
        let sw = cpu.read_mem32(bus, seg_idx, off.wrapping_add(4))? as u16;
        let tw = cpu.read_mem32(bus, seg_idx, off.wrapping_add(8))? as u16;
        let w3 = cpu.read_mem32(bus, seg_idx, off.wrapping_add(12))?;
        let w4 = cpu.read_mem32(bus, seg_idx, off.wrapping_add(16))?;
        let w5 = cpu.read_mem32(bus, seg_idx, off.wrapping_add(20))?;
        let w6 = cpu.read_mem32(bus, seg_idx, off.wrapping_add(24))?;
        cpu.fpu.cw = cw;
        cpu.fpu.sw = sw;
        cpu.fpu.tw = tw;
        if pm {
            cpu.fpu.fip = w3;
            cpu.fpu.fcs = w4 as u16;
            cpu.fpu.fop = ((w4 >> 16) & 0x7FF) as u16;
            cpu.fpu.fdp = w5;
            cpu.fpu.fds = w6 as u16;
        } else {
            cpu.fpu.fip = (w3 & 0xFFFF) | ((w4 & 0x0FFF_0000) << 4);
            cpu.fpu.fcs = 0;
            cpu.fpu.fop = (w4 & 0x7FF) as u16;
            cpu.fpu.fdp = (w5 & 0xFFFF) | ((w6 & 0x0FFF_0000) << 4);
            cpu.fpu.fds = 0;
        }
        Ok(28)
    } else {
        let cw = cpu.read_mem16(bus, seg_idx, off)?;
        let sw = cpu.read_mem16(bus, seg_idx, off.wrapping_add(2))?;
        let tw = cpu.read_mem16(bus, seg_idx, off.wrapping_add(4))?;
        let w3 = cpu.read_mem16(bus, seg_idx, off.wrapping_add(6))?;
        let w4 = cpu.read_mem16(bus, seg_idx, off.wrapping_add(8))?;
        let w5 = cpu.read_mem16(bus, seg_idx, off.wrapping_add(10))?;
        let w6 = cpu.read_mem16(bus, seg_idx, off.wrapping_add(12))?;
        cpu.fpu.cw = cw;
        cpu.fpu.sw = sw;
        cpu.fpu.tw = tw;
        if pm {
            cpu.fpu.fip = u32::from(w3);
            cpu.fpu.fcs = w4;
            cpu.fpu.fdp = u32::from(w5);
            cpu.fpu.fds = w6;
        } else {
            cpu.fpu.fip = u32::from(w3) | ((u32::from(w4 & 0xF000)) << 4);
            cpu.fpu.fcs = 0;
            cpu.fpu.fop = w4 & 0x7FF;
            cpu.fpu.fdp = u32::from(w5) | ((u32::from(w6 & 0xF000)) << 4);
            cpu.fpu.fds = 0;
        }
        Ok(14)
    }
}
