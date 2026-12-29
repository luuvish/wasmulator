// SPDX-License-Identifier: MIT
//! Clean-room WDC 65C816 instruction execution engine.
//!
//! Every single CPU cycle maps 1-to-1 to a [`Bus65816`] read, write, or `idle`
//! (`IO`) call, preserving exact instruction-level cycle counts, WDC 65C816
//! addressing wrap semantics (emulation vs. native mode), 16-bit RMW write
//! order, and hardware interrupt timing.

use crate::{flags, vectors, Bus65816, Cpu65816};

#[inline]
const fn bank24(bank: u8, addr: u16) -> u32 {
    ((bank as u32) << 16) | (addr as u32)
}

#[inline]
const fn add24(addr: u32, delta: u32) -> u32 {
    addr.wrapping_add(delta) & 0x00FF_FFFF
}

/// Addressing target distinguishing Bank `$00` 16-bit-wrapping operands
/// (`dp`, `dp,X`, `dp,Y`, `sr,S`) from 24-bit linear operands (`abs`, `abs,X`,
/// `abs,Y`, `abs_long`, `abs_long,X`, indirects).
#[derive(Copy, Clone)]
enum EffAddr {
    Bank0(u16),
    Linear(u32),
}

impl Cpu65816 {
    // ---- Low-level bus cycle primitives ----

    #[inline]
    fn bus_read<B: Bus65816>(&self, bus: &mut B, addr: u32, cyc: &mut u8) -> u8 {
        *cyc += 1;
        bus.read(addr & 0x00FF_FFFF)
    }

    #[inline]
    fn bus_read_opcode<B: Bus65816>(&self, bus: &mut B, addr: u32, cyc: &mut u8) -> u8 {
        *cyc += 1;
        bus.read_opcode(addr & 0x00FF_FFFF)
    }

    #[inline]
    fn bus_read_vector<B: Bus65816>(&self, bus: &mut B, addr: u16, cyc: &mut u8) -> u8 {
        *cyc += 1;
        bus.read_vector(u32::from(addr))
    }

    #[inline]
    fn bus_write<B: Bus65816>(&self, bus: &mut B, addr: u32, val: u8, cyc: &mut u8) {
        *cyc += 1;
        bus.write(addr & 0x00FF_FFFF, val);
    }

    #[inline]
    fn bus_idle<B: Bus65816>(&self, bus: &mut B, cyc: &mut u8) {
        *cyc += 1;
        bus.idle();
    }

    #[inline]
    fn fetch_opcode<B: Bus65816>(&mut self, bus: &mut B, cyc: &mut u8) -> u8 {
        let addr = bank24(self.pbr, self.pc);
        self.pc = self.pc.wrapping_add(1);
        self.bus_read_opcode(bus, addr, cyc)
    }

    #[inline]
    fn fetch_pc8<B: Bus65816>(&mut self, bus: &mut B, cyc: &mut u8) -> u8 {
        let addr = bank24(self.pbr, self.pc);
        self.pc = self.pc.wrapping_add(1);
        self.bus_read(bus, addr, cyc)
    }

    #[inline]
    fn fetch_pc16<B: Bus65816>(&mut self, bus: &mut B, cyc: &mut u8) -> u16 {
        let lo = self.fetch_pc8(bus, cyc);
        let hi = self.fetch_pc8(bus, cyc);
        u16::from_le_bytes([lo, hi])
    }

    // ---- Stack helpers ----

    /// Push one byte using legacy 6502/65C02 wrapping (`$01xx` when `E = 1`).
    #[inline]
    fn push_emul<B: Bus65816>(&mut self, bus: &mut B, val: u8, cyc: &mut u8) {
        if self.emulation {
            let addr = 0x0100 | (self.s & 0x00FF);
            self.s = 0x0100 | (self.s.wrapping_sub(1) & 0x00FF);
            self.bus_write(bus, u32::from(addr), val, cyc);
        } else {
            let addr = self.s;
            self.s = self.s.wrapping_sub(1);
            self.bus_write(bus, u32::from(addr), val, cyc);
        }
    }

    /// Pull one byte using legacy 6502/65C02 wrapping (`$01xx` when `E = 1`).
    #[inline]
    fn pull_emul<B: Bus65816>(&mut self, bus: &mut B, cyc: &mut u8) -> u8 {
        if self.emulation {
            self.s = 0x0100 | (self.s.wrapping_add(1) & 0x00FF);
            self.bus_read(bus, u32::from(self.s), cyc)
        } else {
            self.s = self.s.wrapping_add(1);
            self.bus_read(bus, u32::from(self.s), cyc)
        }
    }

    /// Push one byte using native 16-bit `S` (used by new 65C816 stack ops like
    /// `PEA`/`PEI`/`PER`/`PHD`/`PHB`/`PHK`/`JSL`/`JSR (a,x)`, which may cross
    /// `$0100` mid-instruction in `E = 1` before clamping `SH = 0x01` at end).
    #[inline]
    fn push_native<B: Bus65816>(&mut self, bus: &mut B, val: u8, cyc: &mut u8) {
        let addr = self.s;
        self.s = self.s.wrapping_sub(1);
        self.bus_write(bus, u32::from(addr), val, cyc);
    }

    /// Pull one byte using native 16-bit `S` (used by new 65C816 stack ops like
    /// `PLD`/`PLB`/`RTL`, which may cross `$01FF` mid-instruction in `E = 1`
    /// before clamping `SH = 0x01` at end).
    #[inline]
    fn pull_native<B: Bus65816>(&mut self, bus: &mut B, cyc: &mut u8) -> u8 {
        self.s = self.s.wrapping_add(1);
        self.bus_read(bus, u32::from(self.s), cyc)
    }

    /// Enforce `SH = 0x01` at the end of new 65C816 stack ops when `E = 1`.
    #[inline]
    fn fix_emul_stack_high(&mut self) {
        if self.emulation {
            self.s = 0x0100 | (self.s & 0x00FF);
        }
    }

    // ---- Effective-address read/write/RMW helpers ----

    #[inline]
    fn read8<B: Bus65816>(&self, bus: &mut B, ea: EffAddr, cyc: &mut u8) -> u8 {
        match ea {
            EffAddr::Bank0(a) => self.bus_read(bus, u32::from(a), cyc),
            EffAddr::Linear(a) => self.bus_read(bus, a, cyc),
        }
    }

    #[inline]
    fn read16<B: Bus65816>(&self, bus: &mut B, ea: EffAddr, cyc: &mut u8) -> u16 {
        match ea {
            EffAddr::Bank0(a) => {
                let lo = self.bus_read(bus, u32::from(a), cyc);
                let hi = self.bus_read(bus, u32::from(a.wrapping_add(1)), cyc);
                u16::from_le_bytes([lo, hi])
            }
            EffAddr::Linear(a) => {
                let lo = self.bus_read(bus, a, cyc);
                let hi = self.bus_read(bus, add24(a, 1), cyc);
                u16::from_le_bytes([lo, hi])
            }
        }
    }

    #[inline]
    fn write8<B: Bus65816>(&self, bus: &mut B, ea: EffAddr, val: u8, cyc: &mut u8) {
        match ea {
            EffAddr::Bank0(a) => self.bus_write(bus, u32::from(a), val, cyc),
            EffAddr::Linear(a) => self.bus_write(bus, a, val, cyc),
        }
    }

    #[inline]
    fn write16<B: Bus65816>(&self, bus: &mut B, ea: EffAddr, val: u16, cyc: &mut u8) {
        let [lo, hi] = val.to_le_bytes();
        match ea {
            EffAddr::Bank0(a) => {
                self.bus_write(bus, u32::from(a), lo, cyc);
                self.bus_write(bus, u32::from(a.wrapping_add(1)), hi, cyc);
            }
            EffAddr::Linear(a) => {
                self.bus_write(bus, a, lo, cyc);
                self.bus_write(bus, add24(a, 1), hi, cyc);
            }
        }
    }

    /// Execute a Read-Modify-Write instruction at `ea`.
    ///
    /// In 8-bit mode:
    /// - Emulation (`E = 1`, legacy RMW): read old -> dummy write old -> write new.
    /// - Native (`E = 0`) or `TSB`/`TRB`: read old -> idle (`IO`) -> write new.
    ///
    /// In 16-bit mode (`E = 0, M = 0`):
    /// - Read low -> read high -> idle (`IO`) -> write **high** -> write **low**.
    #[inline]
    fn rmw<B, F8, F16>(
        &mut self,
        bus: &mut B,
        ea: EffAddr,
        write_old_in_emul: bool,
        op8: F8,
        op16: F16,
        cyc: &mut u8,
    ) where
        B: Bus65816,
        F8: FnOnce(&mut Self, u8) -> u8,
        F16: FnOnce(&mut Self, u16) -> u16,
    {
        if self.flag_m() {
            let old = self.read8(bus, ea, cyc);
            if self.emulation && write_old_in_emul {
                self.write8(bus, ea, old, cyc);
            } else {
                self.bus_idle(bus, cyc);
            }
            let res = op8(self, old);
            self.write8(bus, ea, res, cyc);
        } else {
            let old = self.read16(bus, ea, cyc);
            self.bus_idle(bus, cyc);
            let res = op16(self, old);
            let [lo, hi] = res.to_le_bytes();
            match ea {
                EffAddr::Bank0(a) => {
                    self.bus_write(bus, u32::from(a.wrapping_add(1)), hi, cyc);
                    self.bus_write(bus, u32::from(a), lo, cyc);
                }
                EffAddr::Linear(a) => {
                    self.bus_write(bus, add24(a, 1), hi, cyc);
                    self.bus_write(bus, a, lo, cyc);
                }
            }
        }
    }

    // ---- Addressing-mode helpers (exact WDC 65C816 wrapping & cycle counts) ----

    #[inline]
    const fn dp_page_wrap(&self) -> bool {
        self.emulation && (self.d & 0x00FF) == 0
    }

    #[inline]
    fn addr_dp<B: Bus65816>(&mut self, bus: &mut B, cyc: &mut u8) -> EffAddr {
        let dp = self.fetch_pc8(bus, cyc);
        if (self.d & 0x00FF) != 0 {
            self.bus_idle(bus, cyc);
        }
        EffAddr::Bank0(self.d.wrapping_add(u16::from(dp)))
    }

    #[inline]
    fn addr_dp_idx<B: Bus65816>(&mut self, bus: &mut B, idx: u16, cyc: &mut u8) -> EffAddr {
        let dp = self.fetch_pc8(bus, cyc);
        if (self.d & 0x00FF) != 0 {
            self.bus_idle(bus, cyc);
        }
        self.bus_idle(bus, cyc);
        let addr = if self.dp_page_wrap() {
            (self.d & 0xFF00) | u16::from(dp.wrapping_add(idx as u8))
        } else {
            self.d.wrapping_add(u16::from(dp)).wrapping_add(idx)
        };
        EffAddr::Bank0(addr)
    }

    #[inline]
    fn addr_dp_ind<B: Bus65816>(&mut self, bus: &mut B, cyc: &mut u8) -> EffAddr {
        let dp = self.fetch_pc8(bus, cyc);
        if (self.d & 0x00FF) != 0 {
            self.bus_idle(bus, cyc);
        }
        let p0 = self.d.wrapping_add(u16::from(dp));
        let p1 = if self.dp_page_wrap() {
            (self.d & 0xFF00) | u16::from(dp.wrapping_add(1))
        } else {
            p0.wrapping_add(1)
        };
        let lo = self.bus_read(bus, u32::from(p0), cyc);
        let hi = self.bus_read(bus, u32::from(p1), cyc);
        EffAddr::Linear(bank24(self.dbr, u16::from_le_bytes([lo, hi])))
    }

    #[inline]
    fn addr_dp_ind_x<B: Bus65816>(&mut self, bus: &mut B, cyc: &mut u8) -> EffAddr {
        let dp = self.fetch_pc8(bus, cyc);
        if (self.d & 0x00FF) != 0 {
            self.bus_idle(bus, cyc);
        }
        self.bus_idle(bus, cyc);
        let (p0, p1) = if self.dp_page_wrap() {
            let base = dp.wrapping_add(self.x as u8);
            (
                (self.d & 0xFF00) | u16::from(base),
                (self.d & 0xFF00) | u16::from(base.wrapping_add(1)),
            )
        } else {
            let base = self.d.wrapping_add(u16::from(dp)).wrapping_add(self.x);
            (base, base.wrapping_add(1))
        };
        let lo = self.bus_read(bus, u32::from(p0), cyc);
        let hi = self.bus_read(bus, u32::from(p1), cyc);
        EffAddr::Linear(bank24(self.dbr, u16::from_le_bytes([lo, hi])))
    }

    #[inline]
    fn addr_dp_ind_y<B: Bus65816>(&mut self, bus: &mut B, is_write: bool, cyc: &mut u8) -> EffAddr {
        let dp = self.fetch_pc8(bus, cyc);
        if (self.d & 0x00FF) != 0 {
            self.bus_idle(bus, cyc);
        }
        let p0 = self.d.wrapping_add(u16::from(dp));
        let p1 = if self.dp_page_wrap() {
            (self.d & 0xFF00) | u16::from(dp.wrapping_add(1))
        } else {
            p0.wrapping_add(1)
        };
        let lo = self.bus_read(bus, u32::from(p0), cyc);
        let hi = self.bus_read(bus, u32::from(p1), cyc);
        let base = bank24(self.dbr, u16::from_le_bytes([lo, hi]));
        let eff = add24(base, u32::from(self.y));
        if is_write || !self.flag_x() || (base & 0xFFFF00) != (eff & 0xFFFF00) {
            self.bus_idle(bus, cyc);
        }
        EffAddr::Linear(eff)
    }

    /// `[dp]` — new 65C816 24-bit indirect; NEVER 8-bit page-wraps even when `E = 1 && DL = 0`.
    #[inline]
    fn addr_dp_ind_long<B: Bus65816>(&mut self, bus: &mut B, cyc: &mut u8) -> EffAddr {
        let dp = self.fetch_pc8(bus, cyc);
        if (self.d & 0x00FF) != 0 {
            self.bus_idle(bus, cyc);
        }
        let p0 = self.d.wrapping_add(u16::from(dp));
        let p1 = p0.wrapping_add(1);
        let p2 = p0.wrapping_add(2);
        let lo = self.bus_read(bus, u32::from(p0), cyc);
        let hi = self.bus_read(bus, u32::from(p1), cyc);
        let bank = self.bus_read(bus, u32::from(p2), cyc);
        EffAddr::Linear(bank24(bank, u16::from_le_bytes([lo, hi])))
    }

    /// `[dp],Y` — new 65C816 24-bit indirect indexed; NEVER 8-bit wraps and has NO page-cross penalty.
    #[inline]
    fn addr_dp_ind_long_y<B: Bus65816>(&mut self, bus: &mut B, cyc: &mut u8) -> EffAddr {
        let dp = self.fetch_pc8(bus, cyc);
        if (self.d & 0x00FF) != 0 {
            self.bus_idle(bus, cyc);
        }
        let p0 = self.d.wrapping_add(u16::from(dp));
        let p1 = p0.wrapping_add(1);
        let p2 = p0.wrapping_add(2);
        let lo = self.bus_read(bus, u32::from(p0), cyc);
        let hi = self.bus_read(bus, u32::from(p1), cyc);
        let bank = self.bus_read(bus, u32::from(p2), cyc);
        let base = bank24(bank, u16::from_le_bytes([lo, hi]));
        EffAddr::Linear(add24(base, u32::from(self.y)))
    }

    /// `sr,S` — Stack Relative; ALWAYS 16-bit wraps in Bank `$00` (never page-1 wraps in `E = 1`).
    #[inline]
    fn addr_sr<B: Bus65816>(&mut self, bus: &mut B, cyc: &mut u8) -> EffAddr {
        let sr = self.fetch_pc8(bus, cyc);
        self.bus_idle(bus, cyc);
        EffAddr::Bank0(self.s.wrapping_add(u16::from(sr)))
    }

    /// `(sr,S),Y` — Stack Relative Indirect Indexed; pointer in Bank `$00` (16-bit wrap),
    /// unconditional Y-add idle cycle, 24-bit bank-crossing target.
    #[inline]
    fn addr_sr_ind_y<B: Bus65816>(&mut self, bus: &mut B, cyc: &mut u8) -> EffAddr {
        let sr = self.fetch_pc8(bus, cyc);
        self.bus_idle(bus, cyc);
        let p0 = self.s.wrapping_add(u16::from(sr));
        let p1 = p0.wrapping_add(1);
        let lo = self.bus_read(bus, u32::from(p0), cyc);
        let hi = self.bus_read(bus, u32::from(p1), cyc);
        self.bus_idle(bus, cyc);
        let base = bank24(self.dbr, u16::from_le_bytes([lo, hi]));
        EffAddr::Linear(add24(base, u32::from(self.y)))
    }

    #[inline]
    fn addr_abs<B: Bus65816>(&mut self, bus: &mut B, cyc: &mut u8) -> EffAddr {
        let a16 = self.fetch_pc16(bus, cyc);
        EffAddr::Linear(bank24(self.dbr, a16))
    }

    #[inline]
    fn addr_abs_idx<B: Bus65816>(
        &mut self,
        bus: &mut B,
        idx: u16,
        is_write: bool,
        cyc: &mut u8,
    ) -> EffAddr {
        let a16 = self.fetch_pc16(bus, cyc);
        let base = bank24(self.dbr, a16);
        let eff = add24(base, u32::from(idx));
        if is_write || !self.flag_x() || (base & 0xFFFF00) != (eff & 0xFFFF00) {
            self.bus_idle(bus, cyc);
        }
        EffAddr::Linear(eff)
    }

    #[inline]
    fn addr_abs_long<B: Bus65816>(&mut self, bus: &mut B, cyc: &mut u8) -> EffAddr {
        let a16 = self.fetch_pc16(bus, cyc);
        let bank = self.fetch_pc8(bus, cyc);
        EffAddr::Linear(bank24(bank, a16))
    }

    #[inline]
    fn addr_abs_long_x<B: Bus65816>(&mut self, bus: &mut B, cyc: &mut u8) -> EffAddr {
        let a16 = self.fetch_pc16(bus, cyc);
        let bank = self.fetch_pc8(bus, cyc);
        EffAddr::Linear(add24(bank24(bank, a16), u32::from(self.x)))
    }

    // ---- Instruction family helpers ----

    #[inline]
    fn op_branch<B: Bus65816>(&mut self, bus: &mut B, cond: bool, cyc: &mut u8) {
        let rel = self.fetch_pc8(bus, cyc);
        if cond {
            self.bus_idle(bus, cyc);
            let target = self.pc.wrapping_add(i16::from(rel as i8) as u16);
            if self.emulation && (self.pc & 0xFF00) != (target & 0xFF00) {
                self.bus_idle(bus, cyc);
            }
            self.pc = target;
        }
    }

    #[inline]
    fn op_read_m<B, F8, F16>(&mut self, bus: &mut B, ea: EffAddr, op8: F8, op16: F16, cyc: &mut u8)
    where
        B: Bus65816,
        F8: FnOnce(&mut Self, u8),
        F16: FnOnce(&mut Self, u16),
    {
        if self.flag_m() {
            let v = self.read8(bus, ea, cyc);
            op8(self, v);
        } else {
            let v = self.read16(bus, ea, cyc);
            op16(self, v);
        }
    }

    #[inline]
    fn op_imm_m<B, F8, F16>(&mut self, bus: &mut B, op8: F8, op16: F16, cyc: &mut u8)
    where
        B: Bus65816,
        F8: FnOnce(&mut Self, u8),
        F16: FnOnce(&mut Self, u16),
    {
        if self.flag_m() {
            let v = self.fetch_pc8(bus, cyc);
            op8(self, v);
        } else {
            let v = self.fetch_pc16(bus, cyc);
            op16(self, v);
        }
    }

    #[inline]
    fn op_lda<B: Bus65816>(&mut self, bus: &mut B, ea: EffAddr, cyc: &mut u8) {
        if self.flag_m() {
            let v = self.read8(bus, ea, cyc);
            self.a = (self.a & 0xFF00) | u16::from(v);
            self.set_nz8(v);
        } else {
            let v = self.read16(bus, ea, cyc);
            self.a = v;
            self.set_nz16(v);
        }
    }

    #[inline]
    fn op_ldx<B: Bus65816>(&mut self, bus: &mut B, ea: EffAddr, cyc: &mut u8) {
        if self.flag_x() {
            let v = self.read8(bus, ea, cyc);
            self.x = u16::from(v);
            self.set_nz8(v);
        } else {
            let v = self.read16(bus, ea, cyc);
            self.x = v;
            self.set_nz16(v);
        }
    }

    #[inline]
    fn op_ldy<B: Bus65816>(&mut self, bus: &mut B, ea: EffAddr, cyc: &mut u8) {
        if self.flag_x() {
            let v = self.read8(bus, ea, cyc);
            self.y = u16::from(v);
            self.set_nz8(v);
        } else {
            let v = self.read16(bus, ea, cyc);
            self.y = v;
            self.set_nz16(v);
        }
    }

    #[inline]
    fn op_sta<B: Bus65816>(&mut self, bus: &mut B, ea: EffAddr, cyc: &mut u8) {
        if self.flag_m() {
            self.write8(bus, ea, self.a as u8, cyc);
        } else {
            self.write16(bus, ea, self.a, cyc);
        }
    }

    #[inline]
    fn op_stx<B: Bus65816>(&mut self, bus: &mut B, ea: EffAddr, cyc: &mut u8) {
        if self.flag_x() {
            self.write8(bus, ea, self.x as u8, cyc);
        } else {
            self.write16(bus, ea, self.x, cyc);
        }
    }

    #[inline]
    fn op_sty<B: Bus65816>(&mut self, bus: &mut B, ea: EffAddr, cyc: &mut u8) {
        if self.flag_x() {
            self.write8(bus, ea, self.y as u8, cyc);
        } else {
            self.write16(bus, ea, self.y, cyc);
        }
    }

    #[inline]
    fn op_stz<B: Bus65816>(&mut self, bus: &mut B, ea: EffAddr, cyc: &mut u8) {
        if self.flag_m() {
            self.write8(bus, ea, 0, cyc);
        } else {
            self.write16(bus, ea, 0, cyc);
        }
    }

    #[inline]
    fn op_cpx<B: Bus65816>(&mut self, bus: &mut B, ea: EffAddr, cyc: &mut u8) {
        if self.flag_x() {
            let v = self.read8(bus, ea, cyc);
            self.alu_cmp8(self.x as u8, v);
        } else {
            let v = self.read16(bus, ea, cyc);
            self.alu_cmp16(self.x, v);
        }
    }

    #[inline]
    fn op_cpy<B: Bus65816>(&mut self, bus: &mut B, ea: EffAddr, cyc: &mut u8) {
        if self.flag_x() {
            let v = self.read8(bus, ea, cyc);
            self.alu_cmp8(self.y as u8, v);
        } else {
            let v = self.read16(bus, ea, cyc);
            self.alu_cmp16(self.y, v);
        }
    }

    // ---- Hardware / software interrupt sequence ----

    fn service_hardware_interrupt<B: Bus65816>(
        &mut self,
        bus: &mut B,
        native_vec: u16,
        emul_vec: u16,
    ) -> u8 {
        let mut cyc = 0u8;
        self.waiting = false;
        self.delayed_irq_i = None;

        // Cycles 1-2: dummy read at current PC + internal cycle.
        let _ = self.bus_read(bus, bank24(self.pbr, self.pc), &mut cyc);
        self.bus_idle(bus, &mut cyc);

        if self.emulation {
            let [pcl, pch] = self.pc.to_le_bytes();
            self.push_emul(bus, pch, &mut cyc);
            self.push_emul(bus, pcl, &mut cyc);
            // Hardware interrupts clear bit 4 (B) on the pushed status byte in emulation mode.
            let pushed_p = (self.p | flags::U) & !flags::B;
            self.push_emul(bus, pushed_p, &mut cyc);
            self.set_flag(flags::I, true);
            self.set_flag(flags::D, false);
            self.pbr = 0x00;
            let lo = self.bus_read_vector(bus, emul_vec, &mut cyc);
            let hi = self.bus_read_vector(bus, emul_vec.wrapping_add(1), &mut cyc);
            self.pc = u16::from_le_bytes([lo, hi]);
        } else {
            let [pcl, pch] = self.pc.to_le_bytes();
            self.push_native(bus, self.pbr, &mut cyc);
            self.push_native(bus, pch, &mut cyc);
            self.push_native(bus, pcl, &mut cyc);
            self.push_native(bus, self.p, &mut cyc);
            self.set_flag(flags::I, true);
            self.set_flag(flags::D, false);
            self.pbr = 0x00;
            let lo = self.bus_read_vector(bus, native_vec, &mut cyc);
            let hi = self.bus_read_vector(bus, native_vec.wrapping_add(1), &mut cyc);
            self.pc = u16::from_le_bytes([lo, hi]);
        }

        self.cycles = self.cycles.wrapping_add(u64::from(cyc));
        cyc
    }

    fn op_software_interrupt<B: Bus65816>(
        &mut self,
        bus: &mut B,
        native_vec: u16,
        emul_vec: u16,
        cyc: &mut u8,
    ) {
        // Consume the 1-byte signature operand after BRK ($00) or COP ($02).
        let _ = self.fetch_pc8(bus, cyc);

        if self.emulation {
            let [pcl, pch] = self.pc.to_le_bytes();
            self.push_emul(bus, pch, cyc);
            self.push_emul(bus, pcl, cyc);
            self.push_emul(bus, self.p | flags::M | flags::X, cyc);
            self.set_flag(flags::I, true);
            self.set_flag(flags::D, false);
            self.pbr = 0x00;
            let lo = self.bus_read_vector(bus, emul_vec, cyc);
            let hi = self.bus_read_vector(bus, emul_vec.wrapping_add(1), cyc);
            self.pc = u16::from_le_bytes([lo, hi]);
        } else {
            let [pcl, pch] = self.pc.to_le_bytes();
            self.push_native(bus, self.pbr, cyc);
            self.push_native(bus, pch, cyc);
            self.push_native(bus, pcl, cyc);
            self.push_native(bus, self.p, cyc);
            self.set_flag(flags::I, true);
            self.set_flag(flags::D, false);
            self.pbr = 0x00;
            let lo = self.bus_read_vector(bus, native_vec, cyc);
            let hi = self.bus_read_vector(bus, native_vec.wrapping_add(1), cyc);
            self.pc = u16::from_le_bytes([lo, hi]);
        }
    }

    // ---- Main step dispatcher ----

    pub(crate) fn step_internal<B: Bus65816>(&mut self, bus: &mut B) -> u8 {
        // STP halts the processor completely until hardware RESET.
        if self.stopped {
            let mut cyc = 0u8;
            self.bus_idle(bus, &mut cyc);
            self.cycles = self.cycles.wrapping_add(u64::from(cyc));
            return cyc;
        }

        // WAI sleeps until ABORT, NMI, or IRQ (even when I = 1, IRQ wakes WAI and
        // resumes execution at the following instruction without taking the vector).
        if self.waiting {
            if self.abort_pending {
                self.abort_pending = false;
                return self.service_hardware_interrupt(
                    bus,
                    vectors::NATIVE_ABORT,
                    vectors::EMUL_ABORT,
                );
            }
            if self.nmi_pending {
                self.nmi_pending = false;
                return self.service_hardware_interrupt(
                    bus,
                    vectors::NATIVE_NMI,
                    vectors::EMUL_NMI,
                );
            }
            if self.irq_line || self.irq_pending {
                self.waiting = false;
                if !self.flag_i() {
                    self.irq_pending = false;
                    return self.service_hardware_interrupt(
                        bus,
                        vectors::NATIVE_IRQ,
                        vectors::EMUL_IRQ,
                    );
                }
                // Woke from WAI with I = 1: clear one-shot pulse and fall through
                // to execute the instruction following WAI.
                self.irq_pending = false;
            } else {
                let mut cyc = 0u8;
                self.bus_idle(bus, &mut cyc);
                self.cycles = self.cycles.wrapping_add(u64::from(cyc));
                return cyc;
            }
        }

        // Check pending hardware interrupts in priority order: ABORT > NMI > IRQ.
        let effective_i = self.delayed_irq_i.take().unwrap_or(self.flag_i());
        if self.abort_pending {
            self.abort_pending = false;
            return self.service_hardware_interrupt(
                bus,
                vectors::NATIVE_ABORT,
                vectors::EMUL_ABORT,
            );
        }
        if self.nmi_pending {
            self.nmi_pending = false;
            return self.service_hardware_interrupt(bus, vectors::NATIVE_NMI, vectors::EMUL_NMI);
        }
        if (self.irq_line || self.irq_pending) && !effective_i {
            self.irq_pending = false;
            return self.service_hardware_interrupt(bus, vectors::NATIVE_IRQ, vectors::EMUL_IRQ);
        }

        let mut cyc = 0u8;
        let start_pc = self.pc;
        let opcode = self.fetch_opcode(bus, &mut cyc);

        match opcode {
            // ======================== 0x00..=0x0F ========================
            0x00 => {
                // BRK
                self.op_software_interrupt(bus, vectors::NATIVE_BRK, vectors::EMUL_IRQ, &mut cyc);
            }
            0x01 => {
                let ea = self.addr_dp_ind_x(bus, &mut cyc);
                self.op_read_m(bus, ea, Self::alu_ora8, Self::alu_ora16, &mut cyc);
            }
            0x02 => {
                // COP
                self.op_software_interrupt(bus, vectors::NATIVE_COP, vectors::EMUL_COP, &mut cyc);
            }
            0x03 => {
                let ea = self.addr_sr(bus, &mut cyc);
                self.op_read_m(bus, ea, Self::alu_ora8, Self::alu_ora16, &mut cyc);
            }
            0x04 => {
                // TSB dp
                let ea = self.addr_dp(bus, &mut cyc);
                self.rmw(bus, ea, false, Self::alu_tsb8, Self::alu_tsb16, &mut cyc);
            }
            0x05 => {
                let ea = self.addr_dp(bus, &mut cyc);
                self.op_read_m(bus, ea, Self::alu_ora8, Self::alu_ora16, &mut cyc);
            }
            0x06 => {
                // ASL dp
                let ea = self.addr_dp(bus, &mut cyc);
                self.rmw(bus, ea, true, Self::alu_asl8, Self::alu_asl16, &mut cyc);
            }
            0x07 => {
                let ea = self.addr_dp_ind_long(bus, &mut cyc);
                self.op_read_m(bus, ea, Self::alu_ora8, Self::alu_ora16, &mut cyc);
            }
            0x08 => {
                // PHP
                self.bus_idle(bus, &mut cyc);
                let val = if self.emulation {
                    self.p | flags::M | flags::X
                } else {
                    self.p
                };
                self.push_emul(bus, val, &mut cyc);
            }
            0x09 => {
                self.op_imm_m(bus, Self::alu_ora8, Self::alu_ora16, &mut cyc);
            }
            0x0A => {
                // ASL A
                self.bus_idle(bus, &mut cyc);
                if self.flag_m() {
                    let res = self.alu_asl8(self.a as u8);
                    self.a = (self.a & 0xFF00) | u16::from(res);
                } else {
                    self.a = self.alu_asl16(self.a);
                }
            }
            0x0B => {
                // PHD
                self.bus_idle(bus, &mut cyc);
                let [lo, hi] = self.d.to_le_bytes();
                self.push_native(bus, hi, &mut cyc);
                self.push_native(bus, lo, &mut cyc);
                self.fix_emul_stack_high();
            }
            0x0C => {
                // TSB abs
                let ea = self.addr_abs(bus, &mut cyc);
                self.rmw(bus, ea, false, Self::alu_tsb8, Self::alu_tsb16, &mut cyc);
            }
            0x0D => {
                let ea = self.addr_abs(bus, &mut cyc);
                self.op_read_m(bus, ea, Self::alu_ora8, Self::alu_ora16, &mut cyc);
            }
            0x0E => {
                // ASL abs
                let ea = self.addr_abs(bus, &mut cyc);
                self.rmw(bus, ea, true, Self::alu_asl8, Self::alu_asl16, &mut cyc);
            }
            0x0F => {
                let ea = self.addr_abs_long(bus, &mut cyc);
                self.op_read_m(bus, ea, Self::alu_ora8, Self::alu_ora16, &mut cyc);
            }

            // ======================== 0x10..=0x1F ========================
            0x10 => self.op_branch(bus, !self.flag_n(), &mut cyc),
            0x11 => {
                let ea = self.addr_dp_ind_y(bus, false, &mut cyc);
                self.op_read_m(bus, ea, Self::alu_ora8, Self::alu_ora16, &mut cyc);
            }
            0x12 => {
                let ea = self.addr_dp_ind(bus, &mut cyc);
                self.op_read_m(bus, ea, Self::alu_ora8, Self::alu_ora16, &mut cyc);
            }
            0x13 => {
                let ea = self.addr_sr_ind_y(bus, &mut cyc);
                self.op_read_m(bus, ea, Self::alu_ora8, Self::alu_ora16, &mut cyc);
            }
            0x14 => {
                // TRB dp
                let ea = self.addr_dp(bus, &mut cyc);
                self.rmw(bus, ea, false, Self::alu_trb8, Self::alu_trb16, &mut cyc);
            }
            0x15 => {
                let ea = self.addr_dp_idx(bus, self.x, &mut cyc);
                self.op_read_m(bus, ea, Self::alu_ora8, Self::alu_ora16, &mut cyc);
            }
            0x16 => {
                // ASL dp,X
                let ea = self.addr_dp_idx(bus, self.x, &mut cyc);
                self.rmw(bus, ea, true, Self::alu_asl8, Self::alu_asl16, &mut cyc);
            }
            0x17 => {
                let ea = self.addr_dp_ind_long_y(bus, &mut cyc);
                self.op_read_m(bus, ea, Self::alu_ora8, Self::alu_ora16, &mut cyc);
            }
            0x18 => {
                // CLC
                self.bus_idle(bus, &mut cyc);
                self.set_flag(flags::C, false);
            }
            0x19 => {
                let ea = self.addr_abs_idx(bus, self.y, false, &mut cyc);
                self.op_read_m(bus, ea, Self::alu_ora8, Self::alu_ora16, &mut cyc);
            }
            0x1A => {
                // INC A
                self.bus_idle(bus, &mut cyc);
                if self.flag_m() {
                    let res = self.alu_inc8(self.a as u8);
                    self.a = (self.a & 0xFF00) | u16::from(res);
                } else {
                    self.a = self.alu_inc16(self.a);
                }
            }
            0x1B => {
                // TCS
                self.bus_idle(bus, &mut cyc);
                self.s = if self.emulation {
                    0x0100 | (self.a & 0x00FF)
                } else {
                    self.a
                };
            }
            0x1C => {
                // TRB abs
                let ea = self.addr_abs(bus, &mut cyc);
                self.rmw(bus, ea, false, Self::alu_trb8, Self::alu_trb16, &mut cyc);
            }
            0x1D => {
                let ea = self.addr_abs_idx(bus, self.x, false, &mut cyc);
                self.op_read_m(bus, ea, Self::alu_ora8, Self::alu_ora16, &mut cyc);
            }
            0x1E => {
                // ASL abs,X
                let ea = self.addr_abs_idx(bus, self.x, true, &mut cyc);
                self.rmw(bus, ea, true, Self::alu_asl8, Self::alu_asl16, &mut cyc);
            }
            0x1F => {
                let ea = self.addr_abs_long_x(bus, &mut cyc);
                self.op_read_m(bus, ea, Self::alu_ora8, Self::alu_ora16, &mut cyc);
            }

            // ======================== 0x20..=0x2F ========================
            0x20 => {
                // JSR abs
                let target = self.fetch_pc16(bus, &mut cyc);
                self.bus_idle(bus, &mut cyc);
                let ret = self.pc.wrapping_sub(1);
                let [lo, hi] = ret.to_le_bytes();
                self.push_emul(bus, hi, &mut cyc);
                self.push_emul(bus, lo, &mut cyc);
                self.pc = target;
            }
            0x21 => {
                let ea = self.addr_dp_ind_x(bus, &mut cyc);
                self.op_read_m(bus, ea, Self::alu_and8, Self::alu_and16, &mut cyc);
            }
            0x22 => {
                // JSL abs_long (cycle order: op, lo, hi, push PBR, idle, bank, push PCH, push PCL)
                let lo = self.fetch_pc8(bus, &mut cyc);
                let hi = self.fetch_pc8(bus, &mut cyc);
                self.push_native(bus, self.pbr, &mut cyc);
                self.bus_idle(bus, &mut cyc);
                let bank = self.fetch_pc8(bus, &mut cyc);
                let ret = self.pc.wrapping_sub(1);
                let [rlo, rhi] = ret.to_le_bytes();
                self.push_native(bus, rhi, &mut cyc);
                self.push_native(bus, rlo, &mut cyc);
                self.fix_emul_stack_high();
                self.pbr = bank;
                self.pc = u16::from_le_bytes([lo, hi]);
            }
            0x23 => {
                let ea = self.addr_sr(bus, &mut cyc);
                self.op_read_m(bus, ea, Self::alu_and8, Self::alu_and16, &mut cyc);
            }
            0x24 => {
                let ea = self.addr_dp(bus, &mut cyc);
                self.op_read_m(bus, ea, Self::alu_bit8, Self::alu_bit16, &mut cyc);
            }
            0x25 => {
                let ea = self.addr_dp(bus, &mut cyc);
                self.op_read_m(bus, ea, Self::alu_and8, Self::alu_and16, &mut cyc);
            }
            0x26 => {
                let ea = self.addr_dp(bus, &mut cyc);
                self.rmw(bus, ea, true, Self::alu_rol8, Self::alu_rol16, &mut cyc);
            }
            0x27 => {
                let ea = self.addr_dp_ind_long(bus, &mut cyc);
                self.op_read_m(bus, ea, Self::alu_and8, Self::alu_and16, &mut cyc);
            }
            0x28 => {
                // PLP
                let old_i = self.flag_i();
                self.bus_idle(bus, &mut cyc);
                self.bus_idle(bus, &mut cyc);
                self.p = self.pull_emul(bus, &mut cyc);
                self.normalize_mode_registers();
                if self.flag_i() != old_i {
                    self.delayed_irq_i = Some(old_i);
                }
            }
            0x29 => {
                self.op_imm_m(bus, Self::alu_and8, Self::alu_and16, &mut cyc);
            }
            0x2A => {
                // ROL A
                self.bus_idle(bus, &mut cyc);
                if self.flag_m() {
                    let res = self.alu_rol8(self.a as u8);
                    self.a = (self.a & 0xFF00) | u16::from(res);
                } else {
                    self.a = self.alu_rol16(self.a);
                }
            }
            0x2B => {
                // PLD
                self.bus_idle(bus, &mut cyc);
                self.bus_idle(bus, &mut cyc);
                let lo = self.pull_native(bus, &mut cyc);
                let hi = self.pull_native(bus, &mut cyc);
                self.fix_emul_stack_high();
                self.d = u16::from_le_bytes([lo, hi]);
                self.set_nz16(self.d);
            }
            0x2C => {
                let ea = self.addr_abs(bus, &mut cyc);
                self.op_read_m(bus, ea, Self::alu_bit8, Self::alu_bit16, &mut cyc);
            }
            0x2D => {
                let ea = self.addr_abs(bus, &mut cyc);
                self.op_read_m(bus, ea, Self::alu_and8, Self::alu_and16, &mut cyc);
            }
            0x2E => {
                let ea = self.addr_abs(bus, &mut cyc);
                self.rmw(bus, ea, true, Self::alu_rol8, Self::alu_rol16, &mut cyc);
            }
            0x2F => {
                let ea = self.addr_abs_long(bus, &mut cyc);
                self.op_read_m(bus, ea, Self::alu_and8, Self::alu_and16, &mut cyc);
            }

            // ======================== 0x30..=0x3F ========================
            0x30 => self.op_branch(bus, self.flag_n(), &mut cyc),
            0x31 => {
                let ea = self.addr_dp_ind_y(bus, false, &mut cyc);
                self.op_read_m(bus, ea, Self::alu_and8, Self::alu_and16, &mut cyc);
            }
            0x32 => {
                let ea = self.addr_dp_ind(bus, &mut cyc);
                self.op_read_m(bus, ea, Self::alu_and8, Self::alu_and16, &mut cyc);
            }
            0x33 => {
                let ea = self.addr_sr_ind_y(bus, &mut cyc);
                self.op_read_m(bus, ea, Self::alu_and8, Self::alu_and16, &mut cyc);
            }
            0x34 => {
                let ea = self.addr_dp_idx(bus, self.x, &mut cyc);
                self.op_read_m(bus, ea, Self::alu_bit8, Self::alu_bit16, &mut cyc);
            }
            0x35 => {
                let ea = self.addr_dp_idx(bus, self.x, &mut cyc);
                self.op_read_m(bus, ea, Self::alu_and8, Self::alu_and16, &mut cyc);
            }
            0x36 => {
                let ea = self.addr_dp_idx(bus, self.x, &mut cyc);
                self.rmw(bus, ea, true, Self::alu_rol8, Self::alu_rol16, &mut cyc);
            }
            0x37 => {
                let ea = self.addr_dp_ind_long_y(bus, &mut cyc);
                self.op_read_m(bus, ea, Self::alu_and8, Self::alu_and16, &mut cyc);
            }
            0x38 => {
                // SEC
                self.bus_idle(bus, &mut cyc);
                self.set_flag(flags::C, true);
            }
            0x39 => {
                let ea = self.addr_abs_idx(bus, self.y, false, &mut cyc);
                self.op_read_m(bus, ea, Self::alu_and8, Self::alu_and16, &mut cyc);
            }
            0x3A => {
                // DEC A
                self.bus_idle(bus, &mut cyc);
                if self.flag_m() {
                    let res = self.alu_dec8(self.a as u8);
                    self.a = (self.a & 0xFF00) | u16::from(res);
                } else {
                    self.a = self.alu_dec16(self.a);
                }
            }
            0x3B => {
                // TSC
                self.bus_idle(bus, &mut cyc);
                self.a = self.s;
                self.set_nz16(self.a);
            }
            0x3C => {
                let ea = self.addr_abs_idx(bus, self.x, false, &mut cyc);
                self.op_read_m(bus, ea, Self::alu_bit8, Self::alu_bit16, &mut cyc);
            }
            0x3D => {
                let ea = self.addr_abs_idx(bus, self.x, false, &mut cyc);
                self.op_read_m(bus, ea, Self::alu_and8, Self::alu_and16, &mut cyc);
            }
            0x3E => {
                let ea = self.addr_abs_idx(bus, self.x, true, &mut cyc);
                self.rmw(bus, ea, true, Self::alu_rol8, Self::alu_rol16, &mut cyc);
            }
            0x3F => {
                let ea = self.addr_abs_long_x(bus, &mut cyc);
                self.op_read_m(bus, ea, Self::alu_and8, Self::alu_and16, &mut cyc);
            }

            // ======================== 0x40..=0x4F ========================
            0x40 => {
                // RTI
                self.bus_idle(bus, &mut cyc);
                self.bus_idle(bus, &mut cyc);
                if self.emulation {
                    self.p = self.pull_emul(bus, &mut cyc);
                    self.normalize_mode_registers();
                    let lo = self.pull_emul(bus, &mut cyc);
                    let hi = self.pull_emul(bus, &mut cyc);
                    self.pc = u16::from_le_bytes([lo, hi]);
                } else {
                    self.p = self.pull_native(bus, &mut cyc);
                    self.normalize_mode_registers();
                    let lo = self.pull_native(bus, &mut cyc);
                    let hi = self.pull_native(bus, &mut cyc);
                    self.pbr = self.pull_native(bus, &mut cyc);
                    self.pc = u16::from_le_bytes([lo, hi]);
                }
            }
            0x41 => {
                let ea = self.addr_dp_ind_x(bus, &mut cyc);
                self.op_read_m(bus, ea, Self::alu_eor8, Self::alu_eor16, &mut cyc);
            }
            0x42 => {
                // WDM (2-byte reserved NOP)
                let _ = self.fetch_pc8(bus, &mut cyc);
            }
            0x43 => {
                let ea = self.addr_sr(bus, &mut cyc);
                self.op_read_m(bus, ea, Self::alu_eor8, Self::alu_eor16, &mut cyc);
            }
            0x44 => {
                // MVP dst_bank, src_bank (step-resumable: 1 byte = 7 cycles)
                let dst_bank = self.fetch_pc8(bus, &mut cyc);
                let src_bank = self.fetch_pc8(bus, &mut cyc);
                self.dbr = dst_bank;
                let val = self.bus_read(bus, bank24(src_bank, self.x), &mut cyc);
                self.bus_write(bus, bank24(dst_bank, self.y), val, &mut cyc);
                if self.flag_x() {
                    self.x = u16::from((self.x as u8).wrapping_sub(1));
                    self.y = u16::from((self.y as u8).wrapping_sub(1));
                } else {
                    self.x = self.x.wrapping_sub(1);
                    self.y = self.y.wrapping_sub(1);
                }
                self.a = self.a.wrapping_sub(1);
                self.bus_idle(bus, &mut cyc);
                self.bus_idle(bus, &mut cyc);
                if self.a != 0xFFFF {
                    self.pc = start_pc;
                }
            }
            0x45 => {
                let ea = self.addr_dp(bus, &mut cyc);
                self.op_read_m(bus, ea, Self::alu_eor8, Self::alu_eor16, &mut cyc);
            }
            0x46 => {
                let ea = self.addr_dp(bus, &mut cyc);
                self.rmw(bus, ea, true, Self::alu_lsr8, Self::alu_lsr16, &mut cyc);
            }
            0x47 => {
                let ea = self.addr_dp_ind_long(bus, &mut cyc);
                self.op_read_m(bus, ea, Self::alu_eor8, Self::alu_eor16, &mut cyc);
            }
            0x48 => {
                // PHA
                self.bus_idle(bus, &mut cyc);
                if self.flag_m() {
                    self.push_emul(bus, self.a as u8, &mut cyc);
                } else {
                    let [lo, hi] = self.a.to_le_bytes();
                    self.push_native(bus, hi, &mut cyc);
                    self.push_native(bus, lo, &mut cyc);
                }
            }
            0x49 => {
                self.op_imm_m(bus, Self::alu_eor8, Self::alu_eor16, &mut cyc);
            }
            0x4A => {
                // LSR A
                self.bus_idle(bus, &mut cyc);
                if self.flag_m() {
                    let res = self.alu_lsr8(self.a as u8);
                    self.a = (self.a & 0xFF00) | u16::from(res);
                } else {
                    self.a = self.alu_lsr16(self.a);
                }
            }
            0x4B => {
                // PHK
                self.bus_idle(bus, &mut cyc);
                self.push_native(bus, self.pbr, &mut cyc);
                self.fix_emul_stack_high();
            }
            0x4C => {
                // JMP abs
                self.pc = self.fetch_pc16(bus, &mut cyc);
            }
            0x4D => {
                let ea = self.addr_abs(bus, &mut cyc);
                self.op_read_m(bus, ea, Self::alu_eor8, Self::alu_eor16, &mut cyc);
            }
            0x4E => {
                let ea = self.addr_abs(bus, &mut cyc);
                self.rmw(bus, ea, true, Self::alu_lsr8, Self::alu_lsr16, &mut cyc);
            }
            0x4F => {
                let ea = self.addr_abs_long(bus, &mut cyc);
                self.op_read_m(bus, ea, Self::alu_eor8, Self::alu_eor16, &mut cyc);
            }

            // ======================== 0x50..=0x5F ========================
            0x50 => self.op_branch(bus, !self.flag_v(), &mut cyc),
            0x51 => {
                let ea = self.addr_dp_ind_y(bus, false, &mut cyc);
                self.op_read_m(bus, ea, Self::alu_eor8, Self::alu_eor16, &mut cyc);
            }
            0x52 => {
                let ea = self.addr_dp_ind(bus, &mut cyc);
                self.op_read_m(bus, ea, Self::alu_eor8, Self::alu_eor16, &mut cyc);
            }
            0x53 => {
                let ea = self.addr_sr_ind_y(bus, &mut cyc);
                self.op_read_m(bus, ea, Self::alu_eor8, Self::alu_eor16, &mut cyc);
            }
            0x54 => {
                // MVN dst_bank, src_bank (step-resumable: 1 byte = 7 cycles)
                let dst_bank = self.fetch_pc8(bus, &mut cyc);
                let src_bank = self.fetch_pc8(bus, &mut cyc);
                self.dbr = dst_bank;
                let val = self.bus_read(bus, bank24(src_bank, self.x), &mut cyc);
                self.bus_write(bus, bank24(dst_bank, self.y), val, &mut cyc);
                if self.flag_x() {
                    self.x = u16::from((self.x as u8).wrapping_add(1));
                    self.y = u16::from((self.y as u8).wrapping_add(1));
                } else {
                    self.x = self.x.wrapping_add(1);
                    self.y = self.y.wrapping_add(1);
                }
                self.a = self.a.wrapping_sub(1);
                self.bus_idle(bus, &mut cyc);
                self.bus_idle(bus, &mut cyc);
                if self.a != 0xFFFF {
                    self.pc = start_pc;
                }
            }
            0x55 => {
                let ea = self.addr_dp_idx(bus, self.x, &mut cyc);
                self.op_read_m(bus, ea, Self::alu_eor8, Self::alu_eor16, &mut cyc);
            }
            0x56 => {
                let ea = self.addr_dp_idx(bus, self.x, &mut cyc);
                self.rmw(bus, ea, true, Self::alu_lsr8, Self::alu_lsr16, &mut cyc);
            }
            0x57 => {
                let ea = self.addr_dp_ind_long_y(bus, &mut cyc);
                self.op_read_m(bus, ea, Self::alu_eor8, Self::alu_eor16, &mut cyc);
            }
            0x58 => {
                // CLI
                let old_i = self.flag_i();
                self.bus_idle(bus, &mut cyc);
                self.set_flag(flags::I, false);
                if old_i {
                    self.delayed_irq_i = Some(true);
                }
            }
            0x59 => {
                let ea = self.addr_abs_idx(bus, self.y, false, &mut cyc);
                self.op_read_m(bus, ea, Self::alu_eor8, Self::alu_eor16, &mut cyc);
            }
            0x5A => {
                // PHY
                self.bus_idle(bus, &mut cyc);
                if self.flag_x() {
                    self.push_emul(bus, self.y as u8, &mut cyc);
                } else {
                    let [lo, hi] = self.y.to_le_bytes();
                    self.push_native(bus, hi, &mut cyc);
                    self.push_native(bus, lo, &mut cyc);
                }
            }
            0x5B => {
                // TCD
                self.bus_idle(bus, &mut cyc);
                self.d = self.a;
                self.set_nz16(self.d);
            }
            0x5C => {
                // JML abs_long
                let target = self.fetch_pc16(bus, &mut cyc);
                let bank = self.fetch_pc8(bus, &mut cyc);
                self.pbr = bank;
                self.pc = target;
            }
            0x5D => {
                let ea = self.addr_abs_idx(bus, self.x, false, &mut cyc);
                self.op_read_m(bus, ea, Self::alu_eor8, Self::alu_eor16, &mut cyc);
            }
            0x5E => {
                let ea = self.addr_abs_idx(bus, self.x, true, &mut cyc);
                self.rmw(bus, ea, true, Self::alu_lsr8, Self::alu_lsr16, &mut cyc);
            }
            0x5F => {
                let ea = self.addr_abs_long_x(bus, &mut cyc);
                self.op_read_m(bus, ea, Self::alu_eor8, Self::alu_eor16, &mut cyc);
            }

            // ======================== 0x60..=0x6F ========================
            0x60 => {
                // RTS
                self.bus_idle(bus, &mut cyc);
                self.bus_idle(bus, &mut cyc);
                let lo = self.pull_emul(bus, &mut cyc);
                let hi = self.pull_emul(bus, &mut cyc);
                self.bus_idle(bus, &mut cyc);
                self.pc = u16::from_le_bytes([lo, hi]).wrapping_add(1);
            }
            0x61 => {
                let ea = self.addr_dp_ind_x(bus, &mut cyc);
                self.op_read_m(bus, ea, Self::alu_adc8, Self::alu_adc16, &mut cyc);
            }
            0x62 => {
                // PER rel16
                let rel = self.fetch_pc16(bus, &mut cyc);
                self.bus_idle(bus, &mut cyc);
                let val = self.pc.wrapping_add(rel);
                let [lo, hi] = val.to_le_bytes();
                self.push_native(bus, hi, &mut cyc);
                self.push_native(bus, lo, &mut cyc);
                self.fix_emul_stack_high();
            }
            0x63 => {
                let ea = self.addr_sr(bus, &mut cyc);
                self.op_read_m(bus, ea, Self::alu_adc8, Self::alu_adc16, &mut cyc);
            }
            0x64 => {
                // STZ dp
                let ea = self.addr_dp(bus, &mut cyc);
                self.op_stz(bus, ea, &mut cyc);
            }
            0x65 => {
                let ea = self.addr_dp(bus, &mut cyc);
                self.op_read_m(bus, ea, Self::alu_adc8, Self::alu_adc16, &mut cyc);
            }
            0x66 => {
                let ea = self.addr_dp(bus, &mut cyc);
                self.rmw(bus, ea, true, Self::alu_ror8, Self::alu_ror16, &mut cyc);
            }
            0x67 => {
                let ea = self.addr_dp_ind_long(bus, &mut cyc);
                self.op_read_m(bus, ea, Self::alu_adc8, Self::alu_adc16, &mut cyc);
            }
            0x68 => {
                // PLA
                self.bus_idle(bus, &mut cyc);
                self.bus_idle(bus, &mut cyc);
                if self.flag_m() {
                    let v = self.pull_emul(bus, &mut cyc);
                    self.a = (self.a & 0xFF00) | u16::from(v);
                    self.set_nz8(v);
                } else {
                    let lo = self.pull_native(bus, &mut cyc);
                    let hi = self.pull_native(bus, &mut cyc);
                    self.a = u16::from_le_bytes([lo, hi]);
                    self.set_nz16(self.a);
                }
            }
            0x69 => {
                self.op_imm_m(bus, Self::alu_adc8, Self::alu_adc16, &mut cyc);
            }
            0x6A => {
                // ROR A
                self.bus_idle(bus, &mut cyc);
                if self.flag_m() {
                    let res = self.alu_ror8(self.a as u8);
                    self.a = (self.a & 0xFF00) | u16::from(res);
                } else {
                    self.a = self.alu_ror16(self.a);
                }
            }
            0x6B => {
                // RTL
                self.bus_idle(bus, &mut cyc);
                self.bus_idle(bus, &mut cyc);
                let lo = self.pull_native(bus, &mut cyc);
                let hi = self.pull_native(bus, &mut cyc);
                let bank = self.pull_native(bus, &mut cyc);
                self.fix_emul_stack_high();
                self.pbr = bank;
                self.pc = u16::from_le_bytes([lo, hi]).wrapping_add(1);
            }
            0x6C => {
                // JMP (abs) — pointer is ALWAYS in Bank $00 (16-bit wrap, no 6502 page bug).
                let ptr = self.fetch_pc16(bus, &mut cyc);
                let lo = self.bus_read(bus, u32::from(ptr), &mut cyc);
                let hi = self.bus_read(bus, u32::from(ptr.wrapping_add(1)), &mut cyc);
                self.pc = u16::from_le_bytes([lo, hi]);
            }
            0x6D => {
                let ea = self.addr_abs(bus, &mut cyc);
                self.op_read_m(bus, ea, Self::alu_adc8, Self::alu_adc16, &mut cyc);
            }
            0x6E => {
                let ea = self.addr_abs(bus, &mut cyc);
                self.rmw(bus, ea, true, Self::alu_ror8, Self::alu_ror16, &mut cyc);
            }
            0x6F => {
                let ea = self.addr_abs_long(bus, &mut cyc);
                self.op_read_m(bus, ea, Self::alu_adc8, Self::alu_adc16, &mut cyc);
            }

            // ======================== 0x70..=0x7F ========================
            0x70 => self.op_branch(bus, self.flag_v(), &mut cyc),
            0x71 => {
                let ea = self.addr_dp_ind_y(bus, false, &mut cyc);
                self.op_read_m(bus, ea, Self::alu_adc8, Self::alu_adc16, &mut cyc);
            }
            0x72 => {
                let ea = self.addr_dp_ind(bus, &mut cyc);
                self.op_read_m(bus, ea, Self::alu_adc8, Self::alu_adc16, &mut cyc);
            }
            0x73 => {
                let ea = self.addr_sr_ind_y(bus, &mut cyc);
                self.op_read_m(bus, ea, Self::alu_adc8, Self::alu_adc16, &mut cyc);
            }
            0x74 => {
                // STZ dp,X
                let ea = self.addr_dp_idx(bus, self.x, &mut cyc);
                self.op_stz(bus, ea, &mut cyc);
            }
            0x75 => {
                let ea = self.addr_dp_idx(bus, self.x, &mut cyc);
                self.op_read_m(bus, ea, Self::alu_adc8, Self::alu_adc16, &mut cyc);
            }
            0x76 => {
                let ea = self.addr_dp_idx(bus, self.x, &mut cyc);
                self.rmw(bus, ea, true, Self::alu_ror8, Self::alu_ror16, &mut cyc);
            }
            0x77 => {
                let ea = self.addr_dp_ind_long_y(bus, &mut cyc);
                self.op_read_m(bus, ea, Self::alu_adc8, Self::alu_adc16, &mut cyc);
            }
            0x78 => {
                // SEI
                let old_i = self.flag_i();
                self.bus_idle(bus, &mut cyc);
                self.set_flag(flags::I, true);
                if !old_i {
                    self.delayed_irq_i = Some(false);
                }
            }
            0x79 => {
                let ea = self.addr_abs_idx(bus, self.y, false, &mut cyc);
                self.op_read_m(bus, ea, Self::alu_adc8, Self::alu_adc16, &mut cyc);
            }
            0x7A => {
                // PLY
                self.bus_idle(bus, &mut cyc);
                self.bus_idle(bus, &mut cyc);
                if self.flag_x() {
                    let v = self.pull_emul(bus, &mut cyc);
                    self.y = u16::from(v);
                    self.set_nz8(v);
                } else {
                    let lo = self.pull_native(bus, &mut cyc);
                    let hi = self.pull_native(bus, &mut cyc);
                    self.y = u16::from_le_bytes([lo, hi]);
                    self.set_nz16(self.y);
                }
            }
            0x7B => {
                // TDC
                self.bus_idle(bus, &mut cyc);
                self.a = self.d;
                self.set_nz16(self.a);
            }
            0x7C => {
                // JMP (abs,X) — pointer is in PBR (16-bit wrap).
                let base = self.fetch_pc16(bus, &mut cyc);
                self.bus_idle(bus, &mut cyc);
                let ptr = base.wrapping_add(self.x);
                let lo = self.bus_read(bus, bank24(self.pbr, ptr), &mut cyc);
                let hi = self.bus_read(bus, bank24(self.pbr, ptr.wrapping_add(1)), &mut cyc);
                self.pc = u16::from_le_bytes([lo, hi]);
            }
            0x7D => {
                let ea = self.addr_abs_idx(bus, self.x, false, &mut cyc);
                self.op_read_m(bus, ea, Self::alu_adc8, Self::alu_adc16, &mut cyc);
            }
            0x7E => {
                let ea = self.addr_abs_idx(bus, self.x, true, &mut cyc);
                self.rmw(bus, ea, true, Self::alu_ror8, Self::alu_ror16, &mut cyc);
            }
            0x7F => {
                let ea = self.addr_abs_long_x(bus, &mut cyc);
                self.op_read_m(bus, ea, Self::alu_adc8, Self::alu_adc16, &mut cyc);
            }

            // ======================== 0x80..=0x8F ========================
            0x80 => self.op_branch(bus, true, &mut cyc),
            0x81 => {
                let ea = self.addr_dp_ind_x(bus, &mut cyc);
                self.op_sta(bus, ea, &mut cyc);
            }
            0x82 => {
                // BRL rel16 (always 4 cycles, wraps in PBR)
                let rel = self.fetch_pc16(bus, &mut cyc);
                self.bus_idle(bus, &mut cyc);
                self.pc = self.pc.wrapping_add(rel);
            }
            0x83 => {
                let ea = self.addr_sr(bus, &mut cyc);
                self.op_sta(bus, ea, &mut cyc);
            }
            0x84 => {
                let ea = self.addr_dp(bus, &mut cyc);
                self.op_sty(bus, ea, &mut cyc);
            }
            0x85 => {
                let ea = self.addr_dp(bus, &mut cyc);
                self.op_sta(bus, ea, &mut cyc);
            }
            0x86 => {
                let ea = self.addr_dp(bus, &mut cyc);
                self.op_stx(bus, ea, &mut cyc);
            }
            0x87 => {
                let ea = self.addr_dp_ind_long(bus, &mut cyc);
                self.op_sta(bus, ea, &mut cyc);
            }
            0x88 => {
                // DEY
                self.bus_idle(bus, &mut cyc);
                if self.flag_x() {
                    let res = self.alu_dec8(self.y as u8);
                    self.y = u16::from(res);
                } else {
                    self.y = self.alu_dec16(self.y);
                }
            }
            0x89 => {
                // BIT #imm — modifies ONLY the Z flag (N and V are untouched!).
                if self.flag_m() {
                    let v = self.fetch_pc8(bus, &mut cyc);
                    self.set_flag(flags::Z, ((self.a as u8) & v) == 0);
                } else {
                    let v = self.fetch_pc16(bus, &mut cyc);
                    self.set_flag(flags::Z, (self.a & v) == 0);
                }
            }
            0x8A => {
                // TXA
                self.bus_idle(bus, &mut cyc);
                if self.flag_m() {
                    let v = self.x as u8;
                    self.a = (self.a & 0xFF00) | u16::from(v);
                    self.set_nz8(v);
                } else {
                    self.a = self.x;
                    self.set_nz16(self.a);
                }
            }
            0x8B => {
                // PHB
                self.bus_idle(bus, &mut cyc);
                self.push_native(bus, self.dbr, &mut cyc);
                self.fix_emul_stack_high();
            }
            0x8C => {
                let ea = self.addr_abs(bus, &mut cyc);
                self.op_sty(bus, ea, &mut cyc);
            }
            0x8D => {
                let ea = self.addr_abs(bus, &mut cyc);
                self.op_sta(bus, ea, &mut cyc);
            }
            0x8E => {
                let ea = self.addr_abs(bus, &mut cyc);
                self.op_stx(bus, ea, &mut cyc);
            }
            0x8F => {
                let ea = self.addr_abs_long(bus, &mut cyc);
                self.op_sta(bus, ea, &mut cyc);
            }

            // ======================== 0x90..=0x9F ========================
            0x90 => self.op_branch(bus, !self.flag_c(), &mut cyc),
            0x91 => {
                let ea = self.addr_dp_ind_y(bus, true, &mut cyc);
                self.op_sta(bus, ea, &mut cyc);
            }
            0x92 => {
                let ea = self.addr_dp_ind(bus, &mut cyc);
                self.op_sta(bus, ea, &mut cyc);
            }
            0x93 => {
                let ea = self.addr_sr_ind_y(bus, &mut cyc);
                self.op_sta(bus, ea, &mut cyc);
            }
            0x94 => {
                let ea = self.addr_dp_idx(bus, self.x, &mut cyc);
                self.op_sty(bus, ea, &mut cyc);
            }
            0x95 => {
                let ea = self.addr_dp_idx(bus, self.x, &mut cyc);
                self.op_sta(bus, ea, &mut cyc);
            }
            0x96 => {
                let ea = self.addr_dp_idx(bus, self.y, &mut cyc);
                self.op_stx(bus, ea, &mut cyc);
            }
            0x97 => {
                let ea = self.addr_dp_ind_long_y(bus, &mut cyc);
                self.op_sta(bus, ea, &mut cyc);
            }
            0x98 => {
                // TYA
                self.bus_idle(bus, &mut cyc);
                if self.flag_m() {
                    let v = self.y as u8;
                    self.a = (self.a & 0xFF00) | u16::from(v);
                    self.set_nz8(v);
                } else {
                    self.a = self.y;
                    self.set_nz16(self.a);
                }
            }
            0x99 => {
                let ea = self.addr_abs_idx(bus, self.y, true, &mut cyc);
                self.op_sta(bus, ea, &mut cyc);
            }
            0x9A => {
                // TXS
                self.bus_idle(bus, &mut cyc);
                self.s = if self.emulation {
                    0x0100 | (self.x & 0x00FF)
                } else {
                    self.x
                };
            }
            0x9B => {
                // TXY
                self.bus_idle(bus, &mut cyc);
                if self.flag_x() {
                    let v = self.x as u8;
                    self.y = u16::from(v);
                    self.set_nz8(v);
                } else {
                    self.y = self.x;
                    self.set_nz16(self.y);
                }
            }
            0x9C => {
                // STZ abs
                let ea = self.addr_abs(bus, &mut cyc);
                self.op_stz(bus, ea, &mut cyc);
            }
            0x9D => {
                let ea = self.addr_abs_idx(bus, self.x, true, &mut cyc);
                self.op_sta(bus, ea, &mut cyc);
            }
            0x9E => {
                // STZ abs,X
                let ea = self.addr_abs_idx(bus, self.x, true, &mut cyc);
                self.op_stz(bus, ea, &mut cyc);
            }
            0x9F => {
                let ea = self.addr_abs_long_x(bus, &mut cyc);
                self.op_sta(bus, ea, &mut cyc);
            }

            // ======================== 0xA0..=0xAF ========================
            0xA0 => {
                // LDY #imm
                if self.flag_x() {
                    let v = self.fetch_pc8(bus, &mut cyc);
                    self.y = u16::from(v);
                    self.set_nz8(v);
                } else {
                    let v = self.fetch_pc16(bus, &mut cyc);
                    self.y = v;
                    self.set_nz16(v);
                }
            }
            0xA1 => {
                let ea = self.addr_dp_ind_x(bus, &mut cyc);
                self.op_lda(bus, ea, &mut cyc);
            }
            0xA2 => {
                // LDX #imm
                if self.flag_x() {
                    let v = self.fetch_pc8(bus, &mut cyc);
                    self.x = u16::from(v);
                    self.set_nz8(v);
                } else {
                    let v = self.fetch_pc16(bus, &mut cyc);
                    self.x = v;
                    self.set_nz16(v);
                }
            }
            0xA3 => {
                let ea = self.addr_sr(bus, &mut cyc);
                self.op_lda(bus, ea, &mut cyc);
            }
            0xA4 => {
                let ea = self.addr_dp(bus, &mut cyc);
                self.op_ldy(bus, ea, &mut cyc);
            }
            0xA5 => {
                let ea = self.addr_dp(bus, &mut cyc);
                self.op_lda(bus, ea, &mut cyc);
            }
            0xA6 => {
                let ea = self.addr_dp(bus, &mut cyc);
                self.op_ldx(bus, ea, &mut cyc);
            }
            0xA7 => {
                let ea = self.addr_dp_ind_long(bus, &mut cyc);
                self.op_lda(bus, ea, &mut cyc);
            }
            0xA8 => {
                // TAY
                self.bus_idle(bus, &mut cyc);
                if self.flag_x() {
                    let v = self.a as u8;
                    self.y = u16::from(v);
                    self.set_nz8(v);
                } else {
                    self.y = self.a;
                    self.set_nz16(self.y);
                }
            }
            0xA9 => {
                // LDA #imm
                if self.flag_m() {
                    let v = self.fetch_pc8(bus, &mut cyc);
                    self.a = (self.a & 0xFF00) | u16::from(v);
                    self.set_nz8(v);
                } else {
                    let v = self.fetch_pc16(bus, &mut cyc);
                    self.a = v;
                    self.set_nz16(v);
                }
            }
            0xAA => {
                // TAX
                self.bus_idle(bus, &mut cyc);
                if self.flag_x() {
                    let v = self.a as u8;
                    self.x = u16::from(v);
                    self.set_nz8(v);
                } else {
                    self.x = self.a;
                    self.set_nz16(self.x);
                }
            }
            0xAB => {
                // PLB
                self.bus_idle(bus, &mut cyc);
                self.bus_idle(bus, &mut cyc);
                let v = self.pull_native(bus, &mut cyc);
                self.fix_emul_stack_high();
                self.dbr = v;
                self.set_nz8(v);
            }
            0xAC => {
                let ea = self.addr_abs(bus, &mut cyc);
                self.op_ldy(bus, ea, &mut cyc);
            }
            0xAD => {
                let ea = self.addr_abs(bus, &mut cyc);
                self.op_lda(bus, ea, &mut cyc);
            }
            0xAE => {
                let ea = self.addr_abs(bus, &mut cyc);
                self.op_ldx(bus, ea, &mut cyc);
            }
            0xAF => {
                let ea = self.addr_abs_long(bus, &mut cyc);
                self.op_lda(bus, ea, &mut cyc);
            }

            // ======================== 0xB0..=0xBF ========================
            0xB0 => self.op_branch(bus, self.flag_c(), &mut cyc),
            0xB1 => {
                let ea = self.addr_dp_ind_y(bus, false, &mut cyc);
                self.op_lda(bus, ea, &mut cyc);
            }
            0xB2 => {
                let ea = self.addr_dp_ind(bus, &mut cyc);
                self.op_lda(bus, ea, &mut cyc);
            }
            0xB3 => {
                let ea = self.addr_sr_ind_y(bus, &mut cyc);
                self.op_lda(bus, ea, &mut cyc);
            }
            0xB4 => {
                let ea = self.addr_dp_idx(bus, self.x, &mut cyc);
                self.op_ldy(bus, ea, &mut cyc);
            }
            0xB5 => {
                let ea = self.addr_dp_idx(bus, self.x, &mut cyc);
                self.op_lda(bus, ea, &mut cyc);
            }
            0xB6 => {
                let ea = self.addr_dp_idx(bus, self.y, &mut cyc);
                self.op_ldx(bus, ea, &mut cyc);
            }
            0xB7 => {
                let ea = self.addr_dp_ind_long_y(bus, &mut cyc);
                self.op_lda(bus, ea, &mut cyc);
            }
            0xB8 => {
                // CLV
                self.bus_idle(bus, &mut cyc);
                self.set_flag(flags::V, false);
            }
            0xB9 => {
                let ea = self.addr_abs_idx(bus, self.y, false, &mut cyc);
                self.op_lda(bus, ea, &mut cyc);
            }
            0xBA => {
                // TSX
                self.bus_idle(bus, &mut cyc);
                if self.flag_x() {
                    let v = self.s as u8;
                    self.x = u16::from(v);
                    self.set_nz8(v);
                } else {
                    self.x = self.s;
                    self.set_nz16(self.x);
                }
            }
            0xBB => {
                // TYX
                self.bus_idle(bus, &mut cyc);
                if self.flag_x() {
                    let v = self.y as u8;
                    self.x = u16::from(v);
                    self.set_nz8(v);
                } else {
                    self.x = self.y;
                    self.set_nz16(self.x);
                }
            }
            0xBC => {
                let ea = self.addr_abs_idx(bus, self.x, false, &mut cyc);
                self.op_ldy(bus, ea, &mut cyc);
            }
            0xBD => {
                let ea = self.addr_abs_idx(bus, self.x, false, &mut cyc);
                self.op_lda(bus, ea, &mut cyc);
            }
            0xBE => {
                let ea = self.addr_abs_idx(bus, self.y, false, &mut cyc);
                self.op_ldx(bus, ea, &mut cyc);
            }
            0xBF => {
                let ea = self.addr_abs_long_x(bus, &mut cyc);
                self.op_lda(bus, ea, &mut cyc);
            }

            // ======================== 0xC0..=0xCF ========================
            0xC0 => {
                // CPY #imm
                if self.flag_x() {
                    let v = self.fetch_pc8(bus, &mut cyc);
                    self.alu_cmp8(self.y as u8, v);
                } else {
                    let v = self.fetch_pc16(bus, &mut cyc);
                    self.alu_cmp16(self.y, v);
                }
            }
            0xC1 => {
                let ea = self.addr_dp_ind_x(bus, &mut cyc);
                self.op_read_m(
                    bus,
                    ea,
                    |cpu, v| cpu.alu_cmp8(cpu.a as u8, v),
                    |cpu, v| cpu.alu_cmp16(cpu.a, v),
                    &mut cyc,
                );
            }
            0xC2 => {
                // REP #imm
                let old_i = self.flag_i();
                let imm = self.fetch_pc8(bus, &mut cyc);
                self.bus_idle(bus, &mut cyc);
                self.p &= !imm;
                self.normalize_mode_registers();
                if self.flag_i() != old_i {
                    self.delayed_irq_i = Some(old_i);
                }
            }
            0xC3 => {
                let ea = self.addr_sr(bus, &mut cyc);
                self.op_read_m(
                    bus,
                    ea,
                    |cpu, v| cpu.alu_cmp8(cpu.a as u8, v),
                    |cpu, v| cpu.alu_cmp16(cpu.a, v),
                    &mut cyc,
                );
            }
            0xC4 => {
                let ea = self.addr_dp(bus, &mut cyc);
                self.op_cpy(bus, ea, &mut cyc);
            }
            0xC5 => {
                let ea = self.addr_dp(bus, &mut cyc);
                self.op_read_m(
                    bus,
                    ea,
                    |cpu, v| cpu.alu_cmp8(cpu.a as u8, v),
                    |cpu, v| cpu.alu_cmp16(cpu.a, v),
                    &mut cyc,
                );
            }
            0xC6 => {
                let ea = self.addr_dp(bus, &mut cyc);
                self.rmw(bus, ea, true, Self::alu_dec8, Self::alu_dec16, &mut cyc);
            }
            0xC7 => {
                let ea = self.addr_dp_ind_long(bus, &mut cyc);
                self.op_read_m(
                    bus,
                    ea,
                    |cpu, v| cpu.alu_cmp8(cpu.a as u8, v),
                    |cpu, v| cpu.alu_cmp16(cpu.a, v),
                    &mut cyc,
                );
            }
            0xC8 => {
                // INY
                self.bus_idle(bus, &mut cyc);
                if self.flag_x() {
                    let res = self.alu_inc8(self.y as u8);
                    self.y = u16::from(res);
                } else {
                    self.y = self.alu_inc16(self.y);
                }
            }
            0xC9 => {
                self.op_imm_m(
                    bus,
                    |cpu, v| cpu.alu_cmp8(cpu.a as u8, v),
                    |cpu, v| cpu.alu_cmp16(cpu.a, v),
                    &mut cyc,
                );
            }
            0xCA => {
                // DEX
                self.bus_idle(bus, &mut cyc);
                if self.flag_x() {
                    let res = self.alu_dec8(self.x as u8);
                    self.x = u16::from(res);
                } else {
                    self.x = self.alu_dec16(self.x);
                }
            }
            0xCB => {
                // WAI
                self.bus_idle(bus, &mut cyc);
                self.bus_idle(bus, &mut cyc);
                self.waiting = true;
            }
            0xCC => {
                let ea = self.addr_abs(bus, &mut cyc);
                self.op_cpy(bus, ea, &mut cyc);
            }
            0xCD => {
                let ea = self.addr_abs(bus, &mut cyc);
                self.op_read_m(
                    bus,
                    ea,
                    |cpu, v| cpu.alu_cmp8(cpu.a as u8, v),
                    |cpu, v| cpu.alu_cmp16(cpu.a, v),
                    &mut cyc,
                );
            }
            0xCE => {
                let ea = self.addr_abs(bus, &mut cyc);
                self.rmw(bus, ea, true, Self::alu_dec8, Self::alu_dec16, &mut cyc);
            }
            0xCF => {
                let ea = self.addr_abs_long(bus, &mut cyc);
                self.op_read_m(
                    bus,
                    ea,
                    |cpu, v| cpu.alu_cmp8(cpu.a as u8, v),
                    |cpu, v| cpu.alu_cmp16(cpu.a, v),
                    &mut cyc,
                );
            }

            // ======================== 0xD0..=0xDF ========================
            0xD0 => self.op_branch(bus, !self.flag_z(), &mut cyc),
            0xD1 => {
                let ea = self.addr_dp_ind_y(bus, false, &mut cyc);
                self.op_read_m(
                    bus,
                    ea,
                    |cpu, v| cpu.alu_cmp8(cpu.a as u8, v),
                    |cpu, v| cpu.alu_cmp16(cpu.a, v),
                    &mut cyc,
                );
            }
            0xD2 => {
                let ea = self.addr_dp_ind(bus, &mut cyc);
                self.op_read_m(
                    bus,
                    ea,
                    |cpu, v| cpu.alu_cmp8(cpu.a as u8, v),
                    |cpu, v| cpu.alu_cmp16(cpu.a, v),
                    &mut cyc,
                );
            }
            0xD3 => {
                let ea = self.addr_sr_ind_y(bus, &mut cyc);
                self.op_read_m(
                    bus,
                    ea,
                    |cpu, v| cpu.alu_cmp8(cpu.a as u8, v),
                    |cpu, v| cpu.alu_cmp16(cpu.a, v),
                    &mut cyc,
                );
            }
            0xD4 => {
                // PEI (dp) — new 65C816 op: pointer in Bank $00 NEVER 8-bit wraps; native S push + SH clamp.
                let dp = self.fetch_pc8(bus, &mut cyc);
                if (self.d & 0x00FF) != 0 {
                    self.bus_idle(bus, &mut cyc);
                }
                let p0 = self.d.wrapping_add(u16::from(dp));
                let p1 = p0.wrapping_add(1);
                let lo = self.bus_read(bus, u32::from(p0), &mut cyc);
                let hi = self.bus_read(bus, u32::from(p1), &mut cyc);
                self.push_native(bus, hi, &mut cyc);
                self.push_native(bus, lo, &mut cyc);
                self.fix_emul_stack_high();
            }
            0xD5 => {
                let ea = self.addr_dp_idx(bus, self.x, &mut cyc);
                self.op_read_m(
                    bus,
                    ea,
                    |cpu, v| cpu.alu_cmp8(cpu.a as u8, v),
                    |cpu, v| cpu.alu_cmp16(cpu.a, v),
                    &mut cyc,
                );
            }
            0xD6 => {
                let ea = self.addr_dp_idx(bus, self.x, &mut cyc);
                self.rmw(bus, ea, true, Self::alu_dec8, Self::alu_dec16, &mut cyc);
            }
            0xD7 => {
                let ea = self.addr_dp_ind_long_y(bus, &mut cyc);
                self.op_read_m(
                    bus,
                    ea,
                    |cpu, v| cpu.alu_cmp8(cpu.a as u8, v),
                    |cpu, v| cpu.alu_cmp16(cpu.a, v),
                    &mut cyc,
                );
            }
            0xD8 => {
                // CLD
                self.bus_idle(bus, &mut cyc);
                self.set_flag(flags::D, false);
            }
            0xD9 => {
                let ea = self.addr_abs_idx(bus, self.y, false, &mut cyc);
                self.op_read_m(
                    bus,
                    ea,
                    |cpu, v| cpu.alu_cmp8(cpu.a as u8, v),
                    |cpu, v| cpu.alu_cmp16(cpu.a, v),
                    &mut cyc,
                );
            }
            0xDA => {
                // PHX
                self.bus_idle(bus, &mut cyc);
                if self.flag_x() {
                    self.push_emul(bus, self.x as u8, &mut cyc);
                } else {
                    let [lo, hi] = self.x.to_le_bytes();
                    self.push_native(bus, hi, &mut cyc);
                    self.push_native(bus, lo, &mut cyc);
                }
            }
            0xDB => {
                // STP
                self.bus_idle(bus, &mut cyc);
                self.bus_idle(bus, &mut cyc);
                self.stopped = true;
            }
            0xDC => {
                // JML [abs] — 24-bit pointer ALWAYS in Bank $00 (16-bit wrap).
                let ptr = self.fetch_pc16(bus, &mut cyc);
                let lo = self.bus_read(bus, u32::from(ptr), &mut cyc);
                let hi = self.bus_read(bus, u32::from(ptr.wrapping_add(1)), &mut cyc);
                let bank = self.bus_read(bus, u32::from(ptr.wrapping_add(2)), &mut cyc);
                self.pbr = bank;
                self.pc = u16::from_le_bytes([lo, hi]);
            }
            0xDD => {
                let ea = self.addr_abs_idx(bus, self.x, false, &mut cyc);
                self.op_read_m(
                    bus,
                    ea,
                    |cpu, v| cpu.alu_cmp8(cpu.a as u8, v),
                    |cpu, v| cpu.alu_cmp16(cpu.a, v),
                    &mut cyc,
                );
            }
            0xDE => {
                let ea = self.addr_abs_idx(bus, self.x, true, &mut cyc);
                self.rmw(bus, ea, true, Self::alu_dec8, Self::alu_dec16, &mut cyc);
            }
            0xDF => {
                let ea = self.addr_abs_long_x(bus, &mut cyc);
                self.op_read_m(
                    bus,
                    ea,
                    |cpu, v| cpu.alu_cmp8(cpu.a as u8, v),
                    |cpu, v| cpu.alu_cmp16(cpu.a, v),
                    &mut cyc,
                );
            }

            // ======================== 0xE0..=0xEF ========================
            0xE0 => {
                // CPX #imm
                if self.flag_x() {
                    let v = self.fetch_pc8(bus, &mut cyc);
                    self.alu_cmp8(self.x as u8, v);
                } else {
                    let v = self.fetch_pc16(bus, &mut cyc);
                    self.alu_cmp16(self.x, v);
                }
            }
            0xE1 => {
                let ea = self.addr_dp_ind_x(bus, &mut cyc);
                self.op_read_m(bus, ea, Self::alu_sbc8, Self::alu_sbc16, &mut cyc);
            }
            0xE2 => {
                // SEP #imm
                let old_i = self.flag_i();
                let imm = self.fetch_pc8(bus, &mut cyc);
                self.bus_idle(bus, &mut cyc);
                self.p |= imm;
                self.normalize_mode_registers();
                if self.flag_i() != old_i {
                    self.delayed_irq_i = Some(old_i);
                }
            }
            0xE3 => {
                let ea = self.addr_sr(bus, &mut cyc);
                self.op_read_m(bus, ea, Self::alu_sbc8, Self::alu_sbc16, &mut cyc);
            }
            0xE4 => {
                let ea = self.addr_dp(bus, &mut cyc);
                self.op_cpx(bus, ea, &mut cyc);
            }
            0xE5 => {
                let ea = self.addr_dp(bus, &mut cyc);
                self.op_read_m(bus, ea, Self::alu_sbc8, Self::alu_sbc16, &mut cyc);
            }
            0xE6 => {
                let ea = self.addr_dp(bus, &mut cyc);
                self.rmw(bus, ea, true, Self::alu_inc8, Self::alu_inc16, &mut cyc);
            }
            0xE7 => {
                let ea = self.addr_dp_ind_long(bus, &mut cyc);
                self.op_read_m(bus, ea, Self::alu_sbc8, Self::alu_sbc16, &mut cyc);
            }
            0xE8 => {
                // INX
                self.bus_idle(bus, &mut cyc);
                if self.flag_x() {
                    let res = self.alu_inc8(self.x as u8);
                    self.x = u16::from(res);
                } else {
                    self.x = self.alu_inc16(self.x);
                }
            }
            0xE9 => {
                self.op_imm_m(bus, Self::alu_sbc8, Self::alu_sbc16, &mut cyc);
            }
            0xEA => {
                // NOP
                self.bus_idle(bus, &mut cyc);
            }
            0xEB => {
                // XBA (always swaps B <-> A and sets 8-bit N/Z from new low byte A)
                self.bus_idle(bus, &mut cyc);
                self.bus_idle(bus, &mut cyc);
                self.a = self.a.swap_bytes();
                self.set_nz8(self.a as u8);
            }
            0xEC => {
                let ea = self.addr_abs(bus, &mut cyc);
                self.op_cpx(bus, ea, &mut cyc);
            }
            0xED => {
                let ea = self.addr_abs(bus, &mut cyc);
                self.op_read_m(bus, ea, Self::alu_sbc8, Self::alu_sbc16, &mut cyc);
            }
            0xEE => {
                let ea = self.addr_abs(bus, &mut cyc);
                self.rmw(bus, ea, true, Self::alu_inc8, Self::alu_inc16, &mut cyc);
            }
            0xEF => {
                let ea = self.addr_abs_long(bus, &mut cyc);
                self.op_read_m(bus, ea, Self::alu_sbc8, Self::alu_sbc16, &mut cyc);
            }

            // ======================== 0xF0..=0xFF ========================
            0xF0 => self.op_branch(bus, self.flag_z(), &mut cyc),
            0xF1 => {
                let ea = self.addr_dp_ind_y(bus, false, &mut cyc);
                self.op_read_m(bus, ea, Self::alu_sbc8, Self::alu_sbc16, &mut cyc);
            }
            0xF2 => {
                let ea = self.addr_dp_ind(bus, &mut cyc);
                self.op_read_m(bus, ea, Self::alu_sbc8, Self::alu_sbc16, &mut cyc);
            }
            0xF3 => {
                let ea = self.addr_sr_ind_y(bus, &mut cyc);
                self.op_read_m(bus, ea, Self::alu_sbc8, Self::alu_sbc16, &mut cyc);
            }
            0xF4 => {
                // PEA abs
                let val = self.fetch_pc16(bus, &mut cyc);
                let [lo, hi] = val.to_le_bytes();
                self.push_native(bus, hi, &mut cyc);
                self.push_native(bus, lo, &mut cyc);
                self.fix_emul_stack_high();
            }
            0xF5 => {
                let ea = self.addr_dp_idx(bus, self.x, &mut cyc);
                self.op_read_m(bus, ea, Self::alu_sbc8, Self::alu_sbc16, &mut cyc);
            }
            0xF6 => {
                let ea = self.addr_dp_idx(bus, self.x, &mut cyc);
                self.rmw(bus, ea, true, Self::alu_inc8, Self::alu_inc16, &mut cyc);
            }
            0xF7 => {
                let ea = self.addr_dp_ind_long_y(bus, &mut cyc);
                self.op_read_m(bus, ea, Self::alu_sbc8, Self::alu_sbc16, &mut cyc);
            }
            0xF8 => {
                // SED
                self.bus_idle(bus, &mut cyc);
                self.set_flag(flags::D, true);
            }
            0xF9 => {
                let ea = self.addr_abs_idx(bus, self.y, false, &mut cyc);
                self.op_read_m(bus, ea, Self::alu_sbc8, Self::alu_sbc16, &mut cyc);
            }
            0xFA => {
                // PLX
                self.bus_idle(bus, &mut cyc);
                self.bus_idle(bus, &mut cyc);
                if self.flag_x() {
                    let v = self.pull_emul(bus, &mut cyc);
                    self.x = u16::from(v);
                    self.set_nz8(v);
                } else {
                    let lo = self.pull_native(bus, &mut cyc);
                    let hi = self.pull_native(bus, &mut cyc);
                    self.x = u16::from_le_bytes([lo, hi]);
                    self.set_nz16(self.x);
                }
            }
            0xFB => {
                // XCE
                self.bus_idle(bus, &mut cyc);
                let old_c = self.flag_c();
                let old_e = self.emulation;
                self.emulation = old_c;
                self.set_flag(flags::C, old_e);
                self.normalize_mode_registers();
            }
            0xFC => {
                // JSR (abs,X) — cycle order: op, lo, push PCH, push PCL, hi, idle, ptr lo, ptr hi.
                let lo = self.fetch_pc8(bus, &mut cyc);
                let ret = self.pc; // Address of last byte (`hi`) of the 3-byte instruction.
                let [rlo, rhi] = ret.to_le_bytes();
                self.push_native(bus, rhi, &mut cyc);
                self.push_native(bus, rlo, &mut cyc);
                let hi = self.fetch_pc8(bus, &mut cyc);
                self.bus_idle(bus, &mut cyc);
                let ptr = u16::from_le_bytes([lo, hi]).wrapping_add(self.x);
                let tlo = self.bus_read(bus, bank24(self.pbr, ptr), &mut cyc);
                let thi = self.bus_read(bus, bank24(self.pbr, ptr.wrapping_add(1)), &mut cyc);
                self.fix_emul_stack_high();
                self.pc = u16::from_le_bytes([tlo, thi]);
            }
            0xFD => {
                let ea = self.addr_abs_idx(bus, self.x, false, &mut cyc);
                self.op_read_m(bus, ea, Self::alu_sbc8, Self::alu_sbc16, &mut cyc);
            }
            0xFE => {
                let ea = self.addr_abs_idx(bus, self.x, true, &mut cyc);
                self.rmw(bus, ea, true, Self::alu_inc8, Self::alu_inc16, &mut cyc);
            }
            0xFF => {
                let ea = self.addr_abs_long_x(bus, &mut cyc);
                self.op_read_m(bus, ea, Self::alu_sbc8, Self::alu_sbc16, &mut cyc);
            }
        }

        self.cycles = self.cycles.wrapping_add(u64::from(cyc));
        cyc
    }
}
