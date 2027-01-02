// SPDX-License-Identifier: MIT
//! Clean-room WDC 65SC02 / 65C02 CMOS instruction execution engine (Atari Lynx Mikey).
//!
//! Implements all 212 official WDC 65SC02 CMOS opcodes and all 44 defined multi-byte /
//! multi-cycle CMOS NOPs with hardware-accurate bus timing:
//! - New addressing modes: `(zp)` zero-page indirect, `JMP (abs,X)` indexed indirect,
//!   and `BBR0-7`/`BBS0-7` zero-page + relative branch.
//! - New instructions: `BRA`, `PHX`/`PHY`/`PLX`/`PLY`, `STZ`, `TRB`/`TSB`, `INC A`/`DEC A`,
//!   `BIT #imm` (`Z`-only!), `BIT zp,X`/`abs,X`, `RMB0-7`/`SMB0-7`/`BBR0-7`/`BBS0-7`, `WAI`/`STP`.
//! - CMOS architectural fixes:
//!   - `JMP ($xxFF)` crosses page boundaries properly (+1 cycle = 6 cycles).
//!   - `ADC`/`SBC` in decimal mode (`D == 1`) consume +1 cycle and produce valid `N`/`Z`/`V`/`C`.
//!   - `D` flag is cleared after pushing `P` on `BRK`/`IRQ`/`NMI` (and cleared on `RESET`).
//!   - RMW instructions perform read -> dummy read -> write (never spurious dummy write).
//!   - `ASL`/`LSR`/`ROL`/`ROR` `abs,X` take 6 cycles without page cross, 7 cycles with page cross
//!     (while `INC`/`DEC` `abs,X` remain 7 cycles unconditionally).

use crate::exec::StepCtx;
use crate::{flags, vectors, Bus6502, Cpu6502};

impl Cpu6502 {
    /// Zero-page indirect `(zp)` addressing (5 cycles total with read/write).
    #[inline]
    fn addr_zp_ind<B: Bus6502>(&mut self, bus: &mut B, cyc: &mut StepCtx) -> u16 {
        let zp = self.fetch_pc(bus, cyc);
        let lo = self.bus_read(bus, u16::from(zp), cyc);
        let hi = self.bus_read(bus, u16::from(zp.wrapping_add(1)), cyc);
        u16::from_le_bytes([lo, hi])
    }

    /// CMOS zero-page indexed (`zp,X` / `zp,Y`): dummy-reads `PC - 1` (the operand byte)
    /// instead of NMOS `0x0000 | base`.
    #[inline]
    fn addr_zp_indexed_cmos<B: Bus6502>(&mut self, bus: &mut B, idx: u8, cyc: &mut StepCtx) -> u16 {
        let base = self.fetch_pc(bus, cyc);
        let _ = self.bus_read(bus, self.pc.wrapping_sub(1), cyc);
        u16::from(base.wrapping_add(idx))
    }

    /// CMOS absolute indexed READ (`abs,X` / `abs,Y`): on page cross, dummy-reads `PC - 1`
    /// (the high operand byte) instead of NMOS wrong-page `partial`.
    #[inline]
    fn addr_abs_indexed_read_cmos<B: Bus6502>(
        &mut self,
        bus: &mut B,
        idx: u8,
        cyc: &mut StepCtx,
    ) -> u16 {
        let lo = self.fetch_pc(bus, cyc);
        let hi = self.fetch_pc(bus, cyc);
        let base = u16::from_le_bytes([lo, hi]);
        let addr = base.wrapping_add(u16::from(idx));
        let partial = (base & 0xFF00) | (addr & 0x00FF);
        if partial != addr {
            let _ = self.bus_read(bus, self.pc.wrapping_sub(1), cyc);
        }
        addr
    }

    /// CMOS absolute indexed WRITE / 7-cycle RMW (`STA abs,X`, `STA abs,Y`, `STZ abs,X`,
    /// `INC abs,X`, `DEC abs,X`): unconditionally dummy-reads `PC - 1` (the high operand byte)
    /// instead of NMOS `partial`, preventing spurious MMIO reads across page boundaries.
    #[inline]
    fn addr_abs_indexed_write_cmos<B: Bus6502>(
        &mut self,
        bus: &mut B,
        idx: u8,
        cyc: &mut StepCtx,
    ) -> u16 {
        let lo = self.fetch_pc(bus, cyc);
        let hi = self.fetch_pc(bus, cyc);
        let base = u16::from_le_bytes([lo, hi]);
        let addr = base.wrapping_add(u16::from(idx));
        let _ = self.bus_read(bus, self.pc.wrapping_sub(1), cyc);
        addr
    }

    /// CMOS indexed indirect `(zp,X)`: dummy-reads `PC - 1` (the zp operand byte) instead of
    /// NMOS `0x0000 | zp`.
    #[inline]
    fn addr_ind_x_cmos<B: Bus6502>(&mut self, bus: &mut B, cyc: &mut StepCtx) -> u16 {
        let zp = self.fetch_pc(bus, cyc);
        let _ = self.bus_read(bus, self.pc.wrapping_sub(1), cyc);
        let ptr = zp.wrapping_add(self.x);
        let lo = self.bus_read(bus, u16::from(ptr), cyc);
        let hi = self.bus_read(bus, u16::from(ptr.wrapping_add(1)), cyc);
        u16::from_le_bytes([lo, hi])
    }

    /// CMOS indirect indexed `(zp),Y` READ: on page cross, dummy-reads `PC - 1` (the zp operand
    /// byte) instead of NMOS wrong-page `partial`.
    #[inline]
    fn addr_ind_y_read_cmos<B: Bus6502>(&mut self, bus: &mut B, cyc: &mut StepCtx) -> u16 {
        let zp = self.fetch_pc(bus, cyc);
        let lo = self.bus_read(bus, u16::from(zp), cyc);
        let hi = self.bus_read(bus, u16::from(zp.wrapping_add(1)), cyc);
        let base = u16::from_le_bytes([lo, hi]);
        let addr = base.wrapping_add(u16::from(self.y));
        let partial = (base & 0xFF00) | (addr & 0x00FF);
        if partial != addr {
            let _ = self.bus_read(bus, self.pc.wrapping_sub(1), cyc);
        }
        addr
    }

    /// CMOS indirect indexed `(zp),Y` WRITE (`STA (zp),Y`): unconditionally dummy-reads `PC - 1`
    /// (the zp operand byte) instead of NMOS wrong-page `partial`.
    #[inline]
    fn addr_ind_y_write_cmos<B: Bus6502>(&mut self, bus: &mut B, cyc: &mut StepCtx) -> u16 {
        let zp = self.fetch_pc(bus, cyc);
        let lo = self.bus_read(bus, u16::from(zp), cyc);
        let hi = self.bus_read(bus, u16::from(zp.wrapping_add(1)), cyc);
        let base = u16::from_le_bytes([lo, hi]);
        let addr = base.wrapping_add(u16::from(self.y));
        let _ = self.bus_read(bus, self.pc.wrapping_sub(1), cyc);
        addr
    }

    /// CMOS relative branch: avoids NMOS wrong-page `partial` dummy read on page-crossing taken
    /// branches by re-reading `self.pc` on cycle 4 instead.
    #[inline]
    fn op_branch_cmos<B: Bus6502>(&mut self, bus: &mut B, cond: bool, cyc: &mut StepCtx) {
        let offset = self.fetch_pc(bus, cyc) as i8;
        if cond {
            let target = self.pc.wrapping_add(i16::from(offset) as u16);
            let partial = (self.pc & 0xFF00) | (target & 0x00FF);
            let page_crossed = partial != target;
            let _ = self.bus_read_inner(bus, self.pc, cyc, !page_crossed);
            if page_crossed {
                let _ = self.bus_read(bus, self.pc, cyc);
            }
            self.pc = target;
        }
    }

    /// CMOS Read-Modify-Write cycle sequence: read -> dummy read -> write new value.
    #[inline]
    fn op_rmw_cmos<B: Bus6502, F>(&mut self, bus: &mut B, addr: u16, cyc: &mut StepCtx, f: F)
    where
        F: FnOnce(&mut Self, u8) -> u8,
    {
        let val = self.bus_read(bus, addr, cyc);
        let _ = self.bus_read(bus, addr, cyc);
        let new_val = f(self, val);
        self.bus_write(bus, addr, new_val, cyc);
    }

    /// WDC 65SC02 CMOS `ADC` (adds +1 cycle and computes valid `N`/`Z`/`V`/`C` in decimal mode).
    #[inline]
    fn op_adc_cmos<B: Bus6502>(&mut self, bus: &mut B, val: u8, cyc: &mut StepCtx) {
        let carry_in = u16::from(self.get_flag(flags::C));
        if self.decimal_mode && self.get_flag(flags::D) {
            let mut lo = u16::from(self.a & 0x0F) + u16::from(val & 0x0F) + carry_in;
            if lo >= 0x0A {
                lo = ((lo + 0x06) & 0x0F) + 0x10;
            }
            let mut sum = u16::from(self.a & 0xF0) + u16::from(val & 0xF0) + lo;
            let v_flag =
                (!(u16::from(self.a) ^ u16::from(val)) & (u16::from(self.a) ^ sum) & 0x80) != 0;
            if sum >= 0xA0 {
                sum += 0x60;
            }
            let res = (sum & 0xFF) as u8;
            self.set_flag(flags::C, sum >= 0x100);
            self.set_flag(flags::V, v_flag);
            self.a = res;
            self.set_nz(res);
            // WDC 65C02 / 65SC02 decimal-mode adjustment penalty: +1 cycle.
            let _ = self.bus_read(bus, self.pc, cyc);
        } else {
            let sum = u16::from(self.a) + u16::from(val) + carry_in;
            let res = sum as u8;
            self.set_flag(flags::C, sum > 0xFF);
            self.set_flag(flags::V, (!(self.a ^ val) & (self.a ^ res) & 0x80) != 0);
            self.a = res;
            self.set_nz(res);
        }
    }

    /// WDC 65SC02 CMOS `SBC` (adds +1 cycle and computes valid `N`/`Z`/`V`/`C` in decimal mode).
    #[inline]
    fn op_sbc_cmos<B: Bus6502>(&mut self, bus: &mut B, val: u8, cyc: &mut StepCtx) {
        let carry_in = i16::from(self.get_flag(flags::C));
        let bin_diff = i16::from(self.a) - i16::from(val) - (1 - carry_in);
        let bin_res = (bin_diff & 0xFF) as u8;
        self.set_flag(flags::C, bin_diff >= 0);
        self.set_flag(flags::V, ((self.a ^ val) & (self.a ^ bin_res) & 0x80) != 0);

        if self.decimal_mode && self.get_flag(flags::D) {
            let al = i16::from(self.a & 0x0F) - i16::from(val & 0x0F) - (1 - carry_in);
            let mut res = bin_diff;
            if res < 0 {
                res -= 0x60;
            }
            if al < 0 {
                res -= 0x06;
            }
            let final_a = (res & 0xFF) as u8;
            self.a = final_a;
            self.set_nz(final_a);
            // WDC 65C02 / 65SC02 decimal-mode adjustment penalty: +1 cycle.
            let _ = self.bus_read(bus, self.pc, cyc);
        } else {
            self.a = bin_res;
            self.set_nz(bin_res);
        }
    }

    /// Execute one WDC / GTE 65SC02 CMOS instruction (or handle `STP`/`WAI`/hardware interrupt).
    pub(crate) fn step_65sc02<B: Bus6502>(&mut self, bus: &mut B) -> u32 {
        if self.stopped {
            bus.on_cycle();
            if bus.halt_low() {
                bus.on_halt_cycle();
            }
            self.cycles = self.cycles.wrapping_add(1);
            return 1;
        }

        let poll_nmi_active = bus.poll_nmi_line().is_some();
        let poll_irq_active = bus.poll_irq_line().is_some();

        if self.waiting {
            if self.interrupts_enabled {
                let mut wait_ctx = StepCtx::default();
                self.sample_bus_interrupts(bus, &mut wait_ctx, false);
                let nmi_ready = if poll_nmi_active {
                    self.nmi_pending_next || self.nmi_pending
                } else {
                    self.nmi_pending
                };
                if nmi_ready {
                    self.waiting = false;
                    return self.service_hardware_interrupt(bus, true);
                }
                if self.irq_line {
                    self.waiting = false;
                    let effective_i = if poll_irq_active {
                        self.delayed_irq_i = None;
                        self.get_flag(flags::I)
                    } else {
                        self.delayed_irq_i.take().unwrap_or(self.get_flag(flags::I))
                    };
                    if !effective_i {
                        return self.service_hardware_interrupt(bus, false);
                    }
                    // WDC 65C02: IRQ wakes WAI even when I=1, resuming at the next instruction.
                } else {
                    bus.on_cycle();
                    if bus.halt_low() {
                        bus.on_halt_cycle();
                    }
                    self.sample_bus_interrupts(bus, &mut wait_ctx, false);
                    self.cycles = self.cycles.wrapping_add(1);
                    return 1;
                }
            } else {
                bus.on_cycle();
                if bus.halt_low() {
                    bus.on_halt_cycle();
                }
                self.cycles = self.cycles.wrapping_add(1);
                return 1;
            }
        } else if self.interrupts_enabled {
            let take_nmi = if poll_nmi_active {
                self.nmi_pending_next
            } else {
                self.nmi_pending
            };
            if take_nmi {
                return self.service_hardware_interrupt(bus, true);
            }
            let take_irq = if poll_irq_active {
                self.delayed_irq_i = None;
                self.irq_pending_next
            } else {
                let effective_i = self.delayed_irq_i.take().unwrap_or(self.get_flag(flags::I));
                self.irq_line && !effective_i
            };
            if take_irq {
                return self.service_hardware_interrupt(bus, false);
            }
        } else {
            self.delayed_irq_i = None;
            self.irq_pending_next = false;
            self.nmi_pending_next = false;
        }

        let mut cyc = StepCtx::default();
        let mut suppress_interrupt_poll = false;
        let mut use_curr_interrupt_poll = false;
        let opcode = self.fetch_pc(bus, &mut cyc);

        match opcode {
            // ---- BRK ($00): pushes original D, then sets I=1 and clears D=0 ----
            0x00 => {
                let _ = self.fetch_pc(bus, &mut cyc);
                let [pcl, pch] = self.pc.to_le_bytes();
                self.push(bus, pch, &mut cyc);
                self.push(bus, pcl, &mut cyc);
                let pushed_p = self.p | flags::B | flags::U;
                self.push(bus, pushed_p, &mut cyc);
                self.set_flag(flags::I, true);
                self.set_flag(flags::D, false);
                let lo = self.bus_read(bus, vectors::IRQ, &mut cyc);
                let hi = self.bus_read(bus, vectors::IRQ.wrapping_add(1), &mut cyc);
                self.pc = u16::from_le_bytes([lo, hi]);
                suppress_interrupt_poll = true;
            }

            // ---- ORA (including CMOS (zp) $12) ----
            0x09 => {
                let v = self.fetch_pc(bus, &mut cyc);
                self.a |= v;
                self.set_nz(self.a);
            }
            0x05 => {
                let a = self.addr_zp(bus, &mut cyc);
                self.a |= self.bus_read(bus, a, &mut cyc);
                self.set_nz(self.a);
            }
            0x15 => {
                let a = self.addr_zp_indexed_cmos(bus, self.x, &mut cyc);
                self.a |= self.bus_read(bus, a, &mut cyc);
                self.set_nz(self.a);
            }
            0x0D => {
                let a = self.addr_abs(bus, &mut cyc);
                self.a |= self.bus_read(bus, a, &mut cyc);
                self.set_nz(self.a);
            }
            0x1D => {
                let a = self.addr_abs_indexed_read_cmos(bus, self.x, &mut cyc);
                self.a |= self.bus_read(bus, a, &mut cyc);
                self.set_nz(self.a);
            }
            0x19 => {
                let a = self.addr_abs_indexed_read_cmos(bus, self.y, &mut cyc);
                self.a |= self.bus_read(bus, a, &mut cyc);
                self.set_nz(self.a);
            }
            0x01 => {
                let a = self.addr_ind_x_cmos(bus, &mut cyc);
                self.a |= self.bus_read(bus, a, &mut cyc);
                self.set_nz(self.a);
            }
            0x11 => {
                let a = self.addr_ind_y_read_cmos(bus, &mut cyc);
                self.a |= self.bus_read(bus, a, &mut cyc);
                self.set_nz(self.a);
            }
            0x12 => {
                let a = self.addr_zp_ind(bus, &mut cyc);
                self.a |= self.bus_read(bus, a, &mut cyc);
                self.set_nz(self.a);
            }

            // ---- AND (including CMOS (zp) $32) ----
            0x29 => {
                let v = self.fetch_pc(bus, &mut cyc);
                self.a &= v;
                self.set_nz(self.a);
            }
            0x25 => {
                let a = self.addr_zp(bus, &mut cyc);
                self.a &= self.bus_read(bus, a, &mut cyc);
                self.set_nz(self.a);
            }
            0x35 => {
                let a = self.addr_zp_indexed_cmos(bus, self.x, &mut cyc);
                self.a &= self.bus_read(bus, a, &mut cyc);
                self.set_nz(self.a);
            }
            0x2D => {
                let a = self.addr_abs(bus, &mut cyc);
                self.a &= self.bus_read(bus, a, &mut cyc);
                self.set_nz(self.a);
            }
            0x3D => {
                let a = self.addr_abs_indexed_read_cmos(bus, self.x, &mut cyc);
                self.a &= self.bus_read(bus, a, &mut cyc);
                self.set_nz(self.a);
            }
            0x39 => {
                let a = self.addr_abs_indexed_read_cmos(bus, self.y, &mut cyc);
                self.a &= self.bus_read(bus, a, &mut cyc);
                self.set_nz(self.a);
            }
            0x21 => {
                let a = self.addr_ind_x_cmos(bus, &mut cyc);
                self.a &= self.bus_read(bus, a, &mut cyc);
                self.set_nz(self.a);
            }
            0x31 => {
                let a = self.addr_ind_y_read_cmos(bus, &mut cyc);
                self.a &= self.bus_read(bus, a, &mut cyc);
                self.set_nz(self.a);
            }
            0x32 => {
                let a = self.addr_zp_ind(bus, &mut cyc);
                self.a &= self.bus_read(bus, a, &mut cyc);
                self.set_nz(self.a);
            }

            // ---- EOR (including CMOS (zp) $52) ----
            0x49 => {
                let v = self.fetch_pc(bus, &mut cyc);
                self.a ^= v;
                self.set_nz(self.a);
            }
            0x45 => {
                let a = self.addr_zp(bus, &mut cyc);
                self.a ^= self.bus_read(bus, a, &mut cyc);
                self.set_nz(self.a);
            }
            0x55 => {
                let a = self.addr_zp_indexed_cmos(bus, self.x, &mut cyc);
                self.a ^= self.bus_read(bus, a, &mut cyc);
                self.set_nz(self.a);
            }
            0x4D => {
                let a = self.addr_abs(bus, &mut cyc);
                self.a ^= self.bus_read(bus, a, &mut cyc);
                self.set_nz(self.a);
            }
            0x5D => {
                let a = self.addr_abs_indexed_read_cmos(bus, self.x, &mut cyc);
                self.a ^= self.bus_read(bus, a, &mut cyc);
                self.set_nz(self.a);
            }
            0x59 => {
                let a = self.addr_abs_indexed_read_cmos(bus, self.y, &mut cyc);
                self.a ^= self.bus_read(bus, a, &mut cyc);
                self.set_nz(self.a);
            }
            0x41 => {
                let a = self.addr_ind_x_cmos(bus, &mut cyc);
                self.a ^= self.bus_read(bus, a, &mut cyc);
                self.set_nz(self.a);
            }
            0x51 => {
                let a = self.addr_ind_y_read_cmos(bus, &mut cyc);
                self.a ^= self.bus_read(bus, a, &mut cyc);
                self.set_nz(self.a);
            }
            0x52 => {
                let a = self.addr_zp_ind(bus, &mut cyc);
                self.a ^= self.bus_read(bus, a, &mut cyc);
                self.set_nz(self.a);
            }

            // ---- ADC (including CMOS (zp) $72 and decimal +1 cycle) ----
            0x69 => {
                let v = self.fetch_pc(bus, &mut cyc);
                self.op_adc_cmos(bus, v, &mut cyc);
            }
            0x65 => {
                let a = self.addr_zp(bus, &mut cyc);
                let v = self.bus_read(bus, a, &mut cyc);
                self.op_adc_cmos(bus, v, &mut cyc);
            }
            0x75 => {
                let a = self.addr_zp_indexed_cmos(bus, self.x, &mut cyc);
                let v = self.bus_read(bus, a, &mut cyc);
                self.op_adc_cmos(bus, v, &mut cyc);
            }
            0x6D => {
                let a = self.addr_abs(bus, &mut cyc);
                let v = self.bus_read(bus, a, &mut cyc);
                self.op_adc_cmos(bus, v, &mut cyc);
            }
            0x7D => {
                let a = self.addr_abs_indexed_read_cmos(bus, self.x, &mut cyc);
                let v = self.bus_read(bus, a, &mut cyc);
                self.op_adc_cmos(bus, v, &mut cyc);
            }
            0x79 => {
                let a = self.addr_abs_indexed_read_cmos(bus, self.y, &mut cyc);
                let v = self.bus_read(bus, a, &mut cyc);
                self.op_adc_cmos(bus, v, &mut cyc);
            }
            0x61 => {
                let a = self.addr_ind_x_cmos(bus, &mut cyc);
                let v = self.bus_read(bus, a, &mut cyc);
                self.op_adc_cmos(bus, v, &mut cyc);
            }
            0x71 => {
                let a = self.addr_ind_y_read_cmos(bus, &mut cyc);
                let v = self.bus_read(bus, a, &mut cyc);
                self.op_adc_cmos(bus, v, &mut cyc);
            }
            0x72 => {
                let a = self.addr_zp_ind(bus, &mut cyc);
                let v = self.bus_read(bus, a, &mut cyc);
                self.op_adc_cmos(bus, v, &mut cyc);
            }

            // ---- SBC (including CMOS (zp) $F2 and decimal +1 cycle; $EB is 1-cycle NOP) ----
            0xE9 => {
                let v = self.fetch_pc(bus, &mut cyc);
                self.op_sbc_cmos(bus, v, &mut cyc);
            }
            0xE5 => {
                let a = self.addr_zp(bus, &mut cyc);
                let v = self.bus_read(bus, a, &mut cyc);
                self.op_sbc_cmos(bus, v, &mut cyc);
            }
            0xF5 => {
                let a = self.addr_zp_indexed_cmos(bus, self.x, &mut cyc);
                let v = self.bus_read(bus, a, &mut cyc);
                self.op_sbc_cmos(bus, v, &mut cyc);
            }
            0xED => {
                let a = self.addr_abs(bus, &mut cyc);
                let v = self.bus_read(bus, a, &mut cyc);
                self.op_sbc_cmos(bus, v, &mut cyc);
            }
            0xFD => {
                let a = self.addr_abs_indexed_read_cmos(bus, self.x, &mut cyc);
                let v = self.bus_read(bus, a, &mut cyc);
                self.op_sbc_cmos(bus, v, &mut cyc);
            }
            0xF9 => {
                let a = self.addr_abs_indexed_read_cmos(bus, self.y, &mut cyc);
                let v = self.bus_read(bus, a, &mut cyc);
                self.op_sbc_cmos(bus, v, &mut cyc);
            }
            0xE1 => {
                let a = self.addr_ind_x_cmos(bus, &mut cyc);
                let v = self.bus_read(bus, a, &mut cyc);
                self.op_sbc_cmos(bus, v, &mut cyc);
            }
            0xF1 => {
                let a = self.addr_ind_y_read_cmos(bus, &mut cyc);
                let v = self.bus_read(bus, a, &mut cyc);
                self.op_sbc_cmos(bus, v, &mut cyc);
            }
            0xF2 => {
                let a = self.addr_zp_ind(bus, &mut cyc);
                let v = self.bus_read(bus, a, &mut cyc);
                self.op_sbc_cmos(bus, v, &mut cyc);
            }

            // ---- CMP (including CMOS (zp) $D2) ----
            0xC9 => {
                let v = self.fetch_pc(bus, &mut cyc);
                self.op_compare(self.a, v);
            }
            0xC5 => {
                let a = self.addr_zp(bus, &mut cyc);
                let v = self.bus_read(bus, a, &mut cyc);
                self.op_compare(self.a, v);
            }
            0xD5 => {
                let a = self.addr_zp_indexed_cmos(bus, self.x, &mut cyc);
                let v = self.bus_read(bus, a, &mut cyc);
                self.op_compare(self.a, v);
            }
            0xCD => {
                let a = self.addr_abs(bus, &mut cyc);
                let v = self.bus_read(bus, a, &mut cyc);
                self.op_compare(self.a, v);
            }
            0xDD => {
                let a = self.addr_abs_indexed_read_cmos(bus, self.x, &mut cyc);
                let v = self.bus_read(bus, a, &mut cyc);
                self.op_compare(self.a, v);
            }
            0xD9 => {
                let a = self.addr_abs_indexed_read_cmos(bus, self.y, &mut cyc);
                let v = self.bus_read(bus, a, &mut cyc);
                self.op_compare(self.a, v);
            }
            0xC1 => {
                let a = self.addr_ind_x_cmos(bus, &mut cyc);
                let v = self.bus_read(bus, a, &mut cyc);
                self.op_compare(self.a, v);
            }
            0xD1 => {
                let a = self.addr_ind_y_read_cmos(bus, &mut cyc);
                let v = self.bus_read(bus, a, &mut cyc);
                self.op_compare(self.a, v);
            }
            0xD2 => {
                let a = self.addr_zp_ind(bus, &mut cyc);
                let v = self.bus_read(bus, a, &mut cyc);
                self.op_compare(self.a, v);
            }

            // ---- CPX ----
            0xE0 => {
                let v = self.fetch_pc(bus, &mut cyc);
                self.op_compare(self.x, v);
            }
            0xE4 => {
                let a = self.addr_zp(bus, &mut cyc);
                let v = self.bus_read(bus, a, &mut cyc);
                self.op_compare(self.x, v);
            }
            0xEC => {
                let a = self.addr_abs(bus, &mut cyc);
                let v = self.bus_read(bus, a, &mut cyc);
                self.op_compare(self.x, v);
            }

            // ---- CPY ----
            0xC0 => {
                let v = self.fetch_pc(bus, &mut cyc);
                self.op_compare(self.y, v);
            }
            0xC4 => {
                let a = self.addr_zp(bus, &mut cyc);
                let v = self.bus_read(bus, a, &mut cyc);
                self.op_compare(self.y, v);
            }
            0xCC => {
                let a = self.addr_abs(bus, &mut cyc);
                let v = self.bus_read(bus, a, &mut cyc);
                self.op_compare(self.y, v);
            }

            // ---- BIT (including CMOS #imm Z-only $89, zp,X $34, abs,X $3C) ----
            0x89 => {
                // CMOS BIT #imm modifies ONLY the Z flag (N and V remain unchanged!).
                let v = self.fetch_pc(bus, &mut cyc);
                self.set_flag(flags::Z, (self.a & v) == 0);
            }
            0x24 => {
                let a = self.addr_zp(bus, &mut cyc);
                let v = self.bus_read(bus, a, &mut cyc);
                self.op_bit(v);
            }
            0x34 => {
                let a = self.addr_zp_indexed_cmos(bus, self.x, &mut cyc);
                let v = self.bus_read(bus, a, &mut cyc);
                self.op_bit(v);
            }
            0x2C => {
                let a = self.addr_abs(bus, &mut cyc);
                let v = self.bus_read(bus, a, &mut cyc);
                self.op_bit(v);
            }
            0x3C => {
                let a = self.addr_abs_indexed_read_cmos(bus, self.x, &mut cyc);
                let v = self.bus_read(bus, a, &mut cyc);
                self.op_bit(v);
            }

            // ---- TSB / TRB (Z-only; N and V unchanged; CMOS RMW dummy read) ----
            0x04 => {
                let a = self.addr_zp(bus, &mut cyc);
                self.op_rmw_cmos(bus, a, &mut cyc, |cpu, v| {
                    cpu.set_flag(flags::Z, (cpu.a & v) == 0);
                    v | cpu.a
                });
            }
            0x0C => {
                let a = self.addr_abs(bus, &mut cyc);
                self.op_rmw_cmos(bus, a, &mut cyc, |cpu, v| {
                    cpu.set_flag(flags::Z, (cpu.a & v) == 0);
                    v | cpu.a
                });
            }
            0x14 => {
                let a = self.addr_zp(bus, &mut cyc);
                self.op_rmw_cmos(bus, a, &mut cyc, |cpu, v| {
                    cpu.set_flag(flags::Z, (cpu.a & v) == 0);
                    v & !cpu.a
                });
            }
            0x1C => {
                let a = self.addr_abs(bus, &mut cyc);
                self.op_rmw_cmos(bus, a, &mut cyc, |cpu, v| {
                    cpu.set_flag(flags::Z, (cpu.a & v) == 0);
                    v & !cpu.a
                });
            }

            // ---- LDA (including CMOS (zp) $B2) ----
            0xA9 => {
                self.a = self.fetch_pc(bus, &mut cyc);
                self.set_nz(self.a);
            }
            0xA5 => {
                let a = self.addr_zp(bus, &mut cyc);
                self.a = self.bus_read(bus, a, &mut cyc);
                self.set_nz(self.a);
            }
            0xB5 => {
                let a = self.addr_zp_indexed_cmos(bus, self.x, &mut cyc);
                self.a = self.bus_read(bus, a, &mut cyc);
                self.set_nz(self.a);
            }
            0xAD => {
                let a = self.addr_abs(bus, &mut cyc);
                self.a = self.bus_read(bus, a, &mut cyc);
                self.set_nz(self.a);
            }
            0xBD => {
                let a = self.addr_abs_indexed_read_cmos(bus, self.x, &mut cyc);
                self.a = self.bus_read(bus, a, &mut cyc);
                self.set_nz(self.a);
            }
            0xB9 => {
                let a = self.addr_abs_indexed_read_cmos(bus, self.y, &mut cyc);
                self.a = self.bus_read(bus, a, &mut cyc);
                self.set_nz(self.a);
            }
            0xA1 => {
                let a = self.addr_ind_x_cmos(bus, &mut cyc);
                self.a = self.bus_read(bus, a, &mut cyc);
                self.set_nz(self.a);
            }
            0xB1 => {
                let a = self.addr_ind_y_read_cmos(bus, &mut cyc);
                self.a = self.bus_read(bus, a, &mut cyc);
                self.set_nz(self.a);
            }
            0xB2 => {
                let a = self.addr_zp_ind(bus, &mut cyc);
                self.a = self.bus_read(bus, a, &mut cyc);
                self.set_nz(self.a);
            }

            // ---- LDX ----
            0xA2 => {
                self.x = self.fetch_pc(bus, &mut cyc);
                self.set_nz(self.x);
            }
            0xA6 => {
                let a = self.addr_zp(bus, &mut cyc);
                self.x = self.bus_read(bus, a, &mut cyc);
                self.set_nz(self.x);
            }
            0xB6 => {
                let a = self.addr_zp_indexed_cmos(bus, self.y, &mut cyc);
                self.x = self.bus_read(bus, a, &mut cyc);
                self.set_nz(self.x);
            }
            0xAE => {
                let a = self.addr_abs(bus, &mut cyc);
                self.x = self.bus_read(bus, a, &mut cyc);
                self.set_nz(self.x);
            }
            0xBE => {
                let a = self.addr_abs_indexed_read_cmos(bus, self.y, &mut cyc);
                self.x = self.bus_read(bus, a, &mut cyc);
                self.set_nz(self.x);
            }

            // ---- LDY ----
            0xA0 => {
                self.y = self.fetch_pc(bus, &mut cyc);
                self.set_nz(self.y);
            }
            0xA4 => {
                let a = self.addr_zp(bus, &mut cyc);
                self.y = self.bus_read(bus, a, &mut cyc);
                self.set_nz(self.y);
            }
            0xB4 => {
                let a = self.addr_zp_indexed_cmos(bus, self.x, &mut cyc);
                self.y = self.bus_read(bus, a, &mut cyc);
                self.set_nz(self.y);
            }
            0xAC => {
                let a = self.addr_abs(bus, &mut cyc);
                self.y = self.bus_read(bus, a, &mut cyc);
                self.set_nz(self.y);
            }
            0xBC => {
                let a = self.addr_abs_indexed_read_cmos(bus, self.x, &mut cyc);
                self.y = self.bus_read(bus, a, &mut cyc);
                self.set_nz(self.y);
            }

            // ---- STA (including CMOS (zp) $92) ----
            0x85 => {
                let a = self.addr_zp(bus, &mut cyc);
                self.bus_write(bus, a, self.a, &mut cyc);
            }
            0x95 => {
                let a = self.addr_zp_indexed_cmos(bus, self.x, &mut cyc);
                self.bus_write(bus, a, self.a, &mut cyc);
            }
            0x8D => {
                let a = self.addr_abs(bus, &mut cyc);
                self.bus_write(bus, a, self.a, &mut cyc);
            }
            0x9D => {
                let a = self.addr_abs_indexed_write_cmos(bus, self.x, &mut cyc);
                self.bus_write(bus, a, self.a, &mut cyc);
            }
            0x99 => {
                let a = self.addr_abs_indexed_write_cmos(bus, self.y, &mut cyc);
                self.bus_write(bus, a, self.a, &mut cyc);
            }
            0x81 => {
                let a = self.addr_ind_x_cmos(bus, &mut cyc);
                self.bus_write(bus, a, self.a, &mut cyc);
            }
            0x91 => {
                let a = self.addr_ind_y_write_cmos(bus, &mut cyc);
                self.bus_write(bus, a, self.a, &mut cyc);
            }
            0x92 => {
                let a = self.addr_zp_ind(bus, &mut cyc);
                self.bus_write(bus, a, self.a, &mut cyc);
            }

            // ---- STX ----
            0x86 => {
                let a = self.addr_zp(bus, &mut cyc);
                self.bus_write(bus, a, self.x, &mut cyc);
            }
            0x96 => {
                let a = self.addr_zp_indexed_cmos(bus, self.y, &mut cyc);
                self.bus_write(bus, a, self.x, &mut cyc);
            }
            0x8E => {
                let a = self.addr_abs(bus, &mut cyc);
                self.bus_write(bus, a, self.x, &mut cyc);
            }

            // ---- STY ----
            0x84 => {
                let a = self.addr_zp(bus, &mut cyc);
                self.bus_write(bus, a, self.y, &mut cyc);
            }
            0x94 => {
                let a = self.addr_zp_indexed_cmos(bus, self.x, &mut cyc);
                self.bus_write(bus, a, self.y, &mut cyc);
            }
            0x8C => {
                let a = self.addr_abs(bus, &mut cyc);
                self.bus_write(bus, a, self.y, &mut cyc);
            }

            // ---- STZ (Store Zero, affects no flags) ----
            0x64 => {
                let a = self.addr_zp(bus, &mut cyc);
                self.bus_write(bus, a, 0, &mut cyc);
            }
            0x74 => {
                let a = self.addr_zp_indexed_cmos(bus, self.x, &mut cyc);
                self.bus_write(bus, a, 0, &mut cyc);
            }
            0x9C => {
                let a = self.addr_abs(bus, &mut cyc);
                self.bus_write(bus, a, 0, &mut cyc);
            }
            0x9E => {
                let a = self.addr_abs_indexed_write_cmos(bus, self.x, &mut cyc);
                self.bus_write(bus, a, 0, &mut cyc);
            }

            // ---- Transfers ----
            0xAA => {
                let _ = self.bus_read(bus, self.pc, &mut cyc);
                self.x = self.a;
                self.set_nz(self.x);
            }
            0xA8 => {
                let _ = self.bus_read(bus, self.pc, &mut cyc);
                self.y = self.a;
                self.set_nz(self.y);
            }
            0x8A => {
                let _ = self.bus_read(bus, self.pc, &mut cyc);
                self.a = self.x;
                self.set_nz(self.a);
            }
            0x98 => {
                let _ = self.bus_read(bus, self.pc, &mut cyc);
                self.a = self.y;
                self.set_nz(self.a);
            }
            0xBA => {
                let _ = self.bus_read(bus, self.pc, &mut cyc);
                self.x = self.sp;
                self.set_nz(self.x);
            }
            0x9A => {
                let _ = self.bus_read(bus, self.pc, &mut cyc);
                self.sp = self.x;
            }

            // ---- Stack (including CMOS PHX/PHY/PLX/PLY) ----
            0x48 => {
                let _ = self.bus_read(bus, self.pc, &mut cyc);
                self.push(bus, self.a, &mut cyc);
            }
            0x08 => {
                let _ = self.bus_read(bus, self.pc, &mut cyc);
                let val = self.p | flags::B | flags::U;
                self.push(bus, val, &mut cyc);
            }
            0xDA => {
                // PHX
                let _ = self.bus_read(bus, self.pc, &mut cyc);
                self.push(bus, self.x, &mut cyc);
            }
            0x5A => {
                // PHY
                let _ = self.bus_read(bus, self.pc, &mut cyc);
                self.push(bus, self.y, &mut cyc);
            }
            0x68 => {
                let _ = self.bus_read(bus, self.pc, &mut cyc);
                let _ = self.bus_read(bus, 0x0100 | u16::from(self.sp), &mut cyc);
                self.a = self.pull(bus, &mut cyc);
                self.set_nz(self.a);
            }
            0x28 => {
                let old_i = self.get_flag(flags::I);
                let _ = self.bus_read(bus, self.pc, &mut cyc);
                let _ = self.bus_read(bus, 0x0100 | u16::from(self.sp), &mut cyc);
                let val = self.pull(bus, &mut cyc);
                self.set_p(val);
                if !cyc.saw_irq_poll {
                    self.delayed_irq_i = Some(old_i);
                }
            }
            0xFA => {
                // PLX
                let _ = self.bus_read(bus, self.pc, &mut cyc);
                let _ = self.bus_read(bus, 0x0100 | u16::from(self.sp), &mut cyc);
                self.x = self.pull(bus, &mut cyc);
                self.set_nz(self.x);
            }
            0x7A => {
                // PLY
                let _ = self.bus_read(bus, self.pc, &mut cyc);
                let _ = self.bus_read(bus, 0x0100 | u16::from(self.sp), &mut cyc);
                self.y = self.pull(bus, &mut cyc);
                self.set_nz(self.y);
            }

            // ---- Shifts & Rotates (CMOS RMW dummy-read; abs,X 6c no-cross / 7c cross) ----
            0x0A => {
                let _ = self.bus_read(bus, self.pc, &mut cyc);
                self.a = self.op_asl_val(self.a);
            }
            0x06 => {
                let a = self.addr_zp(bus, &mut cyc);
                self.op_rmw_cmos(bus, a, &mut cyc, Self::op_asl_val);
            }
            0x16 => {
                let a = self.addr_zp_indexed_cmos(bus, self.x, &mut cyc);
                self.op_rmw_cmos(bus, a, &mut cyc, Self::op_asl_val);
            }
            0x0E => {
                let a = self.addr_abs(bus, &mut cyc);
                self.op_rmw_cmos(bus, a, &mut cyc, Self::op_asl_val);
            }
            0x1E => {
                let a = self.addr_abs_indexed_read_cmos(bus, self.x, &mut cyc);
                self.op_rmw_cmos(bus, a, &mut cyc, Self::op_asl_val);
            }

            0x4A => {
                let _ = self.bus_read(bus, self.pc, &mut cyc);
                self.a = self.op_lsr_val(self.a);
            }
            0x46 => {
                let a = self.addr_zp(bus, &mut cyc);
                self.op_rmw_cmos(bus, a, &mut cyc, Self::op_lsr_val);
            }
            0x56 => {
                let a = self.addr_zp_indexed_cmos(bus, self.x, &mut cyc);
                self.op_rmw_cmos(bus, a, &mut cyc, Self::op_lsr_val);
            }
            0x4E => {
                let a = self.addr_abs(bus, &mut cyc);
                self.op_rmw_cmos(bus, a, &mut cyc, Self::op_lsr_val);
            }
            0x5E => {
                let a = self.addr_abs_indexed_read_cmos(bus, self.x, &mut cyc);
                self.op_rmw_cmos(bus, a, &mut cyc, Self::op_lsr_val);
            }

            0x2A => {
                let _ = self.bus_read(bus, self.pc, &mut cyc);
                self.a = self.op_rol_val(self.a);
            }
            0x26 => {
                let a = self.addr_zp(bus, &mut cyc);
                self.op_rmw_cmos(bus, a, &mut cyc, Self::op_rol_val);
            }
            0x36 => {
                let a = self.addr_zp_indexed_cmos(bus, self.x, &mut cyc);
                self.op_rmw_cmos(bus, a, &mut cyc, Self::op_rol_val);
            }
            0x2E => {
                let a = self.addr_abs(bus, &mut cyc);
                self.op_rmw_cmos(bus, a, &mut cyc, Self::op_rol_val);
            }
            0x3E => {
                let a = self.addr_abs_indexed_read_cmos(bus, self.x, &mut cyc);
                self.op_rmw_cmos(bus, a, &mut cyc, Self::op_rol_val);
            }

            0x6A => {
                let _ = self.bus_read(bus, self.pc, &mut cyc);
                self.a = self.op_ror_val(self.a);
            }
            0x66 => {
                let a = self.addr_zp(bus, &mut cyc);
                self.op_rmw_cmos(bus, a, &mut cyc, Self::op_ror_val);
            }
            0x76 => {
                let a = self.addr_zp_indexed_cmos(bus, self.x, &mut cyc);
                self.op_rmw_cmos(bus, a, &mut cyc, Self::op_ror_val);
            }
            0x6E => {
                let a = self.addr_abs(bus, &mut cyc);
                self.op_rmw_cmos(bus, a, &mut cyc, Self::op_ror_val);
            }
            0x7E => {
                let a = self.addr_abs_indexed_read_cmos(bus, self.x, &mut cyc);
                self.op_rmw_cmos(bus, a, &mut cyc, Self::op_ror_val);
            }

            // ---- INC / DEC (including CMOS INC A $1A, DEC A $3A; abs,X stays 7 cycles) ----
            0x1A => {
                let _ = self.bus_read(bus, self.pc, &mut cyc);
                self.a = self.a.wrapping_add(1);
                self.set_nz(self.a);
            }
            0x3A => {
                let _ = self.bus_read(bus, self.pc, &mut cyc);
                self.a = self.a.wrapping_sub(1);
                self.set_nz(self.a);
            }
            0xE6 => {
                let a = self.addr_zp(bus, &mut cyc);
                self.op_rmw_cmos(bus, a, &mut cyc, |cpu, v| {
                    let r = v.wrapping_add(1);
                    cpu.set_nz(r);
                    r
                });
            }
            0xF6 => {
                let a = self.addr_zp_indexed_cmos(bus, self.x, &mut cyc);
                self.op_rmw_cmos(bus, a, &mut cyc, |cpu, v| {
                    let r = v.wrapping_add(1);
                    cpu.set_nz(r);
                    r
                });
            }
            0xEE => {
                let a = self.addr_abs(bus, &mut cyc);
                self.op_rmw_cmos(bus, a, &mut cyc, |cpu, v| {
                    let r = v.wrapping_add(1);
                    cpu.set_nz(r);
                    r
                });
            }
            0xFE => {
                let a = self.addr_abs_indexed_write_cmos(bus, self.x, &mut cyc);
                self.op_rmw_cmos(bus, a, &mut cyc, |cpu, v| {
                    let r = v.wrapping_add(1);
                    cpu.set_nz(r);
                    r
                });
            }
            0xC6 => {
                let a = self.addr_zp(bus, &mut cyc);
                self.op_rmw_cmos(bus, a, &mut cyc, |cpu, v| {
                    let r = v.wrapping_sub(1);
                    cpu.set_nz(r);
                    r
                });
            }
            0xD6 => {
                let a = self.addr_zp_indexed_cmos(bus, self.x, &mut cyc);
                self.op_rmw_cmos(bus, a, &mut cyc, |cpu, v| {
                    let r = v.wrapping_sub(1);
                    cpu.set_nz(r);
                    r
                });
            }
            0xCE => {
                let a = self.addr_abs(bus, &mut cyc);
                self.op_rmw_cmos(bus, a, &mut cyc, |cpu, v| {
                    let r = v.wrapping_sub(1);
                    cpu.set_nz(r);
                    r
                });
            }
            0xDE => {
                let a = self.addr_abs_indexed_write_cmos(bus, self.x, &mut cyc);
                self.op_rmw_cmos(bus, a, &mut cyc, |cpu, v| {
                    let r = v.wrapping_sub(1);
                    cpu.set_nz(r);
                    r
                });
            }
            0xE8 => {
                let _ = self.bus_read(bus, self.pc, &mut cyc);
                self.x = self.x.wrapping_add(1);
                self.set_nz(self.x);
            }
            0xCA => {
                let _ = self.bus_read(bus, self.pc, &mut cyc);
                self.x = self.x.wrapping_sub(1);
                self.set_nz(self.x);
            }
            0xC8 => {
                let _ = self.bus_read(bus, self.pc, &mut cyc);
                self.y = self.y.wrapping_add(1);
                self.set_nz(self.y);
            }
            0x88 => {
                let _ = self.bus_read(bus, self.pc, &mut cyc);
                self.y = self.y.wrapping_sub(1);
                self.set_nz(self.y);
            }

            // ---- Jumps & Subroutines (CMOS JMP ($xxFF) fixed 6c + JMP (abs,X) $7C 6c) ----
            0x4C => {
                self.pc = self.addr_abs(bus, &mut cyc);
            }
            0x6C => {
                // CMOS JMP (abs): 6 cycles, page-boundary bug fixed (ptr + 1 wraps 16-bit).
                let ptr = self.addr_abs(bus, &mut cyc);
                let _ = self.bus_read(bus, self.pc.wrapping_sub(1), &mut cyc);
                let lo = self.bus_read(bus, ptr, &mut cyc);
                let hi = self.bus_read(bus, ptr.wrapping_add(1), &mut cyc);
                self.pc = u16::from_le_bytes([lo, hi]);
            }
            0x7C => {
                // CMOS JMP (abs,X): 6 cycles, no page-boundary bug.
                let base = self.addr_abs(bus, &mut cyc);
                let _ = self.bus_read(bus, self.pc.wrapping_sub(1), &mut cyc);
                let ptr = base.wrapping_add(u16::from(self.x));
                let lo = self.bus_read(bus, ptr, &mut cyc);
                let hi = self.bus_read(bus, ptr.wrapping_add(1), &mut cyc);
                self.pc = u16::from_le_bytes([lo, hi]);
            }
            0x20 => {
                let lo = self.fetch_pc(bus, &mut cyc);
                let _ = self.bus_read(bus, 0x0100 | u16::from(self.sp), &mut cyc);
                let [pcl, pch] = self.pc.to_le_bytes();
                self.push(bus, pch, &mut cyc);
                self.push(bus, pcl, &mut cyc);
                let hi = self.bus_read(bus, self.pc, &mut cyc);
                self.pc = u16::from_le_bytes([lo, hi]);
            }
            0x60 => {
                let _ = self.bus_read(bus, self.pc, &mut cyc);
                let _ = self.bus_read(bus, 0x0100 | u16::from(self.sp), &mut cyc);
                let lo = self.pull(bus, &mut cyc);
                let hi = self.pull(bus, &mut cyc);
                self.pc = u16::from_le_bytes([lo, hi]);
                let _ = self.bus_read(bus, self.pc, &mut cyc);
                self.pc = self.pc.wrapping_add(1);
            }
            0x40 => {
                let _ = self.bus_read(bus, self.pc, &mut cyc);
                let _ = self.bus_read(bus, 0x0100 | u16::from(self.sp), &mut cyc);
                let p_val = self.pull(bus, &mut cyc);
                self.set_p(p_val);
                let lo = self.pull(bus, &mut cyc);
                let hi = self.pull(bus, &mut cyc);
                self.pc = u16::from_le_bytes([lo, hi]);
            }

            // ---- Branches (including CMOS BRA $80) ----
            0x80 => self.op_branch_cmos(bus, true, &mut cyc),
            0x10 => self.op_branch_cmos(bus, !self.get_flag(flags::N), &mut cyc),
            0x30 => self.op_branch_cmos(bus, self.get_flag(flags::N), &mut cyc),
            0x50 => self.op_branch_cmos(bus, !self.get_flag(flags::V), &mut cyc),
            0x70 => self.op_branch_cmos(bus, self.get_flag(flags::V), &mut cyc),
            0x90 => self.op_branch_cmos(bus, !self.get_flag(flags::C), &mut cyc),
            0xB0 => self.op_branch_cmos(bus, self.get_flag(flags::C), &mut cyc),
            0xD0 => self.op_branch_cmos(bus, !self.get_flag(flags::Z), &mut cyc),
            0xF0 => self.op_branch_cmos(bus, self.get_flag(flags::Z), &mut cyc),

            // ---- Flag Instructions ----
            0x18 => {
                let _ = self.bus_read(bus, self.pc, &mut cyc);
                self.set_flag(flags::C, false);
            }
            0x38 => {
                let _ = self.bus_read(bus, self.pc, &mut cyc);
                self.set_flag(flags::C, true);
            }
            0x58 => {
                let old_i = self.get_flag(flags::I);
                let _ = self.bus_read(bus, self.pc, &mut cyc);
                self.set_flag(flags::I, false);
                if !cyc.saw_irq_poll {
                    self.delayed_irq_i = Some(old_i);
                }
            }
            0x78 => {
                let old_i = self.get_flag(flags::I);
                let _ = self.bus_read(bus, self.pc, &mut cyc);
                self.set_flag(flags::I, true);
                if !cyc.saw_irq_poll {
                    self.delayed_irq_i = Some(old_i);
                }
            }
            0xB8 => {
                let _ = self.bus_read(bus, self.pc, &mut cyc);
                self.set_flag(flags::V, false);
            }
            0xD8 => {
                let _ = self.bus_read(bus, self.pc, &mut cyc);
                self.set_flag(flags::D, false);
            }
            0xF8 => {
                let _ = self.bus_read(bus, self.pc, &mut cyc);
                self.set_flag(flags::D, true);
            }

            // ---- Rockwell / WDC Zero-Page Bit Operations ----
            // On GTE/CMD 65SC02 (`Gte65SC02`, Atari Lynx Mikey), all 32 opcodes + WAI/STP are
            // 1-byte, 1-cycle CMOS NOPs (fetch_pc already consumed 1 cycle).
            // RMB0..RMB7 ($07, $17, $27, $37, $47, $57, $67, $77): 2B, 5c, no flags
            0x07 | 0x17 | 0x27 | 0x37 | 0x47 | 0x57 | 0x67 | 0x77 => {
                if self.variant.has_rockwell_wdc_extensions() {
                    let bit = 1u8 << ((opcode >> 4) & 7);
                    let a = self.addr_zp(bus, &mut cyc);
                    self.op_rmw_cmos(bus, a, &mut cyc, |_, v| v & !bit);
                }
            }
            // SMB0..SMB7 ($87, $97, $A7, $B7, $C7, $D7, $E7, $F7): 2B, 5c, no flags
            0x87 | 0x97 | 0xA7 | 0xB7 | 0xC7 | 0xD7 | 0xE7 | 0xF7 => {
                if self.variant.has_rockwell_wdc_extensions() {
                    let bit = 1u8 << ((opcode >> 4) & 7);
                    let a = self.addr_zp(bus, &mut cyc);
                    self.op_rmw_cmos(bus, a, &mut cyc, |_, v| v | bit);
                }
            }
            // BBR0..BBR7 ($0F, $1F, $2F, $3F, $4F, $5F, $6F, $7F): 3B, 5c (6c taken, 7c cross)
            0x0F | 0x1F | 0x2F | 0x3F | 0x4F | 0x5F | 0x6F | 0x7F => {
                if self.variant.has_rockwell_wdc_extensions() {
                    let bit = 1u8 << ((opcode >> 4) & 7);
                    let a = self.addr_zp(bus, &mut cyc);
                    let v = self.bus_read(bus, a, &mut cyc);
                    let _ = self.bus_read(bus, a, &mut cyc);
                    self.op_branch_cmos(bus, (v & bit) == 0, &mut cyc);
                }
            }
            // BBS0..BBS7 ($8F, $9F, $AF, $BF, $CF, $DF, $EF, $FF): 3B, 5c (6c taken, 7c cross)
            0x8F | 0x9F | 0xAF | 0xBF | 0xCF | 0xDF | 0xEF | 0xFF => {
                if self.variant.has_rockwell_wdc_extensions() {
                    let bit = 1u8 << ((opcode >> 4) & 7);
                    let a = self.addr_zp(bus, &mut cyc);
                    let v = self.bus_read(bus, a, &mut cyc);
                    let _ = self.bus_read(bus, a, &mut cyc);
                    self.op_branch_cmos(bus, (v & bit) != 0, &mut cyc);
                }
            }

            // ---- WDC Wait / Stop ($CB WAI, $DB STP) ----
            0xCB => {
                if self.variant.has_rockwell_wdc_extensions() {
                    // WAI: 3 cycles; sleeps until IRQ, NMI, or RESET.
                    let _ = self.bus_read(bus, self.pc, &mut cyc);
                    let _ = self.bus_read(bus, self.pc, &mut cyc);
                    if !(self.interrupts_enabled && (self.nmi_pending || self.irq_line)) {
                        self.waiting = true;
                    }
                    // On immediate cycle-3 wakeup, latch cycle-3 interrupt state directly so
                    // IRQ/NMI services immediately before the following opcode.
                    use_curr_interrupt_poll = true;
                }
            }
            0xDB => {
                if self.variant.has_rockwell_wdc_extensions() {
                    // STP: 3 cycles; halts until hardware RESET.
                    let _ = self.bus_read(bus, self.pc, &mut cyc);
                    let _ = self.bus_read(bus, self.pc, &mut cyc);
                    self.stopped = true;
                }
            }

            // ---- Official NOP ($EA): 1 byte, 2 cycles ----
            0xEA => {
                let _ = self.bus_read(bus, self.pc, &mut cyc);
            }

            // ---- Defined CMOS NOPs (exact byte lengths & cycle counts) ----
            // 1-byte, 1-cycle NOPs (all 16 x3 + 14 xB excluding WAI/STP): fetch_pc already took 1c.
            0x03 | 0x13 | 0x23 | 0x33 | 0x43 | 0x53 | 0x63 | 0x73 | 0x83 | 0x93 | 0xA3 | 0xB3
            | 0xC3 | 0xD3 | 0xE3 | 0xF3 | 0x0B | 0x1B | 0x2B | 0x3B | 0x4B | 0x5B | 0x6B | 0x7B
            | 0x8B | 0x9B | 0xAB | 0xBB | 0xEB | 0xFB => {}

            // 2-byte, 2-cycle NOPs
            0x02 | 0x22 | 0x42 | 0x62 | 0x82 | 0xC2 | 0xE2 => {
                let _ = self.fetch_pc(bus, &mut cyc);
            }

            // 2-byte, 3-cycle NOP ($44)
            0x44 => {
                let a = self.addr_zp(bus, &mut cyc);
                let _ = self.bus_read(bus, a, &mut cyc);
            }

            // 2-byte, 4-cycle NOPs ($54, $D4, $F4)
            0x54 | 0xD4 | 0xF4 => {
                let a = self.addr_zp_indexed_cmos(bus, self.x, &mut cyc);
                let _ = self.bus_read(bus, a, &mut cyc);
            }

            // 3-byte, 4-cycle NOPs ($DC, $FC)
            0xDC | 0xFC => {
                let a = self.addr_abs(bus, &mut cyc);
                let _ = self.bus_read(bus, a, &mut cyc);
            }

            // 3-byte, 8-cycle NOP ($5C)
            0x5C => {
                let _ = self.fetch_pc(bus, &mut cyc);
                let _ = self.fetch_pc(bus, &mut cyc);
                for _ in 0..5 {
                    let _ = self.bus_read(bus, 0xFFFF, &mut cyc);
                }
            }
        }

        if suppress_interrupt_poll {
            self.irq_pending_next = false;
            self.nmi_pending_next = false;
            self.delayed_irq_i = None;
        } else {
            if cyc.saw_irq_poll {
                self.irq_pending_next = if cyc.cycles <= 1 || use_curr_interrupt_poll {
                    cyc.curr_irq_take
                } else {
                    cyc.prev_irq_take
                };
                self.delayed_irq_i = None;
            }
            if cyc.saw_nmi_poll {
                self.nmi_pending_next = if cyc.cycles <= 1 || use_curr_interrupt_poll {
                    cyc.curr_nmi_take
                } else {
                    cyc.prev_nmi_take
                };
            }
        }

        self.cycles = self.cycles.wrapping_add(u64::from(cyc.cycles));
        cyc.cycles
    }
}
