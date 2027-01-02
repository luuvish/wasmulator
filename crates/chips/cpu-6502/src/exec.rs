// SPDX-License-Identifier: MIT
//! Clean-room MOS 6502 / Ricoh 2A03 instruction execution engine.
//!
//! Every bus read and write (including page-cross dummy reads and RMW dummy writes)
//! matches NMOS 6502 hardware cycle ordering so both instruction-level cycle counts
//! and cycle-by-cycle bus verification (`SingleStepTests/65x02`) are exact.

use crate::{flags, vectors, Bus6502, Cpu6502, Cpu6502Variant};

/// Magic constant for undocumented `ANE` (`$8B`) and `LXA` (`$AB`) on NMOS 6502.
const MOS_6502_UNSTABLE_MAGIC: u8 = 0xEE;
/// Magic constant for undocumented `ANE` (`$8B`) and `LXA`/`ATX` (`$AB`) on Ricoh 2A03.
const RICOH_2A03_UNSTABLE_MAGIC: u8 = 0xFF;

/// Per-instruction cycle counter and 2-stage penultimate-cycle interrupt polling shift register.
#[derive(Copy, Clone, Default)]
pub(crate) struct StepCtx {
    pub(crate) cycles: u32,
    pub(crate) prev_irq_take: bool,
    pub(crate) curr_irq_take: bool,
    pub(crate) prev_nmi_take: bool,
    pub(crate) curr_nmi_take: bool,
    pub(crate) saw_irq_poll: bool,
    pub(crate) saw_nmi_poll: bool,
}

impl Cpu6502 {
    #[inline]
    const fn unstable_magic(&self) -> u8 {
        if self.decimal_mode {
            MOS_6502_UNSTABLE_MAGIC
        } else {
            RICOH_2A03_UNSTABLE_MAGIC
        }
    }

    #[inline(always)]
    pub(crate) fn sample_bus_interrupts<B: Bus6502>(
        &mut self,
        bus: &B,
        ctx: &mut StepCtx,
        skip_shift: bool,
    ) {
        if !self.interrupts_enabled {
            return;
        }
        if !skip_shift {
            ctx.prev_irq_take = ctx.curr_irq_take;
            ctx.prev_nmi_take = ctx.curr_nmi_take;
        }
        if let Some(nmi) = bus.poll_nmi_line() {
            ctx.saw_nmi_poll = true;
            if nmi && !self.nmi_line {
                self.nmi_pending = true;
            }
            self.nmi_line = nmi;
            if !skip_shift {
                ctx.curr_nmi_take = self.nmi_pending;
            }
        }
        if let Some(irq) = bus.poll_irq_line() {
            ctx.saw_irq_poll = true;
            self.irq_line = irq;
            if !skip_shift {
                ctx.curr_irq_take = irq && !self.get_flag(flags::I);
            }
        }
    }

    #[inline]
    fn bus_read_inner<B: Bus6502>(
        &mut self,
        bus: &mut B,
        addr: u16,
        cyc: &mut StepCtx,
        skip_shift: bool,
    ) -> u8 {
        let masked = addr & self.address_mask;
        loop {
            bus.on_cycle();
            cyc.cycles = cyc.cycles.saturating_add(1);
            if matches!(
                self.variant,
                Cpu6502Variant::Sally6502C | Cpu6502Variant::Wdc65SC02
            ) && bus.halt_low()
            {
                bus.on_halt_cycle();
                self.sample_bus_interrupts(bus, cyc, skip_shift);
                continue;
            }
            if !bus.rdy_low() {
                let val = bus.read(masked);
                self.sample_bus_interrupts(bus, cyc, skip_shift);
                return val;
            }
            // MOS 6510 BA=0, AEC=1 stun cycles: CPU is stalled on read but still drives
            // the address bus, performing a live read of `masked` before AEC tri-states it.
            if !bus.aec_low() {
                let _ = bus.read(masked);
            }
            self.sample_bus_interrupts(bus, cyc, skip_shift);
        }
    }

    #[inline]
    pub(crate) fn bus_read<B: Bus6502>(&mut self, bus: &mut B, addr: u16, cyc: &mut StepCtx) -> u8 {
        self.bus_read_inner(bus, addr, cyc, false)
    }

    #[inline]
    pub(crate) fn bus_write<B: Bus6502>(
        &mut self,
        bus: &mut B,
        addr: u16,
        val: u8,
        cyc: &mut StepCtx,
    ) {
        let masked = addr & self.address_mask;
        if self.variant == Cpu6502Variant::Wdc65SC02 {
            loop {
                bus.on_cycle();
                cyc.cycles = cyc.cycles.saturating_add(1);
                if bus.halt_low() {
                    bus.on_halt_cycle();
                    self.sample_bus_interrupts(bus, cyc, false);
                    continue;
                }
                if bus.rdy_low() {
                    self.sample_bus_interrupts(bus, cyc, false);
                    continue;
                }
                bus.write(masked, val);
                self.sample_bus_interrupts(bus, cyc, false);
                return;
            }
        }
        bus.on_cycle();
        cyc.cycles = cyc.cycles.saturating_add(1);
        bus.write(masked, val);
        self.sample_bus_interrupts(bus, cyc, false);
    }

    #[inline]
    pub(crate) fn fetch_pc<B: Bus6502>(&mut self, bus: &mut B, cyc: &mut StepCtx) -> u8 {
        let val = self.bus_read(bus, self.pc, cyc);
        self.pc = self.pc.wrapping_add(1);
        val
    }

    #[inline]
    pub(crate) fn push<B: Bus6502>(&mut self, bus: &mut B, val: u8, cyc: &mut StepCtx) {
        let addr = 0x0100 | u16::from(self.sp);
        self.sp = self.sp.wrapping_sub(1);
        self.bus_write(bus, addr, val, cyc);
    }

    #[inline]
    pub(crate) fn pull<B: Bus6502>(&mut self, bus: &mut B, cyc: &mut StepCtx) -> u8 {
        self.sp = self.sp.wrapping_add(1);
        let addr = 0x0100 | u16::from(self.sp);
        self.bus_read(bus, addr, cyc)
    }

    #[inline]
    pub(crate) fn set_nz(&mut self, val: u8) {
        self.set_flag(flags::Z, val == 0);
        self.set_flag(flags::N, (val & 0x80) != 0);
    }

    // ---- Addressing-mode helpers (exact bus access sequences) ----

    #[inline]
    pub(crate) fn addr_zp<B: Bus6502>(&mut self, bus: &mut B, cyc: &mut StepCtx) -> u16 {
        u16::from(self.fetch_pc(bus, cyc))
    }

    #[inline]
    pub(crate) fn addr_zp_indexed<B: Bus6502>(
        &mut self,
        bus: &mut B,
        idx: u8,
        cyc: &mut StepCtx,
    ) -> u16 {
        let base = self.fetch_pc(bus, cyc);
        let _ = self.bus_read(bus, u16::from(base), cyc);
        u16::from(base.wrapping_add(idx))
    }

    #[inline]
    pub(crate) fn addr_abs<B: Bus6502>(&mut self, bus: &mut B, cyc: &mut StepCtx) -> u16 {
        let lo = self.fetch_pc(bus, cyc);
        let hi = self.fetch_pc(bus, cyc);
        u16::from_le_bytes([lo, hi])
    }

    /// Absolute indexed addressing for READ instructions (+1 cycle dummy read only on page cross).
    #[inline]
    pub(crate) fn addr_abs_indexed_read<B: Bus6502>(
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
            let _ = self.bus_read(bus, partial, cyc);
        }
        addr
    }

    /// Absolute indexed addressing for WRITE / RMW instructions (unconditional dummy read).
    /// Returns `(effective_addr, base_hi_byte, page_crossed)`.
    #[inline]
    pub(crate) fn addr_abs_indexed_write<B: Bus6502>(
        &mut self,
        bus: &mut B,
        idx: u8,
        cyc: &mut StepCtx,
    ) -> (u16, u8, bool) {
        let lo = self.fetch_pc(bus, cyc);
        let hi = self.fetch_pc(bus, cyc);
        let base = u16::from_le_bytes([lo, hi]);
        let addr = base.wrapping_add(u16::from(idx));
        let partial = (base & 0xFF00) | (addr & 0x00FF);
        let _ = self.bus_read(bus, partial, cyc);
        (addr, hi, partial != addr)
    }

    #[inline]
    pub(crate) fn addr_ind_x<B: Bus6502>(&mut self, bus: &mut B, cyc: &mut StepCtx) -> u16 {
        let zp = self.fetch_pc(bus, cyc);
        let _ = self.bus_read(bus, u16::from(zp), cyc);
        let ptr = zp.wrapping_add(self.x);
        let lo = self.bus_read(bus, u16::from(ptr), cyc);
        let hi = self.bus_read(bus, u16::from(ptr.wrapping_add(1)), cyc);
        u16::from_le_bytes([lo, hi])
    }

    /// Indirect indexed `(zp),Y` for READ instructions (+1 cycle dummy read only on page cross).
    #[inline]
    pub(crate) fn addr_ind_y_read<B: Bus6502>(&mut self, bus: &mut B, cyc: &mut StepCtx) -> u16 {
        let zp = self.fetch_pc(bus, cyc);
        let lo = self.bus_read(bus, u16::from(zp), cyc);
        let hi = self.bus_read(bus, u16::from(zp.wrapping_add(1)), cyc);
        let base = u16::from_le_bytes([lo, hi]);
        let addr = base.wrapping_add(u16::from(self.y));
        let partial = (base & 0xFF00) | (addr & 0x00FF);
        if partial != addr {
            let _ = self.bus_read(bus, partial, cyc);
        }
        addr
    }

    /// Indirect indexed `(zp),Y` for WRITE / RMW instructions (unconditional dummy read).
    /// Returns `(effective_addr, base_hi_byte, page_crossed)`.
    #[inline]
    pub(crate) fn addr_ind_y_write<B: Bus6502>(
        &mut self,
        bus: &mut B,
        cyc: &mut StepCtx,
    ) -> (u16, u8, bool) {
        let zp = self.fetch_pc(bus, cyc);
        let lo = self.bus_read(bus, u16::from(zp), cyc);
        let hi = self.bus_read(bus, u16::from(zp.wrapping_add(1)), cyc);
        let base = u16::from_le_bytes([lo, hi]);
        let addr = base.wrapping_add(u16::from(self.y));
        let partial = (base & 0xFF00) | (addr & 0x00FF);
        let _ = self.bus_read(bus, partial, cyc);
        (addr, hi, partial != addr)
    }

    // ---- ALU operations ----

    #[inline]
    fn op_adc(&mut self, val: u8) {
        let carry_in = u8::from(self.get_flag(flags::C));
        if self.decimal_mode && self.get_flag(flags::D) {
            let bin_sum = u16::from(self.a) + u16::from(val) + u16::from(carry_in);
            self.set_flag(flags::Z, (bin_sum as u8) == 0);

            let mut lo = (self.a & 0x0F) + (val & 0x0F) + carry_in;
            if lo >= 0x0A {
                lo = ((lo + 0x06) & 0x0F) + 0x10;
            }
            let mut hi = u16::from(self.a & 0xF0) + u16::from(val & 0xF0) + u16::from(lo);
            self.set_flag(flags::N, (hi & 0x80) != 0);
            self.set_flag(
                flags::V,
                (!(u16::from(self.a) ^ u16::from(val)) & (u16::from(self.a) ^ hi) & 0x80) != 0,
            );
            if hi >= 0xA0 {
                hi += 0x60;
            }
            self.set_flag(flags::C, hi >= 0x100);
            self.a = (hi & 0xFF) as u8;
        } else {
            let sum = u16::from(self.a) + u16::from(val) + u16::from(carry_in);
            let res = sum as u8;
            self.set_flag(flags::C, sum > 0xFF);
            self.set_flag(flags::V, (!(self.a ^ val) & (self.a ^ res) & 0x80) != 0);
            self.a = res;
            self.set_nz(res);
        }
    }

    #[inline]
    fn op_sbc(&mut self, val: u8) {
        let carry_in = u8::from(self.get_flag(flags::C));
        let bin_diff = u16::from(self.a) + u16::from(!val) + u16::from(carry_in);
        let bin_res = bin_diff as u8;
        self.set_flag(flags::C, bin_diff > 0xFF);
        self.set_flag(flags::V, ((self.a ^ val) & (self.a ^ bin_res) & 0x80) != 0);
        self.set_nz(bin_res);

        if self.decimal_mode && self.get_flag(flags::D) {
            let borrow = 1i16 - i16::from(carry_in);
            let mut al = i16::from(self.a & 0x0F) - i16::from(val & 0x0F) - borrow;
            if al < 0 {
                al = ((al - 6) & 0x0F) - 0x10;
            }
            let mut ah = i16::from(self.a & 0xF0) - i16::from(val & 0xF0) + al;
            if ah < 0 {
                ah -= 0x60;
            }
            self.a = (ah & 0xFF) as u8;
        } else {
            self.a = bin_res;
        }
    }

    #[inline]
    pub(crate) fn op_compare(&mut self, reg: u8, val: u8) {
        let diff = reg.wrapping_sub(val);
        self.set_flag(flags::C, reg >= val);
        self.set_nz(diff);
    }

    #[inline]
    pub(crate) fn op_bit(&mut self, val: u8) {
        self.set_flag(flags::Z, (self.a & val) == 0);
        self.set_flag(flags::V, (val & 0x40) != 0);
        self.set_flag(flags::N, (val & 0x80) != 0);
    }

    #[inline]
    pub(crate) fn op_asl_val(&mut self, val: u8) -> u8 {
        self.set_flag(flags::C, (val & 0x80) != 0);
        let res = val << 1;
        self.set_nz(res);
        res
    }

    #[inline]
    pub(crate) fn op_lsr_val(&mut self, val: u8) -> u8 {
        self.set_flag(flags::C, (val & 0x01) != 0);
        let res = val >> 1;
        self.set_nz(res);
        res
    }

    #[inline]
    pub(crate) fn op_rol_val(&mut self, val: u8) -> u8 {
        let old_c = u8::from(self.get_flag(flags::C));
        self.set_flag(flags::C, (val & 0x80) != 0);
        let res = (val << 1) | old_c;
        self.set_nz(res);
        res
    }

    #[inline]
    pub(crate) fn op_ror_val(&mut self, val: u8) -> u8 {
        let old_c = if self.get_flag(flags::C) { 0x80 } else { 0 };
        self.set_flag(flags::C, (val & 0x01) != 0);
        let res = (val >> 1) | old_c;
        self.set_nz(res);
        res
    }

    #[inline]
    pub(crate) fn op_branch<B: Bus6502>(&mut self, bus: &mut B, cond: bool, cyc: &mut StepCtx) {
        let offset = self.fetch_pc(bus, cyc) as i8;
        if cond {
            let target = self.pc.wrapping_add(i16::from(offset) as u16);
            let partial = (self.pc & 0xFF00) | (target & 0x00FF);
            let page_crossed = partial != target;
            // Real NMOS 6502 skips interrupt polling on cycle 3 of a same-page taken branch,
            // preserving the cycle-2 (pin state at cycle 1) poll result.
            let _ = self.bus_read_inner(bus, self.pc, cyc, !page_crossed);
            if page_crossed {
                let _ = self.bus_read(bus, partial, cyc);
            }
            self.pc = target;
        }
    }

    #[inline]
    fn op_rmw<B: Bus6502, F>(&mut self, bus: &mut B, addr: u16, cyc: &mut StepCtx, f: F)
    where
        F: FnOnce(&mut Self, u8) -> u8,
    {
        let val = self.bus_read(bus, addr, cyc);
        self.bus_write(bus, addr, val, cyc);
        let new_val = f(self, val);
        self.bus_write(bus, addr, new_val, cyc);
    }

    #[inline]
    fn op_unstable_store<B: Bus6502>(
        &mut self,
        bus: &mut B,
        addr: u16,
        hi: u8,
        crossed: bool,
        mask_reg: u8,
        cyc: &mut StepCtx,
    ) {
        let val = mask_reg & hi.wrapping_add(1);
        let target = if crossed {
            (u16::from(val) << 8) | (addr & 0x00FF)
        } else {
            addr
        };
        self.bus_write(bus, target, val, cyc);
    }

    #[inline]
    pub(crate) fn service_hardware_interrupt<B: Bus6502>(
        &mut self,
        bus: &mut B,
        is_nmi: bool,
    ) -> u32 {
        self.nmi_pending_next = false;
        self.irq_pending_next = false;
        self.delayed_irq_i = None;
        let mut cyc = StepCtx::default();
        // T0, T1: two dummy reads at PC (PC not incremented)
        let _ = self.bus_read(bus, self.pc, &mut cyc);
        let _ = self.bus_read(bus, self.pc, &mut cyc);
        // T2, T3: push PCH, PCL
        let [pcl, pch] = self.pc.to_le_bytes();
        self.push(bus, pch, &mut cyc);
        self.push(bus, pcl, &mut cyc);
        // Sample NMI hijack BEFORE T4 (real NMOS 6502 hijack window ends after T3 / cycle 4;
        // an NMI edge arriving on T4..T6 stays latched and fires after the handler's first opcode).
        let poll_nmi_active = bus.poll_nmi_line().is_some();
        let mut hijack_nmi = if is_nmi || (self.interrupts_enabled && self.nmi_pending) {
            self.nmi_pending = false;
            true
        } else {
            false
        };
        // T4: push P with U=1, B=0 (preserves original D flag before CMOS clear)
        let pushed_p = (self.p | flags::U) & !flags::B;
        self.push(bus, pushed_p, &mut cyc);
        // Legacy buses without `poll_nmi_line()` (e.g. `sys-nes` with 1-cycle-delayed
        // `prev_nmi_pending`) supply T3 hijack via `take_nmi_hijack()` after T4.
        if self.interrupts_enabled && !poll_nmi_active && !hijack_nmi && bus.take_nmi_hijack() {
            hijack_nmi = true;
        }
        let vector = if hijack_nmi {
            vectors::NMI
        } else {
            vectors::IRQ
        };
        self.set_flag(flags::I, true);
        if self.variant.is_cmos() {
            self.set_flag(flags::D, false);
        }
        // T5, T6: fetch interrupt vector (real 6502 does not poll interrupts for handler T0 here).
        let lo = self.bus_read(bus, vector, &mut cyc);
        let hi = self.bus_read(bus, vector.wrapping_add(1), &mut cyc);
        self.pc = u16::from_le_bytes([lo, hi]);
        self.cycles = self.cycles.wrapping_add(u64::from(cyc.cycles));
        cyc.cycles
    }

    pub(crate) fn step_internal<B: Bus6502>(&mut self, bus: &mut B) -> u32 {
        if self.variant == Cpu6502Variant::Wdc65SC02 {
            return self.step_65sc02(bus);
        }

        if self.jammed {
            bus.on_cycle();
            bus.on_cycle();
            self.cycles = self.cycles.wrapping_add(2);
            return 2;
        }

        // Check latched interrupts when external interrupt pins are bonded (disabled on MOS 6507):
        // - Cycle-polled buses (`poll_irq_line`/`poll_nmi_line` returning `Some`) use the exact
        //   penultimate-cycle decision latched at the end of the previous instruction.
        // - Legacy buses (`None`) preserve backwards-compatible `set_irq_line`/`set_nmi_line` +
        //   `delayed_irq_i` behavior.
        let poll_nmi_active = bus.poll_nmi_line().is_some();
        let poll_irq_active = bus.poll_irq_line().is_some();
        if self.interrupts_enabled {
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
        let opcode = self.fetch_pc(bus, &mut cyc);

        match opcode {
            // ---- BRK ($00) ----
            0x00 => {
                let _ = self.fetch_pc(bus, &mut cyc);
                let [pcl, pch] = self.pc.to_le_bytes();
                self.push(bus, pch, &mut cyc);
                self.push(bus, pcl, &mut cyc);
                // Sample NMI hijack BEFORE T4 (T0..T3 window on real NMOS 6502/6510; ignored on 6507).
                let mut hijack_nmi = if self.interrupts_enabled && self.nmi_pending {
                    self.nmi_pending = false;
                    true
                } else {
                    false
                };
                let pushed_p = self.p | flags::B | flags::U;
                self.push(bus, pushed_p, &mut cyc);
                if self.interrupts_enabled
                    && !poll_nmi_active
                    && !hijack_nmi
                    && bus.take_nmi_hijack()
                {
                    hijack_nmi = true;
                }
                let vector = if hijack_nmi {
                    vectors::NMI
                } else {
                    vectors::IRQ
                };
                self.set_flag(flags::I, true);
                let lo = self.bus_read(bus, vector, &mut cyc);
                let hi = self.bus_read(bus, vector.wrapping_add(1), &mut cyc);
                self.pc = u16::from_le_bytes([lo, hi]);
                suppress_interrupt_poll = true;
            }

            // ---- ORA ----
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
                let a = self.addr_zp_indexed(bus, self.x, &mut cyc);
                self.a |= self.bus_read(bus, a, &mut cyc);
                self.set_nz(self.a);
            }
            0x0D => {
                let a = self.addr_abs(bus, &mut cyc);
                self.a |= self.bus_read(bus, a, &mut cyc);
                self.set_nz(self.a);
            }
            0x1D => {
                let a = self.addr_abs_indexed_read(bus, self.x, &mut cyc);
                self.a |= self.bus_read(bus, a, &mut cyc);
                self.set_nz(self.a);
            }
            0x19 => {
                let a = self.addr_abs_indexed_read(bus, self.y, &mut cyc);
                self.a |= self.bus_read(bus, a, &mut cyc);
                self.set_nz(self.a);
            }
            0x01 => {
                let a = self.addr_ind_x(bus, &mut cyc);
                self.a |= self.bus_read(bus, a, &mut cyc);
                self.set_nz(self.a);
            }
            0x11 => {
                let a = self.addr_ind_y_read(bus, &mut cyc);
                self.a |= self.bus_read(bus, a, &mut cyc);
                self.set_nz(self.a);
            }

            // ---- AND ----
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
                let a = self.addr_zp_indexed(bus, self.x, &mut cyc);
                self.a &= self.bus_read(bus, a, &mut cyc);
                self.set_nz(self.a);
            }
            0x2D => {
                let a = self.addr_abs(bus, &mut cyc);
                self.a &= self.bus_read(bus, a, &mut cyc);
                self.set_nz(self.a);
            }
            0x3D => {
                let a = self.addr_abs_indexed_read(bus, self.x, &mut cyc);
                self.a &= self.bus_read(bus, a, &mut cyc);
                self.set_nz(self.a);
            }
            0x39 => {
                let a = self.addr_abs_indexed_read(bus, self.y, &mut cyc);
                self.a &= self.bus_read(bus, a, &mut cyc);
                self.set_nz(self.a);
            }
            0x21 => {
                let a = self.addr_ind_x(bus, &mut cyc);
                self.a &= self.bus_read(bus, a, &mut cyc);
                self.set_nz(self.a);
            }
            0x31 => {
                let a = self.addr_ind_y_read(bus, &mut cyc);
                self.a &= self.bus_read(bus, a, &mut cyc);
                self.set_nz(self.a);
            }

            // ---- EOR ----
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
                let a = self.addr_zp_indexed(bus, self.x, &mut cyc);
                self.a ^= self.bus_read(bus, a, &mut cyc);
                self.set_nz(self.a);
            }
            0x4D => {
                let a = self.addr_abs(bus, &mut cyc);
                self.a ^= self.bus_read(bus, a, &mut cyc);
                self.set_nz(self.a);
            }
            0x5D => {
                let a = self.addr_abs_indexed_read(bus, self.x, &mut cyc);
                self.a ^= self.bus_read(bus, a, &mut cyc);
                self.set_nz(self.a);
            }
            0x59 => {
                let a = self.addr_abs_indexed_read(bus, self.y, &mut cyc);
                self.a ^= self.bus_read(bus, a, &mut cyc);
                self.set_nz(self.a);
            }
            0x41 => {
                let a = self.addr_ind_x(bus, &mut cyc);
                self.a ^= self.bus_read(bus, a, &mut cyc);
                self.set_nz(self.a);
            }
            0x51 => {
                let a = self.addr_ind_y_read(bus, &mut cyc);
                self.a ^= self.bus_read(bus, a, &mut cyc);
                self.set_nz(self.a);
            }

            // ---- ADC ----
            0x69 => {
                let v = self.fetch_pc(bus, &mut cyc);
                self.op_adc(v);
            }
            0x65 => {
                let a = self.addr_zp(bus, &mut cyc);
                let v = self.bus_read(bus, a, &mut cyc);
                self.op_adc(v);
            }
            0x75 => {
                let a = self.addr_zp_indexed(bus, self.x, &mut cyc);
                let v = self.bus_read(bus, a, &mut cyc);
                self.op_adc(v);
            }
            0x6D => {
                let a = self.addr_abs(bus, &mut cyc);
                let v = self.bus_read(bus, a, &mut cyc);
                self.op_adc(v);
            }
            0x7D => {
                let a = self.addr_abs_indexed_read(bus, self.x, &mut cyc);
                let v = self.bus_read(bus, a, &mut cyc);
                self.op_adc(v);
            }
            0x79 => {
                let a = self.addr_abs_indexed_read(bus, self.y, &mut cyc);
                let v = self.bus_read(bus, a, &mut cyc);
                self.op_adc(v);
            }
            0x61 => {
                let a = self.addr_ind_x(bus, &mut cyc);
                let v = self.bus_read(bus, a, &mut cyc);
                self.op_adc(v);
            }
            0x71 => {
                let a = self.addr_ind_y_read(bus, &mut cyc);
                let v = self.bus_read(bus, a, &mut cyc);
                self.op_adc(v);
            }

            // ---- SBC (official + undocumented $EB) ----
            0xE9 | 0xEB => {
                let v = self.fetch_pc(bus, &mut cyc);
                self.op_sbc(v);
            }
            0xE5 => {
                let a = self.addr_zp(bus, &mut cyc);
                let v = self.bus_read(bus, a, &mut cyc);
                self.op_sbc(v);
            }
            0xF5 => {
                let a = self.addr_zp_indexed(bus, self.x, &mut cyc);
                let v = self.bus_read(bus, a, &mut cyc);
                self.op_sbc(v);
            }
            0xED => {
                let a = self.addr_abs(bus, &mut cyc);
                let v = self.bus_read(bus, a, &mut cyc);
                self.op_sbc(v);
            }
            0xFD => {
                let a = self.addr_abs_indexed_read(bus, self.x, &mut cyc);
                let v = self.bus_read(bus, a, &mut cyc);
                self.op_sbc(v);
            }
            0xF9 => {
                let a = self.addr_abs_indexed_read(bus, self.y, &mut cyc);
                let v = self.bus_read(bus, a, &mut cyc);
                self.op_sbc(v);
            }
            0xE1 => {
                let a = self.addr_ind_x(bus, &mut cyc);
                let v = self.bus_read(bus, a, &mut cyc);
                self.op_sbc(v);
            }
            0xF1 => {
                let a = self.addr_ind_y_read(bus, &mut cyc);
                let v = self.bus_read(bus, a, &mut cyc);
                self.op_sbc(v);
            }

            // ---- CMP ----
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
                let a = self.addr_zp_indexed(bus, self.x, &mut cyc);
                let v = self.bus_read(bus, a, &mut cyc);
                self.op_compare(self.a, v);
            }
            0xCD => {
                let a = self.addr_abs(bus, &mut cyc);
                let v = self.bus_read(bus, a, &mut cyc);
                self.op_compare(self.a, v);
            }
            0xDD => {
                let a = self.addr_abs_indexed_read(bus, self.x, &mut cyc);
                let v = self.bus_read(bus, a, &mut cyc);
                self.op_compare(self.a, v);
            }
            0xD9 => {
                let a = self.addr_abs_indexed_read(bus, self.y, &mut cyc);
                let v = self.bus_read(bus, a, &mut cyc);
                self.op_compare(self.a, v);
            }
            0xC1 => {
                let a = self.addr_ind_x(bus, &mut cyc);
                let v = self.bus_read(bus, a, &mut cyc);
                self.op_compare(self.a, v);
            }
            0xD1 => {
                let a = self.addr_ind_y_read(bus, &mut cyc);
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

            // ---- BIT ----
            0x24 => {
                let a = self.addr_zp(bus, &mut cyc);
                let v = self.bus_read(bus, a, &mut cyc);
                self.op_bit(v);
            }
            0x2C => {
                let a = self.addr_abs(bus, &mut cyc);
                let v = self.bus_read(bus, a, &mut cyc);
                self.op_bit(v);
            }

            // ---- LDA ----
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
                let a = self.addr_zp_indexed(bus, self.x, &mut cyc);
                self.a = self.bus_read(bus, a, &mut cyc);
                self.set_nz(self.a);
            }
            0xAD => {
                let a = self.addr_abs(bus, &mut cyc);
                self.a = self.bus_read(bus, a, &mut cyc);
                self.set_nz(self.a);
            }
            0xBD => {
                let a = self.addr_abs_indexed_read(bus, self.x, &mut cyc);
                self.a = self.bus_read(bus, a, &mut cyc);
                self.set_nz(self.a);
            }
            0xB9 => {
                let a = self.addr_abs_indexed_read(bus, self.y, &mut cyc);
                self.a = self.bus_read(bus, a, &mut cyc);
                self.set_nz(self.a);
            }
            0xA1 => {
                let a = self.addr_ind_x(bus, &mut cyc);
                self.a = self.bus_read(bus, a, &mut cyc);
                self.set_nz(self.a);
            }
            0xB1 => {
                let a = self.addr_ind_y_read(bus, &mut cyc);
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
                let a = self.addr_zp_indexed(bus, self.y, &mut cyc);
                self.x = self.bus_read(bus, a, &mut cyc);
                self.set_nz(self.x);
            }
            0xAE => {
                let a = self.addr_abs(bus, &mut cyc);
                self.x = self.bus_read(bus, a, &mut cyc);
                self.set_nz(self.x);
            }
            0xBE => {
                let a = self.addr_abs_indexed_read(bus, self.y, &mut cyc);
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
                let a = self.addr_zp_indexed(bus, self.x, &mut cyc);
                self.y = self.bus_read(bus, a, &mut cyc);
                self.set_nz(self.y);
            }
            0xAC => {
                let a = self.addr_abs(bus, &mut cyc);
                self.y = self.bus_read(bus, a, &mut cyc);
                self.set_nz(self.y);
            }
            0xBC => {
                let a = self.addr_abs_indexed_read(bus, self.x, &mut cyc);
                self.y = self.bus_read(bus, a, &mut cyc);
                self.set_nz(self.y);
            }

            // ---- STA ----
            0x85 => {
                let a = self.addr_zp(bus, &mut cyc);
                self.bus_write(bus, a, self.a, &mut cyc);
            }
            0x95 => {
                let a = self.addr_zp_indexed(bus, self.x, &mut cyc);
                self.bus_write(bus, a, self.a, &mut cyc);
            }
            0x8D => {
                let a = self.addr_abs(bus, &mut cyc);
                self.bus_write(bus, a, self.a, &mut cyc);
            }
            0x9D => {
                let (a, _, _) = self.addr_abs_indexed_write(bus, self.x, &mut cyc);
                self.bus_write(bus, a, self.a, &mut cyc);
            }
            0x99 => {
                let (a, _, _) = self.addr_abs_indexed_write(bus, self.y, &mut cyc);
                self.bus_write(bus, a, self.a, &mut cyc);
            }
            0x81 => {
                let a = self.addr_ind_x(bus, &mut cyc);
                self.bus_write(bus, a, self.a, &mut cyc);
            }
            0x91 => {
                let (a, _, _) = self.addr_ind_y_write(bus, &mut cyc);
                self.bus_write(bus, a, self.a, &mut cyc);
            }

            // ---- STX ----
            0x86 => {
                let a = self.addr_zp(bus, &mut cyc);
                self.bus_write(bus, a, self.x, &mut cyc);
            }
            0x96 => {
                let a = self.addr_zp_indexed(bus, self.y, &mut cyc);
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
                let a = self.addr_zp_indexed(bus, self.x, &mut cyc);
                self.bus_write(bus, a, self.y, &mut cyc);
            }
            0x8C => {
                let a = self.addr_abs(bus, &mut cyc);
                self.bus_write(bus, a, self.y, &mut cyc);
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

            // ---- Stack ----
            0x48 => {
                let _ = self.bus_read(bus, self.pc, &mut cyc);
                self.push(bus, self.a, &mut cyc);
            }
            0x08 => {
                let _ = self.bus_read(bus, self.pc, &mut cyc);
                let val = self.p | flags::B | flags::U;
                self.push(bus, val, &mut cyc);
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

            // ---- ASL ----
            0x0A => {
                let _ = self.bus_read(bus, self.pc, &mut cyc);
                self.a = self.op_asl_val(self.a);
            }
            0x06 => {
                let a = self.addr_zp(bus, &mut cyc);
                self.op_rmw(bus, a, &mut cyc, Self::op_asl_val);
            }
            0x16 => {
                let a = self.addr_zp_indexed(bus, self.x, &mut cyc);
                self.op_rmw(bus, a, &mut cyc, Self::op_asl_val);
            }
            0x0E => {
                let a = self.addr_abs(bus, &mut cyc);
                self.op_rmw(bus, a, &mut cyc, Self::op_asl_val);
            }
            0x1E => {
                let (a, _, _) = self.addr_abs_indexed_write(bus, self.x, &mut cyc);
                self.op_rmw(bus, a, &mut cyc, Self::op_asl_val);
            }

            // ---- LSR ----
            0x4A => {
                let _ = self.bus_read(bus, self.pc, &mut cyc);
                self.a = self.op_lsr_val(self.a);
            }
            0x46 => {
                let a = self.addr_zp(bus, &mut cyc);
                self.op_rmw(bus, a, &mut cyc, Self::op_lsr_val);
            }
            0x56 => {
                let a = self.addr_zp_indexed(bus, self.x, &mut cyc);
                self.op_rmw(bus, a, &mut cyc, Self::op_lsr_val);
            }
            0x4E => {
                let a = self.addr_abs(bus, &mut cyc);
                self.op_rmw(bus, a, &mut cyc, Self::op_lsr_val);
            }
            0x5E => {
                let (a, _, _) = self.addr_abs_indexed_write(bus, self.x, &mut cyc);
                self.op_rmw(bus, a, &mut cyc, Self::op_lsr_val);
            }

            // ---- ROL ----
            0x2A => {
                let _ = self.bus_read(bus, self.pc, &mut cyc);
                self.a = self.op_rol_val(self.a);
            }
            0x26 => {
                let a = self.addr_zp(bus, &mut cyc);
                self.op_rmw(bus, a, &mut cyc, Self::op_rol_val);
            }
            0x36 => {
                let a = self.addr_zp_indexed(bus, self.x, &mut cyc);
                self.op_rmw(bus, a, &mut cyc, Self::op_rol_val);
            }
            0x2E => {
                let a = self.addr_abs(bus, &mut cyc);
                self.op_rmw(bus, a, &mut cyc, Self::op_rol_val);
            }
            0x3E => {
                let (a, _, _) = self.addr_abs_indexed_write(bus, self.x, &mut cyc);
                self.op_rmw(bus, a, &mut cyc, Self::op_rol_val);
            }

            // ---- ROR ----
            0x6A => {
                let _ = self.bus_read(bus, self.pc, &mut cyc);
                self.a = self.op_ror_val(self.a);
            }
            0x66 => {
                let a = self.addr_zp(bus, &mut cyc);
                self.op_rmw(bus, a, &mut cyc, Self::op_ror_val);
            }
            0x76 => {
                let a = self.addr_zp_indexed(bus, self.x, &mut cyc);
                self.op_rmw(bus, a, &mut cyc, Self::op_ror_val);
            }
            0x6E => {
                let a = self.addr_abs(bus, &mut cyc);
                self.op_rmw(bus, a, &mut cyc, Self::op_ror_val);
            }
            0x7E => {
                let (a, _, _) = self.addr_abs_indexed_write(bus, self.x, &mut cyc);
                self.op_rmw(bus, a, &mut cyc, Self::op_ror_val);
            }

            // ---- INC / DEC / INX / DEX / INY / DEY ----
            0xE6 => {
                let a = self.addr_zp(bus, &mut cyc);
                self.op_rmw(bus, a, &mut cyc, |cpu, v| {
                    let r = v.wrapping_add(1);
                    cpu.set_nz(r);
                    r
                });
            }
            0xF6 => {
                let a = self.addr_zp_indexed(bus, self.x, &mut cyc);
                self.op_rmw(bus, a, &mut cyc, |cpu, v| {
                    let r = v.wrapping_add(1);
                    cpu.set_nz(r);
                    r
                });
            }
            0xEE => {
                let a = self.addr_abs(bus, &mut cyc);
                self.op_rmw(bus, a, &mut cyc, |cpu, v| {
                    let r = v.wrapping_add(1);
                    cpu.set_nz(r);
                    r
                });
            }
            0xFE => {
                let (a, _, _) = self.addr_abs_indexed_write(bus, self.x, &mut cyc);
                self.op_rmw(bus, a, &mut cyc, |cpu, v| {
                    let r = v.wrapping_add(1);
                    cpu.set_nz(r);
                    r
                });
            }
            0xC6 => {
                let a = self.addr_zp(bus, &mut cyc);
                self.op_rmw(bus, a, &mut cyc, |cpu, v| {
                    let r = v.wrapping_sub(1);
                    cpu.set_nz(r);
                    r
                });
            }
            0xD6 => {
                let a = self.addr_zp_indexed(bus, self.x, &mut cyc);
                self.op_rmw(bus, a, &mut cyc, |cpu, v| {
                    let r = v.wrapping_sub(1);
                    cpu.set_nz(r);
                    r
                });
            }
            0xCE => {
                let a = self.addr_abs(bus, &mut cyc);
                self.op_rmw(bus, a, &mut cyc, |cpu, v| {
                    let r = v.wrapping_sub(1);
                    cpu.set_nz(r);
                    r
                });
            }
            0xDE => {
                let (a, _, _) = self.addr_abs_indexed_write(bus, self.x, &mut cyc);
                self.op_rmw(bus, a, &mut cyc, |cpu, v| {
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

            // ---- Jumps & Subroutines ----
            0x4C => {
                self.pc = self.addr_abs(bus, &mut cyc);
            }
            0x6C => {
                let ptr = self.addr_abs(bus, &mut cyc);
                let lo = self.bus_read(bus, ptr, &mut cyc);
                // NMOS 6502 page-boundary wraparound bug on indirect JMP
                let hi_addr = (ptr & 0xFF00) | (ptr.wrapping_add(1) & 0x00FF);
                let hi = self.bus_read(bus, hi_addr, &mut cyc);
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

            // ---- Branches ----
            0x10 => self.op_branch(bus, !self.get_flag(flags::N), &mut cyc),
            0x30 => self.op_branch(bus, self.get_flag(flags::N), &mut cyc),
            0x50 => self.op_branch(bus, !self.get_flag(flags::V), &mut cyc),
            0x70 => self.op_branch(bus, self.get_flag(flags::V), &mut cyc),
            0x90 => self.op_branch(bus, !self.get_flag(flags::C), &mut cyc),
            0xB0 => self.op_branch(bus, self.get_flag(flags::C), &mut cyc),
            0xD0 => self.op_branch(bus, !self.get_flag(flags::Z), &mut cyc),
            0xF0 => self.op_branch(bus, self.get_flag(flags::Z), &mut cyc),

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

            // ---- Official & Undocumented NOPs ----
            0xEA | 0x1A | 0x3A | 0x5A | 0x7A | 0xDA | 0xFA => {
                let _ = self.bus_read(bus, self.pc, &mut cyc);
            }
            0x80 | 0x82 | 0x89 | 0xC2 | 0xE2 => {
                let _ = self.fetch_pc(bus, &mut cyc);
            }
            0x04 | 0x44 | 0x64 => {
                let a = self.addr_zp(bus, &mut cyc);
                let _ = self.bus_read(bus, a, &mut cyc);
            }
            0x14 | 0x34 | 0x54 | 0x74 | 0xD4 | 0xF4 => {
                let a = self.addr_zp_indexed(bus, self.x, &mut cyc);
                let _ = self.bus_read(bus, a, &mut cyc);
            }
            0x0C => {
                let a = self.addr_abs(bus, &mut cyc);
                let _ = self.bus_read(bus, a, &mut cyc);
            }
            0x1C | 0x3C | 0x5C | 0x7C | 0xDC | 0xFC => {
                let a = self.addr_abs_indexed_read(bus, self.x, &mut cyc);
                let _ = self.bus_read(bus, a, &mut cyc);
            }

            // ---- Undocumented LAX / LXA ----
            0xA7 => {
                let a = self.addr_zp(bus, &mut cyc);
                let v = self.bus_read(bus, a, &mut cyc);
                self.a = v;
                self.x = v;
                self.set_nz(v);
            }
            0xB7 => {
                let a = self.addr_zp_indexed(bus, self.y, &mut cyc);
                let v = self.bus_read(bus, a, &mut cyc);
                self.a = v;
                self.x = v;
                self.set_nz(v);
            }
            0xAF => {
                let a = self.addr_abs(bus, &mut cyc);
                let v = self.bus_read(bus, a, &mut cyc);
                self.a = v;
                self.x = v;
                self.set_nz(v);
            }
            0xBF => {
                let a = self.addr_abs_indexed_read(bus, self.y, &mut cyc);
                let v = self.bus_read(bus, a, &mut cyc);
                self.a = v;
                self.x = v;
                self.set_nz(v);
            }
            0xA3 => {
                let a = self.addr_ind_x(bus, &mut cyc);
                let v = self.bus_read(bus, a, &mut cyc);
                self.a = v;
                self.x = v;
                self.set_nz(v);
            }
            0xB3 => {
                let a = self.addr_ind_y_read(bus, &mut cyc);
                let v = self.bus_read(bus, a, &mut cyc);
                self.a = v;
                self.x = v;
                self.set_nz(v);
            }
            0xAB => {
                let imm = self.fetch_pc(bus, &mut cyc);
                let v = (self.a | self.unstable_magic()) & imm;
                self.a = v;
                self.x = v;
                self.set_nz(v);
            }

            // ---- Undocumented SAX ----
            0x87 => {
                let a = self.addr_zp(bus, &mut cyc);
                self.bus_write(bus, a, self.a & self.x, &mut cyc);
            }
            0x97 => {
                let a = self.addr_zp_indexed(bus, self.y, &mut cyc);
                self.bus_write(bus, a, self.a & self.x, &mut cyc);
            }
            0x8F => {
                let a = self.addr_abs(bus, &mut cyc);
                self.bus_write(bus, a, self.a & self.x, &mut cyc);
            }
            0x83 => {
                let a = self.addr_ind_x(bus, &mut cyc);
                self.bus_write(bus, a, self.a & self.x, &mut cyc);
            }

            // ---- Undocumented SLO (ASL + ORA) ----
            0x07 | 0x17 | 0x0F | 0x1F | 0x1B | 0x03 | 0x13 => {
                let a = self.addr_rmw_combo(bus, opcode, &mut cyc);
                self.op_rmw(bus, a, &mut cyc, |cpu, v| {
                    let r = cpu.op_asl_val(v);
                    cpu.a |= r;
                    cpu.set_nz(cpu.a);
                    r
                });
            }

            // ---- Undocumented RLA (ROL + AND) ----
            0x27 | 0x37 | 0x2F | 0x3F | 0x3B | 0x23 | 0x33 => {
                let a = self.addr_rmw_combo(bus, opcode, &mut cyc);
                self.op_rmw(bus, a, &mut cyc, |cpu, v| {
                    let r = cpu.op_rol_val(v);
                    cpu.a &= r;
                    cpu.set_nz(cpu.a);
                    r
                });
            }

            // ---- Undocumented SRE (LSR + EOR) ----
            0x47 | 0x57 | 0x4F | 0x5F | 0x5B | 0x43 | 0x53 => {
                let a = self.addr_rmw_combo(bus, opcode, &mut cyc);
                self.op_rmw(bus, a, &mut cyc, |cpu, v| {
                    let r = cpu.op_lsr_val(v);
                    cpu.a ^= r;
                    cpu.set_nz(cpu.a);
                    r
                });
            }

            // ---- Undocumented RRA (ROR + ADC) ----
            0x67 | 0x77 | 0x6F | 0x7F | 0x7B | 0x63 | 0x73 => {
                let a = self.addr_rmw_combo(bus, opcode, &mut cyc);
                self.op_rmw(bus, a, &mut cyc, |cpu, v| {
                    let r = cpu.op_ror_val(v);
                    cpu.op_adc(r);
                    r
                });
            }

            // ---- Undocumented DCP (DEC + CMP) ----
            0xC7 | 0xD7 | 0xCF | 0xDF | 0xDB | 0xC3 | 0xD3 => {
                let a = self.addr_rmw_combo(bus, opcode, &mut cyc);
                self.op_rmw(bus, a, &mut cyc, |cpu, v| {
                    let r = v.wrapping_sub(1);
                    cpu.op_compare(cpu.a, r);
                    r
                });
            }

            // ---- Undocumented ISB / ISC (INC + SBC) ----
            0xE7 | 0xF7 | 0xEF | 0xFF | 0xFB | 0xE3 | 0xF3 => {
                let a = self.addr_rmw_combo(bus, opcode, &mut cyc);
                self.op_rmw(bus, a, &mut cyc, |cpu, v| {
                    let r = v.wrapping_add(1);
                    cpu.op_sbc(r);
                    r
                });
            }

            // ---- Undocumented Immediate ALU Opcodes ----
            0x0B | 0x2B => {
                // ANC
                let imm = self.fetch_pc(bus, &mut cyc);
                self.a &= imm;
                self.set_nz(self.a);
                self.set_flag(flags::C, (self.a & 0x80) != 0);
            }
            0x4B => {
                // ALR / ASR
                let imm = self.fetch_pc(bus, &mut cyc);
                self.a &= imm;
                self.a = self.op_lsr_val(self.a);
            }
            0x6B => {
                // ARR
                let imm = self.fetch_pc(bus, &mut cyc);
                let t = self.a & imm;
                let old_c = self.get_flag(flags::C);
                let mut res = (t >> 1) | if old_c { 0x80 } else { 0 };
                if self.decimal_mode && self.get_flag(flags::D) {
                    self.set_flag(flags::N, old_c);
                    self.set_flag(flags::Z, res == 0);
                    self.set_flag(flags::V, ((res ^ t) & 0x40) != 0);
                    let al = t & 0x0F;
                    let ah = t >> 4;
                    if al + (al & 1) > 5 {
                        res = (res & 0xF0) | (res.wrapping_add(6) & 0x0F);
                    }
                    let c_out = ah + (ah & 1) > 5;
                    self.set_flag(flags::C, c_out);
                    if c_out {
                        res = res.wrapping_add(0x60);
                    }
                    self.a = res;
                } else {
                    self.a = res;
                    self.set_nz(res);
                    self.set_flag(flags::C, (res & 0x40) != 0);
                    self.set_flag(flags::V, (((res >> 6) ^ (res >> 5)) & 1) != 0);
                }
            }
            0x8B => {
                // ANE / XAA
                let imm = self.fetch_pc(bus, &mut cyc);
                self.a = (self.a | self.unstable_magic()) & self.x & imm;
                self.set_nz(self.a);
            }
            0xCB => {
                // AXS / SBX
                let imm = self.fetch_pc(bus, &mut cyc);
                let ax = self.a & self.x;
                let res = ax.wrapping_sub(imm);
                self.set_flag(flags::C, ax >= imm);
                self.x = res;
                self.set_nz(res);
            }

            // ---- Undocumented LAS / SHA / SHX / SHY / TAS ----
            0xBB => {
                let a = self.addr_abs_indexed_read(bus, self.y, &mut cyc);
                let v = self.bus_read(bus, a, &mut cyc) & self.sp;
                self.a = v;
                self.x = v;
                self.sp = v;
                self.set_nz(v);
            }
            0x93 => {
                let (a, hi, crossed) = self.addr_ind_y_write(bus, &mut cyc);
                self.op_unstable_store(bus, a, hi, crossed, self.a & self.x, &mut cyc);
            }
            0x9F => {
                let (a, hi, crossed) = self.addr_abs_indexed_write(bus, self.y, &mut cyc);
                self.op_unstable_store(bus, a, hi, crossed, self.a & self.x, &mut cyc);
            }
            0x9E => {
                let (a, hi, crossed) = self.addr_abs_indexed_write(bus, self.y, &mut cyc);
                self.op_unstable_store(bus, a, hi, crossed, self.x, &mut cyc);
            }
            0x9C => {
                let (a, hi, crossed) = self.addr_abs_indexed_write(bus, self.x, &mut cyc);
                self.op_unstable_store(bus, a, hi, crossed, self.y, &mut cyc);
            }
            0x9B => {
                let (a, hi, crossed) = self.addr_abs_indexed_write(bus, self.y, &mut cyc);
                self.sp = self.a & self.x;
                self.op_unstable_store(bus, a, hi, crossed, self.sp, &mut cyc);
            }

            // ---- Undocumented JAM / KIL ----
            0x02 | 0x12 | 0x22 | 0x32 | 0x42 | 0x52 | 0x62 | 0x72 | 0x92 | 0xB2 | 0xD2 | 0xF2 => {
                let _ = self.bus_read(bus, self.pc, &mut cyc);
                self.pc = self.pc.wrapping_sub(1);
                self.jammed = true;
            }
        }

        if suppress_interrupt_poll {
            self.irq_pending_next = false;
            self.nmi_pending_next = false;
            self.delayed_irq_i = None;
        } else {
            if cyc.saw_irq_poll {
                self.irq_pending_next = cyc.prev_irq_take;
                self.delayed_irq_i = None;
            }
            if cyc.saw_nmi_poll {
                self.nmi_pending_next = cyc.prev_nmi_take;
            }
        }

        self.cycles = self.cycles.wrapping_add(u64::from(cyc.cycles));
        cyc.cycles
    }

    #[inline]
    fn addr_rmw_combo<B: Bus6502>(&mut self, bus: &mut B, opcode: u8, cyc: &mut StepCtx) -> u16 {
        match opcode & 0x1F {
            0x07 => self.addr_zp(bus, cyc),
            0x17 => self.addr_zp_indexed(bus, self.x, cyc),
            0x0F => self.addr_abs(bus, cyc),
            0x1F => self.addr_abs_indexed_write(bus, self.x, cyc).0,
            0x1B => self.addr_abs_indexed_write(bus, self.y, cyc).0,
            0x03 => self.addr_ind_x(bus, cyc),
            0x13 => self.addr_ind_y_write(bus, cyc).0,
            _ => unreachable!(),
        }
    }
}
