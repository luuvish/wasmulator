// SPDX-License-Identifier: MIT
//! Clean-room Hudson HuC6280 instruction execution engine.
//!
//! Monomorphized over `B: BusHuC6280` with zero dynamic dispatch and zero heap allocation.
//! Handles all 256 opcodes (WDC 65C02 superset + HuC6280 extensions), 21-bit MMU bank
//! translation, `MPR1`-routed zero-page/stack access, internal timer/IRQ registers in
//! physical bank `$FF`, `SET` `T`-flag ALU mode, hardware block transfers, and prioritized
//! interrupt dispatch (`NMI > TIQ > IRQ1 > IRQ2`).

use crate::alu::{alu_adc, alu_asl, alu_lsr, alu_rol, alu_ror, alu_sbc};
use crate::{flags, irq, vdc_ports, vectors, BusHuC6280, CpuHuC6280, HARDWARE_BANK_PHYS_BASE};

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum BlockTransferKind {
    /// `TII` (`$73`): source increments, destination increments.
    Tii,
    /// `TDD` (`$C3`): source decrements, destination decrements.
    Tdd,
    /// `TIN` (`$D3`): source increments, destination fixed.
    Tin,
    /// `TIA` (`$E3`): source increments, destination alternates `+0 / +1`.
    Tia,
    /// `TAI` (`$F3`): source alternates `+0 / +1`, destination increments.
    Tai,
}

impl CpuHuC6280 {
    // ---- Low-level bus / MMU / internal I/O helpers ----

    #[inline]
    pub(crate) fn advance_cycles<B: BusHuC6280>(&mut self, bus: &mut B, cpu_cycles: u32) {
        let master = cpu_cycles * u32::from(self.master_cycles_per_cpu_cycle());
        let hs = cpu_cycles * u32::from(self.high_speed_cycles_per_cpu_cycle());
        self.cycles = self.cycles.wrapping_add(u64::from(cpu_cycles));
        self.master_cycles = self.master_cycles.wrapping_add(u64::from(master));
        if self.timer.tick(hs) {
            self.tiq_pending = true;
        }
        bus.on_cycles(cpu_cycles, master);
    }

    #[inline]
    fn read_phys<B: BusHuC6280>(&mut self, bus: &mut B, phys: u32) -> u8 {
        if (phys & 0x1FE000) == HARDWARE_BANK_PHYS_BASE {
            let offset = (phys & 0x1FFF) as u16;
            match offset & 0x1C00 {
                0x0C00 => return self.read_timer_reg(offset),
                0x1400 => return self.read_irq_reg(bus, offset),
                0x1000 => {
                    let val = bus.read(phys);
                    self.io_buffer = val;
                    return val;
                }
                _ => {}
            }
        }
        bus.read(phys)
    }

    #[inline]
    fn write_phys<B: BusHuC6280>(&mut self, bus: &mut B, phys: u32, val: u8) {
        if (phys & 0x1FE000) == HARDWARE_BANK_PHYS_BASE {
            let offset = (phys & 0x1FFF) as u16;
            match offset & 0x1C00 {
                0x0C00 => {
                    self.write_timer_reg(offset, val);
                    return;
                }
                0x1400 => {
                    self.write_irq_reg(offset, val);
                    return;
                }
                0x0800 | 0x1000 => {
                    self.io_buffer = val;
                }
                _ => {}
            }
        }
        bus.write(phys, val);
    }

    #[inline]
    pub(crate) fn read_logical<B: BusHuC6280>(&mut self, bus: &mut B, addr: u16) -> u8 {
        let phys = self.translate(addr);
        self.read_phys(bus, phys)
    }

    #[inline]
    fn write_logical<B: BusHuC6280>(&mut self, bus: &mut B, addr: u16, val: u8) {
        self.dirty_slots |= 1u8 << (addr >> 13);
        let phys = self.translate(addr);
        self.write_phys(bus, phys, val);
    }

    #[inline]
    fn read_zp<B: BusHuC6280>(&mut self, bus: &mut B, zp: u8) -> u8 {
        let phys = self.translate_zp(zp);
        self.read_phys(bus, phys)
    }

    #[inline]
    fn write_zp<B: BusHuC6280>(&mut self, bus: &mut B, zp: u8, val: u8) {
        self.dirty_slots |= 1u8 << 1;
        let phys = self.translate_zp(zp);
        self.write_phys(bus, phys, val);
    }

    #[inline]
    pub(crate) fn read_stack<B: BusHuC6280>(&mut self, bus: &mut B, sp: u8) -> u8 {
        let phys = self.translate_stack(sp);
        self.read_phys(bus, phys)
    }

    #[inline]
    fn write_stack<B: BusHuC6280>(&mut self, bus: &mut B, sp: u8, val: u8) {
        self.dirty_slots |= 1u8 << 1;
        let phys = self.translate_stack(sp);
        self.write_phys(bus, phys, val);
    }

    #[inline]
    fn fetch_u8<B: BusHuC6280>(&mut self, bus: &mut B) -> u8 {
        let val = self.read_logical(bus, self.pc);
        self.pc = self.pc.wrapping_add(1);
        val
    }

    #[inline]
    fn fetch_u16<B: BusHuC6280>(&mut self, bus: &mut B) -> u16 {
        let lo = self.fetch_u8(bus);
        let hi = self.fetch_u8(bus);
        u16::from_le_bytes([lo, hi])
    }

    #[inline]
    fn push<B: BusHuC6280>(&mut self, bus: &mut B, val: u8) {
        let sp = self.sp;
        self.sp = self.sp.wrapping_sub(1);
        self.write_stack(bus, sp, val);
    }

    #[inline]
    fn pull<B: BusHuC6280>(&mut self, bus: &mut B) -> u8 {
        self.sp = self.sp.wrapping_add(1);
        let sp = self.sp;
        self.read_stack(bus, sp)
    }

    #[inline]
    fn push_u16<B: BusHuC6280>(&mut self, bus: &mut B, val: u16) {
        let [lo, hi] = val.to_le_bytes();
        self.push(bus, hi);
        self.push(bus, lo);
    }

    #[inline]
    fn pull_u16<B: BusHuC6280>(&mut self, bus: &mut B) -> u16 {
        let lo = self.pull(bus);
        let hi = self.pull(bus);
        u16::from_le_bytes([lo, hi])
    }

    #[inline]
    fn set_nz(&mut self, val: u8) {
        self.set_flag(flags::Z, val == 0);
        self.set_flag(flags::N, (val & 0x80) != 0);
    }

    // ---- Addressing helpers ----

    #[inline]
    fn addr_zp_ind<B: BusHuC6280>(&mut self, bus: &mut B) -> u16 {
        let ptr = self.fetch_u8(bus);
        let lo = self.read_zp(bus, ptr);
        let hi = self.read_zp(bus, ptr.wrapping_add(1));
        u16::from_le_bytes([lo, hi])
    }

    #[inline]
    fn addr_ind_x<B: BusHuC6280>(&mut self, bus: &mut B) -> u16 {
        let base = self.fetch_u8(bus);
        let ptr = base.wrapping_add(self.x);
        let lo = self.read_zp(bus, ptr);
        let hi = self.read_zp(bus, ptr.wrapping_add(1));
        u16::from_le_bytes([lo, hi])
    }

    #[inline]
    fn addr_ind_y<B: BusHuC6280>(&mut self, bus: &mut B) -> u16 {
        let ptr = self.fetch_u8(bus);
        let lo = self.read_zp(bus, ptr);
        let hi = self.read_zp(bus, ptr.wrapping_add(1));
        u16::from_le_bytes([lo, hi]).wrapping_add(u16::from(self.y))
    }

    // ---- ALU helpers (supporting both standard A mode and SET T-flag ZP[X] mode) ----

    #[inline]
    fn exec_ora<B: BusHuC6280>(&mut self, bus: &mut B, rhs: u8, t_mode: bool, cyc: &mut u32) {
        if t_mode {
            let lhs = self.read_zp(bus, self.x);
            let res = lhs | rhs;
            self.write_zp(bus, self.x, res);
            self.set_nz(res);
            *cyc += 3;
        } else {
            self.a |= rhs;
            self.set_nz(self.a);
        }
    }

    #[inline]
    fn exec_and<B: BusHuC6280>(&mut self, bus: &mut B, rhs: u8, t_mode: bool, cyc: &mut u32) {
        if t_mode {
            let lhs = self.read_zp(bus, self.x);
            let res = lhs & rhs;
            self.write_zp(bus, self.x, res);
            self.set_nz(res);
            *cyc += 3;
        } else {
            self.a &= rhs;
            self.set_nz(self.a);
        }
    }

    #[inline]
    fn exec_eor<B: BusHuC6280>(&mut self, bus: &mut B, rhs: u8, t_mode: bool, cyc: &mut u32) {
        if t_mode {
            let lhs = self.read_zp(bus, self.x);
            let res = lhs ^ rhs;
            self.write_zp(bus, self.x, res);
            self.set_nz(res);
            *cyc += 3;
        } else {
            self.a ^= rhs;
            self.set_nz(self.a);
        }
    }

    #[inline]
    fn exec_adc<B: BusHuC6280>(&mut self, bus: &mut B, rhs: u8, t_mode: bool, cyc: &mut u32) {
        let decimal = self.get_flag(flags::D);
        if decimal {
            *cyc += 1;
        }
        let carry_in = self.get_flag(flags::C);
        if t_mode {
            let lhs = self.read_zp(bus, self.x);
            let res = alu_adc(lhs, rhs, carry_in, decimal);
            self.write_zp(bus, self.x, res.value);
            self.set_flag(flags::C, res.carry);
            if let Some(v) = res.overflow {
                self.set_flag(flags::V, v);
            }
            self.set_nz(res.value);
            *cyc += 3;
        } else {
            let res = alu_adc(self.a, rhs, carry_in, decimal);
            self.a = res.value;
            self.set_flag(flags::C, res.carry);
            if let Some(v) = res.overflow {
                self.set_flag(flags::V, v);
            }
            self.set_nz(res.value);
        }
    }

    #[inline]
    fn exec_sbc(&mut self, rhs: u8, cyc: &mut u32) {
        let decimal = self.get_flag(flags::D);
        if decimal {
            *cyc += 1;
        }
        let res = alu_sbc(self.a, rhs, self.get_flag(flags::C), decimal);
        self.a = res.value;
        self.set_flag(flags::C, res.carry);
        if let Some(v) = res.overflow {
            self.set_flag(flags::V, v);
        }
        self.set_nz(res.value);
    }

    #[inline]
    fn exec_cmp(&mut self, reg: u8, rhs: u8) {
        let diff = reg.wrapping_sub(rhs);
        self.set_flag(flags::C, reg >= rhs);
        self.set_nz(diff);
    }

    #[inline]
    fn exec_bit_mem(&mut self, mem: u8) {
        self.set_flag(flags::Z, (self.a & mem) == 0);
        self.set_flag(flags::V, (mem & 0x40) != 0);
        self.set_flag(flags::N, (mem & 0x80) != 0);
    }

    #[inline]
    fn exec_tst(&mut self, imm: u8, mem: u8) {
        self.set_flag(flags::Z, (mem & imm) == 0);
        self.set_flag(flags::V, (mem & 0x40) != 0);
        self.set_flag(flags::N, (mem & 0x80) != 0);
    }

    #[inline]
    fn exec_branch<B: BusHuC6280>(&mut self, bus: &mut B, cond: bool) -> u32 {
        let rel = self.fetch_u8(bus);
        if cond {
            self.pc = self.pc.wrapping_add(i16::from(rel as i8) as u16);
            4
        } else {
            2
        }
    }

    // ---- Hardware block transfers (`TII`, `TDD`, `TIN`, `TIA`, `TAI`) ----

    fn exec_block_transfer<B: BusHuC6280>(&mut self, bus: &mut B, kind: BlockTransferKind) -> u32 {
        // HuC6280 preserves Y, A, X via the hardware stack (`$2100 | SP` through `MPR1`).
        self.push(bus, self.y);
        self.push(bus, self.a);
        self.push(bus, self.x);

        let mut src = self.fetch_u16(bus);
        let mut dst = self.fetch_u16(bus);
        let raw_len = self.fetch_u16(bus);
        let count: u32 = if raw_len == 0 {
            65_536
        } else {
            u32::from(raw_len)
        };

        // 17 base cycles split as 11 startup + 6 teardown, plus 6 cycles per transferred byte.
        self.advance_cycles(bus, 11);

        let mut alt = false;
        for _ in 0..count {
            let byte = self.read_logical(bus, src);
            self.write_logical(bus, dst, byte);

            match kind {
                BlockTransferKind::Tii => {
                    src = src.wrapping_add(1);
                    dst = dst.wrapping_add(1);
                }
                BlockTransferKind::Tdd => {
                    src = src.wrapping_sub(1);
                    dst = dst.wrapping_sub(1);
                }
                BlockTransferKind::Tin => {
                    src = src.wrapping_add(1);
                }
                BlockTransferKind::Tia => {
                    src = src.wrapping_add(1);
                    if !alt {
                        dst = dst.wrapping_add(1);
                    } else {
                        dst = dst.wrapping_sub(1);
                    }
                    alt = !alt;
                }
                BlockTransferKind::Tai => {
                    if !alt {
                        src = src.wrapping_add(1);
                    } else {
                        src = src.wrapping_sub(1);
                    }
                    dst = dst.wrapping_add(1);
                    alt = !alt;
                }
            }

            self.advance_cycles(bus, 6);
        }

        self.x = self.pull(bus);
        self.a = self.pull(bus);
        self.y = self.pull(bus);

        self.advance_cycles(bus, 6);
        17 + 6 * count
    }

    // ---- Hardware interrupt dispatch (8 cycles) ----

    fn service_hardware_interrupt<B: BusHuC6280>(&mut self, bus: &mut B, vector: u16) -> u32 {
        self.push_u16(bus, self.pc);
        let status = self.p & !(flags::B | flags::T);
        self.push(bus, status);
        self.set_flag(flags::I, true);
        self.set_flag(flags::D, false);
        self.set_flag(flags::T, false);
        let lo = self.read_logical(bus, vector);
        let hi = self.read_logical(bus, vector.wrapping_add(1));
        self.pc = u16::from_le_bytes([lo, hi]);
        self.advance_cycles(bus, 8);
        8
    }

    #[inline]
    fn poll_pending_interrupt<B: BusHuC6280>(&mut self, bus: &B, effective_i: bool) -> Option<u16> {
        // `SET` (`T = 1`) inhibits interrupts for the immediately following instruction so
        // `SET` + ALU remains atomic on HuC6280 silicon.
        if self.get_flag(flags::T) {
            return None;
        }

        // Priority 1: Non-maskable interrupt (NMI, `$FFFC`).
        if self.nmi_pending {
            self.nmi_pending = false;
            return Some(vectors::NMI);
        }

        if effective_i {
            return None;
        }

        // Maskable IRQ priority: TIQ (`$FFFA`) > IRQ1 (`$FFF8`) > IRQ2 (`$FFF6`).
        let enabled = self.irq_pending_status(bus) & !self.irq_disable & irq::ALL;
        if (enabled & irq::TIQ) != 0 {
            Some(vectors::TIQ)
        } else if (enabled & irq::IRQ1) != 0 {
            Some(vectors::IRQ1)
        } else if (enabled & irq::IRQ2) != 0 {
            Some(vectors::IRQ2)
        } else {
            None
        }
    }

    // ---- Main monomorphized instruction step ----

    pub(crate) fn step_internal<B: BusHuC6280>(&mut self, bus: &mut B) -> u32 {
        // Poll interrupts using the I-flag latched before any preceding CLI/SEI/PLP.
        let effective_i = self
            .delayed_irq_i
            .take()
            .unwrap_or_else(|| self.get_flag(flags::I));

        if let Some(vector) = self.poll_pending_interrupt(bus, effective_i) {
            return self.service_hardware_interrupt(bus, vector);
        }

        let opcode = self.fetch_u8(bus);
        let t_mode = self.get_flag(flags::T);

        // Clear T flag on all instructions except `SET` (`0xF4`).
        // (`PHP` and `BRK` inspect `t_mode` before clearing so `SET; PHP` preserves bit 5.)
        if opcode != 0xF4 {
            self.set_flag(flags::T, false);
        }

        let cyc: u32 = match opcode {
            // ---- BRK ($00, 8 cycles -> IRQ2 vector $FFF6) ----
            0x00 => {
                // Skip signature byte (`PC` advances by 2 total).
                let _ = self.fetch_u8(bus);
                self.push_u16(bus, self.pc);
                self.push(bus, (self.p & !flags::T) | flags::B);
                self.set_flag(flags::I, true);
                self.set_flag(flags::D, false);
                self.set_flag(flags::T, false);
                let lo = self.read_logical(bus, vectors::IRQ2);
                let hi = self.read_logical(bus, vectors::IRQ2.wrapping_add(1));
                self.pc = u16::from_le_bytes([lo, hi]);
                8
            }

            // ---- ORA (T-flag capable) ----
            0x09 => {
                let v = self.fetch_u8(bus);
                let mut c = 2;
                self.exec_ora(bus, v, t_mode, &mut c);
                c
            }
            0x05 => {
                let zp = self.fetch_u8(bus);
                let v = self.read_zp(bus, zp);
                let mut c = 4;
                self.exec_ora(bus, v, t_mode, &mut c);
                c
            }
            0x15 => {
                let zp = self.fetch_u8(bus).wrapping_add(self.x);
                let v = self.read_zp(bus, zp);
                let mut c = 4;
                self.exec_ora(bus, v, t_mode, &mut c);
                c
            }
            0x0D => {
                let addr = self.fetch_u16(bus);
                let v = self.read_logical(bus, addr);
                let mut c = 5;
                self.exec_ora(bus, v, t_mode, &mut c);
                c
            }
            0x1D => {
                let addr = self.fetch_u16(bus).wrapping_add(u16::from(self.x));
                let v = self.read_logical(bus, addr);
                let mut c = 5;
                self.exec_ora(bus, v, t_mode, &mut c);
                c
            }
            0x19 => {
                let addr = self.fetch_u16(bus).wrapping_add(u16::from(self.y));
                let v = self.read_logical(bus, addr);
                let mut c = 5;
                self.exec_ora(bus, v, t_mode, &mut c);
                c
            }
            0x12 => {
                let addr = self.addr_zp_ind(bus);
                let v = self.read_logical(bus, addr);
                let mut c = 7;
                self.exec_ora(bus, v, t_mode, &mut c);
                c
            }
            0x01 => {
                let addr = self.addr_ind_x(bus);
                let v = self.read_logical(bus, addr);
                let mut c = 7;
                self.exec_ora(bus, v, t_mode, &mut c);
                c
            }
            0x11 => {
                let addr = self.addr_ind_y(bus);
                let v = self.read_logical(bus, addr);
                let mut c = 7;
                self.exec_ora(bus, v, t_mode, &mut c);
                c
            }

            // ---- AND (T-flag capable) ----
            0x29 => {
                let v = self.fetch_u8(bus);
                let mut c = 2;
                self.exec_and(bus, v, t_mode, &mut c);
                c
            }
            0x25 => {
                let zp = self.fetch_u8(bus);
                let v = self.read_zp(bus, zp);
                let mut c = 4;
                self.exec_and(bus, v, t_mode, &mut c);
                c
            }
            0x35 => {
                let zp = self.fetch_u8(bus).wrapping_add(self.x);
                let v = self.read_zp(bus, zp);
                let mut c = 4;
                self.exec_and(bus, v, t_mode, &mut c);
                c
            }
            0x2D => {
                let addr = self.fetch_u16(bus);
                let v = self.read_logical(bus, addr);
                let mut c = 5;
                self.exec_and(bus, v, t_mode, &mut c);
                c
            }
            0x3D => {
                let addr = self.fetch_u16(bus).wrapping_add(u16::from(self.x));
                let v = self.read_logical(bus, addr);
                let mut c = 5;
                self.exec_and(bus, v, t_mode, &mut c);
                c
            }
            0x39 => {
                let addr = self.fetch_u16(bus).wrapping_add(u16::from(self.y));
                let v = self.read_logical(bus, addr);
                let mut c = 5;
                self.exec_and(bus, v, t_mode, &mut c);
                c
            }
            0x32 => {
                let addr = self.addr_zp_ind(bus);
                let v = self.read_logical(bus, addr);
                let mut c = 7;
                self.exec_and(bus, v, t_mode, &mut c);
                c
            }
            0x21 => {
                let addr = self.addr_ind_x(bus);
                let v = self.read_logical(bus, addr);
                let mut c = 7;
                self.exec_and(bus, v, t_mode, &mut c);
                c
            }
            0x31 => {
                let addr = self.addr_ind_y(bus);
                let v = self.read_logical(bus, addr);
                let mut c = 7;
                self.exec_and(bus, v, t_mode, &mut c);
                c
            }

            // ---- EOR (T-flag capable) ----
            0x49 => {
                let v = self.fetch_u8(bus);
                let mut c = 2;
                self.exec_eor(bus, v, t_mode, &mut c);
                c
            }
            0x45 => {
                let zp = self.fetch_u8(bus);
                let v = self.read_zp(bus, zp);
                let mut c = 4;
                self.exec_eor(bus, v, t_mode, &mut c);
                c
            }
            0x55 => {
                let zp = self.fetch_u8(bus).wrapping_add(self.x);
                let v = self.read_zp(bus, zp);
                let mut c = 4;
                self.exec_eor(bus, v, t_mode, &mut c);
                c
            }
            0x4D => {
                let addr = self.fetch_u16(bus);
                let v = self.read_logical(bus, addr);
                let mut c = 5;
                self.exec_eor(bus, v, t_mode, &mut c);
                c
            }
            0x5D => {
                let addr = self.fetch_u16(bus).wrapping_add(u16::from(self.x));
                let v = self.read_logical(bus, addr);
                let mut c = 5;
                self.exec_eor(bus, v, t_mode, &mut c);
                c
            }
            0x59 => {
                let addr = self.fetch_u16(bus).wrapping_add(u16::from(self.y));
                let v = self.read_logical(bus, addr);
                let mut c = 5;
                self.exec_eor(bus, v, t_mode, &mut c);
                c
            }
            0x52 => {
                let addr = self.addr_zp_ind(bus);
                let v = self.read_logical(bus, addr);
                let mut c = 7;
                self.exec_eor(bus, v, t_mode, &mut c);
                c
            }
            0x41 => {
                let addr = self.addr_ind_x(bus);
                let v = self.read_logical(bus, addr);
                let mut c = 7;
                self.exec_eor(bus, v, t_mode, &mut c);
                c
            }
            0x51 => {
                let addr = self.addr_ind_y(bus);
                let v = self.read_logical(bus, addr);
                let mut c = 7;
                self.exec_eor(bus, v, t_mode, &mut c);
                c
            }

            // ---- ADC (T-flag capable, CMOS BCD +1 cycle) ----
            0x69 => {
                let v = self.fetch_u8(bus);
                let mut c = 2;
                self.exec_adc(bus, v, t_mode, &mut c);
                c
            }
            0x65 => {
                let zp = self.fetch_u8(bus);
                let v = self.read_zp(bus, zp);
                let mut c = 4;
                self.exec_adc(bus, v, t_mode, &mut c);
                c
            }
            0x75 => {
                let zp = self.fetch_u8(bus).wrapping_add(self.x);
                let v = self.read_zp(bus, zp);
                let mut c = 4;
                self.exec_adc(bus, v, t_mode, &mut c);
                c
            }
            0x6D => {
                let addr = self.fetch_u16(bus);
                let v = self.read_logical(bus, addr);
                let mut c = 5;
                self.exec_adc(bus, v, t_mode, &mut c);
                c
            }
            0x7D => {
                let addr = self.fetch_u16(bus).wrapping_add(u16::from(self.x));
                let v = self.read_logical(bus, addr);
                let mut c = 5;
                self.exec_adc(bus, v, t_mode, &mut c);
                c
            }
            0x79 => {
                let addr = self.fetch_u16(bus).wrapping_add(u16::from(self.y));
                let v = self.read_logical(bus, addr);
                let mut c = 5;
                self.exec_adc(bus, v, t_mode, &mut c);
                c
            }
            0x72 => {
                let addr = self.addr_zp_ind(bus);
                let v = self.read_logical(bus, addr);
                let mut c = 7;
                self.exec_adc(bus, v, t_mode, &mut c);
                c
            }
            0x61 => {
                let addr = self.addr_ind_x(bus);
                let v = self.read_logical(bus, addr);
                let mut c = 7;
                self.exec_adc(bus, v, t_mode, &mut c);
                c
            }
            0x71 => {
                let addr = self.addr_ind_y(bus);
                let v = self.read_logical(bus, addr);
                let mut c = 7;
                self.exec_adc(bus, v, t_mode, &mut c);
                c
            }

            // ---- SBC (CMOS BCD +1 cycle; NOT modified by T-flag on HuC6280) ----
            0xE9 => {
                let v = self.fetch_u8(bus);
                let mut c = 2;
                self.exec_sbc(v, &mut c);
                c
            }
            0xE5 => {
                let zp = self.fetch_u8(bus);
                let v = self.read_zp(bus, zp);
                let mut c = 4;
                self.exec_sbc(v, &mut c);
                c
            }
            0xF5 => {
                let zp = self.fetch_u8(bus).wrapping_add(self.x);
                let v = self.read_zp(bus, zp);
                let mut c = 4;
                self.exec_sbc(v, &mut c);
                c
            }
            0xED => {
                let addr = self.fetch_u16(bus);
                let v = self.read_logical(bus, addr);
                let mut c = 5;
                self.exec_sbc(v, &mut c);
                c
            }
            0xFD => {
                let addr = self.fetch_u16(bus).wrapping_add(u16::from(self.x));
                let v = self.read_logical(bus, addr);
                let mut c = 5;
                self.exec_sbc(v, &mut c);
                c
            }
            0xF9 => {
                let addr = self.fetch_u16(bus).wrapping_add(u16::from(self.y));
                let v = self.read_logical(bus, addr);
                let mut c = 5;
                self.exec_sbc(v, &mut c);
                c
            }
            0xF2 => {
                let addr = self.addr_zp_ind(bus);
                let v = self.read_logical(bus, addr);
                let mut c = 7;
                self.exec_sbc(v, &mut c);
                c
            }
            0xE1 => {
                let addr = self.addr_ind_x(bus);
                let v = self.read_logical(bus, addr);
                let mut c = 7;
                self.exec_sbc(v, &mut c);
                c
            }
            0xF1 => {
                let addr = self.addr_ind_y(bus);
                let v = self.read_logical(bus, addr);
                let mut c = 7;
                self.exec_sbc(v, &mut c);
                c
            }

            // ---- CMP ----
            0xC9 => {
                let v = self.fetch_u8(bus);
                self.exec_cmp(self.a, v);
                2
            }
            0xC5 => {
                let zp = self.fetch_u8(bus);
                let v = self.read_zp(bus, zp);
                self.exec_cmp(self.a, v);
                4
            }
            0xD5 => {
                let zp = self.fetch_u8(bus).wrapping_add(self.x);
                let v = self.read_zp(bus, zp);
                self.exec_cmp(self.a, v);
                4
            }
            0xCD => {
                let addr = self.fetch_u16(bus);
                let v = self.read_logical(bus, addr);
                self.exec_cmp(self.a, v);
                5
            }
            0xDD => {
                let addr = self.fetch_u16(bus).wrapping_add(u16::from(self.x));
                let v = self.read_logical(bus, addr);
                self.exec_cmp(self.a, v);
                5
            }
            0xD9 => {
                let addr = self.fetch_u16(bus).wrapping_add(u16::from(self.y));
                let v = self.read_logical(bus, addr);
                self.exec_cmp(self.a, v);
                5
            }
            0xD2 => {
                let addr = self.addr_zp_ind(bus);
                let v = self.read_logical(bus, addr);
                self.exec_cmp(self.a, v);
                7
            }
            0xC1 => {
                let addr = self.addr_ind_x(bus);
                let v = self.read_logical(bus, addr);
                self.exec_cmp(self.a, v);
                7
            }
            0xD1 => {
                let addr = self.addr_ind_y(bus);
                let v = self.read_logical(bus, addr);
                self.exec_cmp(self.a, v);
                7
            }

            // ---- CPX ----
            0xE0 => {
                let v = self.fetch_u8(bus);
                self.exec_cmp(self.x, v);
                2
            }
            0xE4 => {
                let zp = self.fetch_u8(bus);
                let v = self.read_zp(bus, zp);
                self.exec_cmp(self.x, v);
                4
            }
            0xEC => {
                let addr = self.fetch_u16(bus);
                let v = self.read_logical(bus, addr);
                self.exec_cmp(self.x, v);
                5
            }

            // ---- CPY ----
            0xC0 => {
                let v = self.fetch_u8(bus);
                self.exec_cmp(self.y, v);
                2
            }
            0xC4 => {
                let zp = self.fetch_u8(bus);
                let v = self.read_zp(bus, zp);
                self.exec_cmp(self.y, v);
                4
            }
            0xCC => {
                let addr = self.fetch_u16(bus);
                let v = self.read_logical(bus, addr);
                self.exec_cmp(self.y, v);
                5
            }

            // ---- LDA ----
            0xA9 => {
                let v = self.fetch_u8(bus);
                self.a = v;
                self.set_nz(v);
                2
            }
            0xA5 => {
                let zp = self.fetch_u8(bus);
                let v = self.read_zp(bus, zp);
                self.a = v;
                self.set_nz(v);
                4
            }
            0xB5 => {
                let zp = self.fetch_u8(bus).wrapping_add(self.x);
                let v = self.read_zp(bus, zp);
                self.a = v;
                self.set_nz(v);
                4
            }
            0xAD => {
                let addr = self.fetch_u16(bus);
                let v = self.read_logical(bus, addr);
                self.a = v;
                self.set_nz(v);
                5
            }
            0xBD => {
                let addr = self.fetch_u16(bus).wrapping_add(u16::from(self.x));
                let v = self.read_logical(bus, addr);
                self.a = v;
                self.set_nz(v);
                5
            }
            0xB9 => {
                let addr = self.fetch_u16(bus).wrapping_add(u16::from(self.y));
                let v = self.read_logical(bus, addr);
                self.a = v;
                self.set_nz(v);
                5
            }
            0xB2 => {
                let addr = self.addr_zp_ind(bus);
                let v = self.read_logical(bus, addr);
                self.a = v;
                self.set_nz(v);
                7
            }
            0xA1 => {
                let addr = self.addr_ind_x(bus);
                let v = self.read_logical(bus, addr);
                self.a = v;
                self.set_nz(v);
                7
            }
            0xB1 => {
                let addr = self.addr_ind_y(bus);
                let v = self.read_logical(bus, addr);
                self.a = v;
                self.set_nz(v);
                7
            }

            // ---- LDX ----
            0xA2 => {
                let v = self.fetch_u8(bus);
                self.x = v;
                self.set_nz(v);
                2
            }
            0xA6 => {
                let zp = self.fetch_u8(bus);
                let v = self.read_zp(bus, zp);
                self.x = v;
                self.set_nz(v);
                4
            }
            0xB6 => {
                let zp = self.fetch_u8(bus).wrapping_add(self.y);
                let v = self.read_zp(bus, zp);
                self.x = v;
                self.set_nz(v);
                4
            }
            0xAE => {
                let addr = self.fetch_u16(bus);
                let v = self.read_logical(bus, addr);
                self.x = v;
                self.set_nz(v);
                5
            }
            0xBE => {
                let addr = self.fetch_u16(bus).wrapping_add(u16::from(self.y));
                let v = self.read_logical(bus, addr);
                self.x = v;
                self.set_nz(v);
                5
            }

            // ---- LDY ----
            0xA0 => {
                let v = self.fetch_u8(bus);
                self.y = v;
                self.set_nz(v);
                2
            }
            0xA4 => {
                let zp = self.fetch_u8(bus);
                let v = self.read_zp(bus, zp);
                self.y = v;
                self.set_nz(v);
                4
            }
            0xB4 => {
                let zp = self.fetch_u8(bus).wrapping_add(self.x);
                let v = self.read_zp(bus, zp);
                self.y = v;
                self.set_nz(v);
                4
            }
            0xAC => {
                let addr = self.fetch_u16(bus);
                let v = self.read_logical(bus, addr);
                self.y = v;
                self.set_nz(v);
                5
            }
            0xBC => {
                let addr = self.fetch_u16(bus).wrapping_add(u16::from(self.x));
                let v = self.read_logical(bus, addr);
                self.y = v;
                self.set_nz(v);
                5
            }

            // ---- STA ----
            0x85 => {
                let zp = self.fetch_u8(bus);
                self.write_zp(bus, zp, self.a);
                4
            }
            0x95 => {
                let zp = self.fetch_u8(bus).wrapping_add(self.x);
                self.write_zp(bus, zp, self.a);
                4
            }
            0x8D => {
                let addr = self.fetch_u16(bus);
                self.write_logical(bus, addr, self.a);
                5
            }
            0x9D => {
                let addr = self.fetch_u16(bus).wrapping_add(u16::from(self.x));
                self.write_logical(bus, addr, self.a);
                5
            }
            0x99 => {
                let addr = self.fetch_u16(bus).wrapping_add(u16::from(self.y));
                self.write_logical(bus, addr, self.a);
                5
            }
            0x92 => {
                let addr = self.addr_zp_ind(bus);
                self.write_logical(bus, addr, self.a);
                7
            }
            0x81 => {
                let addr = self.addr_ind_x(bus);
                self.write_logical(bus, addr, self.a);
                7
            }
            0x91 => {
                let addr = self.addr_ind_y(bus);
                self.write_logical(bus, addr, self.a);
                7
            }

            // ---- STX ----
            0x86 => {
                let zp = self.fetch_u8(bus);
                self.write_zp(bus, zp, self.x);
                4
            }
            0x96 => {
                let zp = self.fetch_u8(bus).wrapping_add(self.y);
                self.write_zp(bus, zp, self.x);
                4
            }
            0x8E => {
                let addr = self.fetch_u16(bus);
                self.write_logical(bus, addr, self.x);
                5
            }

            // ---- STY ----
            0x84 => {
                let zp = self.fetch_u8(bus);
                self.write_zp(bus, zp, self.y);
                4
            }
            0x94 => {
                let zp = self.fetch_u8(bus).wrapping_add(self.x);
                self.write_zp(bus, zp, self.y);
                4
            }
            0x8C => {
                let addr = self.fetch_u16(bus);
                self.write_logical(bus, addr, self.y);
                5
            }

            // ---- STZ (65C02 / HuC6280) ----
            0x64 => {
                let zp = self.fetch_u8(bus);
                self.write_zp(bus, zp, 0);
                4
            }
            0x74 => {
                let zp = self.fetch_u8(bus).wrapping_add(self.x);
                self.write_zp(bus, zp, 0);
                4
            }
            0x9C => {
                let addr = self.fetch_u16(bus);
                self.write_logical(bus, addr, 0);
                5
            }
            0x9E => {
                let addr = self.fetch_u16(bus).wrapping_add(u16::from(self.x));
                self.write_logical(bus, addr, 0);
                5
            }

            // ---- Direct VDC I/O: ST0 / ST1 / ST2 (4 base CPU cycles on HuC6280) ----
            0x03 => {
                let imm = self.fetch_u8(bus);
                bus.write_vdc(vdc_ports::REG_SELECT, imm);
                4
            }
            0x13 => {
                let imm = self.fetch_u8(bus);
                bus.write_vdc(vdc_ports::DATA_LO, imm);
                4
            }
            0x23 => {
                let imm = self.fetch_u8(bus);
                bus.write_vdc(vdc_ports::DATA_HI, imm);
                4
            }

            // ---- BIT ----
            0x89 => {
                // On Hudson HuC6280 silicon (unlike WDC 65C02), `BIT #imm` updates N, V, and Z
                // from the immediate byte, matching `BIT zp` / `BIT abs`.
                let imm = self.fetch_u8(bus);
                self.exec_bit_mem(imm);
                2
            }
            0x24 => {
                let zp = self.fetch_u8(bus);
                let m = self.read_zp(bus, zp);
                self.exec_bit_mem(m);
                4
            }
            0x34 => {
                let zp = self.fetch_u8(bus).wrapping_add(self.x);
                let m = self.read_zp(bus, zp);
                self.exec_bit_mem(m);
                4
            }
            0x2C => {
                let addr = self.fetch_u16(bus);
                let m = self.read_logical(bus, addr);
                self.exec_bit_mem(m);
                5
            }
            0x3C => {
                let addr = self.fetch_u16(bus).wrapping_add(u16::from(self.x));
                let m = self.read_logical(bus, addr);
                self.exec_bit_mem(m);
                5
            }

            // ---- TST (HuC6280) ----
            0x83 => {
                let imm = self.fetch_u8(bus);
                let zp = self.fetch_u8(bus);
                let m = self.read_zp(bus, zp);
                self.exec_tst(imm, m);
                7
            }
            0xA3 => {
                let imm = self.fetch_u8(bus);
                let zp = self.fetch_u8(bus).wrapping_add(self.x);
                let m = self.read_zp(bus, zp);
                self.exec_tst(imm, m);
                7
            }
            0x93 => {
                let imm = self.fetch_u8(bus);
                let addr = self.fetch_u16(bus);
                let m = self.read_logical(bus, addr);
                self.exec_tst(imm, m);
                8
            }
            0xB3 => {
                let imm = self.fetch_u8(bus);
                let addr = self.fetch_u16(bus).wrapping_add(u16::from(self.x));
                let m = self.read_logical(bus, addr);
                self.exec_tst(imm, m);
                8
            }

            // ---- TSB / TRB (HuC6280 updates N, V, and Z from memory byte) ----
            0x04 => {
                let zp = self.fetch_u8(bus);
                let m = self.read_zp(bus, zp);
                self.exec_bit_mem(m);
                self.write_zp(bus, zp, m | self.a);
                6
            }
            0x0C => {
                let addr = self.fetch_u16(bus);
                let m = self.read_logical(bus, addr);
                self.exec_bit_mem(m);
                self.write_logical(bus, addr, m | self.a);
                7
            }
            0x14 => {
                let zp = self.fetch_u8(bus);
                let m = self.read_zp(bus, zp);
                self.exec_bit_mem(m);
                self.write_zp(bus, zp, m & !self.a);
                6
            }
            0x1C => {
                let addr = self.fetch_u16(bus);
                let m = self.read_logical(bus, addr);
                self.exec_bit_mem(m);
                self.write_logical(bus, addr, m & !self.a);
                7
            }

            // ---- ASL ----
            0x0A => {
                let (res, c) = alu_asl(self.a);
                self.a = res;
                self.set_flag(flags::C, c);
                self.set_nz(res);
                2
            }
            0x06 => {
                let zp = self.fetch_u8(bus);
                let m = self.read_zp(bus, zp);
                let (res, c) = alu_asl(m);
                self.write_zp(bus, zp, res);
                self.set_flag(flags::C, c);
                self.set_nz(res);
                6
            }
            0x16 => {
                let zp = self.fetch_u8(bus).wrapping_add(self.x);
                let m = self.read_zp(bus, zp);
                let (res, c) = alu_asl(m);
                self.write_zp(bus, zp, res);
                self.set_flag(flags::C, c);
                self.set_nz(res);
                6
            }
            0x0E => {
                let addr = self.fetch_u16(bus);
                let m = self.read_logical(bus, addr);
                let (res, c) = alu_asl(m);
                self.write_logical(bus, addr, res);
                self.set_flag(flags::C, c);
                self.set_nz(res);
                7
            }
            0x1E => {
                let addr = self.fetch_u16(bus).wrapping_add(u16::from(self.x));
                let m = self.read_logical(bus, addr);
                let (res, c) = alu_asl(m);
                self.write_logical(bus, addr, res);
                self.set_flag(flags::C, c);
                self.set_nz(res);
                7
            }

            // ---- LSR ----
            0x4A => {
                let (res, c) = alu_lsr(self.a);
                self.a = res;
                self.set_flag(flags::C, c);
                self.set_nz(res);
                2
            }
            0x46 => {
                let zp = self.fetch_u8(bus);
                let m = self.read_zp(bus, zp);
                let (res, c) = alu_lsr(m);
                self.write_zp(bus, zp, res);
                self.set_flag(flags::C, c);
                self.set_nz(res);
                6
            }
            0x56 => {
                let zp = self.fetch_u8(bus).wrapping_add(self.x);
                let m = self.read_zp(bus, zp);
                let (res, c) = alu_lsr(m);
                self.write_zp(bus, zp, res);
                self.set_flag(flags::C, c);
                self.set_nz(res);
                6
            }
            0x4E => {
                let addr = self.fetch_u16(bus);
                let m = self.read_logical(bus, addr);
                let (res, c) = alu_lsr(m);
                self.write_logical(bus, addr, res);
                self.set_flag(flags::C, c);
                self.set_nz(res);
                7
            }
            0x5E => {
                let addr = self.fetch_u16(bus).wrapping_add(u16::from(self.x));
                let m = self.read_logical(bus, addr);
                let (res, c) = alu_lsr(m);
                self.write_logical(bus, addr, res);
                self.set_flag(flags::C, c);
                self.set_nz(res);
                7
            }

            // ---- ROL ----
            0x2A => {
                let (res, c) = alu_rol(self.a, self.get_flag(flags::C));
                self.a = res;
                self.set_flag(flags::C, c);
                self.set_nz(res);
                2
            }
            0x26 => {
                let zp = self.fetch_u8(bus);
                let m = self.read_zp(bus, zp);
                let (res, c) = alu_rol(m, self.get_flag(flags::C));
                self.write_zp(bus, zp, res);
                self.set_flag(flags::C, c);
                self.set_nz(res);
                6
            }
            0x36 => {
                let zp = self.fetch_u8(bus).wrapping_add(self.x);
                let m = self.read_zp(bus, zp);
                let (res, c) = alu_rol(m, self.get_flag(flags::C));
                self.write_zp(bus, zp, res);
                self.set_flag(flags::C, c);
                self.set_nz(res);
                6
            }
            0x2E => {
                let addr = self.fetch_u16(bus);
                let m = self.read_logical(bus, addr);
                let (res, c) = alu_rol(m, self.get_flag(flags::C));
                self.write_logical(bus, addr, res);
                self.set_flag(flags::C, c);
                self.set_nz(res);
                7
            }
            0x3E => {
                let addr = self.fetch_u16(bus).wrapping_add(u16::from(self.x));
                let m = self.read_logical(bus, addr);
                let (res, c) = alu_rol(m, self.get_flag(flags::C));
                self.write_logical(bus, addr, res);
                self.set_flag(flags::C, c);
                self.set_nz(res);
                7
            }

            // ---- ROR ----
            0x6A => {
                let (res, c) = alu_ror(self.a, self.get_flag(flags::C));
                self.a = res;
                self.set_flag(flags::C, c);
                self.set_nz(res);
                2
            }
            0x66 => {
                let zp = self.fetch_u8(bus);
                let m = self.read_zp(bus, zp);
                let (res, c) = alu_ror(m, self.get_flag(flags::C));
                self.write_zp(bus, zp, res);
                self.set_flag(flags::C, c);
                self.set_nz(res);
                6
            }
            0x76 => {
                let zp = self.fetch_u8(bus).wrapping_add(self.x);
                let m = self.read_zp(bus, zp);
                let (res, c) = alu_ror(m, self.get_flag(flags::C));
                self.write_zp(bus, zp, res);
                self.set_flag(flags::C, c);
                self.set_nz(res);
                6
            }
            0x6E => {
                let addr = self.fetch_u16(bus);
                let m = self.read_logical(bus, addr);
                let (res, c) = alu_ror(m, self.get_flag(flags::C));
                self.write_logical(bus, addr, res);
                self.set_flag(flags::C, c);
                self.set_nz(res);
                7
            }
            0x7E => {
                let addr = self.fetch_u16(bus).wrapping_add(u16::from(self.x));
                let m = self.read_logical(bus, addr);
                let (res, c) = alu_ror(m, self.get_flag(flags::C));
                self.write_logical(bus, addr, res);
                self.set_flag(flags::C, c);
                self.set_nz(res);
                7
            }

            // ---- INC / DEC ----
            0x1A => {
                self.a = self.a.wrapping_add(1);
                self.set_nz(self.a);
                2
            }
            0x3A => {
                self.a = self.a.wrapping_sub(1);
                self.set_nz(self.a);
                2
            }
            0xE8 => {
                self.x = self.x.wrapping_add(1);
                self.set_nz(self.x);
                2
            }
            0xCA => {
                self.x = self.x.wrapping_sub(1);
                self.set_nz(self.x);
                2
            }
            0xC8 => {
                self.y = self.y.wrapping_add(1);
                self.set_nz(self.y);
                2
            }
            0x88 => {
                self.y = self.y.wrapping_sub(1);
                self.set_nz(self.y);
                2
            }
            0xE6 => {
                let zp = self.fetch_u8(bus);
                let res = self.read_zp(bus, zp).wrapping_add(1);
                self.write_zp(bus, zp, res);
                self.set_nz(res);
                6
            }
            0xF6 => {
                let zp = self.fetch_u8(bus).wrapping_add(self.x);
                let res = self.read_zp(bus, zp).wrapping_add(1);
                self.write_zp(bus, zp, res);
                self.set_nz(res);
                6
            }
            0xEE => {
                let addr = self.fetch_u16(bus);
                let res = self.read_logical(bus, addr).wrapping_add(1);
                self.write_logical(bus, addr, res);
                self.set_nz(res);
                7
            }
            0xFE => {
                let addr = self.fetch_u16(bus).wrapping_add(u16::from(self.x));
                let res = self.read_logical(bus, addr).wrapping_add(1);
                self.write_logical(bus, addr, res);
                self.set_nz(res);
                7
            }
            0xC6 => {
                let zp = self.fetch_u8(bus);
                let res = self.read_zp(bus, zp).wrapping_sub(1);
                self.write_zp(bus, zp, res);
                self.set_nz(res);
                6
            }
            0xD6 => {
                let zp = self.fetch_u8(bus).wrapping_add(self.x);
                let res = self.read_zp(bus, zp).wrapping_sub(1);
                self.write_zp(bus, zp, res);
                self.set_nz(res);
                6
            }
            0xCE => {
                let addr = self.fetch_u16(bus);
                let res = self.read_logical(bus, addr).wrapping_sub(1);
                self.write_logical(bus, addr, res);
                self.set_nz(res);
                7
            }
            0xDE => {
                let addr = self.fetch_u16(bus).wrapping_add(u16::from(self.x));
                let res = self.read_logical(bus, addr).wrapping_sub(1);
                self.write_logical(bus, addr, res);
                self.set_nz(res);
                7
            }

            // ---- RMB0..RMB7 ($07..=$77, 7 cycles) ----
            0x07 | 0x17 | 0x27 | 0x37 | 0x47 | 0x57 | 0x67 | 0x77 => {
                let bit = opcode >> 4;
                let zp = self.fetch_u8(bus);
                let m = self.read_zp(bus, zp);
                self.write_zp(bus, zp, m & !(1u8 << bit));
                7
            }

            // ---- SMB0..SMB7 ($87..=$F7, 7 cycles) ----
            0x87 | 0x97 | 0xA7 | 0xB7 | 0xC7 | 0xD7 | 0xE7 | 0xF7 => {
                let bit = (opcode >> 4) - 8;
                let zp = self.fetch_u8(bus);
                let m = self.read_zp(bus, zp);
                self.write_zp(bus, zp, m | (1u8 << bit));
                7
            }

            // ---- BBR0..BBR7 ($0F..=$7F, 6/8 cycles) ----
            0x0F | 0x1F | 0x2F | 0x3F | 0x4F | 0x5F | 0x6F | 0x7F => {
                let bit = opcode >> 4;
                let zp = self.fetch_u8(bus);
                let rel = self.fetch_u8(bus);
                let m = self.read_zp(bus, zp);
                if (m & (1u8 << bit)) == 0 {
                    self.pc = self.pc.wrapping_add(i16::from(rel as i8) as u16);
                    8
                } else {
                    6
                }
            }

            // ---- BBS0..BBS7 ($8F..=$FF, 6/8 cycles) ----
            0x8F | 0x9F | 0xAF | 0xBF | 0xCF | 0xDF | 0xEF | 0xFF => {
                let bit = (opcode >> 4) - 8;
                let zp = self.fetch_u8(bus);
                let rel = self.fetch_u8(bus);
                let m = self.read_zp(bus, zp);
                if (m & (1u8 << bit)) != 0 {
                    self.pc = self.pc.wrapping_add(i16::from(rel as i8) as u16);
                    8
                } else {
                    6
                }
            }

            // ---- Branches ----
            0x10 => self.exec_branch(bus, !self.get_flag(flags::N)),
            0x30 => self.exec_branch(bus, self.get_flag(flags::N)),
            0x50 => self.exec_branch(bus, !self.get_flag(flags::V)),
            0x70 => self.exec_branch(bus, self.get_flag(flags::V)),
            0x90 => self.exec_branch(bus, !self.get_flag(flags::C)),
            0xB0 => self.exec_branch(bus, self.get_flag(flags::C)),
            0xD0 => self.exec_branch(bus, !self.get_flag(flags::Z)),
            0xF0 => self.exec_branch(bus, self.get_flag(flags::Z)),
            0x80 => {
                // BRA rel (4 cycles fixed)
                let rel = self.fetch_u8(bus);
                self.pc = self.pc.wrapping_add(i16::from(rel as i8) as u16);
                4
            }

            // ---- Jumps, Calls, Returns ----
            0x4C => {
                // JMP abs (4 cycles)
                self.pc = self.fetch_u16(bus);
                4
            }
            0x6C => {
                // JMP (abs) (7 cycles; CMOS fixed 16-bit increment without page-wrap bug)
                let ptr = self.fetch_u16(bus);
                let lo = self.read_logical(bus, ptr);
                let hi = self.read_logical(bus, ptr.wrapping_add(1));
                self.pc = u16::from_le_bytes([lo, hi]);
                7
            }
            0x7C => {
                // JMP (abs,X) (7 cycles)
                let ptr = self.fetch_u16(bus).wrapping_add(u16::from(self.x));
                let lo = self.read_logical(bus, ptr);
                let hi = self.read_logical(bus, ptr.wrapping_add(1));
                self.pc = u16::from_le_bytes([lo, hi]);
                7
            }
            0x20 => {
                // JSR abs (7 cycles)
                let target = self.fetch_u16(bus);
                self.push_u16(bus, self.pc.wrapping_sub(1));
                self.pc = target;
                7
            }
            0x44 => {
                // BSR rel (HuC6280 Branch to Subroutine, 8 cycles)
                let rel = self.fetch_u8(bus);
                self.push_u16(bus, self.pc.wrapping_sub(1));
                self.pc = self.pc.wrapping_add(i16::from(rel as i8) as u16);
                8
            }
            0x60 => {
                // RTS (7 cycles)
                let ret = self.pull_u16(bus);
                self.pc = ret.wrapping_add(1);
                7
            }
            0x40 => {
                // RTI (7 cycles; restores T from stack, clears B, immediately takes effect on I)
                let status = self.pull(bus);
                self.p = status & !flags::B;
                self.pc = self.pull_u16(bus);
                7
            }

            // ---- Stack Push / Pull ----
            0x48 => {
                self.push(bus, self.a);
                3
            }
            0xDA => {
                self.push(bus, self.x);
                3
            }
            0x5A => {
                self.push(bus, self.y);
                3
            }
            0x08 => {
                let mut status = self.p | flags::B;
                if t_mode {
                    status |= flags::T;
                }
                self.push(bus, status);
                3
            }
            0x68 => {
                let v = self.pull(bus);
                self.a = v;
                self.set_nz(v);
                4
            }
            0xFA => {
                let v = self.pull(bus);
                self.x = v;
                self.set_nz(v);
                4
            }
            0x7A => {
                let v = self.pull(bus);
                self.y = v;
                self.set_nz(v);
                4
            }
            0x28 => {
                let old_i = self.get_flag(flags::I);
                let status = self.pull(bus);
                self.p = status & !(flags::B | flags::T);
                if self.get_flag(flags::I) != old_i {
                    self.delayed_irq_i = Some(old_i);
                }
                4
            }

            // ---- Transfers, Clears, Swaps ----
            0xAA => {
                self.x = self.a;
                self.set_nz(self.x);
                2
            }
            0x8A => {
                self.a = self.x;
                self.set_nz(self.a);
                2
            }
            0xA8 => {
                self.y = self.a;
                self.set_nz(self.y);
                2
            }
            0x98 => {
                self.a = self.y;
                self.set_nz(self.a);
                2
            }
            0xBA => {
                self.x = self.sp;
                self.set_nz(self.x);
                2
            }
            0x9A => {
                self.sp = self.x;
                2
            }
            0x62 => {
                // CLA (2 cycles; does NOT modify flags)
                self.a = 0;
                2
            }
            0x82 => {
                // CLX (2 cycles; does NOT modify flags)
                self.x = 0;
                2
            }
            0xC2 => {
                // CLY (2 cycles; does NOT modify flags)
                self.y = 0;
                2
            }
            0x02 => {
                // SXY (3 cycles; swaps X and Y, does NOT modify flags)
                core::mem::swap(&mut self.x, &mut self.y);
                3
            }
            0x22 => {
                // SAX (3 cycles; swaps A and X, does NOT modify flags)
                core::mem::swap(&mut self.a, &mut self.x);
                3
            }
            0x42 => {
                // SAY (3 cycles; swaps A and Y, does NOT modify flags)
                core::mem::swap(&mut self.a, &mut self.y);
                3
            }

            // ---- MMU: TMA ($43, 4 cycles) & TAM ($53, 5 cycles) ----
            0x43 => {
                let mask = self.fetch_u8(bus);
                if mask == 0 {
                    self.a = self.mpr_latch;
                } else {
                    let mut val = 0u8;
                    for i in 0..8usize {
                        if (mask & (1u8 << i)) != 0 {
                            val |= self.mpr[i];
                        }
                    }
                    self.a = val;
                    self.mpr_latch = val;
                }
                4
            }
            0x53 => {
                let mask = self.fetch_u8(bus);
                if mask != 0 {
                    for i in 0..8usize {
                        if (mask & (1u8 << i)) != 0 {
                            self.mpr[i] = self.a;
                            bus.on_mpr_changed(i as u8, self.a);
                        }
                    }
                    self.mpr_latch = self.a;
                }
                5
            }

            // ---- Flags & Speed & SET ----
            0x18 => {
                self.set_flag(flags::C, false);
                2
            }
            0x38 => {
                self.set_flag(flags::C, true);
                2
            }
            0x58 => {
                let old_i = self.get_flag(flags::I);
                self.set_flag(flags::I, false);
                if old_i {
                    self.delayed_irq_i = Some(true);
                }
                2
            }
            0x78 => {
                let old_i = self.get_flag(flags::I);
                self.set_flag(flags::I, true);
                if !old_i {
                    self.delayed_irq_i = Some(false);
                }
                2
            }
            0xB8 => {
                self.set_flag(flags::V, false);
                2
            }
            0xD8 => {
                self.set_flag(flags::D, false);
                2
            }
            0xF8 => {
                self.set_flag(flags::D, true);
                2
            }
            0x54 => {
                // CSL: switch to 1.78977 MHz (12 master clocks/cycle), 3 cycles.
                self.advance_cycles(bus, 3);
                if self.high_speed {
                    self.high_speed = false;
                    bus.on_speed_changed(false);
                }
                return 3;
            }
            0xD4 => {
                // CSH: switch to 7.15909 MHz (3 master clocks/cycle), 3 cycles.
                self.advance_cycles(bus, 3);
                if !self.high_speed {
                    self.high_speed = true;
                    bus.on_speed_changed(true);
                }
                return 3;
            }
            0xF4 => {
                // SET: set T-flag for the immediately following instruction (2 cycles).
                self.set_flag(flags::T, true);
                2
            }

            // ---- Block Transfers (`17 + 6 * len` cycles; advances cycles internally) ----
            0x73 => return self.exec_block_transfer(bus, BlockTransferKind::Tii),
            0xC3 => return self.exec_block_transfer(bus, BlockTransferKind::Tdd),
            0xD3 => return self.exec_block_transfer(bus, BlockTransferKind::Tin),
            0xE3 => return self.exec_block_transfer(bus, BlockTransferKind::Tia),
            0xF3 => return self.exec_block_transfer(bus, BlockTransferKind::Tai),

            // ---- Official NOP ($EA) & 22 unimplemented opcodes (1-byte, 2-cycle NOP on HuC6280) ----
            0xEA | 0x0B | 0x1B | 0x2B | 0x33 | 0x3B | 0x4B | 0x5B | 0x5C | 0x63 | 0x6B | 0x7B
            | 0x8B | 0x9B | 0xAB | 0xBB | 0xCB | 0xDB | 0xDC | 0xE2 | 0xEB | 0xFB | 0xFC => 2,
        };

        // Ensure `cyc` is never zero and advance CPU/master/timer clocks.
        debug_assert!(cyc > 0);
        self.advance_cycles(bus, cyc);
        cyc
    }
}
