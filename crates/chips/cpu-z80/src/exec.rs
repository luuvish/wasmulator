// SPDX-License-Identifier: MIT
//! Clean-room Zilog Z80A instruction fetch, decode, execute, and interrupt engine.
//!
//! All unprefixed, `CB`, `ED`, `DD`, `FD`, `DDCB`, and `FDCB` opcodes are decoded
//! without dynamic dispatch or heap allocation. Indexed prefix handling uses
//! const-generic specialization (`0 = HL`, `1 = IX`, `2 = IY`) so each path
//! compiles to tight, zero-overhead code.

use crate::alu::{parity_flag, SZXYP_TABLE, SZXY_TABLE};
use crate::{flags, vectors, BusZ80, CpuZ80, InterruptMode};

const IDX_NONE: u8 = 0;
const IDX_IX: u8 = 1;
const IDX_IY: u8 = 2;

impl CpuZ80 {
    /// Increment the 7-bit refresh register `R`, preserving bit 7.
    #[inline]
    fn inc_r(&mut self) {
        self.r = (self.r & 0x80) | (self.r.wrapping_add(1) & 0x7F);
    }

    /// Perform an M1 opcode fetch (4 base T-states + optional M1 wait states, increments `R` and `PC`).
    #[inline]
    fn fetch_m1<B: BusZ80>(&mut self, bus: &mut B, cyc: &mut u8) -> u8 {
        self.inc_r();
        let addr = self.pc;
        let wait = bus.m1_wait_states(addr);
        let val = bus.read_m1(addr);
        self.pc = addr.wrapping_add(1);
        *cyc = cyc.wrapping_add(4 + wait);
        val
    }

    /// Perform a normal memory read (3 base T-states + optional memory wait states).
    #[inline]
    fn mem_read<B: BusZ80>(&mut self, bus: &mut B, addr: u16, cyc: &mut u8) -> u8 {
        let wait = bus.mem_wait_states(addr, false);
        let val = bus.read_mem(addr);
        *cyc = cyc.wrapping_add(3 + wait);
        val
    }

    /// Perform a normal memory write (3 base T-states + optional memory wait states).
    #[inline]
    fn mem_write<B: BusZ80>(&mut self, bus: &mut B, addr: u16, val: u8, cyc: &mut u8) {
        let wait = bus.mem_wait_states(addr, true);
        bus.write_mem(addr, val);
        *cyc = cyc.wrapping_add(3 + wait);
    }

    /// Fetch an immediate byte at `PC` (normal memory read, 3 base T-states).
    #[inline]
    fn fetch_u8<B: BusZ80>(&mut self, bus: &mut B, cyc: &mut u8) -> u8 {
        let addr = self.pc;
        self.pc = addr.wrapping_add(1);
        self.mem_read(bus, addr, cyc)
    }

    /// Fetch a little-endian 16-bit immediate at `PC` (6 base T-states).
    #[inline]
    fn fetch_u16<B: BusZ80>(&mut self, bus: &mut B, cyc: &mut u8) -> u16 {
        let lo = self.fetch_u8(bus, cyc);
        let hi = self.fetch_u8(bus, cyc);
        u16::from_le_bytes([lo, hi])
    }

    /// Perform a 16-bit I/O port read (4 base T-states + optional I/O wait states).
    #[inline]
    fn io_read<B: BusZ80>(&mut self, bus: &mut B, port: u16, cyc: &mut u8) -> u8 {
        let wait = bus.io_wait_states(port, false);
        let val = bus.read_io(port);
        *cyc = cyc.wrapping_add(4 + wait);
        val
    }

    /// Perform a 16-bit I/O port write (4 base T-states + optional I/O wait states).
    #[inline]
    fn io_write<B: BusZ80>(&mut self, bus: &mut B, port: u16, val: u8, cyc: &mut u8) {
        let wait = bus.io_wait_states(port, true);
        bus.write_io(port, val);
        *cyc = cyc.wrapping_add(4 + wait);
    }

    /// Push a 16-bit value onto the stack (high byte first, then low byte; 6 base T-states).
    #[inline]
    fn push_u16<B: BusZ80>(&mut self, bus: &mut B, val: u16, cyc: &mut u8) {
        let [lo, hi] = val.to_le_bytes();
        self.sp = self.sp.wrapping_sub(1);
        self.mem_write(bus, self.sp, hi, cyc);
        self.sp = self.sp.wrapping_sub(1);
        self.mem_write(bus, self.sp, lo, cyc);
    }

    /// Pop a 16-bit value from the stack (low byte first, then high byte; 6 base T-states).
    #[inline]
    fn pop_u16<B: BusZ80>(&mut self, bus: &mut B, cyc: &mut u8) -> u16 {
        let lo = self.mem_read(bus, self.sp, cyc);
        self.sp = self.sp.wrapping_add(1);
        let hi = self.mem_read(bus, self.sp, cyc);
        self.sp = self.sp.wrapping_add(1);
        u16::from_le_bytes([lo, hi])
    }

    // ---- Indexed / standard register accessors ----

    #[inline]
    const fn get_hl_idx<const IDX: u8>(&self) -> u16 {
        match IDX {
            IDX_IX => self.ix,
            IDX_IY => self.iy,
            _ => self.hl(),
        }
    }

    #[inline]
    fn set_hl_idx<const IDX: u8>(&mut self, val: u16) {
        match IDX {
            IDX_IX => self.ix = val,
            IDX_IY => self.iy = val,
            _ => self.set_hl(val),
        }
    }

    #[inline]
    const fn get_rp<const IDX: u8>(&self, rp: u8) -> u16 {
        match rp & 3 {
            0 => self.bc(),
            1 => self.de(),
            2 => self.get_hl_idx::<IDX>(),
            _ => self.sp,
        }
    }

    #[inline]
    fn set_rp<const IDX: u8>(&mut self, rp: u8, val: u16) {
        match rp & 3 {
            0 => self.set_bc(val),
            1 => self.set_de(val),
            2 => self.set_hl_idx::<IDX>(val),
            _ => self.sp = val,
        }
    }

    #[inline]
    const fn get_rp2<const IDX: u8>(&self, rp: u8) -> u16 {
        match rp & 3 {
            0 => self.bc(),
            1 => self.de(),
            2 => self.get_hl_idx::<IDX>(),
            _ => self.af(),
        }
    }

    #[inline]
    fn set_rp2<const IDX: u8>(&mut self, rp: u8, val: u16) {
        match rp & 3 {
            0 => self.set_bc(val),
            1 => self.set_de(val),
            2 => self.set_hl_idx::<IDX>(val),
            _ => self.set_af(val),
        }
    }

    /// Standard 8-bit register read (`B, C, D, E, H, L, _, A`; never substituted by `IXH/IXL`).
    #[inline]
    const fn get_reg_std(&self, idx: u8) -> u8 {
        match idx & 7 {
            0 => self.b,
            1 => self.c,
            2 => self.d,
            3 => self.e,
            4 => self.h,
            5 => self.l,
            _ => self.a,
        }
    }

    /// Standard 8-bit register write (`B, C, D, E, H, L, _, A`; never substituted by `IXH/IXL`).
    #[inline]
    fn set_reg_std(&mut self, idx: u8, val: u8) {
        match idx & 7 {
            0 => self.b = val,
            1 => self.c = val,
            2 => self.d = val,
            3 => self.e = val,
            4 => self.h = val,
            5 => self.l = val,
            7 => self.a = val,
            _ => {}
        }
    }

    /// Indexed-aware 8-bit register read (`H`/`L` map to `IXH`/`IXL` or `IYH`/`IYL` under `DD`/`FD`).
    #[inline]
    const fn get_reg_idx<const IDX: u8>(&self, idx: u8) -> u8 {
        match idx & 7 {
            0 => self.b,
            1 => self.c,
            2 => self.d,
            3 => self.e,
            4 => match IDX {
                IDX_IX => self.ixh(),
                IDX_IY => self.iyh(),
                _ => self.h,
            },
            5 => match IDX {
                IDX_IX => self.ixl(),
                IDX_IY => self.iyl(),
                _ => self.l,
            },
            _ => self.a,
        }
    }

    /// Indexed-aware 8-bit register write (`H`/`L` map to `IXH`/`IXL` or `IYH`/`IYL` under `DD`/`FD`).
    #[inline]
    fn set_reg_idx<const IDX: u8>(&mut self, idx: u8, val: u8) {
        match idx & 7 {
            0 => self.b = val,
            1 => self.c = val,
            2 => self.d = val,
            3 => self.e = val,
            4 => match IDX {
                IDX_IX => self.set_ixh(val),
                IDX_IY => self.set_iyh(val),
                _ => self.h = val,
            },
            5 => match IDX {
                IDX_IX => self.set_ixl(val),
                IDX_IY => self.set_iyl(val),
                _ => self.l = val,
            },
            7 => self.a = val,
            _ => {}
        }
    }

    /// Compute `(HL)` or `(IX+d)` / `(IY+d)` effective address (fetching displacement `d` + 5 internal T-states for `IX`/`IY`, and updating `WZ`).
    #[inline]
    fn effective_hl_addr<const IDX: u8, B: BusZ80>(&mut self, bus: &mut B, cyc: &mut u8) -> u16 {
        if IDX == IDX_NONE {
            self.hl()
        } else {
            let disp = self.fetch_u8(bus, cyc) as i8;
            *cyc = cyc.wrapping_add(5);
            let addr = self
                .get_hl_idx::<IDX>()
                .wrapping_add(i16::from(disp) as u16);
            self.wz = addr;
            addr
        }
    }

    /// Evaluate Z80 condition code `cc` (`0=NZ, 1=Z, 2=NC, 3=C, 4=PO, 5=PE, 6=P, 7=M`).
    #[inline]
    const fn eval_cc(&self, cc: u8) -> bool {
        match cc & 7 {
            0 => (self.f & flags::Z) == 0,
            1 => (self.f & flags::Z) != 0,
            2 => (self.f & flags::C) == 0,
            3 => (self.f & flags::C) != 0,
            4 => (self.f & flags::PV) == 0,
            5 => (self.f & flags::PV) != 0,
            6 => (self.f & flags::S) == 0,
            _ => (self.f & flags::S) != 0,
        }
    }

    /// Execute one ALU operation `0..=7` (`ADD, ADC, SUB, SBC, AND, XOR, OR, CP`) on `A` and `val`.
    #[inline]
    fn exec_alu8(&mut self, alu_op: u8, val: u8) {
        match alu_op & 7 {
            0 => self.alu_add(val, 0),
            1 => self.alu_add(val, self.f & flags::C),
            2 => self.alu_sub(val, 0),
            3 => self.alu_sub(val, self.f & flags::C),
            4 => self.alu_and(val),
            5 => self.alu_xor(val),
            6 => self.alu_or(val),
            _ => self.alu_cp(val),
        }
    }

    // ---- Interrupt servicing ----

    fn service_nmi<B: BusZ80>(&mut self, bus: &mut B) -> u8 {
        self.nmi_pending = false;
        self.halted = false;
        self.iff1 = false;
        // IFF2 is intentionally preserved across NMI so RETN can restore IFF1.
        self.ei_delay = false;
        self.q = 0;
        self.q_modified = false;
        self.p_flag = false;

        let mut cyc = 5u8.wrapping_add(bus.m1_wait_states(self.pc));
        self.inc_r();
        self.push_u16(bus, self.pc, &mut cyc);
        self.pc = vectors::NMI;
        self.wz = vectors::NMI;
        self.cycles = self.cycles.wrapping_add(u64::from(cyc));
        cyc
    }

    fn service_int<B: BusZ80>(&mut self, bus: &mut B) -> u8 {
        self.halted = false;
        self.iff1 = false;
        self.iff2 = false;
        self.ei_delay = false;
        self.q = 0;
        self.q_modified = false;
        // NMOS Z80 quirk: if an interrupt is accepted right after LD A,I / LD A,R, P/V is reset.
        if self.p_flag {
            self.f &= !flags::PV;
            self.p_flag = false;
        }

        let mut cyc = 0u8;
        self.inc_r();
        let wait = bus.m1_wait_states(self.pc);
        let data = bus.read_irq_data();

        match self.im {
            InterruptMode::Mode1 => {
                cyc = cyc.wrapping_add(7 + wait);
                self.push_u16(bus, self.pc, &mut cyc);
                self.pc = vectors::IM1;
                self.wz = vectors::IM1;
            }
            InterruptMode::Mode2 => {
                cyc = cyc.wrapping_add(7 + wait);
                self.push_u16(bus, self.pc, &mut cyc);
                let vec_addr = (u16::from(self.i) << 8) | u16::from(data);
                let lo = self.mem_read(bus, vec_addr, &mut cyc);
                let hi = self.mem_read(bus, vec_addr.wrapping_add(1), &mut cyc);
                let target = u16::from_le_bytes([lo, hi]);
                self.pc = target;
                self.wz = target;
            }
            InterruptMode::Mode0 => {
                // INTACK adds 2 wait T-states over a regular 4-T M1 fetch (total 6 + wait).
                cyc = cyc.wrapping_add(6 + wait);
                match data {
                    // Most common IM 0 vectors: RST p (total 13T)
                    0xC7 | 0xCF | 0xD7 | 0xDF | 0xE7 | 0xEF | 0xF7 | 0xFF => {
                        cyc = cyc.wrapping_add(1);
                        self.push_u16(bus, self.pc, &mut cyc);
                        let target = u16::from(data & 0x38);
                        self.pc = target;
                        self.wz = target;
                    }
                    // CALL nn placed on bus (total 19T)
                    0xCD => {
                        let lo = bus.read_irq_data();
                        let hi = bus.read_irq_data();
                        cyc = cyc.wrapping_add(7);
                        let target = u16::from_le_bytes([lo, hi]);
                        self.push_u16(bus, self.pc, &mut cyc);
                        self.pc = target;
                        self.wz = target;
                    }
                    // JP nn placed on bus (total 12T)
                    0xC3 => {
                        let lo = bus.read_irq_data();
                        let hi = bus.read_irq_data();
                        cyc = cyc.wrapping_add(6);
                        let target = u16::from_le_bytes([lo, hi]);
                        self.pc = target;
                        self.wz = target;
                    }
                    // Any other 1-byte opcode injected on bus
                    other => {
                        self.exec_op::<IDX_NONE, B>(bus, other, 0, &mut cyc);
                    }
                }
            }
        }

        self.cycles = self.cycles.wrapping_add(u64::from(cyc));
        cyc
    }

    // ---- Main step entry point ----

    pub(crate) fn step_internal<B: BusZ80>(&mut self, bus: &mut B) -> u8 {
        let prefix_inhibit = self.prefix_inhibit;
        self.prefix_inhibit = false;

        // Hardware interrupts are checked at instruction boundaries (never between chained prefixes).
        if !prefix_inhibit {
            if self.nmi_pending {
                return self.service_nmi(bus);
            }
            if self.int_line && self.iff1 && !self.ei_delay {
                return self.service_int(bus);
            }
        }

        // Consume EI 1-instruction delay before running this instruction.
        self.ei_delay = false;

        // While HALTed with no pending interrupt, execute a 4-T-state NOP refresh cycle.
        if self.halted {
            self.q = 0;
            self.q_modified = false;
            self.p_flag = false;
            self.inc_r();
            let wait = bus.m1_wait_states(self.pc);
            let _ = bus.read_m1(self.pc);
            let cyc = 4 + wait;
            self.cycles = self.cycles.wrapping_add(u64::from(cyc));
            return cyc;
        }

        let prev_q = self.q;
        self.q = 0;
        self.q_modified = false;
        self.p_flag = false;

        let mut cyc = 0u8;
        let op = self.fetch_m1(bus, &mut cyc);

        match op {
            0xDD | 0xFD => {
                // Chained DD/FD/ED prefix: consume only the redundant prefix byte (4T),
                // zero Q, and defer interrupts until the following byte executes.
                let next = bus.peek_mem(self.pc);
                if matches!(next, 0xDD | 0xFD | 0xED) {
                    self.prefix_inhibit = true;
                } else {
                    let op2 = self.fetch_m1(bus, &mut cyc);
                    // A DD/FD prefix clears the Q latch before executing the prefixed opcode.
                    if op == 0xDD {
                        self.exec_op::<IDX_IX, B>(bus, op2, 0, &mut cyc);
                    } else {
                        self.exec_op::<IDX_IY, B>(bus, op2, 0, &mut cyc);
                    }
                }
            }
            0xED => {
                let op2 = self.fetch_m1(bus, &mut cyc);
                self.exec_ed(bus, op2, &mut cyc);
            }
            _ => {
                self.exec_op::<IDX_NONE, B>(bus, op, prev_q, &mut cyc);
            }
        }

        self.cycles = self.cycles.wrapping_add(u64::from(cyc));
        cyc
    }

    // ---- Unprefixed + DD/FD-specialized opcode decoder ----

    fn exec_op<const IDX: u8, B: BusZ80>(&mut self, bus: &mut B, op: u8, prev_q: u8, cyc: &mut u8) {
        match op {
            // ---- 0x00..=0x3F ----
            0x00 => {} // NOP

            // LD rr, nn
            0x01 | 0x11 | 0x21 | 0x31 => {
                let val = self.fetch_u16(bus, cyc);
                self.set_rp::<IDX>(op >> 4, val);
            }

            // LD (BC), A / LD (DE), A
            0x02 => {
                let addr = self.bc();
                self.mem_write(bus, addr, self.a, cyc);
                self.wz = (u16::from(self.a) << 8) | (addr.wrapping_add(1) & 0x00FF);
            }
            0x12 => {
                let addr = self.de();
                self.mem_write(bus, addr, self.a, cyc);
                self.wz = (u16::from(self.a) << 8) | (addr.wrapping_add(1) & 0x00FF);
            }

            // LD (nn), HL/IX/IY
            0x22 => {
                let addr = self.fetch_u16(bus, cyc);
                let [lo, hi] = self.get_hl_idx::<IDX>().to_le_bytes();
                self.mem_write(bus, addr, lo, cyc);
                self.mem_write(bus, addr.wrapping_add(1), hi, cyc);
                self.wz = addr.wrapping_add(1);
            }

            // LD (nn), A
            0x32 => {
                let addr = self.fetch_u16(bus, cyc);
                self.mem_write(bus, addr, self.a, cyc);
                self.wz = (u16::from(self.a) << 8) | (addr.wrapping_add(1) & 0x00FF);
            }

            // INC rr (flags unaffected)
            0x03 | 0x13 | 0x23 | 0x33 => {
                *cyc = cyc.wrapping_add(2);
                let rp = op >> 4;
                let v = self.get_rp::<IDX>(rp).wrapping_add(1);
                self.set_rp::<IDX>(rp, v);
            }

            // DEC rr (flags unaffected)
            0x0B | 0x1B | 0x2B | 0x3B => {
                *cyc = cyc.wrapping_add(2);
                let rp = op >> 4;
                let v = self.get_rp::<IDX>(rp).wrapping_sub(1);
                self.set_rp::<IDX>(rp, v);
            }

            // INC r / INC (HL) / INC (IX+d) / INC (IY+d)
            0x04 | 0x0C | 0x14 | 0x1C | 0x24 | 0x2C | 0x34 | 0x3C => {
                let r = (op >> 3) & 7;
                if r == 6 {
                    let addr = self.effective_hl_addr::<IDX, B>(bus, cyc);
                    let val = self.mem_read(bus, addr, cyc);
                    *cyc = cyc.wrapping_add(1);
                    let res = self.alu_inc8(val);
                    self.mem_write(bus, addr, res, cyc);
                } else {
                    let val = self.get_reg_idx::<IDX>(r);
                    let res = self.alu_inc8(val);
                    self.set_reg_idx::<IDX>(r, res);
                }
            }

            // DEC r / DEC (HL) / DEC (IX+d) / DEC (IY+d)
            0x05 | 0x0D | 0x15 | 0x1D | 0x25 | 0x2D | 0x35 | 0x3D => {
                let r = (op >> 3) & 7;
                if r == 6 {
                    let addr = self.effective_hl_addr::<IDX, B>(bus, cyc);
                    let val = self.mem_read(bus, addr, cyc);
                    *cyc = cyc.wrapping_add(1);
                    let res = self.alu_dec8(val);
                    self.mem_write(bus, addr, res, cyc);
                } else {
                    let val = self.get_reg_idx::<IDX>(r);
                    let res = self.alu_dec8(val);
                    self.set_reg_idx::<IDX>(r, res);
                }
            }

            // LD r, n / LD (HL), n / LD (IX+d), n / LD (IY+d), n
            0x06 | 0x0E | 0x16 | 0x1E | 0x26 | 0x2E | 0x36 | 0x3E => {
                let r = (op >> 3) & 7;
                if r == 6 {
                    if IDX == IDX_NONE {
                        let n = self.fetch_u8(bus, cyc);
                        let addr = self.hl();
                        self.mem_write(bus, addr, n, cyc);
                    } else {
                        let disp = self.fetch_u8(bus, cyc) as i8;
                        let n = self.fetch_u8(bus, cyc);
                        *cyc = cyc.wrapping_add(2);
                        let addr = self
                            .get_hl_idx::<IDX>()
                            .wrapping_add(i16::from(disp) as u16);
                        self.wz = addr;
                        self.mem_write(bus, addr, n, cyc);
                    }
                } else {
                    let n = self.fetch_u8(bus, cyc);
                    self.set_reg_idx::<IDX>(r, n);
                }
            }

            // Accumulator rotates & misc flag ops
            0x07 => self.alu_rlca(),
            0x0F => self.alu_rrca(),
            0x17 => self.alu_rla(),
            0x1F => self.alu_rra(),
            0x27 => self.alu_daa(),
            0x2F => self.alu_cpl(),
            0x37 => self.alu_scf(prev_q),
            0x3F => self.alu_ccf(prev_q),

            // EX AF, AF' (does NOT set Q)
            0x08 => {
                let cur = self.af();
                self.set_af(self.af_);
                self.af_ = cur;
            }

            // ADD HL/IX/IY, rr
            0x09 | 0x19 | 0x29 | 0x39 => {
                *cyc = cyc.wrapping_add(7);
                let dst = self.get_hl_idx::<IDX>();
                let src = self.get_rp::<IDX>(op >> 4);
                let res = self.alu_add16(dst, src);
                self.set_hl_idx::<IDX>(res);
            }

            // LD A, (BC) / LD A, (DE)
            0x0A => {
                let addr = self.bc();
                self.a = self.mem_read(bus, addr, cyc);
                self.wz = addr.wrapping_add(1);
            }
            0x1A => {
                let addr = self.de();
                self.a = self.mem_read(bus, addr, cyc);
                self.wz = addr.wrapping_add(1);
            }

            // LD HL/IX/IY, (nn)
            0x2A => {
                let addr = self.fetch_u16(bus, cyc);
                let lo = self.mem_read(bus, addr, cyc);
                let hi = self.mem_read(bus, addr.wrapping_add(1), cyc);
                self.set_hl_idx::<IDX>(u16::from_le_bytes([lo, hi]));
                self.wz = addr.wrapping_add(1);
            }

            // LD A, (nn)
            0x3A => {
                let addr = self.fetch_u16(bus, cyc);
                self.a = self.mem_read(bus, addr, cyc);
                self.wz = addr.wrapping_add(1);
            }

            // DJNZ e
            0x10 => {
                *cyc = cyc.wrapping_add(1);
                let disp = self.fetch_u8(bus, cyc) as i8;
                self.b = self.b.wrapping_sub(1);
                if self.b != 0 {
                    *cyc = cyc.wrapping_add(5);
                    self.pc = self.pc.wrapping_add(i16::from(disp) as u16);
                    self.wz = self.pc;
                }
            }

            // JR e
            0x18 => {
                let disp = self.fetch_u8(bus, cyc) as i8;
                *cyc = cyc.wrapping_add(5);
                self.pc = self.pc.wrapping_add(i16::from(disp) as u16);
                self.wz = self.pc;
            }

            // JR cc, e (NZ, Z, NC, C)
            0x20 | 0x28 | 0x30 | 0x38 => {
                let disp = self.fetch_u8(bus, cyc) as i8;
                let cc = (op >> 3) & 3;
                if self.eval_cc(cc) {
                    *cyc = cyc.wrapping_add(5);
                    self.pc = self.pc.wrapping_add(i16::from(disp) as u16);
                    self.wz = self.pc;
                }
            }

            // ---- 0x40..=0x7F: 8-bit loads & HALT ----
            0x76 => {
                self.halted = true;
            }

            0x40..=0x7F => {
                let dst = (op >> 3) & 7;
                let src = op & 7;
                if dst == 6 {
                    // LD (HL)/(IR+d), r — source is ALWAYS standard register (never IXH/IXL)
                    let addr = self.effective_hl_addr::<IDX, B>(bus, cyc);
                    let val = self.get_reg_std(src);
                    self.mem_write(bus, addr, val, cyc);
                } else if src == 6 {
                    // LD r, (HL)/(IR+d) — dest is ALWAYS standard register (never IXH/IXL)
                    let addr = self.effective_hl_addr::<IDX, B>(bus, cyc);
                    let val = self.mem_read(bus, addr, cyc);
                    self.set_reg_std(dst, val);
                } else {
                    // LD r, r' — H/L substitute with IXH/IXL/IYH/IYL under DD/FD
                    let val = self.get_reg_idx::<IDX>(src);
                    self.set_reg_idx::<IDX>(dst, val);
                }
            }

            // ---- 0x80..=0xBF: 8-bit ALU A, r / (HL) / (IX+d) / (IY+d) ----
            0x80..=0xBF => {
                let alu_op = (op >> 3) & 7;
                let src = op & 7;
                let val = if src == 6 {
                    let addr = self.effective_hl_addr::<IDX, B>(bus, cyc);
                    self.mem_read(bus, addr, cyc)
                } else {
                    self.get_reg_idx::<IDX>(src)
                };
                self.exec_alu8(alu_op, val);
            }

            // ---- 0xC0..=0xFF: Control flow, stack, I/O, prefixes ----

            // RET cc
            0xC0 | 0xC8 | 0xD0 | 0xD8 | 0xE0 | 0xE8 | 0xF0 | 0xF8 => {
                *cyc = cyc.wrapping_add(1);
                if self.eval_cc(op >> 3) {
                    let target = self.pop_u16(bus, cyc);
                    self.pc = target;
                    self.wz = target;
                }
            }

            // POP rr2 (BC, DE, HL/IX/IY, AF — POP AF does NOT set Q)
            0xC1 | 0xD1 | 0xE1 | 0xF1 => {
                let val = self.pop_u16(bus, cyc);
                self.set_rp2::<IDX>(op >> 4, val);
            }

            // JP cc, nn (WZ is always updated to nn)
            0xC2 | 0xCA | 0xD2 | 0xDA | 0xE2 | 0xEA | 0xF2 | 0xFA => {
                let target = self.fetch_u16(bus, cyc);
                self.wz = target;
                if self.eval_cc(op >> 3) {
                    self.pc = target;
                }
            }

            // JP nn
            0xC3 => {
                let target = self.fetch_u16(bus, cyc);
                self.wz = target;
                self.pc = target;
            }

            // CALL cc, nn (WZ is always updated to nn)
            0xC4 | 0xCC | 0xD4 | 0xDC | 0xE4 | 0xEC | 0xF4 | 0xFC => {
                let target = self.fetch_u16(bus, cyc);
                self.wz = target;
                if self.eval_cc(op >> 3) {
                    *cyc = cyc.wrapping_add(1);
                    self.push_u16(bus, self.pc, cyc);
                    self.pc = target;
                }
            }

            // PUSH rr2 (BC, DE, HL/IX/IY, AF)
            0xC5 | 0xD5 | 0xE5 | 0xF5 => {
                *cyc = cyc.wrapping_add(1);
                let val = self.get_rp2::<IDX>(op >> 4);
                self.push_u16(bus, val, cyc);
            }

            // ALU A, n
            0xC6 | 0xCE | 0xD6 | 0xDE | 0xE6 | 0xEE | 0xF6 | 0xFE => {
                let n = self.fetch_u8(bus, cyc);
                self.exec_alu8(op >> 3, n);
            }

            // RST p
            0xC7 | 0xCF | 0xD7 | 0xDF | 0xE7 | 0xEF | 0xF7 | 0xFF => {
                *cyc = cyc.wrapping_add(1);
                self.push_u16(bus, self.pc, cyc);
                let target = u16::from(op & 0x38);
                self.pc = target;
                self.wz = target;
            }

            // RET
            0xC9 => {
                let target = self.pop_u16(bus, cyc);
                self.pc = target;
                self.wz = target;
            }

            // CB prefix (or DDCB / FDCB when IDX != 0)
            0xCB => {
                if IDX == IDX_NONE {
                    self.exec_cb(bus, cyc);
                } else {
                    self.exec_indexed_cb::<IDX, B>(bus, cyc);
                }
            }

            // CALL nn
            0xCD => {
                let target = self.fetch_u16(bus, cyc);
                *cyc = cyc.wrapping_add(1);
                self.push_u16(bus, self.pc, cyc);
                self.pc = target;
                self.wz = target;
            }

            // OUT (n), A
            0xD3 => {
                let n = self.fetch_u8(bus, cyc);
                let port = (u16::from(self.a) << 8) | u16::from(n);
                self.io_write(bus, port, self.a, cyc);
                self.wz = (u16::from(self.a) << 8) | u16::from(n.wrapping_add(1));
            }

            // EXX
            0xD9 => {
                let bc = self.bc();
                let de = self.de();
                let hl = self.hl();
                self.set_bc(self.bc_);
                self.set_de(self.de_);
                self.set_hl(self.hl_);
                self.bc_ = bc;
                self.de_ = de;
                self.hl_ = hl;
            }

            // IN A, (n)
            0xDB => {
                let n = self.fetch_u8(bus, cyc);
                let port = (u16::from(self.a) << 8) | u16::from(n);
                self.wz = port.wrapping_add(1);
                self.a = self.io_read(bus, port, cyc);
            }

            // EX (SP), HL/IX/IY
            0xE3 => {
                let sp = self.sp;
                let lo = self.mem_read(bus, sp, cyc);
                let hi = self.mem_read(bus, sp.wrapping_add(1), cyc);
                *cyc = cyc.wrapping_add(1);
                let [old_lo, old_hi] = self.get_hl_idx::<IDX>().to_le_bytes();
                self.mem_write(bus, sp.wrapping_add(1), old_hi, cyc);
                self.mem_write(bus, sp, old_lo, cyc);
                *cyc = cyc.wrapping_add(2);
                let new_val = u16::from_le_bytes([lo, hi]);
                self.set_hl_idx::<IDX>(new_val);
                self.wz = new_val;
            }

            // JP (HL) / JP (IX) / JP (IY) (does NOT touch WZ)
            0xE9 => {
                self.pc = self.get_hl_idx::<IDX>();
            }

            // EX DE, HL (never substituted by IX/IY even under DD/FD)
            0xEB => {
                let de = self.de();
                let hl = self.hl();
                self.set_de(hl);
                self.set_hl(de);
            }

            // DI
            0xF3 => {
                self.iff1 = false;
                self.iff2 = false;
            }

            // LD SP, HL/IX/IY
            0xF9 => {
                *cyc = cyc.wrapping_add(2);
                self.sp = self.get_hl_idx::<IDX>();
            }

            // EI
            0xFB => {
                self.iff1 = true;
                self.iff2 = true;
                self.ei_delay = true;
            }

            // DD / ED / FD are dispatched in step_internal (only reachable if injected in IM 0)
            0xDD | 0xED | 0xFD => {}
        }
    }

    // ---- CB prefix (`0xCB 0x00..=0xFF`) ----

    fn exec_cb<B: BusZ80>(&mut self, bus: &mut B, cyc: &mut u8) {
        let op = self.fetch_m1(bus, cyc);
        let group = op >> 6;
        let y = (op >> 3) & 7;
        let reg = op & 7;

        if reg == 6 {
            let addr = self.hl();
            let val = self.mem_read(bus, addr, cyc);
            *cyc = cyc.wrapping_add(1);
            match group {
                0 => {
                    let res = self.cb_rot_shift(y, val);
                    self.mem_write(bus, addr, res, cyc);
                }
                1 => {
                    self.cb_bit(y, val, (self.wz >> 8) as u8);
                }
                2 => {
                    self.mem_write(bus, addr, val & !(1u8 << y), cyc);
                }
                _ => {
                    self.mem_write(bus, addr, val | (1u8 << y), cyc);
                }
            }
        } else {
            let val = self.get_reg_std(reg);
            match group {
                0 => {
                    let res = self.cb_rot_shift(y, val);
                    self.set_reg_std(reg, res);
                }
                1 => {
                    self.cb_bit(y, val, val);
                }
                2 => {
                    self.set_reg_std(reg, val & !(1u8 << y));
                }
                _ => {
                    self.set_reg_std(reg, val | (1u8 << y));
                }
            }
        }
    }

    // ---- DDCB / FDCB prefix (`DD/FD CB d op`) ----

    fn exec_indexed_cb<const IDX: u8, B: BusZ80>(&mut self, bus: &mut B, cyc: &mut u8) {
        // Displacement and opcode byte are normal memory reads (NOT M1 fetches: R does not increment).
        let disp = self.fetch_u8(bus, cyc) as i8;
        let op = self.fetch_u8(bus, cyc);
        *cyc = cyc.wrapping_add(2);

        let addr = self
            .get_hl_idx::<IDX>()
            .wrapping_add(i16::from(disp) as u16);
        self.wz = addr;

        let group = op >> 6;
        let y = (op >> 3) & 7;
        let reg = op & 7;

        let val = self.mem_read(bus, addr, cyc);
        *cyc = cyc.wrapping_add(1);

        match group {
            0 => {
                // Rotate/shift (IR+d), with undocumented register copy when reg != 6
                let res = self.cb_rot_shift(y, val);
                self.mem_write(bus, addr, res, cyc);
                if reg != 6 {
                    self.set_reg_std(reg, res);
                }
            }
            1 => {
                // BIT y, (IR+d) (all reg values 0..=7 behave identically, XY from WZ >> 8)
                self.cb_bit(y, val, (self.wz >> 8) as u8);
            }
            2 => {
                // RES y, (IR+d) (+ undocumented register copy when reg != 6)
                let res = val & !(1u8 << y);
                self.mem_write(bus, addr, res, cyc);
                if reg != 6 {
                    self.set_reg_std(reg, res);
                }
            }
            _ => {
                // SET y, (IR+d) (+ undocumented register copy when reg != 6)
                let res = val | (1u8 << y);
                self.mem_write(bus, addr, res, cyc);
                if reg != 6 {
                    self.set_reg_std(reg, res);
                }
            }
        }
    }

    // ---- ED prefix (`0xED 0x00..=0xFF`) ----

    fn exec_ed<B: BusZ80>(&mut self, bus: &mut B, op: u8, cyc: &mut u8) {
        match op {
            // IN r, (C) and undocumented IN (C) / IN F, (C) (0x70)
            0x40 | 0x48 | 0x50 | 0x58 | 0x60 | 0x68 | 0x70 | 0x78 => {
                let port = self.bc();
                self.wz = port.wrapping_add(1);
                let val = self.io_read(bus, port, cyc);
                let reg = (op >> 3) & 7;
                if reg != 6 {
                    self.set_reg_std(reg, val);
                }
                let f = SZXYP_TABLE[usize::from(val)] | (self.f & flags::C);
                self.write_flags(f);
            }

            // OUT (C), r and undocumented OUT (C), 0 (0x71 on NMOS Z80A)
            0x41 | 0x49 | 0x51 | 0x59 | 0x61 | 0x69 | 0x71 | 0x79 => {
                let port = self.bc();
                self.wz = port.wrapping_add(1);
                let reg = (op >> 3) & 7;
                let val = if reg == 6 { 0 } else { self.get_reg_std(reg) };
                self.io_write(bus, port, val, cyc);
            }

            // SBC HL, rr
            0x42 | 0x52 | 0x62 | 0x72 => {
                *cyc = cyc.wrapping_add(7);
                let val = self.get_rp::<IDX_NONE>(op >> 4);
                self.alu_sbc16(val);
            }

            // ADC HL, rr
            0x4A | 0x5A | 0x6A | 0x7A => {
                *cyc = cyc.wrapping_add(7);
                let val = self.get_rp::<IDX_NONE>(op >> 4);
                self.alu_adc16(val);
            }

            // LD (nn), rr (including undocumented duplicate 0x63 for HL)
            0x43 | 0x53 | 0x63 | 0x73 => {
                let addr = self.fetch_u16(bus, cyc);
                let [lo, hi] = self.get_rp::<IDX_NONE>(op >> 4).to_le_bytes();
                self.mem_write(bus, addr, lo, cyc);
                self.mem_write(bus, addr.wrapping_add(1), hi, cyc);
                self.wz = addr.wrapping_add(1);
            }

            // LD rr, (nn) (including undocumented duplicate 0x6B for HL)
            0x4B | 0x5B | 0x6B | 0x7B => {
                let addr = self.fetch_u16(bus, cyc);
                let lo = self.mem_read(bus, addr, cyc);
                let hi = self.mem_read(bus, addr.wrapping_add(1), cyc);
                self.set_rp::<IDX_NONE>(op >> 4, u16::from_le_bytes([lo, hi]));
                self.wz = addr.wrapping_add(1);
            }

            // NEG (official 0x44 + 7 undocumented mirrors)
            0x44 | 0x4C | 0x54 | 0x5C | 0x64 | 0x6C | 0x74 | 0x7C => {
                self.alu_neg();
            }

            // RETN (0x45 + 6 undocumented mirrors) and RETI (0x4D; copies IFF2 -> IFF1 on Z80 silicon)
            0x45 | 0x4D | 0x55 | 0x5D | 0x65 | 0x6D | 0x75 | 0x7D => {
                self.iff1 = self.iff2;
                let target = self.pop_u16(bus, cyc);
                self.pc = target;
                self.wz = target;
            }

            // IM 0 / IM 1 / IM 2 (official + undocumented mirrors)
            0x46 | 0x4E | 0x66 | 0x6E => self.im = InterruptMode::Mode0,
            0x56 | 0x76 => self.im = InterruptMode::Mode1,
            0x5E | 0x7E => self.im = InterruptMode::Mode2,

            // LD I, A / LD R, A
            0x47 => {
                *cyc = cyc.wrapping_add(1);
                self.i = self.a;
            }
            0x4F => {
                *cyc = cyc.wrapping_add(1);
                self.r = self.a;
            }

            // LD A, I / LD A, R (P/V = IFF2, sets p_flag for NMOS interrupt quirk)
            0x57 => {
                *cyc = cyc.wrapping_add(1);
                self.a = self.i;
                let mut f = SZXY_TABLE[usize::from(self.a)] | (self.f & flags::C);
                if self.iff2 {
                    f |= flags::PV;
                }
                self.write_flags(f);
                self.p_flag = true;
            }
            0x5F => {
                *cyc = cyc.wrapping_add(1);
                self.a = self.r;
                let mut f = SZXY_TABLE[usize::from(self.a)] | (self.f & flags::C);
                if self.iff2 {
                    f |= flags::PV;
                }
                self.write_flags(f);
                self.p_flag = true;
            }

            // RRD
            0x67 => {
                let hl = self.hl();
                self.wz = hl.wrapping_add(1);
                let m = self.mem_read(bus, hl, cyc);
                *cyc = cyc.wrapping_add(4);
                let new_m = (m >> 4) | ((self.a & 0x0F) << 4);
                self.a = (self.a & 0xF0) | (m & 0x0F);
                self.mem_write(bus, hl, new_m, cyc);
                let f = SZXYP_TABLE[usize::from(self.a)] | (self.f & flags::C);
                self.write_flags(f);
            }

            // RLD
            0x6F => {
                let hl = self.hl();
                self.wz = hl.wrapping_add(1);
                let m = self.mem_read(bus, hl, cyc);
                *cyc = cyc.wrapping_add(4);
                let new_m = (m << 4) | (self.a & 0x0F);
                self.a = (self.a & 0xF0) | (m >> 4);
                self.mem_write(bus, hl, new_m, cyc);
                let f = SZXYP_TABLE[usize::from(self.a)] | (self.f & flags::C);
                self.write_flags(f);
            }

            // ---- Block transfer: LDI / LDD / LDIR / LDDR ----
            0xA0 => self.exec_block_ld(bus, 1, false, cyc),
            0xA8 => self.exec_block_ld(bus, -1, false, cyc),
            0xB0 => self.exec_block_ld(bus, 1, true, cyc),
            0xB8 => self.exec_block_ld(bus, -1, true, cyc),

            // ---- Block compare: CPI / CPD / CPIR / CPDR ----
            0xA1 => self.exec_block_cp(bus, 1, false, cyc),
            0xA9 => self.exec_block_cp(bus, -1, false, cyc),
            0xB1 => self.exec_block_cp(bus, 1, true, cyc),
            0xB9 => self.exec_block_cp(bus, -1, true, cyc),

            // ---- Block I/O input: INI / IND / INIR / INDR ----
            0xA2 => self.exec_block_in(bus, 1, false, cyc),
            0xAA => self.exec_block_in(bus, -1, false, cyc),
            0xB2 => self.exec_block_in(bus, 1, true, cyc),
            0xBA => self.exec_block_in(bus, -1, true, cyc),

            // ---- Block I/O output: OUTI / OUTD / OTIR / OTDR ----
            0xA3 => self.exec_block_out(bus, 1, false, cyc),
            0xAB => self.exec_block_out(bus, -1, false, cyc),
            0xB3 => self.exec_block_out(bus, 1, true, cyc),
            0xBB => self.exec_block_out(bus, -1, true, cyc),

            // All other ED opcodes are undocumented 8-T-state NOPs.
            _ => {}
        }
    }

    #[inline]
    fn exec_block_ld<B: BusZ80>(&mut self, bus: &mut B, delta: i16, repeat: bool, cyc: &mut u8) {
        let hl = self.hl();
        let de = self.de();
        let val = self.mem_read(bus, hl, cyc);
        self.mem_write(bus, de, val, cyc);
        *cyc = cyc.wrapping_add(2);

        self.set_hl(hl.wrapping_add(delta as u16));
        self.set_de(de.wrapping_add(delta as u16));
        let bc = self.bc().wrapping_sub(1);
        self.set_bc(bc);

        let n = val.wrapping_add(self.a);
        let mut f = self.f & (flags::S | flags::Z | flags::C);
        if bc != 0 {
            f |= flags::PV;
        }
        if (n & 0x08) != 0 {
            f |= flags::X;
        }
        if (n & 0x02) != 0 {
            f |= flags::Y;
        }

        if repeat && bc != 0 {
            *cyc = cyc.wrapping_add(5);
            self.pc = self.pc.wrapping_sub(2);
            self.wz = self.pc.wrapping_add(1);
            // Repeating M-cycle leaks PC[13,11] into Y/X flags on real Z80 silicon.
            f = (f & !flags::XY) | (((self.pc >> 8) as u8) & flags::XY);
        }

        self.write_flags(f);
    }

    #[inline]
    fn exec_block_cp<B: BusZ80>(&mut self, bus: &mut B, delta: i16, repeat: bool, cyc: &mut u8) {
        let hl = self.hl();
        let val = self.mem_read(bus, hl, cyc);
        *cyc = cyc.wrapping_add(5);

        let a = self.a;
        let res = a.wrapping_sub(val);
        let half_borrow = (a & 0x0F) < (val & 0x0F);

        self.set_hl(hl.wrapping_add(delta as u16));
        let bc = self.bc().wrapping_sub(1);
        self.set_bc(bc);
        self.wz = self.wz.wrapping_add(delta as u16);

        let n = res.wrapping_sub(u8::from(half_borrow));
        let mut f = (self.f & flags::C) | flags::N | (res & flags::S);
        if res == 0 {
            f |= flags::Z;
        }
        if half_borrow {
            f |= flags::H;
        }
        if bc != 0 {
            f |= flags::PV;
        }
        if (n & 0x08) != 0 {
            f |= flags::X;
        }
        if (n & 0x02) != 0 {
            f |= flags::Y;
        }

        if repeat && bc != 0 && res != 0 {
            *cyc = cyc.wrapping_add(5);
            self.pc = self.pc.wrapping_sub(2);
            self.wz = self.pc.wrapping_add(1);
            f = (f & !flags::XY) | (((self.pc >> 8) as u8) & flags::XY);
        }

        self.write_flags(f);
    }

    #[inline]
    fn exec_block_in<B: BusZ80>(&mut self, bus: &mut B, delta: i16, repeat: bool, cyc: &mut u8) {
        *cyc = cyc.wrapping_add(1);
        let old_bc = self.bc();
        let val = self.io_read(bus, old_bc, cyc);
        let new_b = self.b.wrapping_sub(1);
        self.b = new_b;
        let hl = self.hl();
        self.mem_write(bus, hl, val, cyc);
        self.set_hl(hl.wrapping_add(delta as u16));
        self.wz = old_bc.wrapping_add(delta as u16);

        let c_adj = self.c.wrapping_add(delta as u8);
        let k = u16::from(val) + u16::from(c_adj);
        self.finish_block_io_flags(val, new_b, k, repeat, cyc);
    }

    #[inline]
    fn exec_block_out<B: BusZ80>(&mut self, bus: &mut B, delta: i16, repeat: bool, cyc: &mut u8) {
        *cyc = cyc.wrapping_add(1);
        let hl = self.hl();
        let val = self.mem_read(bus, hl, cyc);
        let new_b = self.b.wrapping_sub(1);
        self.b = new_b;
        let new_bc = self.bc();
        self.io_write(bus, new_bc, val, cyc);
        let new_hl = hl.wrapping_add(delta as u16);
        self.set_hl(new_hl);
        self.wz = new_bc.wrapping_add(delta as u16);

        let k = u16::from(val) + u16::from(new_hl as u8);
        self.finish_block_io_flags(val, new_b, k, repeat, cyc);
    }

    /// Compute exact documented and undocumented flags for `INI`/`IND`/`OUTI`/`OUTD`
    /// and their repeating counterparts `INIR`/`INDR`/`OTIR`/`OTDR`.
    #[inline]
    fn finish_block_io_flags(&mut self, val: u8, new_b: u8, k: u16, repeat: bool, cyc: &mut u8) {
        let carry = k > 0xFF;
        let neg = (val & 0x80) != 0;
        let mut f = SZXY_TABLE[usize::from(new_b)];
        if neg {
            f |= flags::N;
        }
        if carry {
            f |= flags::C | flags::H;
        }
        f |= parity_flag(((k as u8) & 7) ^ new_b);

        if repeat && new_b != 0 {
            *cyc = cyc.wrapping_add(5);
            self.pc = self.pc.wrapping_sub(2);
            self.wz = self.pc.wrapping_add(1);

            // Non-terminating repeat M-cycle overwrites Y/X from PC high byte and folds
            // the intermediate B adjustment into H and P/V on real Z80 silicon.
            f = (f & !(flags::XY | flags::H | flags::PV)) | (((self.pc >> 8) as u8) & flags::XY);
            let b_adj = if carry {
                if neg {
                    if (new_b & 0x0F) == 0x00 {
                        f |= flags::H;
                    }
                    new_b.wrapping_sub(1)
                } else {
                    if (new_b & 0x0F) == 0x0F {
                        f |= flags::H;
                    }
                    new_b.wrapping_add(1)
                }
            } else {
                new_b
            };
            f |= parity_flag(((k as u8) & 7) ^ new_b ^ (b_adj & 7));
        }

        self.write_flags(f);
    }
}
