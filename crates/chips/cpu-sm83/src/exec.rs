// SPDX-License-Identifier: MIT
//! Clean-room Sharp SM83 instruction fetch, decode, M-cycle bus execution,
//! `HALT`/`STOP`/CGB speed-switch handling, and 5-M-cycle interrupt dispatch.
//!
//! Every single M-cycle invokes exactly one bus operation (`read_opcode`, `read`,
//! `write`, or `tick_internal`) in exact hardware sequence.

use crate::{flags, interrupts, vectors, BusSm83, CpuSm83, StopOutcome, T_CYCLES_PER_M_CYCLE};

impl CpuSm83 {
    // ---- Per-M-cycle primitive helpers ----

    #[inline]
    fn tick_m<B: BusSm83>(&mut self, bus: &mut B, m_cycles: &mut u8) {
        bus.tick_internal();
        *m_cycles += 1;
    }

    #[inline]
    fn mem_read<B: BusSm83>(&mut self, bus: &mut B, addr: u16, m_cycles: &mut u8) -> u8 {
        let val = bus.read(addr);
        *m_cycles += 1;
        val
    }

    #[inline]
    fn mem_write<B: BusSm83>(&mut self, bus: &mut B, addr: u16, val: u8, m_cycles: &mut u8) {
        bus.write(addr, val);
        *m_cycles += 1;
    }

    #[inline]
    fn fetch_opcode<B: BusSm83>(&mut self, bus: &mut B, m_cycles: &mut u8) -> u8 {
        let addr = self.pc;
        let op = bus.read_opcode(addr);
        *m_cycles += 1;
        if self.halt_bug {
            self.halt_bug = false;
        } else {
            self.pc = addr.wrapping_add(1);
        }
        op
    }

    #[inline]
    fn fetch_u8<B: BusSm83>(&mut self, bus: &mut B, m_cycles: &mut u8) -> u8 {
        let addr = self.pc;
        self.pc = addr.wrapping_add(1);
        self.mem_read(bus, addr, m_cycles)
    }

    #[inline]
    fn fetch_u16<B: BusSm83>(&mut self, bus: &mut B, m_cycles: &mut u8) -> u16 {
        let lo = self.fetch_u8(bus, m_cycles);
        let hi = self.fetch_u8(bus, m_cycles);
        u16::from_le_bytes([lo, hi])
    }

    // ---- Register index accessors ----

    #[inline]
    fn read_r8<B: BusSm83>(&mut self, bus: &mut B, idx: u8, m_cycles: &mut u8) -> u8 {
        match idx {
            0 => self.b,
            1 => self.c,
            2 => self.d,
            3 => self.e,
            4 => self.h,
            5 => self.l,
            6 => {
                let hl = self.hl();
                self.mem_read(bus, hl, m_cycles)
            }
            _ => self.a,
        }
    }

    #[inline]
    fn write_r8<B: BusSm83>(&mut self, bus: &mut B, idx: u8, val: u8, m_cycles: &mut u8) {
        match idx {
            0 => self.b = val,
            1 => self.c = val,
            2 => self.d = val,
            3 => self.e = val,
            4 => self.h = val,
            5 => self.l = val,
            6 => {
                let hl = self.hl();
                self.mem_write(bus, hl, val, m_cycles);
            }
            _ => self.a = val,
        }
    }

    #[inline]
    const fn eval_cc(&self, cc: u8) -> bool {
        match cc {
            0 => (self.f & flags::Z) == 0, // NZ
            1 => (self.f & flags::Z) != 0, // Z
            2 => (self.f & flags::C) == 0, // NC
            _ => (self.f & flags::C) != 0, // C
        }
    }

    // ---- Stack helpers (exact SM83 M-cycle order) ----

    /// Push 16-bit value: internal M-cycle, then write high byte (`SP-1`), then low byte (`SP-2`).
    #[inline]
    fn push_u16_with_delay<B: BusSm83>(&mut self, bus: &mut B, val: u16, m_cycles: &mut u8) {
        let [lo, hi] = val.to_le_bytes();
        bus.on_idu_access(self.sp);
        self.tick_m(bus, m_cycles);
        self.sp = self.sp.wrapping_sub(1);
        self.mem_write(bus, self.sp, hi, m_cycles);
        self.sp = self.sp.wrapping_sub(1);
        self.mem_write(bus, self.sp, lo, m_cycles);
    }

    /// Pop 16-bit value: read low byte (`SP`), read high byte (`SP+1`).
    #[inline]
    fn pop_u16<B: BusSm83>(&mut self, bus: &mut B, m_cycles: &mut u8) -> u16 {
        bus.on_idu_access(self.sp);
        let lo = self.mem_read(bus, self.sp, m_cycles);
        self.sp = self.sp.wrapping_add(1);
        bus.on_idu_access(self.sp);
        let hi = self.mem_read(bus, self.sp, m_cycles);
        self.sp = self.sp.wrapping_add(1);
        u16::from_le_bytes([lo, hi])
    }

    // ---- 5-M-cycle hardware interrupt dispatch (with IE-push cancel/re-prioritize quirk) ----

    fn dispatch_interrupt<B: BusSm83>(&mut self, bus: &mut B) -> u8 {
        let mut m = 0u8;
        self.ime = false;
        self.ei_delay = false;
        self.halted = false;
        self.halt_bug = false;

        // M1 & M2: two internal wait M-cycles (cancelled opcode fetch + SP pre-decrement setup).
        self.tick_m(bus, &mut m);
        bus.on_idu_access(self.sp);
        self.tick_m(bus, &mut m);

        // M3: push upper PC byte to SP - 1.
        let [pc_lo, pc_hi] = self.pc.to_le_bytes();
        self.sp = self.sp.wrapping_sub(1);
        self.mem_write(bus, self.sp, pc_hi, &mut m);

        // Hardware IE-push quirk: sample IE & IF *after* writing PC high byte (M3) and
        // *before* writing PC low byte (M4). If SP was 0x0000, M3 wrote to IE ($FFFF),
        // which can cancel the interrupt (jumping to $0000 without clearing IF) or
        // switch to a different pending interrupt bit. Writing $FFFF during M4 (SP == 0x0001)
        // happens too late to affect this dispatch.
        let active = bus.pending_interrupts() & interrupts::ALL;
        let vector = if active != 0 {
            let bit = active.trailing_zeros() as u8;
            bus.acknowledge_interrupt(bit);
            interrupts::vector_for_bit(bit)
        } else {
            vectors::CANCELLED
        };

        // M4: push lower PC byte to SP - 1 (always executes even if cancelled).
        self.sp = self.sp.wrapping_sub(1);
        self.mem_write(bus, self.sp, pc_lo, &mut m);

        // M5: load target vector into PC during final internal M-cycle.
        self.pc = vector;
        self.tick_m(bus, &mut m);

        self.cycles = self
            .cycles
            .wrapping_add(u64::from(m) * u64::from(T_CYCLES_PER_M_CYCLE));
        m
    }

    // ---- Main step entry point (returns M-cycles executed) ----

    pub(crate) fn step_internal<B: BusSm83>(&mut self, bus: &mut B) -> u8 {
        // 1. Locked up by an illegal opcode: stall 1 M-cycle until reset.
        if self.jammed {
            bus.tick_internal();
            self.cycles = self.cycles.wrapping_add(u64::from(T_CYCLES_PER_M_CYCLE));
            return 1;
        }

        // 2. CGB double-speed switch stabilization stall (~2050 M-cycles, 1 M-cycle per step).
        if self.speed_switch_remaining > 0 {
            bus.tick_internal();
            self.speed_switch_remaining -= 1;
            self.cycles = self.cycles.wrapping_add(u64::from(T_CYCLES_PER_M_CYCLE));
            if self.speed_switch_remaining == 0 {
                self.double_speed = !self.double_speed;
                bus.on_speed_changed(self.double_speed);
            }
            return 1;
        }

        // 3. Low-power STOP mode: remain stopped until a wake signal (e.g. joypad button press).
        if self.stopped {
            if bus.stop_wake_requested() {
                self.stopped = false;
            } else {
                bus.tick_internal();
                self.cycles = self.cycles.wrapping_add(u64::from(T_CYCLES_PER_M_CYCLE));
                return 1;
            }
        }

        // 4. HALT mode & pending maskable interrupt dispatch.
        let pending = bus.pending_interrupts() & interrupts::ALL;
        if self.halted {
            if pending != 0 {
                self.halted = false;
                if self.ime {
                    return self.dispatch_interrupt(bus);
                }
                // IME == 0: wake from HALT and immediately fetch the next instruction below.
            } else {
                bus.tick_internal();
                self.cycles = self.cycles.wrapping_add(u64::from(T_CYCLES_PER_M_CYCLE));
                return 1;
            }
        } else if self.ime && pending != 0 {
            return self.dispatch_interrupt(bus);
        }

        // 5. Capture pending EI promotion before executing the current instruction.
        //    An EI executed on the previous instruction enables IME after *this*
        //    instruction finishes (unless cancelled by DI).
        let promote_ime = self.ei_delay;
        self.ei_delay = false;

        let mut m = 0u8;
        let opcode = self.fetch_opcode(bus, &mut m);
        self.execute_main(bus, opcode, promote_ime, &mut m);

        // Apply delayed EI -> IME promotion (DI explicitly suppresses promotion;
        // HALT handles EI; HALT directly inside execute_main).
        if promote_ime && opcode != 0xF3 && opcode != 0x76 {
            self.ime = true;
        }

        self.cycles = self
            .cycles
            .wrapping_add(u64::from(m) * u64::from(T_CYCLES_PER_M_CYCLE));
        m
    }

    // ---- Base 256-opcode execution ----

    fn execute_main<B: BusSm83>(&mut self, bus: &mut B, opcode: u8, promote_ime: bool, m: &mut u8) {
        match opcode {
            // 0x00: NOP
            0x00 => {}

            // 0x01 / 0x11 / 0x21 / 0x31: LD rr, u16
            0x01 => {
                let v = self.fetch_u16(bus, m);
                self.set_bc(v);
            }
            0x11 => {
                let v = self.fetch_u16(bus, m);
                self.set_de(v);
            }
            0x21 => {
                let v = self.fetch_u16(bus, m);
                self.set_hl(v);
            }
            0x31 => {
                self.sp = self.fetch_u16(bus, m);
            }

            // 0x02 / 0x12 / 0x22 / 0x32: LD (BC/DE/HL+/HL-), A
            0x02 => {
                let addr = self.bc();
                self.mem_write(bus, addr, self.a, m);
            }
            0x12 => {
                let addr = self.de();
                self.mem_write(bus, addr, self.a, m);
            }
            0x22 => {
                let hl = self.hl();
                bus.on_idu_access(hl);
                self.set_hl(hl.wrapping_add(1));
                self.mem_write(bus, hl, self.a, m);
            }
            0x32 => {
                let hl = self.hl();
                bus.on_idu_access(hl);
                self.set_hl(hl.wrapping_sub(1));
                self.mem_write(bus, hl, self.a, m);
            }

            // 0x0A / 0x1A / 0x2A / 0x3A: LD A, (BC/DE/HL+/HL-)
            0x0A => {
                let addr = self.bc();
                self.a = self.mem_read(bus, addr, m);
            }
            0x1A => {
                let addr = self.de();
                self.a = self.mem_read(bus, addr, m);
            }
            0x2A => {
                let hl = self.hl();
                bus.on_idu_access(hl);
                self.set_hl(hl.wrapping_add(1));
                self.a = self.mem_read(bus, hl, m);
            }
            0x3A => {
                let hl = self.hl();
                bus.on_idu_access(hl);
                self.set_hl(hl.wrapping_sub(1));
                self.a = self.mem_read(bus, hl, m);
            }

            // 0x08: LD (u16), SP
            0x08 => {
                let addr = self.fetch_u16(bus, m);
                let [lo, hi] = self.sp.to_le_bytes();
                self.mem_write(bus, addr, lo, m);
                self.mem_write(bus, addr.wrapping_add(1), hi, m);
            }

            // 0x03 / 0x13 / 0x23 / 0x33: INC rr
            0x03 => {
                let v = self.bc();
                bus.on_idu_access(v);
                self.set_bc(v.wrapping_add(1));
                self.tick_m(bus, m);
            }
            0x13 => {
                let v = self.de();
                bus.on_idu_access(v);
                self.set_de(v.wrapping_add(1));
                self.tick_m(bus, m);
            }
            0x23 => {
                let v = self.hl();
                bus.on_idu_access(v);
                self.set_hl(v.wrapping_add(1));
                self.tick_m(bus, m);
            }
            0x33 => {
                let v = self.sp;
                bus.on_idu_access(v);
                self.sp = v.wrapping_add(1);
                self.tick_m(bus, m);
            }

            // 0x0B / 0x1B / 0x2B / 0x3B: DEC rr
            0x0B => {
                let v = self.bc();
                bus.on_idu_access(v);
                self.set_bc(v.wrapping_sub(1));
                self.tick_m(bus, m);
            }
            0x1B => {
                let v = self.de();
                bus.on_idu_access(v);
                self.set_de(v.wrapping_sub(1));
                self.tick_m(bus, m);
            }
            0x2B => {
                let v = self.hl();
                bus.on_idu_access(v);
                self.set_hl(v.wrapping_sub(1));
                self.tick_m(bus, m);
            }
            0x3B => {
                let v = self.sp;
                bus.on_idu_access(v);
                self.sp = v.wrapping_sub(1);
                self.tick_m(bus, m);
            }

            // INC r / INC (HL)
            0x04 | 0x0C | 0x14 | 0x1C | 0x24 | 0x2C | 0x34 | 0x3C => {
                let idx = (opcode >> 3) & 7;
                let v = self.read_r8(bus, idx, m);
                let res = self.alu_inc8(v);
                self.write_r8(bus, idx, res, m);
            }

            // DEC r / DEC (HL)
            0x05 | 0x0D | 0x15 | 0x1D | 0x25 | 0x2D | 0x35 | 0x3D => {
                let idx = (opcode >> 3) & 7;
                let v = self.read_r8(bus, idx, m);
                let res = self.alu_dec8(v);
                self.write_r8(bus, idx, res, m);
            }

            // LD r, u8 / LD (HL), u8
            0x06 | 0x0E | 0x16 | 0x1E | 0x26 | 0x2E | 0x36 | 0x3E => {
                let idx = (opcode >> 3) & 7;
                let val = self.fetch_u8(bus, m);
                self.write_r8(bus, idx, val, m);
            }

            // Accumulator rotates
            0x07 => self.alu_rlca(),
            0x0F => self.alu_rrca(),
            0x17 => self.alu_rla(),
            0x1F => self.alu_rra(),

            // 0x09 / 0x19 / 0x29 / 0x39: ADD HL, rr
            0x09 => {
                self.alu_add_hl(self.bc());
                self.tick_m(bus, m);
            }
            0x19 => {
                self.alu_add_hl(self.de());
                self.tick_m(bus, m);
            }
            0x29 => {
                self.alu_add_hl(self.hl());
                self.tick_m(bus, m);
            }
            0x39 => {
                self.alu_add_hl(self.sp);
                self.tick_m(bus, m);
            }

            // 0x10: STOP (negotiates DMG STOP vs CGB KEY1 double-speed switch via BusSm83)
            0x10 => {
                let pending = bus.pending_interrupts() & interrupts::ALL;
                match bus.on_stop(self.double_speed, pending) {
                    StopOutcome::EnterStop => {
                        self.stopped = true;
                    }
                    StopOutcome::EnterStopSkipByte => {
                        self.pc = self.pc.wrapping_add(1);
                        self.stopped = true;
                    }
                    StopOutcome::EnterHaltSkipByte => {
                        self.pc = self.pc.wrapping_add(1);
                        self.halted = true;
                    }
                    StopOutcome::SpeedSwitch {
                        skip_byte,
                        stall_m_cycles,
                    } => {
                        if skip_byte {
                            self.pc = self.pc.wrapping_add(1);
                        }
                        if stall_m_cycles == 0 {
                            self.double_speed = !self.double_speed;
                            bus.on_speed_changed(self.double_speed);
                        } else {
                            self.speed_switch_remaining = stall_m_cycles;
                        }
                    }
                    StopOutcome::Continue => {}
                }
            }

            // 0x18: JR e8
            0x18 => {
                let e8 = self.fetch_u8(bus, m);
                self.pc = self.pc.wrapping_add(i16::from(e8 as i8) as u16);
                self.tick_m(bus, m);
            }

            // 0x20 / 0x28 / 0x30 / 0x38: JR cc, e8
            0x20 | 0x28 | 0x30 | 0x38 => {
                let e8 = self.fetch_u8(bus, m);
                if self.eval_cc((opcode >> 3) & 3) {
                    self.pc = self.pc.wrapping_add(i16::from(e8 as i8) as u16);
                    self.tick_m(bus, m);
                }
            }

            // 0x27 / 0x2F / 0x37 / 0x3F: DAA / CPL / SCF / CCF
            0x27 => self.alu_daa(),
            0x2F => self.alu_cpl(),
            0x37 => self.alu_scf(),
            0x3F => self.alu_ccf(),

            // 0x76: HALT (handles HALT bug and EI; HALT pending-IRQ return address quirk)
            0x76 => {
                let pending = bus.pending_interrupts() & interrupts::ALL;
                if promote_ime {
                    self.ime = true;
                    if pending != 0 {
                        // Hardware quirk: EI immediately followed by HALT while an interrupt
                        // is already pending dispatches the interrupt with return address
                        // pointing to the HALT instruction itself (so RETI re-executes HALT).
                        self.pc = self.pc.wrapping_sub(1);
                    } else {
                        self.halted = true;
                    }
                } else if !self.ime && pending != 0 {
                    // HALT bug: IME == 0 with pending IRQ fails to enter HALT and suppresses
                    // the PC increment on the very next opcode fetch.
                    self.halt_bug = true;
                } else {
                    self.halted = true;
                }
            }

            // 0x40..=0x7F (excluding 0x76): LD r, r'
            0x40..=0x7F => {
                let dst = (opcode >> 3) & 7;
                let src = opcode & 7;
                let val = self.read_r8(bus, src, m);
                self.write_r8(bus, dst, val, m);
            }

            // 0x80..=0xBF: ALU A, r / (HL)
            0x80..=0xBF => {
                let op = (opcode >> 3) & 7;
                let src = opcode & 7;
                let val = self.read_r8(bus, src, m);
                self.alu_op(op, val);
            }

            // 0xC0 / 0xC8 / 0xD0 / 0xD8: RET cc
            0xC0 | 0xC8 | 0xD0 | 0xD8 => {
                self.tick_m(bus, m);
                if self.eval_cc((opcode >> 3) & 3) {
                    self.pc = self.pop_u16(bus, m);
                    self.tick_m(bus, m);
                }
            }

            // 0xC1 / 0xD1 / 0xE1 / 0xF1: POP rr
            0xC1 => {
                let v = self.pop_u16(bus, m);
                self.set_bc(v);
            }
            0xD1 => {
                let v = self.pop_u16(bus, m);
                self.set_de(v);
            }
            0xE1 => {
                let v = self.pop_u16(bus, m);
                self.set_hl(v);
            }
            0xF1 => {
                let v = self.pop_u16(bus, m);
                self.set_af(v);
            }

            // 0xC2 / 0xCA / 0xD2 / 0xDA: JP cc, u16
            0xC2 | 0xCA | 0xD2 | 0xDA => {
                let addr = self.fetch_u16(bus, m);
                if self.eval_cc((opcode >> 3) & 3) {
                    self.pc = addr;
                    self.tick_m(bus, m);
                }
            }

            // 0xC3: JP u16
            0xC3 => {
                self.pc = self.fetch_u16(bus, m);
                self.tick_m(bus, m);
            }

            // 0xC4 / 0xCC / 0xD4 / 0xDC: CALL cc, u16
            0xC4 | 0xCC | 0xD4 | 0xDC => {
                let target = self.fetch_u16(bus, m);
                if self.eval_cc((opcode >> 3) & 3) {
                    self.push_u16_with_delay(bus, self.pc, m);
                    self.pc = target;
                }
            }

            // 0xC5 / 0xD5 / 0xE5 / 0xF5: PUSH rr
            0xC5 => self.push_u16_with_delay(bus, self.bc(), m),
            0xD5 => self.push_u16_with_delay(bus, self.de(), m),
            0xE5 => self.push_u16_with_delay(bus, self.hl(), m),
            0xF5 => self.push_u16_with_delay(bus, self.af(), m),

            // 0xC6 / 0xCE / 0xD6 / 0xDE / 0xE6 / 0xEE / 0xF6 / 0xFE: ALU A, u8
            0xC6 | 0xCE | 0xD6 | 0xDE | 0xE6 | 0xEE | 0xF6 | 0xFE => {
                let op = (opcode >> 3) & 7;
                let val = self.fetch_u8(bus, m);
                self.alu_op(op, val);
            }

            // 0xC7..=0xFF (step 8): RST vec
            0xC7 | 0xCF | 0xD7 | 0xDF | 0xE7 | 0xEF | 0xF7 | 0xFF => {
                let target = u16::from(opcode & 0x38);
                self.push_u16_with_delay(bus, self.pc, m);
                self.pc = target;
            }

            // 0xC9: RET
            0xC9 => {
                self.pc = self.pop_u16(bus, m);
                self.tick_m(bus, m);
            }

            // 0xCB: Bit/rotate/shift prefix
            0xCB => self.execute_cb(bus, m),

            // 0xCD: CALL u16
            0xCD => {
                let target = self.fetch_u16(bus, m);
                self.push_u16_with_delay(bus, self.pc, m);
                self.pc = target;
            }

            // 0xD9: RETI (enables IME immediately, no 1-instruction delay)
            0xD9 => {
                self.pc = self.pop_u16(bus, m);
                self.ime = true;
                self.ei_delay = false;
                self.tick_m(bus, m);
            }

            // 0xE0 / 0xF0: LDH (u8), A / LDH A, (u8)
            0xE0 => {
                let off = self.fetch_u8(bus, m);
                self.mem_write(bus, 0xFF00 | u16::from(off), self.a, m);
            }
            0xF0 => {
                let off = self.fetch_u8(bus, m);
                self.a = self.mem_read(bus, 0xFF00 | u16::from(off), m);
            }

            // 0xE2 / 0xF2: LDH (C), A / LDH A, (C)
            0xE2 => {
                let addr = 0xFF00 | u16::from(self.c);
                self.mem_write(bus, addr, self.a, m);
            }
            0xF2 => {
                let addr = 0xFF00 | u16::from(self.c);
                self.a = self.mem_read(bus, addr, m);
            }

            // 0xE8: ADD SP, e8 (4 M-cycles: fetch, read e8, internal, internal)
            0xE8 => {
                let e8 = self.fetch_u8(bus, m);
                self.tick_m(bus, m);
                self.tick_m(bus, m);
                self.sp = self.alu_add_sp_e8(e8);
            }

            // 0xE9: JP HL (1 M-cycle)
            0xE9 => {
                self.pc = self.hl();
            }

            // 0xEA / 0xFA: LD (u16), A / LD A, (u16)
            0xEA => {
                let addr = self.fetch_u16(bus, m);
                self.mem_write(bus, addr, self.a, m);
            }
            0xFA => {
                let addr = self.fetch_u16(bus, m);
                self.a = self.mem_read(bus, addr, m);
            }

            // 0xF3: DI (clears IME and cancels any pending EI delay immediately)
            0xF3 => {
                self.ime = false;
                self.ei_delay = false;
            }

            // 0xF8: LD HL, SP+e8 (3 M-cycles: fetch, read e8, internal)
            0xF8 => {
                let e8 = self.fetch_u8(bus, m);
                let res = self.alu_add_sp_e8(e8);
                self.set_hl(res);
                self.tick_m(bus, m);
            }

            // 0xF9: LD SP, HL (2 M-cycles)
            0xF9 => {
                self.sp = self.hl();
                self.tick_m(bus, m);
            }

            // 0xFB: EI (schedules IME = true after the following instruction completes)
            0xFB => {
                self.ei_delay = true;
            }

            // 11 illegal opcodes: hardware freezes SM83 until reset
            0xD3 | 0xDB | 0xDD | 0xE3 | 0xE4 | 0xEB | 0xEC | 0xED | 0xF4 | 0xFC | 0xFD => {
                self.jammed = true;
            }
        }
    }

    // ---- CB-prefixed 256-opcode execution ----

    fn execute_cb<B: BusSm83>(&mut self, bus: &mut B, m: &mut u8) {
        let cb_op = self.fetch_u8(bus, m);
        let group = cb_op >> 6;
        let y = (cb_op >> 3) & 7;
        let r = cb_op & 7;

        let val = self.read_r8(bus, r, m);
        match group {
            // 0x00..=0x3F: RLC, RRC, RL, RR, SLA, SRA, SWAP, SRL
            0 => {
                let res = self.cb_rot_shift(y, val);
                self.write_r8(bus, r, res, m);
            }
            // 0x40..=0x7F: BIT y, r (read-only: 3 M-cycles for (HL))
            1 => {
                self.cb_bit(y, val);
            }
            // 0x80..=0xBF: RES y, r
            2 => {
                let res = val & !(1u8 << y);
                self.write_r8(bus, r, res, m);
            }
            // 0xC0..=0xFF: SET y, r
            _ => {
                let res = val | (1u8 << y);
                self.write_r8(bus, r, res, m);
            }
        }
    }
}
