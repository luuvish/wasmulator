// SPDX-License-Identifier: MIT
//! Complete Toshiba TLCS-900/H instruction execution engine:
//! primary opcodes, register prefixes (`0xC7..0xCF`, `0xD7..0xDF`, `0xE7..0xEF`),
//! source memory prefixes (`0x80..0xAF`, `0xC0..0xC5`, `0xD0..0xD5`, `0xE0..0xE5`),
//! destination memory prefixes (`0xB0..0xBF`, `0xF0..0xF5`), block transfer/search
//! instructions, interrupt dispatch, and MicroDMA execution.

use crate::alu::{self, ShiftOp};
use crate::regs::{reg_code, short_reg16_to_code, short_reg32_to_code, short_reg8_to_code, Width};
use crate::{flags, sr, Condition, CpuTlcs900h, Tlcs900hBus, ADDR_MASK};

impl CpuTlcs900h {
    /// Pulse the external `TI0` pin (wired to HBlank on Neo Geo Pocket) and immediately
    /// service any resulting HBlank MicroDMA transfers. Returns master clocks spent in DMA.
    pub fn pulse_hblank<B: Tlcs900hBus>(&mut self, bus: &mut B) -> u32 {
        self.periph.clock_ti0();
        self.service_micro_dma(bus)
    }

    /// Service any pending MicroDMA channels whose start vector matches a pending unmasked IRQ.
    /// Returns master clocks consumed (`8 * transfers * clock_gear.divider()`).
    pub fn service_micro_dma<B: Tlcs900hBus>(&mut self, bus: &mut B) -> u32 {
        let base_cycles =
            self.periph
                .service_micro_dma_with_sfr(self.iff(), self.internal_sfr_decode, bus);
        if base_cycles == 0 {
            return 0;
        }
        let clocks = base_cycles * self.periph.clock_gear.divider();
        self.total_cycles = self.total_cycles.wrapping_add(u64::from(clocks));
        if self.periph.tick(clocks) {
            bus.on_watchdog_reset();
        }
        clocks
    }

    /// Fast-forward halted master clocks in exact multiples of `4 * clock_gear.divider()` up to
    /// `target_clocks` (rounded up to the next HALT step) or the earliest enabled timer / watchdog
    /// event, whichever comes first.
    ///
    /// Returns `(clocks_executed, halt_steps_executed)`, or `(0, 0)` when the CPU is not halted,
    /// `target_clocks == 0`, or an actionable interrupt is already pending.
    #[inline]
    pub fn fast_forward_halted<B: Tlcs900hBus>(
        &mut self,
        bus: &mut B,
        target_clocks: u32,
    ) -> (u32, u32) {
        if target_clocks == 0 || !self.halted || self.periph.intc.has_actionable_pending(self.iff())
        {
            return (0, 0);
        }
        let step_clocks = 4 * self.periph.clock_gear.divider();
        // Keep a single fast-forward chunk below the 28-bit prescaler wrap modulus so one
        // `periph.tick()` call is always bit-exact with stepping `step_clocks` at a time.
        const MAX_CHUNK_CLOCKS: u32 = 0x0800_0000;
        let max_clocks = target_clocks.min(MAX_CHUNK_CLOCKS);
        let mut steps = max_clocks.div_ceil(step_clocks);
        if let Some(next_ev) = self.periph.clocks_until_next_event() {
            let ev_steps = next_ev.div_ceil(step_clocks);
            if ev_steps < steps {
                steps = ev_steps;
            }
        }
        let fast_clocks = steps * step_clocks;
        self.total_cycles = self.total_cycles.wrapping_add(u64::from(fast_clocks));
        if self.periph.tick(fast_clocks) {
            bus.on_watchdog_reset();
        }
        (fast_clocks, steps)
    }

    /// Execute at least `target_clocks` master clock cycles and return the actual clocks run.
    pub fn run_cycles<B: Tlcs900hBus>(&mut self, bus: &mut B, target_clocks: u32) -> u32 {
        let mut elapsed = 0u32;
        while elapsed < target_clocks {
            if self.halted {
                let (fast, _) = self.fast_forward_halted(bus, target_clocks - elapsed);
                if fast > 0 {
                    elapsed = elapsed.saturating_add(fast);
                    continue;
                }
            }
            elapsed = elapsed.saturating_add(self.step(bus));
        }
        elapsed
    }

    /// Execute one TLCS-900/H instruction (or service pending MicroDMA / interrupt / HALT),
    /// advance integrated TMP95C061 timers and watchdog, and return master clock cycles spent.
    ///
    /// Note on repeated block instructions (`LDIR`, `LDDR`, `CPIR`, `CPDR`): each call to
    /// `step()` executes one block element and rewinds `PC` to the instruction start while
    /// the repeat condition holds, matching real hardware interruptibility during long copies.
    pub fn step<B: Tlcs900hBus>(&mut self, bus: &mut B) -> u32 {
        // 1. Service MicroDMA before CPU interrupt entry (MicroDMA intercepts matching IRQs).
        let dma_clocks = self.service_micro_dma(bus);
        if dma_clocks > 0 {
            return dma_clocks;
        }

        // 2. Service highest-priority pending interrupt (NMI > Watchdog > maskable >= IFF).
        if let Some((src, level)) = self.periph.intc.highest_pending(self.iff()) {
            self.halted = false;
            self.periph.intc.clear_pending(src);
            let vec = src.vector_code();
            self.push32(bus, self.pc);
            self.push16(bus, self.sr);
            self.intnest = self.intnest.wrapping_add(1);
            let next_iff = if src.is_non_maskable() {
                7
            } else {
                level.saturating_add(1).min(7)
            };
            self.set_iff(next_iff);
            bus.irq_ack(vec, level);
            self.pc = bus.fetch_irq_vector(vec) & ADDR_MASK;

            let clocks = 18 * self.periph.clock_gear.divider();
            self.total_cycles = self.total_cycles.wrapping_add(u64::from(clocks));
            if self.periph.tick(clocks) {
                bus.on_watchdog_reset();
            }
            return clocks;
        }

        // 3. If halted, idle while timers/watchdog continue running.
        if self.halted {
            let clocks = 4 * self.periph.clock_gear.divider();
            self.total_cycles = self.total_cycles.wrapping_add(u64::from(clocks));
            if self.periph.tick(clocks) {
                bus.on_watchdog_reset();
            }
            return clocks;
        }

        // 4. Fetch and execute one TLCS-900/H instruction.
        let start_pc = self.pc;
        let op = self.fetch8(bus);
        let base_cycles = self.exec_primary(bus, op, start_pc);

        let clocks = base_cycles * self.periph.clock_gear.divider();
        self.total_cycles = self.total_cycles.wrapping_add(u64::from(clocks));
        if self.periph.tick(clocks) {
            bus.on_watchdog_reset();
        }
        clocks
    }

    // ------------------------------------------------------------------------
    // Bus, Fetch, and Stack Primitives
    // ------------------------------------------------------------------------

    #[inline]
    fn bus_read8<B: Tlcs900hBus>(&self, bus: &mut B, addr: u32) -> u8 {
        let masked = addr & ADDR_MASK;
        if self.internal_sfr_decode && masked < 0x100 {
            if let Some(v) = self.periph.read_sfr(masked as u8) {
                return v;
            }
        }
        bus.read8(masked)
    }

    #[inline]
    fn bus_write8<B: Tlcs900hBus>(&mut self, bus: &mut B, addr: u32, val: u8) {
        let masked = addr & ADDR_MASK;
        if self.internal_sfr_decode && masked < 0x100 && self.periph.write_sfr(masked as u8, val) {
            return;
        }
        bus.write8(masked, val);
    }

    #[inline]
    fn bus_read16<B: Tlcs900hBus>(&self, bus: &mut B, addr: u32) -> u16 {
        let masked = addr & ADDR_MASK;
        if self.internal_sfr_decode && masked < 0x100 {
            let lo = u16::from(self.bus_read8(bus, masked));
            let hi = u16::from(self.bus_read8(bus, masked.wrapping_add(1)));
            return lo | (hi << 8);
        }
        bus.read16(masked)
    }

    #[inline]
    fn bus_write16<B: Tlcs900hBus>(&mut self, bus: &mut B, addr: u32, val: u16) {
        let masked = addr & ADDR_MASK;
        if self.internal_sfr_decode && masked < 0x100 {
            self.bus_write8(bus, masked, val as u8);
            self.bus_write8(bus, masked.wrapping_add(1), (val >> 8) as u8);
            return;
        }
        bus.write16(masked, val);
    }

    #[inline]
    fn bus_read32<B: Tlcs900hBus>(&self, bus: &mut B, addr: u32) -> u32 {
        let masked = addr & ADDR_MASK;
        if self.internal_sfr_decode && masked < 0x100 {
            let lo = u32::from(self.bus_read16(bus, masked));
            let hi = u32::from(self.bus_read16(bus, masked.wrapping_add(2)));
            return lo | (hi << 16);
        }
        bus.read32(masked)
    }

    #[inline]
    fn bus_write32<B: Tlcs900hBus>(&mut self, bus: &mut B, addr: u32, val: u32) {
        let masked = addr & ADDR_MASK;
        if self.internal_sfr_decode && masked < 0x100 {
            self.bus_write16(bus, masked, val as u16);
            self.bus_write16(bus, masked.wrapping_add(2), (val >> 16) as u16);
            return;
        }
        bus.write32(masked, val);
    }

    #[inline]
    fn bus_read<B: Tlcs900hBus>(&self, bus: &mut B, width: Width, addr: u32) -> u32 {
        match width {
            Width::Byte => u32::from(self.bus_read8(bus, addr)),
            Width::Word => u32::from(self.bus_read16(bus, addr)),
            Width::Long => self.bus_read32(bus, addr),
        }
    }

    #[inline]
    fn bus_write<B: Tlcs900hBus>(&mut self, bus: &mut B, width: Width, addr: u32, val: u32) {
        match width {
            Width::Byte => self.bus_write8(bus, addr, val as u8),
            Width::Word => self.bus_write16(bus, addr, val as u16),
            Width::Long => self.bus_write32(bus, addr, val),
        }
    }

    #[inline]
    fn fetch8<B: Tlcs900hBus>(&mut self, bus: &mut B) -> u8 {
        let v = self.bus_read8(bus, self.pc);
        self.pc = self.pc.wrapping_add(1) & ADDR_MASK;
        v
    }

    #[inline]
    fn fetch16<B: Tlcs900hBus>(&mut self, bus: &mut B) -> u16 {
        let lo = u16::from(self.fetch8(bus));
        let hi = u16::from(self.fetch8(bus));
        lo | (hi << 8)
    }

    #[inline]
    fn fetch24<B: Tlcs900hBus>(&mut self, bus: &mut B) -> u32 {
        let b0 = u32::from(self.fetch8(bus));
        let b1 = u32::from(self.fetch8(bus));
        let b2 = u32::from(self.fetch8(bus));
        b0 | (b1 << 8) | (b2 << 16)
    }

    #[inline]
    fn fetch32<B: Tlcs900hBus>(&mut self, bus: &mut B) -> u32 {
        let lo = u32::from(self.fetch16(bus));
        let hi = u32::from(self.fetch16(bus));
        lo | (hi << 16)
    }

    #[inline]
    fn fetch_imm<B: Tlcs900hBus>(&mut self, bus: &mut B, width: Width) -> u32 {
        match width {
            Width::Byte => u32::from(self.fetch8(bus)),
            Width::Word => u32::from(self.fetch16(bus)),
            Width::Long => self.fetch32(bus),
        }
    }

    #[inline]
    fn push8<B: Tlcs900hBus>(&mut self, bus: &mut B, val: u8) {
        let sp = self.regs.xsp().wrapping_sub(1);
        self.regs.set_xsp(sp);
        self.bus_write8(bus, sp, val);
    }

    #[inline]
    fn pop8<B: Tlcs900hBus>(&mut self, bus: &mut B) -> u8 {
        let sp = self.regs.xsp();
        let val = self.bus_read8(bus, sp);
        self.regs.set_xsp(sp.wrapping_add(1));
        val
    }

    #[inline]
    fn push16<B: Tlcs900hBus>(&mut self, bus: &mut B, val: u16) {
        let sp = self.regs.xsp().wrapping_sub(2);
        self.regs.set_xsp(sp);
        self.bus_write16(bus, sp, val);
    }

    #[inline]
    fn pop16<B: Tlcs900hBus>(&mut self, bus: &mut B) -> u16 {
        let sp = self.regs.xsp();
        let val = self.bus_read16(bus, sp);
        self.regs.set_xsp(sp.wrapping_add(2));
        val
    }

    #[inline]
    fn push32<B: Tlcs900hBus>(&mut self, bus: &mut B, val: u32) {
        let sp = self.regs.xsp().wrapping_sub(4);
        self.regs.set_xsp(sp);
        self.bus_write32(bus, sp, val);
    }

    #[inline]
    fn pop32<B: Tlcs900hBus>(&mut self, bus: &mut B) -> u32 {
        let sp = self.regs.xsp();
        let val = self.bus_read32(bus, sp);
        self.regs.set_xsp(sp.wrapping_add(4));
        val
    }

    #[inline]
    fn push_width<B: Tlcs900hBus>(&mut self, bus: &mut B, width: Width, val: u32) {
        match width {
            Width::Byte => self.push8(bus, val as u8),
            Width::Word => self.push16(bus, val as u16),
            Width::Long => self.push32(bus, val),
        }
    }

    #[inline]
    fn pop_width<B: Tlcs900hBus>(&mut self, bus: &mut B, width: Width) -> u32 {
        match width {
            Width::Byte => u32::from(self.pop8(bus)),
            Width::Word => u32::from(self.pop16(bus)),
            Width::Long => self.pop32(bus),
        }
    }

    // ------------------------------------------------------------------------
    // Extended Memory Effective Address Resolver
    // ------------------------------------------------------------------------

    /// Resolve an extended memory addressing prefix (`0xC0..0xC5`, `0xD0..0xD5`,
    /// `0xE0..0xE5`, `0xF0..0xF5` low nibble `0..=5`).
    /// Returns `(effective_addr, extra_cycles, optional_src_reg32_code)`.
    fn resolve_ext_mem_addr<B: Tlcs900hBus>(
        &mut self,
        bus: &mut B,
        mode_nibble: u8,
    ) -> (u32, u32, Option<u8>) {
        match mode_nibble {
            0 => (u32::from(self.fetch8(bus)), 2, None),
            1 => (u32::from(self.fetch16(bus)), 3, None),
            2 => (self.fetch24(bus) & ADDR_MASK, 4, None),
            3 => {
                let m = self.fetch8(bus);
                match m & 0x03 {
                    0 => {
                        let reg = m & 0xFC;
                        (self.read_reg32(reg) & ADDR_MASK, 3, Some(reg))
                    }
                    1 => {
                        let reg = m & 0xFC;
                        let disp = (self.fetch16(bus) as i16) as i32 as u32;
                        (self.read_reg32(reg).wrapping_add(disp) & ADDR_MASK, 5, None)
                    }
                    3 => {
                        let base_code = self.fetch8(bus);
                        let idx_code = self.fetch8(bus);
                        let base = self.read_reg32(base_code);
                        let disp = if (m & 0x04) == 0 {
                            (self.read_reg8(idx_code) as i8) as i32 as u32
                        } else {
                            (self.read_reg16(idx_code) as i16) as i32 as u32
                        };
                        (base.wrapping_add(disp) & ADDR_MASK, 6, None)
                    }
                    _ => (0, 2, None),
                }
            }
            4 => {
                // Pre-decrement `(-r32_ext)`
                let m = self.fetch8(bus);
                let reg = m & 0xFC;
                let step = match m & 0x03 {
                    0 => 1u32,
                    1 => 2u32,
                    _ => 4u32,
                };
                let next = self.read_reg32(reg).wrapping_sub(step);
                self.write_reg32(reg, next);
                (next & ADDR_MASK, 4, None)
            }
            5 => {
                // Post-increment `(r32_ext+)`
                let m = self.fetch8(bus);
                let reg = m & 0xFC;
                let step = match m & 0x03 {
                    0 => 1u32,
                    1 => 2u32,
                    _ => 4u32,
                };
                let cur = self.read_reg32(reg);
                self.write_reg32(reg, cur.wrapping_add(step));
                (cur & ADDR_MASK, 4, None)
            }
            _ => (0, 2, None),
        }
    }

    // ------------------------------------------------------------------------
    // Table 1: Primary Opcode Dispatch (`0x00..=0xFF`)
    // ------------------------------------------------------------------------

    fn exec_primary<B: Tlcs900hBus>(&mut self, bus: &mut B, op: u8, start_pc: u32) -> u32 {
        match op {
            0x00 => 2, // NOP
            0x01 => 4, // NORMAL (NOP in TLCS-900/H MAX mode)
            0x02 => {
                // PUSH SR
                self.push16(bus, self.sr);
                4
            }
            0x03 => {
                // POP SR
                let val = self.pop16(bus);
                self.set_sr(val);
                6
            }
            0x04 => {
                // MAX
                self.sr |= sr::MAX;
                4
            }
            0x05 => {
                // HALT
                self.halted = true;
                bus.on_halt();
                8
            }
            0x06 => {
                // EI #3 (`EI 7` == `DI`)
                let imm = self.fetch8(bus);
                self.set_iff(imm & 0x07);
                4
            }
            0x07 => {
                // RETI
                let sr_val = self.pop16(bus);
                let pc_val = self.pop32(bus);
                self.set_sr(sr_val);
                self.pc = pc_val & ADDR_MASK;
                self.intnest = self.intnest.saturating_sub(1);
                12
            }
            0x08 => {
                // LD (n8), #8
                let addr = u32::from(self.fetch8(bus));
                let imm = self.fetch8(bus);
                self.bus_write8(bus, addr, imm);
                6
            }
            0x09 => {
                // PUSH #8
                let imm = self.fetch8(bus);
                self.push8(bus, imm);
                4
            }
            0x0A => {
                // LDW (n8), #16
                let addr = u32::from(self.fetch8(bus));
                let imm = self.fetch16(bus);
                self.bus_write16(bus, addr, imm);
                8
            }
            0x0B => {
                // PUSHW #16
                let imm = self.fetch16(bus);
                self.push16(bus, imm);
                6
            }
            0x0C => {
                // INCF (increment RFP)
                let next = self.rfp().wrapping_add(1) & 0x03;
                self.set_rfp(next);
                2
            }
            0x0D => {
                // DECF (decrement RFP)
                let next = self.rfp().wrapping_sub(1) & 0x03;
                self.set_rfp(next);
                2
            }
            0x0E => {
                // RET
                self.pc = self.pop32(bus) & ADDR_MASK;
                9
            }
            0x0F => {
                // RETD d16
                let disp = (self.fetch16(bus) as i16) as i32 as u32;
                let ret_pc = self.pop32(bus) & ADDR_MASK;
                self.regs.set_xsp(self.regs.xsp().wrapping_add(disp));
                self.pc = ret_pc;
                12
            }

            0x10 => {
                // RCF: C=0, H=0, N=0
                let f = self.flags() & !(flags::C | flags::H | flags::N);
                self.set_flags(f);
                2
            }
            0x11 => {
                // SCF: C=1, H=0, N=0
                let f = (self.flags() & !(flags::H | flags::N)) | flags::C;
                self.set_flags(f);
                2
            }
            0x12 => {
                // CCF: C=!C, N=0
                let f = (self.flags() ^ flags::C) & !flags::N;
                self.set_flags(f);
                2
            }
            0x13 => {
                // ZCF: C=!Z, N=0
                let old = self.flags();
                let mut f = old & !(flags::C | flags::N);
                if (old & flags::Z) == 0 {
                    f |= flags::C;
                }
                self.set_flags(f);
                2
            }
            0x14 => {
                // PUSH A
                let a = self.a();
                self.push8(bus, a);
                4
            }
            0x15 => {
                // POP A
                let a = self.pop8(bus);
                self.set_a(a);
                6
            }
            0x16 => {
                // EX F, F'
                let cur = self.flags();
                let alt = self.f_alt;
                self.f_alt = cur;
                self.set_flags(alt);
                2
            }
            0x17 => {
                // LDF #3
                let imm = self.fetch8(bus);
                self.set_rfp(imm & 0x03);
                4
            }
            0x18 => {
                // PUSH F
                let f = self.flags();
                self.push8(bus, f);
                4
            }
            0x19 => {
                // POP F
                let f = self.pop8(bus);
                self.set_flags(f);
                6
            }
            0x1A => {
                // JP #16
                self.pc = u32::from(self.fetch16(bus));
                7
            }
            0x1B => {
                // JP #24
                self.pc = self.fetch24(bus) & ADDR_MASK;
                7
            }
            0x1C => {
                // CALL #16
                let target = u32::from(self.fetch16(bus));
                self.push32(bus, self.pc);
                self.pc = target;
                12
            }
            0x1D => {
                // CALL #24
                let target = self.fetch24(bus) & ADDR_MASK;
                self.push32(bus, self.pc);
                self.pc = target;
                12
            }
            0x1E => {
                // CALR d16
                let disp = (self.fetch16(bus) as i16) as i32 as u32;
                let ret_pc = self.pc;
                self.push32(bus, ret_pc);
                self.pc = ret_pc.wrapping_add(disp) & ADDR_MASK;
                12
            }
            0x1F => 2, // Reserved

            // LD r, #8
            0x20..=0x27 => {
                let imm = self.fetch8(bus);
                let rfp = self.rfp();
                self.regs.write_short8(op & 0x07, rfp, imm);
                4
            }
            // PUSH rr (16-bit)
            0x28..=0x2F => {
                let val = self.regs.read_short16(op & 0x07, self.rfp());
                self.push16(bus, val);
                4
            }
            // LD rr, #16
            0x30..=0x37 => {
                let imm = self.fetch16(bus);
                let rfp = self.rfp();
                self.regs.write_short16(op & 0x07, rfp, imm);
                6
            }
            // PUSH xrr (32-bit)
            0x38..=0x3F => {
                let val = self.regs.read_short32(op & 0x07, self.rfp());
                self.push32(bus, val);
                6
            }
            // LD xrr, #32
            0x40..=0x47 => {
                let imm = self.fetch32(bus);
                let rfp = self.rfp();
                self.regs.write_short32(op & 0x07, rfp, imm);
                8
            }
            // POP rr (16-bit)
            0x48..=0x4F => {
                let rr = op & 0x07;
                if rr == 7 {
                    // POP SP: overwrite SP without adding 2 afterwards
                    let val = self.bus_read16(bus, self.regs.xsp());
                    let rfp = self.rfp();
                    self.regs.write_short16(7, rfp, val);
                } else {
                    let val = self.pop16(bus);
                    let rfp = self.rfp();
                    self.regs.write_short16(rr, rfp, val);
                }
                6
            }
            0x50..=0x57 => 2, // Reserved
            // POP xrr (32-bit)
            0x58..=0x5F => {
                let xrr = op & 0x07;
                if xrr == 7 {
                    let val = self.bus_read32(bus, self.regs.xsp());
                    self.regs.set_xsp(val);
                } else {
                    let val = self.pop32(bus);
                    let rfp = self.rfp();
                    self.regs.write_short32(xrr, rfp, val);
                }
                8
            }
            // JR cc, d8
            0x60..=0x6F => {
                let disp = (self.fetch8(bus) as i8) as i32 as u32;
                if Condition::from_nibble(op).eval(self.flags()) {
                    self.pc = self.pc.wrapping_add(disp) & ADDR_MASK;
                    8
                } else {
                    4
                }
            }
            // JRL cc, d16
            0x70..=0x7F => {
                let disp = (self.fetch16(bus) as i16) as i32 as u32;
                if Condition::from_nibble(op).eval(self.flags()) {
                    self.pc = self.pc.wrapping_add(disp) & ADDR_MASK;
                    8
                } else {
                    4
                }
            }

            // Source Memory Prefix (8-bit): (r32) and (r32 + d8)
            0x80..=0x87 => {
                let reg = short_reg32_to_code(op & 0x07);
                let addr = self.read_reg32(reg) & ADDR_MASK;
                self.exec_src_mem(bus, Width::Byte, addr, Some(reg), start_pc) + 2
            }
            0x88..=0x8F => {
                let disp = (self.fetch8(bus) as i8) as i32 as u32;
                let addr = self
                    .regs
                    .read_short32(op & 0x07, self.rfp())
                    .wrapping_add(disp)
                    & ADDR_MASK;
                self.exec_src_mem(bus, Width::Byte, addr, None, start_pc) + 4
            }
            // Source Memory Prefix (16-bit): (r32) and (r32 + d8)
            0x90..=0x97 => {
                let reg = short_reg32_to_code(op & 0x07);
                let addr = self.read_reg32(reg) & ADDR_MASK;
                self.exec_src_mem(bus, Width::Word, addr, Some(reg), start_pc) + 2
            }
            0x98..=0x9F => {
                let disp = (self.fetch8(bus) as i8) as i32 as u32;
                let addr = self
                    .regs
                    .read_short32(op & 0x07, self.rfp())
                    .wrapping_add(disp)
                    & ADDR_MASK;
                self.exec_src_mem(bus, Width::Word, addr, None, start_pc) + 4
            }
            // Source Memory Prefix (32-bit): (r32) and (r32 + d8)
            0xA0..=0xA7 => {
                let reg = short_reg32_to_code(op & 0x07);
                let addr = self.read_reg32(reg) & ADDR_MASK;
                self.exec_src_mem(bus, Width::Long, addr, Some(reg), start_pc) + 2
            }
            0xA8..=0xAF => {
                let disp = (self.fetch8(bus) as i8) as i32 as u32;
                let addr = self
                    .regs
                    .read_short32(op & 0x07, self.rfp())
                    .wrapping_add(disp)
                    & ADDR_MASK;
                self.exec_src_mem(bus, Width::Long, addr, None, start_pc) + 4
            }
            // Destination Memory Prefix: (r32) and (r32 + d8)
            0xB0..=0xB7 => {
                let addr = self.regs.read_short32(op & 0x07, self.rfp()) & ADDR_MASK;
                self.exec_dst_mem(bus, addr) + 2
            }
            0xB8..=0xBF => {
                let disp = (self.fetch8(bus) as i8) as i32 as u32;
                let addr = self
                    .regs
                    .read_short32(op & 0x07, self.rfp())
                    .wrapping_add(disp)
                    & ADDR_MASK;
                self.exec_dst_mem(bus, addr) + 4
            }

            // 8-bit Extended Source Memory (`0xC0..0xC5`) & Register Prefixes (`0xC7..0xCF`)
            0xC0..=0xC5 => {
                let (addr, extra, src_reg) = self.resolve_ext_mem_addr(bus, op & 0x0F);
                self.exec_src_mem(bus, Width::Byte, addr, src_reg, start_pc) + extra
            }
            0xC6 => 2,
            0xC7 => {
                let code = self.fetch8(bus);
                self.exec_reg_prefix(bus, Width::Byte, code) + 2
            }
            0xC8..=0xCF => {
                let code = short_reg8_to_code(op & 0x07);
                self.exec_reg_prefix(bus, Width::Byte, code)
            }

            // 16-bit Extended Source Memory (`0xD0..0xD5`) & Register Prefixes (`0xD7..0xDF`)
            0xD0..=0xD5 => {
                let (addr, extra, src_reg) = self.resolve_ext_mem_addr(bus, op & 0x0F);
                self.exec_src_mem(bus, Width::Word, addr, src_reg, start_pc) + extra
            }
            0xD6 => 2,
            0xD7 => {
                let code = self.fetch8(bus);
                self.exec_reg_prefix(bus, Width::Word, code) + 2
            }
            0xD8..=0xDF => {
                let code = short_reg16_to_code(op & 0x07);
                self.exec_reg_prefix(bus, Width::Word, code)
            }

            // 32-bit Extended Source Memory (`0xE0..0xE5`) & Register Prefixes (`0xE7..0xEF`)
            0xE0..=0xE5 => {
                let (addr, extra, src_reg) = self.resolve_ext_mem_addr(bus, op & 0x0F);
                self.exec_src_mem(bus, Width::Long, addr, src_reg, start_pc) + extra
            }
            0xE6 => 2,
            0xE7 => {
                let code = self.fetch8(bus);
                self.exec_reg_prefix(bus, Width::Long, code) + 2
            }
            0xE8..=0xEF => {
                let code = short_reg32_to_code(op & 0x07);
                self.exec_reg_prefix(bus, Width::Long, code)
            }

            // Destination Memory Extended (`0xF0..0xF5`), LDX (`0xF7`), SWI 0..7 (`0xF8..0xFF`)
            0xF0..=0xF5 => {
                let (addr, extra, _) = self.resolve_ext_mem_addr(bus, op & 0x0F);
                self.exec_dst_mem(bus, addr) + extra
            }
            0xF6 => 2,
            0xF7 => {
                // LDX (n8), #8: F7 00 n8 00 imm8 00
                let _pad0 = self.fetch8(bus);
                let addr = u32::from(self.fetch8(bus));
                let _pad1 = self.fetch8(bus);
                let val = self.fetch8(bus);
                let _pad2 = self.fetch8(bus);
                self.bus_write8(bus, addr, val);
                8
            }
            0xF8..=0xFF => {
                // SWI 0..7
                let num = op & 0x07;
                if let Some(cycles) = bus.on_swi(num) {
                    return cycles;
                }
                self.push32(bus, self.pc);
                self.push16(bus, self.sr);
                self.intnest = self.intnest.wrapping_add(1);
                bus.irq_ack(num, 7);
                self.pc = bus.fetch_irq_vector(num) & ADDR_MASK;
                16
            }
        }
    }

    // ------------------------------------------------------------------------
    // Table 2: Register Prefix Sub-Opcode Dispatch (`0xC7..0xCF`, `0xD7..0xDF`, `0xE7..0xEF`)
    // ------------------------------------------------------------------------

    fn exec_reg_prefix<B: Tlcs900hBus>(&mut self, bus: &mut B, width: Width, reg: u8) -> u32 {
        let op2 = self.fetch8(bus);
        let rfp = self.rfp();
        match op2 {
            0x03 => {
                // LD R, #imm
                let imm = self.fetch_imm(bus, width);
                self.regs.write(width, reg, rfp, imm);
                4 + width.bytes()
            }
            0x04 => {
                // PUSH R
                let val = self.regs.read(width, reg, rfp);
                self.push_width(bus, width, val);
                4 + width.bytes()
            }
            0x05 => {
                // POP R
                if (reg & 0xFC) == reg_code::XSP && width != Width::Byte {
                    let val = self.bus_read(bus, width, self.regs.xsp());
                    self.regs.write(width, reg, rfp, val);
                } else {
                    let val = self.pop_width(bus, width);
                    self.regs.write(width, reg, rfp, val);
                }
                6 + width.bytes()
            }
            0x06 => {
                // CPL R
                let val = self.regs.read(width, reg, rfp);
                let (res, f) = alu::cpl(width, val, self.flags());
                self.regs.write(width, reg, rfp, res);
                self.set_flags(f);
                4
            }
            0x07 => {
                // NEG R
                let val = self.regs.read(width, reg, rfp);
                let (res, f) = alu::neg(width, val);
                self.regs.write(width, reg, rfp, res);
                self.set_flags(f);
                5
            }
            0x08 => {
                // MUL RR, #imm (Word: 8×8->16 with #8; Long: 16×16->32 with #16)
                match width {
                    Width::Word => {
                        let imm = self.fetch8(bus);
                        let res = alu::mul_u8(self.regs.read16(reg, rfp), imm);
                        self.regs.write16(reg, rfp, res);
                        18
                    }
                    Width::Long => {
                        let imm = self.fetch16(bus);
                        let res = alu::mul_u16(self.regs.read32(reg, rfp), imm);
                        self.regs.write32(reg, rfp, res);
                        26
                    }
                    Width::Byte => 4,
                }
            }
            0x09 => {
                // MULS RR, #imm
                match width {
                    Width::Word => {
                        let imm = self.fetch8(bus);
                        let res = alu::muls_i8(self.regs.read16(reg, rfp), imm);
                        self.regs.write16(reg, rfp, res);
                        18
                    }
                    Width::Long => {
                        let imm = self.fetch16(bus);
                        let res = alu::muls_i16(self.regs.read32(reg, rfp), imm);
                        self.regs.write32(reg, rfp, res);
                        26
                    }
                    Width::Byte => 4,
                }
            }
            0x0A => {
                // DIV RR, #imm
                match width {
                    Width::Word => {
                        let imm = self.fetch8(bus);
                        let (res, f) =
                            alu::div_u16_u8(self.regs.read16(reg, rfp), imm, self.flags());
                        self.regs.write16(reg, rfp, res);
                        self.set_flags(f);
                        22
                    }
                    Width::Long => {
                        let imm = self.fetch16(bus);
                        let (res, f) =
                            alu::div_u32_u16(self.regs.read32(reg, rfp), imm, self.flags());
                        self.regs.write32(reg, rfp, res);
                        self.set_flags(f);
                        30
                    }
                    Width::Byte => 4,
                }
            }
            0x0B => {
                // DIVS RR, #imm
                match width {
                    Width::Word => {
                        let imm = self.fetch8(bus);
                        let (res, f) =
                            alu::divs_i16_i8(self.regs.read16(reg, rfp), imm, self.flags());
                        self.regs.write16(reg, rfp, res);
                        self.set_flags(f);
                        24
                    }
                    Width::Long => {
                        let imm = self.fetch16(bus);
                        let (res, f) =
                            alu::divs_i32_i16(self.regs.read32(reg, rfp), imm, self.flags());
                        self.regs.write32(reg, rfp, res);
                        self.set_flags(f);
                        32
                    }
                    Width::Byte => 4,
                }
            }
            0x0C => {
                // LINK XRR, d16
                let disp = (self.fetch16(bus) as i16) as i32 as u32;
                let old_fp = self.regs.read32(reg, rfp);
                self.push32(bus, old_fp);
                let sp = self.regs.xsp();
                self.regs.write32(reg, rfp, sp);
                self.regs.set_xsp(sp.wrapping_add(disp));
                10
            }
            0x0D => {
                // UNLK XRR
                let fp = self.regs.read32(reg, rfp);
                self.regs.set_xsp(fp);
                let old_fp = self.pop32(bus);
                self.regs.write32(reg, rfp, old_fp);
                8
            }
            0x0E => {
                // BS1F A, RR (Word)
                let val = self.regs.read16(reg, rfp);
                let (idx, f) = alu::bs1f(val, self.flags());
                if let Some(bit) = idx {
                    self.set_a(bit);
                }
                self.set_flags(f);
                6
            }
            0x0F => {
                // BS1B A, RR (Word)
                let val = self.regs.read16(reg, rfp);
                let (idx, f) = alu::bs1b(val, self.flags());
                if let Some(bit) = idx {
                    self.set_a(bit);
                }
                self.set_flags(f);
                6
            }
            0x10 => {
                // DAA R (Byte)
                let val = self.regs.read8(reg, rfp);
                let (res, f) = alu::daa(val, self.flags());
                self.regs.write8(reg, rfp, res);
                self.set_flags(f);
                6
            }
            0x12 => {
                // EXTZ R (Word/Long)
                match width {
                    Width::Word => {
                        let v = self.regs.read16(reg, rfp) & 0x00FF;
                        self.regs.write16(reg, rfp, v);
                    }
                    Width::Long => {
                        let v = self.regs.read32(reg, rfp) & 0x0000_FFFF;
                        self.regs.write32(reg, rfp, v);
                    }
                    Width::Byte => {}
                }
                4
            }
            0x13 => {
                // EXTS R (Word/Long)
                match width {
                    Width::Word => {
                        let v = (self.regs.read16(reg, rfp) as u8 as i8) as i16 as u16;
                        self.regs.write16(reg, rfp, v);
                    }
                    Width::Long => {
                        let v = (self.regs.read32(reg, rfp) as u16 as i16) as i32 as u32;
                        self.regs.write32(reg, rfp, v);
                    }
                    Width::Byte => {}
                }
                4
            }
            0x14 => {
                // PAA R (Pointer Adjust Add: align odd pointer up by +1)
                match width {
                    Width::Word => {
                        let mut v = self.regs.read16(reg, rfp);
                        if (v & 1) != 0 {
                            v = v.wrapping_add(1);
                        }
                        self.regs.write16(reg, rfp, v);
                    }
                    Width::Long => {
                        let mut v = self.regs.read32(reg, rfp);
                        if (v & 1) != 0 {
                            v = v.wrapping_add(1);
                        }
                        self.regs.write32(reg, rfp, v);
                    }
                    Width::Byte => {}
                }
                4
            }
            0x16 => {
                // MIRR R (16-bit bit-reverse)
                let v = self.regs.read16(reg, rfp).reverse_bits();
                self.regs.write16(reg, rfp, v);
                4
            }
            0x19 => {
                // MULA XRR: XRR += s16((XDE)) * s16((XHL)); XHL -= 2
                let xde = self.xde();
                let xhl = self.xhl();
                let m1 = self.bus_read16(bus, xde);
                let m2 = self.bus_read16(bus, xhl);
                let acc = self.regs.read32(reg, rfp);
                let (res, f) = alu::mula(acc, m1, m2, self.flags());
                self.regs.write32(reg, rfp, res);
                self.set_xhl(xhl.wrapping_sub(2));
                self.set_flags(f);
                22
            }
            0x1C => {
                // DJNZ R, d8 (Byte/Word)
                let disp = (self.fetch8(bus) as i8) as i32 as u32;
                let next = alu::mask_width(width, self.regs.read(width, reg, rfp).wrapping_sub(1));
                self.regs.write(width, reg, rfp, next);
                if next != 0 {
                    self.pc = self.pc.wrapping_add(disp) & ADDR_MASK;
                    11
                } else {
                    7
                }
            }
            // Carry-flag bit operations with immediate `#4`
            0x20..=0x24 => {
                let bit = self.fetch8(bus) & if width == Width::Byte { 0x07 } else { 0x0F };
                self.exec_cf_bit_reg(op2 - 0x20, width, reg, bit);
                4
            }
            // Carry-flag bit operations with register `A`
            0x28..=0x2C => {
                let bit = self.a() & if width == Width::Byte { 0x07 } else { 0x0F };
                self.exec_cf_bit_reg(op2 - 0x28, width, reg, bit);
                4
            }
            0x2E => {
                // LDC cr, R
                let cr_code = self.fetch8(bus);
                let val = self.regs.read(width, reg, rfp);
                self.write_control_reg(width, cr_code, val);
                8
            }
            0x2F => {
                // LDC R, cr
                let cr_code = self.fetch8(bus);
                let val = self.read_control_reg(width, cr_code);
                self.regs.write(width, reg, rfp, val);
                8
            }
            // Bit ops: RES / SET / CHG / BIT / TSET #4, R
            0x30..=0x34 => {
                let bit = self.fetch8(bus) & if width == Width::Byte { 0x07 } else { 0x0F };
                let mask = 1u32 << bit;
                let val = self.regs.read(width, reg, rfp);
                match op2 {
                    0x30 => self.regs.write(width, reg, rfp, val & !mask),
                    0x31 => self.regs.write(width, reg, rfp, val | mask),
                    0x32 => self.regs.write(width, reg, rfp, val ^ mask),
                    0x33 => self.set_flags(alu::bit_test_flags((val & mask) != 0, self.flags())),
                    0x34 => {
                        self.set_flags(alu::bit_test_flags((val & mask) != 0, self.flags()));
                        self.regs.write(width, reg, rfp, val | mask);
                    }
                    _ => {}
                }
                4
            }
            // MINC1 / MINC2 / MINC4 (Word)
            0x38..=0x3A => {
                let imm = self.fetch16(bus);
                let step = 1u16 << (op2 - 0x38);
                let res = alu::minc(self.regs.read16(reg, rfp), imm, step);
                self.regs.write16(reg, rfp, res);
                8
            }
            // MDEC1 / MDEC2 / MDEC4 (Word)
            0x3C..=0x3E => {
                let imm = self.fetch16(bus);
                let step = 1u16 << (op2 - 0x3C);
                let res = alu::mdec(self.regs.read16(reg, rfp), imm, step);
                self.regs.write16(reg, rfp, res);
                8
            }

            // MUL / MULS / DIV / DIVS dst, R (Byte: 8->16; Word: 16->32)
            0x40..=0x47 => {
                let dst = op2 & 0x07;
                match width {
                    Width::Byte => {
                        let s = self.regs.read8(reg, rfp);
                        let res = alu::mul_u8(self.regs.read_short16(dst, rfp), s);
                        self.regs.write_short16(dst, rfp, res);
                        18
                    }
                    Width::Word => {
                        let s = self.regs.read16(reg, rfp);
                        let res = alu::mul_u16(self.regs.read_short32(dst, rfp), s);
                        self.regs.write_short32(dst, rfp, res);
                        26
                    }
                    Width::Long => 4,
                }
            }
            0x48..=0x4F => {
                let dst = op2 & 0x07;
                match width {
                    Width::Byte => {
                        let s = self.regs.read8(reg, rfp);
                        let res = alu::muls_i8(self.regs.read_short16(dst, rfp), s);
                        self.regs.write_short16(dst, rfp, res);
                        18
                    }
                    Width::Word => {
                        let s = self.regs.read16(reg, rfp);
                        let res = alu::muls_i16(self.regs.read_short32(dst, rfp), s);
                        self.regs.write_short32(dst, rfp, res);
                        26
                    }
                    Width::Long => 4,
                }
            }
            0x50..=0x57 => {
                let dst = op2 & 0x07;
                match width {
                    Width::Byte => {
                        let s = self.regs.read8(reg, rfp);
                        let (res, f) =
                            alu::div_u16_u8(self.regs.read_short16(dst, rfp), s, self.flags());
                        self.regs.write_short16(dst, rfp, res);
                        self.set_flags(f);
                        22
                    }
                    Width::Word => {
                        let s = self.regs.read16(reg, rfp);
                        let (res, f) =
                            alu::div_u32_u16(self.regs.read_short32(dst, rfp), s, self.flags());
                        self.regs.write_short32(dst, rfp, res);
                        self.set_flags(f);
                        30
                    }
                    Width::Long => 4,
                }
            }
            0x58..=0x5F => {
                let dst = op2 & 0x07;
                match width {
                    Width::Byte => {
                        let s = self.regs.read8(reg, rfp);
                        let (res, f) =
                            alu::divs_i16_i8(self.regs.read_short16(dst, rfp), s, self.flags());
                        self.regs.write_short16(dst, rfp, res);
                        self.set_flags(f);
                        24
                    }
                    Width::Word => {
                        let s = self.regs.read16(reg, rfp);
                        let (res, f) =
                            alu::divs_i32_i16(self.regs.read_short32(dst, rfp), s, self.flags());
                        self.regs.write_short32(dst, rfp, res);
                        self.set_flags(f);
                        32
                    }
                    Width::Long => 4,
                }
            }

            // INC #3, R (8-bit updates S/Z/H/V/N; 16/32-bit register leaves flags unchanged!)
            0x60..=0x67 => {
                let step = match op2 & 0x07 {
                    0 => 8u32,
                    n => u32::from(n),
                };
                let v = self.regs.read(width, reg, rfp);
                if width == Width::Byte {
                    let (res, f) = alu::inc_flags(Width::Byte, v, step, self.flags());
                    self.regs.write8(reg, rfp, res as u8);
                    self.set_flags(f);
                } else {
                    self.regs.write(width, reg, rfp, v.wrapping_add(step));
                }
                4
            }
            // DEC #3, R (8-bit updates S/Z/H/V/N; 16/32-bit register leaves flags unchanged!)
            0x68..=0x6F => {
                let step = match op2 & 0x07 {
                    0 => 8u32,
                    n => u32::from(n),
                };
                let v = self.regs.read(width, reg, rfp);
                if width == Width::Byte {
                    let (res, f) = alu::dec_flags(Width::Byte, v, step, self.flags());
                    self.regs.write8(reg, rfp, res as u8);
                    self.set_flags(f);
                } else {
                    self.regs.write(width, reg, rfp, v.wrapping_sub(step));
                }
                4
            }
            // SCC cc, R
            0x70..=0x7F => {
                let val = u32::from(Condition::from_nibble(op2).eval(self.flags()));
                self.regs.write(width, reg, rfp, val);
                6
            }

            // ADD r, R
            0x80..=0x87 => {
                let r = op2 & 0x07;
                let a = self.regs.read_short(width, r, rfp);
                let b = self.regs.read(width, reg, rfp);
                let (res, f) = alu::add_with_carry(width, a, b, false);
                self.regs.write_short(width, r, rfp, res);
                self.set_flags(f);
                4
            }
            // LD r, R
            0x88..=0x8F => {
                let val = self.regs.read(width, reg, rfp);
                self.regs.write_short(width, op2 & 0x07, rfp, val);
                4
            }
            // ADC r, R
            0x90..=0x97 => {
                let r = op2 & 0x07;
                let a = self.regs.read_short(width, r, rfp);
                let b = self.regs.read(width, reg, rfp);
                let (res, f) = alu::add_with_carry(width, a, b, (self.flags() & flags::C) != 0);
                self.regs.write_short(width, r, rfp, res);
                self.set_flags(f);
                4
            }
            // LD R, r
            0x98..=0x9F => {
                let val = self.regs.read_short(width, op2 & 0x07, rfp);
                self.regs.write(width, reg, rfp, val);
                4
            }
            // SUB r, R
            0xA0..=0xA7 => {
                let r = op2 & 0x07;
                let a = self.regs.read_short(width, r, rfp);
                let b = self.regs.read(width, reg, rfp);
                let (res, f) = alu::sub_with_borrow(width, a, b, false);
                self.regs.write_short(width, r, rfp, res);
                self.set_flags(f);
                4
            }
            // LD R, #3
            0xA8..=0xAF => {
                self.regs.write(width, reg, rfp, u32::from(op2 & 0x07));
                4
            }
            // SBC r, R
            0xB0..=0xB7 => {
                let r = op2 & 0x07;
                let a = self.regs.read_short(width, r, rfp);
                let b = self.regs.read(width, reg, rfp);
                let (res, f) = alu::sub_with_borrow(width, a, b, (self.flags() & flags::C) != 0);
                self.regs.write_short(width, r, rfp, res);
                self.set_flags(f);
                4
            }
            // EX r, R
            0xB8..=0xBF => {
                let r = op2 & 0x07;
                let a = self.regs.read_short(width, r, rfp);
                let b = self.regs.read(width, reg, rfp);
                self.regs.write_short(width, r, rfp, b);
                self.regs.write(width, reg, rfp, a);
                6
            }
            // AND r, R
            0xC0..=0xC7 => {
                let r = op2 & 0x07;
                let a = self.regs.read_short(width, r, rfp);
                let b = self.regs.read(width, reg, rfp);
                let (res, f) = alu::logic_and(width, a, b);
                self.regs.write_short(width, r, rfp, res);
                self.set_flags(f);
                4
            }
            // ALU R, #imm
            0xC8..=0xCF => {
                let imm = self.fetch_imm(bus, width);
                let a = self.regs.read(width, reg, rfp);
                let (res, f, store) = self.exec_alu_op(op2 & 0x07, width, a, imm);
                if store {
                    self.regs.write(width, reg, rfp, res);
                }
                self.set_flags(f);
                4 + width.bytes()
            }
            // XOR r, R
            0xD0..=0xD7 => {
                let r = op2 & 0x07;
                let a = self.regs.read_short(width, r, rfp);
                let b = self.regs.read(width, reg, rfp);
                let (res, f) = alu::logic_xor(width, a, b);
                self.regs.write_short(width, r, rfp, res);
                self.set_flags(f);
                4
            }
            // CP R, #3
            0xD8..=0xDF => {
                let a = self.regs.read(width, reg, rfp);
                let (_, f) = alu::sub_with_borrow(width, a, u32::from(op2 & 0x07), false);
                self.set_flags(f);
                4
            }
            // OR r, R
            0xE0..=0xE7 => {
                let r = op2 & 0x07;
                let a = self.regs.read_short(width, r, rfp);
                let b = self.regs.read(width, reg, rfp);
                let (res, f) = alu::logic_or(width, a, b);
                self.regs.write_short(width, r, rfp, res);
                self.set_flags(f);
                4
            }
            // Shifts / Rotates with `#4` count
            0xE8..=0xEF => {
                let count = self.fetch8(bus) & 0x0F;
                let val = self.regs.read(width, reg, rfp);
                let (res, f) =
                    alu::shift_rotate(ShiftOp::from_low3(op2), width, val, count, self.flags());
                self.regs.write(width, reg, rfp, res);
                self.set_flags(f);
                6
            }
            // CP r, R
            0xF0..=0xF7 => {
                let r = op2 & 0x07;
                let a = self.regs.read_short(width, r, rfp);
                let b = self.regs.read(width, reg, rfp);
                let (_, f) = alu::sub_with_borrow(width, a, b, false);
                self.set_flags(f);
                4
            }
            // Shifts / Rotates with `A` count
            0xF8..=0xFF => {
                let count = self.a() & 0x0F;
                let val = self.regs.read(width, reg, rfp);
                let (res, f) =
                    alu::shift_rotate(ShiftOp::from_low3(op2), width, val, count, self.flags());
                self.regs.write(width, reg, rfp, res);
                self.set_flags(f);
                6
            }
            _ => 4,
        }
    }

    // ------------------------------------------------------------------------
    // Table 3: Source Memory Prefix Sub-Opcode Dispatch
    // ------------------------------------------------------------------------

    fn exec_src_mem<B: Tlcs900hBus>(
        &mut self,
        bus: &mut B,
        width: Width,
        addr: u32,
        src_reg: Option<u8>,
        start_pc: u32,
    ) -> u32 {
        let op2 = self.fetch8(bus);
        let rfp = self.rfp();
        match op2 {
            0x04 => {
                // PUSH (M)
                let val = self.bus_read(bus, width, addr);
                self.push_width(bus, width, val);
                6 + width.bytes()
            }
            0x06 => {
                // RLD A, (M) (Byte)
                let m = self.bus_read8(bus, addr);
                let a = self.a();
                let new_m = (m << 4) | (a & 0x0F);
                let new_a = (a & 0xF0) | (m >> 4);
                self.bus_write8(bus, addr, new_m);
                self.set_a(new_a);
                let mut f = self.flags() & flags::C;
                if (new_a & 0x80) != 0 {
                    f |= flags::S;
                }
                if new_a == 0 {
                    f |= flags::Z;
                }
                if alu::even_parity(Width::Byte, u32::from(new_a)) {
                    f |= flags::V;
                }
                self.set_flags(f);
                12
            }
            0x07 => {
                // RRD A, (M) (Byte)
                let m = self.bus_read8(bus, addr);
                let a = self.a();
                let new_m = (a << 4) | (m >> 4);
                let new_a = (a & 0xF0) | (m & 0x0F);
                self.bus_write8(bus, addr, new_m);
                self.set_a(new_a);
                let mut f = self.flags() & flags::C;
                if (new_a & 0x80) != 0 {
                    f |= flags::S;
                }
                if new_a == 0 {
                    f |= flags::Z;
                }
                if alu::even_parity(Width::Byte, u32::from(new_a)) {
                    f |= flags::V;
                }
                self.set_flags(f);
                12
            }
            // Block Transfer: LDI / LDIR / LDD / LDDR
            0x10..=0x13 => {
                let s_reg = src_reg.unwrap_or(reg_code::XHL);
                let d_reg = s_reg.wrapping_sub(4);
                let step = width.bytes();
                let inc = (op2 & 0x02) == 0;
                let repeat = (op2 & 0x01) != 0;

                let src_ptr = self.regs.read32(s_reg, rfp);
                let dst_ptr = self.regs.read32(d_reg, rfp);
                let val = self.bus_read(bus, width, src_ptr);
                self.bus_write(bus, width, dst_ptr, val);

                if inc {
                    self.regs.write32(s_reg, rfp, src_ptr.wrapping_add(step));
                    self.regs.write32(d_reg, rfp, dst_ptr.wrapping_add(step));
                } else {
                    self.regs.write32(s_reg, rfp, src_ptr.wrapping_sub(step));
                    self.regs.write32(d_reg, rfp, dst_ptr.wrapping_sub(step));
                }

                let next_bc = self.bc().wrapping_sub(1);
                self.set_bc(next_bc);

                let mut f = self.flags() & !(flags::H | flags::V | flags::N);
                if next_bc != 0 {
                    f |= flags::V;
                    if repeat {
                        self.pc = start_pc;
                    }
                }
                self.set_flags(f);
                8
            }
            // Block Compare: CPI / CPIR / CPD / CPDR
            0x14..=0x17 => {
                let s_reg = src_reg.unwrap_or(reg_code::XHL);
                let step = width.bytes();
                let inc = (op2 & 0x02) == 0;
                let repeat = (op2 & 0x01) != 0;

                let src_ptr = self.regs.read32(s_reg, rfp);
                let mem_val = self.bus_read(bus, width, src_ptr);
                let acc = match width {
                    Width::Byte => u32::from(self.a()),
                    Width::Word => u32::from(self.wa()),
                    Width::Long => self.xwa(),
                };
                let (_, cmp_f) = alu::sub_with_borrow(width, acc, mem_val, false);

                if inc {
                    self.regs.write32(s_reg, rfp, src_ptr.wrapping_add(step));
                } else {
                    self.regs.write32(s_reg, rfp, src_ptr.wrapping_sub(step));
                }

                let next_bc = self.bc().wrapping_sub(1);
                self.set_bc(next_bc);

                let preserved_c = self.flags() & flags::C;
                let mut f = (cmp_f & (flags::S | flags::Z | flags::H)) | flags::N | preserved_c;
                let matched = (cmp_f & flags::Z) != 0;
                if next_bc != 0 {
                    f |= flags::V;
                    if repeat && !matched {
                        self.pc = start_pc;
                    }
                }
                self.set_flags(f);
                8
            }
            0x19 => {
                // LD (n16), (M)
                let dst = u32::from(self.fetch16(bus));
                let val = self.bus_read(bus, width, addr);
                self.bus_write(bus, width, dst, val);
                8 + width.bytes()
            }
            // LD r, (M)
            0x20..=0x27 => {
                let val = self.bus_read(bus, width, addr);
                self.regs.write_short(width, op2 & 0x07, rfp, val);
                4 + width.bytes()
            }
            // EX (M), r
            0x30..=0x37 => {
                let r = op2 & 0x07;
                let mem_val = self.bus_read(bus, width, addr);
                let reg_val = self.regs.read_short(width, r, rfp);
                self.bus_write(bus, width, addr, reg_val);
                self.regs.write_short(width, r, rfp, mem_val);
                8 + width.bytes()
            }
            // ALU (M), #imm
            0x38..=0x3F => {
                let imm = self.fetch_imm(bus, width);
                let a = self.bus_read(bus, width, addr);
                let (res, f, store) = self.exec_alu_op(op2 & 0x07, width, a, imm);
                if store {
                    self.bus_write(bus, width, addr, res);
                }
                self.set_flags(f);
                6 + width.bytes()
            }
            // MUL / MULS / DIV / DIVS dst, (M)
            0x40..=0x47 => {
                let dst = op2 & 0x07;
                match width {
                    Width::Byte => {
                        let s = self.bus_read8(bus, addr);
                        let res = alu::mul_u8(self.regs.read_short16(dst, rfp), s);
                        self.regs.write_short16(dst, rfp, res);
                        20
                    }
                    Width::Word => {
                        let s = self.bus_read16(bus, addr);
                        let res = alu::mul_u16(self.regs.read_short32(dst, rfp), s);
                        self.regs.write_short32(dst, rfp, res);
                        28
                    }
                    Width::Long => 4,
                }
            }
            0x48..=0x4F => {
                let dst = op2 & 0x07;
                match width {
                    Width::Byte => {
                        let s = self.bus_read8(bus, addr);
                        let res = alu::muls_i8(self.regs.read_short16(dst, rfp), s);
                        self.regs.write_short16(dst, rfp, res);
                        20
                    }
                    Width::Word => {
                        let s = self.bus_read16(bus, addr);
                        let res = alu::muls_i16(self.regs.read_short32(dst, rfp), s);
                        self.regs.write_short32(dst, rfp, res);
                        28
                    }
                    Width::Long => 4,
                }
            }
            0x50..=0x57 => {
                let dst = op2 & 0x07;
                match width {
                    Width::Byte => {
                        let s = self.bus_read8(bus, addr);
                        let (res, f) =
                            alu::div_u16_u8(self.regs.read_short16(dst, rfp), s, self.flags());
                        self.regs.write_short16(dst, rfp, res);
                        self.set_flags(f);
                        24
                    }
                    Width::Word => {
                        let s = self.bus_read16(bus, addr);
                        let (res, f) =
                            alu::div_u32_u16(self.regs.read_short32(dst, rfp), s, self.flags());
                        self.regs.write_short32(dst, rfp, res);
                        self.set_flags(f);
                        32
                    }
                    Width::Long => 4,
                }
            }
            0x58..=0x5F => {
                let dst = op2 & 0x07;
                match width {
                    Width::Byte => {
                        let s = self.bus_read8(bus, addr);
                        let (res, f) =
                            alu::divs_i16_i8(self.regs.read_short16(dst, rfp), s, self.flags());
                        self.regs.write_short16(dst, rfp, res);
                        self.set_flags(f);
                        26
                    }
                    Width::Word => {
                        let s = self.bus_read16(bus, addr);
                        let (res, f) =
                            alu::divs_i32_i16(self.regs.read_short32(dst, rfp), s, self.flags());
                        self.regs.write_short32(dst, rfp, res);
                        self.set_flags(f);
                        34
                    }
                    Width::Long => 4,
                }
            }
            // INC #3, (M) (updates S/Z/H/V/N, preserves C)
            0x60..=0x67 => {
                let step = match op2 & 0x07 {
                    0 => 8u32,
                    n => u32::from(n),
                };
                let val = self.bus_read(bus, width, addr);
                let (res, f) = alu::inc_flags(width, val, step, self.flags());
                self.bus_write(bus, width, addr, res);
                self.set_flags(f);
                6 + width.bytes()
            }
            // DEC #3, (M) (updates S/Z/H/V/N, preserves C)
            0x68..=0x6F => {
                let step = match op2 & 0x07 {
                    0 => 8u32,
                    n => u32::from(n),
                };
                let val = self.bus_read(bus, width, addr);
                let (res, f) = alu::dec_flags(width, val, step, self.flags());
                self.bus_write(bus, width, addr, res);
                self.set_flags(f);
                6 + width.bytes()
            }
            // 1-bit Shifts / Rotates on (M)
            0x78..=0x7F => {
                let val = self.bus_read(bus, width, addr);
                let (res, f) =
                    alu::shift_rotate(ShiftOp::from_low3(op2), width, val, 1, self.flags());
                self.bus_write(bus, width, addr, res);
                self.set_flags(f);
                8 + width.bytes()
            }
            // ALU r, (M) (`0x80..0xF7` with bit 3 == 0) & ALU (M), r (`0x88..0xFF` with bit 3 == 1)
            0x80..=0xFF => {
                let alu_idx = (op2 >> 4) - 8;
                let mem_is_dst = (op2 & 0x08) != 0;
                let r = op2 & 0x07;
                let mem_val = self.bus_read(bus, width, addr);
                let reg_val = self.regs.read_short(width, r, rfp);
                if mem_is_dst {
                    let (res, f, store) = self.exec_alu_op(alu_idx, width, mem_val, reg_val);
                    if store {
                        self.bus_write(bus, width, addr, res);
                    }
                    self.set_flags(f);
                    6 + width.bytes()
                } else {
                    let (res, f, store) = self.exec_alu_op(alu_idx, width, reg_val, mem_val);
                    if store {
                        self.regs.write_short(width, r, rfp, res);
                    }
                    self.set_flags(f);
                    4 + width.bytes()
                }
            }
            _ => 4,
        }
    }

    // ------------------------------------------------------------------------
    // Table 4: Destination Memory Prefix Sub-Opcode Dispatch (`0xB0..0xBF`, `0xF0..0xF5`)
    // ------------------------------------------------------------------------

    fn exec_dst_mem<B: Tlcs900hBus>(&mut self, bus: &mut B, addr: u32) -> u32 {
        let op2 = self.fetch8(bus);
        let rfp = self.rfp();
        match op2 {
            0x00 => {
                // LD (M), #8
                let imm = self.fetch8(bus);
                self.bus_write8(bus, addr, imm);
                5
            }
            0x02 => {
                // LDW (M), #16
                let imm = self.fetch16(bus);
                self.bus_write16(bus, addr, imm);
                7
            }
            0x04 => {
                // POP (M) (8-bit)
                let val = self.pop8(bus);
                self.bus_write8(bus, addr, val);
                7
            }
            0x06 => {
                // POPW (M) (16-bit)
                let val = self.pop16(bus);
                self.bus_write16(bus, addr, val);
                9
            }
            0x14 => {
                // LD (M), (n16) (8-bit)
                let src = u32::from(self.fetch16(bus));
                let val = self.bus_read8(bus, src);
                self.bus_write8(bus, addr, val);
                9
            }
            0x16 => {
                // LDW (M), (n16) (16-bit)
                let src = u32::from(self.fetch16(bus));
                let val = self.bus_read16(bus, src);
                self.bus_write16(bus, addr, val);
                11
            }
            // LDA rr, M (16-bit effective address load)
            0x20..=0x27 => {
                self.regs.write_short16(op2 & 0x07, rfp, addr as u16);
                4
            }
            // ANDCF / ORCF / XORCF / LDCF / STCF A, (M)
            0x28..=0x2C => {
                let bit = self.a() & 0x07;
                self.exec_cf_bit_mem(bus, op2 - 0x28, addr, bit);
                8
            }
            // LDA xrr, M (32-bit effective address load)
            0x30..=0x37 => {
                self.regs.write_short32(op2 & 0x07, rfp, addr & ADDR_MASK);
                4
            }
            // LD (M), r (8-bit)
            0x40..=0x47 => {
                let val = self.regs.read_short8(op2 & 0x07, rfp);
                self.bus_write8(bus, addr, val);
                4
            }
            // LD (M), rr (16-bit)
            0x50..=0x57 => {
                let val = self.regs.read_short16(op2 & 0x07, rfp);
                self.bus_write16(bus, addr, val);
                5
            }
            // LD (M), xrr (32-bit)
            0x60..=0x67 => {
                let val = self.regs.read_short32(op2 & 0x07, rfp);
                self.bus_write32(bus, addr, val);
                7
            }
            // ANDCF / ORCF / XORCF / LDCF / STCF #3, (M)
            0x80..=0x87 => {
                self.exec_cf_bit_mem(bus, 0, addr, op2 & 0x07);
                8
            }
            0x88..=0x8F => {
                self.exec_cf_bit_mem(bus, 1, addr, op2 & 0x07);
                8
            }
            0x90..=0x97 => {
                self.exec_cf_bit_mem(bus, 2, addr, op2 & 0x07);
                8
            }
            0x98..=0x9F => {
                self.exec_cf_bit_mem(bus, 3, addr, op2 & 0x07);
                8
            }
            0xA0..=0xA7 => {
                self.exec_cf_bit_mem(bus, 4, addr, op2 & 0x07);
                8
            }
            // TSET #3, (M)
            0xA8..=0xAF => {
                let mask = 1u8 << (op2 & 0x07);
                let val = self.bus_read8(bus, addr);
                self.set_flags(alu::bit_test_flags((val & mask) != 0, self.flags()));
                self.bus_write8(bus, addr, val | mask);
                8
            }
            // RES #3, (M)
            0xB0..=0xB7 => {
                let mask = 1u8 << (op2 & 0x07);
                let val = self.bus_read8(bus, addr);
                self.bus_write8(bus, addr, val & !mask);
                8
            }
            // SET #3, (M)
            0xB8..=0xBF => {
                let mask = 1u8 << (op2 & 0x07);
                let val = self.bus_read8(bus, addr);
                self.bus_write8(bus, addr, val | mask);
                8
            }
            // CHG #3, (M)
            0xC0..=0xC7 => {
                let mask = 1u8 << (op2 & 0x07);
                let val = self.bus_read8(bus, addr);
                self.bus_write8(bus, addr, val ^ mask);
                8
            }
            // BIT #3, (M)
            0xC8..=0xCF => {
                let mask = 1u8 << (op2 & 0x07);
                let val = self.bus_read8(bus, addr);
                self.set_flags(alu::bit_test_flags((val & mask) != 0, self.flags()));
                6
            }
            // JP cc, M
            0xD0..=0xDF => {
                if Condition::from_nibble(op2).eval(self.flags()) {
                    self.pc = addr & ADDR_MASK;
                    8
                } else {
                    4
                }
            }
            // CALL cc, M
            0xE0..=0xEF => {
                if Condition::from_nibble(op2).eval(self.flags()) {
                    self.push32(bus, self.pc);
                    self.pc = addr & ADDR_MASK;
                    12
                } else {
                    6
                }
            }
            // RET cc (`0xB0 0xF0..0xFF`)
            0xF0..=0xFF => {
                if Condition::from_nibble(op2).eval(self.flags()) {
                    self.pc = self.pop32(bus) & ADDR_MASK;
                    12
                } else {
                    6
                }
            }
            _ => 4,
        }
    }

    // ------------------------------------------------------------------------
    // Shared ALU & Carry-Bit Helpers
    // ------------------------------------------------------------------------

    /// Execute one of the 8 core ALU ops (`0=ADD, 1=ADC, 2=SUB, 3=SBC, 4=AND, 5=XOR, 6=OR, 7=CP`).
    /// Returns `(result, new_flags, write_back)`.
    #[inline]
    fn exec_alu_op(&self, kind: u8, width: Width, a: u32, b: u32) -> (u32, u8, bool) {
        let cin = (self.flags() & flags::C) != 0;
        match kind & 0x07 {
            0 => {
                let (r, f) = alu::add_with_carry(width, a, b, false);
                (r, f, true)
            }
            1 => {
                let (r, f) = alu::add_with_carry(width, a, b, cin);
                (r, f, true)
            }
            2 => {
                let (r, f) = alu::sub_with_borrow(width, a, b, false);
                (r, f, true)
            }
            3 => {
                let (r, f) = alu::sub_with_borrow(width, a, b, cin);
                (r, f, true)
            }
            4 => {
                let (r, f) = alu::logic_and(width, a, b);
                (r, f, true)
            }
            5 => {
                let (r, f) = alu::logic_xor(width, a, b);
                (r, f, true)
            }
            6 => {
                let (r, f) = alu::logic_or(width, a, b);
                (r, f, true)
            }
            _ => {
                let (r, f) = alu::sub_with_borrow(width, a, b, false);
                (r, f, false)
            }
        }
    }

    /// Carry-flag bit ops on register `reg`: `0=ANDCF, 1=ORCF, 2=XORCF, 3=LDCF, 4=STCF`.
    fn exec_cf_bit_reg(&mut self, kind: u8, width: Width, reg: u8, bit: u8) {
        let rfp = self.rfp();
        let mask = 1u32 << bit;
        let val = self.regs.read(width, reg, rfp);
        let bit_set = (val & mask) != 0;
        let cur_c = (self.flags() & flags::C) != 0;
        match kind {
            0 => self.set_carry(cur_c && bit_set),
            1 => self.set_carry(cur_c || bit_set),
            2 => self.set_carry(cur_c ^ bit_set),
            3 => self.set_carry(bit_set),
            4 => {
                let next = if cur_c { val | mask } else { val & !mask };
                self.regs.write(width, reg, rfp, next);
            }
            _ => {}
        }
    }

    /// Carry-flag bit ops on memory byte `(addr)`: `0=ANDCF, 1=ORCF, 2=XORCF, 3=LDCF, 4=STCF`.
    fn exec_cf_bit_mem<B: Tlcs900hBus>(&mut self, bus: &mut B, kind: u8, addr: u32, bit: u8) {
        let mask = 1u8 << (bit & 0x07);
        let val = self.bus_read8(bus, addr);
        let bit_set = (val & mask) != 0;
        let cur_c = (self.flags() & flags::C) != 0;
        match kind {
            0 => self.set_carry(cur_c && bit_set),
            1 => self.set_carry(cur_c || bit_set),
            2 => self.set_carry(cur_c ^ bit_set),
            3 => self.set_carry(bit_set),
            4 => {
                let next = if cur_c { val | mask } else { val & !mask };
                self.bus_write8(bus, addr, next);
            }
            _ => {}
        }
    }

    #[inline]
    fn set_carry(&mut self, c: bool) {
        let f = if c {
            self.flags() | flags::C
        } else {
            self.flags() & !flags::C
        };
        self.set_flags(f);
    }
}
