// SPDX-License-Identifier: MIT
//! Primary x86 instruction execution driver (`step_one`, `exec_decoded`),
//! interrupt/NMI/TF/HLT dispatch, atomic fault restartability, effective address
//! computation, and all primary 1-byte opcodes (`0x00..=0xFF`).

use crate::alu;
use crate::bus::X86Bus;
use crate::decode::{decode_insn, pfx, DecodedInsn};
use crate::exec_0f::exec_0f;
use crate::exec_v30::exec_v30;
use crate::fpu::exec_x87;
use crate::mmu::{CpuResult, X86Fault};
use crate::state::{cr0, eflags, exc, reg, seg, X86State};

/// Outcome of executing one x86 instruction.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct StepResult {
    /// Architectural cycles consumed by this step.
    pub cycles: u32,
    /// True if an exception, interrupt, halt, or control-flow change broke sequential flow.
    pub broke_block: bool,
}

impl X86State {
    // ========================================================================
    // Effective Address & ModR/M Operand Helpers
    // ========================================================================

    /// Compute `(seg_idx, offset)` for a memory ModR/M operand (`(insn.modrm >> 6) != 3`).
    #[inline]
    pub fn compute_ea(&self, insn: DecodedInsn) -> (usize, u32) {
        let m = insn.modrm >> 6;
        let rm = insn.modrm & 7;
        let (default_seg, offset) = if insn.addr32 {
            if rm == 4 {
                let scale = insn.sib >> 6;
                let index = (insn.sib >> 3) & 7;
                let base = insn.sib & 7;
                let idx_val = if index == 4 {
                    0
                } else {
                    self.gpr[index as usize] << scale
                };
                let (dseg, base_val) = if base == 5 && m == 0 {
                    (seg::DS, 0)
                } else {
                    let s = if base == 4 || base == 5 {
                        seg::SS
                    } else {
                        seg::DS
                    };
                    (s, self.gpr[base as usize])
                };
                (dseg, base_val.wrapping_add(idx_val).wrapping_add(insn.disp))
            } else if rm == 5 && m == 0 {
                (seg::DS, insn.disp)
            } else {
                let dseg = if rm == 4 || rm == 5 { seg::SS } else { seg::DS };
                (dseg, self.gpr[rm as usize].wrapping_add(insn.disp))
            }
        } else {
            let (dseg, base_val) = match rm {
                0 => (
                    seg::DS,
                    self.reg16(reg::BX).wrapping_add(self.reg16(reg::SI)),
                ),
                1 => (
                    seg::DS,
                    self.reg16(reg::BX).wrapping_add(self.reg16(reg::DI)),
                ),
                2 => (
                    seg::SS,
                    self.reg16(reg::BP).wrapping_add(self.reg16(reg::SI)),
                ),
                3 => (
                    seg::SS,
                    self.reg16(reg::BP).wrapping_add(self.reg16(reg::DI)),
                ),
                4 => (seg::DS, self.reg16(reg::SI)),
                5 => (seg::DS, self.reg16(reg::DI)),
                6 => {
                    if m == 0 {
                        (seg::DS, 0)
                    } else {
                        (seg::SS, self.reg16(reg::BP))
                    }
                }
                _ => (seg::DS, self.reg16(reg::BX)),
            };
            (dseg, u32::from(base_val.wrapping_add(insn.disp as u16)))
        };
        let seg_idx = insn.seg_override_opt().unwrap_or(default_seg);
        (seg_idx, offset)
    }

    #[inline]
    pub fn read_rm8<B: X86Bus>(&mut self, bus: &mut B, insn: DecodedInsn) -> CpuResult<u8> {
        if (insn.modrm >> 6) == 3 {
            Ok(self.reg8(insn.modrm & 7))
        } else {
            let (s, off) = self.compute_ea(insn);
            self.read_mem8(bus, s, off)
        }
    }

    #[inline]
    pub fn write_rm8<B: X86Bus>(
        &mut self,
        bus: &mut B,
        insn: DecodedInsn,
        val: u8,
    ) -> CpuResult<()> {
        if (insn.modrm >> 6) == 3 {
            self.set_reg8(insn.modrm & 7, val);
            Ok(())
        } else {
            let (s, off) = self.compute_ea(insn);
            self.write_mem8(bus, s, off, val)
        }
    }

    #[inline]
    pub fn read_rm16<B: X86Bus>(&mut self, bus: &mut B, insn: DecodedInsn) -> CpuResult<u16> {
        if (insn.modrm >> 6) == 3 {
            Ok(self.reg16((insn.modrm & 7) as usize))
        } else {
            let (s, off) = self.compute_ea(insn);
            self.read_mem16(bus, s, off)
        }
    }

    #[inline]
    pub fn write_rm16<B: X86Bus>(
        &mut self,
        bus: &mut B,
        insn: DecodedInsn,
        val: u16,
    ) -> CpuResult<()> {
        if (insn.modrm >> 6) == 3 {
            self.set_reg16((insn.modrm & 7) as usize, val);
            Ok(())
        } else {
            let (s, off) = self.compute_ea(insn);
            self.write_mem16(bus, s, off, val)
        }
    }

    #[inline]
    pub fn read_rm32<B: X86Bus>(&mut self, bus: &mut B, insn: DecodedInsn) -> CpuResult<u32> {
        if (insn.modrm >> 6) == 3 {
            Ok(self.reg32((insn.modrm & 7) as usize))
        } else {
            let (s, off) = self.compute_ea(insn);
            self.read_mem32(bus, s, off)
        }
    }

    #[inline]
    pub fn write_rm32<B: X86Bus>(
        &mut self,
        bus: &mut B,
        insn: DecodedInsn,
        val: u32,
    ) -> CpuResult<()> {
        if (insn.modrm >> 6) == 3 {
            self.set_reg32((insn.modrm & 7) as usize, val);
            Ok(())
        } else {
            let (s, off) = self.compute_ea(insn);
            self.write_mem32(bus, s, off, val)
        }
    }

    // ========================================================================
    // Interrupt / NMI / Trap Polling & Single-Step Execution
    // ========================================================================

    /// Check and deliver pending NMI, single-step `#DB` trap, or maskable IRQ.
    /// Returns `Some(cycles)` if an interrupt/trap was dispatched.
    pub fn check_pending_interrupt<B: X86Bus>(&mut self, bus: &mut B) -> Option<u32> {
        if self.shutdown {
            return None;
        }
        // Pending single-step trap from previous instruction (unless inhibited).
        if self.trap_pending && self.inhibit_irq == 0 {
            self.trap_pending = false;
            self.handle_fault(bus, X86Fault::Debug);
            self.cycles = self.cycles.wrapping_add(20);
            return Some(20);
        }
        // NMI has priority over maskable IRQ.
        if self.inhibit_irq == 0 && bus.nmi_pending() {
            self.halted = false;
            if let Err(fault) = self.deliver_interrupt(bus, exc::NMI, false, None) {
                self.handle_fault(bus, fault);
            }
            self.cycles = self.cycles.wrapping_add(24);
            return Some(24);
        }
        // Maskable IRQ (requires IF == 1 and no STI/MOV-SS shadow).
        if self.inhibit_irq == 0 && (self.eflags & eflags::IF) != 0 {
            if let Some(vec) = bus.irq_ack() {
                self.halted = false;
                if let Err(fault) = self.deliver_interrupt(bus, vec, false, None) {
                    self.handle_fault(bus, fault);
                }
                self.cycles = self.cycles.wrapping_add(24);
                return Some(24);
            }
        }
        None
    }

    /// Fetch, decode, and execute one architectural instruction (reference single-step path).
    #[inline]
    pub fn step_one<B: X86Bus>(&mut self, bus: &mut B) -> StepResult {
        self.step_one_budgeted(bus, u32::MAX)
    }

    /// Fetch, decode, and execute one architectural instruction within `max_cycles`
    /// (chunking long `REP` string instructions so hardware IRQs can preempt cleanly).
    pub fn step_one_budgeted<B: X86Bus>(&mut self, bus: &mut B, max_cycles: u32) -> StepResult {
        self.clear_dirty_pages();

        if self.shutdown {
            self.cycles = self.cycles.wrapping_add(1);
            return StepResult {
                cycles: 1,
                broke_block: true,
            };
        }

        if let Some(c) = self.check_pending_interrupt(bus) {
            return StepResult {
                cycles: c,
                broke_block: true,
            };
        }

        if self.halted {
            self.cycles = self.cycles.wrapping_add(1);
            return StepResult {
                cycles: 1,
                broke_block: true,
            };
        }

        let start_eip = self.effective_eip();
        let default_32 = self.cs_is_32();
        let model = self.model;

        let decoded = decode_insn(model, default_32, start_eip, |off| {
            self.fetch_code8(bus, off)
        });

        match decoded {
            Ok(insn) => self.exec_decoded_budgeted(bus, insn, max_cycles),
            Err(fault) => {
                self.eip = start_eip;
                self.handle_fault(bus, fault);
                self.cycles = self.cycles.wrapping_add(20);
                StepResult {
                    cycles: 20,
                    broke_block: true,
                }
            }
        }
    }

    /// Execute one already-decoded [`DecodedInsn`] with exact atomic fault restartability.
    ///
    /// Called identically by [`X86State::step_one`] and Stage 1 [`crate::DecodedBlockCache`],
    /// guaranteeing 100% bit-exact parity across both executors.
    #[inline]
    pub fn exec_decoded<B: X86Bus>(&mut self, bus: &mut B, insn: DecodedInsn) -> StepResult {
        self.exec_decoded_budgeted(bus, insn, u32::MAX)
    }

    /// Execute one already-decoded [`DecodedInsn`] within `max_cycles` (allowing long `REP`
    /// string instructions to yield between iterations so hardware IRQs preempt cleanly).
    pub fn exec_decoded_budgeted<B: X86Bus>(
        &mut self,
        bus: &mut B,
        insn: DecodedInsn,
        max_cycles: u32,
    ) -> StepResult {
        self.clear_dirty_pages();

        let start_eip = self.effective_eip();
        let saved_gpr = self.gpr;
        let saved_eflags = self.eflags;
        let saved_segs = self.segs;
        let saved_cpl = self.cpl;
        let tf_at_start = (self.eflags & eflags::TF) != 0;

        // Advance EIP past instruction bytes before execution (matching architectural IP).
        let next_eip = if self.cs_is_32() {
            start_eip.wrapping_add(u32::from(insn.len))
        } else {
            (start_eip.wrapping_add(u32::from(insn.len))) & 0xFFFF
        };
        self.eip = next_eip;

        let is_rep_string = !insn.is_0f()
            && (insn.prefixes & (pfx::REPE | pfx::REPNE | pfx::V30_REPC | pfx::V30_REPNC)) != 0
            && matches!(
                insn.opcode,
                0x6C..=0x6F | 0xA4..=0xA7 | 0xAA..=0xAF
            );

        let result = if insn.is_0f() {
            if self.model.is_v30() {
                exec_v30(self, bus, insn)
            } else {
                exec_0f(self, bus, insn)
            }
        } else {
            self.exec_primary(bus, insn, start_eip, max_cycles)
        };

        match result {
            Ok(cycles) => {
                // Decrement STI / MOV-SS interrupt shadow counter.
                if self.inhibit_irq > 0 {
                    self.inhibit_irq -= 1;
                }
                if tf_at_start && self.inhibit_irq == 0 && (self.eflags & eflags::TF) != 0 {
                    self.trap_pending = true;
                }
                // Clear RF after successful instruction completion (386+).
                self.eflags &= !eflags::RF;
                self.cycles = self.cycles.wrapping_add(u64::from(cycles));
                StepResult {
                    cycles,
                    broke_block: insn.is_terminator() || self.halted || self.trap_pending,
                }
            }
            Err(fault) => {
                // Atomic restartability rollback!
                // - For REP string ops: preserve ESI/EDI/ECX progress, roll back EIP to REP prefix.
                // - For 8086/8088 #DE: IP points to NEXT instruction (hardware 8086 quirk!).
                // - For traps (#BP/#OF): EIP stays at next instruction.
                // - For all other faults (#PF, #GP, #SS, #NP, #TS, #UD, #NM, #BR, 286/386 #DE):
                //   restore full register/EIP/segment checkpoint before delivering exception!
                if is_rep_string {
                    self.eip = start_eip;
                } else if fault.is_trap()
                    || (matches!(fault, X86Fault::DivideError) && self.model.is_8086_class())
                {
                    // Keep post-instruction EIP.
                } else {
                    self.gpr = saved_gpr;
                    self.eflags = saved_eflags;
                    self.segs = saved_segs;
                    self.cpl = saved_cpl;
                    self.eip = start_eip;
                }
                if self.inhibit_irq > 0 {
                    self.inhibit_irq -= 1;
                }
                self.handle_fault(bus, fault);
                self.cycles = self.cycles.wrapping_add(24);
                StepResult {
                    cycles: 24,
                    broke_block: true,
                }
            }
        }
    }

    // ========================================================================
    // Primary 1-Byte Opcode Dispatch (`0x00..=0xFF`)
    // ========================================================================

    fn exec_primary<B: X86Bus>(
        &mut self,
        bus: &mut B,
        insn: DecodedInsn,
        start_eip: u32,
        max_cycles: u32,
    ) -> CpuResult<u32> {
        let op = insn.opcode;
        let op32 = insn.op32;
        let addr32 = insn.addr32;
        let reg_field = ((insn.modrm >> 3) & 7) as usize;
        let rm_field = (insn.modrm & 7) as usize;

        match op {
            // ---- ALU r/m8, r8 ----
            0x00 | 0x08 | 0x10 | 0x18 | 0x20 | 0x28 | 0x30 | 0x38 => {
                let alu_op = (op >> 3) & 7;
                let a = self.read_rm8(bus, insn)?;
                let b = self.reg8(reg_field as u8);
                let (res, fl) = alu::alu8(alu_op, a, b, self.eflags);
                if alu_op != 7 {
                    self.write_rm8(bus, insn, res)?;
                }
                self.eflags = self.normalize_eflags(fl);
                Ok(if (insn.modrm >> 6) == 3 { 2 } else { 7 })
            }
            // ---- ALU r/m16/32, r16/32 ----
            0x01 | 0x09 | 0x11 | 0x19 | 0x21 | 0x29 | 0x31 | 0x39 => {
                let alu_op = (op >> 3) & 7;
                if op32 {
                    let a = self.read_rm32(bus, insn)?;
                    let b = self.reg32(reg_field);
                    let (res, fl) = alu::alu32(alu_op, a, b, self.eflags);
                    if alu_op != 7 {
                        self.write_rm32(bus, insn, res)?;
                    }
                    self.eflags = self.normalize_eflags(fl);
                } else {
                    let a = self.read_rm16(bus, insn)?;
                    let b = self.reg16(reg_field);
                    let (res, fl) = alu::alu16(alu_op, a, b, self.eflags);
                    if alu_op != 7 {
                        self.write_rm16(bus, insn, res)?;
                    }
                    self.eflags = self.normalize_eflags(fl);
                }
                Ok(if (insn.modrm >> 6) == 3 { 2 } else { 7 })
            }
            // ---- ALU r8, r/m8 ----
            0x02 | 0x0A | 0x12 | 0x1A | 0x22 | 0x2A | 0x32 | 0x3A => {
                let alu_op = (op >> 3) & 7;
                let a = self.reg8(reg_field as u8);
                let b = self.read_rm8(bus, insn)?;
                let (res, fl) = alu::alu8(alu_op, a, b, self.eflags);
                if alu_op != 7 {
                    self.set_reg8(reg_field as u8, res);
                }
                self.eflags = self.normalize_eflags(fl);
                Ok(if (insn.modrm >> 6) == 3 { 2 } else { 6 })
            }
            // ---- ALU r16/32, r/m16/32 ----
            0x03 | 0x0B | 0x13 | 0x1B | 0x23 | 0x2B | 0x33 | 0x3B => {
                let alu_op = (op >> 3) & 7;
                if op32 {
                    let a = self.reg32(reg_field);
                    let b = self.read_rm32(bus, insn)?;
                    let (res, fl) = alu::alu32(alu_op, a, b, self.eflags);
                    if alu_op != 7 {
                        self.set_reg32(reg_field, res);
                    }
                    self.eflags = self.normalize_eflags(fl);
                } else {
                    let a = self.reg16(reg_field);
                    let b = self.read_rm16(bus, insn)?;
                    let (res, fl) = alu::alu16(alu_op, a, b, self.eflags);
                    if alu_op != 7 {
                        self.set_reg16(reg_field, res);
                    }
                    self.eflags = self.normalize_eflags(fl);
                }
                Ok(if (insn.modrm >> 6) == 3 { 2 } else { 6 })
            }
            // ---- ALU AL, imm8 ----
            0x04 | 0x0C | 0x14 | 0x1C | 0x24 | 0x2C | 0x34 | 0x3C => {
                let alu_op = (op >> 3) & 7;
                let a = self.reg8(0);
                let (res, fl) = alu::alu8(alu_op, a, insn.imm as u8, self.eflags);
                if alu_op != 7 {
                    self.set_reg8(0, res);
                }
                self.eflags = self.normalize_eflags(fl);
                Ok(2)
            }
            // ---- ALU AX/EAX, imm16/32 ----
            0x05 | 0x0D | 0x15 | 0x1D | 0x25 | 0x2D | 0x35 | 0x3D => {
                let alu_op = (op >> 3) & 7;
                if op32 {
                    let a = self.reg32(reg::EAX);
                    let (res, fl) = alu::alu32(alu_op, a, insn.imm, self.eflags);
                    if alu_op != 7 {
                        self.set_reg32(reg::EAX, res);
                    }
                    self.eflags = self.normalize_eflags(fl);
                } else {
                    let a = self.reg16(reg::AX);
                    let (res, fl) = alu::alu16(alu_op, a, insn.imm as u16, self.eflags);
                    if alu_op != 7 {
                        self.set_reg16(reg::AX, res);
                    }
                    self.eflags = self.normalize_eflags(fl);
                }
                Ok(2)
            }

            // ---- PUSH / POP ES, CS, SS, DS ----
            0x06 | 0x0E | 0x16 | 0x1E => {
                let s = ((op >> 3) & 3) as usize;
                let sel = self.segs[s].selector;
                if op32 {
                    self.push32(bus, u32::from(sel))?;
                } else {
                    self.push16(bus, sel)?;
                }
                Ok(4)
            }
            0x07 | 0x17 | 0x1F => {
                let s = ((op >> 3) & 3) as usize;
                let sel = if op32 {
                    self.pop32(bus)? as u16
                } else {
                    self.pop16(bus)?
                };
                self.load_seg_reg(bus, s, sel)?;
                if s == seg::SS {
                    self.inhibit_irq = 2;
                }
                Ok(8)
            }
            0x0F => {
                if self.model.is_8086_class() {
                    // 8086/8088 -> POP CS!
                    let sel = self.pop16(bus)?;
                    self.segs[seg::CS] = crate::state::SegmentReg::new_real_code(sel);
                    Ok(8)
                } else {
                    // NEC V30MZ omits legacy V30 0x0F extensions -> #UD.
                    Err(X86Fault::InvalidOpcode)
                }
            }

            // ---- BCD: DAA, DAS, AAA, AAS ----
            0x27 => {
                let (al, fl) = alu::daa(self.reg8(0), self.eflags);
                self.set_reg8(0, al);
                self.eflags = self.normalize_eflags(fl);
                Ok(4)
            }
            0x2F => {
                let (al, fl) = alu::das(self.reg8(0), self.eflags);
                self.set_reg8(0, al);
                self.eflags = self.normalize_eflags(fl);
                Ok(4)
            }
            0x37 => {
                let (ax, fl) = alu::aaa(self.reg16(reg::AX), self.eflags, self.model);
                self.set_reg16(reg::AX, ax);
                self.eflags = self.normalize_eflags(fl);
                Ok(4)
            }
            0x3F => {
                let (ax, fl) = alu::aas(self.reg16(reg::AX), self.eflags, self.model);
                self.set_reg16(reg::AX, ax);
                self.eflags = self.normalize_eflags(fl);
                Ok(4)
            }

            // ---- INC / DEC r16/32 ----
            0x40..=0x47 => {
                let r = (op & 7) as usize;
                if op32 {
                    let (res, fl) = alu::inc32(self.reg32(r), self.eflags);
                    self.set_reg32(r, res);
                    self.eflags = self.normalize_eflags(fl);
                } else {
                    let (res, fl) = alu::inc16(self.reg16(r), self.eflags);
                    self.set_reg16(r, res);
                    self.eflags = self.normalize_eflags(fl);
                }
                Ok(2)
            }
            0x48..=0x4F => {
                let r = (op & 7) as usize;
                if op32 {
                    let (res, fl) = alu::dec32(self.reg32(r), self.eflags);
                    self.set_reg32(r, res);
                    self.eflags = self.normalize_eflags(fl);
                } else {
                    let (res, fl) = alu::dec16(self.reg16(r), self.eflags);
                    self.set_reg16(r, res);
                    self.eflags = self.normalize_eflags(fl);
                }
                Ok(2)
            }

            // ---- PUSH r16/32 (with strict 8086 PUSH SP decremented quirk!) ----
            0x50..=0x57 => {
                let r = (op & 7) as usize;
                if op32 {
                    let val = self.reg32(r);
                    self.push32(bus, val)?;
                } else {
                    let val = if r == reg::SP && self.model.is_8086_class() {
                        self.reg16(reg::SP).wrapping_sub(2)
                    } else {
                        self.reg16(r)
                    };
                    self.push16(bus, val)?;
                }
                Ok(4)
            }
            // ---- POP r16/32 ----
            0x58..=0x5F => {
                let r = (op & 7) as usize;
                if op32 {
                    let v = self.pop32(bus)?;
                    self.set_reg32(r, v);
                } else {
                    let v = self.pop16(bus)?;
                    self.set_reg16(r, v);
                }
                Ok(4)
            }

            // ---- 0x60..=0x6F: 8086 Jcc aliases vs 186+/V30/286/386 ----
            0x60..=0x6F if self.model.is_8086_class() => {
                if alu::eval_cc(op & 0x0F, self.eflags) {
                    self.eip = self.eip.wrapping_add(insn.imm) & 0xFFFF;
                    Ok(16)
                } else {
                    Ok(4)
                }
            }
            0x60 => {
                // PUSHA / PUSHAD
                if op32 {
                    let temp = self.reg32(reg::ESP);
                    let vals = [
                        self.reg32(reg::EAX),
                        self.reg32(reg::ECX),
                        self.reg32(reg::EDX),
                        self.reg32(reg::EBX),
                        temp,
                        self.reg32(reg::EBP),
                        self.reg32(reg::ESI),
                        self.reg32(reg::EDI),
                    ];
                    for v in vals {
                        self.push32(bus, v)?;
                    }
                } else {
                    let temp = self.reg16(reg::SP);
                    let vals = [
                        self.reg16(reg::AX),
                        self.reg16(reg::CX),
                        self.reg16(reg::DX),
                        self.reg16(reg::BX),
                        temp,
                        self.reg16(reg::BP),
                        self.reg16(reg::SI),
                        self.reg16(reg::DI),
                    ];
                    for v in vals {
                        self.push16(bus, v)?;
                    }
                }
                Ok(18)
            }
            0x61 => {
                // POPA / POPAD
                if op32 {
                    let edi = self.pop32(bus)?;
                    let esi = self.pop32(bus)?;
                    let ebp = self.pop32(bus)?;
                    let _ = self.pop32(bus)?; // skip ESP
                    let ebx = self.pop32(bus)?;
                    let edx = self.pop32(bus)?;
                    let ecx = self.pop32(bus)?;
                    let eax = self.pop32(bus)?;
                    self.set_reg32(reg::EDI, edi);
                    self.set_reg32(reg::ESI, esi);
                    self.set_reg32(reg::EBP, ebp);
                    self.set_reg32(reg::EBX, ebx);
                    self.set_reg32(reg::EDX, edx);
                    self.set_reg32(reg::ECX, ecx);
                    self.set_reg32(reg::EAX, eax);
                } else {
                    let di = self.pop16(bus)?;
                    let si = self.pop16(bus)?;
                    let bp = self.pop16(bus)?;
                    let _ = self.pop16(bus)?;
                    let bx = self.pop16(bus)?;
                    let dx = self.pop16(bus)?;
                    let cx = self.pop16(bus)?;
                    let ax = self.pop16(bus)?;
                    self.set_reg16(reg::DI, di);
                    self.set_reg16(reg::SI, si);
                    self.set_reg16(reg::BP, bp);
                    self.set_reg16(reg::BX, bx);
                    self.set_reg16(reg::DX, dx);
                    self.set_reg16(reg::CX, cx);
                    self.set_reg16(reg::AX, ax);
                }
                Ok(24)
            }
            0x62 => {
                // BOUND r, m
                if (insn.modrm >> 6) == 3 {
                    return Err(X86Fault::InvalidOpcode);
                }
                let (s, off) = self.compute_ea(insn);
                if op32 {
                    let idx = self.reg32(reg_field) as i32;
                    let lo = self.read_mem32(bus, s, off)? as i32;
                    let hi = self.read_mem32(bus, s, off.wrapping_add(4))? as i32;
                    if idx < lo || idx > hi {
                        return Err(X86Fault::BoundRange);
                    }
                } else {
                    let idx = self.reg16(reg_field) as i16;
                    let lo = self.read_mem16(bus, s, off)? as i16;
                    let hi = self.read_mem16(bus, s, off.wrapping_add(2))? as i16;
                    if idx < lo || idx > hi {
                        return Err(X86Fault::BoundRange);
                    }
                }
                Ok(10)
            }
            0x63..=0x67 if self.model.is_v30mz() => {
                // NEC V30MZ executes 0x63..=0x67 as 1-byte, 1-cycle NOPs.
                Ok(1)
            }
            0x63 => {
                // ARPL r/m16, r16 (valid only in 286/386 protected mode!)
                if !self.is_pm() || self.is_v86() {
                    return Err(X86Fault::InvalidOpcode);
                }
                let dst = self.read_rm16(bus, insn)?;
                let src = self.reg16(reg_field);
                if (dst & 3) < (src & 3) {
                    let new_dst = (dst & !3) | (src & 3);
                    self.write_rm16(bus, insn, new_dst)?;
                    self.set_flag(eflags::ZF, true);
                } else {
                    self.set_flag(eflags::ZF, false);
                }
                Ok(20)
            }
            0x64..=0x67 => Err(X86Fault::InvalidOpcode),
            0x68 | 0x6A => {
                if op32 {
                    self.push32(bus, insn.imm)?;
                } else {
                    self.push16(bus, insn.imm as u16)?;
                }
                Ok(4)
            }
            0x69 | 0x6B => {
                // IMUL r, r/m, imm
                if op32 {
                    let a = self.read_rm32(bus, insn)? as i32 as i64;
                    let b = insn.imm as i32 as i64;
                    let prod = a * b;
                    let res = prod as i32 as u32;
                    let ov = prod != i64::from(prod as i32);
                    self.set_reg32(reg_field, res);
                    self.set_flag(eflags::CF, ov);
                    self.set_flag(eflags::OF, ov);
                } else {
                    let a = self.read_rm16(bus, insn)? as i16 as i32;
                    let b = insn.imm as i16 as i32;
                    let prod = a * b;
                    let res = prod as i16 as u16;
                    let ov = prod != i32::from(prod as i16);
                    self.set_reg16(reg_field, res);
                    self.set_flag(eflags::CF, ov);
                    self.set_flag(eflags::OF, ov);
                }
                Ok(22)
            }
            0x6C..=0x6F => self.exec_string_op(bus, insn, start_eip, max_cycles),

            // ---- Jcc rel8 ----
            0x70..=0x7F => {
                if alu::eval_cc(op & 0x0F, self.eflags) {
                    let target = self.eip.wrapping_add(insn.imm);
                    let target = if op32 { target } else { target & 0xFFFF };
                    if self.is_pm() && !self.is_v86() && target > self.segs[seg::CS].limit {
                        return Err(X86Fault::GeneralProtection(0));
                    }
                    self.eip = target;
                    Ok(8)
                } else {
                    Ok(3)
                }
            }

            // ---- Group 1: ALU r/m, imm ----
            0x80 | 0x82 => {
                let a = self.read_rm8(bus, insn)?;
                let (res, fl) = alu::alu8(reg_field as u8, a, insn.imm as u8, self.eflags);
                if reg_field != 7 {
                    self.write_rm8(bus, insn, res)?;
                }
                self.eflags = self.normalize_eflags(fl);
                Ok(if (insn.modrm >> 6) == 3 { 2 } else { 7 })
            }
            0x81 | 0x83 => {
                if op32 {
                    let a = self.read_rm32(bus, insn)?;
                    let (res, fl) = alu::alu32(reg_field as u8, a, insn.imm, self.eflags);
                    if reg_field != 7 {
                        self.write_rm32(bus, insn, res)?;
                    }
                    self.eflags = self.normalize_eflags(fl);
                } else {
                    let a = self.read_rm16(bus, insn)?;
                    let (res, fl) = alu::alu16(reg_field as u8, a, insn.imm as u16, self.eflags);
                    if reg_field != 7 {
                        self.write_rm16(bus, insn, res)?;
                    }
                    self.eflags = self.normalize_eflags(fl);
                }
                Ok(if (insn.modrm >> 6) == 3 { 2 } else { 7 })
            }

            // ---- TEST r/m, r ----
            0x84 => {
                let a = self.read_rm8(bus, insn)?;
                let b = self.reg8(reg_field as u8);
                let (_, fl) = alu::logic8(a & b, self.eflags);
                self.eflags = self.normalize_eflags(fl);
                Ok(2)
            }
            0x85 => {
                if op32 {
                    let a = self.read_rm32(bus, insn)?;
                    let b = self.reg32(reg_field);
                    let (_, fl) = alu::logic32(a & b, self.eflags);
                    self.eflags = self.normalize_eflags(fl);
                } else {
                    let a = self.read_rm16(bus, insn)?;
                    let b = self.reg16(reg_field);
                    let (_, fl) = alu::logic16(a & b, self.eflags);
                    self.eflags = self.normalize_eflags(fl);
                }
                Ok(2)
            }

            // ---- XCHG r/m, r ----
            0x86 => {
                let a = self.read_rm8(bus, insn)?;
                let b = self.reg8(reg_field as u8);
                self.write_rm8(bus, insn, b)?;
                self.set_reg8(reg_field as u8, a);
                Ok(5)
            }
            0x87 => {
                if op32 {
                    let a = self.read_rm32(bus, insn)?;
                    let b = self.reg32(reg_field);
                    self.write_rm32(bus, insn, b)?;
                    self.set_reg32(reg_field, a);
                } else {
                    let a = self.read_rm16(bus, insn)?;
                    let b = self.reg16(reg_field);
                    self.write_rm16(bus, insn, b)?;
                    self.set_reg16(reg_field, a);
                }
                Ok(5)
            }

            // ---- MOV r/m, r and MOV r, r/m ----
            0x88 => {
                let v = self.reg8(reg_field as u8);
                self.write_rm8(bus, insn, v)?;
                Ok(2)
            }
            0x89 => {
                if op32 {
                    let v = self.reg32(reg_field);
                    self.write_rm32(bus, insn, v)?;
                } else {
                    let v = self.reg16(reg_field);
                    self.write_rm16(bus, insn, v)?;
                }
                Ok(2)
            }
            0x8A => {
                let v = self.read_rm8(bus, insn)?;
                self.set_reg8(reg_field as u8, v);
                Ok(2)
            }
            0x8B => {
                if op32 {
                    let v = self.read_rm32(bus, insn)?;
                    self.set_reg32(reg_field, v);
                } else {
                    let v = self.read_rm16(bus, insn)?;
                    self.set_reg16(reg_field, v);
                }
                Ok(2)
            }
            // ---- MOV r/m16, Sreg ----
            0x8C => {
                let s = if self.model.is_386() {
                    if reg_field >= 6 {
                        return Err(X86Fault::InvalidOpcode);
                    }
                    reg_field
                } else {
                    reg_field & 3
                };
                let sel = self.segs[s].selector;
                if (insn.modrm >> 6) == 3 && op32 {
                    self.set_reg32(rm_field, u32::from(sel));
                } else {
                    self.write_rm16(bus, insn, sel)?;
                }
                Ok(2)
            }
            // ---- LEA r, m ----
            0x8D => {
                if (insn.modrm >> 6) == 3 {
                    return Err(X86Fault::InvalidOpcode);
                }
                let (_, off) = self.compute_ea(insn);
                if op32 {
                    self.set_reg32(reg_field, off);
                } else {
                    self.set_reg16(reg_field, off as u16);
                }
                Ok(2)
            }
            // ---- MOV Sreg, r/m16 ----
            0x8E => {
                let s = if self.model.is_386() {
                    if reg_field >= 6 || reg_field == seg::CS {
                        return Err(X86Fault::InvalidOpcode);
                    }
                    reg_field
                } else if self.model.is_286() {
                    if reg_field >= 4 || reg_field == seg::CS {
                        return Err(X86Fault::InvalidOpcode);
                    }
                    reg_field
                } else {
                    reg_field & 3
                };
                let sel = self.read_rm16(bus, insn)?;
                if s == seg::CS {
                    // 8086/V30 real-mode `MOV CS, r/m16`.
                    self.segs[seg::CS] = crate::state::SegmentReg::new_real_code(sel);
                } else {
                    self.load_seg_reg(bus, s, sel)?;
                    if s == seg::SS {
                        self.inhibit_irq = 2;
                    }
                }
                Ok(6)
            }
            // ---- POP r/m16/32 ----
            0x8F => {
                if reg_field != 0 && self.model.has_pm() {
                    return Err(X86Fault::InvalidOpcode);
                }
                if op32 {
                    let v = self.pop32(bus)?;
                    self.write_rm32(bus, insn, v)?;
                } else {
                    let v = self.pop16(bus)?;
                    self.write_rm16(bus, insn, v)?;
                }
                Ok(5)
            }

            // ---- NOP / XCHG AX/EAX, r ----
            0x90 => Ok(3),
            0x91..=0x97 => {
                let r = (op & 7) as usize;
                if op32 {
                    let a = self.reg32(reg::EAX);
                    let b = self.reg32(r);
                    self.set_reg32(reg::EAX, b);
                    self.set_reg32(r, a);
                } else {
                    let a = self.reg16(reg::AX);
                    let b = self.reg16(r);
                    self.set_reg16(reg::AX, b);
                    self.set_reg16(r, a);
                }
                Ok(3)
            }

            // ---- CBW/CWDE, CWD/CDQ ----
            0x98 => {
                if op32 {
                    let v = self.reg16(reg::AX) as i16 as i32 as u32;
                    self.set_reg32(reg::EAX, v);
                } else {
                    let v = self.reg8(0) as i8 as i16 as u16;
                    self.set_reg16(reg::AX, v);
                }
                Ok(3)
            }
            0x99 => {
                if op32 {
                    let sign = if (self.reg32(reg::EAX) & 0x8000_0000) != 0 {
                        0xFFFF_FFFF
                    } else {
                        0
                    };
                    self.set_reg32(reg::EDX, sign);
                } else {
                    let sign = if (self.reg16(reg::AX) & 0x8000) != 0 {
                        0xFFFF
                    } else {
                        0
                    };
                    self.set_reg16(reg::DX, sign);
                }
                Ok(2)
            }

            // ---- CALL ptr16:16/32 ----
            0x9A => {
                self.far_call(bus, insn.imm2, insn.imm, op32)?;
                Ok(20)
            }

            // ---- WAIT / FWAIT ----
            0x9B => {
                if self.model.has_pm() && (self.cr0 & (cr0::MP | cr0::TS)) == (cr0::MP | cr0::TS) {
                    return Err(X86Fault::DeviceNotAvailable);
                }
                if self.fpu_present && (self.fpu.sw & crate::fpu::sw::ES) != 0 {
                    return Err(X86Fault::FpuError);
                }
                Ok(4)
            }

            // ---- PUSHF / PUSHFD ----
            0x9C => {
                if self.is_v86() && self.iopl() < 3 {
                    return Err(X86Fault::GeneralProtection(0));
                }
                let fl = self.normalize_eflags(self.eflags) & !(eflags::VM | eflags::RF);
                if op32 {
                    self.push32(bus, fl)?;
                } else {
                    self.push16(bus, fl as u16)?;
                }
                Ok(4)
            }
            // ---- POPF / POPFD ----
            0x9D => {
                if self.is_v86() && self.iopl() < 3 {
                    return Err(X86Fault::GeneralProtection(0));
                }
                let raw = if op32 {
                    self.pop32(bus)?
                } else {
                    (self.eflags & 0xFFFF_0000) | u32::from(self.pop16(bus)?)
                };
                let mut mask = if op32 { 0x0003_7FD5 } else { 0x0000_FFFF };
                mask &= !(eflags::VM | eflags::RF);
                if self.is_v86() {
                    mask &= !eflags::IOPL_MASK;
                } else if self.is_pm() {
                    if self.cpl != 0 {
                        mask &= !eflags::IOPL_MASK;
                    }
                    if self.cpl > self.iopl() {
                        mask &= !eflags::IF;
                    }
                }
                self.eflags = self.normalize_eflags((self.eflags & !mask) | (raw & mask));
                Ok(5)
            }

            // ---- SAHF / LAHF ----
            0x9E => {
                let ah = u32::from(self.reg8(4)) & 0xD5;
                self.eflags = self.normalize_eflags((self.eflags & !0xD5) | ah);
                Ok(3)
            }
            0x9F => {
                let fl = (self.normalize_eflags(self.eflags) & 0xFF) as u8;
                self.set_reg8(4, fl);
                Ok(2)
            }

            // ---- MOV AL/AX/EAX <-> moffs ----
            0xA0 => {
                let s = insn.seg_override_opt().unwrap_or(seg::DS);
                let v = self.read_mem8(bus, s, insn.disp)?;
                self.set_reg8(0, v);
                Ok(4)
            }
            0xA1 => {
                let s = insn.seg_override_opt().unwrap_or(seg::DS);
                if op32 {
                    let v = self.read_mem32(bus, s, insn.disp)?;
                    self.set_reg32(reg::EAX, v);
                } else {
                    let v = self.read_mem16(bus, s, insn.disp)?;
                    self.set_reg16(reg::AX, v);
                }
                Ok(4)
            }
            0xA2 => {
                let s = insn.seg_override_opt().unwrap_or(seg::DS);
                let v = self.reg8(0);
                self.write_mem8(bus, s, insn.disp, v)?;
                Ok(4)
            }
            0xA3 => {
                let s = insn.seg_override_opt().unwrap_or(seg::DS);
                if op32 {
                    let v = self.reg32(reg::EAX);
                    self.write_mem32(bus, s, insn.disp, v)?;
                } else {
                    let v = self.reg16(reg::AX);
                    self.write_mem16(bus, s, insn.disp, v)?;
                }
                Ok(4)
            }

            // ---- String operations ----
            0xA4..=0xA7 | 0xAA..=0xAF => self.exec_string_op(bus, insn, start_eip, max_cycles),

            // ---- TEST AL/AX/EAX, imm ----
            0xA8 => {
                let (_, fl) = alu::logic8(self.reg8(0) & (insn.imm as u8), self.eflags);
                self.eflags = self.normalize_eflags(fl);
                Ok(2)
            }
            0xA9 => {
                if op32 {
                    let (_, fl) = alu::logic32(self.reg32(reg::EAX) & insn.imm, self.eflags);
                    self.eflags = self.normalize_eflags(fl);
                } else {
                    let (_, fl) =
                        alu::logic16(self.reg16(reg::AX) & (insn.imm as u16), self.eflags);
                    self.eflags = self.normalize_eflags(fl);
                }
                Ok(2)
            }

            // ---- MOV r8, imm8 / MOV r16/32, imm16/32 ----
            0xB0..=0xB7 => {
                self.set_reg8(op & 7, insn.imm as u8);
                Ok(2)
            }
            0xB8..=0xBF => {
                let r = (op & 7) as usize;
                if op32 {
                    self.set_reg32(r, insn.imm);
                } else {
                    self.set_reg16(r, insn.imm as u16);
                }
                Ok(2)
            }

            // ---- Shift/Rotate r/m, imm8 (or 8086 RET aliases) ----
            0xC0 if self.model.is_8086_class() => {
                let ip = self.pop16(bus)?;
                let sp = self.sp_val().wrapping_add(insn.imm);
                self.set_sp_val(sp);
                self.eip = u32::from(ip);
                Ok(12)
            }
            0xC1 if self.model.is_8086_class() => {
                let ip = self.pop16(bus)?;
                self.eip = u32::from(ip);
                Ok(8)
            }
            0xC0 => {
                let a = self.read_rm8(bus, insn)?;
                let (res, fl) =
                    alu::shift8(reg_field as u8, a, insn.imm as u8, self.eflags, self.model);
                self.write_rm8(bus, insn, res)?;
                self.eflags = self.normalize_eflags(fl);
                Ok(5)
            }
            0xC1 => {
                if op32 {
                    let a = self.read_rm32(bus, insn)?;
                    let (res, fl) = alu::shift32(reg_field as u8, a, insn.imm as u8, self.eflags);
                    self.write_rm32(bus, insn, res)?;
                    self.eflags = self.normalize_eflags(fl);
                } else {
                    let a = self.read_rm16(bus, insn)?;
                    let (res, fl) =
                        alu::shift16(reg_field as u8, a, insn.imm as u8, self.eflags, self.model);
                    self.write_rm16(bus, insn, res)?;
                    self.eflags = self.normalize_eflags(fl);
                }
                Ok(5)
            }

            // ---- RET imm16 / RET ----
            0xC2 => {
                let target = if op32 {
                    self.pop32(bus)?
                } else {
                    u32::from(self.pop16(bus)?)
                };
                let sp = self.sp_val().wrapping_add(insn.imm);
                self.set_sp_val(sp);
                if self.is_pm() && !self.is_v86() && target > self.segs[seg::CS].limit {
                    return Err(X86Fault::GeneralProtection(0));
                }
                self.eip = target;
                Ok(10)
            }
            0xC3 => {
                let target = if op32 {
                    self.pop32(bus)?
                } else {
                    u32::from(self.pop16(bus)?)
                };
                if self.is_pm() && !self.is_v86() && target > self.segs[seg::CS].limit {
                    return Err(X86Fault::GeneralProtection(0));
                }
                self.eip = target;
                Ok(10)
            }

            // ---- LES / LDS (plus `0xC4 0xC4` clean-room HLE BIOS/PM ROM trap) ----
            0xC4 | 0xC5 => {
                if (insn.modrm >> 6) == 3 {
                    if op == 0xC4 && insn.modrm == 0xC4 {
                        let cs = self.segs[seg::CS].selector;
                        let handled = if !self.is_pm() || self.is_v86() {
                            bus.on_bios_trap(cs, start_eip, self)
                        } else {
                            bus.on_pm_trap(cs, start_eip, self)
                        };
                        if handled {
                            return Ok(24);
                        }
                    }
                    return Err(X86Fault::InvalidOpcode);
                }
                let target_seg = if op == 0xC4 { seg::ES } else { seg::DS };
                let (s, off) = self.compute_ea(insn);
                if op32 {
                    let new_off = self.read_mem32(bus, s, off)?;
                    let new_sel = self.read_mem16(bus, s, off.wrapping_add(4))?;
                    self.load_seg_reg(bus, target_seg, new_sel)?;
                    self.set_reg32(reg_field, new_off);
                } else {
                    let new_off = self.read_mem16(bus, s, off)?;
                    let new_sel = self.read_mem16(bus, s, off.wrapping_add(2))?;
                    self.load_seg_reg(bus, target_seg, new_sel)?;
                    self.set_reg16(reg_field, new_off);
                }
                Ok(10)
            }

            // ---- MOV r/m, imm ----
            0xC6 => {
                self.write_rm8(bus, insn, insn.imm as u8)?;
                Ok(3)
            }
            0xC7 => {
                if op32 {
                    self.write_rm32(bus, insn, insn.imm)?;
                } else {
                    self.write_rm16(bus, insn, insn.imm as u16)?;
                }
                Ok(3)
            }

            // ---- ENTER / LEAVE (or 8086 RETF aliases) ----
            0xC8 if self.model.is_8086_class() => {
                self.far_ret(bus, insn.imm as u16, false)?;
                Ok(18)
            }
            0xC9 if self.model.is_8086_class() => {
                self.far_ret(bus, 0, false)?;
                Ok(18)
            }
            0xC8 => {
                // ENTER alloc_size, nesting_level
                let alloc_size = insn.imm & 0xFFFF;
                let level = (insn.imm2 & 0x1F) as u32;
                let stack32 = self.ss_is_32();
                if op32 {
                    let ebp = self.reg32(reg::EBP);
                    self.push32(bus, ebp)?;
                } else {
                    let bp = self.reg16(reg::BP);
                    self.push16(bus, bp)?;
                }
                let frame_temp = self.sp_val();
                if level > 0 {
                    let mut bp_ptr = if stack32 {
                        self.reg32(reg::EBP)
                    } else {
                        u32::from(self.reg16(reg::BP))
                    };
                    for _ in 1..level {
                        if op32 {
                            bp_ptr = bp_ptr.wrapping_sub(4);
                            let v = self.read_mem32(bus, seg::SS, bp_ptr)?;
                            self.push32(bus, v)?;
                        } else {
                            bp_ptr = bp_ptr.wrapping_sub(2);
                            let v = self.read_mem16(bus, seg::SS, bp_ptr & 0xFFFF)?;
                            self.push16(bus, v)?;
                        }
                    }
                    if op32 {
                        self.push32(bus, frame_temp)?;
                    } else {
                        self.push16(bus, frame_temp as u16)?;
                    }
                }
                if op32 {
                    self.set_reg32(reg::EBP, frame_temp);
                } else {
                    self.set_reg16(reg::BP, frame_temp as u16);
                }
                let new_sp = self.sp_val().wrapping_sub(alloc_size);
                self.set_sp_val(new_sp);
                Ok(12 + level * 4)
            }
            0xC9 => {
                // LEAVE
                let bp = if self.ss_is_32() {
                    self.reg32(reg::EBP)
                } else {
                    u32::from(self.reg16(reg::BP))
                };
                self.set_sp_val(bp);
                if op32 {
                    let v = self.pop32(bus)?;
                    self.set_reg32(reg::EBP, v);
                } else {
                    let v = self.pop16(bus)?;
                    self.set_reg16(reg::BP, v);
                }
                Ok(4)
            }

            // ---- RETF imm16 / RETF ----
            0xCA => {
                self.far_ret(bus, insn.imm as u16, op32)?;
                Ok(18)
            }
            0xCB => {
                self.far_ret(bus, 0, op32)?;
                Ok(18)
            }

            // ---- INT 3, INT imm8, INTO, IRET ----
            0xCC => {
                self.deliver_interrupt(bus, exc::BP, true, None)?;
                Ok(28)
            }
            0xCD => {
                let vec = insn.imm as u8;
                if self.is_v86() && self.iopl() < 3 {
                    return Err(X86Fault::GeneralProtection(0));
                }
                if !self.is_pm() || self.is_v86() {
                    if bus.on_bios_int(vec, self) {
                        return Ok(24);
                    }
                } else if bus.on_pm_int(vec, self) {
                    return Ok(24);
                }
                self.deliver_interrupt(bus, vec, true, None)?;
                Ok(32)
            }
            0xCE => {
                if self.flag(eflags::OF) {
                    self.deliver_interrupt(bus, exc::OF, true, None)?;
                    Ok(28)
                } else {
                    Ok(3)
                }
            }
            0xCF => {
                self.exec_iret(bus, op32)?;
                Ok(24)
            }

            // ---- Shift/Rotate r/m by 1 or CL ----
            0xD0 | 0xD2 => {
                let count = if op == 0xD0 { 1 } else { self.reg8(1) };
                let a = self.read_rm8(bus, insn)?;
                let (res, fl) = alu::shift8(reg_field as u8, a, count, self.eflags, self.model);
                self.write_rm8(bus, insn, res)?;
                self.eflags = self.normalize_eflags(fl);
                Ok(4)
            }
            0xD1 | 0xD3 => {
                let count = if op == 0xD1 { 1 } else { self.reg8(1) };
                if op32 {
                    let a = self.read_rm32(bus, insn)?;
                    let (res, fl) = alu::shift32(reg_field as u8, a, count, self.eflags);
                    self.write_rm32(bus, insn, res)?;
                    self.eflags = self.normalize_eflags(fl);
                } else {
                    let a = self.read_rm16(bus, insn)?;
                    let (res, fl) =
                        alu::shift16(reg_field as u8, a, count, self.eflags, self.model);
                    self.write_rm16(bus, insn, res)?;
                    self.eflags = self.normalize_eflags(fl);
                }
                Ok(4)
            }

            // ---- AAM / AAD / SALC / XLAT ----
            0xD4 => {
                let base = insn.imm as u8;
                match alu::aam(self.reg8(0), base, self.eflags) {
                    Some((ax, fl)) => {
                        self.set_reg16(reg::AX, ax);
                        self.eflags = self.normalize_eflags(fl);
                        Ok(17)
                    }
                    None => Err(X86Fault::DivideError),
                }
            }
            0xD5 => {
                let (ax, fl) = alu::aad(self.reg16(reg::AX), insn.imm as u8, self.eflags);
                self.set_reg16(reg::AX, ax);
                self.eflags = self.normalize_eflags(fl);
                Ok(19)
            }
            0xD6 => {
                // SALC / SETALC
                self.set_reg8(0, if self.flag(eflags::CF) { 0xFF } else { 0x00 });
                Ok(2)
            }
            0xD7 => {
                // XLAT / XLATB
                let s = insn.seg_override_opt().unwrap_or(seg::DS);
                let al = u32::from(self.reg8(0));
                let off = if addr32 {
                    self.reg32(reg::EBX).wrapping_add(al)
                } else {
                    u32::from(self.reg16(reg::BX).wrapping_add(al as u16))
                };
                let v = self.read_mem8(bus, s, off)?;
                self.set_reg8(0, v);
                Ok(5)
            }

            // ---- x87 FPU Escapes D8..DF ----
            0xD8..=0xDF => {
                if self.model.has_pm() && (self.cr0 & (cr0::EM | cr0::TS)) != 0 {
                    return Err(X86Fault::DeviceNotAvailable);
                }
                if !self.fpu_present {
                    return Ok(4);
                }
                let ea = if (insn.modrm >> 6) != 3 {
                    Some(self.compute_ea(insn))
                } else {
                    None
                };
                exec_x87(self, bus, op, insn.modrm, ea, op32, start_eip)
            }

            // ---- LOOPNE, LOOPE, LOOP, JCXZ/JECXZ ----
            0xE0..=0xE2 => {
                let count = if addr32 {
                    let c = self.reg32(reg::ECX).wrapping_sub(1);
                    self.set_reg32(reg::ECX, c);
                    c
                } else {
                    let c = self.reg16(reg::CX).wrapping_sub(1);
                    self.set_reg16(reg::CX, c);
                    u32::from(c)
                };
                let take = count != 0
                    && match op {
                        0xE0 => !self.flag(eflags::ZF),
                        0xE1 => self.flag(eflags::ZF),
                        _ => true,
                    };
                if take {
                    let t = self.eip.wrapping_add(insn.imm);
                    let target = if op32 { t } else { t & 0xFFFF };
                    if self.is_pm() && !self.is_v86() && target > self.segs[seg::CS].limit {
                        return Err(X86Fault::GeneralProtection(0));
                    }
                    self.eip = target;
                    Ok(11)
                } else {
                    Ok(5)
                }
            }
            0xE3 => {
                let count = if addr32 {
                    self.reg32(reg::ECX)
                } else {
                    u32::from(self.reg16(reg::CX))
                };
                if count == 0 {
                    let t = self.eip.wrapping_add(insn.imm);
                    let target = if op32 { t } else { t & 0xFFFF };
                    if self.is_pm() && !self.is_v86() && target > self.segs[seg::CS].limit {
                        return Err(X86Fault::GeneralProtection(0));
                    }
                    self.eip = target;
                    Ok(9)
                } else {
                    Ok(5)
                }
            }

            // ---- IN / OUT ----
            0xE4 => {
                let port = insn.imm as u16;
                self.check_io_perm(bus, port, 1)?;
                let v = bus.io_read8(port);
                self.set_reg8(0, v);
                Ok(12)
            }
            0xE5 => {
                let port = insn.imm as u16;
                if op32 {
                    self.check_io_perm(bus, port, 4)?;
                    let v = bus.io_read32(port);
                    self.set_reg32(reg::EAX, v);
                } else {
                    self.check_io_perm(bus, port, 2)?;
                    let v = bus.io_read16(port);
                    self.set_reg16(reg::AX, v);
                }
                Ok(12)
            }
            0xE6 => {
                let port = insn.imm as u16;
                self.check_io_perm(bus, port, 1)?;
                bus.io_write8(port, self.reg8(0));
                Ok(10)
            }
            0xE7 => {
                let port = insn.imm as u16;
                if op32 {
                    self.check_io_perm(bus, port, 4)?;
                    bus.io_write32(port, self.reg32(reg::EAX));
                } else {
                    self.check_io_perm(bus, port, 2)?;
                    bus.io_write16(port, self.reg16(reg::AX));
                }
                Ok(10)
            }
            0xEC => {
                let port = self.reg16(reg::DX);
                self.check_io_perm(bus, port, 1)?;
                let v = bus.io_read8(port);
                self.set_reg8(0, v);
                Ok(12)
            }
            0xED => {
                let port = self.reg16(reg::DX);
                if op32 {
                    self.check_io_perm(bus, port, 4)?;
                    let v = bus.io_read32(port);
                    self.set_reg32(reg::EAX, v);
                } else {
                    self.check_io_perm(bus, port, 2)?;
                    let v = bus.io_read16(port);
                    self.set_reg16(reg::AX, v);
                }
                Ok(12)
            }
            0xEE => {
                let port = self.reg16(reg::DX);
                self.check_io_perm(bus, port, 1)?;
                bus.io_write8(port, self.reg8(0));
                Ok(10)
            }
            0xEF => {
                let port = self.reg16(reg::DX);
                if op32 {
                    self.check_io_perm(bus, port, 4)?;
                    bus.io_write32(port, self.reg32(reg::EAX));
                } else {
                    self.check_io_perm(bus, port, 2)?;
                    bus.io_write16(port, self.reg16(reg::AX));
                }
                Ok(10)
            }

            // ---- CALL rel16/32 ----
            0xE8 => {
                let ret_eip = self.eip;
                let target = if op32 {
                    ret_eip.wrapping_add(insn.imm)
                } else {
                    ret_eip.wrapping_add(insn.imm) & 0xFFFF
                };
                if self.is_pm() && !self.is_v86() && target > self.segs[seg::CS].limit {
                    return Err(X86Fault::GeneralProtection(0));
                }
                if op32 {
                    self.push32(bus, ret_eip)?;
                } else {
                    self.push16(bus, ret_eip as u16)?;
                }
                self.eip = target;
                Ok(8)
            }
            // ---- JMP rel16/32 ----
            0xE9 => {
                let target = if op32 {
                    self.eip.wrapping_add(insn.imm)
                } else {
                    self.eip.wrapping_add(insn.imm) & 0xFFFF
                };
                if self.is_pm() && !self.is_v86() && target > self.segs[seg::CS].limit {
                    return Err(X86Fault::GeneralProtection(0));
                }
                self.eip = target;
                Ok(8)
            }
            // ---- JMP ptr16:16/32 ----
            0xEA => {
                self.far_jmp(bus, insn.imm2, insn.imm, op32)?;
                Ok(16)
            }
            // ---- JMP rel8 ----
            0xEB => {
                let target = if op32 {
                    self.eip.wrapping_add(insn.imm)
                } else {
                    self.eip.wrapping_add(insn.imm) & 0xFFFF
                };
                if self.is_pm() && !self.is_v86() && target > self.segs[seg::CS].limit {
                    return Err(X86Fault::GeneralProtection(0));
                }
                self.eip = target;
                Ok(8)
            }

            // ---- ICEBP / HLT / Flag instructions ----
            0xF1 => {
                if self.model.is_386() {
                    self.deliver_interrupt(bus, exc::DB, false, None)?;
                    Ok(20)
                } else {
                    Ok(2)
                }
            }
            0xF4 => {
                if self.is_pm() && self.cpl != 0 {
                    return Err(X86Fault::GeneralProtection(0));
                }
                self.halted = true;
                bus.on_hlt();
                Ok(5)
            }
            0xF5 => {
                self.eflags ^= eflags::CF;
                Ok(2)
            }
            0xF8 => {
                self.set_flag(eflags::CF, false);
                Ok(2)
            }
            0xF9 => {
                self.set_flag(eflags::CF, true);
                Ok(2)
            }
            0xFA => {
                // CLI
                if self.is_v86() {
                    if self.iopl() < 3 {
                        return Err(X86Fault::GeneralProtection(0));
                    }
                } else if self.is_pm() && self.cpl > self.iopl() {
                    return Err(X86Fault::GeneralProtection(0));
                }
                self.set_flag(eflags::IF, false);
                Ok(3)
            }
            0xFB => {
                // STI
                if self.is_v86() {
                    if self.iopl() < 3 {
                        return Err(X86Fault::GeneralProtection(0));
                    }
                } else if self.is_pm() && self.cpl > self.iopl() {
                    return Err(X86Fault::GeneralProtection(0));
                }
                let was_clear = !self.flag(eflags::IF);
                self.set_flag(eflags::IF, true);
                if was_clear {
                    self.inhibit_irq = 2;
                }
                Ok(3)
            }
            0xFC => {
                self.set_flag(eflags::DF, false);
                Ok(2)
            }
            0xFD => {
                self.set_flag(eflags::DF, true);
                Ok(2)
            }

            // ---- Group 3: TEST, NOT, NEG, MUL, IMUL, DIV, IDIV (8-bit) ----
            0xF6 => self.exec_group3_8(bus, insn),
            // ---- Group 3: TEST, NOT, NEG, MUL, IMUL, DIV, IDIV (16/32-bit) ----
            0xF7 => self.exec_group3_16_32(bus, insn),

            // ---- Group 4: INC / DEC r/m8 ----
            0xFE => match reg_field {
                0 => {
                    let a = self.read_rm8(bus, insn)?;
                    let (res, fl) = alu::inc8(a, self.eflags);
                    self.write_rm8(bus, insn, res)?;
                    self.eflags = self.normalize_eflags(fl);
                    Ok(3)
                }
                1 => {
                    let a = self.read_rm8(bus, insn)?;
                    let (res, fl) = alu::dec8(a, self.eflags);
                    self.write_rm8(bus, insn, res)?;
                    self.eflags = self.normalize_eflags(fl);
                    Ok(3)
                }
                _ => Err(X86Fault::InvalidOpcode),
            },

            // ---- Group 5: INC, DEC, CALL, CALLF, JMP, JMPF, PUSH ----
            0xFF => self.exec_group5(bus, insn),

            _ => Err(X86Fault::InvalidOpcode),
        }
    }

    fn exec_group3_8<B: X86Bus>(&mut self, bus: &mut B, insn: DecodedInsn) -> CpuResult<u32> {
        let sub = (insn.modrm >> 3) & 7;
        let a = self.read_rm8(bus, insn)?;
        match sub {
            0 | 1 => {
                let (_, fl) = alu::logic8(a & (insn.imm as u8), self.eflags);
                self.eflags = self.normalize_eflags(fl);
                Ok(3)
            }
            2 => {
                self.write_rm8(bus, insn, !a)?;
                Ok(3)
            }
            3 => {
                let (res, fl) = alu::sub8(0, a, false, self.eflags);
                self.write_rm8(bus, insn, res)?;
                self.eflags = self.normalize_eflags(fl);
                Ok(3)
            }
            4 => {
                // MUL r/m8: AX = AL * a
                let prod = u16::from(self.reg8(0)) * u16::from(a);
                self.set_reg16(reg::AX, prod);
                let hi = (prod >> 8) != 0;
                let mut f = (self.eflags & !eflags::ARITH_MASK) | alu::szp8(prod as u8);
                if hi {
                    f |= eflags::CF | eflags::OF;
                }
                self.eflags = self.normalize_eflags(f);
                Ok(12)
            }
            5 => {
                // IMUL r/m8: AX = AL * a (signed)
                let prod = i16::from(self.reg8(0) as i8) * i16::from(a as i8);
                self.set_reg16(reg::AX, prod as u16);
                let ov = prod != i16::from(prod as i8);
                let mut f = (self.eflags & !eflags::ARITH_MASK) | alu::szp8(prod as u8);
                if ov {
                    f |= eflags::CF | eflags::OF;
                }
                self.eflags = self.normalize_eflags(f);
                Ok(12)
            }
            6 => {
                // DIV r/m8: AX / a -> AL=q, AH=r
                if a == 0 {
                    return Err(X86Fault::DivideError);
                }
                let num = self.reg16(reg::AX);
                let q = num / u16::from(a);
                let r = num % u16::from(a);
                if q > 0xFF {
                    return Err(X86Fault::DivideError);
                }
                self.set_reg8(0, q as u8);
                self.set_reg8(4, r as u8);
                Ok(16)
            }
            _ => {
                // IDIV r/m8
                let div = a as i8;
                if div == 0 {
                    return Err(X86Fault::DivideError);
                }
                let num = self.reg16(reg::AX) as i16;
                let q = i32::from(num) / i32::from(div);
                let r = i32::from(num) % i32::from(div);
                let min_q = if self.model.is_8086_class() {
                    -127
                } else {
                    -128
                };
                if q < min_q || q > 127 {
                    return Err(X86Fault::DivideError);
                }
                self.set_reg8(0, q as i8 as u8);
                self.set_reg8(4, r as i8 as u8);
                Ok(20)
            }
        }
    }

    fn exec_group3_16_32<B: X86Bus>(&mut self, bus: &mut B, insn: DecodedInsn) -> CpuResult<u32> {
        let sub = (insn.modrm >> 3) & 7;
        if insn.op32 {
            let a = self.read_rm32(bus, insn)?;
            match sub {
                0 | 1 => {
                    let (_, fl) = alu::logic32(a & insn.imm, self.eflags);
                    self.eflags = self.normalize_eflags(fl);
                    Ok(3)
                }
                2 => {
                    self.write_rm32(bus, insn, !a)?;
                    Ok(3)
                }
                3 => {
                    let (res, fl) = alu::sub32(0, a, false, self.eflags);
                    self.write_rm32(bus, insn, res)?;
                    self.eflags = self.normalize_eflags(fl);
                    Ok(3)
                }
                4 => {
                    let prod = u64::from(self.reg32(reg::EAX)) * u64::from(a);
                    let lo = prod as u32;
                    let hi = (prod >> 32) as u32;
                    self.set_reg32(reg::EAX, lo);
                    self.set_reg32(reg::EDX, hi);
                    self.set_flag(eflags::CF, hi != 0);
                    self.set_flag(eflags::OF, hi != 0);
                    Ok(20)
                }
                5 => {
                    let prod = i64::from(self.reg32(reg::EAX) as i32) * i64::from(a as i32);
                    let lo = prod as u32;
                    let hi = (prod >> 32) as u32;
                    let ov = prod != i64::from(lo as i32);
                    self.set_reg32(reg::EAX, lo);
                    self.set_reg32(reg::EDX, hi);
                    self.set_flag(eflags::CF, ov);
                    self.set_flag(eflags::OF, ov);
                    Ok(20)
                }
                6 => {
                    if a == 0 {
                        return Err(X86Fault::DivideError);
                    }
                    let num =
                        (u64::from(self.reg32(reg::EDX)) << 32) | u64::from(self.reg32(reg::EAX));
                    let q = num / u64::from(a);
                    let r = num % u64::from(a);
                    if q > 0xFFFF_FFFF {
                        return Err(X86Fault::DivideError);
                    }
                    self.set_reg32(reg::EAX, q as u32);
                    self.set_reg32(reg::EDX, r as u32);
                    Ok(38)
                }
                _ => {
                    let div = a as i32;
                    if div == 0 {
                        return Err(X86Fault::DivideError);
                    }
                    let num = ((u64::from(self.reg32(reg::EDX)) << 32)
                        | u64::from(self.reg32(reg::EAX))) as i64;
                    let q = i128::from(num) / i128::from(div);
                    let r = i128::from(num) % i128::from(div);
                    if q < i128::from(i32::MIN) || q > i128::from(i32::MAX) {
                        return Err(X86Fault::DivideError);
                    }
                    self.set_reg32(reg::EAX, q as i32 as u32);
                    self.set_reg32(reg::EDX, r as i32 as u32);
                    Ok(42)
                }
            }
        } else {
            let a = self.read_rm16(bus, insn)?;
            match sub {
                0 | 1 => {
                    let (_, fl) = alu::logic16(a & (insn.imm as u16), self.eflags);
                    self.eflags = self.normalize_eflags(fl);
                    Ok(3)
                }
                2 => {
                    self.write_rm16(bus, insn, !a)?;
                    Ok(3)
                }
                3 => {
                    let (res, fl) = alu::sub16(0, a, false, self.eflags);
                    self.write_rm16(bus, insn, res)?;
                    self.eflags = self.normalize_eflags(fl);
                    Ok(3)
                }
                4 => {
                    let prod = u32::from(self.reg16(reg::AX)) * u32::from(a);
                    let lo = prod as u16;
                    let hi = (prod >> 16) as u16;
                    self.set_reg16(reg::AX, lo);
                    self.set_reg16(reg::DX, hi);
                    let mut f = (self.eflags & !eflags::ARITH_MASK) | alu::szp16(lo);
                    if hi != 0 {
                        f |= eflags::CF | eflags::OF;
                    }
                    self.eflags = self.normalize_eflags(f);
                    Ok(16)
                }
                5 => {
                    let prod = i32::from(self.reg16(reg::AX) as i16) * i32::from(a as i16);
                    let lo = prod as u16;
                    let hi = (prod >> 16) as u16;
                    let ov = prod != i32::from(lo as i16);
                    self.set_reg16(reg::AX, lo);
                    self.set_reg16(reg::DX, hi);
                    let mut f = (self.eflags & !eflags::ARITH_MASK) | alu::szp16(lo);
                    if ov {
                        f |= eflags::CF | eflags::OF;
                    }
                    self.eflags = self.normalize_eflags(f);
                    Ok(16)
                }
                6 => {
                    if a == 0 {
                        return Err(X86Fault::DivideError);
                    }
                    let num =
                        (u32::from(self.reg16(reg::DX)) << 16) | u32::from(self.reg16(reg::AX));
                    let q = num / u32::from(a);
                    let r = num % u32::from(a);
                    if q > 0xFFFF {
                        return Err(X86Fault::DivideError);
                    }
                    self.set_reg16(reg::AX, q as u16);
                    self.set_reg16(reg::DX, r as u16);
                    Ok(22)
                }
                _ => {
                    let div = a as i16;
                    if div == 0 {
                        return Err(X86Fault::DivideError);
                    }
                    let num = ((u32::from(self.reg16(reg::DX)) << 16)
                        | u32::from(self.reg16(reg::AX))) as i32;
                    let q = i64::from(num) / i64::from(div);
                    let r = i64::from(num) % i64::from(div);
                    let min_q = if self.model.is_8086_class() {
                        -32767
                    } else {
                        -32768
                    };
                    if q < min_q || q > 32767 {
                        return Err(X86Fault::DivideError);
                    }
                    self.set_reg16(reg::AX, q as i16 as u16);
                    self.set_reg16(reg::DX, r as i16 as u16);
                    Ok(26)
                }
            }
        }
    }

    fn exec_group5<B: X86Bus>(&mut self, bus: &mut B, insn: DecodedInsn) -> CpuResult<u32> {
        let sub = (insn.modrm >> 3) & 7;
        let op32 = insn.op32;
        match sub {
            0 => {
                // INC r/m16/32
                if op32 {
                    let a = self.read_rm32(bus, insn)?;
                    let (res, fl) = alu::inc32(a, self.eflags);
                    self.write_rm32(bus, insn, res)?;
                    self.eflags = self.normalize_eflags(fl);
                } else {
                    let a = self.read_rm16(bus, insn)?;
                    let (res, fl) = alu::inc16(a, self.eflags);
                    self.write_rm16(bus, insn, res)?;
                    self.eflags = self.normalize_eflags(fl);
                }
                Ok(3)
            }
            1 => {
                // DEC r/m16/32
                if op32 {
                    let a = self.read_rm32(bus, insn)?;
                    let (res, fl) = alu::dec32(a, self.eflags);
                    self.write_rm32(bus, insn, res)?;
                    self.eflags = self.normalize_eflags(fl);
                } else {
                    let a = self.read_rm16(bus, insn)?;
                    let (res, fl) = alu::dec16(a, self.eflags);
                    self.write_rm16(bus, insn, res)?;
                    self.eflags = self.normalize_eflags(fl);
                }
                Ok(3)
            }
            2 => {
                // CALL r/m16/32
                let target = if op32 {
                    self.read_rm32(bus, insn)?
                } else {
                    u32::from(self.read_rm16(bus, insn)?)
                };
                if self.is_pm() && !self.is_v86() && target > self.segs[seg::CS].limit {
                    return Err(X86Fault::GeneralProtection(0));
                }
                let ret_eip = self.eip;
                if op32 {
                    self.push32(bus, ret_eip)?;
                } else {
                    self.push16(bus, ret_eip as u16)?;
                }
                self.eip = target;
                Ok(10)
            }
            3 => {
                // CALL FAR m16:16/32
                if (insn.modrm >> 6) == 3 {
                    return Err(X86Fault::InvalidOpcode);
                }
                let (s, off) = self.compute_ea(insn);
                let (target_off, target_sel) = if op32 {
                    let o = self.read_mem32(bus, s, off)?;
                    let sel = self.read_mem16(bus, s, off.wrapping_add(4))?;
                    (o, sel)
                } else {
                    let o = u32::from(self.read_mem16(bus, s, off)?);
                    let sel = self.read_mem16(bus, s, off.wrapping_add(2))?;
                    (o, sel)
                };
                self.far_call(bus, target_sel, target_off, op32)?;
                Ok(22)
            }
            4 => {
                // JMP r/m16/32
                let target = if op32 {
                    self.read_rm32(bus, insn)?
                } else {
                    u32::from(self.read_rm16(bus, insn)?)
                };
                if self.is_pm() && !self.is_v86() && target > self.segs[seg::CS].limit {
                    return Err(X86Fault::GeneralProtection(0));
                }
                self.eip = target;
                Ok(8)
            }
            5 => {
                // JMP FAR m16:16/32
                if (insn.modrm >> 6) == 3 {
                    return Err(X86Fault::InvalidOpcode);
                }
                let (s, off) = self.compute_ea(insn);
                let (target_off, target_sel) = if op32 {
                    let o = self.read_mem32(bus, s, off)?;
                    let sel = self.read_mem16(bus, s, off.wrapping_add(4))?;
                    (o, sel)
                } else {
                    let o = u32::from(self.read_mem16(bus, s, off)?);
                    let sel = self.read_mem16(bus, s, off.wrapping_add(2))?;
                    (o, sel)
                };
                self.far_jmp(bus, target_sel, target_off, op32)?;
                Ok(18)
            }
            6 => {
                // PUSH r/m16/32 (respect 8086 PUSH SP quirk!)
                if op32 {
                    let v = self.read_rm32(bus, insn)?;
                    self.push32(bus, v)?;
                } else {
                    let v = if insn.modrm == 0xF4 && self.model.is_8086_class() {
                        self.reg16(reg::SP).wrapping_sub(2)
                    } else {
                        self.read_rm16(bus, insn)?
                    };
                    self.push16(bus, v)?;
                }
                Ok(5)
            }
            _ => Err(X86Fault::InvalidOpcode),
        }
    }

    // ========================================================================
    // String Instructions (`MOVS`/`CMPS`/`STOS`/`LODS`/`SCAS`/`INS`/`OUTS`)
    // ========================================================================

    fn exec_string_op<B: X86Bus>(
        &mut self,
        bus: &mut B,
        insn: DecodedInsn,
        start_eip: u32,
        max_cycles: u32,
    ) -> CpuResult<u32> {
        let op = insn.opcode;
        let op32 = insn.op32;
        let addr32 = insn.addr32;
        let has_rep =
            (insn.prefixes & (pfx::REPE | pfx::REPNE | pfx::V30_REPC | pfx::V30_REPNC)) != 0;
        let is_cmp_or_scas = matches!(op, 0xA6 | 0xA7 | 0xAE | 0xAF);
        let src_seg = insn.seg_override_opt().unwrap_or(seg::DS);

        let step_size: u32 = match op {
            0x6C | 0x6E | 0xA4 | 0xA6 | 0xAA | 0xAC | 0xAE => 1,
            _ if op32 => 4,
            _ => 2,
        };
        let delta: i32 = if self.flag(eflags::DF) {
            -(step_size as i32)
        } else {
            step_size as i32
        };

        let max_iters: u32 = if has_rep && max_cycles < u32::MAX {
            max_cycles.div_ceil(4).max(1)
        } else {
            u32::MAX
        };

        let mut cycles = 4u32;

        // Fast bulk path for common real-mode forward `REP MOVSB/MOVSW/STOSB/STOSW` loops
        // when no segment-wrap or A20 wrap occurs (100% bit-exact bus, register, SMC & cycle parity,
        // chunked by `max_iters` so hardware IRQs preempt cleanly between slices!).
        if has_rep
            && !self.is_pm()
            && !self.is_v86()
            && !addr32
            && !op32
            && !self.flag(eflags::DF)
            && matches!(op, 0xA4 | 0xA5 | 0xAA | 0xAB)
        {
            let count = u32::from(self.reg16(reg::CX));
            if count == 0 {
                return Ok(cycles);
            }
            let chunk = count.min(max_iters);
            let total_bytes = chunk * step_size;
            let di = u32::from(self.reg16(reg::DI));
            let es_base = self.segs[seg::ES].base;
            let es_limit = self.segs[seg::ES].limit;
            let phys_mask = self.model.phys_addr_mask(bus.a20_enabled());
            let dst_ok = di + total_bytes <= 0x1_0000
                && di + total_bytes - 1 <= es_limit
                && ((es_base.wrapping_add(di)) & !phys_mask)
                    == ((es_base.wrapping_add(di + total_bytes - 1)) & !phys_mask);

            if dst_ok {
                let dst_phys = es_base.wrapping_add(di) & phys_mask;
                if op == 0xAA || op == 0xAB {
                    if op == 0xAA {
                        let v = self.reg8(0);
                        for i in 0..chunk {
                            bus.write8(dst_phys.wrapping_add(i), v);
                        }
                    } else {
                        let v = self.reg16(reg::AX);
                        for i in 0..chunk {
                            bus.write16(dst_phys.wrapping_add(i << 1), v);
                        }
                    }
                    let p_start = dst_phys & !0xFFF;
                    let p_end = dst_phys.wrapping_add(total_bytes - 1) & !0xFFF;
                    let mut p = p_start;
                    loop {
                        self.record_dirty_phys(p);
                        if p == p_end || self.dirty_overflow {
                            break;
                        }
                        p = p.wrapping_add(4096);
                    }
                    self.set_reg16(reg::DI, di.wrapping_add(total_bytes) as u16);
                    self.set_reg16(reg::CX, (count - chunk) as u16);
                    if chunk < count {
                        self.eip = start_eip;
                        return Ok(chunk.saturating_mul(4));
                    }
                    return Ok(cycles.saturating_add(chunk.saturating_mul(4)));
                } else {
                    let si = u32::from(self.reg16(reg::SI));
                    let src_base = self.segs[src_seg].base;
                    let src_limit = self.segs[src_seg].limit;
                    let src_ok = si + total_bytes <= 0x1_0000
                        && si + total_bytes - 1 <= src_limit
                        && ((src_base.wrapping_add(si)) & !phys_mask)
                            == ((src_base.wrapping_add(si + total_bytes - 1)) & !phys_mask);
                    if src_ok {
                        let src_phys = src_base.wrapping_add(si) & phys_mask;
                        if op == 0xA4 {
                            for i in 0..chunk {
                                let v = bus.read8(src_phys.wrapping_add(i));
                                bus.write8(dst_phys.wrapping_add(i), v);
                            }
                        } else {
                            for i in 0..chunk {
                                let v = bus.read16(src_phys.wrapping_add(i << 1));
                                bus.write16(dst_phys.wrapping_add(i << 1), v);
                            }
                        }
                        let p_start = dst_phys & !0xFFF;
                        let p_end = dst_phys.wrapping_add(total_bytes - 1) & !0xFFF;
                        let mut p = p_start;
                        loop {
                            self.record_dirty_phys(p);
                            if p == p_end || self.dirty_overflow {
                                break;
                            }
                            p = p.wrapping_add(4096);
                        }
                        self.set_reg16(reg::SI, si.wrapping_add(total_bytes) as u16);
                        self.set_reg16(reg::DI, di.wrapping_add(total_bytes) as u16);
                        self.set_reg16(reg::CX, (count - chunk) as u16);
                        if chunk < count {
                            self.eip = start_eip;
                            return Ok(chunk.saturating_mul(4));
                        }
                        return Ok(cycles.saturating_add(chunk.saturating_mul(4)));
                    }
                }
            }
        }

        let mut iters = 0u32;

        loop {
            if has_rep {
                let cx = if addr32 {
                    self.reg32(reg::ECX)
                } else {
                    u32::from(self.reg16(reg::CX))
                };
                if cx == 0 {
                    break;
                }
            }

            let si = if addr32 {
                self.reg32(reg::ESI)
            } else {
                u32::from(self.reg16(reg::SI))
            };
            let di = if addr32 {
                self.reg32(reg::EDI)
            } else {
                u32::from(self.reg16(reg::DI))
            };

            let mut advance_si = false;
            let mut advance_di = false;

            match op {
                0x6C => {
                    // INSB
                    let port = self.reg16(reg::DX);
                    self.check_io_perm(bus, port, 1)?;
                    let v = bus.io_read8(port);
                    self.write_mem8(bus, seg::ES, di, v)?;
                    advance_di = true;
                }
                0x6D => {
                    // INSW / INSD
                    let port = self.reg16(reg::DX);
                    if op32 {
                        self.check_io_perm(bus, port, 4)?;
                        let v = bus.io_read32(port);
                        self.write_mem32(bus, seg::ES, di, v)?;
                    } else {
                        self.check_io_perm(bus, port, 2)?;
                        let v = bus.io_read16(port);
                        self.write_mem16(bus, seg::ES, di, v)?;
                    }
                    advance_di = true;
                }
                0x6E => {
                    // OUTSB
                    let port = self.reg16(reg::DX);
                    self.check_io_perm(bus, port, 1)?;
                    let v = self.read_mem8(bus, src_seg, si)?;
                    bus.io_write8(port, v);
                    advance_si = true;
                }
                0x6F => {
                    // OUTSW / OUTSD
                    let port = self.reg16(reg::DX);
                    if op32 {
                        self.check_io_perm(bus, port, 4)?;
                        let v = self.read_mem32(bus, src_seg, si)?;
                        bus.io_write32(port, v);
                    } else {
                        self.check_io_perm(bus, port, 2)?;
                        let v = self.read_mem16(bus, src_seg, si)?;
                        bus.io_write16(port, v);
                    }
                    advance_si = true;
                }
                0xA4 => {
                    // MOVSB
                    let v = self.read_mem8(bus, src_seg, si)?;
                    self.write_mem8(bus, seg::ES, di, v)?;
                    advance_si = true;
                    advance_di = true;
                }
                0xA5 => {
                    // MOVSW / MOVSD
                    if op32 {
                        let v = self.read_mem32(bus, src_seg, si)?;
                        self.write_mem32(bus, seg::ES, di, v)?;
                    } else {
                        let v = self.read_mem16(bus, src_seg, si)?;
                        self.write_mem16(bus, seg::ES, di, v)?;
                    }
                    advance_si = true;
                    advance_di = true;
                }
                0xA6 => {
                    // CMPSB
                    let a = self.read_mem8(bus, src_seg, si)?;
                    let b = self.read_mem8(bus, seg::ES, di)?;
                    let (_, fl) = alu::sub8(a, b, false, self.eflags);
                    self.eflags = self.normalize_eflags(fl);
                    advance_si = true;
                    advance_di = true;
                }
                0xA7 => {
                    // CMPSW / CMPSD
                    if op32 {
                        let a = self.read_mem32(bus, src_seg, si)?;
                        let b = self.read_mem32(bus, seg::ES, di)?;
                        let (_, fl) = alu::sub32(a, b, false, self.eflags);
                        self.eflags = self.normalize_eflags(fl);
                    } else {
                        let a = self.read_mem16(bus, src_seg, si)?;
                        let b = self.read_mem16(bus, seg::ES, di)?;
                        let (_, fl) = alu::sub16(a, b, false, self.eflags);
                        self.eflags = self.normalize_eflags(fl);
                    }
                    advance_si = true;
                    advance_di = true;
                }
                0xAA => {
                    // STOSB
                    let v = self.reg8(0);
                    self.write_mem8(bus, seg::ES, di, v)?;
                    advance_di = true;
                }
                0xAB => {
                    // STOSW / STOSD
                    if op32 {
                        let v = self.reg32(reg::EAX);
                        self.write_mem32(bus, seg::ES, di, v)?;
                    } else {
                        let v = self.reg16(reg::AX);
                        self.write_mem16(bus, seg::ES, di, v)?;
                    }
                    advance_di = true;
                }
                0xAC => {
                    // LODSB
                    let v = self.read_mem8(bus, src_seg, si)?;
                    self.set_reg8(0, v);
                    advance_si = true;
                }
                0xAD => {
                    // LODSW / LODSD
                    if op32 {
                        let v = self.read_mem32(bus, src_seg, si)?;
                        self.set_reg32(reg::EAX, v);
                    } else {
                        let v = self.read_mem16(bus, src_seg, si)?;
                        self.set_reg16(reg::AX, v);
                    }
                    advance_si = true;
                }
                0xAE => {
                    // SCASB
                    let a = self.reg8(0);
                    let b = self.read_mem8(bus, seg::ES, di)?;
                    let (_, fl) = alu::sub8(a, b, false, self.eflags);
                    self.eflags = self.normalize_eflags(fl);
                    advance_di = true;
                }
                0xAF => {
                    // SCASW / SCASD
                    if op32 {
                        let a = self.reg32(reg::EAX);
                        let b = self.read_mem32(bus, seg::ES, di)?;
                        let (_, fl) = alu::sub32(a, b, false, self.eflags);
                        self.eflags = self.normalize_eflags(fl);
                    } else {
                        let a = self.reg16(reg::AX);
                        let b = self.read_mem16(bus, seg::ES, di)?;
                        let (_, fl) = alu::sub16(a, b, false, self.eflags);
                        self.eflags = self.normalize_eflags(fl);
                    }
                    advance_di = true;
                }
                _ => unreachable!(),
            }

            // Update SI/DI AFTER memory accesses succeeded (atomic restartability!).
            if advance_si {
                let next_si = si.wrapping_add(delta as u32);
                if addr32 {
                    self.set_reg32(reg::ESI, next_si);
                } else {
                    self.set_reg16(reg::SI, next_si as u16);
                }
            }
            if advance_di {
                let next_di = di.wrapping_add(delta as u32);
                if addr32 {
                    self.set_reg32(reg::EDI, next_di);
                } else {
                    self.set_reg16(reg::DI, next_di as u16);
                }
            }

            cycles = cycles.saturating_add(4);

            if !has_rep {
                break;
            }

            // Decrement CX/ECX.
            let rem = if addr32 {
                let c = self.reg32(reg::ECX).wrapping_sub(1);
                self.set_reg32(reg::ECX, c);
                c
            } else {
                let c = self.reg16(reg::CX).wrapping_sub(1);
                self.set_reg16(reg::CX, c);
                u32::from(c)
            };
            if rem == 0 {
                break;
            }

            // Conditional termination for REPE/REPNE (and V30 REPC/REPNC).
            if is_cmp_or_scas {
                if (insn.prefixes & pfx::REPE) != 0 && !self.flag(eflags::ZF) {
                    break;
                }
                if (insn.prefixes & pfx::REPNE) != 0 && self.flag(eflags::ZF) {
                    break;
                }
                if (insn.prefixes & pfx::V30_REPC) != 0 && !self.flag(eflags::CF) {
                    break;
                }
                if (insn.prefixes & pfx::V30_REPNC) != 0 && self.flag(eflags::CF) {
                    break;
                }
            }

            iters = iters.saturating_add(1);
            if iters >= max_iters || bus.should_yield() {
                self.eip = start_eip;
                return Ok(iters.saturating_mul(4));
            }
        }

        Ok(cycles)
    }
}
