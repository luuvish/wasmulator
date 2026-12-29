// SPDX-License-Identifier: MIT
//! Clean-room Sony SPC700 8-bit audio CPU implementation (all 256 opcodes).
//!
//! Designed for zero dynamic dispatch and zero heap allocation in hot loops:
//! callers implement [`BusSpc700`] on their concrete bus (either a flat 64 KiB
//! test bus for `SingleStepTests/spc700` or [`crate::apu::SnesApu`]) so
//! [`Spc700::step`] monomorphizes completely at compile time.

use crate::disasm::{disassemble_at, DisassembledInstruction};

/// Sony SPC700 Processor Status Word (`PSW`) flag bit masks (`NVPBHIZC`).
pub mod flags {
    /// Carry flag (bit 0).
    pub const C: u8 = 0x01;
    /// Zero flag (bit 1).
    pub const Z: u8 = 0x02;
    /// Interrupt Enable flag (bit 2; unused on SNES hardware, writable via `EI`/`DI`).
    pub const I: u8 = 0x04;
    /// Half-Carry flag (bit 3).
    pub const H: u8 = 0x08;
    /// Break flag (bit 4; set by `BRK`).
    pub const B: u8 = 0x10;
    /// Direct Page flag (bit 5; `0` = `$0000..=$00FF`, `1` = `$0100..=$01FF`).
    pub const P: u8 = 0x20;
    /// Overflow flag (bit 6).
    pub const V: u8 = 0x40;
    /// Negative flag (bit 7).
    pub const N: u8 = 0x80;
}

/// Hardware vector addresses in the SPC700 address space.
pub mod vectors {
    /// `BRK` / `TCALL 0` vector address (`$FFDE..=$FFDF`).
    pub const BRK: u16 = 0xFFDE;
    /// Hardware `RESET` vector address (`$FFFE..=$FFFF`).
    pub const RESET: u16 = 0xFFFE;
    /// Base address of `TCALL 15` (`$FFC0..=$FFC1`; `TCALL n` is `$FFDE - 2 * n`).
    pub const TCALL_BASE: u16 = 0xFFDE;
}

/// Static-dispatch Sony SPC700 16-bit memory bus interface.
///
/// Every SPC700 clock cycle performs exactly one of [`BusSpc700::read`],
/// [`BusSpc700::write`], or [`BusSpc700::idle`]. Implementing `idle` lets the
/// SNES APU advance hardware timers and the S-DSP cycle-accurately on internal
/// ALU/wait cycles without virtual dispatch.
pub trait BusSpc700 {
    /// Read one byte from the 16-bit SPC700 address space (1 cycle).
    fn read(&mut self, addr: u16) -> u8;

    /// Write one byte to the 16-bit SPC700 address space (1 cycle).
    fn write(&mut self, addr: u16, val: u8);

    /// Side-effect-free memory read for disassemblers, debuggers, and tracing.
    fn peek(&self, addr: u16) -> u8;

    /// Internal / wait cycle (1 cycle without a memory read or write).
    #[inline]
    fn idle(&mut self) {}
}

/// Snapshot of SPC700 CPU state captured immediately before an instruction executes.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Spc700Trace {
    /// Program counter before execution.
    pub pc: u16,
    /// Primary opcode byte.
    pub opcode: u8,
    /// Raw instruction bytes (indices `len..3` are 0).
    pub bytes: [u8; 3],
    /// Encoded instruction length in bytes (`1..=3`).
    pub len: u8,
    /// Accumulator `A` before execution.
    pub a: u8,
    /// Index register `X` before execution.
    pub x: u8,
    /// Index register `Y` before execution.
    pub y: u8,
    /// Stack pointer `SP` before execution.
    pub sp: u8,
    /// Processor status word `PSW` (`NVPBHIZC`) before execution.
    pub psw: u8,
    /// Whether the CPU was halted in `SLEEP` state.
    pub sleeping: bool,
    /// Whether the CPU was halted in `STOP` state.
    pub stopped: bool,
    /// Total elapsed SPC700 cycles before execution.
    pub cycles: u64,
}

/// Clean-room Sony SPC700 8-bit CPU core.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Spc700 {
    /// 8-bit Accumulator `A` (low byte of `YA`).
    pub a: u8,
    /// 8-bit Index register `X`.
    pub x: u8,
    /// 8-bit Index register `Y` (high byte of `YA`).
    pub y: u8,
    /// 8-bit Stack Pointer (`$0100 | sp`).
    pub sp: u8,
    /// 16-bit Program Counter `PC`.
    pub pc: u16,
    /// 8-bit Processor Status Word `PSW` (`NVPBHIZC`).
    pub psw: u8,
    /// True after executing `SLEEP` (`$EF`) until reset.
    pub sleeping: bool,
    /// True after executing `STOP` (`$FF`) until reset.
    pub stopped: bool,
    /// Total elapsed SPC700 clock cycles.
    pub cycles: u64,
}

impl Default for Spc700 {
    fn default() -> Self {
        Self::new()
    }
}

impl Spc700 {
    /// Construct a Sony SPC700 CPU in deterministic power-on state (`PC = $FFC0`, `SP = $EF`, `PSW = $02`).
    pub const fn new() -> Self {
        Self {
            a: 0,
            x: 0,
            y: 0,
            sp: 0xEF,
            pc: 0xFFC0,
            psw: flags::Z,
            sleeping: false,
            stopped: false,
            cycles: 0,
        }
    }

    /// Perform hardware reset: clear registers/halt state, set `PSW = $02` (`Z=1`),
    /// and load `PC` from the reset vector at `$FFFE..=$FFFF`.
    pub fn reset<B: BusSpc700>(&mut self, bus: &mut B) {
        self.a = 0;
        self.x = 0;
        self.y = 0;
        self.sp = 0xEF;
        self.psw = flags::Z;
        self.sleeping = false;
        self.stopped = false;
        let lo = bus.peek(vectors::RESET);
        let hi = bus.peek(vectors::RESET.wrapping_add(1));
        self.pc = u16::from_le_bytes([lo, hi]);
    }

    /// Read the 16-bit `YA` register pair (`Y` = high byte, `A` = low byte).
    #[inline]
    pub const fn ya(&self) -> u16 {
        ((self.y as u16) << 8) | (self.a as u16)
    }

    /// Write the 16-bit `YA` register pair (`Y` = high byte, `A` = low byte).
    #[inline]
    pub fn set_ya(&mut self, val: u16) {
        self.a = val as u8;
        self.y = (val >> 8) as u8;
    }

    /// Return whether a specific flag bit mask in `PSW` is set.
    #[inline]
    pub const fn get_flag(&self, mask: u8) -> bool {
        (self.psw & mask) != 0
    }

    /// Set or clear a specific flag bit mask in `PSW`.
    #[inline]
    pub fn set_flag(&mut self, mask: u8, val: bool) {
        if val {
            self.psw |= mask;
        } else {
            self.psw &= !mask;
        }
    }

    /// Return whether the CPU is halted in either `SLEEP` or `STOP` state.
    #[inline]
    pub const fn is_halted(&self) -> bool {
        self.sleeping || self.stopped
    }

    /// Disassemble the instruction at `addr` without triggering bus side effects.
    #[inline]
    pub fn disassemble_at<B: BusSpc700>(&self, bus: &B, addr: u16) -> DisassembledInstruction {
        disassemble_at(bus, addr)
    }

    /// Capture a side-effect-free trace snapshot of the instruction at `self.pc`.
    pub fn trace_snapshot<B: BusSpc700>(&self, bus: &B) -> Spc700Trace {
        let dis = disassemble_at(bus, self.pc);
        Spc700Trace {
            pc: self.pc,
            opcode: dis.opcode,
            bytes: dis.bytes,
            len: dis.len,
            a: self.a,
            x: self.x,
            y: self.y,
            sp: self.sp,
            psw: self.psw,
            sleeping: self.sleeping,
            stopped: self.stopped,
            cycles: self.cycles,
        }
    }

    /// Capture a pre-execution trace snapshot, execute one instruction, and return `(cycles, trace)`.
    pub fn step_with_trace<B: BusSpc700>(&mut self, bus: &mut B) -> (u8, Spc700Trace) {
        let trace = self.trace_snapshot(bus);
        let cyc = self.step(bus);
        (cyc, trace)
    }

    /// Execute instructions until at least `target_cycles` SPC700 cycles have elapsed,
    /// returning the actual number of cycles executed.
    pub fn run_cycles<B: BusSpc700>(&mut self, bus: &mut B, target_cycles: u32) -> u32 {
        let mut elapsed = 0u32;
        while elapsed < target_cycles {
            elapsed += u32::from(self.step(bus));
        }
        elapsed
    }

    // ---- Internal cycle-counted bus helpers ----

    #[inline]
    const fn dp_addr(&self, offset: u8) -> u16 {
        let page = if (self.psw & flags::P) != 0 {
            0x0100
        } else {
            0x0000
        };
        page | (offset as u16)
    }

    #[inline]
    fn bus_read<B: BusSpc700>(bus: &mut B, addr: u16, cyc: &mut u8) -> u8 {
        *cyc += 1;
        bus.read(addr)
    }

    #[inline]
    fn bus_write<B: BusSpc700>(bus: &mut B, addr: u16, val: u8, cyc: &mut u8) {
        *cyc += 1;
        bus.write(addr, val);
    }

    #[inline]
    fn bus_idle<B: BusSpc700>(bus: &mut B, cyc: &mut u8) {
        *cyc += 1;
        bus.idle();
    }

    #[inline]
    fn fetch_u8<B: BusSpc700>(&mut self, bus: &mut B, cyc: &mut u8) -> u8 {
        let val = Self::bus_read(bus, self.pc, cyc);
        self.pc = self.pc.wrapping_add(1);
        val
    }

    #[inline]
    fn fetch_u16<B: BusSpc700>(&mut self, bus: &mut B, cyc: &mut u8) -> u16 {
        let lo = self.fetch_u8(bus, cyc);
        let hi = self.fetch_u8(bus, cyc);
        u16::from_le_bytes([lo, hi])
    }

    #[inline]
    fn push<B: BusSpc700>(&mut self, bus: &mut B, val: u8, cyc: &mut u8) {
        let addr = 0x0100 | u16::from(self.sp);
        Self::bus_write(bus, addr, val, cyc);
        self.sp = self.sp.wrapping_sub(1);
    }

    #[inline]
    fn pop<B: BusSpc700>(&mut self, bus: &mut B, cyc: &mut u8) -> u8 {
        self.sp = self.sp.wrapping_add(1);
        let addr = 0x0100 | u16::from(self.sp);
        Self::bus_read(bus, addr, cyc)
    }

    #[inline]
    fn read_dp_ptr<B: BusSpc700>(&self, bus: &mut B, dp: u8, cyc: &mut u8) -> u16 {
        let lo = Self::bus_read(bus, self.dp_addr(dp), cyc);
        let hi = Self::bus_read(bus, self.dp_addr(dp.wrapping_add(1)), cyc);
        u16::from_le_bytes([lo, hi])
    }

    // ---- ALU helpers ----

    #[inline]
    fn set_nz(&mut self, val: u8) {
        self.set_flag(flags::N, (val & 0x80) != 0);
        self.set_flag(flags::Z, val == 0);
    }

    #[inline]
    fn set_nz16(&mut self, val: u16) {
        self.set_flag(flags::N, (val & 0x8000) != 0);
        self.set_flag(flags::Z, val == 0);
    }

    #[inline]
    fn alu_or(&mut self, x: u8, y: u8) -> u8 {
        let res = x | y;
        self.set_nz(res);
        res
    }

    #[inline]
    fn alu_and(&mut self, x: u8, y: u8) -> u8 {
        let res = x & y;
        self.set_nz(res);
        res
    }

    #[inline]
    fn alu_eor(&mut self, x: u8, y: u8) -> u8 {
        let res = x ^ y;
        self.set_nz(res);
        res
    }

    #[inline]
    fn alu_cmp(&mut self, x: u8, y: u8) {
        let diff = x.wrapping_sub(y);
        self.set_flag(flags::C, x >= y);
        self.set_nz(diff);
    }

    #[inline]
    fn alu_adc(&mut self, x: u8, y: u8) -> u8 {
        let c_in = u16::from(self.get_flag(flags::C));
        let sum = u16::from(x) + u16::from(y) + c_in;
        let res = sum as u8;
        self.set_flag(flags::C, sum > 0xFF);
        self.set_flag(flags::V, (!(x ^ y) & (x ^ res) & 0x80) != 0);
        self.set_flag(flags::H, ((x ^ y ^ res) & 0x10) != 0);
        self.set_nz(res);
        res
    }

    #[inline]
    fn alu_sbc(&mut self, x: u8, y: u8) -> u8 {
        self.alu_adc(x, !y)
    }

    #[inline]
    fn alu_asl(&mut self, val: u8) -> u8 {
        self.set_flag(flags::C, (val & 0x80) != 0);
        let res = val << 1;
        self.set_nz(res);
        res
    }

    #[inline]
    fn alu_rol(&mut self, val: u8) -> u8 {
        let c_in = u8::from(self.get_flag(flags::C));
        self.set_flag(flags::C, (val & 0x80) != 0);
        let res = (val << 1) | c_in;
        self.set_nz(res);
        res
    }

    #[inline]
    fn alu_lsr(&mut self, val: u8) -> u8 {
        self.set_flag(flags::C, (val & 0x01) != 0);
        let res = val >> 1;
        self.set_nz(res);
        res
    }

    #[inline]
    fn alu_ror(&mut self, val: u8) -> u8 {
        let c_in = if self.get_flag(flags::C) { 0x80 } else { 0 };
        self.set_flag(flags::C, (val & 0x01) != 0);
        let res = (val >> 1) | c_in;
        self.set_nz(res);
        res
    }

    #[inline]
    fn alu_dec(&mut self, val: u8) -> u8 {
        let res = val.wrapping_sub(1);
        self.set_nz(res);
        res
    }

    #[inline]
    fn alu_inc(&mut self, val: u8) -> u8 {
        let res = val.wrapping_add(1);
        self.set_nz(res);
        res
    }

    #[inline]
    fn branch_if<B: BusSpc700>(&mut self, bus: &mut B, cond: bool, cyc: &mut u8) {
        let rel = self.fetch_u8(bus, cyc);
        if cond {
            Self::bus_idle(bus, cyc);
            Self::bus_idle(bus, cyc);
            self.pc = self.pc.wrapping_add(i16::from(rel as i8) as u16);
        }
    }

    /// Execute one ALU operation `op_group` (`0=OR, 1=AND, 2=EOR, 3=CMP, 4=ADC, 5=SBC`).
    #[inline]
    fn apply_alu(&mut self, op_group: u8, lhs: u8, rhs: u8) -> Option<u8> {
        match op_group {
            0 => Some(self.alu_or(lhs, rhs)),
            1 => Some(self.alu_and(lhs, rhs)),
            2 => Some(self.alu_eor(lhs, rhs)),
            3 => {
                self.alu_cmp(lhs, rhs);
                None
            }
            4 => Some(self.alu_adc(lhs, rhs)),
            _ => Some(self.alu_sbc(lhs, rhs)),
        }
    }

    /// Execute one RMW shift/inc/dec operation `op_group` (`0=ASL, 1=ROL, 2=LSR, 3=ROR, 4=DEC, 5=INC`).
    #[inline]
    fn apply_rmw(&mut self, op_group: u8, val: u8) -> u8 {
        match op_group {
            0 => self.alu_asl(val),
            1 => self.alu_rol(val),
            2 => self.alu_lsr(val),
            3 => self.alu_ror(val),
            4 => self.alu_dec(val),
            _ => self.alu_inc(val),
        }
    }

    /// Execute one Sony SPC700 instruction and return the exact elapsed clock cycles.
    ///
    /// Hot-loop execution entry point: zero dynamic dispatch, zero heap allocations.
    pub fn step<B: BusSpc700>(&mut self, bus: &mut B) -> u8 {
        let mut cyc = 0u8;

        if self.sleeping || self.stopped {
            Self::bus_idle(bus, &mut cyc);
            Self::bus_idle(bus, &mut cyc);
            self.cycles = self.cycles.wrapping_add(u64::from(cyc));
            return cyc;
        }

        let opcode = self.fetch_u8(bus, &mut cyc);

        match opcode {
            // ---- Column 0: Control / Flag / Conditional Branches ----
            0x00 => {
                // NOP (2 cycles)
                let _ = Self::bus_read(bus, self.pc, &mut cyc);
            }
            0x10 => self.branch_if(bus, !self.get_flag(flags::N), &mut cyc), // BPL
            0x20 => {
                // CLRP (2 cycles)
                let _ = Self::bus_read(bus, self.pc, &mut cyc);
                self.set_flag(flags::P, false);
            }
            0x30 => self.branch_if(bus, self.get_flag(flags::N), &mut cyc), // BMI
            0x40 => {
                // SETP (2 cycles)
                let _ = Self::bus_read(bus, self.pc, &mut cyc);
                self.set_flag(flags::P, true);
            }
            0x50 => self.branch_if(bus, !self.get_flag(flags::V), &mut cyc), // BVC
            0x60 => {
                // CLRC (2 cycles)
                let _ = Self::bus_read(bus, self.pc, &mut cyc);
                self.set_flag(flags::C, false);
            }
            0x70 => self.branch_if(bus, self.get_flag(flags::V), &mut cyc), // BVS
            0x80 => {
                // SETC (2 cycles)
                let _ = Self::bus_read(bus, self.pc, &mut cyc);
                self.set_flag(flags::C, true);
            }
            0x90 => self.branch_if(bus, !self.get_flag(flags::C), &mut cyc), // BCC
            0xA0 => {
                // EI (3 cycles)
                let _ = Self::bus_read(bus, self.pc, &mut cyc);
                Self::bus_idle(bus, &mut cyc);
                self.set_flag(flags::I, true);
            }
            0xB0 => self.branch_if(bus, self.get_flag(flags::C), &mut cyc), // BCS
            0xC0 => {
                // DI (3 cycles)
                let _ = Self::bus_read(bus, self.pc, &mut cyc);
                Self::bus_idle(bus, &mut cyc);
                self.set_flag(flags::I, false);
            }
            0xD0 => self.branch_if(bus, !self.get_flag(flags::Z), &mut cyc), // BNE
            0xE0 => {
                // CLRV (2 cycles; clears BOTH V and H)
                let _ = Self::bus_read(bus, self.pc, &mut cyc);
                self.psw &= !(flags::V | flags::H);
            }
            0xF0 => self.branch_if(bus, self.get_flag(flags::Z), &mut cyc), // BEQ

            // ---- Column 1: TCALL 0..=15 (8 cycles) ----
            0x01 | 0x11 | 0x21 | 0x31 | 0x41 | 0x51 | 0x61 | 0x71 | 0x81 | 0x91 | 0xA1 | 0xB1
            | 0xC1 | 0xD1 | 0xE1 | 0xF1 => {
                let n = u16::from(opcode >> 4);
                let _ = Self::bus_read(bus, self.pc, &mut cyc);
                Self::bus_idle(bus, &mut cyc);
                let ret = self.pc;
                self.push(bus, (ret >> 8) as u8, &mut cyc);
                self.push(bus, ret as u8, &mut cyc);
                Self::bus_idle(bus, &mut cyc);
                let vec = vectors::TCALL_BASE.wrapping_sub(n * 2);
                let lo = Self::bus_read(bus, vec, &mut cyc);
                let hi = Self::bus_read(bus, vec.wrapping_add(1), &mut cyc);
                self.pc = u16::from_le_bytes([lo, hi]);
            }

            // ---- Column 2: SET1 / CLR1 dp.bit (4 cycles) ----
            0x02 | 0x12 | 0x22 | 0x32 | 0x42 | 0x52 | 0x62 | 0x72 | 0x82 | 0x92 | 0xA2 | 0xB2
            | 0xC2 | 0xD2 | 0xE2 | 0xF2 => {
                let dp = self.fetch_u8(bus, &mut cyc);
                let addr = self.dp_addr(dp);
                let bit = 1u8 << (opcode >> 5);
                let val = Self::bus_read(bus, addr, &mut cyc);
                let out = if (opcode & 0x10) == 0 {
                    val | bit
                } else {
                    val & !bit
                };
                Self::bus_write(bus, addr, out, &mut cyc);
            }

            // ---- Column 3: BBS / BBC dp.bit, rel (5/7 cycles) ----
            0x03 | 0x13 | 0x23 | 0x33 | 0x43 | 0x53 | 0x63 | 0x73 | 0x83 | 0x93 | 0xA3 | 0xB3
            | 0xC3 | 0xD3 | 0xE3 | 0xF3 => {
                let dp = self.fetch_u8(bus, &mut cyc);
                let addr = self.dp_addr(dp);
                let val = Self::bus_read(bus, addr, &mut cyc);
                Self::bus_idle(bus, &mut cyc);
                let bit_set = (val & (1u8 << (opcode >> 5))) != 0;
                let cond = if (opcode & 0x10) == 0 {
                    bit_set
                } else {
                    !bit_set
                };
                self.branch_if(bus, cond, &mut cyc);
            }

            // ---- Columns 4..9, Rows 0..B: Core ALU (OR, AND, EOR, CMP, ADC, SBC) ----
            // Even rows x4: OP A, dp (3 cycles)
            0x04 | 0x24 | 0x44 | 0x64 | 0x84 | 0xA4 => {
                let dp = self.fetch_u8(bus, &mut cyc);
                let val = Self::bus_read(bus, self.dp_addr(dp), &mut cyc);
                if let Some(res) = self.apply_alu(opcode >> 5, self.a, val) {
                    self.a = res;
                }
            }
            // Odd rows x4: OP A, dp+X (4 cycles)
            0x14 | 0x34 | 0x54 | 0x74 | 0x94 | 0xB4 => {
                let dp = self.fetch_u8(bus, &mut cyc);
                Self::bus_idle(bus, &mut cyc);
                let addr = self.dp_addr(dp.wrapping_add(self.x));
                let val = Self::bus_read(bus, addr, &mut cyc);
                if let Some(res) = self.apply_alu(opcode >> 5, self.a, val) {
                    self.a = res;
                }
            }
            // Even rows x5: OP A, !abs (4 cycles)
            0x05 | 0x25 | 0x45 | 0x65 | 0x85 | 0xA5 => {
                let addr = self.fetch_u16(bus, &mut cyc);
                let val = Self::bus_read(bus, addr, &mut cyc);
                if let Some(res) = self.apply_alu(opcode >> 5, self.a, val) {
                    self.a = res;
                }
            }
            // Odd rows x5: OP A, !abs+X (5 cycles)
            0x15 | 0x35 | 0x55 | 0x75 | 0x95 | 0xB5 => {
                let base = self.fetch_u16(bus, &mut cyc);
                Self::bus_idle(bus, &mut cyc);
                let val = Self::bus_read(bus, base.wrapping_add(u16::from(self.x)), &mut cyc);
                if let Some(res) = self.apply_alu(opcode >> 5, self.a, val) {
                    self.a = res;
                }
            }
            // Even rows x6: OP A, (X) (3 cycles)
            0x06 | 0x26 | 0x46 | 0x66 | 0x86 | 0xA6 => {
                let _ = Self::bus_read(bus, self.pc, &mut cyc);
                let val = Self::bus_read(bus, self.dp_addr(self.x), &mut cyc);
                if let Some(res) = self.apply_alu(opcode >> 5, self.a, val) {
                    self.a = res;
                }
            }
            // Odd rows x6: OP A, !abs+Y (5 cycles)
            0x16 | 0x36 | 0x56 | 0x76 | 0x96 | 0xB6 => {
                let base = self.fetch_u16(bus, &mut cyc);
                Self::bus_idle(bus, &mut cyc);
                let val = Self::bus_read(bus, base.wrapping_add(u16::from(self.y)), &mut cyc);
                if let Some(res) = self.apply_alu(opcode >> 5, self.a, val) {
                    self.a = res;
                }
            }
            // Even rows x7: OP A, [dp+X] (6 cycles)
            0x07 | 0x27 | 0x47 | 0x67 | 0x87 | 0xA7 => {
                let dp = self.fetch_u8(bus, &mut cyc);
                Self::bus_idle(bus, &mut cyc);
                let ptr = self.read_dp_ptr(bus, dp.wrapping_add(self.x), &mut cyc);
                let val = Self::bus_read(bus, ptr, &mut cyc);
                if let Some(res) = self.apply_alu(opcode >> 5, self.a, val) {
                    self.a = res;
                }
            }
            // Odd rows x7: OP A, [dp]+Y (6 cycles)
            0x17 | 0x37 | 0x57 | 0x77 | 0x97 | 0xB7 => {
                let dp = self.fetch_u8(bus, &mut cyc);
                Self::bus_idle(bus, &mut cyc);
                let ptr = self.read_dp_ptr(bus, dp, &mut cyc);
                let val = Self::bus_read(bus, ptr.wrapping_add(u16::from(self.y)), &mut cyc);
                if let Some(res) = self.apply_alu(opcode >> 5, self.a, val) {
                    self.a = res;
                }
            }
            // Even rows x8: OP A, #imm (2 cycles)
            0x08 | 0x28 | 0x48 | 0x68 | 0x88 | 0xA8 => {
                let imm = self.fetch_u8(bus, &mut cyc);
                if let Some(res) = self.apply_alu(opcode >> 5, self.a, imm) {
                    self.a = res;
                }
            }
            // Odd rows x8: OP dp, #imm (5 cycles; CMP idles on cycle 5)
            0x18 | 0x38 | 0x58 | 0x78 | 0x98 | 0xB8 => {
                let imm = self.fetch_u8(bus, &mut cyc);
                let dp = self.fetch_u8(bus, &mut cyc);
                let addr = self.dp_addr(dp);
                let dst = Self::bus_read(bus, addr, &mut cyc);
                if let Some(res) = self.apply_alu(opcode >> 5, dst, imm) {
                    Self::bus_write(bus, addr, res, &mut cyc);
                } else {
                    Self::bus_idle(bus, &mut cyc);
                }
            }
            // Even rows x9: OP dp(d), dp(s) (6 cycles; CMP idles on cycle 6)
            0x09 | 0x29 | 0x49 | 0x69 | 0x89 | 0xA9 => {
                let src_dp = self.fetch_u8(bus, &mut cyc);
                let src = Self::bus_read(bus, self.dp_addr(src_dp), &mut cyc);
                let dst_dp = self.fetch_u8(bus, &mut cyc);
                let dst_addr = self.dp_addr(dst_dp);
                let dst = Self::bus_read(bus, dst_addr, &mut cyc);
                if let Some(res) = self.apply_alu(opcode >> 5, dst, src) {
                    Self::bus_write(bus, dst_addr, res, &mut cyc);
                } else {
                    Self::bus_idle(bus, &mut cyc);
                }
            }
            // Odd rows x9: OP (X), (Y) (5 cycles; CMP idles on cycle 5)
            0x19 | 0x39 | 0x59 | 0x79 | 0x99 | 0xB9 => {
                let _ = Self::bus_read(bus, self.pc, &mut cyc);
                let src = Self::bus_read(bus, self.dp_addr(self.y), &mut cyc);
                let dst_addr = self.dp_addr(self.x);
                let dst = Self::bus_read(bus, dst_addr, &mut cyc);
                if let Some(res) = self.apply_alu(opcode >> 5, dst, src) {
                    Self::bus_write(bus, dst_addr, res, &mut cyc);
                } else {
                    Self::bus_idle(bus, &mut cyc);
                }
            }

            // ---- Rows C..F, Columns 4..9: MOV Loads/Stores & CMP X,#imm ----
            0xC4 => {
                // MOV dp, A (4 cycles, dummy read)
                let dp = self.fetch_u8(bus, &mut cyc);
                let addr = self.dp_addr(dp);
                let _ = Self::bus_read(bus, addr, &mut cyc);
                Self::bus_write(bus, addr, self.a, &mut cyc);
            }
            0xC5 => {
                // MOV !abs, A (5 cycles, dummy read)
                let addr = self.fetch_u16(bus, &mut cyc);
                let _ = Self::bus_read(bus, addr, &mut cyc);
                Self::bus_write(bus, addr, self.a, &mut cyc);
            }
            0xC6 => {
                // MOV (X), A (4 cycles, dummy read)
                let _ = Self::bus_read(bus, self.pc, &mut cyc);
                let addr = self.dp_addr(self.x);
                let _ = Self::bus_read(bus, addr, &mut cyc);
                Self::bus_write(bus, addr, self.a, &mut cyc);
            }
            0xC7 => {
                // MOV [dp+X], A (7 cycles, dummy read)
                let dp = self.fetch_u8(bus, &mut cyc);
                Self::bus_idle(bus, &mut cyc);
                let ptr = self.read_dp_ptr(bus, dp.wrapping_add(self.x), &mut cyc);
                let _ = Self::bus_read(bus, ptr, &mut cyc);
                Self::bus_write(bus, ptr, self.a, &mut cyc);
            }
            0xC8 => {
                // CMP X, #imm (2 cycles)
                let imm = self.fetch_u8(bus, &mut cyc);
                self.alu_cmp(self.x, imm);
            }
            0xC9 => {
                // MOV !abs, X (5 cycles, dummy read)
                let addr = self.fetch_u16(bus, &mut cyc);
                let _ = Self::bus_read(bus, addr, &mut cyc);
                Self::bus_write(bus, addr, self.x, &mut cyc);
            }
            0xD4 => {
                // MOV dp+X, A (5 cycles, dummy read)
                let dp = self.fetch_u8(bus, &mut cyc);
                Self::bus_idle(bus, &mut cyc);
                let addr = self.dp_addr(dp.wrapping_add(self.x));
                let _ = Self::bus_read(bus, addr, &mut cyc);
                Self::bus_write(bus, addr, self.a, &mut cyc);
            }
            0xD5 => {
                // MOV !abs+X, A (6 cycles, dummy read)
                let base = self.fetch_u16(bus, &mut cyc);
                Self::bus_idle(bus, &mut cyc);
                let addr = base.wrapping_add(u16::from(self.x));
                let _ = Self::bus_read(bus, addr, &mut cyc);
                Self::bus_write(bus, addr, self.a, &mut cyc);
            }
            0xD6 => {
                // MOV !abs+Y, A (6 cycles, dummy read)
                let base = self.fetch_u16(bus, &mut cyc);
                Self::bus_idle(bus, &mut cyc);
                let addr = base.wrapping_add(u16::from(self.y));
                let _ = Self::bus_read(bus, addr, &mut cyc);
                Self::bus_write(bus, addr, self.a, &mut cyc);
            }
            0xD7 => {
                // MOV [dp]+Y, A (7 cycles, dummy read)
                let dp = self.fetch_u8(bus, &mut cyc);
                Self::bus_idle(bus, &mut cyc);
                let ptr = self.read_dp_ptr(bus, dp, &mut cyc);
                let addr = ptr.wrapping_add(u16::from(self.y));
                let _ = Self::bus_read(bus, addr, &mut cyc);
                Self::bus_write(bus, addr, self.a, &mut cyc);
            }
            0xD8 => {
                // MOV dp, X (4 cycles, dummy read)
                let dp = self.fetch_u8(bus, &mut cyc);
                let addr = self.dp_addr(dp);
                let _ = Self::bus_read(bus, addr, &mut cyc);
                Self::bus_write(bus, addr, self.x, &mut cyc);
            }
            0xD9 => {
                // MOV dp+Y, X (5 cycles, dummy read)
                let dp = self.fetch_u8(bus, &mut cyc);
                Self::bus_idle(bus, &mut cyc);
                let addr = self.dp_addr(dp.wrapping_add(self.y));
                let _ = Self::bus_read(bus, addr, &mut cyc);
                Self::bus_write(bus, addr, self.x, &mut cyc);
            }
            0xE4 => {
                // MOV A, dp (3 cycles)
                let dp = self.fetch_u8(bus, &mut cyc);
                self.a = Self::bus_read(bus, self.dp_addr(dp), &mut cyc);
                self.set_nz(self.a);
            }
            0xE5 => {
                // MOV A, !abs (4 cycles)
                let addr = self.fetch_u16(bus, &mut cyc);
                self.a = Self::bus_read(bus, addr, &mut cyc);
                self.set_nz(self.a);
            }
            0xE6 => {
                // MOV A, (X) (3 cycles)
                let _ = Self::bus_read(bus, self.pc, &mut cyc);
                self.a = Self::bus_read(bus, self.dp_addr(self.x), &mut cyc);
                self.set_nz(self.a);
            }
            0xE7 => {
                // MOV A, [dp+X] (6 cycles)
                let dp = self.fetch_u8(bus, &mut cyc);
                Self::bus_idle(bus, &mut cyc);
                let ptr = self.read_dp_ptr(bus, dp.wrapping_add(self.x), &mut cyc);
                self.a = Self::bus_read(bus, ptr, &mut cyc);
                self.set_nz(self.a);
            }
            0xE8 => {
                // MOV A, #imm (2 cycles)
                self.a = self.fetch_u8(bus, &mut cyc);
                self.set_nz(self.a);
            }
            0xE9 => {
                // MOV X, !abs (4 cycles)
                let addr = self.fetch_u16(bus, &mut cyc);
                self.x = Self::bus_read(bus, addr, &mut cyc);
                self.set_nz(self.x);
            }
            0xF4 => {
                // MOV A, dp+X (4 cycles)
                let dp = self.fetch_u8(bus, &mut cyc);
                Self::bus_idle(bus, &mut cyc);
                let addr = self.dp_addr(dp.wrapping_add(self.x));
                self.a = Self::bus_read(bus, addr, &mut cyc);
                self.set_nz(self.a);
            }
            0xF5 => {
                // MOV A, !abs+X (5 cycles)
                let base = self.fetch_u16(bus, &mut cyc);
                Self::bus_idle(bus, &mut cyc);
                self.a = Self::bus_read(bus, base.wrapping_add(u16::from(self.x)), &mut cyc);
                self.set_nz(self.a);
            }
            0xF6 => {
                // MOV A, !abs+Y (5 cycles)
                let base = self.fetch_u16(bus, &mut cyc);
                Self::bus_idle(bus, &mut cyc);
                self.a = Self::bus_read(bus, base.wrapping_add(u16::from(self.y)), &mut cyc);
                self.set_nz(self.a);
            }
            0xF7 => {
                // MOV A, [dp]+Y (6 cycles)
                let dp = self.fetch_u8(bus, &mut cyc);
                Self::bus_idle(bus, &mut cyc);
                let ptr = self.read_dp_ptr(bus, dp, &mut cyc);
                self.a = Self::bus_read(bus, ptr.wrapping_add(u16::from(self.y)), &mut cyc);
                self.set_nz(self.a);
            }
            0xF8 => {
                // MOV X, dp (3 cycles)
                let dp = self.fetch_u8(bus, &mut cyc);
                self.x = Self::bus_read(bus, self.dp_addr(dp), &mut cyc);
                self.set_nz(self.x);
            }
            0xF9 => {
                // MOV X, dp+Y (4 cycles)
                let dp = self.fetch_u8(bus, &mut cyc);
                Self::bus_idle(bus, &mut cyc);
                let addr = self.dp_addr(dp.wrapping_add(self.y));
                self.x = Self::bus_read(bus, addr, &mut cyc);
                self.set_nz(self.x);
            }

            // ---- Column A: 1-bit Carry/Mem Ops, 16-bit YA Ops, MOV dp, dp ----
            0x0A => {
                // OR1 C, mem.bit (5 cycles)
                let word = self.fetch_u16(bus, &mut cyc);
                let val = Self::bus_read(bus, word & 0x1FFF, &mut cyc);
                Self::bus_idle(bus, &mut cyc);
                if ((val >> (word >> 13)) & 1) != 0 {
                    self.set_flag(flags::C, true);
                }
            }
            0x1A => {
                // DECW dp (6 cycles; writes lo before reading hi)
                let dp = self.fetch_u8(bus, &mut cyc);
                let lo_addr = self.dp_addr(dp);
                let hi_addr = self.dp_addr(dp.wrapping_add(1));
                let lo = Self::bus_read(bus, lo_addr, &mut cyc);
                let (new_lo, borrow) = lo.overflowing_sub(1);
                Self::bus_write(bus, lo_addr, new_lo, &mut cyc);
                let hi = Self::bus_read(bus, hi_addr, &mut cyc);
                let new_hi = hi.wrapping_sub(u8::from(borrow));
                Self::bus_write(bus, hi_addr, new_hi, &mut cyc);
                self.set_nz16(u16::from_le_bytes([new_lo, new_hi]));
            }
            0x2A => {
                // OR1 C, /mem.bit (5 cycles)
                let word = self.fetch_u16(bus, &mut cyc);
                let val = Self::bus_read(bus, word & 0x1FFF, &mut cyc);
                Self::bus_idle(bus, &mut cyc);
                if ((val >> (word >> 13)) & 1) == 0 {
                    self.set_flag(flags::C, true);
                }
            }
            0x3A => {
                // INCW dp (6 cycles; writes lo before reading hi)
                let dp = self.fetch_u8(bus, &mut cyc);
                let lo_addr = self.dp_addr(dp);
                let hi_addr = self.dp_addr(dp.wrapping_add(1));
                let lo = Self::bus_read(bus, lo_addr, &mut cyc);
                let (new_lo, carry) = lo.overflowing_add(1);
                Self::bus_write(bus, lo_addr, new_lo, &mut cyc);
                let hi = Self::bus_read(bus, hi_addr, &mut cyc);
                let new_hi = hi.wrapping_add(u8::from(carry));
                Self::bus_write(bus, hi_addr, new_hi, &mut cyc);
                self.set_nz16(u16::from_le_bytes([new_lo, new_hi]));
            }
            0x4A => {
                // AND1 C, mem.bit (4 cycles)
                let word = self.fetch_u16(bus, &mut cyc);
                let val = Self::bus_read(bus, word & 0x1FFF, &mut cyc);
                if ((val >> (word >> 13)) & 1) == 0 {
                    self.set_flag(flags::C, false);
                }
            }
            0x5A => {
                // CMPW YA, dp (4 cycles)
                let dp = self.fetch_u8(bus, &mut cyc);
                let word = self.read_dp_ptr(bus, dp, &mut cyc);
                let ya = self.ya();
                let diff = ya.wrapping_sub(word);
                self.set_flag(flags::C, ya >= word);
                self.set_nz16(diff);
            }
            0x6A => {
                // AND1 C, /mem.bit (4 cycles)
                let word = self.fetch_u16(bus, &mut cyc);
                let val = Self::bus_read(bus, word & 0x1FFF, &mut cyc);
                if ((val >> (word >> 13)) & 1) != 0 {
                    self.set_flag(flags::C, false);
                }
            }
            0x7A => {
                // ADDW YA, dp (5 cycles; H/V/C from high-byte addition)
                let dp = self.fetch_u8(bus, &mut cyc);
                let lo = Self::bus_read(bus, self.dp_addr(dp), &mut cyc);
                Self::bus_idle(bus, &mut cyc);
                let hi = Self::bus_read(bus, self.dp_addr(dp.wrapping_add(1)), &mut cyc);
                let ya = self.ya();
                let word = u16::from_le_bytes([lo, hi]);
                let sum32 = u32::from(ya) + u32::from(word);
                let res = sum32 as u16;
                self.set_ya(res);
                self.set_flag(flags::C, sum32 > 0xFFFF);
                self.set_flag(flags::V, (!(ya ^ word) & (ya ^ res) & 0x8000) != 0);
                self.set_flag(flags::H, ((ya ^ word ^ res) & 0x1000) != 0);
                self.set_nz16(res);
            }
            0x8A => {
                // EOR1 C, mem.bit (5 cycles)
                let word = self.fetch_u16(bus, &mut cyc);
                let val = Self::bus_read(bus, word & 0x1FFF, &mut cyc);
                Self::bus_idle(bus, &mut cyc);
                if ((val >> (word >> 13)) & 1) != 0 {
                    self.psw ^= flags::C;
                }
            }
            0x9A => {
                // SUBW YA, dp (5 cycles; H/V/C from high-byte subtraction)
                let dp = self.fetch_u8(bus, &mut cyc);
                let lo = Self::bus_read(bus, self.dp_addr(dp), &mut cyc);
                Self::bus_idle(bus, &mut cyc);
                let hi = Self::bus_read(bus, self.dp_addr(dp.wrapping_add(1)), &mut cyc);
                let ya = self.ya();
                let word = u16::from_le_bytes([lo, hi]);
                let res = ya.wrapping_sub(word);
                self.set_ya(res);
                self.set_flag(flags::C, ya >= word);
                self.set_flag(flags::V, ((ya ^ word) & (ya ^ res) & 0x8000) != 0);
                self.set_flag(flags::H, ((ya ^ word ^ res) & 0x1000) == 0);
                self.set_nz16(res);
            }
            0xAA => {
                // MOV1 C, mem.bit (4 cycles)
                let word = self.fetch_u16(bus, &mut cyc);
                let val = Self::bus_read(bus, word & 0x1FFF, &mut cyc);
                self.set_flag(flags::C, ((val >> (word >> 13)) & 1) != 0);
            }
            0xBA => {
                // MOVW YA, dp (5 cycles)
                let dp = self.fetch_u8(bus, &mut cyc);
                let lo = Self::bus_read(bus, self.dp_addr(dp), &mut cyc);
                Self::bus_idle(bus, &mut cyc);
                let hi = Self::bus_read(bus, self.dp_addr(dp.wrapping_add(1)), &mut cyc);
                let word = u16::from_le_bytes([lo, hi]);
                self.set_ya(word);
                self.set_nz16(word);
            }
            0xCA => {
                // MOV1 mem.bit, C (6 cycles)
                let word = self.fetch_u16(bus, &mut cyc);
                let addr = word & 0x1FFF;
                let mask = 1u8 << (word >> 13);
                let val = Self::bus_read(bus, addr, &mut cyc);
                Self::bus_idle(bus, &mut cyc);
                let out = if self.get_flag(flags::C) {
                    val | mask
                } else {
                    val & !mask
                };
                Self::bus_write(bus, addr, out, &mut cyc);
            }
            0xDA => {
                // MOVW dp, YA (5 cycles; dummy read on low byte only)
                let dp = self.fetch_u8(bus, &mut cyc);
                let lo_addr = self.dp_addr(dp);
                let hi_addr = self.dp_addr(dp.wrapping_add(1));
                let _ = Self::bus_read(bus, lo_addr, &mut cyc);
                Self::bus_write(bus, lo_addr, self.a, &mut cyc);
                Self::bus_write(bus, hi_addr, self.y, &mut cyc);
            }
            0xEA => {
                // NOT1 mem.bit (5 cycles)
                let word = self.fetch_u16(bus, &mut cyc);
                let addr = word & 0x1FFF;
                let mask = 1u8 << (word >> 13);
                let val = Self::bus_read(bus, addr, &mut cyc);
                Self::bus_write(bus, addr, val ^ mask, &mut cyc);
            }
            0xFA => {
                // MOV dp(d), dp(s) (5 cycles; NO dummy read of destination)
                let src_dp = self.fetch_u8(bus, &mut cyc);
                let val = Self::bus_read(bus, self.dp_addr(src_dp), &mut cyc);
                let dst_dp = self.fetch_u8(bus, &mut cyc);
                Self::bus_write(bus, self.dp_addr(dst_dp), val, &mut cyc);
            }

            // ---- Column B: RMW dp/dp+X & MOV Y ----
            0x0B | 0x2B | 0x4B | 0x6B | 0x8B | 0xAB => {
                // ASL/ROL/LSR/ROR/DEC/INC dp (4 cycles)
                let dp = self.fetch_u8(bus, &mut cyc);
                let addr = self.dp_addr(dp);
                let val = Self::bus_read(bus, addr, &mut cyc);
                let res = self.apply_rmw(opcode >> 5, val);
                Self::bus_write(bus, addr, res, &mut cyc);
            }
            0x1B | 0x3B | 0x5B | 0x7B | 0x9B | 0xBB => {
                // ASL/ROL/LSR/ROR/DEC/INC dp+X (5 cycles)
                let dp = self.fetch_u8(bus, &mut cyc);
                Self::bus_idle(bus, &mut cyc);
                let addr = self.dp_addr(dp.wrapping_add(self.x));
                let val = Self::bus_read(bus, addr, &mut cyc);
                let res = self.apply_rmw(opcode >> 5, val);
                Self::bus_write(bus, addr, res, &mut cyc);
            }
            0xCB => {
                // MOV dp, Y (4 cycles, dummy read)
                let dp = self.fetch_u8(bus, &mut cyc);
                let addr = self.dp_addr(dp);
                let _ = Self::bus_read(bus, addr, &mut cyc);
                Self::bus_write(bus, addr, self.y, &mut cyc);
            }
            0xDB => {
                // MOV dp+X, Y (5 cycles, dummy read)
                let dp = self.fetch_u8(bus, &mut cyc);
                Self::bus_idle(bus, &mut cyc);
                let addr = self.dp_addr(dp.wrapping_add(self.x));
                let _ = Self::bus_read(bus, addr, &mut cyc);
                Self::bus_write(bus, addr, self.y, &mut cyc);
            }
            0xEB => {
                // MOV Y, dp (3 cycles)
                let dp = self.fetch_u8(bus, &mut cyc);
                self.y = Self::bus_read(bus, self.dp_addr(dp), &mut cyc);
                self.set_nz(self.y);
            }
            0xFB => {
                // MOV Y, dp+X (4 cycles)
                let dp = self.fetch_u8(bus, &mut cyc);
                Self::bus_idle(bus, &mut cyc);
                let addr = self.dp_addr(dp.wrapping_add(self.x));
                self.y = Self::bus_read(bus, addr, &mut cyc);
                self.set_nz(self.y);
            }

            // ---- Column C: RMW !abs / A, MOV Y !abs, INC/DEC Y ----
            0x0C | 0x2C | 0x4C | 0x6C | 0x8C | 0xAC => {
                // ASL/ROL/LSR/ROR/DEC/INC !abs (5 cycles)
                let addr = self.fetch_u16(bus, &mut cyc);
                let val = Self::bus_read(bus, addr, &mut cyc);
                let res = self.apply_rmw(opcode >> 5, val);
                Self::bus_write(bus, addr, res, &mut cyc);
            }
            0x1C | 0x3C | 0x5C | 0x7C | 0x9C | 0xBC => {
                // ASL/ROL/LSR/ROR/DEC/INC A (2 cycles)
                let _ = Self::bus_read(bus, self.pc, &mut cyc);
                self.a = self.apply_rmw(opcode >> 5, self.a);
            }
            0xCC => {
                // MOV !abs, Y (5 cycles, dummy read)
                let addr = self.fetch_u16(bus, &mut cyc);
                let _ = Self::bus_read(bus, addr, &mut cyc);
                Self::bus_write(bus, addr, self.y, &mut cyc);
            }
            0xDC => {
                // DEC Y (2 cycles)
                let _ = Self::bus_read(bus, self.pc, &mut cyc);
                self.y = self.alu_dec(self.y);
            }
            0xEC => {
                // MOV Y, !abs (4 cycles)
                let addr = self.fetch_u16(bus, &mut cyc);
                self.y = Self::bus_read(bus, addr, &mut cyc);
                self.set_nz(self.y);
            }
            0xFC => {
                // INC Y (2 cycles)
                let _ = Self::bus_read(bus, self.pc, &mut cyc);
                self.y = self.alu_inc(self.y);
            }

            // ---- Column D: PUSH, INC/DEC X, Register Moves, NOTC ----
            0x0D => {
                // PUSH PSW (4 cycles)
                let _ = Self::bus_read(bus, self.pc, &mut cyc);
                self.push(bus, self.psw, &mut cyc);
                Self::bus_idle(bus, &mut cyc);
            }
            0x1D => {
                // DEC X (2 cycles)
                let _ = Self::bus_read(bus, self.pc, &mut cyc);
                self.x = self.alu_dec(self.x);
            }
            0x2D => {
                // PUSH A (4 cycles)
                let _ = Self::bus_read(bus, self.pc, &mut cyc);
                self.push(bus, self.a, &mut cyc);
                Self::bus_idle(bus, &mut cyc);
            }
            0x3D => {
                // INC X (2 cycles)
                let _ = Self::bus_read(bus, self.pc, &mut cyc);
                self.x = self.alu_inc(self.x);
            }
            0x4D => {
                // PUSH X (4 cycles)
                let _ = Self::bus_read(bus, self.pc, &mut cyc);
                self.push(bus, self.x, &mut cyc);
                Self::bus_idle(bus, &mut cyc);
            }
            0x5D => {
                // MOV X, A (2 cycles)
                let _ = Self::bus_read(bus, self.pc, &mut cyc);
                self.x = self.a;
                self.set_nz(self.x);
            }
            0x6D => {
                // PUSH Y (4 cycles)
                let _ = Self::bus_read(bus, self.pc, &mut cyc);
                self.push(bus, self.y, &mut cyc);
                Self::bus_idle(bus, &mut cyc);
            }
            0x7D => {
                // MOV A, X (2 cycles)
                let _ = Self::bus_read(bus, self.pc, &mut cyc);
                self.a = self.x;
                self.set_nz(self.a);
            }
            0x8D => {
                // MOV Y, #imm (2 cycles)
                self.y = self.fetch_u8(bus, &mut cyc);
                self.set_nz(self.y);
            }
            0x9D => {
                // MOV X, SP (2 cycles)
                let _ = Self::bus_read(bus, self.pc, &mut cyc);
                self.x = self.sp;
                self.set_nz(self.x);
            }
            0xAD => {
                // CMP Y, #imm (2 cycles)
                let imm = self.fetch_u8(bus, &mut cyc);
                self.alu_cmp(self.y, imm);
            }
            0xBD => {
                // MOV SP, X (2 cycles; does NOT modify flags)
                let _ = Self::bus_read(bus, self.pc, &mut cyc);
                self.sp = self.x;
            }
            0xCD => {
                // MOV X, #imm (2 cycles)
                self.x = self.fetch_u8(bus, &mut cyc);
                self.set_nz(self.x);
            }
            0xDD => {
                // MOV A, Y (2 cycles)
                let _ = Self::bus_read(bus, self.pc, &mut cyc);
                self.a = self.y;
                self.set_nz(self.a);
            }
            0xED => {
                // NOTC (3 cycles)
                let _ = Self::bus_read(bus, self.pc, &mut cyc);
                Self::bus_idle(bus, &mut cyc);
                self.psw ^= flags::C;
            }
            0xFD => {
                // MOV Y, A (2 cycles)
                let _ = Self::bus_read(bus, self.pc, &mut cyc);
                self.y = self.a;
                self.set_nz(self.y);
            }

            // ---- Column E: TSET1, TCLR1, CMP X/Y, CBNE, DBNZ, POP, DIV, DAS ----
            0x0E => {
                // TSET1 !abs (6 cycles; N/Z from A - [abs])
                let addr = self.fetch_u16(bus, &mut cyc);
                let val = Self::bus_read(bus, addr, &mut cyc);
                let _ = Self::bus_read(bus, addr, &mut cyc);
                self.set_nz(self.a.wrapping_sub(val));
                Self::bus_write(bus, addr, val | self.a, &mut cyc);
            }
            0x1E => {
                // CMP X, !abs (4 cycles)
                let addr = self.fetch_u16(bus, &mut cyc);
                let val = Self::bus_read(bus, addr, &mut cyc);
                self.alu_cmp(self.x, val);
            }
            0x2E => {
                // CBNE dp, rel (5/7 cycles)
                let dp = self.fetch_u8(bus, &mut cyc);
                let val = Self::bus_read(bus, self.dp_addr(dp), &mut cyc);
                Self::bus_idle(bus, &mut cyc);
                self.branch_if(bus, self.a != val, &mut cyc);
            }
            0x3E => {
                // CMP X, dp (3 cycles)
                let dp = self.fetch_u8(bus, &mut cyc);
                let val = Self::bus_read(bus, self.dp_addr(dp), &mut cyc);
                self.alu_cmp(self.x, val);
            }
            0x4E => {
                // TCLR1 !abs (6 cycles; N/Z from A - [abs])
                let addr = self.fetch_u16(bus, &mut cyc);
                let val = Self::bus_read(bus, addr, &mut cyc);
                let _ = Self::bus_read(bus, addr, &mut cyc);
                self.set_nz(self.a.wrapping_sub(val));
                Self::bus_write(bus, addr, val & !self.a, &mut cyc);
            }
            0x5E => {
                // CMP Y, !abs (4 cycles)
                let addr = self.fetch_u16(bus, &mut cyc);
                let val = Self::bus_read(bus, addr, &mut cyc);
                self.alu_cmp(self.y, val);
            }
            0x6E => {
                // DBNZ dp, rel (5/7 cycles; no flags modified)
                let dp = self.fetch_u8(bus, &mut cyc);
                let addr = self.dp_addr(dp);
                let val = Self::bus_read(bus, addr, &mut cyc).wrapping_sub(1);
                Self::bus_write(bus, addr, val, &mut cyc);
                self.branch_if(bus, val != 0, &mut cyc);
            }
            0x7E => {
                // CMP Y, dp (3 cycles)
                let dp = self.fetch_u8(bus, &mut cyc);
                let val = Self::bus_read(bus, self.dp_addr(dp), &mut cyc);
                self.alu_cmp(self.y, val);
            }
            0x8E => {
                // POP PSW (4 cycles)
                let _ = Self::bus_read(bus, self.pc, &mut cyc);
                Self::bus_idle(bus, &mut cyc);
                self.psw = self.pop(bus, &mut cyc);
            }
            0x9E => {
                // DIV YA, X (12 cycles; exact 9-step hardware restoring shift-subtract algorithm)
                let _ = Self::bus_read(bus, self.pc, &mut cyc);
                for _ in 0..10 {
                    Self::bus_idle(bus, &mut cyc);
                }
                let h = (self.y & 0x0F) >= (self.x & 0x0F);
                let v = self.y >= self.x;
                let mut yva = u32::from(self.ya());
                let x_shifted = u32::from(self.x) << 9;
                for _ in 0..9 {
                    yva <<= 1;
                    if (yva & 0x20000) != 0 {
                        yva = (yva & 0x1FFFF) | 1;
                    }
                    if yva >= x_shifted {
                        yva ^= 1;
                    }
                    if (yva & 1) != 0 {
                        yva = yva.wrapping_sub(x_shifted) & 0x1FFFF;
                    }
                }
                self.y = (yva >> 9) as u8;
                self.a = (yva & 0xFF) as u8;
                self.set_flag(flags::H, h);
                self.set_flag(flags::V, v);
                self.set_nz(self.a);
            }
            0xAE => {
                // POP A (4 cycles; no flags modified)
                let _ = Self::bus_read(bus, self.pc, &mut cyc);
                Self::bus_idle(bus, &mut cyc);
                self.a = self.pop(bus, &mut cyc);
            }
            0xBE => {
                // DAS A (3 cycles)
                let _ = Self::bus_read(bus, self.pc, &mut cyc);
                Self::bus_idle(bus, &mut cyc);
                if !self.get_flag(flags::C) || self.a > 0x99 {
                    self.a = self.a.wrapping_sub(0x60);
                    self.set_flag(flags::C, false);
                }
                if !self.get_flag(flags::H) || (self.a & 0x0F) > 0x09 {
                    self.a = self.a.wrapping_sub(0x06);
                }
                self.set_nz(self.a);
            }
            0xCE => {
                // POP X (4 cycles; no flags modified)
                let _ = Self::bus_read(bus, self.pc, &mut cyc);
                Self::bus_idle(bus, &mut cyc);
                self.x = self.pop(bus, &mut cyc);
            }
            0xDE => {
                // CBNE dp+X, rel (6/8 cycles)
                let dp = self.fetch_u8(bus, &mut cyc);
                Self::bus_idle(bus, &mut cyc);
                let val = Self::bus_read(bus, self.dp_addr(dp.wrapping_add(self.x)), &mut cyc);
                Self::bus_idle(bus, &mut cyc);
                self.branch_if(bus, self.a != val, &mut cyc);
            }
            0xEE => {
                // POP Y (4 cycles; no flags modified)
                let _ = Self::bus_read(bus, self.pc, &mut cyc);
                Self::bus_idle(bus, &mut cyc);
                self.y = self.pop(bus, &mut cyc);
            }
            0xFE => {
                // DBNZ Y, rel (4/6 cycles; no flags modified)
                let _ = Self::bus_read(bus, self.pc, &mut cyc);
                Self::bus_idle(bus, &mut cyc);
                self.y = self.y.wrapping_sub(1);
                self.branch_if(bus, self.y != 0, &mut cyc);
            }

            // ---- Column F: BRK, JMP, BRA, CALL, PCALL, RET/RETI, MOV, XCN, MUL, DAA, SLEEP/STOP ----
            0x0F => {
                // BRK (8 cycles; pushes old PSW, then sets B=1, I=0, loads [$FFDE])
                let _ = Self::bus_read(bus, self.pc, &mut cyc);
                let ret = self.pc;
                self.push(bus, (ret >> 8) as u8, &mut cyc);
                self.push(bus, ret as u8, &mut cyc);
                self.push(bus, self.psw, &mut cyc);
                Self::bus_idle(bus, &mut cyc);
                let lo = Self::bus_read(bus, vectors::BRK, &mut cyc);
                let hi = Self::bus_read(bus, vectors::BRK.wrapping_add(1), &mut cyc);
                self.pc = u16::from_le_bytes([lo, hi]);
                self.set_flag(flags::B, true);
                self.set_flag(flags::I, false);
            }
            0x1F => {
                // JMP [!abs+X] (6 cycles)
                let base = self.fetch_u16(bus, &mut cyc);
                Self::bus_idle(bus, &mut cyc);
                let ptr = base.wrapping_add(u16::from(self.x));
                let lo = Self::bus_read(bus, ptr, &mut cyc);
                let hi = Self::bus_read(bus, ptr.wrapping_add(1), &mut cyc);
                self.pc = u16::from_le_bytes([lo, hi]);
            }
            0x2F => {
                // BRA rel (4 cycles)
                self.branch_if(bus, true, &mut cyc);
            }
            0x3F => {
                // CALL !abs (8 cycles)
                let target = self.fetch_u16(bus, &mut cyc);
                Self::bus_idle(bus, &mut cyc);
                let ret = self.pc;
                self.push(bus, (ret >> 8) as u8, &mut cyc);
                self.push(bus, ret as u8, &mut cyc);
                Self::bus_idle(bus, &mut cyc);
                Self::bus_idle(bus, &mut cyc);
                self.pc = target;
            }
            0x4F => {
                // PCALL up (6 cycles)
                let up = self.fetch_u8(bus, &mut cyc);
                Self::bus_idle(bus, &mut cyc);
                let ret = self.pc;
                self.push(bus, (ret >> 8) as u8, &mut cyc);
                self.push(bus, ret as u8, &mut cyc);
                Self::bus_idle(bus, &mut cyc);
                self.pc = 0xFF00 | u16::from(up);
            }
            0x5F => {
                // JMP !abs (3 cycles)
                self.pc = self.fetch_u16(bus, &mut cyc);
            }
            0x6F => {
                // RET (5 cycles)
                let _ = Self::bus_read(bus, self.pc, &mut cyc);
                Self::bus_idle(bus, &mut cyc);
                let lo = self.pop(bus, &mut cyc);
                let hi = self.pop(bus, &mut cyc);
                self.pc = u16::from_le_bytes([lo, hi]);
            }
            0x7F => {
                // RETI (6 cycles)
                let _ = Self::bus_read(bus, self.pc, &mut cyc);
                Self::bus_idle(bus, &mut cyc);
                self.psw = self.pop(bus, &mut cyc);
                let lo = self.pop(bus, &mut cyc);
                let hi = self.pop(bus, &mut cyc);
                self.pc = u16::from_le_bytes([lo, hi]);
            }
            0x8F => {
                // MOV dp, #imm (5 cycles, dummy read)
                let imm = self.fetch_u8(bus, &mut cyc);
                let dp = self.fetch_u8(bus, &mut cyc);
                let addr = self.dp_addr(dp);
                let _ = Self::bus_read(bus, addr, &mut cyc);
                Self::bus_write(bus, addr, imm, &mut cyc);
            }
            0x9F => {
                // XCN A (5 cycles)
                let _ = Self::bus_read(bus, self.pc, &mut cyc);
                Self::bus_idle(bus, &mut cyc);
                Self::bus_idle(bus, &mut cyc);
                Self::bus_idle(bus, &mut cyc);
                self.a = self.a.rotate_right(4);
                self.set_nz(self.a);
            }
            0xAF => {
                // MOV (X)+, A (4 cycles; NO dummy read of destination)
                let _ = Self::bus_read(bus, self.pc, &mut cyc);
                Self::bus_idle(bus, &mut cyc);
                Self::bus_write(bus, self.dp_addr(self.x), self.a, &mut cyc);
                self.x = self.x.wrapping_add(1);
            }
            0xBF => {
                // MOV A, (X)+ (4 cycles)
                let _ = Self::bus_read(bus, self.pc, &mut cyc);
                self.a = Self::bus_read(bus, self.dp_addr(self.x), &mut cyc);
                Self::bus_idle(bus, &mut cyc);
                self.x = self.x.wrapping_add(1);
                self.set_nz(self.a);
            }
            0xCF => {
                // MUL YA (9 cycles; N and Z set from Y ONLY!)
                let _ = Self::bus_read(bus, self.pc, &mut cyc);
                for _ in 0..7 {
                    Self::bus_idle(bus, &mut cyc);
                }
                let prod = u16::from(self.y) * u16::from(self.a);
                self.set_ya(prod);
                self.set_nz(self.y);
            }
            0xDF => {
                // DAA A (3 cycles)
                let _ = Self::bus_read(bus, self.pc, &mut cyc);
                Self::bus_idle(bus, &mut cyc);
                if self.get_flag(flags::C) || self.a > 0x99 {
                    self.a = self.a.wrapping_add(0x60);
                    self.set_flag(flags::C, true);
                }
                if self.get_flag(flags::H) || (self.a & 0x0F) > 0x09 {
                    self.a = self.a.wrapping_add(0x06);
                }
                self.set_nz(self.a);
            }
            0xEF => {
                // SLEEP (3 cycles)
                let _ = Self::bus_read(bus, self.pc, &mut cyc);
                Self::bus_idle(bus, &mut cyc);
                self.sleeping = true;
            }
            0xFF => {
                // STOP (3 cycles)
                let _ = Self::bus_read(bus, self.pc, &mut cyc);
                Self::bus_idle(bus, &mut cyc);
                self.stopped = true;
            }
        }

        self.cycles = self.cycles.wrapping_add(u64::from(cyc));
        cyc
    }
}
