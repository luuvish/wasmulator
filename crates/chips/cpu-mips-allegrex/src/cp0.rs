// SPDX-License-Identifier: MIT
//! MIPS32 R2 / Allegrex CP0 System Control Coprocessor.
//!
//! Models architectural CP0 registers (`Status`, `Cause`, `EPC`, `ErrorEPC`,
//! `Count`, `Compare`, `PRId`, `EBase`, `BadVAddr`, `Config`, `Config1`,
//! `TagLo`, `TagHi`, plus Allegrex interrupt control `IC` for `MFIC`/`MTIC`),
//! exception vector resolution, and `Count`/`Compare` timer interrupts.

/// CP0 `Status` register (`$12`, sel `0`) bit masks.
pub mod status {
    /// Global interrupt enable (bit 0).
    pub const IE: u32 = 1 << 0;
    /// Exception level (bit 1).
    pub const EXL: u32 = 1 << 1;
    /// Error level (bit 2).
    pub const ERL: u32 = 1 << 2;
    /// Interrupt mask bits `IM[7:0]` (bits 15..=8).
    pub const IM_MASK: u32 = 0x0000_FF00;
    /// Hardware interrupt 0 (`IP2`, bit 10).
    pub const IM2: u32 = 1 << 10;
    /// Timer interrupt (`IP7`, bit 15).
    pub const IM7: u32 = 1 << 15;
    /// Bootstrap exception vectors (`BEV`, bit 22).
    pub const BEV: u32 = 1 << 22;
    /// Coprocessor 0 usable (`CU0`, bit 28).
    pub const CU0: u32 = 1 << 28;
    /// Coprocessor 1 (FPU) usable (`CU1`, bit 29).
    pub const CU1: u32 = 1 << 29;
    /// Coprocessor 2 (VFPU) usable (`CU2`, bit 30).
    pub const CU2: u32 = 1 << 30;
}

/// CP0 `Cause` register (`$13`, sel `0`) bit masks.
pub mod cause {
    /// Exception code field (`ExcCode[4:0]`, bits 6..=2).
    pub const EXC_CODE_MASK: u32 = 0x0000_007C;
    /// Pending interrupt bits `IP[7:0]` (bits 15..=8).
    pub const IP_MASK: u32 = 0x0000_FF00;
    /// Software interrupt bits `IP[1:0]` (bits 9..=8, writable via `MTC0`).
    pub const IP_SW_MASK: u32 = 0x0000_0300;
    /// External hardware interrupt (`IP2`, bit 10).
    pub const IP2: u32 = 1 << 10;
    /// Timer interrupt pending (`IP7`, bit 15).
    pub const IP7: u32 = 1 << 15;
    /// Dedicated interrupt vector (`IV`, bit 23).
    pub const IV: u32 = 1 << 23;
    /// Branch delay slot indicator (`BD`, bit 31).
    pub const BD: u32 = 1 << 31;
    /// Writable bits via `MTC0`: `IV` + `IP[1:0]`.
    pub const WRITE_MASK: u32 = IV | IP_SW_MASK;
}

/// MIPS32 architectural exception codes (`Cause.ExcCode[4:0]`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum ExceptionCode {
    /// External or timer interrupt (`0`).
    Interrupt = 0,
    /// Address error on load or instruction fetch (`4`).
    AddressErrorLoad = 4,
    /// Address error on store (`5`).
    AddressErrorStore = 5,
    /// `SYSCALL` instruction (`8`).
    Syscall = 8,
    /// `BREAK` instruction (`9`).
    Breakpoint = 9,
    /// Reserved / illegal instruction (`10`).
    ReservedInstruction = 10,
    /// Coprocessor unusable (`11`).
    CoprocessorUnusable = 11,
    /// Signed arithmetic overflow (`ADD`/`ADDI`/`SUB`, `12`).
    Overflow = 12,
    /// Conditional trap (`TEQ`/`TNE`/etc., `13`).
    Trap = 13,
    /// Floating-point exception (`15`).
    FloatingPoint = 15,
}

/// CP0 register indices (for `MFC0`/`MTC0` `rd`).
pub mod reg {
    pub const BAD_VADDR: u8 = 8;
    pub const COUNT: u8 = 9;
    pub const COMPARE: u8 = 11;
    pub const STATUS: u8 = 12;
    pub const CAUSE: u8 = 13;
    pub const EPC: u8 = 14;
    pub const PRID: u8 = 15;
    pub const CONFIG: u8 = 16;
    pub const TAG_LO: u8 = 28;
    pub const TAG_HI: u8 = 29;
    pub const ERROR_EPC: u8 = 30;
}

/// Pure guest-only CP0 coprocessor architectural state.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Cp0State {
    /// General CP0 register storage (`sel == 0` backing for indices `0..32`).
    pub regs: [u32; 32],
    /// `EBase` (`$15`, sel `1`): exception vector base (`0x8000_0000` default).
    pub ebase: u32,
    /// `Config1` (`$16`, sel `1`): indicates FPU + COP2 capabilities.
    pub config1: u32,
    /// Allegrex interrupt control register (`MFIC` / `MTIC`).
    pub ic: u32,
    /// True once `Compare` has been written to arm timer interrupts.
    pub timer_armed: bool,
}

impl Default for Cp0State {
    fn default() -> Self {
        Self::new()
    }
}

impl Cp0State {
    /// Default reset `PRId` (`0x0001_0000` clean-room MIPS32/Allegrex identifier).
    pub const DEFAULT_PRID: u32 = 0x0001_0000;
    /// Default reset `EBase` (`0x8000_0000`, bit 31 = 1, bit 30 = 0).
    pub const DEFAULT_EBASE: u32 = 0x8000_0000;
    /// Default `Config` (`AR = 1` MIPS32 R2, little-endian, `M = 1` Config1 present).
    pub const DEFAULT_CONFIG: u32 = (1 << 31) | (1 << 10);
    /// Default `Config1` (`C2 = 1` VFPU present, `FP = 1` FPU present).
    pub const DEFAULT_CONFIG1: u32 = (1 << 6) | (1 << 0);
    /// Default `Status`: `CU0 | CU1 | CU2` enabled so user/HLE code can access FPU & VFPU.
    pub const DEFAULT_STATUS: u32 = status::CU0 | status::CU1 | status::CU2;

    /// Construct deterministic reset CP0 state.
    pub const fn new() -> Self {
        let mut regs = [0u32; 32];
        regs[reg::STATUS as usize] = Self::DEFAULT_STATUS;
        regs[reg::PRID as usize] = Self::DEFAULT_PRID;
        regs[reg::CONFIG as usize] = Self::DEFAULT_CONFIG;
        Self {
            regs,
            ebase: Self::DEFAULT_EBASE,
            config1: Self::DEFAULT_CONFIG1,
            ic: 1,
            timer_armed: false,
        }
    }

    /// Reset CP0 registers to initial deterministic state.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Read CP0 register `(rd, sel)` (`MFC0`).
    #[inline]
    pub const fn read(&self, rd: u8, sel: u8) -> u32 {
        let idx = (rd & 0x1F) as usize;
        match (rd & 0x1F, sel & 7) {
            (reg::PRID, 1) => self.ebase,
            (reg::CONFIG, 1) => self.config1,
            (_, 0) => self.regs[idx],
            _ => 0,
        }
    }

    /// Write CP0 register `(rd, sel)` (`MTC0`).
    #[inline]
    pub fn write(&mut self, rd: u8, sel: u8, val: u32) {
        let r = rd & 0x1F;
        let s = sel & 7;
        match (r, s) {
            (reg::PRID, 0) => {
                // PRId is read-only.
            }
            (reg::PRID, 1) => {
                // EBase: bits 29..12 writable; bit 31 = 1, bit 30 = 0.
                self.ebase = (val & 0x3FFF_F000) | 0x8000_0000;
            }
            (reg::COMPARE, 0) => {
                self.regs[reg::COMPARE as usize] = val;
                // Writing Compare acknowledges/clears timer interrupt pending (IP7).
                self.regs[reg::CAUSE as usize] &= !cause::IP7;
                self.timer_armed = true;
            }
            (reg::CAUSE, 0) => {
                let cur = self.regs[reg::CAUSE as usize];
                self.regs[reg::CAUSE as usize] =
                    (cur & !cause::WRITE_MASK) | (val & cause::WRITE_MASK);
            }
            (reg::CONFIG, 0) => {
                // Preserve read-only M and AR bits, allow K0 cacheability bits.
                let ro = self.regs[reg::CONFIG as usize] & !0x7;
                self.regs[reg::CONFIG as usize] = ro | (val & 0x7);
            }
            (reg::CONFIG, 1) => {
                // Config1 is read-only.
            }
            (_, 0) => {
                self.regs[r as usize] = val;
            }
            _ => {}
        }
    }

    #[inline(always)]
    pub const fn status(&self) -> u32 {
        self.regs[reg::STATUS as usize]
    }

    #[inline(always)]
    pub fn set_status(&mut self, val: u32) {
        self.regs[reg::STATUS as usize] = val;
    }

    #[inline(always)]
    pub const fn cause(&self) -> u32 {
        self.regs[reg::CAUSE as usize]
    }

    #[inline(always)]
    pub fn set_cause(&mut self, val: u32) {
        self.regs[reg::CAUSE as usize] = val;
    }

    #[inline(always)]
    pub const fn epc(&self) -> u32 {
        self.regs[reg::EPC as usize]
    }

    #[inline(always)]
    pub fn set_epc(&mut self, val: u32) {
        self.regs[reg::EPC as usize] = val;
    }

    #[inline(always)]
    pub const fn error_epc(&self) -> u32 {
        self.regs[reg::ERROR_EPC as usize]
    }

    #[inline(always)]
    pub fn set_error_epc(&mut self, val: u32) {
        self.regs[reg::ERROR_EPC as usize] = val;
    }

    #[inline(always)]
    pub const fn count(&self) -> u32 {
        self.regs[reg::COUNT as usize]
    }

    #[inline(always)]
    pub fn set_count(&mut self, val: u32) {
        self.regs[reg::COUNT as usize] = val;
    }

    #[inline(always)]
    pub const fn compare(&self) -> u32 {
        self.regs[reg::COMPARE as usize]
    }

    #[inline(always)]
    pub const fn bad_vaddr(&self) -> u32 {
        self.regs[reg::BAD_VADDR as usize]
    }

    #[inline(always)]
    pub fn set_bad_vaddr(&mut self, val: u32) {
        self.regs[reg::BAD_VADDR as usize] = val;
    }

    #[inline(always)]
    pub const fn prid(&self) -> u32 {
        self.regs[reg::PRID as usize]
    }

    #[inline(always)]
    pub const fn ebase(&self) -> u32 {
        self.ebase
    }

    /// Advance `Count` by `cycles`, setting `Cause.IP7` if `Compare` is crossed.
    #[inline(always)]
    pub fn tick(&mut self, cycles: u32) {
        if cycles == 0 {
            return;
        }
        let prev = self.regs[reg::COUNT as usize];
        let next = prev.wrapping_add(cycles);
        self.regs[reg::COUNT as usize] = next;
        if self.timer_armed {
            let cmp = self.regs[reg::COMPARE as usize];
            let dist = cmp.wrapping_sub(prev.wrapping_add(1));
            if dist < cycles {
                self.regs[reg::CAUSE as usize] |= cause::IP7;
            }
        }
    }

    /// Cycles remaining until `Count` reaches `Compare` if timer IRQ is armed and enabled.
    #[inline(always)]
    pub const fn cycles_until_timer_irq(&self) -> Option<u32> {
        let st = self.status();
        let irq_enabled = (st & status::IE) != 0
            && (st & (status::EXL | status::ERL)) == 0
            && (st & status::IM7) != 0
            && (self.ic & 1) != 0;
        if !self.timer_armed || !irq_enabled || (self.cause() & cause::IP7) != 0 {
            return None;
        }
        let cmp = self.compare();
        let cnt = self.count();
        let dist = cmp.wrapping_sub(cnt);
        if dist == 0 {
            Some(u32::MAX)
        } else {
            Some(dist)
        }
    }

    /// Check whether an unmasked interrupt (external `ext_irq`, timer `IP7`, or
    /// software `IP[1:0]`) should be taken right now.
    #[inline(always)]
    pub fn interrupt_pending(&mut self, ext_irq: bool) -> bool {
        if ext_irq {
            self.regs[reg::CAUSE as usize] |= cause::IP2;
        } else {
            self.regs[reg::CAUSE as usize] &= !cause::IP2;
        }

        let st = self.status();
        if (st & status::IE) == 0 || (st & (status::EXL | status::ERL)) != 0 || (self.ic & 1) == 0 {
            return false;
        }
        let pending = self.cause() & st & cause::IP_MASK;
        pending != 0
    }

    /// Compute the architectural exception vector target for `code`.
    #[inline]
    pub const fn exception_vector(&self, code: ExceptionCode) -> u32 {
        let bev = (self.status() & status::BEV) != 0;
        let iv = (self.cause() & cause::IV) != 0;
        let is_int = matches!(code, ExceptionCode::Interrupt);
        if bev {
            if is_int && iv {
                0xBFC0_0400
            } else {
                0xBFC0_0380
            }
        } else {
            let base = self.ebase & 0xFFFF_F000;
            if is_int && iv {
                base.wrapping_add(0x0200)
            } else {
                base.wrapping_add(0x0180)
            }
        }
    }

    /// Record exception entry into CP0 registers (`EPC`, `Cause`, `Status.EXL`)
    /// and return the exception vector PC.
    #[inline]
    pub fn enter_exception(
        &mut self,
        code: ExceptionCode,
        insn_pc: u32,
        in_delay_slot: bool,
    ) -> u32 {
        let st = self.status();
        if (st & status::EXL) == 0 {
            if in_delay_slot {
                self.regs[reg::EPC as usize] = insn_pc.wrapping_sub(4);
                self.regs[reg::CAUSE as usize] |= cause::BD;
            } else {
                self.regs[reg::EPC as usize] = insn_pc;
                self.regs[reg::CAUSE as usize] &= !cause::BD;
            }
        }
        let c = self.regs[reg::CAUSE as usize] & !cause::EXC_CODE_MASK;
        self.regs[reg::CAUSE as usize] = c | ((u32::from(code as u8) & 0x1F) << 2);
        self.regs[reg::STATUS as usize] = st | status::EXL;
        self.exception_vector(code)
    }

    /// Execute `ERET` and return the target PC.
    #[inline]
    pub fn eret(&mut self) -> u32 {
        let st = self.status();
        if (st & status::ERL) != 0 {
            self.regs[reg::STATUS as usize] = st & !status::ERL;
            self.regs[reg::ERROR_EPC as usize]
        } else {
            self.regs[reg::STATUS as usize] = st & !status::EXL;
            self.regs[reg::EPC as usize]
        }
    }
}
