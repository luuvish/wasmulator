// SPDX-License-Identifier: MIT
//! Motorola 68000 core state, prefetch pipeline, bus access, exceptions, interrupts,
//! and guest-only SaveState snapshots.

use core::marker::PhantomData;

use crate::decode::{Size, OPCODE_TABLE};
use crate::{fc, sr, vectors, BusM68k, M68kArch, Mc68000};

/// Details of an MC68000 Group 0 Address Error (odd word/long access).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct AddressError {
    /// Failing 32-bit address (bit 0 = 1).
    pub access_addr: u32,
    /// `true` for a read cycle, `false` for a write cycle.
    pub is_read: bool,
    /// `true` for Program Space fetch (`FC = 2/6`), `false` for Data Space (`FC = 1/5`).
    pub is_program: bool,
    /// `true` if encountered during exception processing (`I/N = 1`), else normal instruction (`I/N = 0`).
    pub not_instruction: bool,
    /// Saved Program Counter for the 14-byte Group 0 stack frame.
    pub saved_pc: u32,
}

/// Guest-only serializable snapshot of Motorola 68000 CPU state.
///
/// Contains pure architectural registers and pipeline/interrupt latches with zero
/// host pointers or non-deterministic fields.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct M68kSaveState {
    pub d: [u32; 8],
    pub a: [u32; 8],
    pub usp: u32,
    pub ssp: u32,
    pub pc: u32,
    pub sr: u16,
    pub ird: u16,
    pub irc: u16,
    pub stopped: bool,
    pub halted: bool,
    pub prev_irq_level: u8,
    pub nmi_pending: bool,
    pub total_cycles: u64,
}

/// Clean-room Motorola 68000 CPU core (extensible via [`M68kArch`] for Phase 12 MC68030+FPU).
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CpuM68k<A: M68kArch = Mc68000> {
    /// Data registers `D0..=D7`.
    pub d: [u32; 8],
    /// Address registers `A0..=A7` (`a[7]` holds the currently active stack pointer).
    pub a: [u32; 8],
    /// User Stack Pointer (`USP`, active when `SR.S == 0`).
    pub usp: u32,
    /// Supervisor Stack Pointer (`SSP`, active when `SR.S == 1`).
    pub ssp: u32,
    /// Program Counter pointing to the instruction currently in `ird`.
    pub pc: u32,
    /// Status Register (`T / S / IPM / XNZVC`).
    pub sr: u16,
    /// Instruction Register Decode (opcode word at `pc`).
    pub ird: u16,
    /// Instruction Register Capture (prefetched word at `pc + 2`).
    pub irc: u16,
    /// True after `STOP #imm` until an enabled interrupt, trace, or reset.
    pub stopped: bool,
    /// True after a double Group 0 fault (odd SSP during exception stacking); cleared only on reset.
    pub halted: bool,
    /// Previous sampled external IRQ level for edge-triggered Level 7 NMI detection.
    pub(crate) prev_irq_level: u8,
    /// Latched rising-edge Level 7 NMI request.
    pub(crate) nmi_pending: bool,
    /// Total elapsed 68000 clock cycles.
    pub total_cycles: u64,
    #[cfg_attr(feature = "serde", serde(skip))]
    _arch: PhantomData<A>,
}

impl Default for CpuM68k<Mc68000> {
    fn default() -> Self {
        Self::new()
    }
}

impl CpuM68k<Mc68000> {
    /// Construct a Motorola 68000 CPU in deterministic power-on state
    /// (Supervisor mode, `IPM = 7`, `SR = 0x2700`). Call [`CpuM68k::reset`] to fetch
    /// initial `SSP`/`PC` vectors and prime the 2-word prefetch queue.
    pub const fn new() -> Self {
        Self::new_with_arch()
    }
}

impl<A: M68kArch> CpuM68k<A> {
    /// Construct a CPU core parameterized by architecture profile `A`.
    pub const fn new_with_arch() -> Self {
        Self {
            d: [0; 8],
            a: [0; 8],
            usp: 0,
            ssp: 0,
            pc: 0,
            sr: sr::S | sr::IPM_MASK,
            ird: 0,
            irc: 0,
            stopped: false,
            halted: false,
            prev_irq_level: 0,
            nmi_pending: false,
            total_cycles: 0,
            _arch: PhantomData,
        }
    }

    /// Execute the hardware `RESET` exception:
    /// enters Supervisor mode (`SR = 0x2700`), clears `stopped`/`halted`/NMI latches,
    /// loads initial `SSP` from `0x000000` and initial `PC` from `0x000004`, and primes
    /// the 2-word instruction prefetch queue (`ird`, `irc`).
    pub fn reset<B: BusM68k>(&mut self, bus: &mut B) {
        self.sr = (sr::S | sr::IPM_MASK) & A::SR_MASK;
        self.stopped = false;
        self.halted = false;
        self.prev_irq_level = 0;
        self.nmi_pending = false;

        let ssp_hi = bus.read16(0x0000_0000);
        let ssp_lo = bus.read16(0x0000_0002);
        let pc_hi = bus.read16(0x0000_0004);
        let pc_lo = bus.read16(0x0000_0006);

        let initial_ssp = (u32::from(ssp_hi) << 16) | u32::from(ssp_lo);
        let initial_pc = (u32::from(pc_hi) << 16) | u32::from(pc_lo);

        self.ssp = initial_ssp;
        self.a[7] = initial_ssp;
        self.pc = initial_pc;

        if self.refill_prefetch(bus, true).is_err() {
            // Odd initial reset PC triggers double-fault halt on MC68000.
            self.halted = true;
        }
    }

    /// Capture a guest-only [`M68kSaveState`] snapshot with synced `USP`/`SSP`.
    pub fn save_state(&self) -> M68kSaveState {
        M68kSaveState {
            d: self.d,
            a: self.a,
            usp: self.usp(),
            ssp: self.ssp(),
            pc: self.pc,
            sr: self.sr,
            ird: self.ird,
            irc: self.irc,
            stopped: self.stopped,
            halted: self.halted,
            prev_irq_level: self.prev_irq_level,
            nmi_pending: self.nmi_pending,
            total_cycles: self.total_cycles,
        }
    }

    /// Restore CPU state from a guest-only [`M68kSaveState`] snapshot.
    pub fn load_state(&mut self, state: &M68kSaveState) {
        self.d = state.d;
        self.a = state.a;
        self.usp = state.usp;
        self.ssp = state.ssp;
        self.pc = state.pc;
        self.sr = state.sr & A::SR_MASK;
        if self.in_supervisor() {
            self.a[7] = self.ssp;
        } else {
            self.a[7] = self.usp;
        }
        self.ird = state.ird;
        self.irc = state.irc;
        self.stopped = state.stopped;
        self.halted = state.halted;
        self.prev_irq_level = state.prev_irq_level;
        self.nmi_pending = state.nmi_pending;
        self.total_cycles = state.total_cycles;
    }

    // ---- Register & Status helpers ----

    /// True if the CPU is currently in Supervisor mode (`SR.S == 1`).
    #[inline]
    pub const fn in_supervisor(&self) -> bool {
        (self.sr & sr::S) != 0
    }

    /// Current Interrupt Priority Mask (`0..=7`).
    #[inline]
    pub const fn ipm(&self) -> u8 {
        ((self.sr & sr::IPM_MASK) >> sr::IPM_SHIFT) as u8
    }

    /// Read the true User Stack Pointer (`A7` when in User mode, saved `usp` in Supervisor mode).
    #[inline]
    pub const fn usp(&self) -> u32 {
        if self.in_supervisor() {
            self.usp
        } else {
            self.a[7]
        }
    }

    /// Write the User Stack Pointer (also updates `A7` if currently in User mode).
    #[inline]
    pub fn set_usp(&mut self, val: u32) {
        self.usp = val;
        if !self.in_supervisor() {
            self.a[7] = val;
        }
    }

    /// Read the true Supervisor Stack Pointer (`A7` when in Supervisor mode, saved `ssp` in User mode).
    #[inline]
    pub const fn ssp(&self) -> u32 {
        if self.in_supervisor() {
            self.a[7]
        } else {
            self.ssp
        }
    }

    /// Write the Supervisor Stack Pointer (also updates `A7` if currently in Supervisor mode).
    #[inline]
    pub fn set_ssp(&mut self, val: u32) {
        self.ssp = val;
        if self.in_supervisor() {
            self.a[7] = val;
        }
    }

    /// Update `SR`, automatically swapping `A7` between `USP` and `SSP` on `S` transitions.
    #[inline]
    pub fn set_sr(&mut self, new_sr: u16) {
        let masked = new_sr & A::SR_MASK;
        let old_sup = self.in_supervisor();
        let new_sup = (masked & sr::S) != 0;
        if old_sup != new_sup {
            if old_sup {
                self.ssp = self.a[7];
                self.a[7] = self.usp;
            } else {
                self.usp = self.a[7];
                self.a[7] = self.ssp;
            }
        }
        self.sr = masked;
    }

    /// Update only the Condition Code Register (`XNZVC`, lower 5 bits of `SR`).
    #[inline]
    pub fn set_ccr(&mut self, ccr: u16) {
        self.sr = (self.sr & !sr::CCR_MASK) | (ccr & sr::CCR_MASK);
    }

    /// Synchronize shadow `usp`/`ssp` fields with the active `a[7]`.
    #[inline]
    pub fn sync_stack_pointers(&mut self) {
        if self.in_supervisor() {
            self.ssp = self.a[7];
        } else {
            self.usp = self.a[7];
        }
    }

    /// Write the low 8/16/32 bits of data register `d[reg]`, preserving upper bytes.
    #[inline]
    pub(crate) fn write_d(&mut self, reg: usize, size: Size, val: u32) {
        let mask = size.mask();
        self.d[reg] = (self.d[reg] & !mask) | (val & mask);
    }

    /// Set `PC` and immediately refill the 2-word prefetch queue (`ird`, `irc`) from `bus`.
    /// Useful for test harnesses and debuggers setting `PC` directly.
    pub fn set_pc_and_prefetch<B: BusM68k>(
        &mut self,
        bus: &mut B,
        pc: u32,
    ) -> Result<(), AddressError> {
        self.pc = pc;
        self.refill_prefetch(bus, false)
    }

    // ---- Low-level bus & prefetch helpers ----

    #[inline]
    pub(crate) fn read_data8<B: BusM68k>(&self, bus: &mut B, addr: u32) -> u8 {
        bus.read8(addr & A::ADDR_MASK)
    }

    #[inline]
    pub(crate) fn write_data8<B: BusM68k>(&self, bus: &mut B, addr: u32, val: u8) {
        bus.write8(addr & A::ADDR_MASK, val);
    }

    #[inline]
    pub(crate) fn read_data16<B: BusM68k>(
        &self,
        bus: &mut B,
        addr: u32,
    ) -> Result<u16, AddressError> {
        if A::STRICT_DATA_ALIGNMENT && (addr & 1) != 0 {
            return Err(AddressError {
                access_addr: addr,
                is_read: true,
                is_program: false,
                not_instruction: false,
                saved_pc: self.pc.wrapping_add(2),
            });
        }
        Ok(bus.read16(addr & A::ADDR_MASK))
    }

    #[inline]
    pub(crate) fn write_data16<B: BusM68k>(
        &self,
        bus: &mut B,
        addr: u32,
        val: u16,
    ) -> Result<(), AddressError> {
        if A::STRICT_DATA_ALIGNMENT && (addr & 1) != 0 {
            return Err(AddressError {
                access_addr: addr,
                is_read: false,
                is_program: false,
                not_instruction: false,
                saved_pc: self.pc.wrapping_add(2),
            });
        }
        bus.write16(addr & A::ADDR_MASK, val);
        Ok(())
    }

    #[inline]
    pub(crate) fn read_data32<B: BusM68k>(
        &self,
        bus: &mut B,
        addr: u32,
    ) -> Result<u32, AddressError> {
        let hi = self.read_data16(bus, addr)?;
        let lo = self.read_data16(bus, addr.wrapping_add(2))?;
        Ok((u32::from(hi) << 16) | u32::from(lo))
    }

    #[inline]
    pub(crate) fn write_data32<B: BusM68k>(
        &self,
        bus: &mut B,
        addr: u32,
        val: u32,
    ) -> Result<(), AddressError> {
        self.write_data16(bus, addr, (val >> 16) as u16)?;
        self.write_data16(bus, addr.wrapping_add(2), val as u16)
    }

    /// Pre-decrement 32-bit write: MC68000 writes low word at `addr + 2` first, then high word at `addr`.
    #[inline]
    pub(crate) fn write_data32_predec<B: BusM68k>(
        &self,
        bus: &mut B,
        addr: u32,
        val: u32,
    ) -> Result<(), AddressError> {
        self.write_data16(bus, addr.wrapping_add(2), val as u16)?;
        self.write_data16(bus, addr, (val >> 16) as u16)
    }

    /// Read a 16-bit program word from `addr` (always requires even alignment on all 68k models).
    #[inline]
    pub(crate) fn read_prog16<B: BusM68k>(
        &self,
        bus: &mut B,
        addr: u32,
    ) -> Result<u16, AddressError> {
        if (addr & 1) != 0 {
            return Err(AddressError {
                access_addr: addr,
                is_read: true,
                is_program: true,
                not_instruction: false,
                saved_pc: addr,
            });
        }
        Ok(bus.read16(addr & A::ADDR_MASK))
    }

    /// Consume the next 16-bit extension word from `irc`, advance `pc` by 2, and prefetch `pc + 2`.
    #[inline]
    pub(crate) fn fetch_ext_word<B: BusM68k>(&mut self, bus: &mut B) -> Result<u16, AddressError> {
        let word = self.irc;
        self.pc = self.pc.wrapping_add(2);
        self.irc = self.read_prog16(bus, self.pc.wrapping_add(2))?;
        Ok(word)
    }

    /// Advance the 2-word prefetch queue at the end of a sequential instruction:
    /// `ird = irc`, `pc += 2`, `irc = mem[pc + 2]`.
    #[inline]
    pub(crate) fn advance_prefetch<B: BusM68k>(&mut self, bus: &mut B) -> Result<(), AddressError> {
        self.ird = self.irc;
        self.pc = self.pc.wrapping_add(2);
        self.irc = self.read_prog16(bus, self.pc.wrapping_add(2))?;
        Ok(())
    }

    /// Refill both prefetch words (`ird = mem[pc]`, `irc = mem[pc + 2]`) after a branch, jump,
    /// return, or exception vector load.
    #[inline]
    pub(crate) fn refill_prefetch<B: BusM68k>(
        &mut self,
        bus: &mut B,
        not_instruction: bool,
    ) -> Result<(), AddressError> {
        if (self.pc & 1) != 0 {
            return Err(AddressError {
                access_addr: self.pc,
                is_read: true,
                is_program: true,
                not_instruction,
                saved_pc: self.pc,
            });
        }
        self.ird = bus.read16(self.pc & A::ADDR_MASK);
        self.irc = bus.read16(self.pc.wrapping_add(2) & A::ADDR_MASK);
        Ok(())
    }

    /// Push a 32-bit longword onto the active stack (`A7`, low word first).
    #[inline]
    pub(crate) fn push32<B: BusM68k>(&mut self, bus: &mut B, val: u32) -> Result<(), AddressError> {
        let sp = self.a[7].wrapping_sub(4);
        self.a[7] = sp;
        self.write_data32_predec(bus, sp, val)
    }

    /// Pop a 16-bit word from the active stack (`A7`).
    #[inline]
    pub(crate) fn pop16<B: BusM68k>(&mut self, bus: &mut B) -> Result<u16, AddressError> {
        let sp = self.a[7];
        let val = self.read_data16(bus, sp)?;
        self.a[7] = sp.wrapping_add(2);
        Ok(val)
    }

    /// Pop a 32-bit longword from the active stack (`A7`).
    #[inline]
    pub(crate) fn pop32<B: BusM68k>(&mut self, bus: &mut B) -> Result<u32, AddressError> {
        let sp = self.a[7];
        let val = self.read_data32(bus, sp)?;
        self.a[7] = sp.wrapping_add(4);
        Ok(val)
    }

    // ---- Exception & Interrupt Processing ----

    /// Enter a standard 6-byte Group 1 / Group 2 exception frame (Trace, Interrupt, Illegal,
    /// Line-A, Line-F, Privilege Violation, TRAP, TRAPV, CHK, DIV0).
    pub(crate) fn take_exception<B: BusM68k>(
        &mut self,
        bus: &mut B,
        vector: u8,
        saved_pc: u32,
        new_ipm: Option<u8>,
        cycles: u32,
    ) -> u32 {
        let old_sr = self.sr;
        let mut next_sr = (old_sr | sr::S) & !sr::T;
        if let Some(level) = new_ipm {
            next_sr = (next_sr & !sr::IPM_MASK) | ((u16::from(level) & 7) << sr::IPM_SHIFT);
        }
        self.set_sr(next_sr);
        self.stopped = false;

        // Check odd SSP before stacking: odd SSP triggers Group 0 Address Error (or double fault).
        let sp = self.a[7];
        if (sp & 1) != 0 {
            let err = AddressError {
                access_addr: sp.wrapping_sub(2),
                is_read: false,
                is_program: false,
                not_instruction: true,
                saved_pc,
            };
            return self.take_group0_exception(bus, vectors::ADDRESS_ERROR, old_sr, err);
        }

        // Stack 6-byte frame: low PC at SSP-2, high PC at SSP-4, old SR at SSP-6.
        let sp_after_pc = sp.wrapping_sub(4);
        bus.write16(sp_after_pc.wrapping_add(2) & A::ADDR_MASK, saved_pc as u16);
        bus.write16(sp_after_pc & A::ADDR_MASK, (saved_pc >> 16) as u16);
        let sp_final = sp_after_pc.wrapping_sub(2);
        bus.write16(sp_final & A::ADDR_MASK, old_sr);
        self.a[7] = sp_final;
        self.ssp = sp_final;

        // Fetch 32-bit exception vector.
        let vec_addr = u32::from(vector) * 4;
        let hi = bus.read16(vec_addr & A::ADDR_MASK);
        let lo = bus.read16(vec_addr.wrapping_add(2) & A::ADDR_MASK);
        self.pc = (u32::from(hi) << 16) | u32::from(lo);

        if let Err(err) = self.refill_prefetch(bus, true) {
            return cycles + self.take_group0_exception(bus, vectors::ADDRESS_ERROR, self.sr, err);
        }
        cycles
    }

    /// Enter a 14-byte Group 0 exception stack frame (Address Error vector 3 / Bus Error vector 2).
    ///
    /// Stack layout (lowest address `SSP` to highest `SSP + 12`):
    /// - `SSP + 0` (word): SSW `(ird & 0xFFE0) | (rw << 4) | (in_bit << 3) | fc`
    /// - `SSP + 2` (long): `access_addr`
    /// - `SSP + 6` (word): `ird`
    /// - `SSP + 8` (word): `old_sr`
    /// - `SSP + 10` (long): `saved_pc`
    pub(crate) fn take_group0_exception<B: BusM68k>(
        &mut self,
        bus: &mut B,
        vector: u8,
        old_sr: u16,
        err: AddressError,
    ) -> u32 {
        let was_supervisor = (old_sr & sr::S) != 0;
        let func_code = match (was_supervisor, err.is_program) {
            (false, false) => fc::USER_DATA,
            (false, true) => fc::USER_PROGRAM,
            (true, false) => fc::SUPERVISOR_DATA,
            (true, true) => fc::SUPERVISOR_PROGRAM,
        };
        let rw_bit = if err.is_read { 0x0010u16 } else { 0 };
        let in_bit = if err.not_instruction { 0x0008u16 } else { 0 };
        let ssw = (self.ird & 0xFFE0) | rw_bit | in_bit | func_code;

        let next_sr = (old_sr | sr::S) & !sr::T;
        self.set_sr(next_sr);
        self.stopped = false;

        // Odd SSP during Group 0 stacking causes a double fault (processor halts until reset).
        let sp = self.a[7];
        if (sp & 1) != 0 {
            self.halted = true;
            return 50;
        }

        // Write 14-byte Group 0 frame onto SSP.
        let frame_base = sp.wrapping_sub(14);
        // SSP + 10..13: saved_pc (low word first, then high word)
        bus.write16(
            frame_base.wrapping_add(12) & A::ADDR_MASK,
            err.saved_pc as u16,
        );
        bus.write16(
            frame_base.wrapping_add(10) & A::ADDR_MASK,
            (err.saved_pc >> 16) as u16,
        );
        // SSP + 8..9: old_sr
        bus.write16(frame_base.wrapping_add(8) & A::ADDR_MASK, old_sr);
        // SSP + 6..7: ird
        bus.write16(frame_base.wrapping_add(6) & A::ADDR_MASK, self.ird);
        // SSP + 2..5: access_addr
        bus.write16(
            frame_base.wrapping_add(4) & A::ADDR_MASK,
            err.access_addr as u16,
        );
        bus.write16(
            frame_base.wrapping_add(2) & A::ADDR_MASK,
            (err.access_addr >> 16) as u16,
        );
        // SSP + 0..1: SSW (R/W, I/N, FC)
        bus.write16(frame_base & A::ADDR_MASK, ssw);

        self.a[7] = frame_base;
        self.ssp = frame_base;

        let vec_addr = u32::from(vector) * 4;
        let hi = bus.read16(vec_addr & A::ADDR_MASK);
        let lo = bus.read16(vec_addr.wrapping_add(2) & A::ADDR_MASK);
        self.pc = (u32::from(hi) << 16) | u32::from(lo);

        if self.refill_prefetch(bus, true).is_err() {
            // Double fault: Address Error vector itself is odd.
            self.halted = true;
        }
        50
    }

    /// Sample external interrupt pins (including rising-edge Level 7 NMI) and return
    /// the highest pending serviceable interrupt level (`1..=7`), if any.
    #[inline]
    fn poll_pending_irq<B: BusM68k>(&mut self, bus: &B) -> Option<u8> {
        let level = bus.irq_level().min(7);
        if level == 7 && self.prev_irq_level < 7 {
            self.nmi_pending = true;
        }
        self.prev_irq_level = level;

        if self.nmi_pending {
            self.nmi_pending = false;
            return Some(7);
        }
        if level > 0 && level < 7 && level > self.ipm() {
            return Some(level);
        }
        None
    }

    /// Execute one Motorola 68000 instruction (or service a pending interrupt/idle cycle)
    /// and return the exact elapsed clock cycles.
    pub fn step<B: BusM68k>(&mut self, bus: &mut B) -> u32 {
        if self.halted {
            self.total_cycles = self.total_cycles.wrapping_add(4);
            bus.on_cycles(4);
            return 4;
        }

        // Check pending interrupts (edge-triggered Level 7 NMI or unmasked Levels 1..=6).
        if let Some(level) = self.poll_pending_irq(bus) {
            let vector = bus
                .ack_irq(level)
                .unwrap_or(vectors::AUTOVECTOR_BASE + level);
            let cycles = self.take_exception(bus, vector, self.pc, Some(level), 44);
            self.total_cycles = self.total_cycles.wrapping_add(u64::from(cycles));
            bus.on_cycles(cycles);
            return cycles;
        }

        // If stopped (`STOP #imm`), idle 4 cycles until an interrupt or reset arrives.
        if self.stopped {
            self.total_cycles = self.total_cycles.wrapping_add(4);
            bus.on_cycles(4);
            return 4;
        }

        // Sample Trace bit BEFORE executing the instruction (MC68000 rule).
        let trace_before = (self.sr & sr::T) != 0;
        let op = self.ird;
        let kind = OPCODE_TABLE[usize::from(op)];

        let (mut cycles, took_exception) = match self.execute_op(bus, kind, op) {
            Ok(outcome) => outcome,
            Err(err) => {
                let c = self.take_group0_exception(bus, vectors::ADDRESS_ERROR, self.sr, err);
                (c, true)
            }
        };

        // Fire Trace exception if SR.T was set BEFORE a normally-completed instruction.
        if trace_before && !took_exception && !self.halted {
            cycles += self.take_exception(bus, vectors::TRACE, self.pc, None, 34);
        }

        self.sync_stack_pointers();
        self.total_cycles = self.total_cycles.wrapping_add(u64::from(cycles));
        bus.on_cycles(cycles);
        cycles
    }

    /// Execute instructions until at least `target_cycles` have elapsed or `bus.should_yield()`
    /// returns `true`. Returns the actual number of clock cycles executed.
    pub fn run_cycles<B: BusM68k>(&mut self, bus: &mut B, target_cycles: u32) -> u32 {
        let mut elapsed = 0u32;
        while elapsed < target_cycles {
            if bus.should_yield() {
                break;
            }
            elapsed = elapsed.wrapping_add(self.step(bus));
        }
        elapsed
    }
}
