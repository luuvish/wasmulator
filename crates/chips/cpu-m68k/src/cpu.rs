// SPDX-License-Identifier: MIT
//! Motorola 68000 / MC68030 core state, prefetch pipeline, PMMU-translated bus access,
//! exceptions (MC68000 6B/14B frames and MC68030 Format 0/1/2/9/A/B frames), interrupts,
//! `CpuM68kCore` runtime model wrapper, and guest-only SaveState snapshots.

use core::marker::PhantomData;

use crate::decode::{Size, OPCODE_TABLE, OPCODE_TABLE_68030};
use crate::fpu::{FpuSaveState, FpuState};
use crate::mmu::{PmmuSaveState, PmmuState};
use crate::{cacr, fc, sr, vectors, BusM68k, M68kArch, M68kModel, Mc68000, Mc68020, Mc68030};

/// Details of an MC68000 / MC68030 Address Error (odd PC fetch, or odd word/long data access on MC68000).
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
    /// Saved Program Counter for the exception stack frame.
    pub saved_pc: u32,
}

/// Details of an MC68030 Bus Error / PMMU translation fault (Vector 2, Format `$A` frame).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct BusError {
    /// Faulting 32-bit logical address.
    pub access_addr: u32,
    /// 3-bit Function Code (`FC2..FC0`) of the faulting access.
    pub fc: u8,
    /// `true` for a read cycle, `false` for a write cycle.
    pub is_read: bool,
    /// `true` for an instruction fetch, `false` for a data cycle.
    pub is_program: bool,
    /// Saved Program Counter for the Format `$A` stack frame.
    pub saved_pc: u32,
    /// PMMU status bits identifying the fault cause (`L`, `S`, `W`, `I`, levels).
    pub mmusr_flags: u16,
}

/// Internal unified fault returned by memory/EA/instruction execution helpers.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum CpuFault {
    Address { err: AddressError, pre_cycles: u32 },
    Bus(BusError),
}

impl CpuFault {
    /// Override the MC68000 Group 0 stacked `saved_pc` and elapsed pre-fault cycles.
    #[inline]
    pub(crate) fn with_addr_ctx(self, saved_pc: u32, pre_cycles: u32) -> Self {
        match self {
            Self::Address { mut err, .. } => {
                err.saved_pc = saved_pc;
                Self::Address { err, pre_cycles }
            }
            other => other,
        }
    }

    /// Tag an Address Error with Program Space vs Data Space (for PC-relative data reads).
    #[inline]
    pub(crate) fn with_is_program(self, is_program: bool) -> Self {
        match self {
            Self::Address {
                mut err,
                pre_cycles,
            } => {
                err.is_program = is_program;
                Self::Address { err, pre_cycles }
            }
            other => other,
        }
    }
}

impl From<AddressError> for CpuFault {
    #[inline]
    fn from(err: AddressError) -> Self {
        Self::Address { err, pre_cycles: 4 }
    }
}

impl From<BusError> for CpuFault {
    #[inline]
    fn from(err: BusError) -> Self {
        Self::Bus(err)
    }
}

/// Guest-only serializable snapshot of MC68030 control registers, cache telemetry, PMMU, and FPU.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct M68030SaveState {
    pub vbr: u32,
    pub sfc: u8,
    pub dfc: u8,
    pub cacr: u32,
    pub caar: u32,
    pub msp: u32,
    pub cache_epoch: u64,
    pub icache_flushes: u64,
    pub dcache_flushes: u64,
    pub fpu_enabled: bool,
    pub mmu: PmmuSaveState,
    pub fpu: FpuSaveState,
}

/// Guest-only serializable snapshot of Motorola 68000 / MC68030 CPU state.
///
/// Contains pure architectural registers and pipeline/interrupt latches with zero
/// host pointers or non-deterministic fields. Preserves 100% MC68000 compatibility
/// (`m68030` is `None` for MC68000 and defaults to `None` when deserializing legacy JSON).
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
    #[cfg_attr(feature = "serde", serde(default))]
    pub m68030: Option<M68030SaveState>,
}

/// Clean-room Motorola 68000 / MC68030 CPU core (static-dispatch via [`M68kArch`]).
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CpuM68k<A: M68kArch = Mc68000> {
    /// Data registers `D0..=D7`.
    pub d: [u32; 8],
    /// Address registers `A0..=A7` (`a[7]` holds the currently active stack pointer).
    pub a: [u32; 8],
    /// User Stack Pointer (`USP`, active when `SR.S == 0`).
    pub usp: u32,
    /// Supervisor / Interrupt Stack Pointer (`SSP` on MC68000; `ISP` on MC68030 when `S=1, M=0`).
    pub ssp: u32,
    /// Program Counter pointing to the instruction currently in `ird`.
    pub pc: u32,
    /// Status Register (`T1/T0/S/M/IPM/XNZVC`).
    pub sr: u16,
    /// Instruction Register Decode (opcode word at `pc`).
    pub ird: u16,
    /// Instruction Register Capture (prefetched word at `pc + 2`).
    pub irc: u16,
    /// True after `STOP #imm` until an enabled interrupt, trace, or reset.
    pub stopped: bool,
    /// True after a double fault (odd SSP / fault during exception stacking); cleared only on reset.
    pub halted: bool,
    /// Previous sampled external IRQ level for edge-triggered Level 7 NMI detection.
    pub(crate) prev_irq_level: u8,
    /// Latched rising-edge Level 7 NMI request.
    pub(crate) nmi_pending: bool,
    /// Total elapsed CPU clock cycles.
    pub total_cycles: u64,
    /// MC68030 Vector Base Register (`VBR`, reset to 0; unused on MC68000).
    #[cfg_attr(feature = "serde", serde(default))]
    pub vbr: u32,
    /// MC68030 Source Function Code (`SFC`, 3-bit; unused on MC68000).
    #[cfg_attr(feature = "serde", serde(default))]
    pub sfc: u8,
    /// MC68030 Destination Function Code (`DFC`, 3-bit; unused on MC68000).
    #[cfg_attr(feature = "serde", serde(default))]
    pub dfc: u8,
    /// MC68030 Cache Control Register (`CACR`, 256B I-cache & D-cache control).
    #[cfg_attr(feature = "serde", serde(default))]
    pub cacr: u32,
    /// MC68030 Cache Address Register (`CAAR`).
    #[cfg_attr(feature = "serde", serde(default))]
    pub caar: u32,
    /// MC68030 Master Stack Pointer (`MSP`, active when `S=1, M=1`).
    #[cfg_attr(feature = "serde", serde(default))]
    pub msp: u32,
    /// Monotonic counter bumped whenever `MOVEC Rn, CACR` flushes/updates I/D cache state.
    #[cfg_attr(feature = "serde", serde(default))]
    pub cache_epoch: u64,
    /// Count of I-cache invalidation operations (`CI` or `CEI` writes to `CACR`).
    #[cfg_attr(feature = "serde", serde(default))]
    pub icache_flushes: u64,
    /// Count of D-cache invalidation operations (`CD` or `CED` writes to `CACR`).
    #[cfg_attr(feature = "serde", serde(default))]
    pub dcache_flushes: u64,
    /// Enables MC68881/68882 FPU Line-F coprocessor on `Mc68030` (when `false`, `0xF2xx` traps to Vector 11).
    #[cfg_attr(feature = "serde", serde(default))]
    pub fpu_enabled: bool,
    /// On-chip MC68030 PMMU state (ignored at compile time on `Mc68000`).
    #[cfg_attr(feature = "serde", serde(default))]
    pub mmu: PmmuState,
    /// MC68881 / MC68882 FPU state (ignored at compile time on `Mc68000`).
    #[cfg_attr(feature = "serde", serde(default))]
    pub fpu: FpuState,
    #[cfg_attr(feature = "serde", serde(skip))]
    _arch: PhantomData<A>,
}

impl Default for CpuM68k<Mc68000> {
    fn default() -> Self {
        Self::new()
    }
}

impl Default for CpuM68k<Mc68020> {
    fn default() -> Self {
        Self::new_68020()
    }
}

impl Default for CpuM68k<Mc68030> {
    fn default() -> Self {
        Self::new_68030()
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

impl CpuM68k<Mc68020> {
    /// Construct a Motorola MC68020 / MC68EC020 CPU (32-bit 68020 ISA, 256B I-cache `CACR`,
    /// `VBR`, no PMMU, no FPU — Line-F opcodes cleanly trap to Vector 11).
    pub const fn new_68020() -> Self {
        Self::new_with_arch()
    }
}

impl CpuM68k<Mc68030> {
    /// Construct a Motorola MC68030 CPU with on-chip PMMU and MC68881/68882 FPU enabled.
    pub const fn new_68030() -> Self {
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
            vbr: 0,
            sfc: 0,
            dfc: 0,
            cacr: 0,
            caar: 0,
            msp: 0,
            cache_epoch: 0,
            icache_flushes: 0,
            dcache_flushes: 0,
            fpu_enabled: A::HAS_FPU,
            mmu: PmmuState::new(),
            fpu: FpuState::new(),
            _arch: PhantomData,
        }
    }

    /// Execute the hardware `RESET` exception:
    /// enters Supervisor mode (`SR = 0x2700`, `M = 0`), resets MC68030 control/PMMU/FPU
    /// registers (`VBR = 0`, `CACR = 0`, `TC.E = 0`), clears `stopped`/`halted`/NMI latches,
    /// loads initial `SSP`/`ISP` from `0x000000` and initial `PC` from `0x000004`, and primes
    /// the 2-word instruction prefetch queue (`ird`, `irc`).
    pub fn reset<B: BusM68k>(&mut self, bus: &mut B) {
        self.sr = (sr::S | sr::IPM_MASK) & A::SR_MASK;
        self.stopped = false;
        self.halted = false;
        self.prev_irq_level = 0;
        self.nmi_pending = false;

        if A::IS_68030 {
            self.vbr = 0;
            self.sfc = 0;
            self.dfc = 0;
            self.cacr = 0;
            self.caar = 0;
            self.msp = 0;
            if A::HAS_PMMU {
                self.mmu.reset();
                bus.on_mmu_invalidate();
            }
            if A::HAS_FPU {
                self.fpu.reset();
            }
            bus.on_cache_invalidate(0);
        }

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
            // Odd initial reset PC triggers double-fault halt.
            self.halted = true;
        }
    }

    /// Capture a guest-only [`M68kSaveState`] snapshot with synced stack pointers.
    pub fn save_state(&self) -> M68kSaveState {
        let m68030 = if A::IS_68030 {
            Some(M68030SaveState {
                vbr: self.vbr,
                sfc: self.sfc,
                dfc: self.dfc,
                cacr: self.cacr,
                caar: self.caar,
                msp: self.msp(),
                cache_epoch: self.cache_epoch,
                icache_flushes: self.icache_flushes,
                dcache_flushes: self.dcache_flushes,
                fpu_enabled: self.fpu_enabled,
                mmu: self.mmu.save_state(),
                fpu: self.fpu.save_state(),
            })
        } else {
            None
        };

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
            m68030,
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

        if A::IS_68030 {
            if let Some(ext) = state.m68030 {
                self.vbr = ext.vbr;
                self.sfc = ext.sfc & 7;
                self.dfc = ext.dfc & 7;
                self.cacr = ext.cacr & A::CACR_STORED_MASK;
                self.caar = ext.caar;
                self.msp = ext.msp;
                self.cache_epoch = ext.cache_epoch;
                self.icache_flushes = ext.icache_flushes;
                self.dcache_flushes = ext.dcache_flushes;
                if A::HAS_PMMU {
                    self.mmu.load_state(&ext.mmu);
                }
                if A::HAS_FPU {
                    self.fpu_enabled = ext.fpu_enabled;
                    self.fpu.load_state(&ext.fpu);
                } else {
                    self.fpu_enabled = false;
                }
            } else {
                self.vbr = 0;
                self.sfc = 0;
                self.dfc = 0;
                self.cacr = 0;
                self.caar = 0;
                self.msp = 0;
                self.cache_epoch = 0;
                self.icache_flushes = 0;
                self.dcache_flushes = 0;
                self.fpu_enabled = A::HAS_FPU;
                if A::HAS_PMMU {
                    self.mmu.reset();
                }
                if A::HAS_FPU {
                    self.fpu.reset();
                }
            }
        }

        self.a[7] = if !self.in_supervisor() {
            self.usp
        } else if A::IS_68030 && self.in_master_state() {
            self.msp
        } else {
            self.ssp
        };
        self.ird = state.ird;
        self.irc = state.irc;
        self.stopped = state.stopped;
        self.halted = state.halted;
        self.prev_irq_level = state.prev_irq_level.min(7);
        self.nmi_pending = state.nmi_pending;
        self.total_cycles = state.total_cycles;
    }

    // ---- Register, Cache, MMU & Status helpers ----

    /// Monotonic PMMU invalidation counter (bumped on `PFLUSH`/`PFLUSHA`/`PMOVE`).
    #[inline]
    pub const fn mmu_epoch(&self) -> u64 {
        self.mmu.epoch
    }

    /// Monotonic I/D cache invalidation counter (bumped on `MOVEC Rn, CACR`).
    #[inline]
    pub const fn cache_epoch(&self) -> u64 {
        self.cache_epoch
    }

    /// True if the CPU is currently in Supervisor mode (`SR.S == 1`).
    #[inline]
    pub const fn in_supervisor(&self) -> bool {
        (self.sr & sr::S) != 0
    }

    /// True if MC68030 Master stack state is active (`SR.S == 1 && SR.M == 1`).
    #[inline]
    pub const fn in_master_state(&self) -> bool {
        A::IS_68030 && (self.sr & (sr::S | sr::M)) == (sr::S | sr::M)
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

    /// Read the Interrupt/Supervisor Stack Pointer (`ISP` on MC68030, `SSP` on MC68000).
    #[inline]
    pub const fn ssp(&self) -> u32 {
        if self.in_supervisor() && !self.in_master_state() {
            self.a[7]
        } else {
            self.ssp
        }
    }

    /// Write the Interrupt/Supervisor Stack Pointer (`ISP` on MC68030, `SSP` on MC68000).
    #[inline]
    pub fn set_ssp(&mut self, val: u32) {
        self.ssp = val;
        if self.in_supervisor() && !self.in_master_state() {
            self.a[7] = val;
        }
    }

    /// Alias for [`Self::ssp`] (MC68030 Interrupt Stack Pointer `ISP`).
    #[inline]
    pub const fn isp(&self) -> u32 {
        self.ssp()
    }

    /// Alias for [`Self::set_ssp`] (MC68030 Interrupt Stack Pointer `ISP`).
    #[inline]
    pub fn set_isp(&mut self, val: u32) {
        self.set_ssp(val);
    }

    /// Read the MC68030 Master Stack Pointer (`MSP`, active when `SR.S == 1 && SR.M == 1`).
    #[inline]
    pub const fn msp(&self) -> u32 {
        if self.in_master_state() {
            self.a[7]
        } else {
            self.msp
        }
    }

    /// Write the MC68030 Master Stack Pointer (`MSP`).
    #[inline]
    pub fn set_msp(&mut self, val: u32) {
        self.msp = val;
        if self.in_master_state() {
            self.a[7] = val;
        }
    }

    /// Update `CACR` with MC68020 I-cache / MC68030 I+D-cache invalidation semantics.
    pub fn write_cacr<B: BusM68k>(&mut self, bus: &mut B, val: u32) {
        let mut invalidated = false;
        if (val & (cacr::CI | cacr::CEI)) != 0 {
            self.icache_flushes = self.icache_flushes.wrapping_add(1);
            invalidated = true;
        }
        if A::HAS_DCACHE && (val & (cacr::CD | cacr::CED)) != 0 {
            self.dcache_flushes = self.dcache_flushes.wrapping_add(1);
            invalidated = true;
        }
        let next = val & A::CACR_STORED_MASK;
        if next != self.cacr || invalidated {
            self.cache_epoch = self.cache_epoch.wrapping_add(1);
            bus.on_cache_invalidate(val);
        }
        // Write-only clear bits (CI, CEI, CD, CED) always read back as 0.
        self.cacr = next;
    }

    /// Update `SR`, automatically swapping `A7` among `USP`, `ISP` (`ssp`), and `MSP` (`msp`).
    #[inline]
    pub fn set_sr(&mut self, new_sr: u16) {
        let masked = new_sr & A::SR_MASK;
        if A::IS_68030 {
            let old_sel = self.sr & (sr::S | sr::M);
            let new_sel = masked & (sr::S | sr::M);
            if old_sel != new_sel {
                // Save current A7 into old bank.
                if (old_sel & sr::S) == 0 {
                    self.usp = self.a[7];
                } else if (old_sel & sr::M) != 0 {
                    self.msp = self.a[7];
                } else {
                    self.ssp = self.a[7];
                }
                // Load A7 from new bank.
                self.a[7] = if (new_sel & sr::S) == 0 {
                    self.usp
                } else if (new_sel & sr::M) != 0 {
                    self.msp
                } else {
                    self.ssp
                };
            }
        } else {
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
        }
        self.sr = masked;
    }

    /// Update only the Condition Code Register (`XNZVC`, lower 5 bits of `SR`).
    #[inline]
    pub fn set_ccr(&mut self, ccr: u16) {
        self.sr = (self.sr & !sr::CCR_MASK) | (ccr & sr::CCR_MASK);
    }

    /// Synchronize shadow `usp`/`ssp`/`msp` fields with the active `a[7]`.
    #[inline]
    pub fn sync_stack_pointers(&mut self) {
        if !self.in_supervisor() {
            self.usp = self.a[7];
        } else if A::IS_68030 && self.in_master_state() {
            self.msp = self.a[7];
        } else {
            self.ssp = self.a[7];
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
        match self.refill_prefetch(bus, false) {
            Ok(()) => Ok(()),
            Err(CpuFault::Address { err, .. }) => Err(err),
            Err(CpuFault::Bus(err)) => Err(AddressError {
                access_addr: err.access_addr,
                is_read: err.is_read,
                is_program: err.is_program,
                not_instruction: false,
                saved_pc: err.saved_pc,
            }),
        }
    }

    // ---- Low-level bus, PMMU translation, and prefetch helpers ----

    #[inline]
    pub(crate) fn data_fc(&self) -> u8 {
        if self.in_supervisor() {
            fc::SUPERVISOR_DATA as u8
        } else {
            fc::USER_DATA as u8
        }
    }

    #[inline]
    pub(crate) fn prog_fc(&self) -> u8 {
        if self.in_supervisor() {
            fc::SUPERVISOR_PROGRAM as u8
        } else {
            fc::USER_PROGRAM as u8
        }
    }

    #[inline]
    fn translate_addr<B: BusM68k>(
        &mut self,
        bus: &mut B,
        addr: u32,
        func_code: u8,
        is_write: bool,
        is_program: bool,
    ) -> Result<u32, CpuFault> {
        if !A::HAS_PMMU {
            return Ok(addr & A::ADDR_MASK);
        }
        match self.mmu.translate(bus, addr, func_code, is_write) {
            Ok(phys) => Ok(phys & A::ADDR_MASK),
            Err(mmusr_flags) => Err(CpuFault::Bus(BusError {
                access_addr: addr,
                fc: func_code & 7,
                is_read: !is_write,
                is_program,
                saved_pc: self.pc,
                mmusr_flags,
            })),
        }
    }

    #[inline]
    pub(crate) fn read_data8<B: BusM68k>(
        &mut self,
        bus: &mut B,
        addr: u32,
    ) -> Result<u8, CpuFault> {
        let fc_code = self.data_fc();
        let phys = self.translate_addr(bus, addr, fc_code, false, false)?;
        let val = bus.read8(phys);
        if bus.take_bus_error() {
            return Err(CpuFault::Bus(BusError {
                access_addr: addr,
                fc: fc_code & 7,
                is_read: true,
                is_program: false,
                saved_pc: self.pc.wrapping_add(2),
                mmusr_flags: 0,
            }));
        }
        Ok(val)
    }

    #[inline]
    pub(crate) fn write_data8<B: BusM68k>(
        &mut self,
        bus: &mut B,
        addr: u32,
        val: u8,
    ) -> Result<(), CpuFault> {
        let fc_code = self.data_fc();
        let phys = self.translate_addr(bus, addr, fc_code, true, false)?;
        bus.write8(phys, val);
        if bus.take_bus_error() {
            return Err(CpuFault::Bus(BusError {
                access_addr: addr,
                fc: fc_code & 7,
                is_read: false,
                is_program: false,
                saved_pc: self.pc.wrapping_add(2),
                mmusr_flags: 0,
            }));
        }
        Ok(())
    }

    /// Function-code-explicit 8-bit read for MC68030 `MOVES`.
    #[inline]
    pub(crate) fn read_fc_data8<B: BusM68k>(
        &mut self,
        bus: &mut B,
        func_code: u8,
        addr: u32,
    ) -> Result<u8, CpuFault> {
        let fc3 = func_code & 7;
        let phys = self.translate_addr(bus, addr, fc3, false, false)?;
        let val = bus.read_fc8(fc3, phys);
        if bus.take_bus_error() {
            return Err(CpuFault::Bus(BusError {
                access_addr: addr,
                fc: fc3,
                is_read: true,
                is_program: false,
                saved_pc: self.pc.wrapping_add(2),
                mmusr_flags: 0,
            }));
        }
        Ok(val)
    }

    /// Function-code-explicit 8-bit write for MC68030 `MOVES`.
    #[inline]
    pub(crate) fn write_fc_data8<B: BusM68k>(
        &mut self,
        bus: &mut B,
        func_code: u8,
        addr: u32,
        val: u8,
    ) -> Result<(), CpuFault> {
        let fc3 = func_code & 7;
        let phys = self.translate_addr(bus, addr, fc3, true, false)?;
        bus.write_fc8(fc3, phys, val);
        if bus.take_bus_error() {
            return Err(CpuFault::Bus(BusError {
                access_addr: addr,
                fc: fc3,
                is_read: false,
                is_program: false,
                saved_pc: self.pc.wrapping_add(2),
                mmusr_flags: 0,
            }));
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn read_data16<B: BusM68k>(
        &mut self,
        bus: &mut B,
        addr: u32,
    ) -> Result<u16, CpuFault> {
        if (addr & 1) != 0 {
            if A::STRICT_DATA_ALIGNMENT {
                return Err(CpuFault::Address {
                    err: AddressError {
                        access_addr: addr,
                        is_read: true,
                        is_program: false,
                        not_instruction: false,
                        saved_pc: self.pc.wrapping_add(2),
                    },
                    pre_cycles: 4,
                });
            }
            // MC68030 allows unaligned word reads (split into two bytes to preserve bus & page alignment).
            let hi = self.read_data8(bus, addr)?;
            let lo = self.read_data8(bus, addr.wrapping_add(1))?;
            return Ok(u16::from_be_bytes([hi, lo]));
        }
        let fc_code = self.data_fc();
        let phys = self.translate_addr(bus, addr, fc_code, false, false)?;
        let val = bus.read16(phys);
        if bus.take_bus_error() {
            return Err(CpuFault::Bus(BusError {
                access_addr: addr,
                fc: fc_code & 7,
                is_read: true,
                is_program: false,
                saved_pc: self.pc.wrapping_add(2),
                mmusr_flags: 0,
            }));
        }
        Ok(val)
    }

    #[inline]
    pub(crate) fn write_data16<B: BusM68k>(
        &mut self,
        bus: &mut B,
        addr: u32,
        val: u16,
    ) -> Result<(), CpuFault> {
        if (addr & 1) != 0 {
            if A::STRICT_DATA_ALIGNMENT {
                return Err(CpuFault::Address {
                    err: AddressError {
                        access_addr: addr,
                        is_read: false,
                        is_program: false,
                        not_instruction: false,
                        saved_pc: self.pc.wrapping_add(2),
                    },
                    pre_cycles: 4,
                });
            }
            let [hi, lo] = val.to_be_bytes();
            self.write_data8(bus, addr, hi)?;
            self.write_data8(bus, addr.wrapping_add(1), lo)?;
            return Ok(());
        }
        let fc_code = self.data_fc();
        let phys = self.translate_addr(bus, addr, fc_code, true, false)?;
        bus.write16(phys, val);
        if bus.take_bus_error() {
            return Err(CpuFault::Bus(BusError {
                access_addr: addr,
                fc: fc_code & 7,
                is_read: false,
                is_program: false,
                saved_pc: self.pc.wrapping_add(2),
                mmusr_flags: 0,
            }));
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn read_data32<B: BusM68k>(
        &mut self,
        bus: &mut B,
        addr: u32,
    ) -> Result<u32, CpuFault> {
        let hi = self.read_data16(bus, addr)?;
        let lo = self.read_data16(bus, addr.wrapping_add(2))?;
        Ok((u32::from(hi) << 16) | u32::from(lo))
    }

    #[inline]
    pub(crate) fn write_data32<B: BusM68k>(
        &mut self,
        bus: &mut B,
        addr: u32,
        val: u32,
    ) -> Result<(), CpuFault> {
        self.write_data16(bus, addr, (val >> 16) as u16)?;
        self.write_data16(bus, addr.wrapping_add(2), val as u16)
    }

    /// Pre-decrement 32-bit write: MC68000 writes low word at `addr + 2` first, then high word at `addr`.
    #[inline]
    pub(crate) fn write_data32_predec<B: BusM68k>(
        &mut self,
        bus: &mut B,
        addr: u32,
        val: u32,
    ) -> Result<(), CpuFault> {
        self.write_data16(bus, addr.wrapping_add(2), val as u16)?;
        self.write_data16(bus, addr, (val >> 16) as u16)
    }

    /// Read an 8-bit byte from Program Space (`prog_fc`) for unaligned PC-relative
    /// memory-indirect pointer fetches on MC68020/MC68030.
    #[inline]
    fn read_prog_indirect8<B: BusM68k>(&mut self, bus: &mut B, addr: u32) -> Result<u8, CpuFault> {
        let fc_code = self.prog_fc();
        let phys = self.translate_addr(bus, addr, fc_code, false, true)?;
        let val = bus.read8(phys);
        if bus.take_bus_error() {
            return Err(CpuFault::Bus(BusError {
                access_addr: addr,
                fc: fc_code & 7,
                is_read: true,
                is_program: true,
                saved_pc: self.pc.wrapping_add(2),
                mmusr_flags: 0,
            }));
        }
        Ok(val)
    }

    /// Read a 16-bit word from Program Space (`prog_fc`), supporting unaligned accesses on
    /// MC68020/MC68030 for PC-relative memory-indirect pointer fetches (`([bd,PC,Xn],od)`).
    #[inline]
    fn read_prog_indirect16<B: BusM68k>(
        &mut self,
        bus: &mut B,
        addr: u32,
    ) -> Result<u16, CpuFault> {
        if (addr & 1) != 0 {
            if A::STRICT_DATA_ALIGNMENT {
                return Err(CpuFault::Address {
                    err: AddressError {
                        access_addr: addr,
                        is_read: true,
                        is_program: true,
                        not_instruction: false,
                        saved_pc: self.pc.wrapping_add(2),
                    },
                    pre_cycles: 4,
                });
            }
            let hi = self.read_prog_indirect8(bus, addr)?;
            let lo = self.read_prog_indirect8(bus, addr.wrapping_add(1))?;
            return Ok(u16::from_be_bytes([hi, lo]));
        }
        let fc_code = self.prog_fc();
        let phys = self.translate_addr(bus, addr, fc_code, false, true)?;
        let val = bus.read16(phys);
        if bus.take_bus_error() {
            return Err(CpuFault::Bus(BusError {
                access_addr: addr,
                fc: fc_code & 7,
                is_read: true,
                is_program: true,
                saved_pc: self.pc.wrapping_add(2),
                mmusr_flags: 0,
            }));
        }
        Ok(val)
    }

    /// Read a 32-bit indirect pointer using Program Space FC (`([bd,PC,Xn],od)`).
    #[inline]
    pub(crate) fn read_prog_indirect32<B: BusM68k>(
        &mut self,
        bus: &mut B,
        addr: u32,
    ) -> Result<u32, CpuFault> {
        let hi = self.read_prog_indirect16(bus, addr)?;
        let lo = self.read_prog_indirect16(bus, addr.wrapping_add(2))?;
        Ok((u32::from(hi) << 16) | u32::from(lo))
    }

    /// Side-effect-free Program Space word peek for MC68020/MC68030 Format `$A` Stage B (`pc + 4`).
    #[inline]
    fn peek_stage_b_word<B: BusM68k>(&mut self, bus: &mut B, addr: u32, prog_fc: u8) -> u16 {
        if (addr & 1) != 0 {
            return 0;
        }
        let phys = if A::HAS_PMMU
            && self.mmu.translation_enabled()
            && !self.mmu.check_transparent(addr, prog_fc, false)
        {
            let walk = self
                .mmu
                .walk_page_table(bus, addr, prog_fc, false, 7, false);
            if walk.fault {
                return 0;
            }
            walk.phys_addr & A::ADDR_MASK
        } else {
            addr & A::ADDR_MASK
        };
        let hi = bus.peek8(phys);
        let lo = bus.peek8(phys.wrapping_add(1) & A::ADDR_MASK);
        u16::from_be_bytes([hi, lo])
    }

    /// Read a 16-bit program word from `addr` (always requires even alignment on all 68k models).
    #[inline]
    pub(crate) fn read_prog16<B: BusM68k>(
        &mut self,
        bus: &mut B,
        addr: u32,
    ) -> Result<u16, CpuFault> {
        if (addr & 1) != 0 {
            return Err(CpuFault::Address {
                err: AddressError {
                    access_addr: addr,
                    is_read: true,
                    is_program: true,
                    not_instruction: false,
                    saved_pc: addr,
                },
                pre_cycles: 4,
            });
        }
        let fc_code = self.prog_fc();
        let phys = self.translate_addr(bus, addr, fc_code, false, true)?;
        let val = bus.read16(phys);
        if bus.take_bus_error() {
            return Err(CpuFault::Bus(BusError {
                access_addr: addr,
                fc: fc_code & 7,
                is_read: true,
                is_program: true,
                saved_pc: addr,
                mmusr_flags: 0,
            }));
        }
        Ok(val)
    }

    /// Consume the next 16-bit extension word from `irc`, advance `pc` by 2, and prefetch `pc + 2`.
    #[inline]
    pub(crate) fn fetch_ext_word<B: BusM68k>(&mut self, bus: &mut B) -> Result<u16, CpuFault> {
        let word = self.irc;
        self.pc = self.pc.wrapping_add(2);
        self.irc = self.read_prog16(bus, self.pc.wrapping_add(2))?;
        Ok(word)
    }

    /// Advance the 2-word prefetch queue at the end of a sequential instruction:
    /// `ird = irc`, `pc += 2`, `irc = mem[pc + 2]`.
    #[inline]
    pub(crate) fn advance_prefetch<B: BusM68k>(&mut self, bus: &mut B) -> Result<(), CpuFault> {
        self.ird = self.irc;
        self.pc = self.pc.wrapping_add(2);
        self.irc = self.read_prog16(bus, self.pc.wrapping_add(2))?;
        Ok(())
    }

    /// Refill both prefetch words (`ird = mem[pc]`, `irc = mem[pc + 2]`) after a branch, jump,
    /// return, PMMU change, or exception vector load.
    #[inline]
    pub(crate) fn refill_prefetch<B: BusM68k>(
        &mut self,
        bus: &mut B,
        not_instruction: bool,
    ) -> Result<(), CpuFault> {
        if (self.pc & 1) != 0 {
            return Err(CpuFault::Address {
                err: AddressError {
                    access_addr: self.pc,
                    is_read: true,
                    is_program: true,
                    not_instruction,
                    saved_pc: self.pc,
                },
                pre_cycles: 4,
            });
        }
        let fc_code = self.prog_fc();
        let p0 = self.translate_addr(bus, self.pc, fc_code, false, true)?;
        let w0 = bus.read16(p0);
        if bus.take_bus_error() {
            return Err(CpuFault::Bus(BusError {
                access_addr: self.pc,
                fc: fc_code & 7,
                is_read: true,
                is_program: true,
                saved_pc: self.pc,
                mmusr_flags: 0,
            }));
        }
        let pc2 = self.pc.wrapping_add(2);
        let p1 = self.translate_addr(bus, pc2, fc_code, false, true)?;
        let w1 = bus.read16(p1);
        if bus.take_bus_error() {
            return Err(CpuFault::Bus(BusError {
                access_addr: pc2,
                fc: fc_code & 7,
                is_read: true,
                is_program: true,
                saved_pc: pc2,
                mmusr_flags: 0,
            }));
        }
        self.ird = w0;
        self.irc = w1;
        Ok(())
    }

    /// Push a 32-bit longword onto the active stack (`A7`, low word first).
    #[inline]
    pub(crate) fn push32<B: BusM68k>(&mut self, bus: &mut B, val: u32) -> Result<(), CpuFault> {
        let sp = self.a[7].wrapping_sub(4);
        self.a[7] = sp;
        self.write_data32_predec(bus, sp, val)
    }

    /// Pop a 16-bit word from the active stack (`A7`).
    #[inline]
    pub(crate) fn pop16<B: BusM68k>(&mut self, bus: &mut B) -> Result<u16, CpuFault> {
        let sp = self.a[7];
        let val = self.read_data16(bus, sp)?;
        self.a[7] = sp.wrapping_add(2);
        Ok(val)
    }

    /// Pop a 32-bit longword from the active stack (`A7`).
    #[inline]
    pub(crate) fn pop32<B: BusM68k>(&mut self, bus: &mut B) -> Result<u32, CpuFault> {
        let sp = self.a[7];
        let val = self.read_data32(bus, sp)?;
        self.a[7] = sp.wrapping_add(4);
        Ok(val)
    }

    // ---- Exception & Interrupt Processing ----

    /// Enter a standard exception frame:
    /// - On MC68000: 6-byte Group 1 / Group 2 frame (vector fetched from `vector * 4`).
    /// - On MC68030: 8-byte Format `$0` frame (plus Format `$1` throwaway on `ISP` if an
    ///   interrupt occurred in Master state `M=1`), vector fetched from `VBR + vector * 4`.
    pub(crate) fn take_exception<B: BusM68k>(
        &mut self,
        bus: &mut B,
        vector: u8,
        saved_pc: u32,
        new_ipm: Option<u8>,
        cycles: u32,
    ) -> u32 {
        if A::IS_68030 {
            return self.take_exception_68030(bus, vector, saved_pc, 0, None, new_ipm, cycles);
        }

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
            return self.take_group0_exception(bus, vectors::ADDRESS_ERROR, old_sr, err, 4);
        }

        // Stack 6-byte frame in real MC68000 bus order: PC low (SSP-2), old SR (SSP-6), PC high (SSP-4).
        let sp_final = sp.wrapping_sub(6);
        bus.write16(sp_final.wrapping_add(4) & A::ADDR_MASK, saved_pc as u16);
        bus.write16(sp_final & A::ADDR_MASK, old_sr);
        bus.write16(
            sp_final.wrapping_add(2) & A::ADDR_MASK,
            (saved_pc >> 16) as u16,
        );
        self.a[7] = sp_final;
        self.ssp = sp_final;

        // Fetch 32-bit exception vector.
        let vec_addr = u32::from(vector) * 4;
        let hi = bus.read16(vec_addr & A::ADDR_MASK);
        let lo = bus.read16(vec_addr.wrapping_add(2) & A::ADDR_MASK);
        self.pc = (u32::from(hi) << 16) | u32::from(lo);

        match self.refill_prefetch(bus, true) {
            Ok(()) => {}
            Err(CpuFault::Address { err, pre_cycles }) => {
                return cycles
                    + self.take_group0_exception(
                        bus,
                        vectors::ADDRESS_ERROR,
                        self.sr,
                        err,
                        pre_cycles,
                    );
            }
            Err(CpuFault::Bus(err)) => {
                return cycles
                    + self.take_group0_exception(
                        bus,
                        vectors::BUS_ERROR,
                        self.sr,
                        AddressError {
                            access_addr: err.access_addr,
                            is_read: err.is_read,
                            is_program: err.is_program,
                            not_instruction: true,
                            saved_pc: err.saved_pc,
                        },
                        0,
                    );
            }
        }
        cycles
    }

    /// Enter a 6-word Format `$2` exception frame on MC68030 (`CHK`, `CHK2`, `TRAPcc`,
    /// `TRAPV`, `Zero Divide`, `Trace`, `MMU Configuration Error`), or standard 6-byte
    /// frame on MC68000.
    pub(crate) fn take_format2_exception<B: BusM68k>(
        &mut self,
        bus: &mut B,
        vector: u8,
        saved_pc: u32,
        fault_pc: u32,
        cycles: u32,
    ) -> u32 {
        if A::IS_68030 {
            self.take_exception_68030(bus, vector, saved_pc, 2, Some(fault_pc), None, cycles)
        } else {
            self.take_exception(bus, vector, saved_pc, None, cycles)
        }
    }

    /// Push an MC68030 Format `$0` (8B) or Format `$2` (12B) exception stack frame using `VBR`.
    #[allow(clippy::too_many_arguments)]
    fn take_exception_68030<B: BusM68k>(
        &mut self,
        bus: &mut B,
        vector: u8,
        saved_pc: u32,
        format: u16,
        extra_addr: Option<u32>,
        new_ipm: Option<u8>,
        cycles: u32,
    ) -> u32 {
        let old_sr = self.sr;
        let is_interrupt = new_ipm.is_some();
        // Per MC68030 UM §8.1.5, any interrupt taken while SR.M == 1 (whether from User
        // or Supervisor mode) stacks Format $0 on MSP, clears M (switching to ISP), and
        // pushes a Format $1 throwaway frame on ISP.
        let was_master = (old_sr & sr::M) != 0;

        let mut next_sr = (old_sr | sr::S) & !sr::TRACE_MASK;
        if let Some(level) = new_ipm {
            next_sr = (next_sr & !sr::IPM_MASK) | ((u16::from(level) & 7) << sr::IPM_SHIFT);
        }
        // Enter Supervisor (keeping M unchanged while pushing primary frame).
        self.set_sr(next_sr);
        self.stopped = false;

        let fmt_vec = ((format & 0xF) << 12) | (u16::from(vector) << 2);
        let frame_bytes: u32 = if format == 2 { 12 } else { 8 };
        let sp = self.a[7].wrapping_sub(frame_bytes);
        self.a[7] = sp;
        self.sync_stack_pointers();

        let write_primary = (|| -> Result<(), CpuFault> {
            self.write_data16(bus, sp, old_sr)?;
            self.write_data32(bus, sp.wrapping_add(2), saved_pc)?;
            self.write_data16(bus, sp.wrapping_add(6), fmt_vec)?;
            if let Some(addr) = extra_addr {
                self.write_data32(bus, sp.wrapping_add(8), addr)?;
            }
            Ok(())
        })();

        if write_primary.is_err() {
            self.halted = true;
            return cycles;
        }

        // On MC68030, an interrupt taken while M=1 clears M (switching to ISP) and pushes a
        // 4-word Format $1 throwaway frame on ISP so RTE switches back to MSP seamlessly.
        if is_interrupt && was_master {
            let throwaway_sr = self.sr; // still has M=1, updated IPM
            self.set_sr(self.sr & !sr::M);
            let isp = self.a[7].wrapping_sub(8);
            self.a[7] = isp;
            self.ssp = isp;
            let throwaway_fv = 0x1000 | (u16::from(vector) << 2);
            let ok = self.write_data16(bus, isp, throwaway_sr).is_ok()
                && self
                    .write_data32(bus, isp.wrapping_add(2), saved_pc)
                    .is_ok()
                && self
                    .write_data16(bus, isp.wrapping_add(6), throwaway_fv)
                    .is_ok();
            if !ok {
                self.halted = true;
                return cycles;
            }
        }

        // Fetch 32-bit exception handler address from VBR + vector * 4.
        // Per MC68020 UM §8.1, an Address Error (odd handler address) or Bus Error while
        // processing a normal exception dispatches Vector 3 / Vector 2 rather than halting
        // (only a fault *during* Bus/Address Error processing in `take_fault_68030` halts).
        let vec_addr = self.vbr.wrapping_add(u32::from(vector) * 4);
        match self.read_data32(bus, vec_addr) {
            Ok(handler) => {
                self.pc = handler;
                match self.refill_prefetch(bus, true) {
                    Ok(()) => {}
                    Err(CpuFault::Address { err, .. }) => {
                        return cycles
                            + self.take_fault_68030(
                                bus,
                                vectors::ADDRESS_ERROR,
                                self.sr,
                                err.access_addr,
                                self.prog_fc(),
                                err.is_read,
                                err.is_program,
                                err.saved_pc,
                            );
                    }
                    Err(CpuFault::Bus(err)) => {
                        return cycles
                            + self.take_fault_68030(
                                bus,
                                vectors::BUS_ERROR,
                                self.sr,
                                err.access_addr,
                                err.fc,
                                err.is_read,
                                err.is_program,
                                err.saved_pc,
                            );
                    }
                }
            }
            Err(CpuFault::Bus(err)) => {
                return cycles
                    + self.take_fault_68030(
                        bus,
                        vectors::BUS_ERROR,
                        self.sr,
                        err.access_addr,
                        err.fc,
                        err.is_read,
                        err.is_program,
                        saved_pc,
                    );
            }
            Err(_) => {
                self.halted = true;
            }
        }
        cycles
    }

    /// Push an MC68030 Format `$A` (32-byte Short Bus Cycle Fault) stack frame for Bus Error (2)
    /// or Address Error (3).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn take_fault_68030<B: BusM68k>(
        &mut self,
        bus: &mut B,
        vector: u8,
        old_sr: u16,
        access_addr: u32,
        func_code: u8,
        is_read: bool,
        is_program: bool,
        saved_pc: u32,
    ) -> u32 {
        // Capture Instruction Pipe Stage B word (`pc + 4`) under the pre-fault privilege level
        // before modifying SR or PC (MC68020/030 Format $A +$0E = Stage B, +$0C = Stage C `irc`).
        let old_prog_fc = if (old_sr & sr::S) != 0 {
            fc::SUPERVISOR_PROGRAM as u8
        } else {
            fc::USER_PROGRAM as u8
        };
        let stage_b = self.peek_stage_b_word(bus, self.pc.wrapping_add(4), old_prog_fc);

        let next_sr = (old_sr | sr::S) & !sr::TRACE_MASK;
        self.set_sr(next_sr);
        self.stopped = false;

        let sp = self.a[7].wrapping_sub(32);
        self.a[7] = sp;
        self.sync_stack_pointers();

        let fmt_vec = 0xA000 | (u16::from(vector) << 2);
        let mut ssw = u16::from(func_code & 7);
        if is_read {
            ssw |= 0x0040; // RW bit
        }
        if !is_program {
            ssw |= 0x0100; // DF (Data Fault) bit
        } else {
            ssw |= 0x8000; // FC (Fault on Stage C) bit
        }

        let write_ok = (|| -> Result<(), CpuFault> {
            self.write_data16(bus, sp, old_sr)?;
            self.write_data32(bus, sp.wrapping_add(2), saved_pc)?;
            self.write_data16(bus, sp.wrapping_add(6), fmt_vec)?;
            self.write_data16(bus, sp.wrapping_add(8), 0)?;
            self.write_data16(bus, sp.wrapping_add(10), ssw)?;
            self.write_data16(bus, sp.wrapping_add(12), self.irc)?;
            self.write_data16(bus, sp.wrapping_add(14), stage_b)?;
            self.write_data32(bus, sp.wrapping_add(16), access_addr)?;
            self.write_data32(bus, sp.wrapping_add(20), 0)?;
            self.write_data32(bus, sp.wrapping_add(24), 0)?;
            self.write_data32(bus, sp.wrapping_add(28), 0)?;
            Ok(())
        })();

        if write_ok.is_err() {
            self.halted = true;
            return 50;
        }

        let vec_addr = self.vbr.wrapping_add(u32::from(vector) * 4);
        match self.read_data32(bus, vec_addr) {
            Ok(handler) => {
                self.pc = handler;
                if self.refill_prefetch(bus, true).is_err() {
                    self.halted = true;
                }
            }
            Err(_) => {
                self.halted = true;
            }
        }
        50
    }

    /// Enter a 14-byte MC68000 Group 0 exception stack frame (Address Error vector 3 / Bus Error vector 2).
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
        pre_cycles: u32,
    ) -> u32 {
        let was_supervisor = (old_sr & sr::S) != 0;
        let func_code = match (was_supervisor, err.is_program) {
            (false, false) => fc::USER_DATA,
            (false, true) => fc::USER_PROGRAM,
            (true, false) => fc::SUPERVISOR_DATA,
            (true, true) => fc::SUPERVISOR_PROGRAM,
        };
        if A::IS_68030 {
            return self.take_fault_68030(
                bus,
                vector,
                old_sr,
                err.access_addr,
                func_code as u8,
                err.is_read,
                err.is_program,
                err.saved_pc,
            );
        }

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
            return pre_cycles + 54;
        }

        // Write 14-byte Group 0 frame onto SSP in exact MC68000 silicon bus order:
        // +12 (PC lo), +8 (SR), +10 (PC hi), +6 (IRD), +4 (addr lo), +0 (SSW), +2 (addr hi).
        let frame_base = sp.wrapping_sub(14);
        bus.write16(
            frame_base.wrapping_add(12) & A::ADDR_MASK,
            err.saved_pc as u16,
        );
        bus.write16(frame_base.wrapping_add(8) & A::ADDR_MASK, old_sr);
        bus.write16(
            frame_base.wrapping_add(10) & A::ADDR_MASK,
            (err.saved_pc >> 16) as u16,
        );
        bus.write16(frame_base.wrapping_add(6) & A::ADDR_MASK, self.ird);
        bus.write16(
            frame_base.wrapping_add(4) & A::ADDR_MASK,
            err.access_addr as u16,
        );
        bus.write16(frame_base & A::ADDR_MASK, ssw);
        bus.write16(
            frame_base.wrapping_add(2) & A::ADDR_MASK,
            (err.access_addr >> 16) as u16,
        );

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
        pre_cycles + 54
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
        // Per Motorola 68000 UM §6.3.2 & MC68020 UM §8.1.9, IPL 7 is both rising-edge triggered
        // (even at IPM == 7) AND level-sensitive whenever IPM < 7.
        if level > 0 && level > self.ipm() {
            return Some(level);
        }
        None
    }

    /// Execute one Motorola 68000 / MC68030 instruction (or service a pending interrupt/idle cycle)
    /// and return the elapsed clock cycles.
    pub fn step<B: BusM68k>(&mut self, bus: &mut B) -> u32 {
        self.step_inner(bus, true)
    }

    /// Execute one single instruction without firing a post-instruction Trace exception
    /// (preserving `SR.T` as architectural state during execution). Used by single-step
    /// hardware verification harnesses such as `SingleStepTests/m68000`.
    pub fn step_without_trace<B: BusM68k>(&mut self, bus: &mut B) -> u32 {
        self.step_inner(bus, false)
    }

    #[inline]
    fn step_inner<B: BusM68k>(&mut self, bus: &mut B, enable_trace: bool) -> u32 {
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

        // Sample Trace mode bits BEFORE executing the instruction.
        let trace_t1 = enable_trace && (self.sr & sr::T1) != 0;
        let trace_t0 = enable_trace && A::IS_68030 && !trace_t1 && (self.sr & sr::T0) != 0;
        let inst_pc = self.pc;
        let op = self.ird;
        let kind = if A::IS_68030 {
            OPCODE_TABLE_68030[usize::from(op)]
        } else {
            OPCODE_TABLE[usize::from(op)]
        };

        let (mut cycles, took_exception, changed_flow) =
            match self.execute_op(bus, kind, op, inst_pc) {
                Ok(outcome) => outcome,
                Err(CpuFault::Address { err, pre_cycles }) => {
                    let c = self.take_group0_exception(
                        bus,
                        vectors::ADDRESS_ERROR,
                        self.sr,
                        err,
                        pre_cycles,
                    );
                    (c, true, false)
                }
                Err(CpuFault::Bus(err)) => {
                    let fault_pc = if err.is_program {
                        err.saved_pc
                    } else {
                        inst_pc
                    };
                    let c = if A::IS_68030 {
                        self.take_fault_68030(
                            bus,
                            vectors::BUS_ERROR,
                            self.sr,
                            err.access_addr,
                            err.fc,
                            err.is_read,
                            err.is_program,
                            fault_pc,
                        )
                    } else {
                        self.take_group0_exception(
                            bus,
                            vectors::BUS_ERROR,
                            self.sr,
                            AddressError {
                                access_addr: err.access_addr,
                                is_read: err.is_read,
                                is_program: err.is_program,
                                not_instruction: false,
                                saved_pc: fault_pc,
                            },
                            0,
                        )
                    };
                    (c, true, false)
                }
            };

        // Fire Trace exception if T1 was set before any normal instruction, or T0 on change of flow.
        if !took_exception && !self.halted && (trace_t1 || (trace_t0 && changed_flow)) {
            cycles += self.take_format2_exception(bus, vectors::TRACE, self.pc, inst_pc, 34);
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

/// Zero-`dyn` runtime-selectable Motorola 68k CPU core enum (`Mc68000` or `Mc68030`).
///
/// Ideal for multi-profile systems such as Sharp X68000 Ace / XVI (MC68000) and
/// X68030 (MC68030 + PMMU + MC68881/68882 FPU): every `step` and `run_cycles` call
/// dispatches directly into the fully monomorphized static architecture core.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum CpuM68kCore {
    Mc68000(CpuM68k<Mc68000>),
    Mc68030(CpuM68k<Mc68030>),
}

impl Default for CpuM68kCore {
    fn default() -> Self {
        Self::new(M68kModel::Mc68000)
    }
}

impl CpuM68kCore {
    /// Construct a new CPU core for the selected [`M68kModel`].
    pub const fn new(model: M68kModel) -> Self {
        match model {
            M68kModel::Mc68000 => Self::Mc68000(CpuM68k::new()),
            M68kModel::Mc68030 => Self::Mc68030(CpuM68k::new_68030()),
        }
    }

    /// Active processor model.
    #[inline]
    pub const fn model(&self) -> M68kModel {
        match self {
            Self::Mc68000(_) => M68kModel::Mc68000,
            Self::Mc68030(_) => M68kModel::Mc68030,
        }
    }

    /// Reset the underlying CPU core.
    #[inline]
    pub fn reset<B: BusM68k>(&mut self, bus: &mut B) {
        match self {
            Self::Mc68000(c) => c.reset(bus),
            Self::Mc68030(c) => c.reset(bus),
        }
    }

    /// Execute one instruction on the active CPU core.
    #[inline]
    pub fn step<B: BusM68k>(&mut self, bus: &mut B) -> u32 {
        match self {
            Self::Mc68000(c) => c.step(bus),
            Self::Mc68030(c) => c.step(bus),
        }
    }

    /// Execute until at least `target_cycles` have elapsed or `bus.should_yield()` returns `true`.
    #[inline]
    pub fn run_cycles<B: BusM68k>(&mut self, bus: &mut B, target_cycles: u32) -> u32 {
        match self {
            Self::Mc68000(c) => c.run_cycles(bus, target_cycles),
            Self::Mc68030(c) => c.run_cycles(bus, target_cycles),
        }
    }

    /// Capture a guest-only [`M68kSaveState`] snapshot.
    #[inline]
    pub fn save_state(&self) -> M68kSaveState {
        match self {
            Self::Mc68000(c) => c.save_state(),
            Self::Mc68030(c) => c.save_state(),
        }
    }

    /// Restore state from a guest-only [`M68kSaveState`] snapshot.
    #[inline]
    pub fn load_state(&mut self, state: &M68kSaveState) {
        match self {
            Self::Mc68000(c) => c.load_state(state),
            Self::Mc68030(c) => c.load_state(state),
        }
    }

    /// Current PMMU invalidation epoch (always 0 on `Mc68000`).
    #[inline]
    pub const fn mmu_epoch(&self) -> u64 {
        match self {
            Self::Mc68000(_) => 0,
            Self::Mc68030(c) => c.mmu_epoch(),
        }
    }

    /// Current I/D-cache invalidation epoch (always 0 on `Mc68000`).
    #[inline]
    pub const fn cache_epoch(&self) -> u64 {
        match self {
            Self::Mc68000(_) => 0,
            Self::Mc68030(c) => c.cache_epoch(),
        }
    }

    /// Read `PC`.
    #[inline]
    pub const fn pc(&self) -> u32 {
        match self {
            Self::Mc68000(c) => c.pc,
            Self::Mc68030(c) => c.pc,
        }
    }

    /// Read `SR`.
    #[inline]
    pub const fn sr(&self) -> u16 {
        match self {
            Self::Mc68000(c) => c.sr,
            Self::Mc68030(c) => c.sr,
        }
    }

    /// Read `D0..=D7`.
    #[inline]
    pub const fn d(&self) -> &[u32; 8] {
        match self {
            Self::Mc68000(c) => &c.d,
            Self::Mc68030(c) => &c.d,
        }
    }

    /// Read `A0..=A7`.
    #[inline]
    pub const fn a(&self) -> &[u32; 8] {
        match self {
            Self::Mc68000(c) => &c.a,
            Self::Mc68030(c) => &c.a,
        }
    }

    /// Total elapsed cycles.
    #[inline]
    pub const fn total_cycles(&self) -> u64 {
        match self {
            Self::Mc68000(c) => c.total_cycles,
            Self::Mc68030(c) => c.total_cycles,
        }
    }

    /// Disassemble the instruction at the current `PC`.
    #[inline]
    pub fn disassemble<B: BusM68k>(&self, bus: &B) -> crate::DisassembledInstruction {
        match self {
            Self::Mc68000(c) => crate::disassemble(c, bus),
            Self::Mc68030(c) => crate::disassemble(c, bus),
        }
    }
}

/// Zero-`dyn` runtime-selectable Motorola 68000 / MC68020 CPU core enum (no PMMU, no FPU).
///
/// Ideal for Commodore Amiga 500 (MC68000) & Amiga 1200 AGA (MC68020 / MC68EC020): every
/// `step` and `run_cycles` call dispatches statically into `CpuM68k<Mc68000>` or
/// `CpuM68k<Mc68020>`, dead-code-eliminating all MC68030 PMMU/FPU logic from lean `.wasm`
/// builds while leaving [`CpuM68kCore`] (`Mc68000` / `Mc68030`) untouched.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum CpuM68k020Core {
    Mc68000(CpuM68k<Mc68000>),
    Mc68020(CpuM68k<Mc68020>),
}

impl Default for CpuM68k020Core {
    fn default() -> Self {
        Self::new_68000()
    }
}

impl CpuM68k020Core {
    /// Construct a Motorola MC68000 core (Amiga 500 OCS/ECS).
    pub const fn new_68000() -> Self {
        Self::Mc68000(CpuM68k::new())
    }

    /// Construct a Motorola MC68020 / MC68EC020 core (Amiga 1200 AGA).
    pub const fn new_68020() -> Self {
        Self::Mc68020(CpuM68k::new_68020())
    }

    /// Returns `true` when running the MC68020 profile (`false` for MC68000).
    #[inline]
    pub const fn is_68020(&self) -> bool {
        matches!(self, Self::Mc68020(_))
    }

    /// Reset the underlying CPU core.
    #[inline]
    pub fn reset<B: BusM68k>(&mut self, bus: &mut B) {
        match self {
            Self::Mc68000(c) => c.reset(bus),
            Self::Mc68020(c) => c.reset(bus),
        }
    }

    /// Execute one instruction on the active CPU core.
    #[inline]
    pub fn step<B: BusM68k>(&mut self, bus: &mut B) -> u32 {
        match self {
            Self::Mc68000(c) => c.step(bus),
            Self::Mc68020(c) => c.step(bus),
        }
    }

    /// Execute until at least `target_cycles` have elapsed or `bus.should_yield()` returns `true`.
    #[inline]
    pub fn run_cycles<B: BusM68k>(&mut self, bus: &mut B, target_cycles: u32) -> u32 {
        match self {
            Self::Mc68000(c) => c.run_cycles(bus, target_cycles),
            Self::Mc68020(c) => c.run_cycles(bus, target_cycles),
        }
    }

    /// Capture a guest-only [`M68kSaveState`] snapshot.
    #[inline]
    pub fn save_state(&self) -> M68kSaveState {
        match self {
            Self::Mc68000(c) => c.save_state(),
            Self::Mc68020(c) => c.save_state(),
        }
    }

    /// Restore state from a guest-only [`M68kSaveState`] snapshot.
    #[inline]
    pub fn load_state(&mut self, state: &M68kSaveState) {
        match self {
            Self::Mc68000(c) => c.load_state(state),
            Self::Mc68020(c) => c.load_state(state),
        }
    }

    /// Current I-cache invalidation epoch (always 0 on `Mc68000`).
    #[inline]
    pub const fn cache_epoch(&self) -> u64 {
        match self {
            Self::Mc68000(_) => 0,
            Self::Mc68020(c) => c.cache_epoch(),
        }
    }

    /// Read `PC`.
    #[inline]
    pub const fn pc(&self) -> u32 {
        match self {
            Self::Mc68000(c) => c.pc,
            Self::Mc68020(c) => c.pc,
        }
    }

    /// Read `SR`.
    #[inline]
    pub const fn sr(&self) -> u16 {
        match self {
            Self::Mc68000(c) => c.sr,
            Self::Mc68020(c) => c.sr,
        }
    }

    /// Update `SR`, automatically swapping stack pointers.
    #[inline]
    pub fn set_sr(&mut self, new_sr: u16) {
        match self {
            Self::Mc68000(c) => c.set_sr(new_sr),
            Self::Mc68020(c) => c.set_sr(new_sr),
        }
    }

    /// Read `D0..=D7`.
    #[inline]
    pub const fn d(&self) -> &[u32; 8] {
        match self {
            Self::Mc68000(c) => &c.d,
            Self::Mc68020(c) => &c.d,
        }
    }

    /// Read `A0..=A7`.
    #[inline]
    pub const fn a(&self) -> &[u32; 8] {
        match self {
            Self::Mc68000(c) => &c.a,
            Self::Mc68020(c) => &c.a,
        }
    }

    /// Read User Stack Pointer (`USP`).
    #[inline]
    pub const fn usp(&self) -> u32 {
        match self {
            Self::Mc68000(c) => c.usp(),
            Self::Mc68020(c) => c.usp(),
        }
    }

    /// Read Supervisor / Interrupt Stack Pointer (`SSP` / `ISP`).
    #[inline]
    pub const fn ssp(&self) -> u32 {
        match self {
            Self::Mc68000(c) => c.ssp(),
            Self::Mc68020(c) => c.ssp(),
        }
    }

    /// Read Vector Base Register (`VBR`; always 0 on `Mc68000`).
    #[inline]
    pub const fn vbr(&self) -> u32 {
        match self {
            Self::Mc68000(_) => 0,
            Self::Mc68020(c) => c.vbr,
        }
    }

    /// Read Cache Control Register (`CACR`; always 0 on `Mc68000`).
    #[inline]
    pub const fn cacr(&self) -> u32 {
        match self {
            Self::Mc68000(_) => 0,
            Self::Mc68020(c) => c.cacr,
        }
    }

    /// Set `PC` and immediately refill the 2-word prefetch queue.
    #[inline]
    pub fn set_pc_and_prefetch<B: BusM68k>(
        &mut self,
        bus: &mut B,
        pc: u32,
    ) -> Result<(), AddressError> {
        match self {
            Self::Mc68000(c) => c.set_pc_and_prefetch(bus, pc),
            Self::Mc68020(c) => c.set_pc_and_prefetch(bus, pc),
        }
    }

    /// Total elapsed cycles.
    #[inline]
    pub const fn total_cycles(&self) -> u64 {
        match self {
            Self::Mc68000(c) => c.total_cycles,
            Self::Mc68020(c) => c.total_cycles,
        }
    }

    /// Disassemble the instruction at the current `PC`.
    #[inline]
    pub fn disassemble<B: BusM68k>(&self, bus: &B) -> crate::DisassembledInstruction {
        match self {
            Self::Mc68000(c) => crate::disassemble(c, bus),
            Self::Mc68020(c) => crate::disassemble(c, bus),
        }
    }
}
