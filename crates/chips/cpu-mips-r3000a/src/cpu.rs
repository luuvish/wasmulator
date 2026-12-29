// SPDX-License-Identifier: MIT
//! PS1 / PSX MIPS I R3000A architectural state, COP0 System Control Coprocessor,
//! and 4 KiB direct-mapped Instruction Cache.

use crate::exec::execute_op;
use crate::gte::GteState;
use crate::ir::{decode_r3000a, ExecResult};
use crate::BusR3000a;

/// Number of cache lines in the R3000A 4 KiB direct-mapped instruction cache (`256`).
pub const ICACHE_LINES: usize = 256;

/// Number of 32-bit instruction words per cache line (`4` words = `16` bytes).
pub const ICACHE_LINE_WORDS: usize = 4;

/// Convert a 32-bit R3000A virtual address into a physical address.
///
/// - `KUSEG` (`0x0000_0000..=0x7FFF_FFFF`): identity-mapped
/// - `KSEG0` (`0x8000_0000..=0x9FFF_FFFF`): clears bit 31 (`0x0000_0000..=0x1FFF_FFFF`)
/// - `KSEG1` (`0xA000_0000..=0xBFFF_FFFF`): clears bits 31..29 (`0x0000_0000..=0x1FFF_FFFF`)
/// - `KSEG2` (`0xC000_0000..=0xFFFF_FFFF`): identity-mapped (internal cache control)
#[inline(always)]
pub const fn virtual_to_physical(vaddr: u32) -> u32 {
    const REGION_MASK: [u32; 8] = [
        0xFFFF_FFFF,
        0xFFFF_FFFF,
        0xFFFF_FFFF,
        0xFFFF_FFFF,
        0x7FFF_FFFF,
        0x1FFF_FFFF,
        0xFFFF_FFFF,
        0xFFFF_FFFF,
    ];
    vaddr & REGION_MASK[(vaddr >> 29) as usize]
}

/// True if `vaddr` resides in a cacheable segment (`KUSEG` or `KSEG0`: `< 0xA000_0000`).
#[inline(always)]
pub const fn is_cached_segment(vaddr: u32) -> bool {
    vaddr < 0xA000_0000
}

/// COP0 register indices and bitfield masks for the PS1 R3000A.
pub mod cop0 {
    /// COP0 register numbers (`MFC0` / `MTC0` `rd`).
    pub mod reg {
        /// Breakpoint on execute (`PC`).
        pub const BPC: u8 = 3;
        /// Breakpoint on data access.
        pub const BDA: u8 = 5;
        /// Randomly memorized jump target (`TAR` / `JUMPDEST`).
        pub const JUMPDEST: u8 = 6;
        /// Breakpoint control register.
        pub const DCIC: u8 = 7;
        /// Bad virtual address on `AdEL` / `AdES`.
        pub const BAD_VADDR: u8 = 8;
        /// Data access breakpoint mask.
        pub const BDAM: u8 = 9;
        /// Execute breakpoint mask.
        pub const BPCM: u8 = 11;
        /// Status register (`SR`).
        pub const SR: u8 = 12;
        /// Cause register (`CAUSE`).
        pub const CAUSE: u8 = 13;
        /// Exception Program Counter (`EPC`).
        pub const EPC: u8 = 14;
        /// Processor Revision Identifier (`PRId` = `0x0000_0002`).
        pub const PRID: u8 = 15;
    }

    /// COP0 Status Register (`SR`, reg 12) bit masks.
    pub mod sr {
        /// Current Interrupt Enable (`IEc`, bit 0).
        pub const IEC: u32 = 1 << 0;
        /// Current Kernel/User mode (`KUc`, bit 1: `0` = Kernel, `1` = User).
        pub const KUC: u32 = 1 << 1;
        /// Previous Interrupt Enable (`IEp`, bit 2).
        pub const IEP: u32 = 1 << 2;
        /// Previous Kernel/User mode (`KUp`, bit 3).
        pub const KUP: u32 = 1 << 3;
        /// Old Interrupt Enable (`IEo`, bit 4).
        pub const IEO: u32 = 1 << 4;
        /// Old Kernel/User mode (`KUo`, bit 5).
        pub const KUO: u32 = 1 << 5;
        /// Interrupt mask field `IM[7:0]` (bits 15..=8).
        pub const IM_MASK: u32 = 0x0000_FF00;
        /// Software interrupt 0 mask (`IM0`, bit 8).
        pub const IM0: u32 = 1 << 8;
        /// Software interrupt 1 mask (`IM1`, bit 9).
        pub const IM1: u32 = 1 << 9;
        /// Hardware external IRQ mask (`IM2`, bit 10).
        pub const IM2: u32 = 1 << 10;
        /// Isolate Cache (`IsC`, bit 16): redirects data loads/stores to I-Cache.
        pub const ISC: u32 = 1 << 16;
        /// Swap Caches (`SwC`, bit 17).
        pub const SWC: u32 = 1 << 17;
        /// Cache Parity Zero (`PZ`, bit 18).
        pub const PZ: u32 = 1 << 18;
        /// Cache Miss (`CM`, bit 19).
        pub const CM: u32 = 1 << 19;
        /// Cache Parity Error (`PE`, bit 20).
        pub const PE: u32 = 1 << 20;
        /// TLB Shutdown (`TS`, bit 21).
        pub const TS: u32 = 1 << 21;
        /// Boot Exception Vectors (`BEV`, bit 22: `0` = `0x8000_0080`, `1` = `0xBFC0_0180`).
        pub const BEV: u32 = 1 << 22;
        /// COP0 usable in User mode (`CU0`, bit 28).
        pub const CU0: u32 = 1 << 28;
        /// COP1 usable (`CU1`, bit 29).
        pub const CU1: u32 = 1 << 29;
        /// COP2 (GTE) usable (`CU2`, bit 30).
        pub const CU2: u32 = 1 << 30;
        /// COP3 usable (`CU3`, bit 31).
        pub const CU3: u32 = 1 << 31;
        /// Writable bits of `SR` on the PS1 R3000A.
        pub const WRITE_MASK: u32 = 0xF07F_FF3F;
    }

    /// COP0 Cause Register (`CAUSE`, reg 13) bit masks.
    pub mod cause {
        /// Exception code field (`ExcCode[4:0]`, bits 6..=2).
        pub const EXC_CODE_MASK: u32 = 0x0000_007C;
        /// Pending interrupt bits `IP[7:0]` (bits 15..=8).
        pub const IP_MASK: u32 = 0x0000_FF00;
        /// Writable software interrupt pending bits `IP[1:0]` (bits 9..=8).
        pub const IP_SW_MASK: u32 = 0x0000_0300;
        /// External hardware IRQ pending bit (`IP2`, bit 10).
        pub const IP2: u32 = 1 << 10;
        /// Coprocessor Error number (`CE[1:0]`, bits 29..=28).
        pub const CE_MASK: u32 = 0x3000_0000;
        /// Branch Taken in delay slot (`BT`, bit 30).
        pub const BT: u32 = 1 << 30;
        /// Branch Delay slot (`BD`, bit 31).
        pub const BD: u32 = 1 << 31;
        /// Writable bits via `MTC0` (`IP[1:0]`).
        pub const WRITE_MASK: u32 = IP_SW_MASK;
    }

    /// COP0 Debug & Cache Invalidate Control (`DCIC`, reg 7) bit masks.
    pub mod dcic {
        /// Any breakpoint hit status (bit 0).
        pub const ANY: u32 = 1 << 0;
        /// `BPC` execute breakpoint hit status (bit 1).
        pub const PC_HIT: u32 = 1 << 1;
        /// `BDA` data breakpoint hit status (bit 2).
        pub const DA_HIT: u32 = 1 << 2;
        /// `BDA` data read breakpoint hit status (bit 3).
        pub const DAR_HIT: u32 = 1 << 3;
        /// `BDA` data write breakpoint hit status (bit 4).
        pub const DAW_HIT: u32 = 1 << 4;
        /// Super-master enable 1 (bit 23).
        pub const SUPER_EN1: u32 = 1 << 23;
        /// Execute breakpoint (`BPC`) enable (bit 24).
        pub const PC_EN: u32 = 1 << 24;
        /// Data access breakpoint (`BDA`) enable (bit 25).
        pub const DA_EN: u32 = 1 << 25;
        /// Data read breakpoint enable (bit 26).
        pub const DAR_EN: u32 = 1 << 26;
        /// Data write breakpoint enable (bit 27).
        pub const DAW_EN: u32 = 1 << 27;
        /// User-mode breakpoint enable (bit 29).
        pub const USER_EN: u32 = 1 << 29;
        /// Kernel-mode breakpoint enable (bit 30).
        pub const KERN_EN: u32 = 1 << 30;
        /// Super-master enable 2 (bit 31).
        pub const SUPER_EN2: u32 = 1 << 31;
        /// Writable `DCIC` mask.
        pub const WRITE_MASK: u32 = 0xFF80_003F;
    }
}

/// MIPS I R3000A architectural exception codes (`CAUSE.ExcCode[4:0]`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum ExceptionCode {
    /// External or software interrupt (`0`).
    Interrupt = 0,
    /// Address error on instruction fetch or data load (`4`, `AdEL`).
    AddressErrorLoad = 4,
    /// Address error on data store (`5`, `AdES`).
    AddressErrorStore = 5,
    /// Bus error on instruction fetch (`6`, `IBE`).
    BusErrorFetch = 6,
    /// Bus error on data load/store (`7`, `DBE`).
    BusErrorData = 7,
    /// `SYSCALL` instruction (`8`, `Sys`).
    Syscall = 8,
    /// `BREAK` instruction or `DCIC` hardware debug breakpoint (`9`, `Bp`).
    Breakpoint = 9,
    /// Reserved / illegal instruction (`10`, `RI`).
    ReservedInstruction = 10,
    /// Coprocessor unusable (`11`, `CpU`).
    CoprocessorUnusable = 11,
    /// Signed arithmetic overflow on `ADD`/`ADDI`/`SUB` (`12`, `Ov`).
    Overflow = 12,
}

/// Architectural context describing a raised R3000A exception.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ExceptionContext {
    /// Virtual address of the faulting (or interrupted) instruction.
    pub fault_pc: u32,
    /// True if `fault_pc` lies in a branch delay slot (`CAUSE.BD = 1`, `EPC = fault_pc - 4`).
    pub in_delay_slot: bool,
    /// True if the preceding branch was taken (`CAUSE.BT = 1`, `JUMPDEST = jumpdest`).
    pub branch_taken: bool,
    /// Branch target address recorded into `COP0.JUMPDEST` when `in_delay_slot && branch_taken`.
    pub jumpdest: u32,
    /// Coprocessor number (`0..=3`) recorded into `CAUSE.CE`.
    pub ce: u8,
    /// True for `DCIC` hardware debug breakpoints (`0x8000_0040`/`0xBFC0_0140`), false for general vector.
    pub is_debug_break: bool,
}

/// Pure guest-only PS1 R3000A COP0 System Control Coprocessor state.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Cop0State {
    /// `BPC` (reg 3): breakpoint on execute (`PC`).
    pub bpc: u32,
    /// `BDA` (reg 5): breakpoint on data access.
    pub bda: u32,
    /// `JUMPDEST` / `TAR` (reg 6): target address memorized on exception in taken delay slot.
    pub jumpdest: u32,
    /// `DCIC` (reg 7): hardware breakpoint control & status.
    pub dcic: u32,
    /// `BadVAddr` (reg 8): faulting virtual address on `AdEL`/`AdES`.
    pub bad_vaddr: u32,
    /// `BDAM` (reg 9): data access breakpoint mask.
    pub bdam: u32,
    /// `BPCM` (reg 11): execute breakpoint mask.
    pub bpcm: u32,
    /// `SR` (reg 12): Status Register.
    pub sr: u32,
    /// `CAUSE` (reg 13): Exception Cause Register.
    pub cause: u32,
    /// `EPC` (reg 14): Exception Program Counter.
    pub epc: u32,
    /// `PRId` (reg 15): Processor ID (`0x0000_0002`).
    pub prid: u32,
}

impl Default for Cop0State {
    fn default() -> Self {
        Self::new()
    }
}

impl Cop0State {
    /// PS1 R3000A Processor Revision ID (`0x0000_0002`).
    pub const DEFAULT_PRID: u32 = 0x0000_0002;
    /// Default reset `SR` (`BEV = 1`, `IEc = 0`, `KUc = 0`).
    pub const DEFAULT_SR: u32 = cop0::sr::BEV;
    /// General exception vector when `SR.BEV == 0`.
    pub const VECTOR_GENERAL_RAM: u32 = 0x8000_0080;
    /// General exception vector when `SR.BEV == 1`.
    pub const VECTOR_GENERAL_BIOS: u32 = 0xBFC0_0180;
    /// Debug breakpoint (`DCIC`) exception vector when `SR.BEV == 0`.
    pub const VECTOR_BREAK_RAM: u32 = 0x8000_0040;
    /// Debug breakpoint (`DCIC`) exception vector when `SR.BEV == 1`.
    pub const VECTOR_BREAK_BIOS: u32 = 0xBFC0_0140;

    /// Construct deterministic reset COP0 state.
    pub const fn new() -> Self {
        Self {
            bpc: 0,
            bda: 0,
            jumpdest: 0,
            dcic: 0,
            bad_vaddr: 0,
            bdam: 0,
            bpcm: 0,
            sr: Self::DEFAULT_SR,
            cause: 0,
            epc: 0,
            prid: Self::DEFAULT_PRID,
        }
    }

    /// Reset COP0 to power-on state.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Read COP0 register `rd` (`MFC0`).
    #[inline]
    pub const fn read(&self, rd: u8) -> u32 {
        match rd & 0x1F {
            cop0::reg::BPC => self.bpc,
            cop0::reg::BDA => self.bda,
            cop0::reg::JUMPDEST => self.jumpdest,
            cop0::reg::DCIC => self.dcic,
            cop0::reg::BAD_VADDR => self.bad_vaddr,
            cop0::reg::BDAM => self.bdam,
            cop0::reg::BPCM => self.bpcm,
            cop0::reg::SR => self.sr,
            cop0::reg::CAUSE => self.cause,
            cop0::reg::EPC => self.epc,
            cop0::reg::PRID => self.prid,
            _ => 0,
        }
    }

    /// Write COP0 register `rd` (`MTC0`).
    #[inline]
    pub fn write(&mut self, rd: u8, val: u32) {
        match rd & 0x1F {
            cop0::reg::BPC => self.bpc = val,
            cop0::reg::BDA => self.bda = val,
            cop0::reg::DCIC => self.dcic = val & cop0::dcic::WRITE_MASK,
            cop0::reg::BDAM => self.bdam = val,
            cop0::reg::BPCM => self.bpcm = val,
            cop0::reg::SR => self.sr = val & cop0::sr::WRITE_MASK,
            cop0::reg::CAUSE => {
                self.cause =
                    (self.cause & !cop0::cause::WRITE_MASK) | (val & cop0::cause::WRITE_MASK);
            }
            // JUMPDEST, BadVAddr, EPC, PRId and unimplemented regs are read-only via MTC0.
            _ => {}
        }
    }

    /// True if executing in User mode (`SR.KUc == 1`).
    #[inline(always)]
    pub const fn in_user_mode(&self) -> bool {
        (self.sr & cop0::sr::KUC) != 0
    }

    /// True if cache isolation is active (`SR.IsC == 1`).
    #[inline(always)]
    pub const fn is_cache_isolated(&self) -> bool {
        (self.sr & cop0::sr::ISC) != 0
    }

    /// True if COP0 instructions are permitted in the current privilege mode.
    #[inline(always)]
    pub const fn cop0_usable(&self) -> bool {
        !self.in_user_mode() || (self.sr & cop0::sr::CU0) != 0
    }

    /// True if COP2 (GTE) instructions are permitted (`SR.CU2 == 1`).
    #[inline(always)]
    pub const fn cop2_usable(&self) -> bool {
        (self.sr & cop0::sr::CU2) != 0
    }

    /// Synchronize external hardware interrupt bit `CAUSE.IP2` from `irq_pending`.
    #[inline(always)]
    pub fn update_irq_line(&mut self, irq_pending: bool) {
        if irq_pending {
            self.cause |= cop0::cause::IP2;
        } else {
            self.cause &= !cop0::cause::IP2;
        }
    }

    /// True if an unmasked software or external hardware interrupt is pending.
    #[inline(always)]
    pub const fn interrupt_pending(&self, irq_pending: bool) -> bool {
        if (self.sr & cop0::sr::IEC) == 0 {
            return false;
        }
        let ip =
            (self.cause & cop0::cause::IP_SW_MASK) | if irq_pending { cop0::cause::IP2 } else { 0 };
        (self.sr & ip & cop0::sr::IM_MASK) != 0
    }

    /// Execute `RFE` (Return From Exception): pops `IE`/`KU` stack right by 2 bits,
    /// preserving `KUo`/`IEo` in bits `5..=4`.
    #[inline(always)]
    pub fn rfe(&mut self) {
        self.sr = (self.sr & !0x0F) | ((self.sr >> 2) & 0x0F);
    }

    /// Compute the active exception vector address based on `SR.BEV`.
    #[inline(always)]
    pub const fn exception_vector(&self, is_debug_break: bool) -> u32 {
        let bev = (self.sr & cop0::sr::BEV) != 0;
        if is_debug_break {
            if bev {
                Self::VECTOR_BREAK_BIOS
            } else {
                Self::VECTOR_BREAK_RAM
            }
        } else if bev {
            Self::VECTOR_GENERAL_BIOS
        } else {
            Self::VECTOR_GENERAL_RAM
        }
    }

    /// Enter architectural R3000A exception, updating `SR`, `CAUSE`, `EPC`, and `JUMPDEST`.
    /// Returns the target exception vector PC.
    pub fn enter_exception(&mut self, code: ExceptionCode, ctx: ExceptionContext) -> u32 {
        // Push IE/KU stack left by 2 bits (entering Kernel mode with IEc = 0).
        self.sr = (self.sr & !0x3F) | ((self.sr << 2) & 0x3F);

        // Preserve IP bits (15..8); clear BD, BT, CE, ExcCode.
        let mut c = self.cause
            & !(cop0::cause::BD
                | cop0::cause::BT
                | cop0::cause::CE_MASK
                | cop0::cause::EXC_CODE_MASK);
        c |= (u32::from(code as u8) << 2) & cop0::cause::EXC_CODE_MASK;
        c |= u32::from(ctx.ce & 3) << 28;

        if ctx.in_delay_slot {
            c |= cop0::cause::BD;
            self.epc = ctx.fault_pc.wrapping_sub(4);
            if ctx.branch_taken {
                c |= cop0::cause::BT;
                self.jumpdest = ctx.jumpdest;
            }
        } else {
            self.epc = ctx.fault_pc;
        }
        self.cause = c;

        self.exception_vector(ctx.is_debug_break)
    }

    /// True if `DCIC` enables any breakpoint in the current privilege mode.
    #[inline(always)]
    const fn dcic_mode_enabled(&self) -> bool {
        let mode_bit = if self.in_user_mode() {
            cop0::dcic::USER_EN
        } else {
            cop0::dcic::KERN_EN
        };
        let req = cop0::dcic::SUPER_EN1 | cop0::dcic::SUPER_EN2 | mode_bit;
        (self.dcic & req) == req
    }

    /// Check `BPC` execute breakpoint against `pc`. Updates `DCIC` hit flags on match.
    #[inline]
    pub fn check_pc_breakpoint(&mut self, pc: u32) -> bool {
        if (self.dcic & cop0::dcic::PC_EN) == 0 || !self.dcic_mode_enabled() {
            return false;
        }
        if ((pc ^ self.bpc) & self.bpcm) == 0 {
            self.dcic |= cop0::dcic::ANY | cop0::dcic::PC_HIT;
            true
        } else {
            false
        }
    }

    /// Check `BDA` data access breakpoint against `addr`. Updates `DCIC` hit flags on match.
    #[inline]
    pub fn check_data_breakpoint(&mut self, addr: u32, is_write: bool) -> bool {
        let dir_en = if is_write {
            cop0::dcic::DAW_EN
        } else {
            cop0::dcic::DAR_EN
        };
        if (self.dcic & (cop0::dcic::DA_EN | dir_en)) != (cop0::dcic::DA_EN | dir_en)
            || !self.dcic_mode_enabled()
        {
            return false;
        }
        if ((addr ^ self.bda) & self.bdam) == 0 {
            let dir_hit = if is_write {
                cop0::dcic::DAW_HIT
            } else {
                cop0::dcic::DAR_HIT
            };
            self.dcic |= cop0::dcic::ANY | cop0::dcic::DA_HIT | dir_hit;
            true
        } else {
            false
        }
    }
}

/// One 16-byte line of the R3000A 4 KiB direct-mapped Instruction Cache.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ICacheLine {
    /// Physical address tag (`phys_addr & 0xFFFF_F000`).
    pub tag: u32,
    /// Per-word valid bitmask (`bits 0..=3` correspond to `words[0..=3]`).
    pub valid_mask: u8,
    /// Four 32-bit cached instruction words.
    pub words: [u32; ICACHE_LINE_WORDS],
}

impl ICacheLine {
    /// Construct an invalidated empty cache line.
    #[inline]
    pub const fn empty() -> Self {
        Self {
            tag: 0,
            valid_mask: 0,
            words: [0; ICACHE_LINE_WORDS],
        }
    }

    /// True if word `word_idx` (`0..=3`) is valid and matches `tag`.
    #[inline(always)]
    pub const fn is_hit(&self, tag: u32, word_idx: usize) -> bool {
        self.tag == tag && (self.valid_mask & (1u8 << word_idx)) != 0
    }
}

/// PS1 R3000A 4 KiB direct-mapped Instruction Cache (`256` lines × `4` words).
///
/// Stored as `[[ICacheLine; 16]; 16]` for contiguous memory layout and zero-`alloc`
/// `serde` SaveState derivation.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ICache {
    lines: [[ICacheLine; 16]; 16],
    hits: u64,
    misses: u64,
}

impl Default for ICache {
    fn default() -> Self {
        Self::new()
    }
}

impl ICache {
    /// Construct an empty invalidated 4 KiB instruction cache.
    pub const fn new() -> Self {
        Self {
            lines: [[ICacheLine::empty(); 16]; 16],
            hits: 0,
            misses: 0,
        }
    }

    /// Invalidate every line in the instruction cache.
    pub fn invalidate_all(&mut self) {
        for group in self.lines.iter_mut() {
            for line in group.iter_mut() {
                line.valid_mask = 0;
            }
        }
    }

    /// Reset all lines and hit/miss statistics.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Total cache hits observed.
    #[inline]
    pub const fn hits(&self) -> u64 {
        self.hits
    }

    /// Total cache misses observed.
    #[inline]
    pub const fn misses(&self) -> u64 {
        self.misses
    }

    /// Record `n` verified I-Cache hits (used by [`crate::DecodedBlockCache`] when a block's
    /// cached words are provably resident in the hardware I-Cache).
    #[inline(always)]
    pub(crate) fn add_hits(&mut self, n: u64) {
        self.hits = self.hits.wrapping_add(n);
    }

    /// Fast single-word hit check for verifying a line has not been invalidated directly.
    #[inline(always)]
    pub(crate) const fn is_hit_fast(&self, vaddr: u32) -> bool {
        let phys = virtual_to_physical(vaddr);
        let tag = phys & 0xFFFF_F000;
        let line_idx = ((phys >> 4) & 0xFF) as usize;
        let word_idx = ((phys >> 2) & 0x3) as usize;
        self.line(line_idx).is_hit(tag, word_idx)
    }

    /// Inspect cache line `index` (`0..256`).
    #[inline]
    pub const fn line(&self, index: usize) -> &ICacheLine {
        let i = index & 0xFF;
        &self.lines[i >> 4][i & 0xF]
    }

    /// Mutably inspect cache line `index` (`0..256`).
    #[inline]
    pub fn line_mut(&mut self, index: usize) -> &mut ICacheLine {
        let i = index & 0xFF;
        &mut self.lines[i >> 4][i & 0xF]
    }

    /// Side-effect-free peek into the I-Cache for virtual address `vaddr`.
    /// Returns `Some(word)` on a valid hit, or `None` on a miss.
    #[inline]
    pub const fn peek(&self, vaddr: u32) -> Option<u32> {
        let phys = virtual_to_physical(vaddr);
        let tag = phys & 0xFFFF_F000;
        let line_idx = ((phys >> 4) & 0xFF) as usize;
        let word_idx = ((phys >> 2) & 0x3) as usize;
        let line = self.line(line_idx);
        if line.is_hit(tag, word_idx) {
            Some(line.words[word_idx])
        } else {
            None
        }
    }

    /// Fetch instruction word at cached address `vaddr`, refilling words
    /// `word_idx..4` from `bus.fetch32` on a miss (matching R3000A critical-word-first
    /// line refill without filling words preceding `word_idx`).
    ///
    /// Returns `(word, refill_words)` where `refill_words == 0` on a hit and
    /// `1..=4` on a miss.
    #[inline]
    pub fn fetch<B: BusR3000a>(&mut self, vaddr: u32, bus: &mut B) -> (u32, u32) {
        let phys = virtual_to_physical(vaddr);
        let tag = phys & 0xFFFF_F000;
        let line_idx = ((phys >> 4) & 0xFF) as usize;
        let word_idx = ((phys >> 2) & 0x3) as usize;

        let line = self.line_mut(line_idx);
        if line.is_hit(tag, word_idx) {
            let word = line.words[word_idx];
            self.hits = self.hits.wrapping_add(1);
            return (word, 0);
        }

        // Miss: if tag differs, clear valid bits for preceding words; refill word_idx..4.
        if line.tag != tag {
            line.tag = tag;
            line.valid_mask = 0;
        }
        let base_vaddr = vaddr & !0xF;
        let mut refill_count = 0u32;
        let mut w = word_idx;
        while w < ICACHE_LINE_WORDS {
            let fetch_addr = base_vaddr | ((w as u32) << 2);
            line.words[w] = bus.fetch32(fetch_addr);
            line.valid_mask |= 1u8 << w;
            refill_count += 1;
            w += 1;
        }
        let word = line.words[word_idx];
        self.misses = self.misses.wrapping_add(1);
        (word, refill_count)
    }

    /// Read from the I-Cache while `SR.IsC == 1`.
    #[inline]
    pub const fn read_isolated(&self, vaddr: u32, tag_test_mode: bool) -> u32 {
        let phys = virtual_to_physical(vaddr);
        let line_idx = ((phys >> 4) & 0xFF) as usize;
        let word_idx = ((phys >> 2) & 0x3) as usize;
        let line = self.line(line_idx);
        if tag_test_mode {
            line.tag | (line.valid_mask as u32)
        } else {
            line.words[word_idx]
        }
    }

    /// Write to the I-Cache while `SR.IsC == 1`.
    ///
    /// - In tag-test mode (`0xFFFE_0130` bit 2 = 1): invalidates the cache line
    ///   (`valid_mask = 0`) and updates `line.tag`.
    /// - In data mode (`tag_test_mode = false`): writes the masked data word into
    ///   `line.words[word_idx]` and invalidates the line (`valid_mask = 0`),
    ///   supporting both BIOS `FlushCache` loops and direct I-Cache read-back tests.
    #[inline]
    pub fn write_isolated(&mut self, vaddr: u32, val: u32, mask: u32, tag_test_mode: bool) {
        let phys = virtual_to_physical(vaddr);
        let line_idx = ((phys >> 4) & 0xFF) as usize;
        let word_idx = ((phys >> 2) & 0x3) as usize;
        let line = self.line_mut(line_idx);
        if tag_test_mode {
            line.valid_mask = 0;
            line.tag = if val == 0 { 0 } else { phys & 0xFFFF_F000 };
        } else {
            line.words[word_idx] = (line.words[word_idx] & !mask) | (val & mask);
            line.valid_mask = 0;
        }
    }
}

/// Pure guest-only PS1 MIPS I R3000A architectural state.
///
/// Serialized directly by `serde` SaveStates (never contains host decoded block caches).
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct R3000aState {
    /// 32 general-purpose registers (`gpr[0]` is hardwired to `0`).
    pub gpr: [u32; 32],
    /// Current instruction Program Counter (`PC`).
    pub pc: u32,
    /// Next Program Counter (equals `pc + 4` normally, or branch target when `in_delay_slot`).
    pub next_pc: u32,
    /// True if the instruction at `pc` is executing in a branch delay slot (even if not taken).
    pub in_delay_slot: bool,
    /// True if the branch preceding the current delay slot was taken (`CAUSE.BT`).
    pub branch_taken: bool,
    /// Pending 1-instruction load-delay destination GPR (`0` = none).
    pub load_delay_reg: u8,
    /// Pending 1-instruction load-delay value.
    pub load_delay_val: u32,
    /// Multiply/divide `HI` register.
    pub hi: u32,
    /// Multiply/divide `LO` register.
    pub lo: u32,
    /// Total elapsed CPU cycles.
    pub cycles: u64,
    /// COP0 System Control Coprocessor state.
    pub cop0: Cop0State,
    /// 4 KiB direct-mapped Instruction Cache.
    pub icache: ICache,
    /// Instruction cache enabled flag (controlled by PSX `0xFFFE_0130` bit 11; default `true`).
    pub icache_enabled: bool,
    /// Instruction cache tag-test mode flag (controlled by PSX `0xFFFE_0130` bit 2; default `false`).
    pub tag_test_mode: bool,
    /// Monotonic counter incremented whenever I-Cache isolation writes or cache control changes occur.
    pub icache_epoch: u32,
    /// COP2 Geometry Transformation Engine (GTE) + optional PGXP side-channel.
    pub gte: GteState,
}

impl Default for R3000aState {
    fn default() -> Self {
        Self::new()
    }
}

impl R3000aState {
    /// PS1 R3000A hardware reset vector (`0xBFC0_0000`, KSEG1 BIOS ROM).
    pub const RESET_PC: u32 = 0xBFC0_0000;

    /// Construct deterministic reset R3000A CPU state.
    pub const fn new() -> Self {
        Self {
            gpr: [0; 32],
            pc: Self::RESET_PC,
            next_pc: Self::RESET_PC.wrapping_add(4),
            in_delay_slot: false,
            branch_taken: false,
            load_delay_reg: 0,
            load_delay_val: 0,
            hi: 0,
            lo: 0,
            cycles: 0,
            cop0: Cop0State::new(),
            icache: ICache::new(),
            icache_enabled: true,
            tag_test_mode: false,
            icache_epoch: 0,
            gte: GteState::new(),
        }
    }

    /// Reset CPU guest state to power-on values.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Read GPR `idx` (`$zero` always returns `0`).
    #[inline(always)]
    pub const fn read_gpr(&self, idx: u8) -> u32 {
        let i = (idx & 31) as usize;
        if i == 0 {
            0
        } else {
            self.gpr[i]
        }
    }

    /// Read the effective value of GPR `idx`, including any pending load-delay value.
    /// Useful for HLE BIOS handlers trapping right after a branch delay-slot load.
    #[inline(always)]
    pub const fn read_gpr_effective(&self, idx: u8) -> u32 {
        let r = idx & 31;
        if r == 0 {
            0
        } else if self.load_delay_reg == r {
            self.load_delay_val
        } else {
            self.gpr[r as usize]
        }
    }

    /// Write GPR `idx` directly (writes to `$zero` are ignored; cancels any pending
    /// load-delay targeting the same register).
    #[inline(always)]
    pub fn write_gpr(&mut self, idx: u8, val: u32) {
        let r = idx & 31;
        if r != 0 {
            self.gpr[r as usize] = val;
            if self.load_delay_reg == r {
                self.load_delay_reg = 0;
                self.load_delay_val = 0;
            }
        }
    }

    /// Commit any pending load-delay slot immediately into `gpr` and clear the latch.
    #[inline(always)]
    pub fn flush_load_delay(&mut self) {
        if self.load_delay_reg != 0 {
            self.gpr[(self.load_delay_reg & 31) as usize] = self.load_delay_val;
            self.load_delay_reg = 0;
            self.load_delay_val = 0;
        }
    }

    /// Jump directly to `new_pc`, clearing any pending branch delay slot.
    #[inline(always)]
    pub fn set_pc(&mut self, new_pc: u32) {
        self.pc = new_pc;
        self.next_pc = new_pc.wrapping_add(4);
        self.in_delay_slot = false;
        self.branch_taken = false;
    }

    /// Advance elapsed CPU cycles by `n`.
    #[inline(always)]
    pub fn advance_cycles(&mut self, n: u32) {
        self.cycles = self.cycles.wrapping_add(u64::from(n));
    }

    /// Apply a PSX Cache Control (`0xFFFE_0130`) register write.
    ///
    /// - Bit 2: `tag_test_mode`
    /// - Bit 11: `icache_enabled`
    #[inline]
    pub fn set_cache_control(&mut self, val: u32) {
        let new_tag_test = (val & (1 << 2)) != 0;
        let new_enabled = (val & (1 << 11)) != 0;
        if new_tag_test != self.tag_test_mode || new_enabled != self.icache_enabled {
            self.tag_test_mode = new_tag_test;
            self.icache_enabled = new_enabled;
            self.icache_epoch = self.icache_epoch.wrapping_add(1);
        }
    }

    /// Side-effect-free peek of the instruction word at `vaddr`, honoring the
    /// hardware I-Cache when `icache_enabled` and `is_cached_segment(vaddr)`.
    #[inline]
    pub fn peek_insn<B: BusR3000a>(&self, bus: &B, vaddr: u32) -> u32 {
        let aligned = vaddr & !3;
        if self.icache_enabled && is_cached_segment(aligned) {
            if let Some(word) = self.icache.peek(aligned) {
                return word;
            }
        }
        bus.peek32(aligned)
    }

    /// Fetch the 32-bit instruction word at aligned `vaddr`, returning `(raw_word, fetch_cycles)`.
    #[inline]
    pub(crate) fn fetch_insn<B: BusR3000a>(&mut self, bus: &mut B, vaddr: u32) -> (u32, u32) {
        if self.icache_enabled && is_cached_segment(vaddr) {
            let (word, refill_words) = self.icache.fetch(vaddr, bus);
            let cycles = if refill_words == 0 {
                1
            } else {
                1u32.saturating_add(bus.icache_miss_cycles(vaddr, refill_words))
            };
            (word, cycles)
        } else {
            let word = bus.fetch32(vaddr);
            (word, bus.fetch_cycles(vaddr))
        }
    }

    /// Raise an architectural COP0 exception and vector to `0x8000_0080`/`0xBFC0_0180`
    /// (or `0x8000_0040`/`0xBFC0_0140` for `DCIC` hardware breakpoints).
    #[inline]
    pub fn raise_exception(&mut self, code: ExceptionCode, ctx: ExceptionContext) {
        let vector = self.cop0.enter_exception(code, ctx);
        self.pc = vector;
        self.next_pc = vector.wrapping_add(4);
        self.in_delay_slot = false;
        self.branch_taken = false;
    }

    /// Enter `ExceptionCode::Interrupt` immediately, flushing any pending load-delay slot
    /// and advancing 1 cycle.
    #[cold]
    #[inline(never)]
    pub(crate) fn take_interrupt(&mut self) {
        self.flush_load_delay();
        let ctx = ExceptionContext {
            fault_pc: self.pc,
            in_delay_slot: self.in_delay_slot,
            branch_taken: self.branch_taken,
            jumpdest: self.next_pc,
            ce: 0,
            is_debug_break: false,
        };
        self.raise_exception(ExceptionCode::Interrupt, ctx);
        self.advance_cycles(1);
    }

    /// Check and service any pending unmasked software or external hardware interrupt.
    ///
    /// Synchronizes `CAUSE.IP2` with `bus.irq_pending()`. If an interrupt is taken,
    /// flushes any pending load-delay slot, enters `ExceptionCode::Interrupt` (with
    /// `CAUSE.BD` and `EPC = pc - 4` if currently inside a branch delay slot),
    /// advances 1 cycle, and returns `true`.
    #[inline]
    pub(crate) fn check_pending_interrupt<B: BusR3000a>(&mut self, bus: &mut B) -> bool {
        let irq = bus.irq_pending();
        self.cop0.update_irq_line(irq);
        if self.cop0.interrupt_pending(irq) {
            self.take_interrupt();
            true
        } else {
            false
        }
    }

    /// Check PC alignment, User-mode segment violation, and `DCIC` execute breakpoint
    /// before fetching the instruction at `self.pc`.
    ///
    /// Returns `Some(ExecResult)` if a pre-fetch exception was raised.
    #[inline]
    pub(crate) fn check_prefetch_faults(&mut self) -> Option<ExecResult> {
        let cur_pc = self.pc;
        if (cur_pc & 3) != 0 || (self.cop0.in_user_mode() && cur_pc >= 0x8000_0000) {
            self.flush_load_delay();
            self.cop0.bad_vaddr = cur_pc;
            let ctx = ExceptionContext {
                fault_pc: cur_pc,
                in_delay_slot: self.in_delay_slot,
                branch_taken: self.branch_taken,
                jumpdest: self.next_pc,
                ce: 0,
                is_debug_break: false,
            };
            self.raise_exception(ExceptionCode::AddressErrorLoad, ctx);
            self.advance_cycles(1);
            return Some(ExecResult::control(1, false));
        }

        if self.cop0.check_pc_breakpoint(cur_pc) {
            self.flush_load_delay();
            let ctx = ExceptionContext {
                fault_pc: cur_pc,
                in_delay_slot: self.in_delay_slot,
                branch_taken: self.branch_taken,
                jumpdest: self.next_pc,
                ce: 0,
                is_debug_break: true,
            };
            self.raise_exception(ExceptionCode::Breakpoint, ctx);
            self.advance_cycles(1);
            return Some(ExecResult::control(1, false));
        }

        None
    }

    /// Check `BusR3000a::on_pc_hook_with_state` when not inside a branch delay slot.
    /// Returns `Some(ExecResult)` if an HLE BIOS hook intercepted execution at `self.pc`.
    #[inline]
    pub(crate) fn check_pc_hook<B: BusR3000a>(&mut self, bus: &mut B) -> Option<ExecResult> {
        if !self.in_delay_slot {
            if let Some(yield_now) = bus.on_pc_hook_with_state(self.pc, self) {
                self.flush_load_delay();
                self.advance_cycles(1);
                return Some(ExecResult::control(1, yield_now));
            }
        }
        None
    }

    /// Execute one single instruction (or service a pending interrupt / PC hook)
    /// without consulting any decoded block cache.
    pub(crate) fn step_one<B: BusR3000a>(&mut self, bus: &mut B) -> ExecResult {
        if self.check_pending_interrupt(bus) {
            return ExecResult::control(1, false);
        }

        if let Some(fault) = self.check_prefetch_faults() {
            return fault;
        }

        if let Some(hooked) = self.check_pc_hook(bus) {
            return hooked;
        }

        let (raw, fetch_cycles) = self.fetch_insn(bus, self.pc);
        let op = decode_r3000a(raw);
        execute_op(self, bus, op, fetch_cycles)
    }
}
