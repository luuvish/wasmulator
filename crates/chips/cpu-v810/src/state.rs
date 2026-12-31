// SPDX-License-Identifier: MIT
//! Architectural guest state, system registers, 1 KiB direct-mapped Instruction Cache,
//! and exception/interrupt priority logic for the NEC V810 (NVC) 32-bit RISC CPU.

use crate::exec::execute_op;
use crate::ir::{decode_v810, is_32bit_opcode, ExecResult};
use crate::V810Bus;

/// Virtual Boy NEC V810 (NVC) nominal clock frequency (`20.0 MHz`).
pub const CPU_CLOCK_HZ: u32 = 20_000_000;

/// Number of cache lines in the NEC V810 1 KiB direct-mapped instruction cache (`128`).
pub const ICACHE_ENTRIES: usize = 128;

/// Bytes per NEC V810 instruction cache line (`8` bytes = two 32-bit subblocks).
pub const ICACHE_LINE_BYTES: usize = 8;

/// Total NEC V810 instruction cache capacity (`1024` bytes = `1 KiB`).
pub const ICACHE_SIZE_BYTES: usize = ICACHE_ENTRIES * ICACHE_LINE_BYTES;

/// Canonical NEC V810 general-purpose register indices (`r0..r31`).
pub mod reg {
    /// Hardwired zero register (`r0`).
    pub const ZERO: usize = 0;
    pub const R0: usize = 0;
    pub const R1: usize = 1;
    /// Handler stack pointer (`r2`).
    pub const HP: usize = 2;
    pub const R2: usize = 2;
    /// Stack pointer (`r3`).
    pub const SP: usize = 3;
    pub const R3: usize = 3;
    /// Global pointer (`r4`).
    pub const GP: usize = 4;
    pub const R4: usize = 4;
    /// Text pointer (`r5`).
    pub const TP: usize = 5;
    pub const R5: usize = 5;
    pub const R6: usize = 6;
    pub const R7: usize = 7;
    pub const R8: usize = 8;
    pub const R9: usize = 9;
    pub const R10: usize = 10;
    pub const R11: usize = 11;
    pub const R12: usize = 12;
    pub const R13: usize = 13;
    pub const R14: usize = 14;
    pub const R15: usize = 15;
    pub const R16: usize = 16;
    pub const R17: usize = 17;
    pub const R18: usize = 18;
    pub const R19: usize = 19;
    pub const R20: usize = 20;
    pub const R21: usize = 21;
    pub const R22: usize = 22;
    pub const R23: usize = 23;
    pub const R24: usize = 24;
    pub const R25: usize = 25;
    /// Bitstring destination bit offset (`r26`).
    pub const R26: usize = 26;
    /// Bitstring source bit offset (`r27`).
    pub const R27: usize = 27;
    /// Bitstring bit length (`r28`).
    pub const R28: usize = 28;
    /// Bitstring destination word address / search skip count (`r29`).
    pub const R29: usize = 29;
    /// Bitstring source word address / multiply high word / divide remainder (`r30`).
    pub const R30: usize = 30;
    /// Link pointer (`r31`, written by `JAL`).
    pub const LP: usize = 31;
    pub const R31: usize = 31;
}

/// NEC V810 System Register indices (`LDSR reg2, regID` / `STSR regID, reg2`).
pub mod sys_reg {
    /// Exception / Interrupt Program Counter (`0`).
    pub const EIPC: u8 = 0;
    /// Exception / Interrupt Program Status Word (`1`).
    pub const EIPSW: u8 = 1;
    /// Fatal / Duplexed Exception / NMI Program Counter (`2`).
    pub const FEPC: u8 = 2;
    /// Fatal / Duplexed Exception / NMI Program Status Word (`3`).
    pub const FEPSW: u8 = 3;
    /// Exception Cause Register (`4`, read-only: `[FECC(31..16) | EICC(15..0)]`).
    pub const ECR: u8 = 4;
    /// Program Status Word (`5`).
    pub const PSW: u8 = 5;
    /// Processor ID Register (`6`, read-only: `0x0000_5346`).
    pub const PIR: u8 = 6;
    /// Task Control Word (`7`, read-only: `0x0000_00E0`).
    pub const TKCW: u8 = 7;
    /// Cache Control Word (`24`).
    pub const CHCW: u8 = 24;
    /// Address Trap Register for Execution (`25`).
    pub const ADTRE: u8 = 25;
    /// Cache dump/restore word 0 (`29`).
    pub const SR29: u8 = 29;
    /// Cache dump/restore word 1 (`30`).
    pub const SR30: u8 = 30;
    /// Cache dump/restore tag & valid bits (`31`).
    pub const SR31: u8 = 31;
}

/// NEC V810 Program Status Word (`PSW`) bit definitions (`0x000F_F3FF`).
pub mod psw_bit {
    /// Zero flag (`bit 0`).
    pub const Z: u32 = 1 << 0;
    /// Sign flag (`bit 1`).
    pub const S: u32 = 1 << 1;
    /// Overflow flag (`bit 2`).
    pub const OV: u32 = 1 << 2;
    /// Carry / Borrow flag (`bit 3`).
    pub const CY: u32 = 1 << 3;
    /// Floating-point Precision Degradation / Inexact (`bit 4`, sticky).
    pub const FPR: u32 = 1 << 4;
    /// Floating-point Underflow (`bit 5`, sticky).
    pub const FUD: u32 = 1 << 5;
    /// Floating-point Overflow (`bit 6`, sticky).
    pub const FOV: u32 = 1 << 6;
    /// Floating-point Zero Divide (`bit 7`, sticky).
    pub const FZD: u32 = 1 << 7;
    /// Floating-point Invalid Operation (`bit 8`, sticky).
    pub const FIV: u32 = 1 << 8;
    /// Floating-point Reserved Operand (`bit 9`, sticky).
    pub const FRO: u32 = 1 << 9;
    /// Interrupt Disable (`bit 12`: `1` masks hardware IRQs).
    pub const ID: u32 = 1 << 12;
    /// Address Trap Enable (`bit 13`: enables `ADTRE` execution trap).
    pub const AE: u32 = 1 << 13;
    /// Exception Pending (`bit 14`: `1` indicates exception handler active).
    pub const EP: u32 = 1 << 14;
    /// NMI / Duplexed Exception Pending (`bit 15`: masks NMI & IRQs; directs `RETI` to `FEPC`/`FEPSW`).
    pub const NP: u32 = 1 << 15;
    /// 4-bit Interrupt Mask Level shift (`bits 19..=16`, `I3..I0`).
    pub const IMASK_SHIFT: u32 = 16;
    /// 4-bit Interrupt Mask Level bitmask (`0x000F_0000`).
    pub const IMASK_MASK: u32 = 0x000F_0000;
    /// All floating-point sticky status bits (`bits 9..=4`).
    pub const FP_FLAGS_MASK: u32 = FPR | FUD | FOV | FZD | FIV | FRO;
    /// Valid architectural `PSW` bitmask (`0x000F_F3FF`).
    pub const VALID_MASK: u32 = 0x000F_F3FF;
    /// Hardware reset `PSW` value (`NP = 1`, `0x0000_8000`).
    pub const RESET: u32 = NP;
}

/// NEC V810 Cache Control Word (`CHCW`, `sys_reg::CHCW = 24`) bit definitions.
pub mod chcw_bit {
    /// Instruction Cache Clear trigger (`bit 0`, self-clearing).
    pub const ICC: u32 = 1 << 0;
    /// Instruction Cache Enable (`bit 1`).
    pub const ICE: u32 = 1 << 1;
    /// Instruction Cache Dump trigger (`bit 2`, self-clearing).
    pub const ICD: u32 = 1 << 2;
    /// Instruction Cache Restore trigger (`bit 3`, self-clearing).
    pub const ICR: u32 = 1 << 3;
    /// Cache Entry Count field shift (`bits 19..=8`).
    pub const CEC_SHIFT: u32 = 8;
    /// Cache Entry Count field mask (`0x000F_FF00`).
    pub const CEC_MASK: u32 = 0x000F_FF00;
    /// Cache Entry Number field shift (`bits 26..=20`).
    pub const CEN_SHIFT: u32 = 20;
    /// Cache Entry Number field mask (`0x07F0_0000`).
    pub const CEN_MASK: u32 = 0x07F0_0000;
}

/// Architectural NEC V810 exception and interrupt handler addresses.
pub mod vec_addr {
    /// Maskable hardware interrupt vector table base (`0xFFFF_FE00 + (level << 4)`).
    pub const IRQ_BASE: u32 = 0xFFFF_FE00;
    /// Floating-point exception handler (`FRO`, `FOV`, `FZD`, `FIV`).
    pub const FPU_EXCEPTION: u32 = 0xFFFF_FF60;
    /// Integer zero-divide exception handler (`DIV` / `DIVU` by 0).
    pub const ZERO_DIVIDE: u32 = 0xFFFF_FF80;
    /// Invalid / reserved opcode exception handler.
    pub const INVALID_OPCODE: u32 = 0xFFFF_FF90;
    /// `TRAP 0..=15` exception handler.
    pub const TRAP_LOW: u32 = 0xFFFF_FFA0;
    /// `TRAP 16..=31` exception handler.
    pub const TRAP_HIGH: u32 = 0xFFFF_FFB0;
    /// Execution address trap (`ADTRE` + `PSW.AE`) handler.
    pub const ADDRESS_TRAP: u32 = 0xFFFF_FFC0;
    /// Duplexed exception & NMI handler.
    pub const DUPLEXED_EXCEPTION: u32 = 0xFFFF_FFD0;
    /// Non-maskable interrupt (`NMI`) handler.
    pub const NMI: u32 = 0xFFFF_FFD0;
    /// Hardware reset entry point.
    pub const RESET: u32 = 0xFFFF_FFF0;
}

/// Architectural NEC V810 Exception Cause Codes (`ECR.EICC` / `ECR.FECC`).
pub mod ecode {
    /// Maskable interrupt base (`0xFE00 | (level << 4)`).
    pub const IRQ_BASE: u16 = 0xFE00;
    /// Floating-point Reserved Operand (`FRO`).
    pub const FPU_FRO: u16 = 0xFF60;
    /// Floating-point Overflow (`FOV`).
    pub const FPU_FOV: u16 = 0xFF64;
    /// Floating-point Zero Divide (`FZD`).
    pub const FPU_FZD: u16 = 0xFF68;
    /// Floating-point Invalid Operation (`FIV`).
    pub const FPU_FIV: u16 = 0xFF70;
    /// Integer Zero Divide (`DIV` / `DIVU`).
    pub const ZERO_DIVIDE: u16 = 0xFF80;
    /// Invalid / Reserved Opcode.
    pub const INVALID_OPCODE: u16 = 0xFF90;
    /// `TRAP 0..=15` (`0xFFA0 | (vec & 0xF)`).
    pub const TRAP_LOW_BASE: u16 = 0xFFA0;
    /// `TRAP 16..=31` (`0xFFB0 | (vec & 0xF)`).
    pub const TRAP_HIGH_BASE: u16 = 0xFFB0;
    /// Address Trap (`ADTRE`).
    pub const ADDRESS_TRAP: u16 = 0xFFC0;
    /// Non-maskable Interrupt (`NMI`).
    pub const NMI: u16 = 0xFFD0;
    /// Hardware Reset.
    pub const RESET: u16 = 0xFFF0;
}

/// NEC V810 (NVC) Processor ID Register (`PIR`) value (`0x0000_5346`).
pub const DEFAULT_PIR: u32 = 0x0000_5346;

/// NEC V810 Task Control Word (`TKCW`) constant value (`0x0000_00E0`).
pub const DEFAULT_TKCW: u32 = 0x0000_00E0;

/// Compute canonical NEC V810 maskable interrupt handler vector for priority `level` (`0..=15`):
/// `0xFFFF_FE00 | ((level & 0xF) << 4)`.
#[inline]
pub const fn irq_vector(level: u8) -> u32 {
    vec_addr::IRQ_BASE | (((level & 0x0F) as u32) << 4)
}

/// Compute canonical NEC V810 maskable interrupt cause code (`EICC`) for priority `level` (`0..=15`):
/// `0xFE00 | ((level & 0xF) << 4)`.
#[inline]
pub const fn irq_ecode(level: u8) -> u16 {
    ecode::IRQ_BASE | (((level & 0x0F) as u16) << 4)
}

/// One 8-byte (2 × 32-bit subblock) entry of the NEC V810 1 KiB direct-mapped I-Cache.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ICacheEntry {
    /// 22-bit address tag (`addr >> 10`).
    pub tag: u32,
    /// Two subblock valid bits: bit 0 = word 0 (`[offset 0..3]`), bit 1 = word 1 (`[offset 4..7]`).
    pub valid: u8,
    /// Two cached 32-bit little-endian instruction subblocks.
    pub data: [u32; 2],
}

#[cfg(feature = "serde")]
mod serde_icache_entries {
    use core::fmt;
    use serde::de::{self, SeqAccess, Visitor};
    use serde::ser::SerializeTuple;
    use serde::{Deserializer, Serializer};

    use super::{ICacheEntry, ICACHE_ENTRIES};

    pub fn serialize<S: Serializer>(
        entries: &[ICacheEntry; ICACHE_ENTRIES],
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let mut tup = serializer.serialize_tuple(ICACHE_ENTRIES)?;
        for entry in entries {
            tup.serialize_element(entry)?;
        }
        tup.end()
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<[ICacheEntry; ICACHE_ENTRIES], D::Error> {
        struct EntriesVisitor;

        impl<'de> Visitor<'de> for EntriesVisitor {
            type Value = [ICacheEntry; ICACHE_ENTRIES];

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "an array of {ICACHE_ENTRIES} V810 I-Cache entries")
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut out = [ICacheEntry {
                    tag: 0,
                    valid: 0,
                    data: [0; 2],
                }; ICACHE_ENTRIES];
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = seq
                        .next_element()?
                        .ok_or_else(|| de::Error::invalid_length(i, &self))?;
                }
                Ok(out)
            }
        }

        deserializer.deserialize_tuple(ICACHE_ENTRIES, EntriesVisitor)
    }
}

/// NEC V810 1 KiB (`128` entries × `8` bytes, 2 subblocks/entry) direct-mapped Instruction Cache.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct V810ICache {
    #[cfg_attr(feature = "serde", serde(with = "serde_icache_entries"))]
    entries: [ICacheEntry; ICACHE_ENTRIES],
    hits: u64,
    misses: u64,
    fills: u64,
    epoch: u32,
}

impl Default for V810ICache {
    fn default() -> Self {
        Self::new()
    }
}

impl V810ICache {
    /// Construct a cleared 1 KiB V810 instruction cache.
    pub const fn new() -> Self {
        Self {
            entries: [ICacheEntry {
                tag: 0,
                valid: 0,
                data: [0; 2],
            }; ICACHE_ENTRIES],
            hits: 0,
            misses: 0,
            fills: 0,
            epoch: 0,
        }
    }

    /// Reset all cache lines and counters.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Invalidate all 128 cache entries and advance the cache coherence epoch.
    pub fn clear_all(&mut self) {
        for entry in &mut self.entries {
            entry.valid = 0;
        }
        self.epoch = self.epoch.wrapping_add(1);
    }

    /// Invalidate `count` entries starting at `start_entry` (wrapping modulo 128).
    /// When `count == 0` or `count >= 128`, invalidates all 128 entries (per NEC V810 `CHCW.CEC`).
    pub fn clear_range(&mut self, start_entry: usize, count: usize) {
        if count == 0 || count >= ICACHE_ENTRIES {
            self.clear_all();
            return;
        }
        for i in 0..count {
            let idx = (start_entry + i) & (ICACHE_ENTRIES - 1);
            self.entries[idx].valid = 0;
        }
        self.epoch = self.epoch.wrapping_add(1);
    }

    /// Bump cache coherence epoch (e.g., when toggling `CHCW.ICE`).
    #[inline]
    pub fn bump_epoch(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
    }

    /// Immutable slice of all 128 cache entries.
    #[inline]
    pub fn entries(&self) -> &[ICacheEntry; ICACHE_ENTRIES] {
        &self.entries
    }

    /// Total halfword instruction cache hits.
    #[inline]
    pub const fn hits(&self) -> u64 {
        self.hits
    }

    /// Total halfword instruction cache misses.
    #[inline]
    pub const fn misses(&self) -> u64 {
        self.misses
    }

    /// Monotonic count of subblock fills performed.
    #[inline]
    pub const fn fills(&self) -> u64 {
        self.fills
    }

    /// Monotonic coherence epoch incremented on clears, restores, and enable toggles.
    #[inline]
    pub const fn epoch(&self) -> u32 {
        self.epoch
    }

    /// Record `count` verified cache hits (used by Stage 1 block cache fast path for parity).
    #[inline(always)]
    pub fn record_hits(&mut self, count: u64) {
        self.hits = self.hits.wrapping_add(count);
    }

    /// Side-effect-free lookup of the 16-bit halfword at `addr` (bit 0 ignored).
    #[inline]
    pub fn peek16(&self, addr: u32) -> Option<u16> {
        let idx = ((addr >> 3) & 0x7F) as usize;
        let sub = ((addr >> 2) & 1) as usize;
        let tag = addr >> 10;
        let entry = &self.entries[idx];
        if entry.tag == tag && (entry.valid & (1u8 << sub)) != 0 {
            let word = entry.data[sub];
            let hw = if (addr & 2) != 0 {
                (word >> 16) as u16
            } else {
                word as u16
            };
            Some(hw)
        } else {
            None
        }
    }

    /// Fetch a 16-bit halfword through the 1 KiB I-Cache, refilling a 32-bit subblock
    /// on miss. Returns `(halfword, extra_wait_cycles)`.
    #[inline]
    pub fn fetch16<B: V810Bus>(&mut self, bus: &B, addr: u32) -> (u16, u32) {
        let idx = ((addr >> 3) & 0x7F) as usize;
        let sub = ((addr >> 2) & 1) as usize;
        let sub_bit = 1u8 << sub;
        let tag = addr >> 10;

        let entry = &mut self.entries[idx];
        let mut wait = 0u32;
        if entry.tag == tag && (entry.valid & sub_bit) != 0 {
            self.hits = self.hits.wrapping_add(1);
        } else {
            self.misses = self.misses.wrapping_add(1);
            self.fills = self.fills.wrapping_add(1);
            let word_addr = addr & !3;
            let word = bus.peek32(word_addr);
            if entry.tag != tag {
                entry.tag = tag;
                entry.valid = sub_bit;
            } else {
                entry.valid |= sub_bit;
            }
            entry.data[sub] = word;
            wait = bus.fetch_wait_cycles(word_addr);
        }

        let word = entry.data[sub];
        let hw = if (addr & 2) != 0 {
            (word >> 16) as u16
        } else {
            word as u16
        };
        (hw, wait)
    }

    /// Dump entry `idx` (`0..127`) into `(sr29_data0, sr30_data1, sr31_tag_valid)` for `CHCW.ICD`.
    pub fn dump_entry(&self, idx: usize) -> (u32, u32, u32) {
        let entry = &self.entries[idx & (ICACHE_ENTRIES - 1)];
        let sr31 = (entry.tag << 10) | u32::from(entry.valid & 3);
        (entry.data[0], entry.data[1], sr31)
    }

    /// Restore entry `idx` (`0..127`) from `(sr29_data0, sr30_data1, sr31_tag_valid)` for `CHCW.ICR`.
    pub fn restore_entry(&mut self, idx: usize, d0: u32, d1: u32, sr31: u32) {
        let entry = &mut self.entries[idx & (ICACHE_ENTRIES - 1)];
        entry.data[0] = d0;
        entry.data[1] = d1;
        entry.tag = sr31 >> 10;
        entry.valid = (sr31 & 3) as u8;
        self.epoch = self.epoch.wrapping_add(1);
    }
}

/// Pure guest-only architectural state of the NEC V810 (NVC) CPU.
///
/// Compact, deterministic, and `serde`-serializable for SaveStates; deliberately
/// excludes host Stage 1 decoded block caches.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct V810State {
    /// 32 general-purpose registers (`gpr[0]` is strictly hardwired `0`).
    pub gpr: [u32; 32],
    /// 32-bit Program Counter (halfword-aligned: bit 0 is always `0`).
    pub pc: u32,
    /// `EIPC` (sys reg 0): Exception / Interrupt PC.
    pub eipc: u32,
    /// `EIPSW` (sys reg 1): Exception / Interrupt PSW.
    pub eipsw: u32,
    /// `FEPC` (sys reg 2): Fatal / Duplexed Exception / NMI PC.
    pub fepc: u32,
    /// `FEPSW` (sys reg 3): Fatal / Duplexed Exception / NMI PSW.
    pub fepsw: u32,
    /// `ECR` (sys reg 4): `[FECC(31..16) | EICC(15..0)]`.
    pub ecr: u32,
    /// `PSW` (sys reg 5): Program Status Word.
    pub psw: u32,
    /// `PIR` (sys reg 6): Processor ID Register (`0x0000_5346`).
    pub pir: u32,
    /// `TKCW` (sys reg 7): Task Control Word (`0x0000_00E0`).
    pub tkcw: u32,
    /// `CHCW` (sys reg 24): Cache Control Word (`ICE` bit retained).
    pub chcw: u32,
    /// `ADTRE` (sys reg 25): Address Trap Register for Execution.
    pub adtre: u32,
    /// `SR29`: Cache dump/restore word 0.
    pub sr29: u32,
    /// `SR30`: Cache dump/restore word 1.
    pub sr30: u32,
    /// `SR31`: Cache dump/restore tag & valid bits.
    pub sr31: u32,
    /// 1 KiB direct-mapped hardware instruction cache.
    pub icache: V810ICache,
    /// True while halted via `HALT` instruction or fatal triple exception.
    pub halted: bool,
    /// True if halted due to a fatal exception while `PSW.NP == 1` (requires reset).
    pub fatal_halt: bool,
    /// Optional resume PC when a bitstring search was interrupted mid-execution.
    pub bitstring_resume_pc: Option<u32>,
    /// Total elapsed CPU cycles.
    pub cycles: u64,
}

impl Default for V810State {
    fn default() -> Self {
        Self::new()
    }
}

impl V810State {
    /// Construct NEC V810 power-on reset state (`PC = 0xFFFF_FFF0`, `PSW = 0x0000_8000`,
    /// `ECR = 0x0000_FFF0`, `PIR = 0x0000_5346`, `TKCW = 0x0000_00E0`).
    pub const fn new() -> Self {
        Self {
            gpr: [0; 32],
            pc: vec_addr::RESET,
            eipc: 0,
            eipsw: 0,
            fepc: 0,
            fepsw: 0,
            ecr: ecode::RESET as u32,
            psw: psw_bit::RESET,
            pir: DEFAULT_PIR,
            tkcw: DEFAULT_TKCW,
            chcw: 0,
            adtre: 0,
            sr29: 0,
            sr30: 0,
            sr31: 0,
            icache: V810ICache::new(),
            halted: false,
            fatal_halt: false,
            bitstring_resume_pc: None,
            cycles: 0,
        }
    }

    /// Reset CPU architectural state to power-on defaults.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Read GPR `r` (`0..=31`; `r0` always returns `0`).
    #[inline(always)]
    pub const fn read_gpr(&self, r: u8) -> u32 {
        let idx = (r & 31) as usize;
        if idx == 0 {
            0
        } else {
            self.gpr[idx]
        }
    }

    /// Write GPR `r` (`0..=31`; writes to `r0` are silently ignored).
    #[inline(always)]
    pub fn write_gpr(&mut self, r: u8, val: u32) {
        let idx = (r & 31) as usize;
        if idx != 0 {
            self.gpr[idx] = val;
        }
    }

    /// Set `PC` (always masked to halfword alignment `pc & !1`).
    #[inline(always)]
    pub fn set_pc(&mut self, pc: u32) {
        self.pc = pc & !1;
    }

    /// Set `PSW` (masked to architectural bits `psw_bit::VALID_MASK`).
    #[inline(always)]
    pub fn set_psw(&mut self, psw: u32) {
        self.psw = psw & psw_bit::VALID_MASK;
    }

    /// True if the 1 KiB hardware instruction cache is enabled (`CHCW.ICE == 1`).
    #[inline(always)]
    pub const fn icache_enabled(&self) -> bool {
        (self.chcw & chcw_bit::ICE) != 0
    }

    /// Current 4-bit interrupt mask level `PSW.I3..I0` (`0..=15`).
    #[inline(always)]
    pub const fn int_mask_level(&self) -> u8 {
        ((self.psw & psw_bit::IMASK_MASK) >> psw_bit::IMASK_SHIFT) as u8
    }

    /// Read system register `reg_id` (`STSR regID, reg2`).
    #[inline]
    pub const fn read_sys_reg(&self, reg_id: u8) -> u32 {
        match reg_id & 31 {
            sys_reg::EIPC => self.eipc,
            sys_reg::EIPSW => self.eipsw,
            sys_reg::FEPC => self.fepc,
            sys_reg::FEPSW => self.fepsw,
            sys_reg::ECR => self.ecr,
            sys_reg::PSW => self.psw,
            sys_reg::PIR => self.pir,
            sys_reg::TKCW => self.tkcw,
            sys_reg::CHCW => self.chcw,
            sys_reg::ADTRE => self.adtre,
            sys_reg::SR29 => self.sr29,
            sys_reg::SR30 => self.sr30,
            sys_reg::SR31 => self.sr31,
            _ => 0,
        }
    }

    /// Write system register `reg_id` (`LDSR reg2, regID`).
    ///
    /// Returns `true` if `CHCW` changed cache state/enablement (signaling callers to
    /// invalidate decoded block caches if needed).
    #[inline]
    pub fn write_sys_reg(&mut self, reg_id: u8, val: u32) -> bool {
        match reg_id & 31 {
            sys_reg::EIPC => {
                self.eipc = val & !1;
                false
            }
            sys_reg::EIPSW => {
                self.eipsw = val & psw_bit::VALID_MASK;
                false
            }
            sys_reg::FEPC => {
                self.fepc = val & !1;
                false
            }
            sys_reg::FEPSW => {
                self.fepsw = val & psw_bit::VALID_MASK;
                false
            }
            // ECR, PIR, and TKCW are architecturally read-only via LDSR.
            sys_reg::ECR | sys_reg::PIR | sys_reg::TKCW => false,
            sys_reg::PSW => {
                self.psw = val & psw_bit::VALID_MASK;
                false
            }
            sys_reg::CHCW => self.write_chcw(val),
            sys_reg::ADTRE => {
                self.adtre = val & !1;
                false
            }
            sys_reg::SR29 => {
                self.sr29 = val;
                false
            }
            sys_reg::SR30 => {
                self.sr30 = val;
                false
            }
            sys_reg::SR31 => {
                self.sr31 = val;
                false
            }
            _ => false,
        }
    }

    /// Apply a `CHCW` write: handles `ICC` (clear), `ICD` (dump), `ICR` (restore), and `ICE` (enable).
    /// Returns `true` if the cache contents or enable bit changed.
    pub fn write_chcw(&mut self, val: u32) -> bool {
        let prev_ice = self.chcw & chcw_bit::ICE;
        let new_ice = val & chcw_bit::ICE;
        let cen = ((val & chcw_bit::CEN_MASK) >> chcw_bit::CEN_SHIFT) as usize;
        let cec = ((val & chcw_bit::CEC_MASK) >> chcw_bit::CEC_SHIFT) as usize;

        let mut changed = prev_ice != new_ice;

        if (val & chcw_bit::ICC) != 0 {
            self.icache.clear_range(cen, cec);
            changed = true;
        }
        if (val & chcw_bit::ICD) != 0 {
            let (d0, d1, sr31) = self.icache.dump_entry(cen);
            self.sr29 = d0;
            self.sr30 = d1;
            self.sr31 = sr31;
        }
        if (val & chcw_bit::ICR) != 0 {
            self.icache
                .restore_entry(cen, self.sr29, self.sr30, self.sr31);
            changed = true;
        }

        // Only ICE bit is latched in CHCW; ICC/ICD/ICR self-clear on hardware.
        self.chcw = new_ice;
        if prev_ice != new_ice {
            self.icache.bump_epoch();
        }
        changed
    }

    /// Evaluate any of the 16 NEC V810 condition codes (`Bcond` / `SETF`) against `self.psw`.
    #[inline(always)]
    pub const fn eval_cond(&self, cond: u8) -> bool {
        let z = (self.psw & psw_bit::Z) != 0;
        let s = (self.psw & psw_bit::S) != 0;
        let ov = (self.psw & psw_bit::OV) != 0;
        let cy = (self.psw & psw_bit::CY) != 0;
        match cond & 0x0F {
            0x0 => ov,               // BV / V
            0x1 => cy,               // BL / BC / L
            0x2 => z,                // BE / BZ / E
            0x3 => cy || z,          // BNH / NH
            0x4 => s,                // BN / N
            0x5 => true,             // BR / T
            0x6 => s ^ ov,           // BLT / LT
            0x7 => (s ^ ov) || z,    // BLE / LE
            0x8 => !ov,              // BNV / NV
            0x9 => !cy,              // BNL / BNC / NL
            0xA => !z,               // BNE / BNZ / NE
            0xB => !(cy || z),       // BH / H
            0xC => !s,               // BP / P
            0xD => false,            // NOP / F
            0xE => !(s ^ ov),        // BGE / GE
            0xF => !((s ^ ov) || z), // BGT / GT
            _ => unreachable!(),
        }
    }

    /// Update `Z, S, OV, CY` flags in `PSW` (preserving all other bits).
    #[inline(always)]
    pub fn set_znoc(&mut self, z: bool, s: bool, ov: bool, cy: bool) {
        let mut p = self.psw & !(psw_bit::Z | psw_bit::S | psw_bit::OV | psw_bit::CY);
        if z {
            p |= psw_bit::Z;
        }
        if s {
            p |= psw_bit::S;
        }
        if ov {
            p |= psw_bit::OV;
        }
        if cy {
            p |= psw_bit::CY;
        }
        self.psw = p;
    }

    /// Update `Z, S, OV` flags in `PSW` while preserving `CY` and all other bits.
    #[inline(always)]
    pub fn set_zno(&mut self, z: bool, s: bool, ov: bool) {
        let mut p = self.psw & !(psw_bit::Z | psw_bit::S | psw_bit::OV);
        if z {
            p |= psw_bit::Z;
        }
        if s {
            p |= psw_bit::S;
        }
        if ov {
            p |= psw_bit::OV;
        }
        self.psw = p;
    }

    /// Side-effect-free 16-bit code read respecting `CHCW.ICE` when enabled.
    #[inline]
    pub fn peek_code16<B: V810Bus>(&self, bus: &B, addr: u32) -> u16 {
        let aligned = addr & !1;
        if self.icache_enabled() {
            if let Some(hw) = self.icache.peek16(aligned) {
                return hw;
            }
        }
        bus.peek16(aligned)
    }

    /// Fetch a 16-bit halfword at `addr`, using the 1 KiB I-Cache if `CHCW.ICE == 1`.
    /// Returns `(halfword, extra_fetch_wait_cycles)`.
    #[inline]
    pub fn fetch_code16<B: V810Bus>(&mut self, bus: &B, addr: u32) -> (u16, u32) {
        let aligned = addr & !1;
        if self.icache_enabled() {
            self.icache.fetch16(bus, aligned)
        } else {
            let hw = bus.peek16(aligned);
            let wait = bus.fetch_wait_cycles(aligned);
            (hw, wait)
        }
    }

    /// True if an NMI or unmasked maskable hardware interrupt can be delivered right now.
    #[inline(always)]
    pub fn has_deliverable_interrupt<B: V810Bus>(&self, bus: &B) -> bool {
        if self.fatal_halt {
            return false;
        }
        if (self.psw & psw_bit::NP) != 0 {
            return false;
        }
        if bus.nmi_pending() {
            return true;
        }
        if (self.psw & (psw_bit::ID | psw_bit::EP)) != 0 {
            return false;
        }
        if let Some((level, _)) = bus.pending_irq() {
            (level & 0x0F) >= self.int_mask_level()
        } else {
            false
        }
    }

    /// Check and deliver any pending NMI or unmasked maskable interrupt.
    ///
    /// Returns `Some(cycles)` if an interrupt was accepted and dispatched, or `None`.
    pub fn check_and_deliver_interrupt<B: V810Bus>(&mut self, bus: &mut B) -> Option<u32> {
        if self.fatal_halt || (self.psw & psw_bit::NP) != 0 {
            return None;
        }

        // 1. NMI has highest priority (masked only by PSW.NP == 1).
        if bus.nmi_pending() {
            self.halted = false;
            self.fepc = self.pc & !1;
            self.fepsw = self.psw;
            self.ecr = (self.ecr & 0x0000_FFFF) | (u32::from(ecode::NMI) << 16);
            self.psw = (self.psw | psw_bit::NP | psw_bit::ID) & !psw_bit::AE;
            self.pc = vec_addr::NMI;
            bus.acknowledge_nmi();
            let cycles = 15u32;
            self.cycles = self.cycles.wrapping_add(u64::from(cycles));
            return Some(cycles);
        }

        // 2. Maskable hardware interrupts (masked by PSW.ID, PSW.EP, PSW.NP, or level < I3..I0).
        if (self.psw & (psw_bit::ID | psw_bit::EP)) != 0 {
            return None;
        }
        let (raw_level, raw_vec) = bus.pending_irq()?;
        let level = raw_level & 0x0F;
        if level < self.int_mask_level() {
            return None;
        }

        self.halted = false;
        self.eipc = self.pc & !1;
        self.eipsw = self.psw;
        self.ecr = (self.ecr & 0xFFFF_0000) | u32::from(irq_ecode(level));
        // Hardware IRQ sets ID = 1, clears AE = 0, leaves EP unchanged (0), and raises I3..I0 = min(level + 1, 15).
        let new_imask = if level < 15 { level + 1 } else { 15 };
        self.psw = ((self.psw & !(psw_bit::AE | psw_bit::IMASK_MASK))
            | psw_bit::ID
            | (u32::from(new_imask) << psw_bit::IMASK_SHIFT))
            & psw_bit::VALID_MASK;
        self.pc = raw_vec & !1;
        bus.acknowledge_irq(level, self.pc);
        let cycles = 15u32;
        self.cycles = self.cycles.wrapping_add(u64::from(cycles));
        Some(cycles)
    }

    /// Enter a synchronous CPU exception (`TRAP`, Zero Divide, Invalid Opcode, Address Trap, FPU).
    ///
    /// Implements exact NEC V810 normal, duplexed (`EP == 1`), and fatal (`NP == 1 && EP == 1`)
    /// exception semantics.
    pub fn enter_exception(&mut self, cause_code: u16, handler_addr: u32, save_pc: u32) {
        self.halted = false;
        if self.bitstring_resume_pc != Some(self.eipc)
            && self.bitstring_resume_pc != Some(self.fepc)
        {
            self.bitstring_resume_pc = None;
        }

        if (self.psw & psw_bit::EP) != 0 {
            if (self.psw & psw_bit::NP) != 0 {
                // Fatal triple exception while NP == 1 and EP == 1: halt until reset.
                self.halted = true;
                self.fatal_halt = true;
                return;
            }
            // Duplexed exception: save into FEPC/FEPSW/FECC and vector to 0xFFFF_FFD0.
            self.fepc = save_pc & !1;
            self.fepsw = self.psw;
            self.ecr = (self.ecr & 0x0000_FFFF) | (u32::from(cause_code) << 16);
            self.psw = (self.psw | psw_bit::NP | psw_bit::ID) & !psw_bit::AE;
            self.pc = vec_addr::DUPLEXED_EXCEPTION;
        } else {
            // Normal exception: save into EIPC/EIPSW/EICC and vector to handler_addr.
            self.eipc = save_pc & !1;
            self.eipsw = self.psw;
            self.ecr = (self.ecr & 0xFFFF_0000) | u32::from(cause_code);
            self.psw = (self.psw | psw_bit::EP | psw_bit::ID) & !psw_bit::AE;
            self.pc = handler_addr & !1;
        }
    }

    /// Execute one architectural NEC V810 instruction (reference single-step path).
    pub fn step_one<B: V810Bus>(&mut self, bus: &mut B) -> ExecResult {
        if let Some(irq_cycles) = self.check_and_deliver_interrupt(bus) {
            return ExecResult {
                cycles: irq_cycles,
                store: None,
                chcw_changed: false,
                yielded: false,
                exited_block: true,
            };
        }

        if self.halted {
            self.cycles = self.cycles.wrapping_add(1);
            bus.idle_cycles(1);
            return ExecResult {
                cycles: 1,
                store: None,
                chcw_changed: false,
                yielded: false,
                exited_block: true,
            };
        }

        let pc = self.pc & !1;
        let (hw0, mut fetch_wait) = self.fetch_code16(bus, pc);
        let hw1 = if is_32bit_opcode(hw0) {
            let (h1, w1) = self.fetch_code16(bus, pc.wrapping_add(2));
            fetch_wait = fetch_wait.saturating_add(w1);
            h1
        } else {
            0
        };
        let op = decode_v810(hw0, hw1);
        let mut res = execute_op(self, bus, op);
        res.cycles = res.cycles.saturating_add(fetch_wait);
        self.cycles = self.cycles.wrapping_add(u64::from(res.cycles));
        res
    }
}
