// SPDX-License-Identifier: MIT
//! Architectural x86 CPU state (`X86State`), CPU models (`CpuModel`), segment
//! descriptor caches, TLB cache, and deterministic `serde` SaveState [`X86Snapshot`].

use serde::{Deserialize, Serialize};

use crate::fpu::{X87Fpu, X87Snapshot};

/// Canonical 32-bit/16-bit general-purpose register indices.
pub mod reg {
    pub const EAX: usize = 0;
    pub const ECX: usize = 1;
    pub const EDX: usize = 2;
    pub const EBX: usize = 3;
    pub const ESP: usize = 4;
    pub const EBP: usize = 5;
    pub const ESI: usize = 6;
    pub const EDI: usize = 7;

    pub const AX: usize = 0;
    pub const CX: usize = 1;
    pub const DX: usize = 2;
    pub const BX: usize = 3;
    pub const SP: usize = 4;
    pub const BP: usize = 5;
    pub const SI: usize = 6;
    pub const DI: usize = 7;
}

/// Canonical segment register indices matching Intel x86 ModR/M `reg` encoding.
pub mod seg {
    pub const ES: usize = 0;
    pub const CS: usize = 1;
    pub const SS: usize = 2;
    pub const DS: usize = 3;
    pub const FS: usize = 4;
    pub const GS: usize = 5;
}

/// Architectural `FLAGS` / `EFLAGS` bit masks.
pub mod eflags {
    /// Carry Flag (bit 0).
    pub const CF: u32 = 1 << 0;
    /// Always-1 reserved bit (bit 1).
    pub const RESERVED1: u32 = 1 << 1;
    /// Parity Flag (bit 2).
    pub const PF: u32 = 1 << 2;
    /// Auxiliary Carry Flag (bit 4).
    pub const AF: u32 = 1 << 4;
    /// Zero Flag (bit 6).
    pub const ZF: u32 = 1 << 6;
    /// Sign Flag (bit 7).
    pub const SF: u32 = 1 << 7;
    /// Trap Flag (bit 8).
    pub const TF: u32 = 1 << 8;
    /// Interrupt Enable Flag (bit 9).
    pub const IF: u32 = 1 << 9;
    /// Direction Flag (bit 10).
    pub const DF: u32 = 1 << 10;
    /// Overflow Flag (bit 11).
    pub const OF: u32 = 1 << 11;
    /// I/O Privilege Level mask (bits 13..=12).
    pub const IOPL_MASK: u32 = 3 << 12;
    /// I/O Privilege Level shift.
    pub const IOPL_SHIFT: u32 = 12;
    /// Nested Task Flag (bit 14).
    pub const NT: u32 = 1 << 14;
    /// NEC V30 Mode Flag (bit 15; always 1 on 8086/8088, 0 on 286/386).
    pub const MD: u32 = 1 << 15;
    /// Resume Flag (bit 16, 386+).
    pub const RF: u32 = 1 << 16;
    /// Virtual-8086 Mode Flag (bit 17, 386+).
    pub const VM: u32 = 1 << 17;
    /// Alignment Check Flag (bit 18).
    pub const AC: u32 = 1 << 18;
    /// Arithmetic status flags (`CF | PF | AF | ZF | SF | OF`).
    pub const ARITH_MASK: u32 = CF | PF | AF | ZF | SF | OF;
}

/// Architectural `CR0` / `MSW` control register bit masks.
pub mod cr0 {
    /// Protected Mode Enable (bit 0).
    pub const PE: u32 = 1 << 0;
    /// Monitor Coprocessor (bit 1).
    pub const MP: u32 = 1 << 1;
    /// Emulation (bit 2).
    pub const EM: u32 = 1 << 2;
    /// Task Switched (bit 3).
    pub const TS: u32 = 1 << 3;
    /// Extension Type (bit 4; 1 = 80387).
    pub const ET: u32 = 1 << 4;
    /// Numeric Error (bit 5).
    pub const NE: u32 = 1 << 5;
    /// Write Protect (bit 16).
    pub const WP: u32 = 1 << 16;
    /// Alignment Mask (bit 18).
    pub const AM: u32 = 1 << 18;
    /// Paging Enable (bit 31).
    pub const PG: u32 = 1 << 31;
}

/// Architectural x86 exception vector numbers.
pub mod exc {
    pub const DE: u8 = 0;
    pub const DB: u8 = 1;
    pub const NMI: u8 = 2;
    pub const BP: u8 = 3;
    pub const OF: u8 = 4;
    pub const BR: u8 = 5;
    pub const UD: u8 = 6;
    pub const NM: u8 = 7;
    pub const DF: u8 = 8;
    pub const CSO: u8 = 9;
    pub const TS: u8 = 10;
    pub const NP: u8 = 11;
    pub const SS: u8 = 12;
    pub const GP: u8 = 13;
    pub const PF: u8 = 14;
    pub const MF: u8 = 16;
    pub const AC: u8 = 17;
}

/// Supported x86 processor lineage profiles.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum CpuModel {
    /// Intel 8086 (16-bit external bus, strict 8086 real-mode quirks).
    I8086 = 0,
    /// Intel 8088 (8-bit external bus, strict 8086/8088 real-mode quirks).
    I8088 = 1,
    /// NEC V30 (uPD70116: 80186 + NEC V30 `0x0F` BCD/bitfield extensions).
    NecV30 = 2,
    /// Intel 80286 (16-bit protected mode, GDT/LDT/IDT/TSS, `LOADALL`, A20).
    I80286 = 3,
    /// Intel 80386DX + 80387 x87 FPU (32-bit PM, 4 KiB paging, V86, TSS, FPU).
    I80386 = 4,
    /// NEC V30MZ (WonderSwan SoC: 80186 + `SALC`, 1-byte NOPs `0x63..=0x67`, no legacy V30 `0x0F`/`0x64`/`0x65`).
    NecV30Mz = 5,
}

impl CpuModel {
    /// True for strict 8086/8088 models (unmasked shifts, `PUSH SP` decremented,
    /// 16-bit segment wraparound, `0x60..0x6F` Jcc aliases, `0x0F = POP CS`).
    #[inline(always)]
    pub const fn is_8086_class(self) -> bool {
        matches!(self, Self::I8086 | Self::I8088)
    }

    /// True if 80186+ extensions (`PUSHA`/`POPA`/`BOUND`/`ENTER`/`LEAVE`/`INS`/`OUTS`/
    /// masked shifts/`PUSH imm`/`IMUL r,r/m,imm`) are supported.
    #[inline(always)]
    pub const fn has_186_ext(self) -> bool {
        !self.is_8086_class()
    }

    /// True for legacy NEC V30 (`0x0F` BCD string & bitfield extensions, `0x64`/`0x65` `REPNC`/`REPC`).
    #[inline(always)]
    pub const fn is_v30(self) -> bool {
        matches!(self, Self::NecV30)
    }

    /// True for NEC V30MZ (WonderSwan SoC: 80186 + `SALC`, 1-byte NOPs `0x63..=0x67`, no legacy V30 `0x0F`).
    #[inline(always)]
    pub const fn is_v30mz(self) -> bool {
        matches!(self, Self::NecV30Mz)
    }

    /// True for 20-bit real-mode-only models (`8086`/`8088`/`NecV30`/`NecV30Mz`) with 16-bit segment wraparound.
    #[inline(always)]
    pub const fn is_real_mode_only(self) -> bool {
        matches!(
            self,
            Self::I8086 | Self::I8088 | Self::NecV30 | Self::NecV30Mz
        )
    }

    /// True if protected mode (`80286` or `80386`) is supported.
    #[inline(always)]
    pub const fn has_pm(self) -> bool {
        matches!(self, Self::I80286 | Self::I80386)
    }

    /// True specifically for `80286`.
    #[inline(always)]
    pub const fn is_286(self) -> bool {
        matches!(self, Self::I80286)
    }

    /// True specifically for `80386DX`.
    #[inline(always)]
    pub const fn is_386(self) -> bool {
        matches!(self, Self::I80386)
    }

    /// Physical address bus mask given the external A20 gate state.
    #[inline(always)]
    pub const fn phys_addr_mask(self, a20_enabled: bool) -> u32 {
        match self {
            Self::I8086 | Self::I8088 | Self::NecV30 | Self::NecV30Mz => 0x000F_FFFF,
            Self::I80286 => {
                if a20_enabled {
                    0x00FF_FFFF
                } else {
                    0x00EF_FFFF
                }
            }
            Self::I80386 => {
                if a20_enabled {
                    0xFFFF_FFFF
                } else {
                    0xFFEF_FFFF
                }
            }
        }
    }
}

/// Segment register plus hidden architectural descriptor cache.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SegmentReg {
    /// Visible 16-bit segment selector.
    pub selector: u16,
    /// Cached linear base address.
    pub base: u32,
    /// Cached byte-granular effective limit (already shifted by 12 + `0xFFF` when `G=1`).
    pub limit: u32,
    /// Cached access rights byte (descriptor byte 5: `P | DPL[1:0] | S | Type[3:0]`).
    pub access: u8,
    /// Cached granularity/size flags nibble (descriptor byte 6 upper nibble: `G | D/B | 0 | AVL`).
    pub gran: u8,
    /// Whether this segment cache entry is valid for memory accesses (`false` for PM null selector).
    pub valid: bool,
}

impl SegmentReg {
    /// Real-mode data/stack segment register initialized from 16-bit paragraph `selector`.
    #[inline]
    pub const fn new_real(selector: u16) -> Self {
        Self {
            selector,
            base: (selector as u32) << 4,
            limit: 0xFFFF,
            access: 0x93,
            gran: 0,
            valid: true,
        }
    }

    /// Real-mode code segment register (`CS`, executable + readable `access = 0x9B`).
    #[inline]
    pub const fn new_real_code(selector: u16) -> Self {
        Self {
            selector,
            base: (selector as u32) << 4,
            limit: 0xFFFF,
            access: 0x9B,
            gran: 0,
            valid: true,
        }
    }

    /// Virtual-8086 mode segment register (`DPL=3`, readable/writable, `limit=0xFFFF`).
    #[inline]
    pub const fn new_v86(selector: u16) -> Self {
        Self {
            selector,
            base: (selector as u32) << 4,
            limit: 0xFFFF,
            access: 0xF3,
            gran: 0,
            valid: true,
        }
    }

    /// Null (unusable) protected-mode segment register.
    #[inline]
    pub const fn new_null(selector: u16) -> Self {
        Self {
            selector,
            base: 0,
            limit: 0,
            access: 0,
            gran: 0,
            valid: false,
        }
    }

    /// Decode an 8-byte GDT/LDT descriptor into a cached [`SegmentReg`].
    #[inline]
    pub const fn from_descriptor(selector: u16, raw: u64, is_386: bool) -> Self {
        let limit_lo = (raw & 0xFFFF) as u32;
        let base_lo = ((raw >> 16) & 0xFFFF) as u32;
        let base_mid = ((raw >> 32) & 0xFF) as u32;
        let access = ((raw >> 40) & 0xFF) as u8;
        if is_386 {
            let gran_byte = ((raw >> 48) & 0xFF) as u8;
            let limit_hi = (gran_byte & 0x0F) as u32;
            let base_hi = ((raw >> 56) & 0xFF) as u32;
            let base = base_lo | (base_mid << 16) | (base_hi << 24);
            let raw_limit = limit_lo | (limit_hi << 16);
            let gran = gran_byte & 0xF0;
            let limit = if (gran & 0x80) != 0 {
                (raw_limit << 12) | 0xFFF
            } else {
                raw_limit
            };
            Self {
                selector,
                base,
                limit,
                access,
                gran,
                valid: true,
            }
        } else {
            Self {
                selector,
                base: base_lo | (base_mid << 16),
                limit: limit_lo,
                access,
                gran: 0,
                valid: true,
            }
        }
    }

    /// Present bit (`P`, bit 7 of access byte).
    #[inline(always)]
    pub const fn is_present(self) -> bool {
        (self.access & 0x80) != 0
    }

    /// Descriptor Privilege Level (`DPL`, bits 6..=5 of access byte).
    #[inline(always)]
    pub const fn dpl(self) -> u8 {
        (self.access >> 5) & 3
    }

    /// Code/Data segment (`S=1`, bit 4 of access byte) vs System segment (`S=0`).
    #[inline(always)]
    pub const fn is_code_or_data(self) -> bool {
        (self.access & 0x10) != 0
    }

    /// Executable code segment (`S=1` and bit 3 = 1).
    #[inline(always)]
    pub const fn is_code(self) -> bool {
        (self.access & 0x18) == 0x18
    }

    /// Data segment (`S=1` and bit 3 = 0).
    #[inline(always)]
    pub const fn is_data(self) -> bool {
        (self.access & 0x18) == 0x10
    }

    /// Conforming code segment (`is_code()` and bit 2 = 1).
    #[inline(always)]
    pub const fn is_conforming(self) -> bool {
        self.is_code() && (self.access & 0x04) != 0
    }

    /// Expand-down data segment (`is_data()` and bit 2 = 1).
    #[inline(always)]
    pub const fn is_expand_down(self) -> bool {
        self.is_data() && (self.access & 0x04) != 0
    }

    /// Readable segment (any data segment, or readable code segment).
    #[inline(always)]
    pub const fn is_readable(self) -> bool {
        self.is_data() || (self.is_code() && (self.access & 0x02) != 0)
    }

    /// Writable data segment (`is_data()` and bit 1 = 1).
    #[inline(always)]
    pub const fn is_writable(self) -> bool {
        self.is_data() && (self.access & 0x02) != 0
    }

    /// Default 32-bit operand/address/stack size (`D/B`, bit 6 of gran byte).
    #[inline(always)]
    pub const fn is_32bit(self) -> bool {
        (self.gran & 0x40) != 0
    }

    /// System descriptor type (`access & 0x0F`).
    #[inline(always)]
    pub const fn sys_type(self) -> u8 {
        self.access & 0x0F
    }
}

/// Global/Interrupt Descriptor Table Register (`GDTR` / `IDTR`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DescriptorTableReg {
    pub base: u32,
    pub limit: u16,
}

impl DescriptorTableReg {
    #[inline]
    pub const fn new(base: u32, limit: u16) -> Self {
        Self { base, limit }
    }
}

/// System segment descriptor register (`LDTR` / `TR`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SystemSegReg {
    pub selector: u16,
    pub base: u32,
    pub limit: u32,
    pub access: u8,
    pub gran: u8,
    pub valid: bool,
}

impl SystemSegReg {
    #[inline]
    pub const fn empty() -> Self {
        Self {
            selector: 0,
            base: 0,
            limit: 0,
            access: 0,
            gran: 0,
            valid: false,
        }
    }

    /// True if this TSS descriptor is a 32-bit 80386 TSS (types 9 or 11).
    #[inline(always)]
    pub const fn is_32bit_tss(self) -> bool {
        let ty = self.access & 0x0F;
        ty == 9 || ty == 11
    }

    /// True if this TSS descriptor is a 16-bit 80286 TSS (types 1 or 3).
    #[inline(always)]
    pub const fn is_16bit_tss(self) -> bool {
        let ty = self.access & 0x0F;
        ty == 1 || ty == 3
    }
}

/// Direct-mapped 256-entry 4 KiB software TLB cache (host-only, rebuilt on restore).
pub const TLB_SIZE: usize = 256;

/// TLB entry flag: page is accessible from ring 3 (User).
pub const TLB_USER: u8 = 1 << 0;
/// TLB entry flag: page is writable.
pub const TLB_WRITABLE: u8 = 1 << 1;
/// TLB entry flag: PTE Dirty bit is already set in guest RAM.
pub const TLB_DIRTY: u8 = 1 << 2;

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct TlbEntry {
    pub vpn: u32,
    pub phys_page: u32,
    pub gen: u32,
    pub flags: u8,
}

/// Fast O(1)-flush 4 KiB page translation cache.
#[derive(Clone, Debug)]
pub struct TlbCache {
    pub entries: [TlbEntry; TLB_SIZE],
    pub gen: u32,
}

impl Default for TlbCache {
    fn default() -> Self {
        Self::new()
    }
}

impl TlbCache {
    #[inline]
    pub const fn new() -> Self {
        Self {
            entries: [TlbEntry {
                vpn: 0,
                phys_page: 0,
                gen: 0,
                flags: 0,
            }; TLB_SIZE],
            gen: 1,
        }
    }

    #[inline(always)]
    pub fn lookup(&self, vpn: u32) -> Option<TlbEntry> {
        let entry = self.entries[(vpn as usize) & (TLB_SIZE - 1)];
        if entry.gen == self.gen && entry.vpn == vpn {
            Some(entry)
        } else {
            None
        }
    }

    #[inline(always)]
    pub fn insert(&mut self, vpn: u32, phys_page: u32, flags: u8) {
        let slot = &mut self.entries[(vpn as usize) & (TLB_SIZE - 1)];
        slot.vpn = vpn;
        slot.phys_page = phys_page;
        slot.gen = self.gen;
        slot.flags = flags;
    }

    #[inline]
    pub fn flush_all(&mut self) {
        self.gen = self.gen.wrapping_add(1);
        if self.gen == 0 {
            self.gen = 1;
            for e in self.entries.iter_mut() {
                e.gen = 0;
            }
        }
    }

    #[inline]
    pub fn invlpg(&mut self, linear: u32) {
        let vpn = linear >> 12;
        let slot = &mut self.entries[(vpn as usize) & (TLB_SIZE - 1)];
        if slot.vpn == vpn {
            slot.gen = 0;
        }
    }
}

/// Complete architectural x86 CPU + x87 FPU state (plus non-serialized TLB & SMC write tracker).
#[derive(Clone, Debug)]
pub struct X86State {
    pub model: CpuModel,
    pub gpr: [u32; 8],
    pub eip: u32,
    pub eflags: u32,
    pub segs: [SegmentReg; 6],
    pub cpl: u8,
    pub gdtr: DescriptorTableReg,
    pub idtr: DescriptorTableReg,
    pub ldtr: SystemSegReg,
    pub tr: SystemSegReg,
    pub cr0: u32,
    pub cr2: u32,
    pub cr3: u32,
    pub dr: [u32; 8],
    pub tr_reg: [u32; 2],
    pub fpu: X87Fpu,
    pub fpu_present: bool,
    pub halted: bool,
    pub shutdown: bool,
    /// Remaining instructions during which maskable IRQs and TF traps are suppressed
    /// (`STI`, `MOV SS`, `POP SS` shadow).
    pub inhibit_irq: u8,
    /// Trap Flag sampled at the beginning of the current instruction.
    pub trap_pending: bool,
    /// Monotonic architectural cycle counter.
    pub cycles: u64,
    /// Non-serialized 4 KiB hardware TLB cache.
    pub tlb: TlbCache,
    /// Non-serialized physical 4 KiB pages written during the current instruction (SMC).
    pub dirty_pages: [u32; 4],
    pub dirty_page_count: u8,
    pub dirty_overflow: bool,
    /// Tracks nested exception delivery depth (`0` = normal, `1` = delivering fault, `2` = `#DF`).
    pub exception_depth: u8,
}

impl X86State {
    /// Construct and reset a new [`X86State`] for the requested [`CpuModel`].
    pub fn new(model: CpuModel) -> Self {
        let mut s = Self {
            model,
            gpr: [0; 8],
            eip: 0,
            eflags: eflags::RESERVED1,
            segs: [SegmentReg::new_real(0); 6],
            cpl: 0,
            gdtr: DescriptorTableReg::new(0, 0xFFFF),
            idtr: DescriptorTableReg::new(0, 0x03FF),
            ldtr: SystemSegReg::empty(),
            tr: SystemSegReg::empty(),
            cr0: 0,
            cr2: 0,
            cr3: 0,
            dr: [0; 8],
            tr_reg: [0; 2],
            fpu: X87Fpu::new(),
            fpu_present: model.is_386(),
            halted: false,
            shutdown: false,
            inhibit_irq: 0,
            trap_pending: false,
            cycles: 0,
            tlb: TlbCache::new(),
            dirty_pages: [0; 4],
            dirty_page_count: 0,
            dirty_overflow: false,
            exception_depth: 0,
        };
        s.reset();
        s
    }

    /// Perform an architectural hardware reset matching the selected [`CpuModel`].
    pub fn reset(&mut self) {
        self.gpr = [0; 8];
        for s in self.segs.iter_mut() {
            *s = SegmentReg::new_real(0);
        }
        self.cpl = 0;
        self.gdtr = DescriptorTableReg::new(0, 0xFFFF);
        self.idtr = DescriptorTableReg::new(0, 0x03FF);
        self.ldtr = SystemSegReg::empty();
        self.tr = SystemSegReg::empty();
        self.cr2 = 0;
        self.cr3 = 0;
        self.dr = [0; 8];
        self.dr[6] = 0xFFFF_0FF0;
        self.dr[7] = 0x0000_0400;
        self.tr_reg = [0; 2];
        self.fpu.reset();
        self.halted = false;
        self.shutdown = false;
        self.inhibit_irq = 0;
        self.trap_pending = false;
        self.tlb.flush_all();
        self.clear_dirty_pages();
        self.exception_depth = 0;

        match self.model {
            CpuModel::I8086 | CpuModel::I8088 | CpuModel::NecV30 | CpuModel::NecV30Mz => {
                self.segs[seg::CS] = SegmentReg::new_real_code(0xFFFF);
                self.eip = 0x0000;
                self.eflags = 0xF002;
                self.cr0 = 0;
            }
            CpuModel::I80286 => {
                self.segs[seg::CS] = SegmentReg {
                    selector: 0xF000,
                    base: 0x00FF_0000,
                    limit: 0xFFFF,
                    access: 0x9B,
                    gran: 0,
                    valid: true,
                };
                self.eip = 0xFFF0;
                self.eflags = 0x0002;
                self.cr0 = 0xFFF0;
                self.gpr[reg::EDX] = 0x0000_0200;
            }
            CpuModel::I80386 => {
                self.segs[seg::CS] = SegmentReg {
                    selector: 0xF000,
                    base: 0xFFFF_0000,
                    limit: 0xFFFF,
                    access: 0x9B,
                    gran: 0,
                    valid: true,
                };
                self.eip = 0xFFF0;
                self.eflags = 0x0002;
                self.cr0 = cr0::ET;
                self.gpr[reg::EDX] = 0x0000_0308;
            }
        }
    }

    /// Capture a compact deterministic SaveState snapshot (excluding host caches).
    pub fn snapshot(&self) -> X86Snapshot {
        X86Snapshot {
            model: self.model,
            gpr: self.gpr,
            eip: self.eip,
            eflags: self.eflags,
            segs: self.segs,
            cpl: self.cpl,
            gdtr: self.gdtr,
            idtr: self.idtr,
            ldtr: self.ldtr,
            tr: self.tr,
            cr0: self.cr0,
            cr2: self.cr2,
            cr3: self.cr3,
            dr: self.dr,
            tr_reg: self.tr_reg,
            fpu: self.fpu.snapshot(),
            fpu_present: self.fpu_present,
            halted: self.halted,
            shutdown: self.shutdown,
            inhibit_irq: self.inhibit_irq,
            trap_pending: self.trap_pending,
            cycles: self.cycles,
        }
    }

    /// Restore architectural state from an [`X86Snapshot`], flushing host caches.
    pub fn restore(&mut self, snap: &X86Snapshot) {
        self.model = snap.model;
        self.gpr = snap.gpr;
        self.eip = snap.eip;
        self.eflags = snap.eflags;
        self.segs = snap.segs;
        self.cpl = snap.cpl;
        self.gdtr = snap.gdtr;
        self.idtr = snap.idtr;
        self.ldtr = snap.ldtr;
        self.tr = snap.tr;
        self.cr0 = snap.cr0;
        self.cr2 = snap.cr2;
        self.cr3 = snap.cr3;
        self.dr = snap.dr;
        self.tr_reg = snap.tr_reg;
        self.fpu.restore(&snap.fpu);
        self.fpu_present = snap.fpu_present;
        self.halted = snap.halted;
        self.shutdown = snap.shutdown;
        self.inhibit_irq = snap.inhibit_irq;
        self.trap_pending = snap.trap_pending;
        self.cycles = snap.cycles;
        self.tlb.flush_all();
        self.clear_dirty_pages();
        self.exception_depth = 0;
    }

    /// Clear tracked physical write pages before executing an instruction.
    #[inline(always)]
    pub fn clear_dirty_pages(&mut self) {
        self.dirty_page_count = 0;
        self.dirty_overflow = false;
    }

    /// True if any physical SMC dirty pages (or bulk overflow) are currently pending flush.
    #[inline(always)]
    pub const fn has_dirty_pages(&self) -> bool {
        self.dirty_overflow || self.dirty_page_count > 0
    }

    /// Record a physical memory write at `phys_addr` for Stage 1 / Stage 2 SMC invalidation.
    #[inline(always)]
    pub fn record_dirty_phys(&mut self, phys_addr: u32) {
        let page = phys_addr & !0xFFF;
        let count = self.dirty_page_count as usize;
        for i in 0..count {
            if self.dirty_pages[i] == page {
                return;
            }
        }
        if count < self.dirty_pages.len() {
            self.dirty_pages[count] = page;
            self.dirty_page_count = (count + 1) as u8;
        } else {
            self.dirty_overflow = true;
        }
    }

    /// Mark the 4 KiB physical page containing `phys_addr` dirty for Stage 1 / Stage 2A / Stage 2B
    /// SMC cache invalidation (for use by HLE BIOS/DOS/PM hooks, DMA transfers, and memory remaps).
    #[inline(always)]
    pub fn mark_smc_page(&mut self, phys_addr: u32) {
        self.record_dirty_phys(phys_addr);
    }

    /// Mark all 4 KiB physical pages overlapping `[phys_addr, phys_addr + len)` dirty for SMC
    /// cache invalidation. Saturates in O(1) into a full cache flush (`dirty_overflow = true`)
    /// when more than 4 distinct pages are dirtied.
    #[inline]
    pub fn mark_smc_range(&mut self, phys_addr: u32, len: u32) {
        if len == 0 || self.dirty_overflow {
            return;
        }
        let first_page = phys_addr & !0xFFF;
        let last_page = phys_addr.saturating_add(len - 1) & !0xFFF;
        let mut page = first_page;
        loop {
            self.record_dirty_phys(page);
            if self.dirty_overflow || page == last_page {
                break;
            }
            page = page.wrapping_add(4096);
        }
    }

    /// Request full Stage 1 / Stage 2A / Stage 2B SMC block-cache invalidation (e.g., on EMS page
    /// remaps, ROM/RAM overlay bank switches, or bulk DMA loads).
    #[inline(always)]
    pub fn mark_smc_all(&mut self) {
        self.dirty_overflow = true;
    }

    /// Flush any pending SMC dirty pages recorded on `self` into `executor` and clear them.
    #[inline]
    pub fn flush_smc_to<E: crate::cache::BlockExecutor>(&mut self, executor: &mut E) {
        if self.dirty_overflow {
            executor.invalidate_all();
        } else {
            for i in 0..usize::from(self.dirty_page_count) {
                executor.invalidate_page(self.dirty_pages[i]);
            }
        }
        self.clear_dirty_pages();
    }

    /// True if the CPU is currently in protected mode (`CR0.PE == 1`).
    #[inline(always)]
    pub const fn is_pm(&self) -> bool {
        self.model.has_pm() && (self.cr0 & cr0::PE) != 0
    }

    /// True if the CPU is currently in Virtual-8086 mode (`PE == 1 && EFLAGS.VM == 1`).
    #[inline(always)]
    pub const fn is_v86(&self) -> bool {
        self.model.is_386() && (self.cr0 & cr0::PE) != 0 && (self.eflags & eflags::VM) != 0
    }

    /// True if 4 KiB hardware paging is active (`CR0.PE == 1 && CR0.PG == 1`).
    #[inline(always)]
    pub const fn is_paging(&self) -> bool {
        self.model.is_386() && (self.cr0 & (cr0::PE | cr0::PG)) == (cr0::PE | cr0::PG)
    }

    /// True if current code segment default operand/address size is 32-bit.
    #[inline(always)]
    pub const fn cs_is_32(&self) -> bool {
        self.model.is_386() && !self.is_v86() && self.segs[seg::CS].is_32bit()
    }

    /// True if current stack segment default stack pointer size is 32-bit.
    #[inline(always)]
    pub const fn ss_is_32(&self) -> bool {
        self.model.is_386() && !self.is_v86() && self.segs[seg::SS].is_32bit()
    }

    /// Current I/O Privilege Level (`0..=3`).
    #[inline(always)]
    pub const fn iopl(&self) -> u8 {
        ((self.eflags >> eflags::IOPL_SHIFT) & 3) as u8
    }

    /// Normalize an `EFLAGS` value according to architectural reserved bits for `self.model`.
    #[inline]
    pub const fn normalize_eflags(&self, val: u32) -> u32 {
        match self.model {
            CpuModel::I8086 | CpuModel::I8088 => (val & 0x0FD5) | 0xF002,
            CpuModel::NecV30 | CpuModel::NecV30Mz => (val & 0x0FD5) | 0xF002,
            CpuModel::I80286 => {
                if self.is_pm() {
                    (val & 0x7FD5) | 0x0002
                } else {
                    (val & 0x0FD5) | 0x0002
                }
            }
            // Intel 80386DX: bit 18 (AC) is 486+ and hardwired to 0 on 386DX so
            // DOS extenders / Towns OS CPU-detection routines accurately detect 80386DX.
            CpuModel::I80386 => (val & 0x0003_7FD5) | 0x0002,
        }
    }

    /// Read an 8-bit general register (`0..=3` = `AL,CL,DL,BL`; `4..=7` = `AH,CH,DH,BH`).
    #[inline(always)]
    pub const fn reg8(&self, idx: u8) -> u8 {
        let i = (idx & 3) as usize;
        if (idx & 4) == 0 {
            self.gpr[i] as u8
        } else {
            (self.gpr[i] >> 8) as u8
        }
    }

    /// Write an 8-bit general register.
    #[inline(always)]
    pub fn set_reg8(&mut self, idx: u8, val: u8) {
        let i = (idx & 3) as usize;
        if (idx & 4) == 0 {
            self.gpr[i] = (self.gpr[i] & 0xFFFF_FF00) | u32::from(val);
        } else {
            self.gpr[i] = (self.gpr[i] & 0xFFFF_00FF) | (u32::from(val) << 8);
        }
    }

    /// Read a 16-bit general register (`AX..DI`).
    #[inline(always)]
    pub const fn reg16(&self, idx: usize) -> u16 {
        self.gpr[idx & 7] as u16
    }

    /// Write a 16-bit general register (preserving upper 16 bits on 386).
    #[inline(always)]
    pub fn set_reg16(&mut self, idx: usize, val: u16) {
        let i = idx & 7;
        self.gpr[i] = (self.gpr[i] & 0xFFFF_0000) | u32::from(val);
    }

    /// Read a 32-bit general register (`EAX..EDI`).
    #[inline(always)]
    pub const fn reg32(&self, idx: usize) -> u32 {
        self.gpr[idx & 7]
    }

    /// Write a 32-bit general register.
    #[inline(always)]
    pub fn set_reg32(&mut self, idx: usize, val: u32) {
        self.gpr[idx & 7] = val;
    }

    /// Read `IP` (16-bit) or `EIP` (32-bit) masked appropriately for current mode.
    #[inline(always)]
    pub const fn effective_eip(&self) -> u32 {
        if self.cs_is_32() {
            self.eip
        } else {
            self.eip & 0xFFFF
        }
    }

    /// Set or clear a single EFLAGS bit.
    #[inline(always)]
    pub fn set_flag(&mut self, mask: u32, on: bool) {
        if on {
            self.eflags |= mask;
        } else {
            self.eflags &= !mask;
        }
    }

    /// Query whether a single EFLAGS bit is set.
    #[inline(always)]
    pub const fn flag(&self, mask: u32) -> bool {
        (self.eflags & mask) != 0
    }

    /// Pack execution-mode bits used to key Stage 1 decoded basic blocks.
    #[inline(always)]
    pub const fn mode_key(&self, a20: bool) -> u32 {
        let m = self.model as u32;
        let pm = if self.is_pm() { 1 << 3 } else { 0 };
        let v86 = if self.is_v86() { 1 << 4 } else { 0 };
        let pg = if self.is_paging() { 1 << 5 } else { 0 };
        let cs32 = if self.cs_is_32() { 1 << 6 } else { 0 };
        let ss32 = if self.ss_is_32() { 1 << 7 } else { 0 };
        let cpl = ((self.cpl & 3) as u32) << 8;
        let a20_bit = if a20 { 1 << 10 } else { 0 };
        let em_ts = if (self.cr0 & (cr0::EM | cr0::TS)) != 0 {
            1 << 11
        } else {
            0
        };
        m | pm | v86 | pg | cs32 | ss32 | cpl | a20_bit | em_ts
    }
}

/// Compact deterministic SaveState snapshot of [`X86State`].
///
/// Explicitly excludes host microarchitectural caches (`TlbCache`, `DecodedBlockCache`,
/// dirty-page buffers) so SaveState bytes are 100% bit-identical across CLI, WASM,
/// single-step interpreter, and Stage 1 block-cache execution.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct X86Snapshot {
    pub model: CpuModel,
    pub gpr: [u32; 8],
    pub eip: u32,
    pub eflags: u32,
    pub segs: [SegmentReg; 6],
    pub cpl: u8,
    pub gdtr: DescriptorTableReg,
    pub idtr: DescriptorTableReg,
    pub ldtr: SystemSegReg,
    pub tr: SystemSegReg,
    pub cr0: u32,
    pub cr2: u32,
    pub cr3: u32,
    pub dr: [u32; 8],
    pub tr_reg: [u32; 2],
    pub fpu: X87Snapshot,
    pub fpu_present: bool,
    pub halted: bool,
    pub shutdown: bool,
    pub inhibit_irq: u8,
    pub trap_pending: bool,
    pub cycles: u64,
}
