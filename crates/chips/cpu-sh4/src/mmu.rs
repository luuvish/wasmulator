// SPDX-License-Identifier: MIT
//! Hitachi SH-4 MMU (`4`-entry ITLB + `64`-entry UTLB), Store Queues (`SQ0`/`SQ1`),
//! `8 KiB` Operand Cache (OC) RAM mode, virtual address spaces (`P0/U0`, `P1`, `P2`,
//! `P3`, `P4`), and CCN register state.

/// Number of Instruction TLB entries (`4`).
pub const ITLB_ENTRIES: usize = 4;

/// Number of Unified TLB entries (`64`).
pub const UTLB_ENTRIES: usize = 64;

/// Operand Cache RAM mode size (`8 KiB` mapped at `0x7C00_0000..=0x7FFF_FFFF` when `CCR.ORA == 1`).
pub const OC_RAM_SIZE: usize = 8192;

/// SH-4 Processor Version Register (`PVR` at `0xFF00_0030`) for Dreamcast SH7091 / SH-4.
pub const SH4_PVR_DREAMCAST: u32 = 0x0402_05C1;

/// SH-4 `EXPEVT` exception event codes.
pub mod expevt {
    pub const POWER_ON_RESET: u32 = 0x000;
    pub const MANUAL_RESET: u32 = 0x020;
    pub const TLB_MISS_LOAD: u32 = 0x040;
    pub const TLB_MISS_STORE: u32 = 0x060;
    pub const INITIAL_PAGE_WRITE: u32 = 0x080;
    pub const TLB_PROT_LOAD: u32 = 0x0A0;
    pub const TLB_PROT_STORE: u32 = 0x0C0;
    pub const ADDR_ERROR_LOAD: u32 = 0x0E0;
    pub const ADDR_ERROR_STORE: u32 = 0x100;
    pub const FPU_EXCEPTION: u32 = 0x120;
    pub const TLB_MULTI_HIT: u32 = 0x140;
    pub const TRAPA: u32 = 0x160;
    pub const ILLEGAL_INSN: u32 = 0x180;
    pub const SLOT_ILLEGAL_INSN: u32 = 0x1A0;
    pub const FPU_DISABLE: u32 = 0x800;
    pub const SLOT_FPU_DISABLE: u32 = 0x820;
}

/// SH-4 `MMUCR` bit definitions.
pub mod mmucr_bit {
    /// Address Translation enable (`1` = MMU enabled).
    pub const AT: u32 = 1 << 0;
    /// TLB Invalidate (self-clearing on write `1`).
    pub const TI: u32 = 1 << 2;
    /// Single Virtual Memory mode (`1` = ignore ASID).
    pub const SV: u32 = 1 << 8;
    /// Store Queue Mode (`0` = user & priv allowed; `1` = priv only).
    pub const SQMD: u32 = 1 << 9;
    /// UTLB Replace Counter (`bits 15..=10`).
    pub const URC_SHIFT: u32 = 10;
    pub const URC_MASK: u32 = 0x3F << 10;
    /// UTLB Replace Boundary (`bits 23..=18`).
    pub const URB_SHIFT: u32 = 18;
    pub const URB_MASK: u32 = 0x3F << 18;
    /// ITLB LRU bits (`bits 31..=26`).
    pub const LRUI_SHIFT: u32 = 26;
    pub const LRUI_MASK: u32 = 0x3F << 26;
}

/// SH-4 `CCR` (Cache Control Register) bit definitions.
pub mod ccr_bit {
    /// Operand Cache Enable.
    pub const OCE: u32 = 1 << 0;
    /// Write-Through mode for P0/U0/P3.
    pub const WT: u32 = 1 << 1;
    /// Copy-Back mode for P1.
    pub const CB: u32 = 1 << 2;
    /// Operand Cache Invalidate (self-clearing).
    pub const OCI: u32 = 1 << 3;
    /// Operand Cache RAM mode (`8 KiB` at `0x7C00_0000..=0x7FFF_FFFF`).
    pub const ORA: u32 = 1 << 5;
    /// Operand Cache Index Enable.
    pub const OIX: u32 = 1 << 7;
    /// Instruction Cache Enable.
    pub const ICE: u32 = 1 << 8;
    /// Instruction Cache Invalidate (self-clearing -> bumps `icache_epoch`).
    pub const ICI: u32 = 1 << 11;
    /// Instruction Cache Index Enable.
    pub const IIX: u32 = 1 << 15;
}

/// Type of memory access being translated by the SH-4 MMU.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum AccessType {
    /// 16-bit instruction fetch.
    Fetch,
    /// Data read (`MOV.*`, `FMOV`, `MAC.*`, etc.).
    Read,
    /// Data write (`MOV.*`, `FMOV`, `MOVCA.L`, `TAS.B`, etc.).
    Write,
}

/// Target region resolved by SH-4 virtual address decoding / MMU translation.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ResolvedAddr {
    /// External 29-bit physical bus address (`0x0000_0000..=0x1BFF_FFFF`).
    External(u32),
    /// Internal `8 KiB` Operand Cache RAM offset (`0..8192`).
    OcRam(u16),
    /// Store Queue buffer write/read (`queue = 0|1`, `offset = 0..32`).
    StoreQueue { queue: u8, offset: u8 },
    /// Memory-mapped IC / OC / ITLB / UTLB direct arrays (`0xF000_0000..=0xF7FF_FFFF`).
    CacheTlbArray(u32),
    /// On-chip peripheral registers (`0xFC00_0000..=0xFFFF_FFFF` canonical P4 address).
    OnChipPeriph(u32),
}

/// Architectural MMU / Address Error fault returned by translation.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct MmuFault {
    /// SH-4 `EXPEVT` code (`0x040`, `0x060`, `0x080`, `0x0A0`, `0x0C0`, `0x0E0`, `0x100`, `0x140`).
    pub expevt: u32,
    /// Faulting 32-bit virtual address written to `TEA`.
    pub vaddr: u32,
    /// True if this fault routes to `VBR + 0x400` (TLB miss); false routes to `VBR + 0x100`.
    pub is_tlb_miss: bool,
    /// True if `PTEH.VPN` should be updated with `vaddr & 0xFFFF_FC00`.
    pub update_pteh: bool,
    /// True if TLB multi-hit occurred (triggers hardware reset).
    pub is_multi_hit: bool,
}

/// One entry in the `64`-entry Unified TLB (`UTLB`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct UtlbEntry {
    /// Virtual Page Number (`bits 31..=10`, low 10 bits zero).
    pub vpn: u32,
    /// Physical Page Number (`bits 28..=10`, low 10 bits zero).
    pub ppn: u32,
    /// 8-bit Address Space Identifier (`ASID`).
    pub asid: u8,
    /// Page size code: `0` = 1 KiB, `1` = 4 KiB, `2` = 64 KiB, `3` = 1 MiB.
    pub sz: u8,
    /// Protection bits `PR[1:0]`: `0`=priv-R, `1`=priv-RW, `2`=all-R, `3`=all-RW.
    pub pr: u8,
    /// PCMCIA space attribute (`PTEA.SA[2:0]`).
    pub sa: u8,
    /// Valid bit (`V`).
    pub valid: bool,
    /// Dirty bit (`D`).
    pub dirty: bool,
    /// Shared across ASIDs (`SH`).
    pub shared: bool,
    /// Cacheable (`C`).
    pub cacheable: bool,
    /// Write-through (`WT`).
    pub write_through: bool,
    /// Timing control (`PTEA.TC`).
    pub tc: bool,
}

impl UtlbEntry {
    /// Unmapped reset entry (`valid = false`).
    pub const EMPTY: Self = Self {
        vpn: 0,
        ppn: 0,
        asid: 0,
        sz: 0,
        pr: 0,
        sa: 0,
        valid: false,
        dirty: false,
        shared: false,
        cacheable: false,
        write_through: false,
        tc: false,
    };

    /// Return `(page_mask, offset_mask)` for this entry's page size `sz` (`0..=3`).
    #[inline(always)]
    pub const fn size_masks(sz: u8) -> (u32, u32) {
        match sz & 3 {
            0 => (0xFFFF_FC00, 0x0000_03FF), // 1 KiB
            1 => (0xFFFF_F000, 0x0000_0FFF), // 4 KiB
            2 => (0xFFFF_0000, 0x0000_FFFF), // 64 KiB
            _ => (0xFFF0_0000, 0x000F_FFFF), // 1 MiB
        }
    }

    /// True if this entry matches `(vaddr, cur_asid, sv)`.
    #[inline(always)]
    pub const fn matches(&self, vaddr: u32, cur_asid: u8, sv: bool) -> bool {
        if !self.valid {
            return false;
        }
        let (pmask, _) = Self::size_masks(self.sz);
        if (vaddr & pmask) != (self.vpn & pmask) {
            return false;
        }
        sv || self.shared || self.asid == cur_asid
    }

    /// Translate `vaddr` to a 29-bit physical address using this entry.
    #[inline(always)]
    pub const fn translate(&self, vaddr: u32) -> u32 {
        let (pmask, omask) = Self::size_masks(self.sz);
        ((self.ppn & pmask) | (vaddr & omask)) & 0x1FFF_FFFF
    }

    /// Construct from `PTEH`, `PTEL`, and `PTEA` register values (`LDTLB`).
    #[inline]
    pub const fn from_pte(pteh: u32, ptel: u32, ptea: u32) -> Self {
        let sz = ((((ptel >> 7) & 1) << 1) | ((ptel >> 4) & 1)) as u8;
        Self {
            vpn: pteh & 0xFFFF_FC00,
            ppn: ptel & 0x1FFF_FC00,
            asid: (pteh & 0xFF) as u8,
            sz,
            pr: ((ptel >> 5) & 3) as u8,
            sa: (ptea & 7) as u8,
            valid: (ptel & (1 << 8)) != 0,
            dirty: (ptel & (1 << 2)) != 0,
            shared: (ptel & (1 << 1)) != 0,
            cacheable: (ptel & (1 << 3)) != 0,
            write_through: (ptel & 1) != 0,
            tc: (ptea & (1 << 3)) != 0,
        }
    }

    /// Encode UTLB Address Array view (`0xF600_0000`).
    #[inline]
    pub const fn to_addr_array(&self) -> u32 {
        (self.vpn & 0xFFFF_FC00)
            | (if self.dirty { 1 << 9 } else { 0 })
            | (if self.valid { 1 << 8 } else { 0 })
            | (self.asid as u32)
    }

    /// Encode UTLB Data Array 1 view (`0xF700_0000`).
    #[inline]
    pub const fn to_data_array1(&self) -> u32 {
        (self.ppn & 0x1FFF_FC00)
            | (if self.valid { 1 << 8 } else { 0 })
            | (((self.sz as u32 >> 1) & 1) << 7)
            | (((self.pr as u32) & 3) << 5)
            | (((self.sz as u32) & 1) << 4)
            | (if self.cacheable { 1 << 3 } else { 0 })
            | (if self.dirty { 1 << 2 } else { 0 })
            | (if self.shared { 1 << 1 } else { 0 })
            | (if self.write_through { 1 } else { 0 })
    }

    /// Encode UTLB Data Array 2 view (`0xF780_0000`).
    #[inline]
    pub const fn to_data_array2(&self) -> u32 {
        (if self.tc { 1 << 3 } else { 0 }) | ((self.sa as u32) & 7)
    }
}

/// One entry in the `4`-entry Instruction TLB (`ITLB`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ItlbEntry {
    pub vpn: u32,
    pub ppn: u32,
    pub asid: u8,
    pub sz: u8,
    /// Instruction fetch user-execute permission (`bit 1` of UTLB `PR`; `1` = user+priv, `0` = priv only).
    pub pr_user: bool,
    pub sa: u8,
    pub valid: bool,
    pub shared: bool,
    pub cacheable: bool,
    pub tc: bool,
}

impl ItlbEntry {
    pub const EMPTY: Self = Self {
        vpn: 0,
        ppn: 0,
        asid: 0,
        sz: 0,
        pr_user: false,
        sa: 0,
        valid: false,
        shared: false,
        cacheable: false,
        tc: false,
    };

    #[inline]
    pub const fn from_utlb(u: UtlbEntry) -> Self {
        Self {
            vpn: u.vpn,
            ppn: u.ppn,
            asid: u.asid,
            sz: u.sz,
            pr_user: (u.pr & 2) != 0,
            sa: u.sa,
            valid: u.valid,
            shared: u.shared,
            cacheable: u.cacheable,
            tc: u.tc,
        }
    }

    #[inline(always)]
    pub const fn matches(&self, vaddr: u32, cur_asid: u8, sv: bool) -> bool {
        if !self.valid {
            return false;
        }
        let (pmask, _) = UtlbEntry::size_masks(self.sz);
        if (vaddr & pmask) != (self.vpn & pmask) {
            return false;
        }
        sv || self.shared || self.asid == cur_asid
    }

    #[inline(always)]
    pub const fn translate(&self, vaddr: u32) -> u32 {
        let (pmask, omask) = UtlbEntry::size_masks(self.sz);
        ((self.ppn & pmask) | (vaddr & omask)) & 0x1FFF_FFFF
    }

    #[inline]
    pub const fn to_addr_array(&self) -> u32 {
        (self.vpn & 0xFFFF_FC00) | (if self.valid { 1 << 8 } else { 0 }) | (self.asid as u32)
    }

    #[inline]
    pub const fn to_data_array1(&self) -> u32 {
        (self.ppn & 0x1FFF_FC00)
            | (if self.valid { 1 << 8 } else { 0 })
            | (((self.sz as u32 >> 1) & 1) << 7)
            | (if self.pr_user { 1 << 6 } else { 0 })
            | (((self.sz as u32) & 1) << 4)
            | (if self.cacheable { 1 << 3 } else { 0 })
            | (if self.shared { 1 << 1 } else { 0 })
    }

    #[inline]
    pub const fn to_data_array2(&self) -> u32 {
        (if self.tc { 1 << 3 } else { 0 }) | ((self.sa as u32) & 7)
    }
}

#[cfg(feature = "serde")]
mod serde_helpers {
    use super::{UtlbEntry, OC_RAM_SIZE, UTLB_ENTRIES};
    use serde::de::{SeqAccess, Visitor};
    use serde::ser::SerializeTuple;
    use serde::{Deserializer, Serializer};

    pub fn serialize_utlb<S: Serializer>(
        arr: &[UtlbEntry; UTLB_ENTRIES],
        s: S,
    ) -> Result<S::Ok, S::Error> {
        let mut tup = s.serialize_tuple(UTLB_ENTRIES)?;
        for elem in arr {
            tup.serialize_element(elem)?;
        }
        tup.end()
    }

    pub fn deserialize_utlb<'de, D: Deserializer<'de>>(
        d: D,
    ) -> Result<[UtlbEntry; UTLB_ENTRIES], D::Error> {
        struct UtlbVisitor;
        impl<'de> Visitor<'de> for UtlbVisitor {
            type Value = [UtlbEntry; UTLB_ENTRIES];
            fn expecting(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                f.write_str("a 64-entry UTLB array")
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut out = [UtlbEntry::EMPTY; UTLB_ENTRIES];
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = seq
                        .next_element()?
                        .ok_or_else(|| serde::de::Error::invalid_length(i, &self))?;
                }
                Ok(out)
            }
        }
        d.deserialize_tuple(UTLB_ENTRIES, UtlbVisitor)
    }

    pub fn serialize_oc_ram<S: Serializer>(
        arr: &[u8; OC_RAM_SIZE],
        s: S,
    ) -> Result<S::Ok, S::Error> {
        s.serialize_bytes(arr)
    }

    pub fn deserialize_oc_ram<'de, D: Deserializer<'de>>(
        d: D,
    ) -> Result<[u8; OC_RAM_SIZE], D::Error> {
        struct BytesVisitor;
        impl<'de> Visitor<'de> for BytesVisitor {
            type Value = [u8; OC_RAM_SIZE];
            fn expecting(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                f.write_str("an 8192-byte OC RAM buffer")
            }
            fn visit_bytes<E: serde::de::Error>(self, v: &[u8]) -> Result<Self::Value, E> {
                if v.len() != OC_RAM_SIZE {
                    return Err(E::invalid_length(v.len(), &self));
                }
                let mut out = [0u8; OC_RAM_SIZE];
                out.copy_from_slice(v);
                Ok(out)
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut out = [0u8; OC_RAM_SIZE];
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = seq
                        .next_element()?
                        .ok_or_else(|| serde::de::Error::invalid_length(i, &self))?;
                }
                Ok(out)
            }
        }
        d.deserialize_bytes(BytesVisitor)
    }
}

/// Complete SH-4 CCN, MMU (`4`-entry ITLB + `64`-entry UTLB), Store Queues (`SQ0`/`SQ1`),
/// and `8 KiB` Operand Cache RAM state.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MmuState {
    /// Page Table Entry High (`0xFF00_0000`: VPN[31:10] | ASID[7:0]).
    pub pteh: u32,
    /// Page Table Entry Low (`0xFF00_0004`).
    pub ptel: u32,
    /// Page Table Entry Assistance (`0xFF00_0034`).
    pub ptea: u32,
    /// Translation Table Base (`0xFF00_0008`).
    pub ttb: u32,
    /// TLB Exception Address (`0xFF00_000C`).
    pub tea: u32,
    /// MMU Control Register (`0xFF00_0010`).
    pub mmucr: u32,
    /// Cache Control Register (`0xFF00_001C`).
    pub ccr: u32,
    /// UBC BASRA (`0xFF00_0014`) and BASRB (`0xFF00_0018`).
    pub basra: u8,
    pub basrb: u8,
    /// `TRAPA` Exception Register (`0xFF00_0020`).
    pub tra: u32,
    /// Exception Event Register (`0xFF00_0024`).
    pub expevt: u32,
    /// Interrupt Event Register (`0xFF00_0028`).
    pub intevt: u32,
    /// Store Queue Address Control Registers `QACR0` (`0xFF00_0038`) & `QACR1` (`0xFF00_003C`).
    pub qacr: [u32; 2],
    /// Two 32-byte Store Queue burst buffers (`SQ0`, `SQ1`).
    pub sq: [[u8; 32]; 2],
    /// `4`-entry Instruction TLB.
    pub itlb: [ItlbEntry; ITLB_ENTRIES],
    /// Next round-robin ITLB replacement index (`0..4`).
    pub itlb_next: u8,
    /// `64`-entry Unified TLB.
    #[cfg_attr(
        feature = "serde",
        serde(
            serialize_with = "serde_helpers::serialize_utlb",
            deserialize_with = "serde_helpers::deserialize_utlb"
        )
    )]
    pub utlb: [UtlbEntry; UTLB_ENTRIES],
    /// `8 KiB` Operand Cache RAM buffer (`CCR.ORA == 1` at `0x7C00_0000..=0x7FFF_FFFF`).
    #[cfg_attr(
        feature = "serde",
        serde(
            serialize_with = "serde_helpers::serialize_oc_ram",
            deserialize_with = "serde_helpers::deserialize_oc_ram"
        )
    )]
    pub oc_ram: [u8; OC_RAM_SIZE],
    /// Monotonic epoch incremented on any TLB/ASID/AT modification (Fastmem hook).
    pub tlb_epoch: u64,
}

impl Default for MmuState {
    fn default() -> Self {
        Self::new()
    }
}

impl MmuState {
    /// Construct deterministic power-on reset MMU / Store Queue / OC RAM state.
    pub const fn new() -> Self {
        Self {
            pteh: 0,
            ptel: 0,
            ptea: 0,
            ttb: 0,
            tea: 0,
            mmucr: 0,
            ccr: 0,
            basra: 0,
            basrb: 0,
            tra: 0,
            expevt: expevt::POWER_ON_RESET,
            intevt: 0,
            qacr: [0; 2],
            sq: [[0; 32]; 2],
            itlb: [ItlbEntry::EMPTY; ITLB_ENTRIES],
            itlb_next: 0,
            utlb: [UtlbEntry::EMPTY; UTLB_ENTRIES],
            oc_ram: [0; OC_RAM_SIZE],
            tlb_epoch: 0,
        }
    }

    /// Reset all MMU, CCN, Store Queue, and OC RAM state.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// True if MMU address translation is enabled (`MMUCR.AT == 1`).
    #[inline(always)]
    pub const fn mmu_enabled(&self) -> bool {
        (self.mmucr & mmucr_bit::AT) != 0
    }

    /// True if Single Virtual Memory mode is enabled (`MMUCR.SV == 1`).
    #[inline(always)]
    pub const fn sv(&self) -> bool {
        (self.mmucr & mmucr_bit::SV) != 0
    }

    /// True if Store Queues are restricted to privileged mode (`MMUCR.SQMD == 1`).
    #[inline(always)]
    pub const fn sqmd(&self) -> bool {
        (self.mmucr & mmucr_bit::SQMD) != 0
    }

    /// True if `8 KiB` Operand Cache RAM mode is enabled (`CCR.ORA == 1`).
    #[inline(always)]
    pub const fn oc_ram_enabled(&self) -> bool {
        (self.ccr & ccr_bit::ORA) != 0
    }

    /// Current 8-bit `PTEH.ASID`.
    #[inline(always)]
    pub const fn asid(&self) -> u8 {
        (self.pteh & 0xFF) as u8
    }

    /// Current 6-bit `MMUCR.URC` replacement counter (`0..64`).
    #[inline(always)]
    pub const fn urc(&self) -> usize {
        ((self.mmucr & mmucr_bit::URC_MASK) >> mmucr_bit::URC_SHIFT) as usize
    }

    /// Current 6-bit `MMUCR.URB` replacement boundary (`0..64`).
    #[inline(always)]
    pub const fn urb(&self) -> usize {
        ((self.mmucr & mmucr_bit::URB_MASK) >> mmucr_bit::URB_SHIFT) as usize
    }

    /// Advance `MMUCR.URC` on TLB miss (wrapping to 0 when `URC == URB`, or modulo 64 if `URB == 0`).
    #[inline]
    pub fn advance_urc(&mut self) {
        let mut urc = self.urc().wrapping_add(1) & 0x3F;
        let urb = self.urb();
        if urb != 0 && urc == urb {
            urc = 0;
        }
        self.mmucr = (self.mmucr & !mmucr_bit::URC_MASK) | ((urc as u32) << mmucr_bit::URC_SHIFT);
    }

    /// Invalidate all ITLB and UTLB entries and bump `tlb_epoch`.
    pub fn invalidate_all_tlb(&mut self) {
        for entry in self.itlb.iter_mut() {
            entry.valid = false;
        }
        for entry in self.utlb.iter_mut() {
            entry.valid = false;
        }
        self.itlb_next = 0;
        self.tlb_epoch = self.tlb_epoch.wrapping_add(1);
    }

    /// Execute `LDTLB`: load `utlb[MMUCR.URC]` from `PTEH`, `PTEL`, `PTEA` and bump `tlb_epoch`.
    pub fn ldtlb(&mut self) {
        let idx = self.urc();
        self.utlb[idx] = UtlbEntry::from_pte(self.pteh, self.ptel, self.ptea);
        self.tlb_epoch = self.tlb_epoch.wrapping_add(1);
    }

    /// Write `PTEH`, bumping `tlb_epoch` if `ASID` changed while MMU is enabled.
    #[inline]
    pub fn write_pteh(&mut self, val: u32) {
        let masked = val & 0xFFFF_FCFF;
        let asid_changed = (self.pteh & 0xFF) != (masked & 0xFF);
        self.pteh = masked;
        if asid_changed && self.mmu_enabled() {
            self.tlb_epoch = self.tlb_epoch.wrapping_add(1);
        }
    }

    /// Write `MMUCR`; handles self-clearing `TI` invalidation and bumps `tlb_epoch` on `AT`/`SV`/`TI`.
    pub fn write_mmucr(&mut self, val: u32) {
        let prev_at = self.mmu_enabled();
        let prev_sv = self.sv();
        let ti = (val & mmucr_bit::TI) != 0;
        // TI bit always reads back as 0.
        self.mmucr = val & !mmucr_bit::TI;
        if ti {
            self.invalidate_all_tlb();
        } else if prev_at != self.mmu_enabled() || prev_sv != self.sv() {
            self.tlb_epoch = self.tlb_epoch.wrapping_add(1);
        }
    }

    /// Write `CCR`; returns `true` if `CCR.ICI` (instruction cache invalidate) was requested.
    pub fn write_ccr(&mut self, val: u32) -> bool {
        let ici = (val & ccr_bit::ICI) != 0;
        // ICI and OCI are self-clearing on write.
        self.ccr = val & !(ccr_bit::ICI | ccr_bit::OCI);
        ici
    }

    /// Write `QACR0` (`idx = 0`) or `QACR1` (`idx = 1`).
    #[inline]
    pub fn write_qacr(&mut self, idx: usize, val: u32) {
        self.qacr[idx & 1] = val & 0x1C;
    }

    /// Record fault metadata (`TEA`, and `PTEH` / `MMUCR.URC` for TLB exceptions).
    #[inline]
    pub fn record_fault(&mut self, fault: MmuFault) {
        self.tea = fault.vaddr;
        if fault.update_pteh {
            self.pteh = (fault.vaddr & 0xFFFF_FC00) | (self.pteh & 0xFF);
        }
        if fault.is_tlb_miss {
            self.advance_urc();
        }
    }

    /// Side-effect-free instruction fetch address translation (for block decoding / trace).
    ///
    /// Does not modify ITLB refill state; consults ITLB then UTLB when `MMUCR.AT == 1`.
    pub fn translate_fetch_peek(&self, vaddr: u32, privileged: bool) -> Option<u32> {
        if (vaddr & 1) != 0 {
            return None;
        }
        // OC RAM is data-only on SH-4 (instruction fetch from P4 or OC RAM is invalid).
        match vaddr >> 29 {
            0..=3 => {
                // P0/U0
                if self.oc_ram_enabled() && (vaddr & 0xFC00_0000) == 0x7C00_0000 {
                    return None;
                }
                if !self.mmu_enabled() {
                    let paddr = vaddr & 0x1FFF_FFFF;
                    return if paddr < 0x1C00_0000 { Some(paddr) } else { None };
                }
                self.lookup_fetch_tlb_readonly(vaddr, privileged)
            }
            4 | 5 => {
                // P1 / P2 (privileged untranslated)
                if !privileged {
                    return None;
                }
                let paddr = vaddr & 0x1FFF_FFFF;
                if paddr < 0x1C00_0000 {
                    Some(paddr)
                } else {
                    None
                }
            }
            6 => {
                // P3 (privileged, MMU translated when AT == 1)
                if !privileged {
                    return None;
                }
                if !self.mmu_enabled() {
                    let paddr = vaddr & 0x1FFF_FFFF;
                    return if paddr < 0x1C00_0000 { Some(paddr) } else { None };
                }
                self.lookup_fetch_tlb_readonly(vaddr, privileged)
            }
            _ => None, // P4 cannot be executed
        }
    }

    fn lookup_fetch_tlb_readonly(&self, vaddr: u32, privileged: bool) -> Option<u32> {
        let asid = self.asid();
        let sv = self.sv();
        let mut hit: Option<&ItlbEntry> = None;
        for e in &self.itlb {
            if e.matches(vaddr, asid, sv) {
                if hit.is_some() {
                    return None;
                }
                hit = Some(e);
            }
        }
        if let Some(e) = hit {
            if !privileged && !e.pr_user {
                return None;
            }
            let paddr = e.translate(vaddr);
            return if paddr < 0x1C00_0000 { Some(paddr) } else { None };
        }
        let mut uhit: Option<&UtlbEntry> = None;
        for e in &self.utlb {
            if e.matches(vaddr, asid, sv) {
                if uhit.is_some() {
                    return None;
                }
                uhit = Some(e);
            }
        }
        let e = uhit?;
        if !privileged && (e.pr & 2) == 0 {
            return None;
        }
        let paddr = e.translate(vaddr);
        if paddr < 0x1C00_0000 {
            Some(paddr)
        } else {
            None
        }
    }

    /// Translate a virtual address for instruction fetch, data read, or data write.
    ///
    /// Checks privilege mode, alignment, OC RAM (`0x7C00_0000..=0x7FFF_FFFF`),
    /// Store Queues (`0xE000_0000..=0xE3FF_FFFF`), Cache/TLB arrays (`0xF000_0000..=0xF7FF_FFFF`),
    /// On-Chip Peripherals (`0xFC00_0000..=0xFFFF_FFFF`), and ITLB/UTLB mappings.
    pub fn translate(
        &mut self,
        vaddr: u32,
        access: AccessType,
        align_mask: u32,
        privileged: bool,
    ) -> Result<ResolvedAddr, MmuFault> {
        let addr_err_code = match access {
            AccessType::Fetch | AccessType::Read => expevt::ADDR_ERROR_LOAD,
            AccessType::Write => expevt::ADDR_ERROR_STORE,
        };

        // 1. Alignment check.
        if (vaddr & align_mask) != 0 {
            return Err(MmuFault {
                expevt: addr_err_code,
                vaddr,
                is_tlb_miss: false,
                update_pteh: false,
                is_multi_hit: false,
            });
        }

        // 2. Virtual space classification by top 3 bits (`vaddr >> 29`).
        match vaddr >> 29 {
            0..=3 => {
                // P0 / U0 (`0x0000_0000..=0x7FFF_FFFF`).
                if self.oc_ram_enabled() && (vaddr & 0xFC00_0000) == 0x7C00_0000 {
                    if access == AccessType::Fetch {
                        return Err(MmuFault {
                            expevt: expevt::ADDR_ERROR_LOAD,
                            vaddr,
                            is_tlb_miss: false,
                            update_pteh: false,
                            is_multi_hit: false,
                        });
                    }
                    return Ok(ResolvedAddr::OcRam((vaddr & 0x1FFF) as u16));
                }
                if !self.mmu_enabled() {
                    return Ok(Self::classify_physical(vaddr & 0x1FFF_FFFF));
                }
                let paddr = self.translate_tlb(vaddr, access, privileged)?;
                Ok(Self::classify_physical(paddr))
            }
            4 | 5 => {
                // P1 (`0x8000_0000..=0x9FFF_FFFF`) and P2 (`0xA000_0000..=0xBFFF_FFFF`):
                // Privileged only, untranslated direct 29-bit physical mapping.
                if !privileged {
                    return Err(MmuFault {
                        expevt: addr_err_code,
                        vaddr,
                        is_tlb_miss: false,
                        update_pteh: false,
                        is_multi_hit: false,
                    });
                }
                Ok(Self::classify_physical(vaddr & 0x1FFF_FFFF))
            }
            6 => {
                // P3 (`0xC000_0000..=0xDFFF_FFFF`): Privileged only, MMU-translated when AT == 1.
                if !privileged {
                    return Err(MmuFault {
                        expevt: addr_err_code,
                        vaddr,
                        is_tlb_miss: false,
                        update_pteh: false,
                        is_multi_hit: false,
                    });
                }
                if !self.mmu_enabled() {
                    return Ok(Self::classify_physical(vaddr & 0x1FFF_FFFF));
                }
                let paddr = self.translate_tlb(vaddr, access, privileged)?;
                Ok(Self::classify_physical(paddr))
            }
            _ => {
                // P4 (`0xE000_0000..=0xFFFF_FFFF`): Store Queues, Cache/TLB arrays, Peripherals.
                if access == AccessType::Fetch {
                    return Err(MmuFault {
                        expevt: expevt::ADDR_ERROR_LOAD,
                        vaddr,
                        is_tlb_miss: false,
                        update_pteh: false,
                        is_multi_hit: false,
                    });
                }
                if (vaddr & 0xFC00_0000) == 0xE000_0000 {
                    if !privileged && self.sqmd() {
                        return Err(MmuFault {
                            expevt: addr_err_code,
                            vaddr,
                            is_tlb_miss: false,
                            update_pteh: false,
                            is_multi_hit: false,
                        });
                    }
                    let queue = ((vaddr >> 5) & 1) as u8;
                    let offset = (vaddr & 0x1F) as u8;
                    return Ok(ResolvedAddr::StoreQueue { queue, offset });
                }
                if !privileged {
                    return Err(MmuFault {
                        expevt: addr_err_code,
                        vaddr,
                        is_tlb_miss: false,
                        update_pteh: false,
                        is_multi_hit: false,
                    });
                }
                if (0xF000_0000..0xF800_0000).contains(&vaddr) {
                    return Ok(ResolvedAddr::CacheTlbArray(vaddr));
                }
                if vaddr >= 0xFC00_0000 {
                    return Ok(ResolvedAddr::OnChipPeriph(vaddr));
                }
                // Unmapped P4 gap (`0xE400_0000..0xEFFF_FFFF`, `0xF800_0000..0xFBFF_FFFF`).
                Ok(ResolvedAddr::OnChipPeriph(vaddr))
            }
        }
    }

    #[inline(always)]
    const fn classify_physical(paddr: u32) -> ResolvedAddr {
        if paddr >= 0x1C00_0000 {
            ResolvedAddr::OnChipPeriph(paddr | 0xE000_0000)
        } else {
            ResolvedAddr::External(paddr)
        }
    }

    /// Perform ITLB / UTLB lookup with exact SH-4 protection, dirty-bit, and multi-hit rules.
    fn translate_tlb(
        &mut self,
        vaddr: u32,
        access: AccessType,
        privileged: bool,
    ) -> Result<u32, MmuFault> {
        let asid = self.asid();
        let sv = self.sv();

        if access == AccessType::Fetch {
            // 1. Probe 4-entry ITLB first.
            let mut itlb_hit: Option<usize> = None;
            for (i, e) in self.itlb.iter().enumerate() {
                if e.matches(vaddr, asid, sv) {
                    if itlb_hit.is_some() {
                        return Err(MmuFault {
                            expevt: expevt::TLB_MULTI_HIT,
                            vaddr,
                            is_tlb_miss: false,
                            update_pteh: true,
                            is_multi_hit: true,
                        });
                    }
                    itlb_hit = Some(i);
                }
            }
            if let Some(i) = itlb_hit {
                let e = self.itlb[i];
                if !privileged && !e.pr_user {
                    return Err(MmuFault {
                        expevt: expevt::TLB_PROT_LOAD,
                        vaddr,
                        is_tlb_miss: false,
                        update_pteh: true,
                        is_multi_hit: false,
                    });
                }
                return Ok(e.translate(vaddr));
            }

            // 2. ITLB miss -> search 64-entry UTLB and refill ITLB automatically on hit.
            let mut utlb_hit: Option<usize> = None;
            for (i, e) in self.utlb.iter().enumerate() {
                if e.matches(vaddr, asid, sv) {
                    if utlb_hit.is_some() {
                        return Err(MmuFault {
                            expevt: expevt::TLB_MULTI_HIT,
                            vaddr,
                            is_tlb_miss: false,
                            update_pteh: true,
                            is_multi_hit: true,
                        });
                    }
                    utlb_hit = Some(i);
                }
            }
            let Some(ui) = utlb_hit else {
                return Err(MmuFault {
                    expevt: expevt::TLB_MISS_LOAD,
                    vaddr,
                    is_tlb_miss: true,
                    update_pteh: true,
                    is_multi_hit: false,
                });
            };
            let ue = self.utlb[ui];
            let slot = (self.itlb_next as usize) & (ITLB_ENTRIES - 1);
            self.itlb[slot] = ItlbEntry::from_utlb(ue);
            self.itlb_next = self.itlb_next.wrapping_add(1) & 3;

            if !privileged && (ue.pr & 2) == 0 {
                return Err(MmuFault {
                    expevt: expevt::TLB_PROT_LOAD,
                    vaddr,
                    is_tlb_miss: false,
                    update_pteh: true,
                    is_multi_hit: false,
                });
            }
            return Ok(ue.translate(vaddr));
        }

        // Data Read / Data Write -> probe 64-entry UTLB.
        let mut utlb_hit: Option<usize> = None;
        for (i, e) in self.utlb.iter().enumerate() {
            if e.matches(vaddr, asid, sv) {
                if utlb_hit.is_some() {
                    return Err(MmuFault {
                        expevt: expevt::TLB_MULTI_HIT,
                        vaddr,
                        is_tlb_miss: false,
                        update_pteh: true,
                        is_multi_hit: true,
                    });
                }
                utlb_hit = Some(i);
            }
        }
        let Some(ui) = utlb_hit else {
            return Err(MmuFault {
                expevt: if access == AccessType::Write {
                    expevt::TLB_MISS_STORE
                } else {
                    expevt::TLB_MISS_LOAD
                },
                vaddr,
                is_tlb_miss: true,
                update_pteh: true,
                is_multi_hit: false,
            });
        };

        let ue = self.utlb[ui];
        match access {
            AccessType::Read => {
                if !privileged && (ue.pr & 2) == 0 {
                    return Err(MmuFault {
                        expevt: expevt::TLB_PROT_LOAD,
                        vaddr,
                        is_tlb_miss: false,
                        update_pteh: true,
                        is_multi_hit: false,
                    });
                }
            }
            AccessType::Write => {
                let write_ok = if privileged {
                    (ue.pr & 1) != 0
                } else {
                    ue.pr == 3
                };
                if !write_ok {
                    return Err(MmuFault {
                        expevt: expevt::TLB_PROT_STORE,
                        vaddr,
                        is_tlb_miss: false,
                        update_pteh: true,
                        is_multi_hit: false,
                    });
                }
                if !ue.dirty {
                    return Err(MmuFault {
                        expevt: expevt::INITIAL_PAGE_WRITE,
                        vaddr,
                        is_tlb_miss: false,
                        update_pteh: true,
                        is_multi_hit: false,
                    });
                }
            }
            AccessType::Fetch => unreachable!(),
        }

        Ok(ue.translate(vaddr))
    }

    /// Resolve a Store Queue `PREF @Rn` burst destination (`(queue_idx, dest_paddr)`).
    ///
    /// When `MMUCR.AT == 0`, computes `((QACR0/1 & 0x1C) << 24) | (vaddr & 0x03FF_FFE0)`.
    /// When `MMUCR.AT == 1`, translates `vaddr & 0xFFFF_FFE0` through the UTLB.
    pub fn resolve_sq_pref(
        &mut self,
        vaddr: u32,
        privileged: bool,
    ) -> Result<(usize, u32), MmuFault> {
        if !privileged && self.sqmd() {
            return Err(MmuFault {
                expevt: expevt::ADDR_ERROR_LOAD,
                vaddr,
                is_tlb_miss: false,
                update_pteh: false,
                is_multi_hit: false,
            });
        }
        let q = ((vaddr >> 5) & 1) as usize;
        if !self.mmu_enabled() {
            let dest = ((self.qacr[q] & 0x1C) << 24) | (vaddr & 0x03FF_FFE0);
            Ok((q, dest))
        } else {
            let paddr = self.translate_tlb(vaddr & 0xFFFF_FFE0, AccessType::Write, privileged)?;
            Ok((q, paddr & 0x1FFF_FFE0))
        }
    }

    // ---- Store Queue Buffer Access ----

    #[inline]
    pub fn sq_read8(&self, q: u8, off: u8) -> u8 {
        self.sq[(q & 1) as usize][(off & 0x1F) as usize]
    }

    #[inline]
    pub fn sq_read16(&self, q: u8, off: u8) -> u16 {
        let buf = &self.sq[(q & 1) as usize];
        let o = (off & 0x1E) as usize;
        u16::from_le_bytes([buf[o], buf[o + 1]])
    }

    #[inline]
    pub fn sq_read32(&self, q: u8, off: u8) -> u32 {
        let buf = &self.sq[(q & 1) as usize];
        let o = (off & 0x1C) as usize;
        u32::from_le_bytes([buf[o], buf[o + 1], buf[o + 2], buf[o + 3]])
    }

    #[inline]
    pub fn sq_write8(&mut self, q: u8, off: u8, val: u8) {
        self.sq[(q & 1) as usize][(off & 0x1F) as usize] = val;
    }

    #[inline]
    pub fn sq_write16(&mut self, q: u8, off: u8, val: u16) {
        let buf = &mut self.sq[(q & 1) as usize];
        let o = (off & 0x1E) as usize;
        buf[o..o + 2].copy_from_slice(&val.to_le_bytes());
    }

    #[inline]
    pub fn sq_write32(&mut self, q: u8, off: u8, val: u32) {
        let buf = &mut self.sq[(q & 1) as usize];
        let o = (off & 0x1C) as usize;
        buf[o..o + 4].copy_from_slice(&val.to_le_bytes());
    }

    // ---- 8 KiB OC RAM Access ----

    #[inline]
    pub fn oc_ram_read8(&self, off: u16) -> u8 {
        self.oc_ram[(off as usize) & 0x1FFF]
    }

    #[inline]
    pub fn oc_ram_read16(&self, off: u16) -> u16 {
        let o = (off as usize) & 0x1FFE;
        u16::from_le_bytes([self.oc_ram[o], self.oc_ram[o + 1]])
    }

    #[inline]
    pub fn oc_ram_read32(&self, off: u16) -> u32 {
        let o = (off as usize) & 0x1FFC;
        u32::from_le_bytes([
            self.oc_ram[o],
            self.oc_ram[o + 1],
            self.oc_ram[o + 2],
            self.oc_ram[o + 3],
        ])
    }

    #[inline]
    pub fn oc_ram_write8(&mut self, off: u16, val: u8) {
        self.oc_ram[(off as usize) & 0x1FFF] = val;
    }

    #[inline]
    pub fn oc_ram_write16(&mut self, off: u16, val: u16) {
        let o = (off as usize) & 0x1FFE;
        self.oc_ram[o..o + 2].copy_from_slice(&val.to_le_bytes());
    }

    #[inline]
    pub fn oc_ram_write32(&mut self, off: u16, val: u32) {
        let o = (off as usize) & 0x1FFC;
        self.oc_ram[o..o + 4].copy_from_slice(&val.to_le_bytes());
    }

    // ---- Memory-Mapped ITLB / UTLB Direct Array Access (`0xF000_0000..0xF7FF_FFFF`) ----

    /// Read a 32-bit word from the P4 memory-mapped Cache/TLB direct arrays.
    pub fn read_cache_tlb_array(&self, vaddr: u32) -> u32 {
        match vaddr & 0xFF00_0000 {
            0xF200_0000 => {
                // ITLB Address Array (`bits 9..=8` select entry 0..3).
                let idx = ((vaddr >> 8) & 3) as usize;
                self.itlb[idx].to_addr_array()
            }
            0xF300_0000 => {
                // ITLB Data Array 1 (`bit 23 == 0`) or Array 2 (`bit 23 == 1`).
                let idx = ((vaddr >> 8) & 3) as usize;
                if (vaddr & 0x0080_0000) == 0 {
                    self.itlb[idx].to_data_array1()
                } else {
                    self.itlb[idx].to_data_array2()
                }
            }
            0xF600_0000 => {
                // UTLB Address Array (`bits 13..=8` select entry 0..63).
                let idx = ((vaddr >> 8) & 0x3F) as usize;
                self.utlb[idx].to_addr_array()
            }
            0xF700_0000 => {
                // UTLB Data Array 1 (`bit 23 == 0`) or Array 2 (`bit 23 == 1`).
                let idx = ((vaddr >> 8) & 0x3F) as usize;
                if (vaddr & 0x0080_0000) == 0 {
                    self.utlb[idx].to_data_array1()
                } else {
                    self.utlb[idx].to_data_array2()
                }
            }
            _ => 0,
        }
    }

    /// Write a 32-bit word to the P4 memory-mapped Cache/TLB direct arrays.
    ///
    /// Returns `(icache_dirty, tlb_dirty)` so the CPU can sync block caches and Fastmem hooks.
    pub fn write_cache_tlb_array(&mut self, vaddr: u32, val: u32) -> (bool, bool) {
        match vaddr & 0xFF00_0000 {
            0xF000_0000 | 0xF100_0000 => {
                // Direct IC address/data array write -> invalidate block cache.
                (true, false)
            }
            0xF200_0000 => {
                // ITLB Address Array (`A` bit 7 = associative search-and-update).
                if (vaddr & 0x80) != 0 {
                    let vpn = val & 0xFFFF_FC00;
                    let asid = (val & 0xFF) as u8;
                    let sv = self.sv();
                    for e in &mut self.itlb {
                        if e.matches(vpn, asid, sv) {
                            e.valid = (val & (1 << 8)) != 0;
                        }
                    }
                } else {
                    let idx = ((vaddr >> 8) & 3) as usize;
                    let e = &mut self.itlb[idx];
                    e.vpn = val & 0xFFFF_FC00;
                    e.valid = (val & (1 << 8)) != 0;
                    e.asid = (val & 0xFF) as u8;
                }
                self.tlb_epoch = self.tlb_epoch.wrapping_add(1);
                (false, true)
            }
            0xF300_0000 => {
                let idx = ((vaddr >> 8) & 3) as usize;
                let e = &mut self.itlb[idx];
                if (vaddr & 0x0080_0000) == 0 {
                    e.ppn = val & 0x1FFF_FC00;
                    e.valid = (val & (1 << 8)) != 0;
                    e.sz = ((((val >> 7) & 1) << 1) | ((val >> 4) & 1)) as u8;
                    e.pr_user = (val & (1 << 6)) != 0;
                    e.cacheable = (val & (1 << 3)) != 0;
                    e.shared = (val & (1 << 1)) != 0;
                } else {
                    e.tc = (val & (1 << 3)) != 0;
                    e.sa = (val & 7) as u8;
                }
                self.tlb_epoch = self.tlb_epoch.wrapping_add(1);
                (false, true)
            }
            0xF600_0000 => {
                // UTLB Address Array (`A` bit 7 = associative search-and-update).
                if (vaddr & 0x80) != 0 {
                    let vpn = val & 0xFFFF_FC00;
                    let asid = (val & 0xFF) as u8;
                    let sv = self.sv();
                    for e in &mut self.utlb {
                        if e.matches(vpn, asid, sv) {
                            e.dirty = (val & (1 << 9)) != 0;
                            e.valid = (val & (1 << 8)) != 0;
                        }
                    }
                } else {
                    let idx = ((vaddr >> 8) & 0x3F) as usize;
                    let e = &mut self.utlb[idx];
                    e.vpn = val & 0xFFFF_FC00;
                    e.dirty = (val & (1 << 9)) != 0;
                    e.valid = (val & (1 << 8)) != 0;
                    e.asid = (val & 0xFF) as u8;
                }
                self.tlb_epoch = self.tlb_epoch.wrapping_add(1);
                (false, true)
            }
            0xF700_0000 => {
                let idx = ((vaddr >> 8) & 0x3F) as usize;
                let e = &mut self.utlb[idx];
                if (vaddr & 0x0080_0000) == 0 {
                    e.ppn = val & 0x1FFF_FC00;
                    e.valid = (val & (1 << 8)) != 0;
                    e.sz = ((((val >> 7) & 1) << 1) | ((val >> 4) & 1)) as u8;
                    e.pr = ((val >> 5) & 3) as u8;
                    e.cacheable = (val & (1 << 3)) != 0;
                    e.dirty = (val & (1 << 2)) != 0;
                    e.shared = (val & (1 << 1)) != 0;
                    e.write_through = (val & 1) != 0;
                } else {
                    e.tc = (val & (1 << 3)) != 0;
                    e.sa = (val & 7) as u8;
                }
                self.tlb_epoch = self.tlb_epoch.wrapping_add(1);
                (false, true)
            }
            _ => (false, false),
        }
    }
}
