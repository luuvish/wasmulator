// SPDX-License-Identifier: MIT
//! NEC VR4300i COP0 System Control Coprocessor, 32-Entry Dual-Page TLB,
//! `Count`/`Compare` PClock/2 Timer IRQ, and `16 KiB` I-Cache / `8 KiB` D-Cache
//! Coherency Model.

/// Number of architectural dual-page TLB entries on NEC VR4300i.
pub const TLB_ENTRIES: usize = 32;

/// Number of `32`-byte lines in the `16 KiB` direct-mapped I-Cache.
pub const ICACHE_LINES: usize = 512;

/// Number of `16`-byte lines in the `8 KiB` direct-mapped D-Cache.
pub const DCACHE_LINES: usize = 512;

/// COP0 register indices (`$0..=$31`).
pub mod reg {
    pub const INDEX: u8 = 0;
    pub const RANDOM: u8 = 1;
    pub const ENTRY_LO0: u8 = 2;
    pub const ENTRY_LO1: u8 = 3;
    pub const CONTEXT: u8 = 4;
    pub const PAGE_MASK: u8 = 5;
    pub const WIRED: u8 = 6;
    pub const BAD_VADDR: u8 = 8;
    pub const COUNT: u8 = 9;
    pub const ENTRY_HI: u8 = 10;
    pub const COMPARE: u8 = 11;
    pub const STATUS: u8 = 12;
    pub const CAUSE: u8 = 13;
    pub const EPC: u8 = 14;
    pub const PRID: u8 = 15;
    pub const CONFIG: u8 = 16;
    pub const LL_ADDR: u8 = 17;
    pub const WATCH_LO: u8 = 18;
    pub const WATCH_HI: u8 = 19;
    pub const XCONTEXT: u8 = 20;
    pub const PERR: u8 = 26;
    pub const CACHE_ERR: u8 = 27;
    pub const TAG_LO: u8 = 28;
    pub const TAG_HI: u8 = 29;
    pub const ERROR_EPC: u8 = 30;
}

/// COP0 `Status` (`$12`) bit masks.
pub mod status {
    /// Global interrupt enable (`IE`, bit 0).
    pub const IE: u32 = 1 << 0;
    /// Exception level (`EXL`, bit 1).
    pub const EXL: u32 = 1 << 1;
    /// Error level (`ERL`, bit 2).
    pub const ERL: u32 = 1 << 2;
    /// Operating mode bits `KSU[1:0]` (bits 4..=3: `00` = Kernel, `01` = Supervisor, `10` = User).
    pub const KSU_MASK: u32 = 0x3 << 3;
    pub const KSU_KERNEL: u32 = 0x0 << 3;
    pub const KSU_SUPERVISOR: u32 = 0x1 << 3;
    pub const KSU_USER: u32 = 0x2 << 3;
    /// 64-bit User addressing & 64-bit ops in User mode (`UX`, bit 5).
    pub const UX: u32 = 1 << 5;
    /// 64-bit Supervisor addressing & 64-bit ops in Supervisor mode (`SX`, bit 6).
    pub const SX: u32 = 1 << 6;
    /// 64-bit Kernel addressing (`KX`, bit 7).
    pub const KX: u32 = 1 << 7;
    /// Interrupt mask bits `IM[7:0]` (bits 15..=8).
    pub const IM_MASK: u32 = 0x0000_FF00;
    /// RCP / MI external interrupt (`IM2`, bit 10).
    pub const IM2: u32 = 1 << 10;
    /// Internal `Count`/`Compare` timer interrupt (`IM7`, bit 15).
    pub const IM7: u32 = 1 << 15;
    /// Diagnostic status bits (`DE` 16, `CE` 17, `CH` 18, `SR` 20, `TS` 21, `BEV` 22, `ITS` 24).
    pub const BEV: u32 = 1 << 22;
    /// Reverse endianness in User mode (`RE`, bit 25).
    pub const RE: u32 = 1 << 25;
    /// Additional 16 floating-point registers (`FR`, bit 26: `1` = 32×64-bit, `0` = 16×64-bit paired).
    pub const FR: u32 = 1 << 26;
    /// Reduced power (`RP`, bit 27).
    pub const RP: u32 = 1 << 27;
    /// Coprocessor usable bits (`CU0..CU3`, bits 28..=31).
    pub const CU0: u32 = 1 << 28;
    pub const CU1: u32 = 1 << 29;
    pub const CU2: u32 = 1 << 30;
    pub const CU3: u32 = 1 << 31;
    /// Writable bits on VR4300i (`Status` mask excluding hardwired-0 bits 19, 23).
    pub const WRITE_MASK: u32 = 0xFF77_FFFF;
}

/// COP0 `Cause` (`$13`) bit masks.
pub mod cause {
    /// Exception code field (`ExcCode[4:0]`, bits 6..=2).
    pub const EXC_CODE_MASK: u32 = 0x0000_007C;
    /// Pending interrupt bits `IP[7:0]` (bits 15..=8).
    pub const IP_MASK: u32 = 0x0000_FF00;
    /// Software interrupt bits `IP[1:0]` (bits 9..=8, writable via `MTC0`).
    pub const IP_SW_MASK: u32 = 0x0000_0300;
    /// External hardware interrupt bits `IP[6:2]` (bits 14..=10).
    pub const IP_EXT_MASK: u32 = 0x0000_7C00;
    /// RCP / MI interrupt (`IP2`, bit 10).
    pub const IP2: u32 = 1 << 10;
    /// Internal `Count`/`Compare` timer interrupt (`IP7`, bit 15).
    pub const IP7: u32 = 1 << 15;
    /// Coprocessor error field (`CE[1:0]`, bits 29..=28).
    pub const CE_MASK: u32 = 0x3 << 28;
    /// Branch delay slot indicator (`BD`, bit 31).
    pub const BD: u32 = 1 << 31;
    /// Writable bits via `MTC0`: only `IP[1:0]`.
    pub const WRITE_MASK: u32 = IP_SW_MASK;
}

/// Architectural MIPS III / NEC VR4300i exception codes (`Cause.ExcCode[4:0]`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum ExceptionCode {
    /// External, software, or timer interrupt (`0`).
    Interrupt = 0,
    /// TLB Modified exception on store to clean (`D=0`) page (`1`).
    TlbModified = 1,
    /// TLB Refill / Invalid exception on load or instruction fetch (`2`).
    TlbLoad = 2,
    /// TLB Refill / Invalid exception on store (`3`).
    TlbStore = 3,
    /// Address Error on load or instruction fetch (`4`).
    AddressErrorLoad = 4,
    /// Address Error on store (`5`).
    AddressErrorStore = 5,
    /// Bus Error on instruction fetch (`6`).
    InstructionBusError = 6,
    /// Bus Error on data load or store (`7`).
    DataBusError = 7,
    /// `SYSCALL` instruction (`8`).
    Syscall = 8,
    /// `BREAK` instruction (`9`).
    Breakpoint = 9,
    /// Reserved / illegal instruction (`10`).
    ReservedInstruction = 10,
    /// Coprocessor Unusable (`11`).
    CoprocessorUnusable = 11,
    /// Signed integer arithmetic overflow (`12`).
    Overflow = 12,
    /// Conditional trap (`TEQ`/`TNE`/`TLT`/`TGE`*`, `13`).
    Trap = 13,
    /// IEEE-754 Floating-Point exception (`15`).
    FloatingPoint = 15,
    /// Watchpoint exception (`23`).
    Watch = 23,
}

/// Exception vector routing selector.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ExceptionVectorKind {
    /// Standard general exception vector (`+0x180`).
    General,
    /// 32-bit TLB Refill vector (`+0x000` when `EXL == 0`, else `+0x180`).
    TlbRefill32,
    /// 64-bit XTLB Refill vector (`+0x080` when `EXL == 0`, else `+0x180`).
    TlbRefill64,
}

/// Privilege level derived from `Status.{EXL, ERL, KSU}`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PrivilegeMode {
    Kernel,
    Supervisor,
    User,
}

/// Memory access type for virtual-to-physical translation.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum AccessType {
    Fetch,
    Load,
    Store,
}

/// Successful virtual-to-physical address translation result.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct TranslatedAddr {
    /// Translated 32-bit physical address.
    pub paddr: u32,
    /// Whether this access is cached (cacheable coherency attribute).
    pub cached: bool,
    /// True if translated via a TLB entry (false for direct KSEG0/KSEG1/XKPHYS/ERL).
    pub from_tlb: bool,
}

/// Translation fault produced by [`Cop0State::translate`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct TranslationFault {
    pub code: ExceptionCode,
    pub vector: ExceptionVectorKind,
    pub vaddr: u64,
    /// True for TLB faults (which also update `EntryHi.{R, VPN2}`), false for `AdEL`/`AdES`.
    pub update_entry_hi: bool,
}

/// One dual-page entry in the NEC VR4300i 32-entry TLB.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TlbEntry {
    /// Raw `PageMask` bits `24..=13` (`0x01FF_E000` mask: 4 KiB..16 MiB).
    pub page_mask: u32,
    /// Address region `EntryHi[63:62]` (`0=user, 1=supervisor, 3=kernel`).
    pub region: u8,
    /// Address space identifier `EntryHi[7:0]`.
    pub asid: u8,
    /// Global bit (`EntryLo0.G & EntryLo1.G`).
    pub global: bool,
    /// Virtual page number pair `EntryHi[39:13]` shifted to bit positions `39..=13`.
    pub vpn2: u64,
    /// Even-page `EntryLo0` (`PFN[25:6]`, `C[5:3]`, `D[2]`, `V[1]`).
    pub entry_lo0: u32,
    /// Odd-page `EntryLo1` (`PFN[25:6]`, `C[5:3]`, `D[2]`, `V[1]`).
    pub entry_lo1: u32,
}

impl TlbEntry {
    /// Unmapped KSEG0 TLB slot (`EntryHi = 0xFFFF_FFFF_8000_0000`, `V=0`, `G=0`),
    /// matching real N64 PIF / `osUnmapTLBAll` so unmapped KUSEG accesses (`0x0000_0000..`)
    /// miss cleanly to the TLB Refill vector (`+0x000`/`+0x080`) rather than TLB Invalid (`+0x180`).
    pub const UNMAPPED: Self = Self {
        page_mask: 0,
        region: 3,
        asid: 0,
        global: false,
        vpn2: 0x0000_00FF_8000_0000,
        entry_lo0: 0,
        entry_lo1: 0,
    };

    /// Extract the half-page size in bytes (`4 KiB`..`16 MiB`) for this entry.
    #[inline(always)]
    pub const fn page_size_bytes(&self) -> u32 {
        let m = (self.page_mask & 0x01FF_E000) | 0x1FFF;
        (m >> 1) + 1
    }

    /// Even/odd page selector bit mask in a virtual address (`1 << 12` for 4 KiB .. `1 << 24` for 16 MiB).
    #[inline(always)]
    pub const fn even_odd_bit(&self) -> u64 {
        let m = ((self.page_mask & 0x01FF_E000) | 0x1FFF) as u64;
        (m >> 1) + 1
    }

    /// Bitmask selecting the compared `VPN2` bits (`39..=13` minus `PageMask`).
    #[inline(always)]
    pub const fn vpn2_compare_mask(&self) -> u64 {
        0x0000_00FF_FFFF_E000 & !(self.page_mask as u64 & 0x01FF_E000)
    }

    /// True if this entry matches `(vaddr_region, vaddr_vpn, current_asid)`.
    #[inline(always)]
    pub const fn matches(&self, vaddr: u64, current_asid: u8) -> bool {
        if ((vaddr >> 62) as u8) != self.region {
            return false;
        }
        if !self.global && self.asid != current_asid {
            return false;
        }
        let mask = self.vpn2_compare_mask();
        (vaddr & mask) == (self.vpn2 & mask)
    }

    /// Select `EntryLo0` (even page) or `EntryLo1` (odd page) for `vaddr`.
    #[inline(always)]
    pub const fn select_entry_lo(&self, vaddr: u64) -> u32 {
        if (vaddr & self.even_odd_bit()) != 0 {
            self.entry_lo1
        } else {
            self.entry_lo0
        }
    }
}

/// Compact tag/valid metadata for `16 KiB` I-Cache & `8 KiB` D-Cache coherency
/// (`CACHE` `Index Load Tag` / `Index Store Tag` / invalidation tracking).
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CacheTagState {
    /// I-Cache line tags (`512` × 32-byte lines = `16 KiB`; bit 0 = valid, bits 31..12 = ptag).
    #[cfg_attr(feature = "serde", serde(with = "serde_cache_array"))]
    pub icache_tags: [u32; ICACHE_LINES],
    /// D-Cache line tags (`512` × 16-byte lines = `8 KiB`; bit 0 = valid, bit 1 = dirty, bits 31..12 = ptag).
    #[cfg_attr(feature = "serde", serde(with = "serde_cache_array"))]
    pub dcache_tags: [u32; DCACHE_LINES],
}

#[cfg(feature = "serde")]
mod serde_cache_array {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S: Serializer, const N: usize>(
        arr: &[u32; N],
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        arr.as_slice().serialize(serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>, const N: usize>(
        deserializer: D,
    ) -> Result<[u32; N], D::Error> {
        #[cfg(feature = "alloc")]
        {
            let v = alloc::vec::Vec::<u32>::deserialize(deserializer)?;
            if v.len() != N {
                return Err(serde::de::Error::invalid_length(v.len(), &"512 u32 tags"));
            }
            let mut out = [0u32; N];
            out.copy_from_slice(&v);
            Ok(out)
        }
        #[cfg(not(feature = "alloc"))]
        {
            struct Visitor<const M: usize>;
            impl<'de, const M: usize> serde::de::Visitor<'de> for Visitor<M> {
                type Value = [u32; M];
                fn expecting(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                    write!(f, "an array of {M} u32 elements")
                }
                fn visit_seq<A: serde::de::SeqAccess<'de>>(
                    self,
                    mut seq: A,
                ) -> Result<Self::Value, A::Error> {
                    let mut out = [0u32; M];
                    for (i, slot) in out.iter_mut().enumerate() {
                        *slot = seq
                            .next_element()?
                            .ok_or_else(|| serde::de::Error::invalid_length(i, &self))?;
                    }
                    Ok(out)
                }
            }
            deserializer.deserialize_seq(Visitor::<N>)
        }
    }
}

impl Default for CacheTagState {
    fn default() -> Self {
        Self::new()
    }
}

impl CacheTagState {
    pub const fn new() -> Self {
        Self {
            icache_tags: [0; ICACHE_LINES],
            dcache_tags: [0; DCACHE_LINES],
        }
    }
}

/// Complete guest-only NEC VR4300i COP0 architectural state.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Cop0State {
    /// Full 64-bit backing storage for all 32 COP0 registers (`$0..=$31`).
    pub regs: [u64; 32],
    /// 32-entry dual-page hardware TLB.
    pub tlb: [TlbEntry; TLB_ENTRIES],
    /// Half-cycle accumulator for `Count` (`Count` increments every 2 PClock cycles).
    pub count_half: u8,
    /// True once `Compare` has been written (arms `IP7` timer matching).
    pub timer_armed: bool,
    /// Monotonic Fastmem TLB invalidation epoch incremented on every TLB/ASID mutation.
    pub tlb_epoch: u64,
    /// `16 KiB` I-Cache & `8 KiB` D-Cache tag coherency metadata.
    pub cache_tags: CacheTagState,
}

impl Default for Cop0State {
    fn default() -> Self {
        Self::new()
    }
}

impl Cop0State {
    /// Architectural NEC VR4300i `PRId` (`0x0000_0B22`, rev 2.2).
    pub const DEFAULT_PRID: u32 = 0x0000_0B22;
    /// Standard N64 VR4300i `Config` (`0x7006_E463`: BE=1, EC=111, K0=3 writeback).
    pub const DEFAULT_CONFIG: u32 = 0x7006_E463;
    /// Default reset `Status`: `CU0 | CU1 | FR` (`0x3400_0000`: Kernel mode, 32×64-bit FPU enabled).
    pub const DEFAULT_STATUS: u32 = status::CU0 | status::CU1 | status::FR;

    /// Construct deterministic reset NEC VR4300i COP0 state.
    pub const fn new() -> Self {
        let mut regs = [0u64; 32];
        regs[reg::RANDOM as usize] = 31;
        regs[reg::STATUS as usize] = Self::DEFAULT_STATUS as u64;
        regs[reg::EPC as usize] = u64::MAX;
        regs[reg::PRID as usize] = Self::DEFAULT_PRID as u64;
        regs[reg::CONFIG as usize] = Self::DEFAULT_CONFIG as u64;
        regs[reg::ERROR_EPC as usize] = u64::MAX;
        Self {
            regs,
            tlb: [TlbEntry::UNMAPPED; TLB_ENTRIES],
            count_half: 0,
            timer_armed: false,
            tlb_epoch: 0,
            cache_tags: CacheTagState::new(),
        }
    }

    /// Reset all COP0 registers, TLB entries, timer, and cache tags.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    // ---- Register Accessors ----

    /// Read 32-bit COP0 register (`MFC0`: returns 32-bit value; caller sign-extends to 64 bits).
    #[inline]
    pub const fn read32(&self, rd: u8) -> u32 {
        self.read64(rd) as u32
    }

    /// Read 64-bit COP0 register (`DMFC0`).
    ///
    /// 64-bit architectural registers (`Context`, `BadVAddr`, `EntryHi`, `EPC`,
    /// `XContext`, `ErrorEPC`) return all 64 bits; 32-bit registers return their
    /// sign-extended 32-bit value.
    #[inline]
    pub const fn read64(&self, rd: u8) -> u64 {
        let r = rd & 0x1F;
        match r {
            reg::CONTEXT
            | reg::BAD_VADDR
            | reg::ENTRY_HI
            | reg::EPC
            | reg::XCONTEXT
            | reg::ERROR_EPC => self.regs[r as usize],
            // Unimplemented/reserved COP0 registers read as 0 on VR4300i.
            7 | 21..=25 | 27 | 29 | 31 => 0,
            _ => (self.regs[r as usize] as u32 as i32 as i64) as u64,
        }
    }

    /// Write 32-bit value to COP0 register (`MTC0`).
    ///
    /// For 64-bit COP0 registers, VR4300i sign-extends the 32-bit operand to 64 bits.
    #[inline]
    pub fn write32(&mut self, rd: u8, val: u32) {
        self.write64(rd, (val as i32 as i64) as u64);
    }

    /// Write 64-bit value to COP0 register (`DMTC0`).
    #[inline]
    pub fn write64(&mut self, rd: u8, val: u64) {
        let r = rd & 0x1F;
        let v32 = val as u32;
        match r {
            reg::INDEX => {
                // Bit 31 (P) is read-only for software writes; low 6 bits writable.
                let prev_p = (self.regs[r as usize] as u32) & 0x8000_0000;
                self.regs[r as usize] = u64::from(prev_p | (v32 & 0x0000_003F));
            }
            reg::RANDOM | reg::BAD_VADDR | reg::PRID | reg::CACHE_ERR | reg::TAG_HI => {
                // Read-only registers.
            }
            reg::ENTRY_LO0 | reg::ENTRY_LO1 => {
                self.regs[r as usize] = u64::from(v32 & 0x3FFF_FFFF);
            }
            reg::CONTEXT => {
                // PTEBase (bits 63..23) writable; BadVPN2 (22..4) preserved; bits 3..0 = 0.
                let prev = self.regs[r as usize] & 0x0000_0000_007F_FFF0;
                self.regs[r as usize] = (val & 0xFFFF_FFFF_FF80_0000) | prev;
            }
            reg::PAGE_MASK => {
                self.regs[r as usize] = u64::from(v32 & 0x01FF_E000);
            }
            reg::WIRED => {
                self.regs[r as usize] = u64::from(v32 & 0x0000_003F);
                // Writing Wired resets Random to 31 per MIPS III / VR4300i spec.
                self.regs[reg::RANDOM as usize] = 31;
            }
            reg::COUNT => {
                self.regs[r as usize] = u64::from(v32);
                self.count_half = 0;
            }
            reg::ENTRY_HI => {
                let prev_asid = (self.regs[r as usize] & 0xFF) as u8;
                let masked = val & 0xC000_00FF_FFFF_E0FF;
                self.regs[r as usize] = masked;
                let new_asid = (masked & 0xFF) as u8;
                if new_asid != prev_asid {
                    self.tlb_epoch = self.tlb_epoch.wrapping_add(1);
                }
            }
            reg::COMPARE => {
                self.regs[r as usize] = u64::from(v32);
                // Writing Compare acknowledges and clears timer interrupt IP7.
                self.regs[reg::CAUSE as usize] &= !u64::from(cause::IP7);
                self.timer_armed = true;
            }
            reg::STATUS => {
                self.regs[r as usize] = u64::from(v32 & status::WRITE_MASK);
            }
            reg::CAUSE => {
                let cur = self.regs[r as usize] as u32;
                let next = (cur & !cause::WRITE_MASK) | (v32 & cause::WRITE_MASK);
                self.regs[r as usize] = u64::from(next);
            }
            reg::EPC | reg::ERROR_EPC => {
                self.regs[r as usize] = val;
            }
            reg::CONFIG => {
                // On VR4300i: K0 (bits 2..0), CU (bit 3), BE is hardwired 1, EP (bits 27..24).
                let ro_mask = !0x0F00_000Fu32;
                let cur = self.regs[r as usize] as u32;
                self.regs[r as usize] = u64::from((cur & ro_mask) | (v32 & !ro_mask));
            }
            reg::LL_ADDR => {
                self.regs[r as usize] = u64::from(v32);
            }
            reg::WATCH_LO => {
                // Bit 2 is always 0.
                self.regs[r as usize] = u64::from(v32 & 0xFFFF_FFFB);
            }
            reg::WATCH_HI => {
                self.regs[r as usize] = u64::from(v32 & 0x0000_000F);
            }
            reg::XCONTEXT => {
                // PTEBase (bits 63..33) writable; R + BadVPN2 (32..4) preserved; bits 3..0 = 0.
                let prev = self.regs[r as usize] & 0x0000_0001_FFFF_FFF0;
                self.regs[r as usize] = (val & 0xFFFF_FFFE_0000_0000) | prev;
            }
            reg::PERR => {
                self.regs[r as usize] = u64::from(v32 & 0x0000_00FF);
            }
            reg::TAG_LO => {
                self.regs[r as usize] = u64::from(v32 & 0x0FFF_FFC0);
            }
            // Reserved registers ignore writes.
            _ => {}
        }
    }

    #[inline(always)]
    pub const fn index(&self) -> u32 {
        self.regs[reg::INDEX as usize] as u32
    }

    #[inline(always)]
    pub const fn random(&self) -> u32 {
        self.regs[reg::RANDOM as usize] as u32
    }

    #[inline(always)]
    pub const fn wired(&self) -> u32 {
        self.regs[reg::WIRED as usize] as u32
    }

    #[inline(always)]
    pub const fn status(&self) -> u32 {
        self.regs[reg::STATUS as usize] as u32
    }

    #[inline(always)]
    pub fn set_status(&mut self, val: u32) {
        self.regs[reg::STATUS as usize] = u64::from(val & status::WRITE_MASK);
    }

    #[inline(always)]
    pub const fn cause(&self) -> u32 {
        self.regs[reg::CAUSE as usize] as u32
    }

    #[inline(always)]
    pub fn set_cause(&mut self, val: u32) {
        self.regs[reg::CAUSE as usize] = u64::from(val);
    }

    #[inline(always)]
    pub const fn epc(&self) -> u64 {
        self.regs[reg::EPC as usize]
    }

    #[inline(always)]
    pub fn set_epc(&mut self, val: u64) {
        self.regs[reg::EPC as usize] = val;
    }

    #[inline(always)]
    pub const fn error_epc(&self) -> u64 {
        self.regs[reg::ERROR_EPC as usize]
    }

    #[inline(always)]
    pub fn set_error_epc(&mut self, val: u64) {
        self.regs[reg::ERROR_EPC as usize] = val;
    }

    #[inline(always)]
    pub const fn count(&self) -> u32 {
        self.regs[reg::COUNT as usize] as u32
    }

    #[inline(always)]
    pub fn set_count(&mut self, val: u32) {
        self.regs[reg::COUNT as usize] = u64::from(val);
        self.count_half = 0;
    }

    #[inline(always)]
    pub const fn compare(&self) -> u32 {
        self.regs[reg::COMPARE as usize] as u32
    }

    #[inline(always)]
    pub const fn bad_vaddr(&self) -> u64 {
        self.regs[reg::BAD_VADDR as usize]
    }

    #[inline(always)]
    pub const fn prid(&self) -> u32 {
        self.regs[reg::PRID as usize] as u32
    }

    #[inline(always)]
    pub const fn entry_hi(&self) -> u64 {
        self.regs[reg::ENTRY_HI as usize]
    }

    #[inline(always)]
    pub const fn asid(&self) -> u8 {
        (self.regs[reg::ENTRY_HI as usize] & 0xFF) as u8
    }

    #[inline(always)]
    pub const fn fr_mode(&self) -> bool {
        (self.status() & status::FR) != 0
    }

    #[inline(always)]
    pub const fn cop1_usable(&self) -> bool {
        (self.status() & status::CU1) != 0
    }

    #[inline(always)]
    pub const fn cop0_usable(&self) -> bool {
        matches!(self.privilege_mode(), PrivilegeMode::Kernel) || (self.status() & status::CU0) != 0
    }

    /// Current operating privilege mode (`Kernel` whenever `EXL=1`, `ERL=1`, or `KSU=00`).
    #[inline(always)]
    pub const fn privilege_mode(&self) -> PrivilegeMode {
        let st = self.status();
        if (st & (status::EXL | status::ERL)) != 0 {
            return PrivilegeMode::Kernel;
        }
        match st & status::KSU_MASK {
            status::KSU_KERNEL => PrivilegeMode::Kernel,
            status::KSU_SUPERVISOR => PrivilegeMode::Supervisor,
            _ => PrivilegeMode::User,
        }
    }

    /// True if 64-bit addressing (`KX`/`SX`/`UX`) is enabled for the active privilege mode.
    #[inline(always)]
    pub const fn is_64bit_addressing(&self) -> bool {
        let st = self.status();
        match self.privilege_mode() {
            PrivilegeMode::Kernel => (st & status::KX) != 0,
            PrivilegeMode::Supervisor => (st & status::SX) != 0,
            PrivilegeMode::User => (st & status::UX) != 0,
        }
    }

    /// True if 64-bit MIPS III instructions are permitted in the active privilege mode.
    ///
    /// On VR4300i, 64-bit instructions are ALWAYS permitted in Kernel mode; in Supervisor
    /// mode they require `SX=1`; in User mode they require `UX=1`.
    #[inline(always)]
    pub const fn is_64bit_ops_enabled(&self) -> bool {
        let st = self.status();
        match self.privilege_mode() {
            PrivilegeMode::Kernel => true,
            PrivilegeMode::Supervisor => (st & status::SX) != 0,
            PrivilegeMode::User => (st & status::UX) != 0,
        }
    }

    // ---- Timer & Random Counter ----

    /// Advance `Count` (at PClock / 2) and `Random` (decrementing modulo `32 - Wired`)
    /// by `cycles` CPU PClock cycles.
    ///
    /// Strictly additive: `tick(a); tick(b)` produces the exact same `Count`, `count_half`,
    /// `Cause.IP7`, and `Random` as `tick(a + b)` when no `Compare` write intervenes.
    #[inline(always)]
    pub fn tick(&mut self, cycles: u32) {
        if cycles == 0 {
            return;
        }

        // 1. Advance `Count` at PClock / 2 (46.875 MHz @ 93.75 MHz PClock).
        let total_half = u64::from(cycles) + u64::from(self.count_half);
        let ticks = total_half >> 1;
        self.count_half = (total_half & 1) as u8;

        if ticks > 0 {
            let prev = self.regs[reg::COUNT as usize] as u32;
            let next = prev.wrapping_add(ticks as u32);
            self.regs[reg::COUNT as usize] = u64::from(next);
            if self.timer_armed {
                let cmp = self.regs[reg::COMPARE as usize] as u32;
                let dist = u64::from(cmp.wrapping_sub(prev.wrapping_add(1)));
                if dist < ticks {
                    self.regs[reg::CAUSE as usize] |= u64::from(cause::IP7);
                }
            }
        }

        // 2. Decrement `Random` modulo `32 - Wired` (range `Wired..=31` when `Wired < 32`).
        let wired = (self.regs[reg::WIRED as usize] as u32) & 0x3F;
        let cur_r = (self.regs[reg::RANDOM as usize] as u32) & 0x3F;
        let next_r = if wired < 32 {
            let span = 32 - wired;
            let offset = cur_r.saturating_sub(wired) % span;
            let step = cycles % span;
            wired + ((offset + span - step) % span)
        } else {
            cur_r.wrapping_sub(cycles) & 0x3F
        };
        self.regs[reg::RANDOM as usize] = u64::from(next_r);
    }

    /// Exact PClock cycles remaining until `Count` reaches `Compare` when `IP7` is
    /// armed, enabled, and not already pending.
    #[inline(always)]
    pub const fn cycles_until_timer_irq(&self) -> Option<u32> {
        let st = self.status();
        let irq_enabled = (st & status::IE) != 0
            && (st & (status::EXL | status::ERL)) == 0
            && (st & status::IM7) != 0;
        if !self.timer_armed || !irq_enabled || (self.cause() & cause::IP7) != 0 {
            return None;
        }
        let cmp = self.compare();
        let cnt = self.count();
        let tick_dist = cmp.wrapping_sub(cnt);
        let ticks_u64 = if tick_dist == 0 {
            1u64 << 32
        } else {
            tick_dist as u64
        };
        let pclock_cycles = (ticks_u64 << 1) - (self.count_half as u64);
        if pclock_cycles > u32::MAX as u64 {
            Some(u32::MAX)
        } else {
            Some(pclock_cycles as u32)
        }
    }

    /// Synchronize external hardware interrupt lines (`ext_ip_mask`: bits `2..=6` map to
    /// `Cause.IP[6:2]`) and return `true` if an unmasked interrupt should be taken now.
    #[inline(always)]
    pub fn interrupt_pending(&mut self, ext_ip_mask: u8) -> bool {
        let ext_bits = (u32::from(ext_ip_mask) << 8) & cause::IP_EXT_MASK;
        let cur = self.regs[reg::CAUSE as usize] as u32;
        let updated = (cur & !cause::IP_EXT_MASK) | ext_bits;
        self.regs[reg::CAUSE as usize] = u64::from(updated);

        let st = self.status();
        if (st & status::IE) == 0 || (st & (status::EXL | status::ERL)) != 0 {
            return false;
        }
        (updated & st & cause::IP_MASK) != 0
    }

    // ---- TLB Instructions (`TLBR`, `TLBWI`, `TLBWR`, `TLBP`) ----

    /// Execute `TLBR`: load TLB entry indexed by `Index` into `PageMask`/`EntryHi`/`EntryLo0`/`EntryLo1`.
    pub fn tlb_read(&mut self) {
        let idx = (self.index() & 0x3F) as usize;
        if idx >= TLB_ENTRIES {
            return;
        }
        let e = self.tlb[idx];
        let g = u32::from(e.global);
        self.regs[reg::PAGE_MASK as usize] = u64::from(e.page_mask & 0x01FF_E000);
        let vpn_masked = e.vpn2 & e.vpn2_compare_mask();
        self.regs[reg::ENTRY_HI as usize] =
            ((u64::from(e.region) & 3) << 62) | vpn_masked | u64::from(e.asid);
        self.regs[reg::ENTRY_LO0 as usize] = u64::from((e.entry_lo0 & 0x3FFF_FFFE) | g);
        self.regs[reg::ENTRY_LO1 as usize] = u64::from((e.entry_lo1 & 0x3FFF_FFFE) | g);
    }

    /// Write current `PageMask`/`EntryHi`/`EntryLo0`/`EntryLo1` into TLB slot `idx`.
    fn write_tlb_slot(&mut self, idx: usize) {
        if idx >= TLB_ENTRIES {
            return;
        }
        let page_mask = (self.regs[reg::PAGE_MASK as usize] as u32) & 0x01FF_E000;
        let entry_hi = self.regs[reg::ENTRY_HI as usize];
        let lo0 = (self.regs[reg::ENTRY_LO0 as usize] as u32) & 0x3FFF_FFFF;
        let lo1 = (self.regs[reg::ENTRY_LO1 as usize] as u32) & 0x3FFF_FFFF;
        let global = ((lo0 & lo1) & 1) != 0;
        let vpn_mask = 0x0000_00FF_FFFF_E000 & !u64::from(page_mask);
        self.tlb[idx] = TlbEntry {
            page_mask,
            region: ((entry_hi >> 62) & 3) as u8,
            asid: (entry_hi & 0xFF) as u8,
            global,
            vpn2: entry_hi & vpn_mask,
            entry_lo0: lo0 & !1,
            entry_lo1: lo1 & !1,
        };
        self.tlb_epoch = self.tlb_epoch.wrapping_add(1);
    }

    /// Execute `TLBWI`: write TLB entry indexed by `Index`.
    pub fn tlb_write_indexed(&mut self) {
        let idx = (self.index() & 0x3F) as usize;
        self.write_tlb_slot(idx);
    }

    /// Execute `TLBWR`: write TLB entry indexed by `Random`.
    pub fn tlb_write_random(&mut self) {
        let idx = (self.random() & 0x3F) as usize;
        self.write_tlb_slot(idx);
    }

    /// Execute `TLBP`: probe TLB for `EntryHi`, setting `Index` (or `P=1` on miss).
    pub fn tlb_probe(&mut self) {
        let entry_hi = self.regs[reg::ENTRY_HI as usize];
        let asid = (entry_hi & 0xFF) as u8;
        for (i, e) in self.tlb.iter().enumerate() {
            if e.matches(entry_hi, asid) {
                self.regs[reg::INDEX as usize] = i as u64;
                return;
            }
        }
        self.regs[reg::INDEX as usize] = 0x8000_0000;
    }

    // ---- Virtual-to-Physical Address Translation ----

    /// Translate 64-bit virtual address `vaddr` for `access` (`Fetch`, `Load`, `Store`).
    ///
    /// Supports all VR4300i 32-bit compatibility segments (`KUSEG`, `KSEG0`, `KSEG1`,
    /// `KSSEG`, `KSEG3`) and 64-bit segments (`XUSEG`, `XSSEG`, `XKPHYS`, `XKSEG`),
    /// plus `ERL` 1:1 unmapped KUSEG and all 7 variable TLB `PageMask` sizes.
    #[inline]
    pub fn translate(&self, vaddr: u64, access: AccessType) -> Result<TranslatedAddr, TranslationFault> {
        let mode = self.privilege_mode();
        let st = self.status();

        // Fast-path: 32-bit KSEG0 (`0xFFFF_FFFF_8000_0000..=0xFFFF_FFFF_9FFF_FFFF`) and
        // KSEG1 (`0xFFFF_FFFF_A000_0000..=0xFFFF_FFFF_BFFF_FFFF`) in Kernel mode.
        if (vaddr & 0xFFFF_FFFF_C000_0000) == 0xFFFF_FFFF_8000_0000 {
            if !matches!(mode, PrivilegeMode::Kernel) {
                return Err(Self::addr_error_fault(vaddr, access));
            }
            let cached = (vaddr & 0x2000_0000) == 0;
            return Ok(TranslatedAddr {
                paddr: (vaddr as u32) & 0x1FFF_FFFF,
                cached,
                from_tlb: false,
            });
        }

        // Check 32-bit vs 64-bit address spaces.
        if vaddr <= 0x0000_0000_7FFF_FFFF {
            // 32-bit KUSEG / USEG (valid in User, Supervisor, Kernel).
            if (st & status::ERL) != 0 {
                // Error level maps KUSEG 1:1 uncached.
                return Ok(TranslatedAddr {
                    paddr: vaddr as u32,
                    cached: false,
                    from_tlb: false,
                });
            }
            let refill_vec = if self.is_64bit_addressing() {
                ExceptionVectorKind::TlbRefill64
            } else {
                ExceptionVectorKind::TlbRefill32
            };
            return self.translate_tlb(vaddr, access, refill_vec);
        }

        // 32-bit KSSEG (`0xFFFF_FFFF_C000_0000..=0xFFFF_FFFF_DFFF_FFFF`)
        if (0xFFFF_FFFF_C000_0000..=0xFFFF_FFFF_DFFF_FFFF).contains(&vaddr) {
            if matches!(mode, PrivilegeMode::User) {
                return Err(Self::addr_error_fault(vaddr, access));
            }
            let refill_vec = if self.is_64bit_addressing() {
                ExceptionVectorKind::TlbRefill64
            } else {
                ExceptionVectorKind::TlbRefill32
            };
            return self.translate_tlb(vaddr, access, refill_vec);
        }

        // 32-bit KSEG3 (`0xFFFF_FFFF_E000_0000..=0xFFFF_FFFF_FFFF_FFFF`)
        if vaddr >= 0xFFFF_FFFF_E000_0000 {
            if !matches!(mode, PrivilegeMode::Kernel) {
                return Err(Self::addr_error_fault(vaddr, access));
            }
            let refill_vec = if self.is_64bit_addressing() {
                ExceptionVectorKind::TlbRefill64
            } else {
                ExceptionVectorKind::TlbRefill32
            };
            return self.translate_tlb(vaddr, access, refill_vec);
        }

        // 64-bit addressing segments require UX/SX/KX enabled for current privilege mode.
        if !self.is_64bit_addressing() {
            return Err(Self::addr_error_fault(vaddr, access));
        }

        // 64-bit XUSEG: `0x0000_0000_8000_0000 ..= 0x0000_00FF_FFFF_FFFF`
        if vaddr <= 0x0000_00FF_FFFF_FFFF {
            return self.translate_tlb(vaddr, access, ExceptionVectorKind::TlbRefill64);
        }

        // 64-bit XSSEG: `0x4000_0000_0000_0000 ..= 0x4000_00FF_FFFF_FFFF`
        if (0x4000_0000_0000_0000..=0x4000_00FF_FFFF_FFFF).contains(&vaddr) {
            if matches!(mode, PrivilegeMode::User) {
                return Err(Self::addr_error_fault(vaddr, access));
            }
            return self.translate_tlb(vaddr, access, ExceptionVectorKind::TlbRefill64);
        }

        // 64-bit XKPHYS: `0x8000_0000_0000_0000 ..= 0xBFFF_FFFF_FFFF_FFFF` (Kernel only)
        if (0x8000_0000_0000_0000..=0xBFFF_FFFF_FFFF_FFFF).contains(&vaddr) {
            if !matches!(mode, PrivilegeMode::Kernel) {
                return Err(Self::addr_error_fault(vaddr, access));
            }
            // VR4300i physical addresses are 32-bit; bits 58..32 must be zero.
            if (vaddr & 0x07FF_FFFF_0000_0000) != 0 {
                return Err(Self::addr_error_fault(vaddr, access));
            }
            let cca = ((vaddr >> 59) & 7) as u8;
            return Ok(TranslatedAddr {
                paddr: vaddr as u32,
                cached: cca != 2,
                from_tlb: false,
            });
        }

        // 64-bit XKSEG: `0xC000_0000_0000_0000 ..= 0xC000_00FF_7FFF_FFFF` (Kernel only)
        if (0xC000_0000_0000_0000..=0xC000_00FF_7FFF_FFFF).contains(&vaddr) {
            if !matches!(mode, PrivilegeMode::Kernel) {
                return Err(Self::addr_error_fault(vaddr, access));
            }
            return self.translate_tlb(vaddr, access, ExceptionVectorKind::TlbRefill64);
        }

        // Unimplemented 64-bit virtual address hole.
        Err(Self::addr_error_fault(vaddr, access))
    }

    #[inline(always)]
    const fn addr_error_fault(vaddr: u64, access: AccessType) -> TranslationFault {
        let code = match access {
            AccessType::Fetch | AccessType::Load => ExceptionCode::AddressErrorLoad,
            AccessType::Store => ExceptionCode::AddressErrorStore,
        };
        TranslationFault {
            code,
            vector: ExceptionVectorKind::General,
            vaddr,
            update_entry_hi: false,
        }
    }

    /// Perform 32-entry dual-page TLB lookup for `vaddr`.
    fn translate_tlb(
        &self,
        vaddr: u64,
        access: AccessType,
        refill_vec: ExceptionVectorKind,
    ) -> Result<TranslatedAddr, TranslationFault> {
        let current_asid = self.asid();
        for e in &self.tlb {
            if e.matches(vaddr, current_asid) {
                let lo = e.select_entry_lo(vaddr);
                let valid = (lo & 0x02) != 0;
                if !valid {
                    let code = match access {
                        AccessType::Fetch | AccessType::Load => ExceptionCode::TlbLoad,
                        AccessType::Store => ExceptionCode::TlbStore,
                    };
                    return Err(TranslationFault {
                        code,
                        vector: ExceptionVectorKind::General,
                        vaddr,
                        update_entry_hi: true,
                    });
                }
                let dirty = (lo & 0x04) != 0;
                if matches!(access, AccessType::Store) && !dirty {
                    return Err(TranslationFault {
                        code: ExceptionCode::TlbModified,
                        vector: ExceptionVectorKind::General,
                        vaddr,
                        update_entry_hi: true,
                    });
                }
                let offset_mask = (e.even_odd_bit() - 1) as u32;
                let pfn = (lo >> 6) & 0x000F_FFFF;
                let paddr = ((pfn << 12) & !offset_mask) | ((vaddr as u32) & offset_mask);
                let cca = (lo >> 3) & 7;
                return Ok(TranslatedAddr {
                    paddr,
                    cached: cca != 2,
                    from_tlb: true,
                });
            }
        }

        // TLB Refill miss.
        let code = match access {
            AccessType::Fetch | AccessType::Load => ExceptionCode::TlbLoad,
            AccessType::Store => ExceptionCode::TlbStore,
        };
        Err(TranslationFault {
            code,
            vector: refill_vec,
            vaddr,
            update_entry_hi: true,
        })
    }

    // ---- Cache Maintenance (`CACHE`) ----

    /// Apply a `CACHE op, addr` maintenance operation to the `16 KiB` I-Cache / `8 KiB` D-Cache
    /// tag state. Returns `true` if I-Cache contents may have been invalidated/filled.
    pub fn apply_cache_op(&mut self, op: u8, vaddr: u64, paddr: u32) -> bool {
        let cache_sel = op & 0x03;
        let action = (op >> 2) & 0x07;
        match cache_sel {
            // Primary Instruction Cache (`16 KiB` = 512 × 32B lines, index bits 13..5).
            0 => {
                let line = ((vaddr as usize) >> 5) & (ICACHE_LINES - 1);
                let ptag = paddr & 0xFFFF_F000;
                match action {
                    // Index Invalidate (0x00)
                    0 => {
                        self.cache_tags.icache_tags[line] &= !1;
                        true
                    }
                    // Index Load Tag (0x04)
                    1 => {
                        let tag = self.cache_tags.icache_tags[line];
                        // TagLo: PTagLo in bits 27..8 (paddr[31:12] >> 4), PState in bits 7..6.
                        let pstate = if (tag & 1) != 0 { 0x80 } else { 0 };
                        self.regs[reg::TAG_LO as usize] = u64::from(((tag >> 4) & 0x0FFF_FF00) | pstate);
                        false
                    }
                    // Index Store Tag (0x08)
                    2 => {
                        let tag_lo = self.regs[reg::TAG_LO as usize] as u32;
                        let valid = u32::from((tag_lo & 0xC0) != 0);
                        let stored_ptag = (tag_lo & 0x0FFF_FF00) << 4;
                        self.cache_tags.icache_tags[line] = stored_ptag | valid;
                        true
                    }
                    // Hit Invalidate (0x10)
                    4 => {
                        let cur = self.cache_tags.icache_tags[line];
                        if (cur & 1) != 0 && (cur & 0xFFFF_F000) == ptag {
                            self.cache_tags.icache_tags[line] = cur & !1;
                        }
                        true
                    }
                    // Fill (0x14)
                    5 => {
                        self.cache_tags.icache_tags[line] = ptag | 1;
                        true
                    }
                    _ => false,
                }
            }
            // Primary Data Cache (`8 KiB` = 512 × 16B lines, index bits 12..4).
            1 => {
                let line = ((vaddr as usize) >> 4) & (DCACHE_LINES - 1);
                let ptag = paddr & 0xFFFF_F000;
                match action {
                    // Index Writeback Invalidate (0x01)
                    0 => {
                        self.cache_tags.dcache_tags[line] = 0;
                    }
                    // Index Load Tag (0x05)
                    1 => {
                        let tag = self.cache_tags.dcache_tags[line];
                        let pstate = match tag & 3 {
                            3 => 0xC0, // dirty valid
                            1 => 0x80, // clean valid
                            _ => 0x00, // invalid
                        };
                        self.regs[reg::TAG_LO as usize] = u64::from(((tag >> 4) & 0x0FFF_FF00) | pstate);
                    }
                    // Index Store Tag (0x09)
                    2 => {
                        let tag_lo = self.regs[reg::TAG_LO as usize] as u32;
                        let state = match (tag_lo >> 6) & 3 {
                            3 => 3,
                            2 | 1 => 1,
                            _ => 0,
                        };
                        let stored_ptag = (tag_lo & 0x0FFF_FF00) << 4;
                        self.cache_tags.dcache_tags[line] = stored_ptag | state;
                    }
                    // Create Dirty Exclusive (0x0D)
                    3 => {
                        self.cache_tags.dcache_tags[line] = ptag | 3;
                    }
                    // Hit Invalidate (0x11)
                    4 => {
                        let cur = self.cache_tags.dcache_tags[line];
                        if (cur & 1) != 0 && (cur & 0xFFFF_F000) == ptag {
                            self.cache_tags.dcache_tags[line] = 0;
                        }
                    }
                    // Hit Writeback Invalidate (0x15)
                    5 => {
                        let cur = self.cache_tags.dcache_tags[line];
                        if (cur & 1) != 0 && (cur & 0xFFFF_F000) == ptag {
                            self.cache_tags.dcache_tags[line] = 0;
                        }
                    }
                    // Hit Writeback (0x19)
                    6 => {
                        let cur = self.cache_tags.dcache_tags[line];
                        if (cur & 1) != 0 && (cur & 0xFFFF_F000) == ptag {
                            self.cache_tags.dcache_tags[line] = ptag | 1;
                        }
                    }
                    _ => {}
                }
                false
            }
            _ => false,
        }
    }

    // ---- Exceptions & ERET ----

    /// Compute the 64-bit architectural exception vector target for `(vec_kind, exl_was_set)`.
    #[inline]
    pub const fn exception_vector(&self, vec_kind: ExceptionVectorKind, exl_was_set: bool) -> u64 {
        let base: u64 = if (self.status() & status::BEV) != 0 {
            0xFFFF_FFFF_BFC0_0200
        } else {
            0xFFFF_FFFF_8000_0000
        };
        let offset: u64 = if exl_was_set {
            0x0180
        } else {
            match vec_kind {
                ExceptionVectorKind::TlbRefill32 => 0x0000,
                ExceptionVectorKind::TlbRefill64 => 0x0080,
                ExceptionVectorKind::General => 0x0180,
            }
        };
        base.wrapping_add(offset)
    }

    /// Record bad virtual address into `BadVAddr`, `Context`, `XContext`, and
    /// optionally `EntryHi.{R, VPN2}` (for TLB exceptions).
    #[inline]
    pub fn record_bad_vaddr(&mut self, vaddr: u64, update_entry_hi: bool) {
        self.regs[reg::BAD_VADDR as usize] = vaddr;

        // Context.BadVPN2 = vaddr[31:13] placed at bits 22..4
        let bad_vpn2_32 = (vaddr >> 13) & 0x0007_FFFF;
        let ctx_base = self.regs[reg::CONTEXT as usize] & 0xFFFF_FFFF_FF80_0000;
        self.regs[reg::CONTEXT as usize] = ctx_base | (bad_vpn2_32 << 4);

        // XContext: R = vaddr[63:62] at bits 32..31, BadVPN2 = vaddr[39:13] at bits 30..4
        let r_bits = (vaddr >> 62) & 3;
        let bad_vpn2_64 = (vaddr >> 13) & 0x07FF_FFFF;
        let xctx_base = self.regs[reg::XCONTEXT as usize] & 0xFFFF_FFFE_0000_0000;
        self.regs[reg::XCONTEXT as usize] = xctx_base | (r_bits << 31) | (bad_vpn2_64 << 4);

        if update_entry_hi {
            let asid = self.regs[reg::ENTRY_HI as usize] & 0xFF;
            self.regs[reg::ENTRY_HI as usize] =
                (r_bits << 62) | (vaddr & 0x0000_00FF_FFFF_E000) | asid;
        }
    }

    /// Record exception entry into COP0 registers (`EPC`, `Cause`, `Status.EXL`)
    /// and return the 64-bit exception vector PC.
    #[inline]
    pub fn enter_exception(
        &mut self,
        code: ExceptionCode,
        vec_kind: ExceptionVectorKind,
        insn_pc: u64,
        in_delay_slot: bool,
        cop_err: u8,
    ) -> u64 {
        let st = self.status();
        let exl_was_set = (st & status::EXL) != 0;
        let mut c = self.cause();

        if !exl_was_set {
            if in_delay_slot {
                self.regs[reg::EPC as usize] = insn_pc.wrapping_sub(4);
                c |= cause::BD;
            } else {
                self.regs[reg::EPC as usize] = insn_pc;
                c &= !cause::BD;
            }
        }

        c = (c & !(cause::EXC_CODE_MASK | cause::CE_MASK))
            | ((u32::from(code as u8) & 0x1F) << 2)
            | ((u32::from(cop_err) & 3) << 28);
        self.regs[reg::CAUSE as usize] = u64::from(c);
        self.regs[reg::STATUS as usize] = u64::from(st | status::EXL);
        self.exception_vector(vec_kind, exl_was_set)
    }

    /// Execute `ERET` and return the 64-bit return PC (`ErrorEPC` if `ERL=1`, else `EPC`).
    #[inline]
    pub fn eret(&mut self) -> u64 {
        let st = self.status();
        if (st & status::ERL) != 0 {
            self.regs[reg::STATUS as usize] = u64::from(st & !status::ERL);
            self.regs[reg::ERROR_EPC as usize]
        } else {
            self.regs[reg::STATUS as usize] = u64::from(st & !status::EXL);
            self.regs[reg::EPC as usize]
        }
    }
}
