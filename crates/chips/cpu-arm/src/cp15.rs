// SPDX-License-Identifier: MIT
//! ARM946E-S CP15 System Control Coprocessor.
//!
//! Implements the documented ARMv5TE / ARM946E-S CP15 register map used by
//! Nintendo DS software and firmware:
//! - `CR0`: Main ID, Cache Type, and TCM Size identification registers.
//! - `CR1`: System Control Register (MPU, I/D-Cache, High Exception Vectors,
//!   ARMv4T T-bit load compatibility bit `L4`, DTCM/ITCM enable & load-mode bits).
//! - `CR2`/`CR3`/`CR5`/`CR6`: MPU cacheability, bufferability, permissions, and 8 regions.
//! - `CR7`: Cache maintenance operations (bumping the instruction-cache invalidation
//!   epoch) and Wait-For-Interrupt (`MCR p15, 0, Rd, c7, c0, 4`) halt trigger.
//! - `CR9`: DTCM and ITCM virtual base/size registers with clean routing helpers
//!   for `sys-nds` memory controllers, plus cache lockdown registers.
//! - `CR13`: Trace Process ID register.

/// ARM946E-S Main ID Register (`CR0, Cm=0, Op2=0`).
pub const ARM946ES_MAIN_ID: u32 = 0x4105_9461;

/// ARM946E-S Cache Type Register (`CR0, Cm=0, Op2=1`): 8 KiB I-cache, 4 KiB D-cache.
pub const ARM946ES_CACHE_TYPE: u32 = 0x0F0D_2112;

/// ARM946E-S TCM Size Register (`CR0, Cm=0, Op2=2`): 32 KiB ITCM, 16 KiB DTCM.
pub const ARM946ES_TCM_SIZE: u32 = 0x0014_0180;

/// Control register (`CR1`) bit masks.
pub mod ctrl {
    /// Bit 0: Protection Unit (MPU) enable.
    pub const MPU_ENABLE: u32 = 1 << 0;
    /// Bit 2: Data cache enable.
    pub const DCACHE_ENABLE: u32 = 1 << 2;
    /// Bits 3..=6: Fixed SBO (`1111`) bits on ARM946E-S (`0x0078`).
    pub const SBO_MASK: u32 = 0x0000_0078;
    /// Bit 7: Big-endian mode (`0` = little-endian on NDS).
    pub const BIG_ENDIAN: u32 = 1 << 7;
    /// Bit 12: Instruction cache enable.
    pub const ICACHE_ENABLE: u32 = 1 << 12;
    /// Bit 13: Alternate (High) exception vectors (`0 = 0x0000_0000`, `1 = 0xFFFF_0000`).
    pub const HIGH_VECTORS: u32 = 1 << 13;
    /// Bit 14: Round-robin cache replacement.
    pub const ROUND_ROBIN: u32 = 1 << 14;
    /// Bit 15: `L4` — Disable updating Thumb bit `T` on `LDR PC`/`LDM {..., PC}`/`POP {..., PC}`.
    pub const DISABLE_TBIT_LOAD_PC: u32 = 1 << 15;
    /// Bit 16: DTCM enable.
    pub const DTCM_ENABLE: u32 = 1 << 16;
    /// Bit 17: DTCM load mode (writes go to DTCM, reads fall through to bus).
    pub const DTCM_LOAD_MODE: u32 = 1 << 17;
    /// Bit 18: ITCM enable.
    pub const ITCM_ENABLE: u32 = 1 << 18;
    /// Bit 19: ITCM load mode (writes go to ITCM, reads fall through to bus).
    pub const ITCM_LOAD_MODE: u32 = 1 << 19;

    /// Mask of writable bits in `CR1` on ARM946E-S.
    pub const WRITABLE_MASK: u32 = MPU_ENABLE
        | DCACHE_ENABLE
        | BIG_ENDIAN
        | ICACHE_ENABLE
        | HIGH_VECTORS
        | ROUND_ROBIN
        | DISABLE_TBIT_LOAD_PC
        | DTCM_ENABLE
        | DTCM_LOAD_MODE
        | ITCM_ENABLE
        | ITCM_LOAD_MODE;
}

/// Side effects produced by a CP15 `MCR` write.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct Cp15WriteEffect {
    /// True when `MCR p15, 0, Rd, c7, c0, 4` (Wait For Interrupt) was executed.
    pub halt: bool,
    /// True when a cache maintenance or TCM/control update requires invalidating
    /// decoded instruction blocks.
    pub invalidate_icache: bool,
}

/// ARM946E-S CP15 System Control Coprocessor state.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Cp15 {
    /// `CR1` Control Register (hardware reset value `0x0000_0078`).
    control: u32,
    /// `CR2, Cm=0, Op2=0` Data cacheability bits (8 MPU regions).
    dcache_bits: u32,
    /// `CR2, Cm=0, Op2=1` Instruction cacheability bits (8 MPU regions).
    icache_bits: u32,
    /// `CR3, Cm=0, Op2=0` Data bufferability bits (8 MPU regions).
    write_buf_bits: u32,
    /// `CR5, Cm=0, Op2=2` Extended Data access permissions.
    data_perm: u32,
    /// `CR5, Cm=0, Op2=3` Extended Instruction access permissions.
    inst_perm: u32,
    /// `CR6, Cm=0..7` MPU region base/size registers.
    mpu_regions: [u32; 8],
    /// `CR9, Cm=0, Op2=0` Data cache lockdown.
    dcache_lockdown: u32,
    /// `CR9, Cm=0, Op2=1` Instruction cache lockdown.
    icache_lockdown: u32,
    /// `CR9, Cm=1, Op2=0` DTCM base and virtual size register.
    dtcm_reg: u32,
    /// `CR9, Cm=1, Op2=1` ITCM base (always 0) and virtual size register.
    itcm_reg: u32,
    /// `CR13, Cm=0, Op2=1` Trace Process ID.
    process_id: u32,
}

impl Default for Cp15 {
    fn default() -> Self {
        Self::new()
    }
}

impl Cp15 {
    /// Create a CP15 instance in ARM946E-S hardware reset state (`CR1 = 0x0000_0078`).
    pub const fn new() -> Self {
        Self {
            control: ctrl::SBO_MASK,
            dcache_bits: 0,
            icache_bits: 0,
            write_buf_bits: 0,
            data_perm: 0,
            inst_perm: 0,
            mpu_regions: [0; 8],
            dcache_lockdown: 0,
            icache_lockdown: 0,
            dtcm_reg: 0,
            itcm_reg: 0,
            process_id: 0,
        }
    }

    /// Create a CP15 instance initialized for NDS direct boot (High Exception
    /// Vectors enabled at `0xFFFF_0000`, ITCM enabled 32 MiB mirror, DTCM enabled
    /// at `0x027C_0000` / 16 KiB).
    pub const fn new_nds_direct_boot() -> Self {
        Self {
            control: ctrl::SBO_MASK
                | ctrl::HIGH_VECTORS
                | ctrl::DTCM_ENABLE
                | ctrl::ITCM_ENABLE
                | ctrl::ICACHE_ENABLE
                | ctrl::DCACHE_ENABLE
                | ctrl::MPU_ENABLE,
            dcache_bits: 0,
            icache_bits: 0,
            write_buf_bits: 0,
            data_perm: 0,
            inst_perm: 0,
            mpu_regions: [0; 8],
            dcache_lockdown: 0,
            icache_lockdown: 0,
            // DTCM base = 0x027C_0000, size = 16 KiB (S = 5 -> 512 << 5 = 16384 -> bits[5:1] = 0x0A)
            dtcm_reg: 0x027C_000A,
            // ITCM base = 0x0000_0000, virtual size = 32 MiB (S = 16 -> 512 << 16 = 32 MiB -> bits[5:1] = 0x20)
            itcm_reg: 0x0000_0020,
            process_id: 0,
        }
    }

    /// Reset all CP15 registers to ARM946E-S hardware power-on defaults.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    // ---- Control register (`CR1`) getters & setters ----

    /// Raw `CR1` Control Register value.
    #[inline]
    pub const fn control(&self) -> u32 {
        self.control
    }

    /// Write `CR1` Control Register (applying ARM946E-S writable/SBO bit masks).
    #[inline]
    pub fn set_control(&mut self, val: u32) {
        self.control = (val & ctrl::WRITABLE_MASK) | ctrl::SBO_MASK;
    }

    /// True if Protection Unit (MPU) is enabled (`CR1` bit 0).
    #[inline]
    pub const fn mpu_enabled(&self) -> bool {
        (self.control & ctrl::MPU_ENABLE) != 0
    }

    /// True if Data Cache is enabled (`CR1` bit 2).
    #[inline]
    pub const fn dcache_enabled(&self) -> bool {
        (self.control & ctrl::DCACHE_ENABLE) != 0
    }

    /// True if Instruction Cache is enabled (`CR1` bit 12).
    #[inline]
    pub const fn icache_enabled(&self) -> bool {
        (self.control & ctrl::ICACHE_ENABLE) != 0
    }

    /// True if High Exception Vectors (`0xFFFF_0000`) are active (`CR1` bit 13).
    #[inline]
    pub const fn high_vectors(&self) -> bool {
        (self.control & ctrl::HIGH_VECTORS) != 0
    }

    /// Enable or disable High Exception Vectors (`CR1` bit 13).
    #[inline]
    pub fn set_high_vectors(&mut self, high: bool) {
        if high {
            self.control |= ctrl::HIGH_VECTORS;
        } else {
            self.control &= !ctrl::HIGH_VECTORS;
        }
    }

    /// Exception vector base address: `0xFFFF_0000` if `CR1.13 == 1`, else `0x0000_0000`.
    #[inline]
    pub const fn exception_base(&self) -> u32 {
        if self.high_vectors() {
            0xFFFF_0000
        } else {
            0x0000_0000
        }
    }

    /// True if ARMv4T-compat T-bit disable (`L4`, `CR1` bit 15) is set.
    ///
    /// When true, `LDR PC`, `LDM {..., PC}`, and Thumb `POP {..., PC}` do NOT
    /// update `CPSR.T` from bit 0 of the loaded address.
    #[inline]
    pub const fn disable_tbit_on_load_pc(&self) -> bool {
        (self.control & ctrl::DISABLE_TBIT_LOAD_PC) != 0
    }

    /// True if DTCM is enabled (`CR1` bit 16).
    #[inline]
    pub const fn dtcm_enabled(&self) -> bool {
        (self.control & ctrl::DTCM_ENABLE) != 0
    }

    /// True if DTCM load-mode (write-only) is enabled (`CR1` bit 17).
    #[inline]
    pub const fn dtcm_load_mode(&self) -> bool {
        (self.control & ctrl::DTCM_LOAD_MODE) != 0
    }

    /// True if ITCM is enabled (`CR1` bit 18).
    #[inline]
    pub const fn itcm_enabled(&self) -> bool {
        (self.control & ctrl::ITCM_ENABLE) != 0
    }

    /// True if ITCM load-mode (write-only) is enabled (`CR1` bit 19).
    #[inline]
    pub const fn itcm_load_mode(&self) -> bool {
        (self.control & ctrl::ITCM_LOAD_MODE) != 0
    }

    // ---- TCM Region (`CR9`) getters for `sys-nds` memory routing ----

    /// Raw `CR9, Cm=1, Op2=0` DTCM Region register.
    #[inline]
    pub const fn dtcm_reg(&self) -> u32 {
        self.dtcm_reg
    }

    /// Write raw DTCM Region register (`CR9, Cm=1, Op2=0`).
    #[inline]
    pub fn set_dtcm_reg(&mut self, val: u32) {
        self.dtcm_reg = val & 0xFFFF_F03E;
    }

    /// Virtual base address of the DTCM region (4 KiB aligned).
    #[inline]
    pub const fn dtcm_base(&self) -> u32 {
        self.dtcm_reg & 0xFFFF_F000
    }

    /// Virtual size of the DTCM region in bytes (`512 << ((reg >> 1) & 0x1F)`,
    /// minimum 4 KiB when encoded size >= 3, saturating at `0x8000_0000` for `S >= 22`,
    /// or `0` if size encoding is `0`).
    #[inline]
    pub const fn dtcm_size(&self) -> u32 {
        decode_tcm_size(self.dtcm_reg)
    }

    /// Check whether `addr` falls within the active DTCM region (`dtcm_enabled()`
    /// and `dtcm_base() <= addr < dtcm_base() + dtcm_size()`).
    #[inline]
    pub const fn contains_dtcm(&self, addr: u32) -> bool {
        if !self.dtcm_enabled() {
            return false;
        }
        let size = self.dtcm_size();
        if size == 0 {
            return false;
        }
        let base = self.dtcm_base();
        addr >= base && (addr - base) < size
    }

    /// Raw `CR9, Cm=1, Op2=1` ITCM Region register.
    #[inline]
    pub const fn itcm_reg(&self) -> u32 {
        self.itcm_reg
    }

    /// Write raw ITCM Region register (`CR9, Cm=1, Op2=1`).
    ///
    /// On ARM946E-S, ITCM base is fixed at `0x0000_0000`, so only virtual size
    /// bits `[5:1]` are retained.
    #[inline]
    pub fn set_itcm_reg(&mut self, val: u32) {
        self.itcm_reg = val & 0x0000_003E;
    }

    /// Virtual base address of the ITCM region (always `0x0000_0000` on ARM946E-S).
    #[inline]
    pub const fn itcm_base(&self) -> u32 {
        0x0000_0000
    }

    /// Virtual size of the ITCM region in bytes (`512 << ((reg >> 1) & 0x1F)`).
    #[inline]
    pub const fn itcm_size(&self) -> u32 {
        decode_tcm_size(self.itcm_reg)
    }

    /// Check whether `addr` falls within the active ITCM region (`itcm_enabled()`
    /// and `addr < itcm_size()`).
    #[inline]
    pub const fn contains_itcm(&self, addr: u32) -> bool {
        if !self.itcm_enabled() {
            return false;
        }
        let size = self.itcm_size();
        size != 0 && addr < size
    }

    /// Read MPU protection region `index` (`0..8`, `CR6`).
    #[inline]
    pub const fn mpu_region(&self, index: usize) -> u32 {
        self.mpu_regions[index & 7]
    }

    /// Read Trace Process ID (`CR13`).
    #[inline]
    pub const fn process_id(&self) -> u32 {
        self.process_id
    }

    // ---- MRC / MCR Register Dispatch ----

    /// Execute `MRC p15, 0, Rd, c<crn>, c<crm>, <opc2>`.
    pub fn read(&self, crn: u8, crm: u8, opc2: u8) -> u32 {
        match (crn, crm, opc2) {
            // CR0: ID / Cache Type / TCM Size
            (0, 0, 0) | (0, 0, 3..=7) => ARM946ES_MAIN_ID,
            (0, 0, 1) => ARM946ES_CACHE_TYPE,
            (0, 0, 2) => ARM946ES_TCM_SIZE,

            // CR1: Control Register
            (1, 0, 0) => self.control,

            // CR2: Cacheability bits
            (2, 0, 0) => self.dcache_bits,
            (2, 0, 1) => self.icache_bits,

            // CR3: Bufferability bits
            (3, 0, 0) => self.write_buf_bits,

            // CR5: Access Permissions (standard 2-bit-per-region & extended 4-bit-per-region)
            (5, 0, 0) => pack_std_perm(self.data_perm),
            (5, 0, 1) => pack_std_perm(self.inst_perm),
            (5, 0, 2) => self.data_perm,
            (5, 0, 3) => self.inst_perm,

            // CR6: Protection Unit Regions 0..=7
            (6, 0..=7, 0 | 1) => self.mpu_regions[usize::from(crm)],

            // CR9: Cache Lockdown & TCM Regions
            (9, 0, 0) => self.dcache_lockdown,
            (9, 0, 1) => self.icache_lockdown,
            (9, 1, 0) => self.dtcm_reg,
            (9, 1, 1) => self.itcm_reg,

            // CR13: Trace Process ID
            (13, 0 | 1, 0 | 1) => self.process_id,

            _ => 0,
        }
    }

    /// Execute `MCR p15, 0, Rd, c<crn>, c<crm>, <opc2>`.
    ///
    /// Returns [`Cp15WriteEffect`] indicating whether the CPU should enter the
    /// Wait-For-Interrupt halt state or invalidate its decoded instruction block cache.
    pub fn write(&mut self, crn: u8, crm: u8, opc2: u8, val: u32) -> Cp15WriteEffect {
        let mut effect = Cp15WriteEffect::default();
        match (crn, crm, opc2) {
            // CR1: Control Register
            (1, 0, 0) => {
                let prev = self.control;
                self.set_control(val);
                // Reconfiguring ITCM, I-cache, L4, or high vectors affects instruction execution.
                let relevant = ctrl::ITCM_ENABLE
                    | ctrl::ITCM_LOAD_MODE
                    | ctrl::ICACHE_ENABLE
                    | ctrl::DISABLE_TBIT_LOAD_PC
                    | ctrl::HIGH_VECTORS;
                if (prev ^ self.control) & relevant != 0 {
                    effect.invalidate_icache = true;
                }
            }

            // CR2: Cacheability bits
            (2, 0, 0) => self.dcache_bits = val & 0xFF,
            (2, 0, 1) => self.icache_bits = val & 0xFF,

            // CR3: Bufferability bits
            (3, 0, 0) => self.write_buf_bits = val & 0xFF,

            // CR5: Access Permissions
            (5, 0, 0) => self.data_perm = unpack_std_perm(val),
            (5, 0, 1) => self.inst_perm = unpack_std_perm(val),
            (5, 0, 2) => self.data_perm = val,
            (5, 0, 3) => self.inst_perm = val,

            // CR6: Protection Unit Regions 0..=7
            (6, 0..=7, 0 | 1) => self.mpu_regions[usize::from(crm)] = val,

            // CR7: Cache Operations & Wait For Interrupt
            (7, 0, 4) | (7, 8, 2) => {
                effect.halt = true;
            }
            (7, 5, 0 | 1 | 2 | 4) | (7, 6, 0..=2) | (7, 7, 0) | (7, 14, 1 | 2) => {
                effect.invalidate_icache = true;
            }
            // Clean D-cache / Drain write buffer / Prefetch I-cache line: no-op
            (7, 10, 1 | 2 | 4) | (7, 13, 1) => {}

            // CR9: Cache Lockdown & TCM Region Registers
            (9, 0, 0) => self.dcache_lockdown = val,
            (9, 0, 1) => self.icache_lockdown = val,
            (9, 1, 0) => self.set_dtcm_reg(val),
            (9, 1, 1) => {
                self.set_itcm_reg(val);
                effect.invalidate_icache = true;
            }

            // CR13: Trace Process ID
            (13, 0 | 1, 0 | 1) => self.process_id = val,

            _ => {}
        }
        effect
    }
}

/// Decode ARM946E-S TCM virtual size field `bits[5:1]`: `512 << vsize`.
#[inline]
const fn decode_tcm_size(reg: u32) -> u32 {
    let vsize = (reg >> 1) & 0x1F;
    if vsize == 0 {
        0
    } else if vsize < 3 {
        // ARM946E-S minimum TCM virtual region size is 4 KiB (vsize = 3 -> 512 << 3 = 4096).
        4096
    } else if vsize >= 23 {
        // 4 GiB covers the entire 32-bit address space; clamp cleanly without shift overflow.
        u32::MAX
    } else {
        512u32 << vsize
    }
}

/// Pack 8 × 4-bit extended MPU permissions into 8 × 2-bit standard permissions (`CR5, Op2=0/1`).
#[inline]
const fn pack_std_perm(ext: u32) -> u32 {
    let mut out = 0u32;
    let mut i = 0u32;
    while i < 8 {
        let p = (ext >> (i * 4)) & 0x3;
        out |= p << (i * 2);
        i += 1;
    }
    out
}

/// Unpack 8 × 2-bit standard MPU permissions into 8 × 4-bit extended permissions.
#[inline]
const fn unpack_std_perm(std: u32) -> u32 {
    let mut out = 0u32;
    let mut i = 0u32;
    while i < 8 {
        let p = (std >> (i * 2)) & 0x3;
        out |= p << (i * 4);
        i += 1;
    }
    out
}
