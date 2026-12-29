// SPDX-License-Identifier: MIT
//! Clean-room Motorola MC68030 On-Chip PMMU (Line-F Coprocessor ID 0, `0xF0xx`).
//!
//! Implements:
//! - Full PMMU register file (`CRP`, `SRP`, `TC`, `TT0`, `TT1`, `MMUSR`).
//! - Multi-level page-table walker supporting short (4-byte) and long (8-byte)
//!   descriptors, early-termination page descriptors, indirect descriptors,
//!   function-code lookup (`FCL`), supervisor root pointer (`SRE`), limit checks,
//!   write-protect (`WP`), supervisor-only (`S`), used (`U`), and modified (`M`) bits.
//! - Transparent Translation registers (`TT0`/`TT1`) and CPU-space bypass (`FC = 7`).
//! - Fast 64-entry software ATC/TLB with `mmu_epoch()` invalidation counter for
//!   host Fastmem page-cache invalidation.
//! - PMMU instructions: `PMOVE`, `PFLUSH`/`PFLUSHA`, `PTEST` (`PTESTR`/`PTESTW`),
//!   `PLOAD` (`PLOADR`/`PLOADW`), `PBcc`, `PScc`, `PDBcc`, `PTRAPcc`.

use crate::BusM68k;

/// MC68030 PMMU Status Register (`MMUSR`) bit masks.
pub mod mmusr {
    /// Bus Error (bit 15).
    pub const B: u16 = 0x8000;
    /// Limit Violation (bit 14).
    pub const L: u16 = 0x4000;
    /// Supervisor-Only Violation (bit 13).
    pub const S: u16 = 0x2000;
    /// Write-Protected (bit 11).
    pub const W: u16 = 0x0800;
    /// Invalid Descriptor (bit 10).
    pub const I: u16 = 0x0400;
    /// Modified Page (bit 9).
    pub const M: u16 = 0x0200;
    /// Transparent Translation Hit (bit 6).
    pub const T: u16 = 0x0040;
    /// Number of table levels traversed mask (bits 2..=0).
    pub const N_MASK: u16 = 0x0007;
}

/// MC68030 Translation Control (`TC`) register bit masks.
pub mod tc {
    /// Translation Enable (bit 31).
    pub const E: u32 = 0x8000_0000;
    /// Supervisor Root Pointer Enable (bit 25).
    pub const SRE: u32 = 0x0200_0000;
    /// Function Code Lookup Enable (bit 24).
    pub const FCL: u32 = 0x0100_0000;
}

/// Number of entries in the direct-mapped software ATC/TLB (power of two).
const TLB_SIZE: usize = 64;
const TLB_MASK: usize = TLB_SIZE - 1;

/// Single software ATC/TLB entry caching a translated `2^PS`-byte page.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
struct TlbEntry {
    valid: bool,
    vpn: u32,
    fc: u8,
    wp: bool,
    modified: bool,
    supervisor_only: bool,
    phys_page: u32,
    desc_addr: u32,
    levels: u8,
}

/// Serializable architectural MC68030 PMMU register snapshot (guest-only).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PmmuSaveState {
    pub crp: u64,
    pub srp: u64,
    pub tc: u32,
    pub tt0: u32,
    pub tt1: u32,
    pub mmusr: u16,
    pub epoch: u64,
}

/// Detailed result of a PMMU page-table walk (`translate` or `PTEST`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct WalkResult {
    /// Translated 32-bit physical address (valid when `fault == false`).
    pub phys_addr: u32,
    /// Computed `MMUSR` status flags for this walk.
    pub mmusr: u16,
    /// Physical address of the last descriptor fetched during the walk (for `PTEST ..., An`).
    pub last_desc_addr: u32,
    /// True if access is denied (Invalid, Limit, Supervisor-Only, or Write-Protect on write).
    pub fault: bool,
}

/// On-chip MC68030 PMMU state (registers + fast software ATC/TLB).
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PmmuState {
    /// 64-bit CPU Root Pointer (`CRP`).
    pub crp: u64,
    /// 64-bit Supervisor Root Pointer (`SRP`).
    pub srp: u64,
    /// 32-bit Translation Control (`TC`).
    pub tc: u32,
    /// 32-bit Transparent Translation Register 0 (`TT0`).
    pub tt0: u32,
    /// 32-bit Transparent Translation Register 1 (`TT1`).
    pub tt1: u32,
    /// 16-bit MMU Status Register (`MMUSR`).
    pub mmusr: u16,
    /// Monotonic invalidation counter bumped on `PFLUSH`/`PFLUSHA` and `PMOVE` to
    /// `TC`/`CRP`/`SRP`/`TT0`/`TT1` so host systems can invalidate Fastmem tables.
    pub epoch: u64,
    /// Ephemeral software ATC/TLB cache (not serialized; cleared on load/reset).
    #[cfg_attr(feature = "serde", serde(skip, default = "default_tlb"))]
    tlb: [TlbEntry; TLB_SIZE],
}

#[cfg(feature = "serde")]
fn default_tlb() -> [TlbEntry; TLB_SIZE] {
    [TlbEntry::default(); TLB_SIZE]
}

impl Default for PmmuState {
    fn default() -> Self {
        Self::new()
    }
}

/// Compare only architectural PMMU state so SaveState round-trips are exact even
/// after ephemeral TLB fills.
impl PartialEq for PmmuState {
    fn eq(&self, other: &Self) -> bool {
        self.crp == other.crp
            && self.srp == other.srp
            && self.tc == other.tc
            && self.tt0 == other.tt0
            && self.tt1 == other.tt1
            && self.mmusr == other.mmusr
            && self.epoch == other.epoch
    }
}

impl Eq for PmmuState {}

impl PmmuState {
    /// Construct a reset MC68030 PMMU (`TC.E = 0`, `TT0.E = 0`, `TT1.E = 0`).
    pub const fn new() -> Self {
        Self {
            crp: 0x7FFF_0001_0000_0000,
            srp: 0x7FFF_0001_0000_0000,
            tc: 0,
            tt0: 0,
            tt1: 0,
            mmusr: 0,
            epoch: 0,
            tlb: [TlbEntry {
                valid: false,
                vpn: 0,
                fc: 0,
                wp: false,
                modified: false,
                supervisor_only: false,
                phys_page: 0,
                desc_addr: 0,
                levels: 0,
            }; TLB_SIZE],
        }
    }

    /// Reset PMMU registers to power-on state and flush the ATC/TLB.
    pub fn reset(&mut self) {
        self.crp = 0x7FFF_0001_0000_0000;
        self.srp = 0x7FFF_0001_0000_0000;
        self.tc = 0;
        self.tt0 = 0;
        self.tt1 = 0;
        self.mmusr = 0;
        self.flush_all();
    }

    /// Capture architectural PMMU state into a compact snapshot.
    pub const fn save_state(&self) -> PmmuSaveState {
        PmmuSaveState {
            crp: self.crp,
            srp: self.srp,
            tc: self.tc,
            tt0: self.tt0,
            tt1: self.tt1,
            mmusr: self.mmusr,
            epoch: self.epoch,
        }
    }

    /// Restore architectural PMMU state and clear the ephemeral TLB cache.
    pub fn load_state(&mut self, state: &PmmuSaveState) {
        self.crp = state.crp;
        self.srp = state.srp;
        self.tc = state.tc;
        self.tt0 = state.tt0;
        self.tt1 = state.tt1;
        self.mmusr = state.mmusr;
        self.epoch = state.epoch;
        self.clear_tlb_only();
    }

    /// Returns true if paged address translation (`TC.E`) is currently enabled.
    #[inline]
    pub const fn translation_enabled(&self) -> bool {
        (self.tc & tc::E) != 0
    }

    /// Returns true if either `TC.E` or any Transparent Translation register is active.
    #[inline]
    pub const fn is_active(&self) -> bool {
        (self.tc & tc::E) != 0 || ((self.tt0 | self.tt1) & 0x8000) != 0
    }

    /// Configured page size shift `PS` (`8..=15`, i.e., 256 B .. 32 KiB).
    #[inline]
    pub const fn page_shift(&self) -> u32 {
        (self.tc >> 20) & 0xF
    }

    /// Validate a candidate `TC` value per MC68030 UM §9.6.1.3.
    ///
    /// Returns `true` if legal (including whenever `TC.E == 0`), or `false` if an
    /// MMU Configuration Error (Vector 56) must be taken.
    pub const fn is_valid_tc(val: u32) -> bool {
        if (val & tc::E) == 0 {
            return true;
        }
        let ps = (val >> 20) & 0xF;
        let is_bits = (val >> 16) & 0xF;
        let tia = (val >> 12) & 0xF;
        let tib = (val >> 8) & 0xF;
        let tic = (val >> 4) & 0xF;
        let tid = val & 0xF;

        let fcl = (val & tc::FCL) != 0;
        if ps < 8 || (!fcl && tia == 0) {
            return false;
        }
        let mut ti_sum = 0;
        if tia != 0 {
            ti_sum += tia;
            if tib != 0 {
                ti_sum += tib;
                if tic != 0 {
                    ti_sum += tic;
                    if tid != 0 {
                        ti_sum += tid;
                    }
                }
            }
        }
        (is_bits + ti_sum + ps) <= 32
    }

    /// Clear TLB entries without changing `epoch` (used on `load_state`).
    fn clear_tlb_only(&mut self) {
        for entry in &mut self.tlb {
            entry.valid = false;
        }
    }

    /// Invalidate all ATC/TLB entries and bump `epoch` (`PFLUSHA` / `PMOVE` with `FD=0`).
    pub fn flush_all(&mut self) {
        self.clear_tlb_only();
        self.epoch = self.epoch.wrapping_add(1);
    }

    /// Invalidate ATC/TLB entries matching function code `fc` under `fc_mask` (`PFLUSH fc,#mask`).
    ///
    /// On MC68030, bits that are `1` in `fc_mask` are compared (significant), while `0` bits
    /// are don't-care (`(entry.fc ^ fc) & fc_mask == 0`).
    pub fn flush_fc(&mut self, fc: u8, fc_mask: u8) {
        let sig = fc_mask & 7;
        for entry in &mut self.tlb {
            if entry.valid && ((entry.fc ^ fc) & sig) == 0 {
                entry.valid = false;
            }
        }
        self.epoch = self.epoch.wrapping_add(1);
    }

    /// Invalidate ATC/TLB entries matching `fc/fc_mask` AND logical page `addr` (`PFLUSH fc,#mask,<ea>`).
    pub fn flush_fc_addr(&mut self, fc: u8, fc_mask: u8, addr: u32) {
        let ps = self.page_shift().clamp(8, 15);
        let vpn = addr >> ps;
        let sig = fc_mask & 7;
        for entry in &mut self.tlb {
            if entry.valid && entry.vpn == vpn && ((entry.fc ^ fc) & sig) == 0 {
                entry.valid = false;
            }
        }
        self.epoch = self.epoch.wrapping_add(1);
    }

    /// Test whether a Transparent Translation register (`TT0` or `TT1`) matches `(addr, fc, is_read)`.
    #[inline]
    pub const fn matches_tt(tt: u32, addr: u32, fc: u8, is_read: bool) -> bool {
        if (tt & 0x8000) == 0 {
            return false;
        }
        // Logical address bits 31..24: mask bits set to 1 are ignored (don't-care).
        let base = ((tt >> 24) & 0xFF) as u8;
        let mask = ((tt >> 16) & 0xFF) as u8;
        let hi = (addr >> 24) as u8;
        if ((hi ^ base) & !mask) != 0 {
            return false;
        }
        // Function code bits 6..4 (base) and 2..0 (mask, 1 = don't-care).
        let fc_base = ((tt >> 4) & 7) as u8;
        let fc_mask = (tt & 7) as u8;
        if ((fc ^ fc_base) & !fc_mask) != 0 {
            return false;
        }
        // RWM (bit 8): 1 ignores R/W; 0 requires match against R/W (bit 9, 1 = read, 0 = write).
        let rwm = (tt & 0x0100) != 0;
        let rw_read = (tt & 0x0200) != 0;
        rwm || (is_read == rw_read)
    }

    /// Check if either `TT0` or `TT1` transparently translates `(addr, fc, is_read)`.
    #[inline]
    pub const fn check_transparent(&self, addr: u32, fc: u8, is_read: bool) -> bool {
        Self::matches_tt(self.tt0, addr, fc, is_read)
            || Self::matches_tt(self.tt1, addr, fc, is_read)
    }

    /// Evaluate a 4-bit PMMU condition code (`0..=15`) against `self.mmusr`.
    #[inline]
    pub const fn eval_condition(&self, cond: u8) -> bool {
        let s = self.mmusr;
        match cond & 0xF {
            0 => (s & mmusr::B) != 0,  // BS
            1 => (s & mmusr::B) == 0,  // BC
            2 => (s & mmusr::L) != 0,  // LS
            3 => (s & mmusr::L) == 0,  // LC
            4 => (s & mmusr::S) != 0,  // SS
            5 => (s & mmusr::S) == 0,  // SC
            6 => false,                // AS (unused on MC68030)
            7 => true,                 // AC
            8 => (s & mmusr::W) != 0,  // WS
            9 => (s & mmusr::W) == 0,  // WC
            10 => (s & mmusr::I) != 0, // IS
            11 => (s & mmusr::I) == 0, // IC
            12 => false,               // GS (unused on MC68030)
            13 => true,                // GC
            14 => false,               // CS (unused on MC68030)
            _ => true,                 // CC
        }
    }

    /// Translate logical `addr` for `fc` and `is_write` through the fast TLB / page-table walker.
    ///
    /// Returns `Ok(phys_addr)` or `Err(mmusr_flags)` on translation/permission fault.
    #[inline]
    pub fn translate<B: BusM68k>(
        &mut self,
        bus: &mut B,
        addr: u32,
        fc: u8,
        is_write: bool,
    ) -> Result<u32, u16> {
        // Fast path: PMMU completely disabled.
        if !self.is_active() {
            return Ok(addr);
        }
        // CPU Space (FC = 7) always bypasses address translation.
        if (fc & 7) == 7 {
            return Ok(addr);
        }
        // Transparent Translation registers override paged translation.
        if self.check_transparent(addr, fc & 7, !is_write) {
            return Ok(addr);
        }
        // If TC.E == 0 (only TT was enabled), pass through untranslated.
        if !self.translation_enabled() {
            return Ok(addr);
        }

        let ps = self.page_shift().clamp(8, 15);
        let vpn = addr >> ps;
        let offset_mask = (1u32 << ps) - 1;
        let slot = ((vpn as usize) ^ usize::from(fc & 7)) & TLB_MASK;
        let entry = self.tlb[slot];

        if entry.valid && entry.vpn == vpn && entry.fc == (fc & 7) {
            if entry.supervisor_only && (fc & 4) == 0 {
                return Err(mmusr::S | mmusr::I | u16::from(entry.levels & 7));
            }
            if is_write {
                if entry.wp {
                    return Err(mmusr::W | u16::from(entry.levels & 7));
                }
                if !entry.modified {
                    // Slow path: set M bit in physical page table descriptor & update TLB.
                    let walk = self.walk_page_table(bus, addr, fc & 7, true, 7, true);
                    if walk.fault {
                        return Err(walk.mmusr);
                    }
                    return Ok(walk.phys_addr);
                }
            }
            return Ok(entry.phys_page | (addr & offset_mask));
        }

        // TLB miss: walk page table, update U/M bits, and populate TLB on success.
        let walk = self.walk_page_table(bus, addr, fc & 7, is_write, 7, true);
        if walk.fault {
            Err(walk.mmusr)
        } else {
            Ok(walk.phys_addr)
        }
    }

    /// Execute `PLOAD` (`PLOADR`/`PLOADW`): walk page table, update U/(M), and load ATC/TLB.
    pub fn pload<B: BusM68k>(&mut self, bus: &mut B, addr: u32, fc: u8, is_write: bool) {
        if !self.translation_enabled() || (fc & 7) == 7 {
            return;
        }
        if self.check_transparent(addr, fc & 7, !is_write) {
            return;
        }
        let _ = self.walk_page_table(bus, addr, fc & 7, is_write, 7, true);
    }

    /// Execute `PTEST` (`PTESTR`/`PTESTW`) at `level` (`0..=7`), returning `(mmusr, last_desc_addr)`.
    ///
    /// - `level == 0`: searches only TT registers and the ATC/TLB (does not walk RAM tables).
    /// - `level == 1..=7`: walks up to `level` table levels without modifying `U`/`M` bits.
    pub fn ptest<B: BusM68k>(
        &mut self,
        bus: &mut B,
        addr: u32,
        fc: u8,
        is_write: bool,
        level: u8,
    ) -> (u16, u32) {
        let fc3 = fc & 7;
        // Transparent translation hit sets T=1, all other status bits 0.
        if self.check_transparent(addr, fc3, !is_write) {
            self.mmusr = mmusr::T;
            return (self.mmusr, 0);
        }

        if !self.translation_enabled() {
            self.mmusr = mmusr::I;
            return (self.mmusr, 0);
        }

        if level == 0 {
            let ps = self.page_shift().clamp(8, 15);
            let vpn = addr >> ps;
            let slot = ((vpn as usize) ^ usize::from(fc3)) & TLB_MASK;
            let entry = self.tlb[slot];
            if entry.valid && entry.vpn == vpn && entry.fc == fc3 {
                let mut status = 0u16;
                if entry.wp {
                    status |= mmusr::W;
                }
                if entry.modified {
                    status |= mmusr::M;
                }
                self.mmusr = status;
                return (self.mmusr, entry.desc_addr);
            }
            self.mmusr = mmusr::I;
            return (self.mmusr, 0);
        }

        let walk = self.walk_page_table(bus, addr, fc3, is_write, level, false);
        self.mmusr = walk.mmusr;
        (self.mmusr, walk.last_desc_addr)
    }

    /// Full MC68030 multi-level page-table walker.
    ///
    /// Reads descriptors directly from physical bus addresses (bypassing PMMU).
    /// When `update_table_and_tlb` is `true`, updates `U`/`M` bits in RAM and installs
    /// the resolved page into the software TLB.
    pub fn walk_page_table<B: BusM68k>(
        &mut self,
        bus: &mut B,
        logical_addr: u32,
        fc: u8,
        is_write: bool,
        max_levels: u8,
        update_table_and_tlb: bool,
    ) -> WalkResult {
        let ps = self.page_shift().clamp(8, 15);
        let is_bits = (self.tc >> 16) & 0xF;
        let fcl = (self.tc & tc::FCL) != 0;
        let sre = (self.tc & tc::SRE) != 0;
        let tis = [
            (self.tc >> 12) & 0xF,
            (self.tc >> 8) & 0xF,
            (self.tc >> 4) & 0xF,
            self.tc & 0xF,
        ];

        // Select root pointer (SRP for supervisor when SRE=1, else CRP).
        let root = if sre && (fc & 4) != 0 {
            self.srp
        } else {
            self.crp
        };
        let root_hi = (root >> 32) as u32;
        let root_lo = root as u32;
        let root_dt = root_hi & 3;

        let mut status: u16 = 0;
        let mut levels: u8 = 0;
        let mut last_desc_addr: u32 = 0;

        if root_dt == 0 {
            return WalkResult {
                phys_addr: 0,
                mmusr: mmusr::I,
                last_desc_addr: 0,
                fault: true,
            };
        }
        if root_dt == 1 {
            // Direct early-termination page descriptor in root pointer.
            let phys = root_lo.wrapping_add(logical_addr);
            if update_table_and_tlb {
                self.install_tlb(logical_addr, fc, ps, phys, false, is_write, false, 0, 0);
            }
            return WalkResult {
                phys_addr: phys,
                mmusr: 0,
                last_desc_addr: 0,
                fault: false,
            };
        }

        let mut table_addr = root_lo & 0xFFFF_FFF0;
        let mut is_long_table = root_dt == 3;
        let mut has_limit = true;
        let mut limit = (root_hi >> 16) & 0x7FFF;
        let mut lower_limit = (root_hi & 0x8000_0000) != 0;
        let mut wp = false;
        let mut supervisor_only = false;
        let mut bit_pos: u32 = 32u32.saturating_sub(is_bits);

        // Build the sequence of lookup steps: optional FCL (3-bit FC) + non-zero TIA..TID.
        let mut step_indices = [0u32; 5];
        let mut step_bit_pos_after = [0u32; 5];
        let mut num_steps = 0usize;

        if fcl {
            step_indices[num_steps] = u32::from(fc & 7);
            step_bit_pos_after[num_steps] = bit_pos;
            num_steps += 1;
        }
        for &ti in &tis {
            if ti == 0 {
                break;
            }
            let shift = bit_pos.saturating_sub(ti);
            let mask = if ti >= 32 {
                0xFFFF_FFFF
            } else {
                (1u32 << ti) - 1
            };
            let idx = (logical_addr >> shift) & mask;
            bit_pos = shift;
            step_indices[num_steps] = idx;
            step_bit_pos_after[num_steps] = bit_pos;
            num_steps += 1;
        }

        for step in 0..num_steps {
            if levels >= max_levels {
                return WalkResult {
                    phys_addr: 0,
                    mmusr: status | u16::from(levels & 7),
                    last_desc_addr,
                    fault: false,
                };
            }

            let index = step_indices[step];
            let rem_bits = step_bit_pos_after[step];
            let is_leaf_step = step + 1 == num_steps;

            // Limit check (for long-format parent descriptors & root pointer).
            if has_limit {
                let violated = if lower_limit {
                    index < limit
                } else {
                    index > limit
                };
                if violated {
                    status |= mmusr::L | mmusr::I;
                    return WalkResult {
                        phys_addr: 0,
                        mmusr: status | u16::from(levels & 7),
                        last_desc_addr,
                        fault: true,
                    };
                }
            }

            levels = levels.saturating_add(1);

            if is_long_table {
                let desc_addr = table_addr.wrapping_add(index.wrapping_mul(8));
                last_desc_addr = desc_addr;
                let hi = phys_read32(bus, desc_addr);
                let lo = phys_read32(bus, desc_addr.wrapping_add(4));
                let dt = hi & 3;
                if (hi & 0x0004) != 0 {
                    wp = true;
                }
                if (hi & 0x0100) != 0 {
                    supervisor_only = true;
                }

                if dt == 0 {
                    status |= mmusr::I;
                    if wp {
                        status |= mmusr::W;
                    }
                    if supervisor_only && (fc & 4) == 0 {
                        status |= mmusr::S;
                    }
                    return WalkResult {
                        phys_addr: 0,
                        mmusr: status | u16::from(levels & 7),
                        last_desc_addr,
                        fault: true,
                    };
                }

                // Check supervisor violation on long descriptor.
                if supervisor_only && (fc & 4) == 0 {
                    status |= mmusr::S | mmusr::I;
                    if wp {
                        status |= mmusr::W;
                    }
                    return WalkResult {
                        phys_addr: 0,
                        mmusr: status | u16::from(levels & 7),
                        last_desc_addr,
                        fault: true,
                    };
                }

                if dt == 1 {
                    // Long Page Descriptor (normal or early-termination).
                    let mut modified = (hi & 0x0010) != 0;
                    if wp {
                        status |= mmusr::W;
                    }
                    if modified {
                        status |= mmusr::M;
                    }
                    let write_fault = is_write && wp;

                    if update_table_and_tlb && !write_fault {
                        let mut new_hi = hi | 0x0008; // U bit
                        if is_write {
                            new_hi |= 0x0010; // M bit
                            modified = true;
                            status |= mmusr::M;
                        }
                        if new_hi != hi {
                            phys_write32(bus, desc_addr, new_hi);
                        }
                    }

                    let offset_mask = low_bit_mask(rem_bits);
                    let phys_addr = (lo & !offset_mask) | (logical_addr & offset_mask);
                    if update_table_and_tlb && !write_fault {
                        self.install_tlb(
                            logical_addr,
                            fc,
                            ps,
                            phys_addr,
                            wp,
                            modified,
                            supervisor_only,
                            desc_addr,
                            levels,
                        );
                    }
                    return WalkResult {
                        phys_addr,
                        mmusr: status | u16::from(levels & 7),
                        last_desc_addr,
                        fault: write_fault,
                    };
                }

                // Table descriptor (DT == 2 or DT == 3).
                if update_table_and_tlb && (hi & 0x0008) == 0 {
                    phys_write32(bus, desc_addr, hi | 0x0008);
                }

                if is_leaf_step {
                    // Indirect descriptor at leaf level.
                    return self.follow_indirect(
                        bus,
                        logical_addr,
                        fc,
                        ps,
                        is_write,
                        rem_bits,
                        lo & 0xFFFF_FFFC,
                        dt == 3,
                        wp,
                        supervisor_only,
                        levels,
                        update_table_and_tlb,
                    );
                }

                table_addr = lo & 0xFFFF_FFF0;
                is_long_table = dt == 3;
                has_limit = true;
                limit = (hi >> 16) & 0x7FFF;
                lower_limit = (hi & 0x8000_0000) != 0;
            } else {
                let desc_addr = table_addr.wrapping_add(index.wrapping_mul(4));
                last_desc_addr = desc_addr;
                let desc = phys_read32(bus, desc_addr);
                let dt = desc & 3;
                if (desc & 0x0004) != 0 {
                    wp = true;
                }

                if dt == 0 {
                    status |= mmusr::I;
                    if wp {
                        status |= mmusr::W;
                    }
                    return WalkResult {
                        phys_addr: 0,
                        mmusr: status | u16::from(levels & 7),
                        last_desc_addr,
                        fault: true,
                    };
                }

                if dt == 1 {
                    // Short Page Descriptor (normal or early-termination).
                    let mut modified = (desc & 0x0010) != 0;
                    if wp {
                        status |= mmusr::W;
                    }
                    if modified {
                        status |= mmusr::M;
                    }
                    let write_fault = is_write && wp;

                    if update_table_and_tlb && !write_fault {
                        let mut new_desc = desc | 0x0008; // U bit
                        if is_write {
                            new_desc |= 0x0010; // M bit
                            modified = true;
                            status |= mmusr::M;
                        }
                        if new_desc != desc {
                            phys_write32(bus, desc_addr, new_desc);
                        }
                    }

                    let offset_mask = low_bit_mask(rem_bits);
                    let phys_addr = (desc & !offset_mask) | (logical_addr & offset_mask);
                    if update_table_and_tlb && !write_fault {
                        self.install_tlb(
                            logical_addr,
                            fc,
                            ps,
                            phys_addr,
                            wp,
                            modified,
                            supervisor_only,
                            desc_addr,
                            levels,
                        );
                    }
                    return WalkResult {
                        phys_addr,
                        mmusr: status | u16::from(levels & 7),
                        last_desc_addr,
                        fault: write_fault,
                    };
                }

                // Short Table Descriptor (DT == 2 or DT == 3).
                if update_table_and_tlb && (desc & 0x0008) == 0 {
                    phys_write32(bus, desc_addr, desc | 0x0008);
                }

                if is_leaf_step {
                    return self.follow_indirect(
                        bus,
                        logical_addr,
                        fc,
                        ps,
                        is_write,
                        rem_bits,
                        desc & 0xFFFF_FFFC,
                        dt == 3,
                        wp,
                        supervisor_only,
                        levels,
                        update_table_and_tlb,
                    );
                }

                table_addr = desc & 0xFFFF_FFF0;
                is_long_table = dt == 3;
                has_limit = false;
            }
        }

        WalkResult {
            phys_addr: 0,
            mmusr: mmusr::I | u16::from(levels & 7),
            last_desc_addr,
            fault: true,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn follow_indirect<B: BusM68k>(
        &mut self,
        bus: &mut B,
        logical_addr: u32,
        fc: u8,
        ps: u32,
        is_write: bool,
        rem_bits: u32,
        ind_addr: u32,
        is_long: bool,
        mut wp: bool,
        mut supervisor_only: bool,
        prev_levels: u8,
        update_table_and_tlb: bool,
    ) -> WalkResult {
        let levels = prev_levels.saturating_add(1);
        let mut status = 0u16;
        let (dt, page_base, mut modified, hi_word) = if is_long {
            let hi = phys_read32(bus, ind_addr);
            let lo = phys_read32(bus, ind_addr.wrapping_add(4));
            if (hi & 0x0004) != 0 {
                wp = true;
            }
            if (hi & 0x0100) != 0 {
                supervisor_only = true;
            }
            (hi & 3, lo, (hi & 0x0010) != 0, hi)
        } else {
            let desc = phys_read32(bus, ind_addr);
            if (desc & 0x0004) != 0 {
                wp = true;
            }
            (desc & 3, desc, (desc & 0x0010) != 0, desc)
        };

        if dt != 1 {
            status |= mmusr::I;
            if wp {
                status |= mmusr::W;
            }
            return WalkResult {
                phys_addr: 0,
                mmusr: status | u16::from(levels & 7),
                last_desc_addr: ind_addr,
                fault: true,
            };
        }
        if supervisor_only && (fc & 4) == 0 {
            status |= mmusr::S | mmusr::I;
            if wp {
                status |= mmusr::W;
            }
            return WalkResult {
                phys_addr: 0,
                mmusr: status | u16::from(levels & 7),
                last_desc_addr: ind_addr,
                fault: true,
            };
        }

        if wp {
            status |= mmusr::W;
        }
        if modified {
            status |= mmusr::M;
        }
        let write_fault = is_write && wp;
        if update_table_and_tlb && !write_fault {
            let mut new_hi = hi_word | 0x0008;
            if is_write {
                new_hi |= 0x0010;
                modified = true;
                status |= mmusr::M;
            }
            if new_hi != hi_word {
                phys_write32(bus, ind_addr, new_hi);
            }
        }

        let offset_mask = low_bit_mask(rem_bits);
        let phys_addr = (page_base & !offset_mask) | (logical_addr & offset_mask);
        if update_table_and_tlb && !write_fault {
            self.install_tlb(
                logical_addr,
                fc,
                ps,
                phys_addr,
                wp,
                modified,
                supervisor_only,
                ind_addr,
                levels,
            );
        }
        WalkResult {
            phys_addr,
            mmusr: status | u16::from(levels & 7),
            last_desc_addr: ind_addr,
            fault: write_fault,
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn install_tlb(
        &mut self,
        logical_addr: u32,
        fc: u8,
        ps: u32,
        phys_addr: u32,
        wp: bool,
        modified: bool,
        supervisor_only: bool,
        desc_addr: u32,
        levels: u8,
    ) {
        let vpn = logical_addr >> ps;
        let offset_mask = (1u32 << ps) - 1;
        let slot = ((vpn as usize) ^ usize::from(fc & 7)) & TLB_MASK;
        self.tlb[slot] = TlbEntry {
            valid: true,
            vpn,
            fc: fc & 7,
            wp,
            modified,
            supervisor_only,
            phys_page: phys_addr & !offset_mask,
            desc_addr,
            levels,
        };
    }
}

#[inline]
const fn low_bit_mask(bits: u32) -> u32 {
    if bits >= 32 {
        0xFFFF_FFFF
    } else if bits == 0 {
        0
    } else {
        (1u32 << bits) - 1
    }
}

#[inline]
fn phys_read32<B: BusM68k>(bus: &mut B, addr: u32) -> u32 {
    let hi = bus.read16(addr);
    let lo = bus.read16(addr.wrapping_add(2));
    (u32::from(hi) << 16) | u32::from(lo)
}

#[inline]
fn phys_write32<B: BusM68k>(bus: &mut B, addr: u32, val: u32) {
    bus.write16(addr, (val >> 16) as u16);
    bus.write16(addr.wrapping_add(2), val as u16);
}
