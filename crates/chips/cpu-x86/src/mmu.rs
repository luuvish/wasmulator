// SPDX-License-Identifier: MIT
//! x86 Segmentation, Protected Mode (80286 16-bit & 80386 32-bit), 4 KiB Hardware
//! Paging + TLB, Virtual-8086 Mode, Hardware TSS Task Switching, Gate/Interrupt/
//! Exception Delivery, Atomic Page-Fault Restartability, and 80286 `LOADALL`.

use crate::bus::X86Bus;
use crate::state::{
    cr0, eflags, exc, reg, seg, DescriptorTableReg, SegmentReg, SystemSegReg, X86State, TLB_DIRTY,
    TLB_USER, TLB_WRITABLE,
};

/// Architectural x86 CPU exception/fault raised during instruction execution.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum X86Fault {
    DivideError,
    Debug,
    Breakpoint,
    Overflow,
    BoundRange,
    InvalidOpcode,
    DeviceNotAvailable,
    DoubleFault,
    InvalidTss(u16),
    SegmentNotPresent(u16),
    StackFault(u16),
    GeneralProtection(u16),
    PageFault { cr2: u32, error: u32 },
    FpuError,
}

impl X86Fault {
    /// Exception vector number (`0..=16`).
    #[inline]
    pub const fn vector(self) -> u8 {
        match self {
            Self::DivideError => exc::DE,
            Self::Debug => exc::DB,
            Self::Breakpoint => exc::BP,
            Self::Overflow => exc::OF,
            Self::BoundRange => exc::BR,
            Self::InvalidOpcode => exc::UD,
            Self::DeviceNotAvailable => exc::NM,
            Self::DoubleFault => exc::DF,
            Self::InvalidTss(_) => exc::TS,
            Self::SegmentNotPresent(_) => exc::NP,
            Self::StackFault(_) => exc::SS,
            Self::GeneralProtection(_) => exc::GP,
            Self::PageFault { .. } => exc::PF,
            Self::FpuError => exc::MF,
        }
    }

    /// Optional error code pushed on the stack in protected mode.
    #[inline]
    pub const fn error_code(self) -> Option<u32> {
        match self {
            Self::DoubleFault => Some(0),
            Self::InvalidTss(e)
            | Self::SegmentNotPresent(e)
            | Self::StackFault(e)
            | Self::GeneralProtection(e) => Some(e as u32),
            Self::PageFault { error, .. } => Some(error),
            _ => None,
        }
    }

    /// True for trap-class exceptions (`#BP`, `#OF`) whose pushed `EIP` points to the
    /// *next* instruction rather than the faulting instruction.
    #[inline]
    pub const fn is_trap(self) -> bool {
        matches!(self, Self::Breakpoint | Self::Overflow)
    }
}

/// Result type for all x86 memory, descriptor, and instruction execution helpers.
pub type CpuResult<T> = Result<T, X86Fault>;

/// Hardware task-switch trigger reason.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum TaskSwitchKind {
    Jmp,
    Call,
    Int,
    Iret,
}

/// Decoded interrupt/trap/call/task gate descriptor.
#[derive(Copy, Clone, Debug)]
pub struct GateDesc {
    pub selector: u16,
    pub offset: u32,
    pub param_count: u8,
    pub access: u8,
    pub gate_type: u8,
}

impl GateDesc {
    #[inline]
    pub const fn from_raw(raw: u64, is_386: bool) -> Self {
        let off_lo = (raw & 0xFFFF) as u32;
        let selector = ((raw >> 16) & 0xFFFF) as u16;
        let param_count = ((raw >> 32) & 0x1F) as u8;
        let access = ((raw >> 40) & 0xFF) as u8;
        let off_hi = if is_386 {
            ((raw >> 48) & 0xFFFF) as u32
        } else {
            0
        };
        Self {
            selector,
            offset: off_lo | (off_hi << 16),
            param_count,
            access,
            gate_type: access & 0x0F,
        }
    }

    #[inline(always)]
    pub const fn is_present(self) -> bool {
        (self.access & 0x80) != 0
    }

    #[inline(always)]
    pub const fn dpl(self) -> u8 {
        (self.access >> 5) & 3
    }
}

#[inline(always)]
const fn pf_error(present: bool, is_write: bool, is_user: bool) -> u32 {
    (if present { 1 } else { 0 }) | (if is_write { 2 } else { 0 }) | (if is_user { 4 } else { 0 })
}

impl X86State {
    // ========================================================================
    // Physical & Linear Translation + 4 KiB Paging + TLB
    // ========================================================================

    /// Apply model physical address bus width and external A20 gate mask.
    #[inline(always)]
    pub fn mask_phys<B: X86Bus>(&self, bus: &B, phys: u32) -> u32 {
        phys & self.model.phys_addr_mask(bus.a20_enabled())
    }

    /// Physical memory reads/writes through `bus` with A20 masking and SMC tracking.
    #[inline(always)]
    pub fn phys_read8<B: X86Bus>(&self, bus: &mut B, phys: u32) -> u8 {
        bus.read8(self.mask_phys(bus, phys))
    }

    #[inline(always)]
    pub fn phys_read16<B: X86Bus>(&self, bus: &mut B, phys: u32) -> u16 {
        let p0 = self.mask_phys(bus, phys);
        let p1 = self.mask_phys(bus, phys.wrapping_add(1));
        if p1 == p0.wrapping_add(1) {
            bus.read16(p0)
        } else {
            u16::from_le_bytes([bus.read8(p0), bus.read8(p1)])
        }
    }

    #[inline(always)]
    pub fn phys_read32<B: X86Bus>(&self, bus: &mut B, phys: u32) -> u32 {
        let p0 = self.mask_phys(bus, phys);
        let p3 = self.mask_phys(bus, phys.wrapping_add(3));
        if p3 == p0.wrapping_add(3) {
            bus.read32(p0)
        } else {
            let lo = self.phys_read16(bus, phys);
            let hi = self.phys_read16(bus, phys.wrapping_add(2));
            u32::from(lo) | (u32::from(hi) << 16)
        }
    }

    #[inline(always)]
    pub fn phys_write8<B: X86Bus>(&mut self, bus: &mut B, phys: u32, val: u8) {
        let p = self.mask_phys(bus, phys);
        bus.write8(p, val);
        self.record_dirty_phys(p);
    }

    #[inline(always)]
    pub fn phys_write16<B: X86Bus>(&mut self, bus: &mut B, phys: u32, val: u16) {
        let p0 = self.mask_phys(bus, phys);
        let p1 = self.mask_phys(bus, phys.wrapping_add(1));
        if p1 == p0.wrapping_add(1) {
            bus.write16(p0, val);
            self.record_dirty_phys(p0);
            if (p0 & 0xFFF) == 0xFFF {
                self.record_dirty_phys(p1);
            }
        } else {
            let [lo, hi] = val.to_le_bytes();
            bus.write8(p0, lo);
            bus.write8(p1, hi);
            self.record_dirty_phys(p0);
            self.record_dirty_phys(p1);
        }
    }

    #[inline(always)]
    pub fn phys_write32<B: X86Bus>(&mut self, bus: &mut B, phys: u32, val: u32) {
        let p0 = self.mask_phys(bus, phys);
        let p3 = self.mask_phys(bus, phys.wrapping_add(3));
        if p3 == p0.wrapping_add(3) {
            bus.write32(p0, val);
            self.record_dirty_phys(p0);
            if (p0 & 0xFFF) > 0xFFC {
                self.record_dirty_phys(p3);
            }
        } else {
            self.phys_write16(bus, phys, val as u16);
            self.phys_write16(bus, phys.wrapping_add(2), (val >> 16) as u16);
        }
    }

    /// Translate linear address to physical address via 2-level 4 KiB hardware paging + TLB.
    ///
    /// Sets PDE/PTE Accessed & Dirty bits in guest RAM and raises `#PF` (`CR2` + error code)
    /// on missing pages or privilege/write-protect violations.
    pub fn translate_linear<B: X86Bus>(
        &mut self,
        bus: &mut B,
        linear: u32,
        is_write: bool,
        is_user: bool,
    ) -> CpuResult<u32> {
        if !self.is_paging() {
            return Ok(self.mask_phys(bus, linear));
        }

        let vpn = linear >> 12;
        let off = linear & 0xFFF;
        let wp = (self.cr0 & cr0::WP) != 0;

        // Fast TLB lookup.
        if let Some(entry) = self.tlb.lookup(vpn) {
            let user_ok = !is_user || (entry.flags & TLB_USER) != 0;
            let write_ok = !is_write
                || (((entry.flags & TLB_WRITABLE) != 0 || (!is_user && !wp))
                    && (entry.flags & TLB_DIRTY) != 0);
            if user_ok && write_ok {
                return Ok(self.mask_phys(bus, entry.phys_page | off));
            }
        }

        // Slow path: 2-level PDE -> PTE walk.
        let dir_idx = (linear >> 22) & 0x3FF;
        let tbl_idx = (linear >> 12) & 0x3FF;
        let pde_addr = (self.cr3 & 0xFFFF_F000) | (dir_idx << 2);
        let pde = self.phys_read32(bus, pde_addr);
        if (pde & 1) == 0 {
            return Err(X86Fault::PageFault {
                cr2: linear,
                error: pf_error(false, is_write, is_user),
            });
        }

        let pte_addr = (pde & 0xFFFF_F000) | (tbl_idx << 2);
        let pte = self.phys_read32(bus, pte_addr);
        if (pte & 1) == 0 {
            return Err(X86Fault::PageFault {
                cr2: linear,
                error: pf_error(false, is_write, is_user),
            });
        }

        let eff_user = ((pde & pte) & 0x04) != 0;
        let eff_rw = ((pde & pte) & 0x02) != 0;

        if is_user && !eff_user {
            return Err(X86Fault::PageFault {
                cr2: linear,
                error: pf_error(true, is_write, true),
            });
        }
        if is_write && !eff_rw && (is_user || wp) {
            return Err(X86Fault::PageFault {
                cr2: linear,
                error: pf_error(true, true, is_user),
            });
        }

        // Set PDE Accessed bit (bit 5) and PTE Accessed/Dirty bits (bits 5..=6).
        let new_pde = pde | 0x20;
        if new_pde != pde {
            self.phys_write32(bus, pde_addr, new_pde);
        }
        let mut new_pte = pte | 0x20;
        if is_write {
            new_pte |= 0x40;
        }
        if new_pte != pte {
            self.phys_write32(bus, pte_addr, new_pte);
        }

        let phys_page = new_pte & 0xFFFF_F000;
        let mut flags = 0u8;
        if eff_user {
            flags |= TLB_USER;
        }
        if eff_rw {
            flags |= TLB_WRITABLE;
        }
        if (new_pte & 0x40) != 0 {
            flags |= TLB_DIRTY;
        }
        self.tlb.insert(vpn, phys_page, flags);

        Ok(self.mask_phys(bus, phys_page | off))
    }

    /// Side-effect-free linear-to-physical translation for Stage 1 block decoding
    /// and disassemblers (never modifies TLB, PDE/PTE A/D bits, or bus state).
    pub fn translate_linear_peek<B: X86Bus>(&self, bus: &B, linear: u32) -> Option<u32> {
        if !self.is_paging() {
            return Some(self.mask_phys(bus, linear));
        }
        let is_user = self.cpl == 3;
        let vpn = linear >> 12;
        let off = linear & 0xFFF;
        if let Some(entry) = self.tlb.lookup(vpn) {
            if !is_user || (entry.flags & TLB_USER) != 0 {
                return Some(self.mask_phys(bus, entry.phys_page | off));
            }
            return None;
        }
        let peek32 = |addr: u32| -> u32 {
            let p0 = self.mask_phys(bus, addr);
            let p1 = self.mask_phys(bus, addr.wrapping_add(1));
            let p2 = self.mask_phys(bus, addr.wrapping_add(2));
            let p3 = self.mask_phys(bus, addr.wrapping_add(3));
            u32::from_le_bytes([bus.peek8(p0), bus.peek8(p1), bus.peek8(p2), bus.peek8(p3)])
        };
        let pde = peek32((self.cr3 & 0xFFFF_F000) | (((linear >> 22) & 0x3FF) << 2));
        if (pde & 1) == 0 {
            return None;
        }
        let pte = peek32((pde & 0xFFFF_F000) | (((linear >> 12) & 0x3FF) << 2));
        if (pte & 1) == 0 {
            return None;
        }
        if is_user && ((pde & pte) & 0x04) == 0 {
            return None;
        }
        Some(self.mask_phys(bus, (pte & 0xFFFF_F000) | off))
    }

    // ========================================================================
    // Linear Memory Access (System / Descriptor Tables / TSS)
    // ========================================================================

    pub fn read_lin8<B: X86Bus>(
        &mut self,
        bus: &mut B,
        linear: u32,
        is_user: bool,
    ) -> CpuResult<u8> {
        let p = self.translate_linear(bus, linear, false, is_user)?;
        Ok(self.phys_read8(bus, p))
    }

    pub fn read_lin16<B: X86Bus>(
        &mut self,
        bus: &mut B,
        linear: u32,
        is_user: bool,
    ) -> CpuResult<u16> {
        if !self.is_paging() || (linear & 0xFFF) <= 0xFFE {
            let p = self.translate_linear(bus, linear, false, is_user)?;
            Ok(self.phys_read16(bus, p))
        } else {
            let p0 = self.translate_linear(bus, linear, false, is_user)?;
            let p1 = self.translate_linear(bus, linear.wrapping_add(1), false, is_user)?;
            Ok(u16::from_le_bytes([
                self.phys_read8(bus, p0),
                self.phys_read8(bus, p1),
            ]))
        }
    }

    pub fn read_lin32<B: X86Bus>(
        &mut self,
        bus: &mut B,
        linear: u32,
        is_user: bool,
    ) -> CpuResult<u32> {
        if !self.is_paging() || (linear & 0xFFF) <= 0xFFC {
            let p = self.translate_linear(bus, linear, false, is_user)?;
            Ok(self.phys_read32(bus, p))
        } else {
            let p0 = self.translate_linear(bus, linear, false, is_user)?;
            let p3 = self.translate_linear(bus, linear.wrapping_add(3), false, is_user)?;
            let _ = p3;
            let mut b = [0u8; 4];
            for (i, slot) in b.iter_mut().enumerate() {
                let pi = if i == 0 {
                    p0
                } else {
                    self.translate_linear(bus, linear.wrapping_add(i as u32), false, is_user)?
                };
                *slot = self.phys_read8(bus, pi);
            }
            Ok(u32::from_le_bytes(b))
        }
    }

    pub fn read_lin64<B: X86Bus>(
        &mut self,
        bus: &mut B,
        linear: u32,
        is_user: bool,
    ) -> CpuResult<u64> {
        let lo = self.read_lin32(bus, linear, is_user)?;
        let hi = self.read_lin32(bus, linear.wrapping_add(4), is_user)?;
        Ok(u64::from(lo) | (u64::from(hi) << 32))
    }

    pub fn write_lin8<B: X86Bus>(
        &mut self,
        bus: &mut B,
        linear: u32,
        val: u8,
        is_user: bool,
    ) -> CpuResult<()> {
        let p = self.translate_linear(bus, linear, true, is_user)?;
        self.phys_write8(bus, p, val);
        Ok(())
    }

    pub fn write_lin16<B: X86Bus>(
        &mut self,
        bus: &mut B,
        linear: u32,
        val: u16,
        is_user: bool,
    ) -> CpuResult<()> {
        if !self.is_paging() || (linear & 0xFFF) <= 0xFFE {
            let p = self.translate_linear(bus, linear, true, is_user)?;
            self.phys_write16(bus, p, val);
            Ok(())
        } else {
            // Atomic cross-page pre-translation before writing ANY byte!
            let p0 = self.translate_linear(bus, linear, true, is_user)?;
            let p1 = self.translate_linear(bus, linear.wrapping_add(1), true, is_user)?;
            let [lo, hi] = val.to_le_bytes();
            self.phys_write8(bus, p0, lo);
            self.phys_write8(bus, p1, hi);
            Ok(())
        }
    }

    pub fn write_lin32<B: X86Bus>(
        &mut self,
        bus: &mut B,
        linear: u32,
        val: u32,
        is_user: bool,
    ) -> CpuResult<()> {
        if !self.is_paging() || (linear & 0xFFF) <= 0xFFC {
            let p = self.translate_linear(bus, linear, true, is_user)?;
            self.phys_write32(bus, p, val);
            Ok(())
        } else {
            // Pre-validate BOTH first and last page before modifying memory!
            let mut phys = [0u32; 4];
            for (i, slot) in phys.iter_mut().enumerate() {
                *slot = self.translate_linear(bus, linear.wrapping_add(i as u32), true, is_user)?;
            }
            let b = val.to_le_bytes();
            for i in 0..4 {
                self.phys_write8(bus, phys[i], b[i]);
            }
            Ok(())
        }
    }

    // ========================================================================
    // Segmented Memory Access (Limit / Access / Wraparound Checking)
    // ========================================================================

    /// Validate segment limits and permissions and return the linear address.
    #[inline]
    pub fn check_seg_linear(
        &self,
        seg_idx: usize,
        offset: u32,
        size: u32,
        is_write: bool,
        is_exec: bool,
    ) -> CpuResult<u32> {
        let s = self.segs[seg_idx];
        let seg_fault = || {
            if seg_idx == seg::SS {
                X86Fault::StackFault(0)
            } else {
                X86Fault::GeneralProtection(0)
            }
        };

        if !self.is_pm() {
            if self.model.is_real_mode_only() {
                return Ok(s.base.wrapping_add(offset & 0xFFFF));
            }
            // 286 / 386 Real Mode (respects unreal-mode segment limits).
            let end = offset.checked_add(size - 1).ok_or_else(seg_fault)?;
            if end > s.limit {
                return Err(seg_fault());
            }
            return Ok(s.base.wrapping_add(offset));
        }

        if self.is_v86() {
            let end = offset.checked_add(size - 1).ok_or_else(seg_fault)?;
            if end > 0xFFFF {
                return Err(seg_fault());
            }
            return Ok(s.base.wrapping_add(offset));
        }

        // Protected mode validation.
        if !s.valid {
            return Err(seg_fault());
        }
        if !s.is_present() {
            return Err(if seg_idx == seg::SS {
                X86Fault::StackFault(0)
            } else {
                X86Fault::SegmentNotPresent(0)
            });
        }
        if is_exec {
            if !s.is_code() {
                return Err(X86Fault::GeneralProtection(0));
            }
        } else if is_write {
            if !s.is_writable() {
                return Err(seg_fault());
            }
        } else if !s.is_readable() {
            return Err(seg_fault());
        }

        let end = offset.checked_add(size - 1).ok_or_else(seg_fault)?;
        if s.is_expand_down() {
            let max_upper = if s.is_32bit() { 0xFFFF_FFFF } else { 0xFFFF };
            if offset <= s.limit || end > max_upper {
                return Err(seg_fault());
            }
        } else if end > s.limit {
            return Err(seg_fault());
        }

        Ok(s.base.wrapping_add(offset))
    }

    #[inline]
    pub fn fetch_code8<B: X86Bus>(&mut self, bus: &mut B, offset: u32) -> CpuResult<u8> {
        let lin = self.check_seg_linear(seg::CS, offset, 1, false, true)?;
        self.read_lin8(bus, lin, self.cpl == 3)
    }

    #[inline]
    pub fn read_mem8<B: X86Bus>(
        &mut self,
        bus: &mut B,
        seg_idx: usize,
        offset: u32,
    ) -> CpuResult<u8> {
        let lin = self.check_seg_linear(seg_idx, offset, 1, false, false)?;
        self.read_lin8(bus, lin, self.cpl == 3)
    }

    #[inline]
    pub fn read_mem16<B: X86Bus>(
        &mut self,
        bus: &mut B,
        seg_idx: usize,
        offset: u32,
    ) -> CpuResult<u16> {
        // Strict 8086/8088/V30/V30MZ 16-bit segment wraparound at offset 0xFFFF!
        if !self.is_pm() && self.model.is_real_mode_only() && (offset & 0xFFFF) == 0xFFFF {
            let lo = self.read_mem8(bus, seg_idx, 0xFFFF)?;
            let hi = self.read_mem8(bus, seg_idx, 0x0000)?;
            return Ok(u16::from_le_bytes([lo, hi]));
        }
        let lin = self.check_seg_linear(seg_idx, offset, 2, false, false)?;
        self.read_lin16(bus, lin, self.cpl == 3)
    }

    #[inline]
    pub fn read_mem32<B: X86Bus>(
        &mut self,
        bus: &mut B,
        seg_idx: usize,
        offset: u32,
    ) -> CpuResult<u32> {
        if !self.is_pm() && self.model.is_real_mode_only() && (offset & 0xFFFF) > 0xFFFC {
            let lo = self.read_mem16(bus, seg_idx, offset & 0xFFFF)?;
            let hi = self.read_mem16(bus, seg_idx, offset.wrapping_add(2) & 0xFFFF)?;
            return Ok(u32::from(lo) | (u32::from(hi) << 16));
        }
        let lin = self.check_seg_linear(seg_idx, offset, 4, false, false)?;
        self.read_lin32(bus, lin, self.cpl == 3)
    }

    #[inline]
    pub fn write_mem8<B: X86Bus>(
        &mut self,
        bus: &mut B,
        seg_idx: usize,
        offset: u32,
        val: u8,
    ) -> CpuResult<()> {
        let lin = self.check_seg_linear(seg_idx, offset, 1, true, false)?;
        self.write_lin8(bus, lin, val, self.cpl == 3)
    }

    #[inline]
    pub fn write_mem16<B: X86Bus>(
        &mut self,
        bus: &mut B,
        seg_idx: usize,
        offset: u32,
        val: u16,
    ) -> CpuResult<()> {
        if !self.is_pm() && self.model.is_real_mode_only() && (offset & 0xFFFF) == 0xFFFF {
            let [lo, hi] = val.to_le_bytes();
            self.write_mem8(bus, seg_idx, 0xFFFF, lo)?;
            self.write_mem8(bus, seg_idx, 0x0000, hi)?;
            return Ok(());
        }
        let lin = self.check_seg_linear(seg_idx, offset, 2, true, false)?;
        self.write_lin16(bus, lin, val, self.cpl == 3)
    }

    #[inline]
    pub fn write_mem32<B: X86Bus>(
        &mut self,
        bus: &mut B,
        seg_idx: usize,
        offset: u32,
        val: u32,
    ) -> CpuResult<()> {
        if !self.is_pm() && self.model.is_real_mode_only() && (offset & 0xFFFF) > 0xFFFC {
            self.write_mem16(bus, seg_idx, offset & 0xFFFF, val as u16)?;
            self.write_mem16(
                bus,
                seg_idx,
                offset.wrapping_add(2) & 0xFFFF,
                (val >> 16) as u16,
            )?;
            return Ok(());
        }
        let lin = self.check_seg_linear(seg_idx, offset, 4, true, false)?;
        self.write_lin32(bus, lin, val, self.cpl == 3)
    }

    // ========================================================================
    // Stack Operations (Atomic SP update AFTER write / BEFORE commit!)
    // ========================================================================

    #[inline]
    pub fn sp_val(&self) -> u32 {
        if self.ss_is_32() {
            self.gpr[reg::ESP]
        } else {
            self.gpr[reg::ESP] & 0xFFFF
        }
    }

    #[inline]
    pub fn set_sp_val(&mut self, val: u32) {
        if self.ss_is_32() {
            self.gpr[reg::ESP] = val;
        } else {
            self.set_reg16(reg::SP, val as u16);
        }
    }

    #[inline]
    pub fn push16<B: X86Bus>(&mut self, bus: &mut B, val: u16) -> CpuResult<()> {
        let new_sp = if self.ss_is_32() {
            self.gpr[reg::ESP].wrapping_sub(2)
        } else {
            u32::from(self.reg16(reg::SP).wrapping_sub(2))
        };
        self.write_mem16(bus, seg::SS, new_sp, val)?;
        self.set_sp_val(new_sp);
        Ok(())
    }

    #[inline]
    pub fn push32<B: X86Bus>(&mut self, bus: &mut B, val: u32) -> CpuResult<()> {
        let new_sp = if self.ss_is_32() {
            self.gpr[reg::ESP].wrapping_sub(4)
        } else {
            u32::from(self.reg16(reg::SP).wrapping_sub(4))
        };
        self.write_mem32(bus, seg::SS, new_sp, val)?;
        self.set_sp_val(new_sp);
        Ok(())
    }

    #[inline]
    pub fn pop16<B: X86Bus>(&mut self, bus: &mut B) -> CpuResult<u16> {
        let sp = self.sp_val();
        let val = self.read_mem16(bus, seg::SS, sp)?;
        let new_sp = if self.ss_is_32() {
            sp.wrapping_add(2)
        } else {
            u32::from((sp as u16).wrapping_add(2))
        };
        self.set_sp_val(new_sp);
        Ok(val)
    }

    #[inline]
    pub fn pop32<B: X86Bus>(&mut self, bus: &mut B) -> CpuResult<u32> {
        let sp = self.sp_val();
        let val = self.read_mem32(bus, seg::SS, sp)?;
        let new_sp = if self.ss_is_32() {
            sp.wrapping_add(4)
        } else {
            u32::from((sp as u16).wrapping_add(4))
        };
        self.set_sp_val(new_sp);
        Ok(val)
    }

    // ========================================================================
    // Descriptor Table Lookup & Segment Register Loading
    // ========================================================================

    /// Locate and read an 8-byte descriptor from GDT or LDT, returning `(linear_addr, raw_u64)`.
    pub fn read_descriptor<B: X86Bus>(
        &mut self,
        bus: &mut B,
        selector: u16,
    ) -> CpuResult<(u32, u64)> {
        let err_sel = selector & 0xFFFC;
        let index = u32::from(selector & 0xFFF8);
        let ti = (selector & 0x0004) != 0;
        let (base, limit) = if ti {
            if !self.ldtr.valid {
                return Err(X86Fault::GeneralProtection(err_sel));
            }
            (self.ldtr.base, self.ldtr.limit)
        } else {
            if index == 0 {
                return Err(X86Fault::GeneralProtection(0));
            }
            (self.gdtr.base, u32::from(self.gdtr.limit))
        };
        if index.saturating_add(7) > limit {
            return Err(X86Fault::GeneralProtection(err_sel));
        }
        let lin = base.wrapping_add(index);
        let raw = self.read_lin64(bus, lin, false)?;
        Ok((lin, raw))
    }

    /// Mark the Accessed bit (bit 0 of descriptor byte 5) in memory.
    #[inline]
    pub fn mark_descriptor_accessed<B: X86Bus>(
        &mut self,
        bus: &mut B,
        desc_lin: u32,
        raw: u64,
    ) -> CpuResult<()> {
        let access = ((raw >> 40) & 0xFF) as u8;
        if (access & 1) == 0 {
            self.write_lin8(bus, desc_lin.wrapping_add(5), access | 1, false)?;
        }
        Ok(())
    }

    /// Load a data or stack segment register (`ES`, `SS`, `DS`, `FS`, `GS`).
    pub fn load_seg_reg<B: X86Bus>(
        &mut self,
        bus: &mut B,
        seg_idx: usize,
        selector: u16,
    ) -> CpuResult<()> {
        if !self.is_pm() {
            if self.model.is_386() {
                // Preserve cached limit/gran in 386 real mode (supports unreal mode!).
                self.segs[seg_idx].selector = selector;
                self.segs[seg_idx].base = u32::from(selector) << 4;
                self.segs[seg_idx].valid = true;
            } else {
                self.segs[seg_idx] = SegmentReg::new_real(selector);
            }
            return Ok(());
        }

        if self.is_v86() {
            self.segs[seg_idx] = SegmentReg::new_v86(selector);
            return Ok(());
        }

        let err_sel = selector & 0xFFFC;
        if err_sel == 0 {
            if seg_idx == seg::SS {
                return Err(X86Fault::GeneralProtection(0));
            }
            self.segs[seg_idx] = SegmentReg::new_null(selector);
            return Ok(());
        }

        let (desc_lin, raw) = self.read_descriptor(bus, selector)?;
        let mut s = SegmentReg::from_descriptor(selector, raw, self.model.is_386());
        let rpl = (selector & 3) as u8;

        if seg_idx == seg::SS {
            if !s.is_writable() || rpl != self.cpl || s.dpl() != self.cpl {
                return Err(X86Fault::GeneralProtection(err_sel));
            }
            if !s.is_present() {
                return Err(X86Fault::StackFault(err_sel));
            }
        } else {
            if !s.is_readable() {
                return Err(X86Fault::GeneralProtection(err_sel));
            }
            if !s.is_conforming() && (self.cpl > s.dpl() || rpl > s.dpl()) {
                return Err(X86Fault::GeneralProtection(err_sel));
            }
            if !s.is_present() {
                return Err(X86Fault::SegmentNotPresent(err_sel));
            }
        }

        self.mark_descriptor_accessed(bus, desc_lin, raw)?;
        s.access |= 1;
        self.segs[seg_idx] = s;
        Ok(())
    }

    /// Load `SS` with an explicit target privilege level (used during ring transitions and task
    /// switches).
    ///
    /// - When `from_tss` is `true` (inner-ring stack load from TSS on Call Gate / Interrupt, or
    ///   hardware TSS task switch), a null or invalid `SS` raises `#TS(sel)`.
    /// - When `from_tss` is `false` (outer-ring `RETF` / `IRET` popping `SS` from the stack),
    ///   a null or invalid `SS` raises `#GP(sel)` (and not-present raises `#SS(sel)`).
    fn load_ss_for_cpl<B: X86Bus>(
        &mut self,
        bus: &mut B,
        selector: u16,
        target_cpl: u8,
        from_tss: bool,
    ) -> CpuResult<SegmentReg> {
        let err_sel = selector & 0xFFFC;
        let bad_fault = |code: u16| {
            if from_tss {
                X86Fault::InvalidTss(code)
            } else {
                X86Fault::GeneralProtection(code)
            }
        };
        if err_sel == 0 {
            return Err(bad_fault(0));
        }
        let (desc_lin, raw) = match self.read_descriptor(bus, selector) {
            Ok(v) => v,
            Err(X86Fault::GeneralProtection(code)) if from_tss => {
                return Err(X86Fault::InvalidTss(code));
            }
            Err(e) => return Err(e),
        };
        let mut s = SegmentReg::from_descriptor(selector, raw, self.model.is_386());
        let rpl = (selector & 3) as u8;
        if !s.is_writable() || rpl != target_cpl || s.dpl() != target_cpl {
            return Err(bad_fault(err_sel));
        }
        if !s.is_present() {
            return Err(X86Fault::StackFault(err_sel));
        }
        self.mark_descriptor_accessed(bus, desc_lin, raw)?;
        s.access |= 1;
        Ok(s)
    }

    /// Read inner-ring stack pointer `(SS, ESP)` for privilege level `ring` (`0..=2`) from active TSS.
    pub fn read_tss_stack<B: X86Bus>(&mut self, bus: &mut B, ring: u8) -> CpuResult<(u16, u32)> {
        if !self.tr.valid || ring > 2 {
            return Err(X86Fault::InvalidTss(0));
        }
        if self.tr.is_32bit_tss() {
            let off = 4u32 + u32::from(ring) * 8;
            if off + 7 > self.tr.limit {
                return Err(X86Fault::InvalidTss(self.tr.selector & 0xFFFC));
            }
            let esp = self.read_lin32(bus, self.tr.base.wrapping_add(off), false)?;
            let ss = self.read_lin16(bus, self.tr.base.wrapping_add(off + 4), false)?;
            Ok((ss, esp))
        } else {
            let off = 2u32 + u32::from(ring) * 4;
            if off + 3 > self.tr.limit {
                return Err(X86Fault::InvalidTss(self.tr.selector & 0xFFFC));
            }
            let sp = self.read_lin16(bus, self.tr.base.wrapping_add(off), false)?;
            let ss = self.read_lin16(bus, self.tr.base.wrapping_add(off + 2), false)?;
            Ok((ss, u32::from(sp)))
        }
    }

    /// Check I/O permission for `[port .. port + size)` under Protected Mode / V86 Mode.
    pub fn check_io_perm<B: X86Bus>(&mut self, bus: &mut B, port: u16, size: u16) -> CpuResult<()> {
        if !self.is_pm() {
            return Ok(());
        }
        if !self.is_v86() && self.cpl <= self.iopl() {
            return Ok(());
        }
        // In V86 mode or CPL > IOPL on 386, consult 32-bit TSS I/O permission bitmap!
        if self.model.is_386() && self.tr.valid && self.tr.is_32bit_tss() && self.tr.limit >= 103 {
            let iopb_off =
                u32::from(self.read_lin16(bus, self.tr.base.wrapping_add(102), false)?);
            for i in 0..size {
                let p = u32::from(port.wrapping_add(i));
                let byte_off = iopb_off + (p >> 3);
                if byte_off > self.tr.limit {
                    return Err(X86Fault::GeneralProtection(0));
                }
                let byte = self.read_lin8(bus, self.tr.base.wrapping_add(byte_off), false)?;
                if (byte & (1u8 << (p & 7))) != 0 {
                    return Err(X86Fault::GeneralProtection(0));
                }
            }
            return Ok(());
        }
        Err(X86Fault::GeneralProtection(0))
    }

    /// Null any data segment register whose DPL is more privileged than `new_cpl`.
    fn sanitize_data_segs_for_cpl(&mut self, new_cpl: u8) {
        for idx in [seg::ES, seg::DS, seg::FS, seg::GS] {
            let s = self.segs[idx];
            if s.valid && !s.is_conforming() && s.dpl() < new_cpl {
                self.segs[idx] = SegmentReg::new_null(0);
            }
        }
    }

    // ========================================================================
    // Far JMP / CALL / RET (Real, V86, and Protected Mode + Gates + Tasks)
    // ========================================================================

    pub fn far_jmp<B: X86Bus>(
        &mut self,
        bus: &mut B,
        selector: u16,
        offset: u32,
        op32: bool,
    ) -> CpuResult<()> {
        let off = if op32 { offset } else { offset & 0xFFFF };
        if !self.is_pm() || self.is_v86() {
            if self.is_v86() {
                self.segs[seg::CS] = SegmentReg::new_v86(selector);
            } else {
                self.segs[seg::CS] = SegmentReg::new_real_code(selector);
            }
            self.eip = off;
            return Ok(());
        }

        let err_sel = selector & 0xFFFC;
        if err_sel == 0 {
            return Err(X86Fault::GeneralProtection(0));
        }
        let (desc_lin, raw) = self.read_descriptor(bus, selector)?;
        let access = ((raw >> 40) & 0xFF) as u8;
        let rpl = (selector & 3) as u8;

        if (access & 0x10) != 0 {
            // Code segment direct jump.
            let mut cs = SegmentReg::from_descriptor(selector, raw, self.model.is_386());
            if !cs.is_code() {
                return Err(X86Fault::GeneralProtection(err_sel));
            }
            if cs.is_conforming() {
                if cs.dpl() > self.cpl {
                    return Err(X86Fault::GeneralProtection(err_sel));
                }
            } else if rpl > self.cpl || cs.dpl() != self.cpl {
                return Err(X86Fault::GeneralProtection(err_sel));
            }
            if !cs.is_present() {
                return Err(X86Fault::SegmentNotPresent(err_sel));
            }
            if off > cs.limit {
                return Err(X86Fault::GeneralProtection(0));
            }
            self.mark_descriptor_accessed(bus, desc_lin, raw)?;
            cs.access |= 1;
            cs.selector = (selector & !3) | u16::from(self.cpl);
            self.segs[seg::CS] = cs;
            self.eip = off;
            Ok(())
        } else {
            // System descriptor: Call Gate, Task Gate, or Available TSS.
            let ty = access & 0x0F;
            let dpl = (access >> 5) & 3;
            match ty {
                4 | 12 => {
                    // 16-bit / 32-bit Call Gate (JMP cannot change privilege level).
                    if dpl < self.cpl || dpl < rpl {
                        return Err(X86Fault::GeneralProtection(err_sel));
                    }
                    let gate = GateDesc::from_raw(raw, ty == 12);
                    if !gate.is_present() {
                        return Err(X86Fault::SegmentNotPresent(err_sel));
                    }
                    let target_sel = gate.selector;
                    let (tlin, traw) = self.read_descriptor(bus, target_sel)?;
                    let mut cs = SegmentReg::from_descriptor(target_sel, traw, self.model.is_386());
                    if !cs.is_code() {
                        return Err(X86Fault::GeneralProtection(target_sel & 0xFFFC));
                    }
                    if cs.is_conforming() {
                        if cs.dpl() > self.cpl {
                            return Err(X86Fault::GeneralProtection(target_sel & 0xFFFC));
                        }
                    } else if cs.dpl() != self.cpl {
                        return Err(X86Fault::GeneralProtection(target_sel & 0xFFFC));
                    }
                    if !cs.is_present() {
                        return Err(X86Fault::SegmentNotPresent(target_sel & 0xFFFC));
                    }
                    let target_off = if ty == 12 {
                        gate.offset
                    } else {
                        gate.offset & 0xFFFF
                    };
                    if target_off > cs.limit {
                        return Err(X86Fault::GeneralProtection(0));
                    }
                    self.mark_descriptor_accessed(bus, tlin, traw)?;
                    cs.access |= 1;
                    cs.selector = (target_sel & !3) | u16::from(self.cpl);
                    self.segs[seg::CS] = cs;
                    self.eip = target_off;
                    Ok(())
                }
                1 | 9 => {
                    // Available 16/32-bit TSS direct JMP.
                    if (selector & 4) != 0 || dpl < self.cpl || dpl < rpl {
                        return Err(X86Fault::GeneralProtection(err_sel));
                    }
                    if (access & 0x80) == 0 {
                        return Err(X86Fault::SegmentNotPresent(err_sel));
                    }
                    self.task_switch(bus, selector, TaskSwitchKind::Jmp, None)
                }
                5 => {
                    // Task Gate.
                    if dpl < self.cpl || dpl < rpl {
                        return Err(X86Fault::GeneralProtection(err_sel));
                    }
                    let gate = GateDesc::from_raw(raw, false);
                    if !gate.is_present() {
                        return Err(X86Fault::SegmentNotPresent(err_sel));
                    }
                    self.task_switch(bus, gate.selector, TaskSwitchKind::Jmp, None)
                }
                _ => Err(X86Fault::GeneralProtection(err_sel)),
            }
        }
    }

    pub fn far_call<B: X86Bus>(
        &mut self,
        bus: &mut B,
        selector: u16,
        offset: u32,
        op32: bool,
    ) -> CpuResult<()> {
        let off = if op32 { offset } else { offset & 0xFFFF };
        if !self.is_pm() || self.is_v86() {
            let old_cs = self.segs[seg::CS].selector;
            let old_eip = self.eip;
            if op32 {
                self.push32(bus, u32::from(old_cs))?;
                self.push32(bus, old_eip)?;
            } else {
                self.push16(bus, old_cs)?;
                self.push16(bus, old_eip as u16)?;
            }
            if self.is_v86() {
                self.segs[seg::CS] = SegmentReg::new_v86(selector);
            } else {
                self.segs[seg::CS] = SegmentReg::new_real_code(selector);
            }
            self.eip = off;
            return Ok(());
        }

        let err_sel = selector & 0xFFFC;
        if err_sel == 0 {
            return Err(X86Fault::GeneralProtection(0));
        }
        let (desc_lin, raw) = self.read_descriptor(bus, selector)?;
        let access = ((raw >> 40) & 0xFF) as u8;
        let rpl = (selector & 3) as u8;

        if (access & 0x10) != 0 {
            let mut cs = SegmentReg::from_descriptor(selector, raw, self.model.is_386());
            if !cs.is_code() {
                return Err(X86Fault::GeneralProtection(err_sel));
            }
            if cs.is_conforming() {
                if cs.dpl() > self.cpl {
                    return Err(X86Fault::GeneralProtection(err_sel));
                }
            } else if rpl > self.cpl || cs.dpl() != self.cpl {
                return Err(X86Fault::GeneralProtection(err_sel));
            }
            if !cs.is_present() {
                return Err(X86Fault::SegmentNotPresent(err_sel));
            }
            if off > cs.limit {
                return Err(X86Fault::GeneralProtection(0));
            }
            let old_cs = self.segs[seg::CS].selector;
            let old_eip = self.eip;
            if op32 {
                self.push32(bus, u32::from(old_cs))?;
                self.push32(bus, old_eip)?;
            } else {
                self.push16(bus, old_cs)?;
                self.push16(bus, old_eip as u16)?;
            }
            self.mark_descriptor_accessed(bus, desc_lin, raw)?;
            cs.access |= 1;
            cs.selector = (selector & !3) | u16::from(self.cpl);
            self.segs[seg::CS] = cs;
            self.eip = off;
            Ok(())
        } else {
            let ty = access & 0x0F;
            let dpl = (access >> 5) & 3;
            match ty {
                4 | 12 => {
                    // 16-bit / 32-bit Call Gate (supports inter-privilege stack switch & param copy!).
                    if dpl < self.cpl || dpl < rpl {
                        return Err(X86Fault::GeneralProtection(err_sel));
                    }
                    let gate = GateDesc::from_raw(raw, ty == 12);
                    if !gate.is_present() {
                        return Err(X86Fault::SegmentNotPresent(err_sel));
                    }
                    let target_sel = gate.selector;
                    let (tlin, traw) = self.read_descriptor(bus, target_sel)?;
                    let mut cs = SegmentReg::from_descriptor(target_sel, traw, self.model.is_386());
                    if !cs.is_code() || cs.dpl() > self.cpl {
                        return Err(X86Fault::GeneralProtection(target_sel & 0xFFFC));
                    }
                    if !cs.is_present() {
                        return Err(X86Fault::SegmentNotPresent(target_sel & 0xFFFC));
                    }
                    let is_gate32 = ty == 12;
                    let target_off = if is_gate32 {
                        gate.offset
                    } else {
                        gate.offset & 0xFFFF
                    };
                    if target_off > cs.limit {
                        return Err(X86Fault::GeneralProtection(0));
                    }
                    let old_cs = self.segs[seg::CS].selector;
                    let old_eip = self.eip;

                    if !cs.is_conforming() && cs.dpl() < self.cpl {
                        // Inter-privilege level call!
                        let new_cpl = cs.dpl();
                        let (new_ss_sel, new_esp) = self.read_tss_stack(bus, new_cpl)?;
                        let new_ss = self.load_ss_for_cpl(bus, new_ss_sel, new_cpl, true)?;

                        // Read parameters from caller stack BEFORE switching stacks.
                        let old_ss_sel = self.segs[seg::SS].selector;
                        let old_esp = self.sp_val();
                        let count = usize::from(gate.param_count & 0x1F);
                        let mut params = [0u32; 32];
                        for (i, slot) in params.iter_mut().enumerate().take(count) {
                            if is_gate32 {
                                *slot = self.read_mem32(
                                    bus,
                                    seg::SS,
                                    old_esp.wrapping_add((i as u32) * 4),
                                )?;
                            } else {
                                *slot = u32::from(self.read_mem16(
                                    bus,
                                    seg::SS,
                                    old_esp.wrapping_add((i as u32) * 2),
                                )?);
                            }
                        }

                        // Switch to inner-ring stack.
                        self.cpl = new_cpl;
                        self.segs[seg::SS] = new_ss;
                        self.set_sp_val(new_esp);

                        if is_gate32 {
                            self.push32(bus, u32::from(old_ss_sel))?;
                            self.push32(bus, old_esp)?;
                            for i in (0..count).rev() {
                                self.push32(bus, params[i])?;
                            }
                            self.push32(bus, u32::from(old_cs))?;
                            self.push32(bus, old_eip)?;
                        } else {
                            self.push16(bus, old_ss_sel)?;
                            self.push16(bus, old_esp as u16)?;
                            for i in (0..count).rev() {
                                self.push16(bus, params[i] as u16)?;
                            }
                            self.push16(bus, old_cs)?;
                            self.push16(bus, old_eip as u16)?;
                        }
                    } else if is_gate32 {
                        self.push32(bus, u32::from(old_cs))?;
                        self.push32(bus, old_eip)?;
                    } else {
                        self.push16(bus, old_cs)?;
                        self.push16(bus, old_eip as u16)?;
                    }

                    self.mark_descriptor_accessed(bus, tlin, traw)?;
                    cs.access |= 1;
                    cs.selector = (target_sel & !3) | u16::from(self.cpl);
                    self.segs[seg::CS] = cs;
                    self.eip = target_off;
                    Ok(())
                }
                1 | 9 => {
                    if (selector & 4) != 0 || dpl < self.cpl || dpl < rpl {
                        return Err(X86Fault::GeneralProtection(err_sel));
                    }
                    if (access & 0x80) == 0 {
                        return Err(X86Fault::SegmentNotPresent(err_sel));
                    }
                    self.task_switch(bus, selector, TaskSwitchKind::Call, None)
                }
                5 => {
                    if dpl < self.cpl || dpl < rpl {
                        return Err(X86Fault::GeneralProtection(err_sel));
                    }
                    let gate = GateDesc::from_raw(raw, false);
                    if !gate.is_present() {
                        return Err(X86Fault::SegmentNotPresent(err_sel));
                    }
                    self.task_switch(bus, gate.selector, TaskSwitchKind::Call, None)
                }
                _ => Err(X86Fault::GeneralProtection(err_sel)),
            }
        }
    }

    pub fn far_ret<B: X86Bus>(&mut self, bus: &mut B, imm16: u16, op32: bool) -> CpuResult<()> {
        let (new_eip, new_cs_sel) = if op32 {
            let eip = self.pop32(bus)?;
            let cs = self.pop32(bus)? as u16;
            (eip, cs)
        } else {
            let ip = u32::from(self.pop16(bus)?);
            let cs = self.pop16(bus)?;
            (ip, cs)
        };

        if !self.is_pm() || self.is_v86() {
            let sp = self.sp_val().wrapping_add(u32::from(imm16));
            self.set_sp_val(sp);
            if self.is_v86() {
                self.segs[seg::CS] = SegmentReg::new_v86(new_cs_sel);
            } else {
                self.segs[seg::CS] = SegmentReg::new_real_code(new_cs_sel);
            }
            self.eip = new_eip;
            return Ok(());
        }

        let err_sel = new_cs_sel & 0xFFFC;
        if err_sel == 0 {
            return Err(X86Fault::GeneralProtection(0));
        }
        let rpl = (new_cs_sel & 3) as u8;
        if rpl < self.cpl {
            return Err(X86Fault::GeneralProtection(err_sel));
        }
        let (desc_lin, raw) = self.read_descriptor(bus, new_cs_sel)?;
        let mut cs = SegmentReg::from_descriptor(new_cs_sel, raw, self.model.is_386());
        if !cs.is_code() {
            return Err(X86Fault::GeneralProtection(err_sel));
        }
        if cs.is_conforming() {
            if cs.dpl() > rpl {
                return Err(X86Fault::GeneralProtection(err_sel));
            }
        } else if cs.dpl() != rpl {
            return Err(X86Fault::GeneralProtection(err_sel));
        }
        if !cs.is_present() {
            return Err(X86Fault::SegmentNotPresent(err_sel));
        }
        if new_eip > cs.limit {
            return Err(X86Fault::GeneralProtection(0));
        }

        // Pop imm16 from current stack before potentially switching to outer stack.
        let sp = self.sp_val().wrapping_add(u32::from(imm16));
        self.set_sp_val(sp);

        if rpl > self.cpl {
            // Return to outer privilege level: pop outer ESP & SS.
            let (outer_esp, outer_ss_sel) = if op32 {
                let esp = self.pop32(bus)?;
                let ss = self.pop32(bus)? as u16;
                (esp, ss)
            } else {
                let sp16 = u32::from(self.pop16(bus)?);
                let ss = self.pop16(bus)?;
                (sp16, ss)
            };
            let outer_ss = self.load_ss_for_cpl(bus, outer_ss_sel, rpl, false)?;
            self.cpl = rpl;
            self.segs[seg::SS] = outer_ss;
            self.set_sp_val(outer_esp.wrapping_add(u32::from(imm16)));
            self.sanitize_data_segs_for_cpl(rpl);
        }

        self.mark_descriptor_accessed(bus, desc_lin, raw)?;
        cs.access |= 1;
        cs.selector = (new_cs_sel & !3) | u16::from(self.cpl);
        self.segs[seg::CS] = cs;
        self.eip = new_eip;
        Ok(())
    }

    // ========================================================================
    // Interrupt, Exception & IRET Delivery (Real, V86, PM 16/32-bit, Tasks)
    // ========================================================================

    /// Deliver a hardware interrupt, software `INT n`, or CPU exception vector.
    ///
    /// - `is_soft_int`: enforces IDT gate DPL (`CPL <= gate.DPL`) and V86 `IOPL == 3`.
    /// - `error_code`: `Some(code)` pushes error code onto handler stack in protected mode.
    pub fn deliver_interrupt<B: X86Bus>(
        &mut self,
        bus: &mut B,
        vector: u8,
        is_soft_int: bool,
        error_code: Option<u32>,
    ) -> CpuResult<()> {
        if !self.is_pm() {
            // Real-mode IVT vectoring (4 bytes per entry at IDTR.base + vector * 4).
            let ivt_off = u32::from(vector) * 4;
            if ivt_off + 3 > u32::from(self.idtr.limit) {
                return Err(X86Fault::GeneralProtection(0));
            }
            let new_ip = self.read_lin16(bus, self.idtr.base.wrapping_add(ivt_off), false)?;
            let new_cs = self.read_lin16(bus, self.idtr.base.wrapping_add(ivt_off + 2), false)?;
            let flags16 = self.normalize_eflags(self.eflags) as u16;
            let old_cs = self.segs[seg::CS].selector;
            let old_ip = self.eip as u16;

            self.push16(bus, flags16)?;
            self.push16(bus, old_cs)?;
            self.push16(bus, old_ip)?;

            self.eflags &= !(eflags::IF | eflags::TF);
            self.segs[seg::CS] = SegmentReg::new_real_code(new_cs);
            self.eip = u32::from(new_ip);
            self.halted = false;
            return Ok(());
        }

        // Note: V86 `INT imm8` (0xCD) IOPL < 3 trapping is enforced in `exec.rs` so
        // non-IOPL-sensitive software traps (`INT 3` 0xCC, `INTO` 0xCE) vector cleanly
        // through the protected-mode IDT (subject to gate DPL >= 3) per Intel 80386DX spec.

        // Protected-mode IDT lookup (8 bytes per gate).
        let idt_off = u32::from(vector) * 8;
        let err_vec = (u16::from(vector) << 3) | 2 | u16::from(!is_soft_int);
        if idt_off + 7 > u32::from(self.idtr.limit) {
            return Err(X86Fault::GeneralProtection(err_vec));
        }
        let raw = self.read_lin64(bus, self.idtr.base.wrapping_add(idt_off), false)?;
        let ty = ((raw >> 40) & 0x0F) as u8;
        let gate = GateDesc::from_raw(raw, ty == 14 || ty == 15);

        if is_soft_int && gate.dpl() < self.cpl {
            return Err(X86Fault::GeneralProtection((u16::from(vector) << 3) | 2));
        }
        if !gate.is_present() {
            return Err(X86Fault::SegmentNotPresent(err_vec));
        }

        match ty {
            5 => {
                // Task Gate in IDT!
                self.task_switch(bus, gate.selector, TaskSwitchKind::Int, error_code)?;
                self.halted = false;
                Ok(())
            }
            6 | 7 | 14 | 15 => {
                // 6 = 16-bit Int Gate, 7 = 16-bit Trap Gate, 14 = 32-bit Int Gate, 15 = 32-bit Trap Gate.
                let is_gate32 = ty == 14 || ty == 15;
                let clears_if = ty == 6 || ty == 14;
                let target_sel = gate.selector;
                let target_err = (target_sel & 0xFFFC) | u16::from(!is_soft_int);
                if (target_sel & 0xFFFC) == 0 {
                    return Err(X86Fault::GeneralProtection(u16::from(!is_soft_int)));
                }
                let (tlin, traw) = self.read_descriptor(bus, target_sel)?;
                let mut cs = SegmentReg::from_descriptor(target_sel, traw, self.model.is_386());
                if !cs.is_code() || cs.dpl() > self.cpl {
                    return Err(X86Fault::GeneralProtection(target_err));
                }
                if !cs.is_present() {
                    return Err(X86Fault::SegmentNotPresent(target_err));
                }
                let target_off = if is_gate32 {
                    gate.offset
                } else {
                    gate.offset & 0xFFFF
                };
                if target_off > cs.limit {
                    return Err(X86Fault::GeneralProtection(0));
                }

                let old_eflags = self.eflags;
                let old_cs = self.segs[seg::CS].selector;
                let old_eip = self.eip;
                let from_v86 = self.is_v86();

                if from_v86 {
                    // V86 mode can only transition to Ring 0!
                    if cs.dpl() != 0 {
                        return Err(X86Fault::GeneralProtection(target_sel & 0xFFFC));
                    }
                    let (ss0_sel, esp0) = self.read_tss_stack(bus, 0)?;
                    let ss0 = self.load_ss_for_cpl(bus, ss0_sel, 0, true)?;
                    let old_gs = self.segs[seg::GS].selector;
                    let old_fs = self.segs[seg::FS].selector;
                    let old_ds = self.segs[seg::DS].selector;
                    let old_es = self.segs[seg::ES].selector;
                    let old_ss = self.segs[seg::SS].selector;
                    let old_esp = self.sp_val();

                    self.cpl = 0;
                    self.eflags &= !eflags::VM;
                    self.segs[seg::SS] = ss0;
                    self.set_sp_val(esp0);
                    // Null data segments on V86 -> Ring 0 entry.
                    for idx in [seg::ES, seg::DS, seg::FS, seg::GS] {
                        self.segs[idx] = SegmentReg::new_null(0);
                    }

                    if is_gate32 {
                        self.push32(bus, u32::from(old_gs))?;
                        self.push32(bus, u32::from(old_fs))?;
                        self.push32(bus, u32::from(old_ds))?;
                        self.push32(bus, u32::from(old_es))?;
                        self.push32(bus, u32::from(old_ss))?;
                        self.push32(bus, old_esp)?;
                        self.push32(bus, old_eflags)?;
                        self.push32(bus, u32::from(old_cs))?;
                        self.push32(bus, old_eip)?;
                        if let Some(ec) = error_code {
                            self.push32(bus, ec)?;
                        }
                    } else {
                        self.push16(bus, old_gs)?;
                        self.push16(bus, old_fs)?;
                        self.push16(bus, old_ds)?;
                        self.push16(bus, old_es)?;
                        self.push16(bus, old_ss)?;
                        self.push16(bus, old_esp as u16)?;
                        self.push16(bus, old_eflags as u16)?;
                        self.push16(bus, old_cs)?;
                        self.push16(bus, old_eip as u16)?;
                        if let Some(ec) = error_code {
                            self.push16(bus, ec as u16)?;
                        }
                    }
                } else if !cs.is_conforming() && cs.dpl() < self.cpl {
                    // Protected-mode outer->inner ring transition!
                    let new_cpl = cs.dpl();
                    let (new_ss_sel, new_esp) = self.read_tss_stack(bus, new_cpl)?;
                    let new_ss = self.load_ss_for_cpl(bus, new_ss_sel, new_cpl, true)?;
                    let old_ss = self.segs[seg::SS].selector;
                    let old_esp = self.sp_val();

                    self.cpl = new_cpl;
                    self.segs[seg::SS] = new_ss;
                    self.set_sp_val(new_esp);

                    if is_gate32 {
                        self.push32(bus, u32::from(old_ss))?;
                        self.push32(bus, old_esp)?;
                        self.push32(bus, old_eflags)?;
                        self.push32(bus, u32::from(old_cs))?;
                        self.push32(bus, old_eip)?;
                        if let Some(ec) = error_code {
                            self.push32(bus, ec)?;
                        }
                    } else {
                        self.push16(bus, old_ss)?;
                        self.push16(bus, old_esp as u16)?;
                        self.push16(bus, old_eflags as u16)?;
                        self.push16(bus, old_cs)?;
                        self.push16(bus, old_eip as u16)?;
                        if let Some(ec) = error_code {
                            self.push16(bus, ec as u16)?;
                        }
                    }
                } else {
                    // Same privilege level interrupt/exception.
                    if is_gate32 {
                        self.push32(bus, old_eflags)?;
                        self.push32(bus, u32::from(old_cs))?;
                        self.push32(bus, old_eip)?;
                        if let Some(ec) = error_code {
                            self.push32(bus, ec)?;
                        }
                    } else {
                        self.push16(bus, old_eflags as u16)?;
                        self.push16(bus, old_cs)?;
                        self.push16(bus, old_eip as u16)?;
                        if let Some(ec) = error_code {
                            self.push16(bus, ec as u16)?;
                        }
                    }
                }

                self.mark_descriptor_accessed(bus, tlin, traw)?;
                cs.access |= 1;
                cs.selector = (target_sel & !3) | u16::from(self.cpl);
                self.segs[seg::CS] = cs;
                self.eip = target_off;
                self.eflags &= !(eflags::TF | eflags::NT | eflags::RF | eflags::VM);
                if clears_if {
                    self.eflags &= !eflags::IF;
                }
                self.halted = false;
                Ok(())
            }
            _ => Err(X86Fault::GeneralProtection(err_vec)),
        }
    }

    /// Top-level fault delivery handler with `#DF` double-fault escalation and
    /// 286/386 triple-fault soft-reset (`bus.on_soft_reset()`).
    pub fn handle_fault<B: X86Bus>(&mut self, bus: &mut B, fault: X86Fault) {
        if let X86Fault::PageFault { cr2, .. } = fault {
            self.cr2 = cr2;
        }
        let vec = fault.vector();
        let err = fault.error_code();
        self.exception_depth = self.exception_depth.saturating_add(1);
        let res = self.deliver_interrupt(bus, vec, false, err);
        if res.is_ok() {
            self.exception_depth = 0;
            return;
        }

        // Contributory exception during delivery -> Double Fault (#DF) or Triple Fault Shutdown!
        if self.exception_depth >= 2 || vec == exc::DF {
            self.exception_depth = 0;
            self.shutdown = true;
            self.halted = true;
            bus.on_soft_reset();
            return;
        }

        self.exception_depth = 2;
        if self
            .deliver_interrupt(bus, exc::DF, false, Some(0))
            .is_err()
        {
            self.shutdown = true;
            self.halted = true;
            bus.on_soft_reset();
        }
        self.exception_depth = 0;
    }

    /// Execute `IRET` / `IRETD`.
    pub fn exec_iret<B: X86Bus>(&mut self, bus: &mut B, op32: bool) -> CpuResult<()> {
        if !self.is_pm() {
            let (new_eip, new_cs, new_flags) = if op32 {
                let eip = self.pop32(bus)?;
                let cs = self.pop32(bus)? as u16;
                let fl = self.pop32(bus)?;
                (eip, cs, fl)
            } else {
                let ip = u32::from(self.pop16(bus)?);
                let cs = self.pop16(bus)?;
                let fl = (self.eflags & 0xFFFF_0000) | u32::from(self.pop16(bus)?);
                (ip, cs, fl)
            };
            self.segs[seg::CS] = SegmentReg::new_real_code(new_cs);
            self.eip = new_eip;
            self.eflags = self.normalize_eflags(new_flags & !eflags::VM);
            return Ok(());
        }

        if self.is_v86() {
            if self.iopl() < 3 {
                return Err(X86Fault::GeneralProtection(0));
            }
            let (new_eip, new_cs, new_flags) = if op32 {
                let eip = self.pop32(bus)?;
                let cs = self.pop32(bus)? as u16;
                let fl = self.pop32(bus)?;
                (eip, cs, fl)
            } else {
                let ip = u32::from(self.pop16(bus)?);
                let cs = self.pop16(bus)?;
                let fl = (self.eflags & 0xFFFF_0000) | u32::from(self.pop16(bus)?);
                (ip, cs, fl)
            };
            self.segs[seg::CS] = SegmentReg::new_v86(new_cs);
            self.eip = new_eip;
            // In V86 mode, VM and IOPL remain unchanged.
            let keep = eflags::VM | eflags::IOPL_MASK;
            self.eflags = self.normalize_eflags((new_flags & !keep) | (self.eflags & keep));
            return Ok(());
        }

        // Protected-mode nested task return (`EFLAGS.NT == 1`).
        if (self.eflags & eflags::NT) != 0 {
            if !self.tr.valid || self.tr.limit < 2 {
                return Err(X86Fault::InvalidTss(0));
            }
            let back_link = self.read_lin16(bus, self.tr.base, false)?;
            return self.task_switch(bus, back_link, TaskSwitchKind::Iret, None);
        }

        let (new_eip, new_cs_sel, new_eflags) = if op32 {
            let eip = self.pop32(bus)?;
            let cs = self.pop32(bus)? as u16;
            let fl = self.pop32(bus)?;
            (eip, cs, fl)
        } else {
            let ip = u32::from(self.pop16(bus)?);
            let cs = self.pop16(bus)?;
            let fl = (self.eflags & 0xFFFF_0000) | u32::from(self.pop16(bus)?);
            (ip, cs, fl)
        };

        // Return from Ring 0 into Virtual-8086 mode (`IRETD` with `VM == 1` & `CPL == 0`)!
        if op32 && self.cpl == 0 && (new_eflags & eflags::VM) != 0 {
            let new_esp = self.pop32(bus)?;
            let new_ss = self.pop32(bus)? as u16;
            let new_es = self.pop32(bus)? as u16;
            let new_ds = self.pop32(bus)? as u16;
            let new_fs = self.pop32(bus)? as u16;
            let new_gs = self.pop32(bus)? as u16;

            self.cpl = 3;
            self.eflags = self.normalize_eflags(new_eflags | eflags::VM);
            self.segs[seg::CS] = SegmentReg::new_v86(new_cs_sel);
            self.segs[seg::SS] = SegmentReg::new_v86(new_ss);
            self.segs[seg::ES] = SegmentReg::new_v86(new_es);
            self.segs[seg::DS] = SegmentReg::new_v86(new_ds);
            self.segs[seg::FS] = SegmentReg::new_v86(new_fs);
            self.segs[seg::GS] = SegmentReg::new_v86(new_gs);
            self.eip = new_eip & 0xFFFF;
            self.gpr[reg::ESP] = new_esp;
            return Ok(());
        }

        let err_sel = new_cs_sel & 0xFFFC;
        if err_sel == 0 {
            return Err(X86Fault::GeneralProtection(0));
        }
        let rpl = (new_cs_sel & 3) as u8;
        if rpl < self.cpl {
            return Err(X86Fault::GeneralProtection(err_sel));
        }
        let (desc_lin, raw) = self.read_descriptor(bus, new_cs_sel)?;
        let mut cs = SegmentReg::from_descriptor(new_cs_sel, raw, self.model.is_386());
        if !cs.is_code() {
            return Err(X86Fault::GeneralProtection(err_sel));
        }
        if cs.is_conforming() {
            if cs.dpl() > rpl {
                return Err(X86Fault::GeneralProtection(err_sel));
            }
        } else if cs.dpl() != rpl {
            return Err(X86Fault::GeneralProtection(err_sel));
        }
        if !cs.is_present() {
            return Err(X86Fault::SegmentNotPresent(err_sel));
        }
        if new_eip > cs.limit {
            return Err(X86Fault::GeneralProtection(0));
        }

        let old_cpl = self.cpl;
        let old_iopl = self.iopl();

        if rpl > old_cpl {
            let (outer_esp, outer_ss_sel) = if op32 {
                let esp = self.pop32(bus)?;
                let ss = self.pop32(bus)? as u16;
                (esp, ss)
            } else {
                let sp16 = u32::from(self.pop16(bus)?);
                let ss = self.pop16(bus)?;
                (sp16, ss)
            };
            let outer_ss = self.load_ss_for_cpl(bus, outer_ss_sel, rpl, false)?;
            self.cpl = rpl;
            self.segs[seg::SS] = outer_ss;
            self.set_sp_val(outer_esp);
            self.sanitize_data_segs_for_cpl(rpl);
        }

        // Update EFLAGS respecting CPL / IOPL privilege restrictions.
        let mut mask = !eflags::VM;
        if old_cpl != 0 {
            mask &= !eflags::IOPL_MASK;
        }
        if old_cpl > old_iopl {
            mask &= !eflags::IF;
        }
        self.eflags = self.normalize_eflags((self.eflags & !mask) | (new_eflags & mask));

        self.mark_descriptor_accessed(bus, desc_lin, raw)?;
        cs.access |= 1;
        cs.selector = (new_cs_sel & !3) | u16::from(self.cpl);
        self.segs[seg::CS] = cs;
        self.eip = new_eip;
        Ok(())
    }

    // ========================================================================
    // Hardware TSS Task Switch (16-bit 286 TSS & 32-bit 386 TSS)
    // ========================================================================

    pub fn task_switch<B: X86Bus>(
        &mut self,
        bus: &mut B,
        new_tss_sel: u16,
        kind: TaskSwitchKind,
        error_code: Option<u32>,
    ) -> CpuResult<()> {
        let err_sel = new_tss_sel & 0xFFFC;
        if err_sel == 0 || (new_tss_sel & 4) != 0 {
            return Err(X86Fault::InvalidTss(err_sel));
        }
        let (new_desc_lin, new_raw) = self.read_descriptor(bus, new_tss_sel)?;
        let new_seg = SegmentReg::from_descriptor(new_tss_sel, new_raw, self.model.is_386());
        let new_ty = new_seg.sys_type();
        let is_new_32 = new_ty == 9 || new_ty == 11;
        let is_new_16 = new_ty == 1 || new_ty == 3;
        if new_seg.is_code_or_data() || (!is_new_32 && !is_new_16) {
            return Err(X86Fault::InvalidTss(err_sel));
        }
        let expect_busy = kind == TaskSwitchKind::Iret;
        let is_busy = (new_ty & 2) != 0;
        if is_busy != expect_busy {
            return Err(X86Fault::GeneralProtection(err_sel));
        }
        if !new_seg.is_present() {
            return Err(X86Fault::SegmentNotPresent(err_sel));
        }
        let min_limit = if is_new_32 { 103 } else { 43 };
        if new_seg.limit < min_limit {
            return Err(X86Fault::InvalidTss(err_sel));
        }

        // Save outgoing task state into current TSS if TR is valid.
        let old_tr = self.tr;
        let mut save_eflags = self.eflags;
        if kind == TaskSwitchKind::Iret {
            save_eflags &= !eflags::NT;
        }
        if old_tr.valid {
            let ob = old_tr.base;
            if old_tr.is_32bit_tss() {
                self.write_lin32(bus, ob.wrapping_add(32), self.eip, false)?;
                self.write_lin32(bus, ob.wrapping_add(36), save_eflags, false)?;
                self.write_lin32(bus, ob.wrapping_add(40), self.gpr[reg::EAX], false)?;
                self.write_lin32(bus, ob.wrapping_add(44), self.gpr[reg::ECX], false)?;
                self.write_lin32(bus, ob.wrapping_add(48), self.gpr[reg::EDX], false)?;
                self.write_lin32(bus, ob.wrapping_add(52), self.gpr[reg::EBX], false)?;
                self.write_lin32(bus, ob.wrapping_add(56), self.gpr[reg::ESP], false)?;
                self.write_lin32(bus, ob.wrapping_add(60), self.gpr[reg::EBP], false)?;
                self.write_lin32(bus, ob.wrapping_add(64), self.gpr[reg::ESI], false)?;
                self.write_lin32(bus, ob.wrapping_add(68), self.gpr[reg::EDI], false)?;
                self.write_lin16(bus, ob.wrapping_add(72), self.segs[seg::ES].selector, false)?;
                self.write_lin16(bus, ob.wrapping_add(76), self.segs[seg::CS].selector, false)?;
                self.write_lin16(bus, ob.wrapping_add(80), self.segs[seg::SS].selector, false)?;
                self.write_lin16(bus, ob.wrapping_add(84), self.segs[seg::DS].selector, false)?;
                self.write_lin16(bus, ob.wrapping_add(88), self.segs[seg::FS].selector, false)?;
                self.write_lin16(bus, ob.wrapping_add(92), self.segs[seg::GS].selector, false)?;
            } else {
                self.write_lin16(bus, ob.wrapping_add(14), self.eip as u16, false)?;
                self.write_lin16(bus, ob.wrapping_add(16), save_eflags as u16, false)?;
                self.write_lin16(bus, ob.wrapping_add(18), self.reg16(reg::AX), false)?;
                self.write_lin16(bus, ob.wrapping_add(20), self.reg16(reg::CX), false)?;
                self.write_lin16(bus, ob.wrapping_add(22), self.reg16(reg::DX), false)?;
                self.write_lin16(bus, ob.wrapping_add(24), self.reg16(reg::BX), false)?;
                self.write_lin16(bus, ob.wrapping_add(26), self.reg16(reg::SP), false)?;
                self.write_lin16(bus, ob.wrapping_add(28), self.reg16(reg::BP), false)?;
                self.write_lin16(bus, ob.wrapping_add(30), self.reg16(reg::SI), false)?;
                self.write_lin16(bus, ob.wrapping_add(32), self.reg16(reg::DI), false)?;
                self.write_lin16(bus, ob.wrapping_add(34), self.segs[seg::ES].selector, false)?;
                self.write_lin16(bus, ob.wrapping_add(36), self.segs[seg::CS].selector, false)?;
                self.write_lin16(bus, ob.wrapping_add(38), self.segs[seg::SS].selector, false)?;
                self.write_lin16(bus, ob.wrapping_add(40), self.segs[seg::DS].selector, false)?;
            }

            // Clear old TSS busy bit on JMP or IRET.
            if matches!(kind, TaskSwitchKind::Jmp | TaskSwitchKind::Iret) {
                if let Ok((old_desc_lin, old_raw)) = self.read_descriptor(bus, old_tr.selector) {
                    let old_acc = ((old_raw >> 40) & 0xFF) as u8;
                    self.write_lin8(bus, old_desc_lin.wrapping_add(5), old_acc & !0x02, false)?;
                }
            }
        }

        // Mark incoming TSS descriptor as Busy (bit 1 of access type).
        let new_acc = new_seg.access | 0x02;
        self.write_lin8(bus, new_desc_lin.wrapping_add(5), new_acc, false)?;

        // Write back-link in new TSS on CALL/INT.
        let nb = new_seg.base;
        if matches!(kind, TaskSwitchKind::Call | TaskSwitchKind::Int) {
            self.write_lin16(bus, nb, old_tr.selector, false)?;
        }

        // Update TR and CR0.TS.
        self.tr = SystemSegReg {
            selector: new_tss_sel,
            base: nb,
            limit: new_seg.limit,
            access: new_acc,
            gran: new_seg.gran,
            valid: true,
        };
        self.cr0 |= cr0::TS;

        // Load incoming task registers.
        let (new_cr3, new_eip, mut new_eflags, es_s, cs_s, ss_s, ds_s, fs_s, gs_s, ldt_s) =
            if is_new_32 {
                let cr3 = self.read_lin32(bus, nb.wrapping_add(28), false)?;
                let eip = self.read_lin32(bus, nb.wrapping_add(32), false)?;
                let fl = self.read_lin32(bus, nb.wrapping_add(36), false)?;
                self.gpr[reg::EAX] = self.read_lin32(bus, nb.wrapping_add(40), false)?;
                self.gpr[reg::ECX] = self.read_lin32(bus, nb.wrapping_add(44), false)?;
                self.gpr[reg::EDX] = self.read_lin32(bus, nb.wrapping_add(48), false)?;
                self.gpr[reg::EBX] = self.read_lin32(bus, nb.wrapping_add(52), false)?;
                self.gpr[reg::ESP] = self.read_lin32(bus, nb.wrapping_add(56), false)?;
                self.gpr[reg::EBP] = self.read_lin32(bus, nb.wrapping_add(60), false)?;
                self.gpr[reg::ESI] = self.read_lin32(bus, nb.wrapping_add(64), false)?;
                self.gpr[reg::EDI] = self.read_lin32(bus, nb.wrapping_add(68), false)?;
                let es = self.read_lin16(bus, nb.wrapping_add(72), false)?;
                let cs = self.read_lin16(bus, nb.wrapping_add(76), false)?;
                let ss = self.read_lin16(bus, nb.wrapping_add(80), false)?;
                let ds = self.read_lin16(bus, nb.wrapping_add(84), false)?;
                let fs = self.read_lin16(bus, nb.wrapping_add(88), false)?;
                let gs = self.read_lin16(bus, nb.wrapping_add(92), false)?;
                let ldt = self.read_lin16(bus, nb.wrapping_add(96), false)?;
                (Some(cr3), eip, fl, es, cs, ss, ds, fs, gs, ldt)
            } else {
                let ip = u32::from(self.read_lin16(bus, nb.wrapping_add(14), false)?);
                let fl = u32::from(self.read_lin16(bus, nb.wrapping_add(16), false)?);
                let ax = self.read_lin16(bus, nb.wrapping_add(18), false)?;
                let cx = self.read_lin16(bus, nb.wrapping_add(20), false)?;
                let dx = self.read_lin16(bus, nb.wrapping_add(22), false)?;
                let bx = self.read_lin16(bus, nb.wrapping_add(24), false)?;
                let sp = self.read_lin16(bus, nb.wrapping_add(26), false)?;
                let bp = self.read_lin16(bus, nb.wrapping_add(28), false)?;
                let si = self.read_lin16(bus, nb.wrapping_add(30), false)?;
                let di = self.read_lin16(bus, nb.wrapping_add(32), false)?;
                self.set_reg16(reg::AX, ax);
                self.set_reg16(reg::CX, cx);
                self.set_reg16(reg::DX, dx);
                self.set_reg16(reg::BX, bx);
                self.set_reg16(reg::SP, sp);
                self.set_reg16(reg::BP, bp);
                self.set_reg16(reg::SI, si);
                self.set_reg16(reg::DI, di);
                let es = self.read_lin16(bus, nb.wrapping_add(34), false)?;
                let cs = self.read_lin16(bus, nb.wrapping_add(36), false)?;
                let ss = self.read_lin16(bus, nb.wrapping_add(38), false)?;
                let ds = self.read_lin16(bus, nb.wrapping_add(40), false)?;
                let ldt = self.read_lin16(bus, nb.wrapping_add(42), false)?;
                (None, ip, fl, es, cs, ss, ds, 0, 0, ldt)
            };

        if let Some(cr3) = new_cr3 {
            if self.model.is_386() {
                self.cr3 = cr3;
                self.tlb.flush_all();
            }
        }

        if matches!(kind, TaskSwitchKind::Call | TaskSwitchKind::Int) {
            new_eflags |= eflags::NT;
        }
        self.eflags = self.normalize_eflags(new_eflags);
        self.eip = new_eip;

        // Load new LDTR.
        self.load_ldtr(bus, ldt_s)?;

        // Load new CS, SS, DS, ES, FS, GS.
        if self.is_v86() {
            self.cpl = 3;
            self.segs[seg::CS] = SegmentReg::new_v86(cs_s);
            self.segs[seg::SS] = SegmentReg::new_v86(ss_s);
            self.segs[seg::ES] = SegmentReg::new_v86(es_s);
            self.segs[seg::DS] = SegmentReg::new_v86(ds_s);
            self.segs[seg::FS] = SegmentReg::new_v86(fs_s);
            self.segs[seg::GS] = SegmentReg::new_v86(gs_s);
        } else {
            let (cs_lin, cs_raw) = self
                .read_descriptor(bus, cs_s)
                .map_err(|_| X86Fault::InvalidTss(cs_s & 0xFFFC))?;
            let mut cs = SegmentReg::from_descriptor(cs_s, cs_raw, self.model.is_386());
            if !cs.is_code() || !cs.is_present() {
                return Err(X86Fault::InvalidTss(cs_s & 0xFFFC));
            }
            self.mark_descriptor_accessed(bus, cs_lin, cs_raw)?;
            cs.access |= 1;
            self.cpl = (cs_s & 3) as u8;
            self.segs[seg::CS] = cs;

            let ss = self.load_ss_for_cpl(bus, ss_s, self.cpl, true)?;
            self.segs[seg::SS] = ss;
            self.load_seg_reg(bus, seg::ES, es_s)?;
            self.load_seg_reg(bus, seg::DS, ds_s)?;
            if is_new_32 {
                self.load_seg_reg(bus, seg::FS, fs_s)?;
                self.load_seg_reg(bus, seg::GS, gs_s)?;
            }
        }

        if let Some(ec) = error_code {
            if is_new_32 {
                self.push32(bus, ec)?;
            } else {
                self.push16(bus, ec as u16)?;
            }
        }

        Ok(())
    }

    /// Load `LDTR` (`LLDT` / task switch).
    pub fn load_ldtr<B: X86Bus>(&mut self, bus: &mut B, selector: u16) -> CpuResult<()> {
        let err_sel = selector & 0xFFFC;
        if err_sel == 0 {
            self.ldtr = SystemSegReg::empty();
            return Ok(());
        }
        if (selector & 4) != 0 {
            return Err(X86Fault::GeneralProtection(err_sel));
        }
        let (_, raw) = self.read_descriptor(bus, selector)?;
        let s = SegmentReg::from_descriptor(selector, raw, self.model.is_386());
        if s.is_code_or_data() || s.sys_type() != 2 {
            return Err(X86Fault::GeneralProtection(err_sel));
        }
        if !s.is_present() {
            return Err(X86Fault::SegmentNotPresent(err_sel));
        }
        self.ldtr = SystemSegReg {
            selector,
            base: s.base,
            limit: s.limit,
            access: s.access,
            gran: s.gran,
            valid: true,
        };
        Ok(())
    }

    /// Load `TR` (`LTR`).
    pub fn load_tr<B: X86Bus>(&mut self, bus: &mut B, selector: u16) -> CpuResult<()> {
        let err_sel = selector & 0xFFFC;
        if err_sel == 0 || (selector & 4) != 0 {
            return Err(X86Fault::GeneralProtection(err_sel));
        }
        let (desc_lin, raw) = self.read_descriptor(bus, selector)?;
        let s = SegmentReg::from_descriptor(selector, raw, self.model.is_386());
        let ty = s.sys_type();
        if s.is_code_or_data() || (ty != 1 && ty != 9) {
            return Err(X86Fault::GeneralProtection(err_sel));
        }
        if !s.is_present() {
            return Err(X86Fault::SegmentNotPresent(err_sel));
        }
        let busy_acc = s.access | 0x02;
        self.write_lin8(bus, desc_lin.wrapping_add(5), busy_acc, false)?;
        self.tr = SystemSegReg {
            selector,
            base: s.base,
            limit: s.limit,
            access: busy_acc,
            gran: s.gran,
            valid: true,
        };
        Ok(())
    }

    /// Execute Intel 80286 `LOADALL` (`0F 05`): loads full architectural state and
    /// hidden segment descriptor caches directly from physical memory `0x000800..0x000865`.
    pub fn exec_loadall_286<B: X86Bus>(&mut self, bus: &mut B) -> CpuResult<()> {
        if self.is_pm() && self.cpl != 0 {
            return Err(X86Fault::GeneralProtection(0));
        }
        let r16 = |s: &Self, bus: &mut B, addr: u32| -> u16 { s.phys_read16(bus, addr) };
        let msw = r16(self, bus, 0x0806);
        let tr_sel = r16(self, bus, 0x0816);
        let fl = r16(self, bus, 0x0818);
        let ip = r16(self, bus, 0x081A);
        let ldt_sel = r16(self, bus, 0x081C);
        let ds_sel = r16(self, bus, 0x081E);
        let ss_sel = r16(self, bus, 0x0820);
        let cs_sel = r16(self, bus, 0x0822);
        let es_sel = r16(self, bus, 0x0824);
        let di = r16(self, bus, 0x0826);
        let si = r16(self, bus, 0x0828);
        let bp = r16(self, bus, 0x082A);
        let sp = r16(self, bus, 0x082C);
        let bx = r16(self, bus, 0x082E);
        let dx = r16(self, bus, 0x0830);
        let cx = r16(self, bus, 0x0832);
        let ax = r16(self, bus, 0x0834);

        let read_cache6 = |s: &Self, bus: &mut B, addr: u32| -> (u32, u8, u16) {
            let b0 = u32::from(s.phys_read8(bus, addr));
            let b1 = u32::from(s.phys_read8(bus, addr + 1));
            let b2 = u32::from(s.phys_read8(bus, addr + 2));
            let access = s.phys_read8(bus, addr + 3);
            let limit = s.phys_read16(bus, addr + 4);
            (b0 | (b1 << 8) | (b2 << 16), access, limit)
        };

        let (es_base, es_acc, es_lim) = read_cache6(self, bus, 0x0836);
        let (cs_base, cs_acc, cs_lim) = read_cache6(self, bus, 0x083C);
        let (ss_base, ss_acc, ss_lim) = read_cache6(self, bus, 0x0842);
        let (ds_base, ds_acc, ds_lim) = read_cache6(self, bus, 0x0848);
        let (gdt_base, _, gdt_lim) = read_cache6(self, bus, 0x084E);
        let (ldt_base, ldt_acc, ldt_lim) = read_cache6(self, bus, 0x0854);
        let (idt_base, _, idt_lim) = read_cache6(self, bus, 0x085A);
        let (tr_base, tr_acc, tr_lim) = read_cache6(self, bus, 0x0860);

        self.cr0 = (self.cr0 & 0xFFFF_0000) | u32::from(msw);
        self.eflags = self.normalize_eflags(u32::from(fl));
        self.eip = u32::from(ip);
        self.set_reg16(reg::AX, ax);
        self.set_reg16(reg::CX, cx);
        self.set_reg16(reg::DX, dx);
        self.set_reg16(reg::BX, bx);
        self.set_reg16(reg::SP, sp);
        self.set_reg16(reg::BP, bp);
        self.set_reg16(reg::SI, si);
        self.set_reg16(reg::DI, di);

        self.segs[seg::ES] = SegmentReg {
            selector: es_sel,
            base: es_base,
            limit: u32::from(es_lim),
            access: es_acc,
            gran: 0,
            valid: true,
        };
        self.segs[seg::CS] = SegmentReg {
            selector: cs_sel,
            base: cs_base,
            limit: u32::from(cs_lim),
            access: cs_acc,
            gran: 0,
            valid: true,
        };
        self.segs[seg::SS] = SegmentReg {
            selector: ss_sel,
            base: ss_base,
            limit: u32::from(ss_lim),
            access: ss_acc,
            gran: 0,
            valid: true,
        };
        self.segs[seg::DS] = SegmentReg {
            selector: ds_sel,
            base: ds_base,
            limit: u32::from(ds_lim),
            access: ds_acc,
            gran: 0,
            valid: true,
        };
        self.cpl = if self.is_pm() { (ss_acc >> 5) & 3 } else { 0 };

        self.gdtr = DescriptorTableReg::new(gdt_base, gdt_lim);
        self.idtr = DescriptorTableReg::new(idt_base, idt_lim);
        self.ldtr = SystemSegReg {
            selector: ldt_sel,
            base: ldt_base,
            limit: u32::from(ldt_lim),
            access: ldt_acc,
            gran: 0,
            valid: (ldt_acc & 0x80) != 0,
        };
        self.tr = SystemSegReg {
            selector: tr_sel,
            base: tr_base,
            limit: u32::from(tr_lim),
            access: tr_acc,
            gran: 0,
            valid: (tr_acc & 0x80) != 0,
        };
        Ok(())
    }
}
