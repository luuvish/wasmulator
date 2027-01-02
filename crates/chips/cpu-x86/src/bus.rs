// SPDX-License-Identifier: MIT
//! Static-dispatch physical memory, I/O port, interrupt, and BIOS hook interface
//! for [`crate::CpuX86`].
//!
//! Implementing [`X86Bus`] directly on a concrete platform bus (PC-9801/PC-9821,
//! IBM PC/AT, FM Towns, WonderSwan V30MZ) eliminates dynamic dispatch (`dyn`)
//! and allows Fastmem arrays, chipset MMIO, i8259A PICs, and clean-room HLE
//! BIOS hooks to inline directly into CPU execution loops.

use crate::state::X86State;

/// Static-dispatch x86 physical bus, port I/O, interrupt, and HLE BIOS trait.
pub trait X86Bus {
    /// Read an 8-bit byte from physical address `phys_addr` (already A20/bus-width masked).
    fn read8(&mut self, phys_addr: u32) -> u8;

    /// Read a little-endian 16-bit word from physical address `phys_addr`.
    #[inline]
    fn read16(&mut self, phys_addr: u32) -> u16 {
        let lo = self.read8(phys_addr);
        let hi = self.read8(phys_addr.wrapping_add(1));
        u16::from_le_bytes([lo, hi])
    }

    /// Read a little-endian 32-bit doubleword from physical address `phys_addr`.
    #[inline]
    fn read32(&mut self, phys_addr: u32) -> u32 {
        let lo = self.read16(phys_addr);
        let hi = self.read16(phys_addr.wrapping_add(2));
        u32::from(lo) | (u32::from(hi) << 16)
    }

    /// Write an 8-bit byte to physical address `phys_addr` (already A20/bus-width masked).
    fn write8(&mut self, phys_addr: u32, val: u8);

    /// Write a little-endian 16-bit word to physical address `phys_addr`.
    #[inline]
    fn write16(&mut self, phys_addr: u32, val: u16) {
        let [lo, hi] = val.to_le_bytes();
        self.write8(phys_addr, lo);
        self.write8(phys_addr.wrapping_add(1), hi);
    }

    /// Write a little-endian 32-bit doubleword to physical address `phys_addr`.
    #[inline]
    fn write32(&mut self, phys_addr: u32, val: u32) {
        self.write16(phys_addr, val as u16);
        self.write16(phys_addr.wrapping_add(2), (val >> 16) as u16);
    }

    /// Side-effect-free 8-bit physical read for disassemblers, debuggers, and
    /// Stage 1 basic-block decoding.
    #[inline]
    fn peek8(&self, _phys_addr: u32) -> u8 {
        0xFF
    }

    /// Read an 8-bit value from I/O port `port`.
    #[inline]
    fn io_read8(&mut self, _port: u16) -> u8 {
        0xFF
    }

    /// Read a 16-bit little-endian value from I/O port `port`.
    #[inline]
    fn io_read16(&mut self, port: u16) -> u16 {
        let lo = self.io_read8(port);
        let hi = self.io_read8(port.wrapping_add(1));
        u16::from_le_bytes([lo, hi])
    }

    /// Read a 32-bit little-endian value from I/O port `port`.
    #[inline]
    fn io_read32(&mut self, port: u16) -> u32 {
        let lo = self.io_read16(port);
        let hi = self.io_read16(port.wrapping_add(2));
        u32::from(lo) | (u32::from(hi) << 16)
    }

    /// Write an 8-bit value to I/O port `port`.
    #[inline]
    fn io_write8(&mut self, _port: u16, _val: u8) {}

    /// Write a 16-bit little-endian value to I/O port `port`.
    #[inline]
    fn io_write16(&mut self, port: u16, val: u16) {
        let [lo, hi] = val.to_le_bytes();
        self.io_write8(port, lo);
        self.io_write8(port.wrapping_add(1), hi);
    }

    /// Write a 32-bit little-endian value to I/O port `port`.
    #[inline]
    fn io_write32(&mut self, port: u16, val: u32) {
        self.io_write16(port, val as u16);
        self.io_write16(port.wrapping_add(2), (val >> 16) as u16);
    }

    /// Acknowledge a pending maskable hardware interrupt (INTA cycle), returning
    /// the 8-bit interrupt vector from the i8259A PIC if an unmasked IRQ is active.
    ///
    /// Called only when `EFLAGS.IF == 1` and interrupts are not inhibited by an
    /// immediately preceding `STI` or `MOV SS`/`POP SS` shadow.
    #[inline]
    fn irq_ack(&mut self) -> Option<u8> {
        None
    }

    /// Poll/acknowledge a pending Non-Maskable Interrupt (NMI, vector 2).
    #[inline]
    fn nmi_pending(&mut self) -> bool {
        false
    }

    /// Returns whether the system A20 address line gate is enabled (`true` = A20 open,
    /// `false` = bit 20 forced low on 80286/80386). Ignored on 8086/8088/NEC V30
    /// which always wrap at 20-bit addresses (`0x000F_FFFF`).
    #[inline]
    fn a20_enabled(&self) -> bool {
        true
    }

    /// Called when the CPU executes `HLT` and enters the halted state.
    #[inline]
    fn on_hlt(&mut self) {}

    /// Called on 80286/80386 triple-fault shutdown cycle (used by PC-98 and IBM PC/AT
    /// firmware to reset from 286 protected mode back to real mode).
    #[inline]
    fn on_soft_reset(&mut self) {}

    /// Clean-room HLE BIOS interrupt hook invoked on real-mode or V86 `INT n`
    /// instructions before pushing the architectural IVT stack frame.
    ///
    /// Returning `true` indicates the bus handled the BIOS call completely
    /// (the CPU will not push an interrupt frame or vector through the IVT).
    /// Returning `false` falls through to normal architectural interrupt dispatch.
    #[inline]
    fn on_bios_int(&mut self, _vector: u8, _cpu: &mut X86State) -> bool {
        false
    }

    /// Clean-room HLE BIOS ROM trap hook invoked when executing the sentinel
    /// trap encoding (`0xC4 0xC4`, illegal register-operand `LES`) in real mode
    /// or V86 mode (e.g., at a dedicated `0xF800:xxxx` HLE BIOS ROM vector stub
    /// reached via `INT n` or DOS/OS `CALL FAR`/`JMP FAR` IVT chaining).
    ///
    /// Returning `true` indicates the bus handled the HLE ROM trap cleanly;
    /// returning `false` raises the architectural `#UD` (`InvalidOpcode`) fault.
    #[inline]
    fn on_bios_trap(&mut self, _cs: u16, _ip: u32, _cpu: &mut X86State) -> bool {
        false
    }

    /// Clean-room HLE protected-mode software interrupt hook invoked on protected-mode
    /// (non-V86) `INT imm8` instructions before architectural IDT dispatch (e.g., for
    /// MS-DOS DPMI `INT 31h`, 32-bit DOS-extender `INT 21h`, or FM Towns 32-bit Towns OS
    /// / Towns BIOS services).
    ///
    /// Returning `true` indicates the bus handled the call completely; returning `false`
    /// (default) falls through to normal protected-mode IDT vectoring.
    #[inline]
    fn on_pm_int(&mut self, _vector: u8, _cpu: &mut X86State) -> bool {
        false
    }

    /// Clean-room HLE protected-mode sentinel trap hook invoked when executing `0xC4 0xC4`
    /// (illegal register-operand `LES`) in protected mode (non-V86), before raising `#UD`.
    ///
    /// Enables protected-mode HLE stubs (e.g., DPMI raw mode-switch/callback stubs, VBE 2.0
    /// protected-mode banking entry points, or FM Towns `$FFFC0000+` ROM traps) without
    /// conflicting with real-mode `on_bios_trap` handlers.
    #[inline]
    fn on_pm_trap(&mut self, _cs: u16, _eip: u32, _cpu: &mut X86State) -> bool {
        false
    }

    /// Optional hint allowing the bus to request early exit from [`crate::BlockExecutor::execute_block`].
    #[inline]
    fn should_yield(&self) -> bool {
        false
    }

    /// Optional notification of idle cycles skipped during `HLT` or tight self-spin loops.
    #[inline]
    fn idle_cycles(&mut self, _cycles: u32) {}
}
