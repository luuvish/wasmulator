// SPDX-License-Identifier: MIT
//! Clean-room Hudson HuC6280 (PC Engine / TurboGrafx-16 / SuperGrafx) CPU core.
//!
//! Designed for zero dynamic dispatch and zero heap allocation in hot loops:
//! callers implement [`BusHuC6280`] on their concrete system bus and invoke
//! [`CpuHuC6280::step`] so the execution loop monomorphizes completely at compile time.
//!
//! # Architecture Highlights
//! - `#![no_std]` (`alloc`, `std`, and `serde` feature flags) and `#![forbid(unsafe_code)]`.
//! - Full WDC 65C02 instruction superset plus all Hudson HuC6280 extensions at
//!   `7.15909 MHz` (`CSH`, 3 master clocks/CPU cycle) and `1.78977 MHz` (`CSL`,
//!   12 master clocks/CPU cycle).
//! - 8x8-bit MMU bank registers (`MPR0`–`MPR7` via `TAM`/`TMA`) mapping 16-bit logical
//!   addresses to the 21-bit physical bus `(mpr[addr >> 13] << 13) | (addr & 0x1FFF)`,
//!   with zero-page (`$2000..=$20FF`) and stack (`$2100..=$21FF`) routed through `MPR1`,
//!   exact `TAM #$00` / `TMA #$00` latch behavior, `on_mpr_changed` fastmem notifications,
//!   and per-slot dirty-page write-watch bits.
//! - All 5 hardware block transfer instructions (`TII`, `TDD`, `TIN`, `TIA`, `TAI`) with
//!   exact `17 + 6 * len` cycle timing (`len == 0` transfers 65,536 bytes) and hardware
//!   stack preservation of `Y`, `A`, `X`.
//! - Direct VDC I/O instructions (`ST0`/`ST1`/`ST2`), `TST`, `SET` (`T`-flag ALU mode for
//!   `ORA`/`AND`/`EOR`/`ADC`), `RMB0..7`, `SMB0..7`, `BBR0..7`, `BBS0..7`, `CLA`/`CLX`/`CLY`,
//!   `SXY`/`SAX`/`SAY`, `BSR`, `BRA`, `PHX`/`PHY`/`PLX`/`PLY`, `STZ`, `TRB`/`TSB`,
//!   `JMP (abs,X)`, and exact CMOS BCD `ADC`/`SBC` (`+1` cycle in decimal mode).
//! - Internal 7-bit countdown timer (`$0C00`/`$0C01`, 1024-cycle 7.15909 MHz prescaler)
//!   and internal interrupt controller (`$1402`/`$1403`) decoded at physical bank `$FF`
//!   with exact `NMI > TIQ > IRQ1 > IRQ2` vector priority.
//! - Side-effect-free disassembler and deterministic fixed-size SaveState serialization.

#![no_std]
#![forbid(unsafe_code)]

#[cfg(feature = "alloc")]
extern crate alloc;

#[cfg(feature = "std")]
extern crate std;

mod alu;
pub mod disasm;
mod exec;
pub mod opcodes;

pub use disasm::{disassemble_at, disassemble_bytes, DisassembledInstruction, MAX_INSTRUCTION_LEN};
pub use opcodes::{AddressingMode, OpcodeInfo, OPCODE_TABLE};

/// Master NTSC crystal frequency (`21.477272 MHz`).
pub const MASTER_CLOCK_HZ: u32 = 21_477_272;

/// HuC6280 high-speed (`CSH`) CPU clock frequency (`21.477272 MHz / 3 ≈ 7.15909 MHz`).
pub const HIGH_SPEED_CLOCK_HZ: u32 = 7_159_091;

/// HuC6280 low-speed (`CSL`) CPU clock frequency (`21.477272 MHz / 12 ≈ 1.78977 MHz`).
pub const LOW_SPEED_CLOCK_HZ: u32 = 1_789_773;

/// Master clocks per CPU cycle in high-speed (`CSH`) mode.
pub const HIGH_SPEED_MASTER_DIVIDER: u8 = 3;

/// Master clocks per CPU cycle in low-speed (`CSL`) mode.
pub const LOW_SPEED_MASTER_DIVIDER: u8 = 12;

/// Internal timer prescaler period in 7.15909 MHz high-speed cycles (`1024`).
pub const TIMER_PRESCALER_PERIOD: u16 = 1024;

/// Physical bank number (`0xFF`) hosting PCE hardware I/O and internal HuC6280 registers.
pub const HARDWARE_BANK: u8 = 0xFF;

/// Base 21-bit physical address of hardware I/O bank `$FF` (`0x1FE000`).
pub const HARDWARE_BANK_PHYS_BASE: u32 = (HARDWARE_BANK as u32) << 13;

/// Deterministic fixed-size serialized state length in bytes for [`CpuHuC6280::to_bytes`].
pub const CPU_HUC6280_STATE_BYTES: usize = 48;

/// HuC6280 processor status (`P`) flag bit masks (`NVTBDIZC`).
///
/// Unlike MOS 6502 / WDC 65C02 where bit 5 is an always-1 unused bit, HuC6280
/// uses bit 5 as the [`flags::T`] (Memory Operation / Transfer) flag set by `SET` (`$F4`).
pub mod flags {
    /// Carry flag (bit 0).
    pub const C: u8 = 0x01;
    /// Zero flag (bit 1).
    pub const Z: u8 = 0x02;
    /// Interrupt Disable flag (bit 2).
    pub const I: u8 = 0x04;
    /// Decimal Mode flag (bit 3; enables CMOS BCD arithmetic and `+1` cycle in `ADC`/`SBC`).
    pub const D: u8 = 0x08;
    /// Break flag (bit 4; pushed as `1` by `PHP`/`BRK`, pushed as `0` by hardware interrupts).
    pub const B: u8 = 0x10;
    /// Memory Operation / Transfer flag (bit 5; set by `SET`, cleared after the next instruction).
    pub const T: u8 = 0x20;
    /// Overflow flag (bit 6).
    pub const V: u8 = 0x40;
    /// Negative flag (bit 7).
    pub const N: u8 = 0x80;
}

/// Hardware interrupt and reset vector addresses (logical `$FFF6..=$FFFF`, mapped via `MPR7`).
pub mod vectors {
    /// External IRQ2 / CD-ROM² / software `BRK` vector (`$FFF6..=$FFF7`).
    pub const IRQ2: u16 = 0xFFF6;
    /// VDC / SuperGrafx VPC IRQ1 vector (`$FFF8..=$FFF9`).
    pub const IRQ1: u16 = 0xFFF8;
    /// Internal Timer Interrupt (`TIQ`) vector (`$FFFA..=$FFFB`).
    pub const TIQ: u16 = 0xFFFA;
    /// Non-Maskable Interrupt (`NMI`) vector (`$FFFC..=$FFFD`).
    pub const NMI: u16 = 0xFFFC;
    /// Hardware Reset (`RESET`) vector (`$FFFE..=$FFFF`).
    pub const RESET: u16 = 0xFFFE;
}

/// Internal interrupt controller (`$1402` disable mask & `$1403` pending status) bit masks.
pub mod irq {
    /// External IRQ2 bit mask (bit 0, vector `$FFF6`).
    pub const IRQ2: u8 = 0x01;
    /// VDC IRQ1 bit mask (bit 1, vector `$FFF8`).
    pub const IRQ1: u8 = 0x02;
    /// Internal Timer Interrupt (`TIQ`) bit mask (bit 2, vector `$FFFA`).
    pub const TIQ: u8 = 0x04;
    /// Mask covering all 3 HuC6280 maskable interrupt sources (`0x07`).
    pub const ALL: u8 = 0x07;
}

/// Direct VDC hardware I/O port offsets written by `ST0`, `ST1`, and `ST2`.
pub mod vdc_ports {
    /// `ST0 #imm` (`$03`): VDC Register Select / Address Register (`$0000`).
    pub const REG_SELECT: u16 = 0x0000;
    /// `ST1 #imm` (`$13`): VDC Data Register Low Byte (`$0002`).
    pub const DATA_LO: u16 = 0x0002;
    /// `ST2 #imm` (`$23`): VDC Data Register High Byte (`$0003`).
    pub const DATA_HI: u16 = 0x0003;
}

/// Static-dispatch 21-bit physical bus interface for the Hudson HuC6280 CPU.
///
/// Implementing this trait directly on a concrete system bus eliminates virtual calls
/// and allows the compiler to inline fastmem / MMIO dispatch directly into
/// [`CpuHuC6280::step`].
///
/// Note that the HuC6280's internal timer (`$0C00..=$0FFF` in physical bank `$FF`) and
/// internal interrupt controller (`$1400..=$17FF` in physical bank `$FF`) are decoded
/// directly inside [`CpuHuC6280`] and do not need to be re-implemented by external buses.
pub trait BusHuC6280 {
    /// Read one byte from the 21-bit physical address space (`0x00_0000..=0x1F_FFFF`).
    fn read(&mut self, phys_addr: u32) -> u8;

    /// Write one byte to the 21-bit physical address space (`0x00_0000..=0x1F_FFFF`).
    fn write(&mut self, phys_addr: u32, val: u8);

    /// Side-effect-free read from the 21-bit physical address space for disassemblers
    /// and debuggers.
    fn peek(&self, phys_addr: u32) -> u8;

    /// Direct VDC I/O port write issued by `ST0` (`$0000`), `ST1` (`$0002`), and `ST2` (`$0003`).
    ///
    /// Executes directly against the VDC chip-select regardless of `MPR0`–`MPR7`.
    /// Defaults to writing physical hardware bank `$FF` (`0x1FE000 | port`).
    /// SuperGrafx system buses may override this to route through the HuC6202 VPC `ST` selector.
    #[inline]
    fn write_vdc(&mut self, port: u16, val: u8) {
        self.write(HARDWARE_BANK_PHYS_BASE | u32::from(port), val);
    }

    /// Optional pull-style external `IRQ1` (VDC) level input (`true` = asserted).
    ///
    /// Combined via logical OR with [`CpuHuC6280::set_irq1_line`].
    #[inline]
    fn irq1_line(&self) -> bool {
        false
    }

    /// Optional pull-style external `IRQ2` (CD-ROM² / expansion) level input (`true` = asserted).
    ///
    /// Combined via logical OR with [`CpuHuC6280::set_irq2_line`].
    #[inline]
    fn irq2_line(&self) -> bool {
        false
    }

    /// Notification emitted whenever an 8 KiB MMU slot (`0..=7`) is updated by `TAM`,
    /// `reset`, or [`CpuHuC6280::set_mpr`], enabling zero-cost Fastmem page table updates.
    #[inline]
    fn on_mpr_changed(&mut self, _slot: u8, _bank: u8) {}

    /// Notification emitted when `CSH`/`CSL` or `reset` changes the CPU clock speed mode.
    #[inline]
    fn on_speed_changed(&mut self, _high_speed: bool) {}

    /// Optional callback invoked as CPU and master cycles elapse (including per-byte chunks
    /// during long block transfers). Compiles to nothing when not overridden.
    #[inline]
    fn on_cycles(&mut self, _cpu_cycles: u32, _master_cycles: u32) {}
}

/// Internal HuC6280 7-bit countdown timer (`$0C00` counter/reload, `$0C01` control).
///
/// Clocked by the undivided `7.15909 MHz` high-speed clock through a 1024-cycle prescaler
/// (giving a base tick rate of `~6.991 kHz` regardless of `CSH`/`CSL` CPU speed mode).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct HuC6280Timer {
    /// 7-bit reload latch written via `$0C00` (`0..=127`).
    pub reload: u8,
    /// 7-bit active countdown counter read via `$0C00` (`0..=127`).
    pub counter: u8,
    /// Whether the timer is currently running (`$0C01` bit 0).
    pub enabled: bool,
    /// Remaining 7.15909 MHz cycles until the next counter decrement (`1..=1024`).
    pub prescaler: u16,
}

impl Default for HuC6280Timer {
    fn default() -> Self {
        Self::new()
    }
}

impl HuC6280Timer {
    /// Create a stopped timer in reset state (`reload = 0`, `counter = 0`, `prescaler = 1024`).
    pub const fn new() -> Self {
        Self {
            reload: 0,
            counter: 0,
            enabled: false,
            prescaler: TIMER_PRESCALER_PERIOD,
        }
    }

    /// Reset the timer to hardware reset state (stopped, counters cleared).
    pub fn reset(&mut self) {
        self.reload = 0;
        self.counter = 0;
        self.enabled = false;
        self.prescaler = TIMER_PRESCALER_PERIOD;
    }

    /// Write the 7-bit reload latch (`$0C00`). Does not alter the live counter immediately.
    #[inline]
    pub fn write_reload(&mut self, val: u8) {
        self.reload = val & 0x7F;
    }

    /// Write the timer enable control register (`$0C01`).
    ///
    /// A `0 -> 1` transition on bit 0 reloads `counter = reload` and resets `prescaler = 1024`.
    /// Writing `1` while already enabled does not reload the counter or prescaler.
    #[inline]
    pub fn write_control(&mut self, val: u8) {
        let enable = (val & 0x01) != 0;
        if enable && !self.enabled {
            self.counter = self.reload;
            self.prescaler = TIMER_PRESCALER_PERIOD;
        }
        self.enabled = enable;
    }

    /// Advance the timer by `high_speed_cycles` (7.15909 MHz clock cycles).
    ///
    /// Returns `true` if the counter underflowed from `0` (reloading `reload`) at least once,
    /// signaling that `TIQ` should be asserted.
    #[inline]
    pub fn tick(&mut self, mut high_speed_cycles: u32) -> bool {
        if !self.enabled || high_speed_cycles == 0 {
            return false;
        }
        let mut fired = false;
        while high_speed_cycles >= u32::from(self.prescaler) {
            high_speed_cycles -= u32::from(self.prescaler);
            self.prescaler = TIMER_PRESCALER_PERIOD;
            if self.counter == 0 {
                self.counter = self.reload;
                fired = true;
            } else {
                self.counter -= 1;
            }
        }
        self.prescaler -= high_speed_cycles as u16;
        fired
    }
}

/// Snapshot of HuC6280 CPU state captured immediately before an instruction executes.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CpuHuC6280Trace {
    /// Program counter before execution.
    pub pc: u16,
    /// Primary opcode byte.
    pub opcode: u8,
    /// Raw encoded instruction bytes (indices `len..7` are 0).
    pub bytes: [u8; MAX_INSTRUCTION_LEN],
    /// Encoded instruction length in bytes (`1..=7`).
    pub len: u8,
    /// Accumulator before execution.
    pub a: u8,
    /// Index register X before execution.
    pub x: u8,
    /// Index register Y before execution.
    pub y: u8,
    /// Stack pointer before execution (`$2100 | sp` via `MPR1`).
    pub sp: u8,
    /// Processor status register (`NVTBDIZC`) before execution.
    pub p: u8,
    /// MMU bank registers (`MPR0`–`MPR7`) before execution.
    pub mpr: [u8; 8],
    /// Whether high-speed (`CSH`, 7.15909 MHz) mode is active.
    pub high_speed: bool,
    /// Total elapsed CPU cycles before execution.
    pub cycles: u64,
    /// Total elapsed 21.477272 MHz master clock cycles before execution.
    pub master_cycles: u64,
}

/// Clean-room Hudson HuC6280 CPU core.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CpuHuC6280 {
    /// Accumulator (`A`).
    pub a: u8,
    /// Index register `X`.
    pub x: u8,
    /// Index register `Y`.
    pub y: u8,
    /// Stack pointer (`SP`, mapped at logical `$2100 | SP` via `MPR1`).
    pub sp: u8,
    /// 16-bit Program Counter (`PC`).
    pub pc: u16,
    /// Processor status flags (`NVTBDIZC`; bit 5 is `T`, bit 4 is `B`).
    pub p: u8,
    /// 8x8-bit MMU bank registers (`MPR0`–`MPR7`), mapping 8 KiB logical pages to 21-bit physical banks.
    pub mpr: [u8; 8],
    /// Last latched MPR value written by `TAM` or read by `TMA` (returned by `TMA #$00`).
    mpr_latch: u8,
    /// Dirty-page write-watch bitmask across the 8 logical 8 KiB MMU slots (bit `i` = slot `i` written).
    dirty_slots: u8,
    /// Active CPU clock speed (`false` = `CSL` 1.78977 MHz / 12 master; `true` = `CSH` 7.15909 MHz / 3 master).
    pub high_speed: bool,
    /// Total elapsed CPU cycles executed.
    pub cycles: u64,
    /// Total elapsed 21.477272 MHz master clock cycles executed.
    pub master_cycles: u64,
    /// Internal 7-bit countdown timer (`$0C00`/`$0C01`).
    pub timer: HuC6280Timer,
    /// Internal interrupt disable mask (`$1402` bits 2..0: `TIQ`, `IRQ1`, `IRQ2`; `1` = disabled).
    irq_disable: u8,
    /// Internal Timer Interrupt (`TIQ`) pending latch (`$1403` bit 2; cleared on write to `$1403`).
    tiq_pending: bool,
    /// Push-style external `IRQ1` line level (`true` = asserted).
    irq1_line: bool,
    /// Push-style external `IRQ2` line level (`true` = asserted).
    irq2_line: bool,
    /// Current state of the edge-triggered `NMI` input line.
    nmi_line: bool,
    /// Latched pending `NMI` edge awaiting service.
    nmi_pending: bool,
    /// Previous `I` flag sampled before `CLI`/`SEI`/`PLP` to model 1-instruction IRQ polling delay.
    delayed_irq_i: Option<bool>,
    /// Internal 8-bit I/O buffer backing unused read bits on `$0C00..=$0FFF` and `$1400..=$17FF`.
    io_buffer: u8,
}

impl Default for CpuHuC6280 {
    fn default() -> Self {
        Self::new()
    }
}

impl CpuHuC6280 {
    /// Construct a HuC6280 CPU in clean power-on register state (low-speed `CSL`, `I = 1`, `MPR = 0`).
    ///
    /// Call [`CpuHuC6280::power_on`] or [`CpuHuC6280::reset`] with a bus to fetch the `$FFFE` reset vector.
    pub const fn new() -> Self {
        Self {
            a: 0,
            x: 0,
            y: 0,
            sp: 0xFD,
            pc: 0x0000,
            p: flags::I,
            mpr: [0x00; 8],
            mpr_latch: 0x00,
            dirty_slots: 0,
            high_speed: false,
            cycles: 0,
            master_cycles: 0,
            timer: HuC6280Timer::new(),
            irq_disable: 0,
            tiq_pending: false,
            irq1_line: false,
            irq2_line: false,
            nmi_line: false,
            nmi_pending: false,
            delayed_irq_i: None,
            io_buffer: 0,
        }
    }

    /// Cold power-on initialization followed by the 8-cycle hardware `RESET` sequence.
    ///
    /// Clears all registers, sets `MPR0..=MPR7 = 0`, selects low-speed `CSL`, resets the
    /// internal timer and interrupt controller, and fetches `PC` from `$FFFE..=$FFFF` via `MPR7 = 0`.
    pub fn power_on<B: BusHuC6280>(&mut self, bus: &mut B) {
        *self = Self::new();
        self.sp = 0x00;
        for slot in 0..8u8 {
            bus.on_mpr_changed(slot, 0x00);
        }
        self.reset(bus);
    }

    /// Execute the 8-cycle HuC6280 hardware `RESET` sequence.
    ///
    /// Sets `MPR7 = 0x00` (leaving `MPR0..=MPR6` intact as on real silicon), switches to
    /// low-speed `CSL` mode, sets `I = 1`, clears `D = 0` and `T = 0`, stops and clears the
    /// internal timer, clears the `$1402` IRQ disable mask and `TIQ`/`NMI` latches, decrements
    /// `SP` by 3 via suppressed stack reads, loads `PC` from `$FFFE..=$FFFF`, and advances 8 cycles.
    pub fn reset<B: BusHuC6280>(&mut self, bus: &mut B) {
        self.mpr[7] = 0x00;
        bus.on_mpr_changed(7, 0x00);
        self.high_speed = false;
        bus.on_speed_changed(false);
        self.timer.reset();
        self.irq_disable = 0;
        self.tiq_pending = false;
        self.nmi_pending = false;
        self.delayed_irq_i = None;

        self.set_flag(flags::I, true);
        self.set_flag(flags::D, false);
        self.set_flag(flags::T, false);
        self.set_flag(flags::B, false);

        // Suppressed stack reads (3 SP decrements without writing to RAM).
        let _ = self.read_stack(bus, self.sp);
        self.sp = self.sp.wrapping_sub(1);
        let _ = self.read_stack(bus, self.sp);
        self.sp = self.sp.wrapping_sub(1);
        let _ = self.read_stack(bus, self.sp);
        self.sp = self.sp.wrapping_sub(1);

        let lo = self.read_logical(bus, vectors::RESET);
        let hi = self.read_logical(bus, vectors::RESET.wrapping_add(1));
        self.pc = u16::from_le_bytes([lo, hi]);
        self.advance_cycles(bus, 8);
    }

    // ---- MMU & physical addressing helpers ----

    /// Translate a 16-bit logical address to its 21-bit physical address using `MPR0`–`MPR7`.
    #[inline]
    pub const fn translate(&self, logical_addr: u16) -> u32 {
        let bank = self.mpr[(logical_addr >> 13) as usize];
        ((bank as u32) << 13) | ((logical_addr as u32) & 0x1FFF)
    }

    /// Translate an 8-bit zero-page address (`$00..=$FF`) to its 21-bit physical address via `MPR1`
    /// (`$2000..=$20FF`).
    #[inline]
    pub const fn translate_zp(&self, zp: u8) -> u32 {
        ((self.mpr[1] as u32) << 13) | (zp as u32)
    }

    /// Translate an 8-bit stack offset (`$00..=$FF`) to its 21-bit physical address via `MPR1`
    /// (`$2100..=$21FF`).
    #[inline]
    pub const fn translate_stack(&self, sp: u8) -> u32 {
        ((self.mpr[1] as u32) << 13) | 0x0100 | (sp as u32)
    }

    /// Set a single MMU bank register (`slot` in `0..=7`) and notify `bus.on_mpr_changed`.
    #[inline]
    pub fn set_mpr<B: BusHuC6280>(&mut self, bus: &mut B, slot: u8, bank: u8) {
        let idx = usize::from(slot & 0x07);
        self.mpr[idx] = bank;
        self.mpr_latch = bank;
        bus.on_mpr_changed(slot & 0x07, bank);
    }

    /// Return the internal MPR latch value (returned by `TMA #$00`).
    #[inline]
    pub const fn mpr_latch(&self) -> u8 {
        self.mpr_latch
    }

    /// Return the 8-bit dirty-page write-watch bitmask across logical MMU slots `0..=7`.
    #[inline]
    pub const fn dirty_slots(&self) -> u8 {
        self.dirty_slots
    }

    /// Read and clear the 8-bit dirty-page write-watch bitmask.
    #[inline]
    pub fn take_dirty_slots(&mut self) -> u8 {
        let mask = self.dirty_slots;
        self.dirty_slots = 0;
        mask
    }

    /// Clear all dirty-page write-watch bits.
    #[inline]
    pub fn clear_dirty_slots(&mut self) {
        self.dirty_slots = 0;
    }

    // ---- Clock & speed helpers ----

    /// Return `true` if high-speed (`CSH`, 7.15909 MHz) mode is active.
    #[inline]
    pub const fn is_high_speed(&self) -> bool {
        self.high_speed
    }

    /// Return the active CPU clock frequency in Hz (`7_159_091` in `CSH`, `1_789_773` in `CSL`).
    #[inline]
    pub const fn clock_hz(&self) -> u32 {
        if self.high_speed {
            HIGH_SPEED_CLOCK_HZ
        } else {
            LOW_SPEED_CLOCK_HZ
        }
    }

    /// Return how many 21.477272 MHz master cycles correspond to 1 CPU cycle
    /// (`3` in `CSH`, `12` in `CSL`).
    #[inline]
    pub const fn master_cycles_per_cpu_cycle(&self) -> u8 {
        if self.high_speed {
            HIGH_SPEED_MASTER_DIVIDER
        } else {
            LOW_SPEED_MASTER_DIVIDER
        }
    }

    /// Return how many 7.15909 MHz timer prescaler ticks correspond to 1 CPU cycle
    /// (`1` in `CSH`, `4` in `CSL`).
    #[inline]
    pub const fn high_speed_cycles_per_cpu_cycle(&self) -> u8 {
        if self.high_speed {
            1
        } else {
            4
        }
    }

    // ---- Status flag helpers ----

    /// Return whether a specific processor status flag bit is set.
    #[inline]
    pub const fn get_flag(&self, mask: u8) -> bool {
        (self.p & mask) != 0
    }

    /// Set or clear a specific processor status flag bit.
    #[inline]
    pub fn set_flag(&mut self, mask: u8, value: bool) {
        if value {
            self.p |= mask;
        } else {
            self.p &= !mask;
        }
    }

    /// Set the status register while clearing the non-latched `B` bit.
    #[inline]
    pub fn set_p(&mut self, val: u8) {
        self.p = val & !flags::B;
    }

    // ---- Interrupt & internal I/O helpers ----

    /// Drive the push-style level-sensitive external `IRQ1` (VDC) input line (`true` = asserted).
    #[inline]
    pub fn set_irq1_line(&mut self, asserted: bool) {
        self.irq1_line = asserted;
    }

    /// Drive the push-style level-sensitive external `IRQ2` (CD-ROM²/ext) input line (`true` = asserted).
    #[inline]
    pub fn set_irq2_line(&mut self, asserted: bool) {
        self.irq2_line = asserted;
    }

    /// Drive the edge-triggered `NMI` input line (`false -> true` latches a pending NMI).
    #[inline]
    pub fn set_nmi_line(&mut self, asserted: bool) {
        if asserted && !self.nmi_line {
            self.nmi_pending = true;
        }
        self.nmi_line = asserted;
    }

    /// Directly latch a pending `NMI` edge (convenience helper for pulse-style callers).
    #[inline]
    pub fn trigger_nmi(&mut self) {
        self.nmi_pending = true;
    }

    /// Query whether an `NMI` edge is currently latched and awaiting service.
    #[inline]
    pub const fn nmi_pending(&self) -> bool {
        self.nmi_pending
    }

    /// Return the internal interrupt disable mask (`$1402` bits 2..0: `TIQ`, `IRQ1`, `IRQ2`).
    #[inline]
    pub const fn irq_disable(&self) -> u8 {
        self.irq_disable
    }

    /// Directly set the internal interrupt disable mask (`$1402` bits 2..0).
    #[inline]
    pub fn set_irq_disable(&mut self, mask: u8) {
        self.irq_disable = mask & irq::ALL;
    }

    /// Query whether the internal timer interrupt (`TIQ`) is currently pending.
    #[inline]
    pub const fn tiq_pending(&self) -> bool {
        self.tiq_pending
    }

    /// Clear the internal timer interrupt (`TIQ`) pending flag (equivalent to writing `$1403`).
    #[inline]
    pub fn acknowledge_tiq(&mut self) {
        self.tiq_pending = false;
    }

    /// Advance CPU cycle counters and the internal countdown timer for an externally handled
    /// trap (such as a clean-room HLE System Card vector), asserting `TIQ` on timer underflow
    /// identically to [`CpuHuC6280::step`]. Returns the elapsed 21.477272 MHz master cycles.
    #[inline]
    pub fn advance_external_cycles<B: BusHuC6280>(&mut self, bus: &mut B, cpu_cycles: u32) -> u32 {
        let before_master = self.master_cycles;
        self.advance_cycles(bus, cpu_cycles);
        self.master_cycles.wrapping_sub(before_master) as u32
    }

    /// Side-effect-free query returning `true` if a hardware interrupt (`NMI`, `TIQ`, `IRQ1`,
    /// or `IRQ2`) would be serviced before executing the next opcode at `self.pc`.
    #[inline]
    pub fn has_pending_interrupt<B: BusHuC6280>(&self, bus: &B) -> bool {
        if self.get_flag(flags::T) {
            return false;
        }
        if self.nmi_pending {
            return true;
        }
        let effective_i = self
            .delayed_irq_i
            .unwrap_or_else(|| self.get_flag(flags::I));
        if effective_i {
            return false;
        }
        (self.irq_pending_status(bus) & !self.irq_disable & irq::ALL) != 0
    }

    /// Query the raw 3-bit interrupt pending mask (`$1403` bits 2..0: `TIQ | IRQ1 | IRQ2`).
    #[inline]
    pub fn irq_pending_status<B: BusHuC6280>(&self, bus: &B) -> u8 {
        let mut status = 0u8;
        if self.irq2_line || bus.irq2_line() {
            status |= irq::IRQ2;
        }
        if self.irq1_line || bus.irq1_line() {
            status |= irq::IRQ1;
        }
        if self.tiq_pending {
            status |= irq::TIQ;
        }
        status
    }

    /// Return the current value of the internal 8-bit I/O buffer.
    #[inline]
    pub const fn io_buffer(&self) -> u8 {
        self.io_buffer
    }

    /// Read an internal timer register at offset `$0C00..=$0FFF` within hardware bank `$FF`.
    #[inline]
    pub fn read_timer_reg(&mut self, _offset: u16) -> u8 {
        let val = (self.io_buffer & 0x80) | (self.timer.counter & 0x7F);
        self.io_buffer = val;
        val
    }

    /// Write an internal timer register at offset `$0C00..=$0FFF` within hardware bank `$FF`.
    #[inline]
    pub fn write_timer_reg(&mut self, offset: u16, val: u8) {
        self.io_buffer = val;
        if (offset & 0x0001) == 0 {
            self.timer.write_reload(val);
        } else {
            self.timer.write_control(val);
        }
    }

    /// Read an internal interrupt controller register at offset `$1400..=$17FF` within bank `$FF`.
    #[inline]
    pub fn read_irq_reg<B: BusHuC6280>(&mut self, bus: &B, offset: u16) -> u8 {
        let val = match offset & 0x0003 {
            0 | 1 => self.io_buffer,
            2 => (self.io_buffer & 0xF8) | (self.irq_disable & irq::ALL),
            _ => (self.io_buffer & 0xF8) | (self.irq_pending_status(bus) & irq::ALL),
        };
        self.io_buffer = val;
        val
    }

    /// Write an internal interrupt controller register at offset `$1400..=$17FF` within bank `$FF`.
    #[inline]
    pub fn write_irq_reg(&mut self, offset: u16, val: u8) {
        self.io_buffer = val;
        match offset & 0x0003 {
            2 => self.irq_disable = val & irq::ALL,
            3 => self.tiq_pending = false,
            _ => {}
        }
    }

    /// Side-effect-free read of a 16-bit logical address through `MPR0`–`MPR7` (and internal
    /// bank `$FF` timer/IRQ registers).
    pub fn peek_logical<B: BusHuC6280>(&self, bus: &B, logical_addr: u16) -> u8 {
        let phys = self.translate(logical_addr);
        if (phys & 0x1FE000) == HARDWARE_BANK_PHYS_BASE {
            let offset = (phys & 0x1FFF) as u16;
            match offset & 0x1C00 {
                0x0C00 => return (self.io_buffer & 0x80) | (self.timer.counter & 0x7F),
                0x1400 => {
                    return match offset & 0x0003 {
                        0 | 1 => self.io_buffer,
                        2 => (self.io_buffer & 0xF8) | (self.irq_disable & irq::ALL),
                        _ => (self.io_buffer & 0xF8) | (self.irq_pending_status(bus) & irq::ALL),
                    };
                }
                _ => {}
            }
        }
        bus.peek(phys)
    }

    // ---- Execution & tracing ----

    /// Capture a side-effect-free trace snapshot of the current instruction at `self.pc`.
    pub fn trace_snapshot<B: BusHuC6280>(&self, bus: &B) -> CpuHuC6280Trace {
        let dis = disassemble_at(self, bus, self.pc);
        CpuHuC6280Trace {
            pc: self.pc,
            opcode: dis.opcode,
            bytes: dis.bytes,
            len: dis.len,
            a: self.a,
            x: self.x,
            y: self.y,
            sp: self.sp,
            p: self.p,
            mpr: self.mpr,
            high_speed: self.high_speed,
            cycles: self.cycles,
            master_cycles: self.master_cycles,
        }
    }

    /// Execute one instruction (or service a pending interrupt) and return elapsed **CPU cycles**.
    ///
    /// Returns `u32` so 64 KiB hardware block transfers (`17 + 6 * 65536 = 393_233` cycles)
    /// are represented exactly without overflow.
    ///
    /// This is the hot-loop execution entry point: zero dynamic dispatch, zero heap allocations.
    #[inline]
    pub fn step<B: BusHuC6280>(&mut self, bus: &mut B) -> u32 {
        self.step_internal(bus)
    }

    /// Execute one instruction (or service a pending interrupt) and return elapsed
    /// `21.477272 MHz` **master clock cycles**.
    #[inline]
    pub fn step_master_cycles<B: BusHuC6280>(&mut self, bus: &mut B) -> u32 {
        let before = self.master_cycles;
        let _ = self.step_internal(bus);
        self.master_cycles.wrapping_sub(before) as u32
    }

    /// Capture a pre-execution trace snapshot, execute one step, and return `(cpu_cycles, trace)`.
    pub fn step_with_trace<B: BusHuC6280>(&mut self, bus: &mut B) -> (u32, CpuHuC6280Trace) {
        let trace = self.trace_snapshot(bus);
        let cyc = self.step_internal(bus);
        (cyc, trace)
    }

    /// Execute instructions until at least `target_cpu_cycles` CPU cycles have elapsed,
    /// returning the actual CPU cycles executed.
    pub fn run_cycles<B: BusHuC6280>(&mut self, bus: &mut B, target_cpu_cycles: u32) -> u32 {
        let mut elapsed = 0u32;
        while elapsed < target_cpu_cycles {
            elapsed = elapsed.saturating_add(self.step_internal(bus));
        }
        elapsed
    }

    /// Execute instructions until at least `target_master_cycles` 21.477272 MHz master cycles
    /// have elapsed, returning the actual master cycles executed.
    pub fn run_master_cycles<B: BusHuC6280>(
        &mut self,
        bus: &mut B,
        target_master_cycles: u32,
    ) -> u32 {
        let mut elapsed = 0u32;
        while elapsed < target_master_cycles {
            elapsed = elapsed.saturating_add(self.step_master_cycles(bus));
        }
        elapsed
    }

    // ---- Deterministic SaveState binary serialization ----

    /// Serialize complete CPU, MMU, timer, and IRQ controller state into a deterministic
    /// 48-byte little-endian snapshot.
    pub fn to_bytes(&self) -> [u8; CPU_HUC6280_STATE_BYTES] {
        let mut out = [0u8; CPU_HUC6280_STATE_BYTES];
        out[0] = self.a;
        out[1] = self.x;
        out[2] = self.y;
        out[3] = self.sp;
        out[4..6].copy_from_slice(&self.pc.to_le_bytes());
        out[6] = self.p;
        out[7..15].copy_from_slice(&self.mpr);
        out[15] = self.mpr_latch;
        out[16] = self.dirty_slots;
        out[17..25].copy_from_slice(&self.cycles.to_le_bytes());
        out[25..33].copy_from_slice(&self.master_cycles.to_le_bytes());
        out[33] = self.timer.reload & 0x7F;
        out[34] = self.timer.counter & 0x7F;
        out[35..37].copy_from_slice(&self.timer.prescaler.to_le_bytes());
        out[37] = self.irq_disable & irq::ALL;
        out[38] = self.io_buffer;

        let mut bits = 0u8;
        if self.high_speed {
            bits |= 1 << 0;
        }
        if self.timer.enabled {
            bits |= 1 << 1;
        }
        if self.tiq_pending {
            bits |= 1 << 2;
        }
        if self.irq1_line {
            bits |= 1 << 3;
        }
        if self.irq2_line {
            bits |= 1 << 4;
        }
        if self.nmi_line {
            bits |= 1 << 5;
        }
        if self.nmi_pending {
            bits |= 1 << 6;
        }
        out[39] = bits;
        out[40] = match self.delayed_irq_i {
            None => 0,
            Some(false) => 1,
            Some(true) => 2,
        };
        out
    }

    /// Restore complete CPU state from a 48-byte snapshot produced by [`CpuHuC6280::to_bytes`].
    pub fn from_bytes(bytes: &[u8; CPU_HUC6280_STATE_BYTES]) -> Self {
        let mut mpr = [0u8; 8];
        mpr.copy_from_slice(&bytes[7..15]);
        let mut cycles = [0u8; 8];
        cycles.copy_from_slice(&bytes[17..25]);
        let mut master_cycles = [0u8; 8];
        master_cycles.copy_from_slice(&bytes[25..33]);
        let raw_prescaler = u16::from_le_bytes([bytes[35], bytes[36]]);
        let prescaler = if raw_prescaler == 0 || raw_prescaler > TIMER_PRESCALER_PERIOD {
            TIMER_PRESCALER_PERIOD
        } else {
            raw_prescaler
        };
        let bits = bytes[39];
        let delayed_irq_i = match bytes[40] {
            1 => Some(false),
            2 => Some(true),
            _ => None,
        };

        Self {
            a: bytes[0],
            x: bytes[1],
            y: bytes[2],
            sp: bytes[3],
            pc: u16::from_le_bytes([bytes[4], bytes[5]]),
            p: bytes[6] & !flags::B,
            mpr,
            mpr_latch: bytes[15],
            dirty_slots: bytes[16],
            cycles: u64::from_le_bytes(cycles),
            master_cycles: u64::from_le_bytes(master_cycles),
            timer: HuC6280Timer {
                reload: bytes[33] & 0x7F,
                counter: bytes[34] & 0x7F,
                enabled: (bits & (1 << 1)) != 0,
                prescaler,
            },
            irq_disable: bytes[37] & irq::ALL,
            io_buffer: bytes[38],
            high_speed: (bits & (1 << 0)) != 0,
            tiq_pending: (bits & (1 << 2)) != 0,
            irq1_line: (bits & (1 << 3)) != 0,
            irq2_line: (bits & (1 << 4)) != 0,
            nmi_line: (bits & (1 << 5)) != 0,
            nmi_pending: (bits & (1 << 6)) != 0,
            delayed_irq_i,
        }
    }
}
