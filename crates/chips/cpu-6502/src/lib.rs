// SPDX-License-Identifier: MIT
//! Clean-room MOS 6502, Ricoh 2A03, MOS 6510, MOS 6507, Atari 6502C ("SALLY"),
//! and WDC 65SC02 CMOS CPU implementation.
//!
//! Designed for zero dynamic dispatch and zero heap allocation in hot loops:
//! callers implement [`Bus6502`] on their system bus and invoke [`Cpu6502::step`]
//! so the execution loop monomorphizes completely at compile time.

#![no_std]
#![forbid(unsafe_code)]

#[cfg(feature = "alloc")]
extern crate alloc;

pub mod disasm;
mod exec;
mod exec_65sc02;
pub mod opcodes;

pub use disasm::{disassemble_at, disassemble_at_variant, DisassembledInstruction};
pub use opcodes::{
    opcode_table_for, AddressingMode, OpcodeInfo, OPCODE_TABLE, OPCODE_TABLE_65SC02,
    OPCODE_TABLE_GTE_65SC02,
};

/// Processor status (`P`) flag bit masks (`NV-BDIZC`).
pub mod flags {
    /// Carry flag (bit 0).
    pub const C: u8 = 0x01;
    /// Zero flag (bit 1).
    pub const Z: u8 = 0x02;
    /// Interrupt Disable flag (bit 2).
    pub const I: u8 = 0x04;
    /// Decimal Mode flag (bit 3; stored on 2A03, ignored by ADC/SBC when disabled).
    pub const D: u8 = 0x08;
    /// Break flag (bit 4; pushed as 1 by PHP/BRK, 0 by IRQ/NMI).
    pub const B: u8 = 0x10;
    /// Unused flag (bit 5; always reads/pushes as 1).
    pub const U: u8 = 0x20;
    /// Overflow flag (bit 6).
    pub const V: u8 = 0x40;
    /// Negative flag (bit 7).
    pub const N: u8 = 0x80;
}

/// Hardware interrupt / reset vector addresses.
pub mod vectors {
    /// Non-Maskable Interrupt vector (`$FFFA..=$FFFB`).
    pub const NMI: u16 = 0xFFFA;
    /// Hardware Reset vector (`$FFFC..=$FFFD`).
    pub const RESET: u16 = 0xFFFC;
    /// IRQ / BRK vector (`$FFFE..=$FFFF`).
    pub const IRQ: u16 = 0xFFFE;
}

/// Hardware silicon variant emulated by [`Cpu6502`].
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Cpu6502Variant {
    /// Standard NMOS 6502 / Ricoh 2A03 / MOS 6510 (16-bit bus, NMOS undocumented opcodes,
    /// indirect JMP page-wrap bug, NMOS decimal flags, `RDY` stalls reads only).
    #[default]
    Nmos6502 = 0,
    /// Atari 2600 MOS 6507 (28-pin NMOS 6502: 13-bit `$0000..=$1FFF` address bus masking,
    /// no external `IRQ`/`NMI` hardware pins, `RDY` stalls reads for TIA `WSYNC`).
    Mos6507 = 1,
    /// Atari 7800 Atari 6502C "SALLY" (NMOS 6502 with hardware `HALT` bus-stealing DMA hook
    /// via [`Bus6502::halt_low`] / [`Bus6502::on_halt_cycle`], completing in-flight writes
    /// before relinquishing the bus to MARIA on the next read cycle).
    Sally6502C = 2,
    /// WDC 65C02 / 65SC02 CMOS core (with Rockwell/WDC extensions): full CMOS instruction set
    /// (`BRA`, `PHX/PHY/PLX/PLY`, `STZ`, `TRB/TSB`, `(zp)`, `INC A`/`DEC A`, `JMP (abs,X)`,
    /// `BIT #imm`/`zp,X`/`abs,X`, `RMB0-7`/`SMB0-7`/`BBR0-7`/`BBS0-7`, `WAI`/`STP`), CMOS `PC - 1`
    /// indexed dummy reads, fixed `JMP ($xxFF)` page boundary (+1 cycle), CMOS decimal mode (`D`
    /// cleared on reset/BRK/IRQ/NMI, +1 cycle and valid `N`/`Z`/`V`/`C` on `ADC`/`SBC`), CMOS RMW
    /// dummy-read cycles, exact CMOS NOP lengths/cycles, and `RDY`/`HALT` stalling both read and
    /// write cycles.
    Wdc65SC02 = 3,
    /// GTE / CMD 65SC02 CMOS core (exact Atari Lynx Mikey silicon): all 178 core CMOS 65SC02
    /// opcodes (`BRA`, `PHX/PHY/PLX/PLY`, `STZ`, `TRB/TSB`, `(zp)`, `INC A`/`DEC A`,
    /// `JMP (abs,X)`, `BIT #imm`/`zp,X`/`abs,X`), WITHOUT Rockwell `RMB0-7`/`SMB0-7`/`BBR0-7`/
    /// `BBS0-7` or WDC `WAI`/`STP` (all 34 execute as 1-byte, 1-cycle CMOS NOPs). Retains all
    /// CMOS fixes: `PC - 1` indexed dummy reads, fixed `JMP ($xxFF)` (+1 cycle), CMOS decimal mode
    /// (`D` cleared on reset/BRK/IRQ/NMI, +1 cycle and valid `N`/`Z`/`V`/`C`), CMOS RMW dummy
    /// reads, and `RDY`/`HALT` stalling both read and write cycles.
    Gte65SC02 = 4,
}

impl Cpu6502Variant {
    /// Convert a serialized discriminant byte back into a [`Cpu6502Variant`].
    #[inline]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Nmos6502),
            1 => Some(Self::Mos6507),
            2 => Some(Self::Sally6502C),
            3 => Some(Self::Wdc65SC02),
            4 => Some(Self::Gte65SC02),
            _ => None,
        }
    }

    /// Returns `true` for CMOS 65C02/65SC02 silicon (`Wdc65SC02` or `Gte65SC02`).
    #[inline]
    pub const fn is_cmos(self) -> bool {
        matches!(self, Self::Wdc65SC02 | Self::Gte65SC02)
    }

    /// Returns `true` when Rockwell zero-page bit ops (`RMB`/`SMB`/`BBR`/`BBS`) and WDC
    /// power-control opcodes (`WAI`/`STP`) are implemented (`Wdc65SC02`); `false` on
    /// GTE/CMD 65SC02 (`Gte65SC02`) where all 34 opcodes are 1-byte, 1-cycle NOPs.
    #[inline]
    pub const fn has_rockwell_wdc_extensions(self) -> bool {
        matches!(self, Self::Wdc65SC02)
    }

    /// Default external address bus mask for this silicon variant.
    #[inline]
    pub const fn default_address_mask(self) -> u16 {
        match self {
            Self::Mos6507 => 0x1FFF,
            Self::Nmos6502 | Self::Sally6502C | Self::Wdc65SC02 | Self::Gte65SC02 => 0xFFFF,
        }
    }

    /// Whether external hardware `IRQ`/`NMI` pins are bonded on this silicon variant.
    #[inline]
    pub const fn default_interrupts_enabled(self) -> bool {
        !matches!(self, Self::Mos6507)
    }
}

/// Static-dispatch 6502 memory bus interface.
///
/// Implementing this trait directly on a concrete system bus eliminates virtual
/// calls and lets the compiler inline fastmem lookups into [`Cpu6502::step`].
pub trait Bus6502 {
    /// Read one byte from the address space (masked by `Cpu6502::address_mask`, e.g., 13-bit
    /// `0x1FFF` on MOS 6507; may trigger MMIO side effects).
    fn read(&mut self, addr: u16) -> u8;

    /// Write one byte to the address space (masked by `Cpu6502::address_mask`).
    fn write(&mut self, addr: u16, val: u8);

    /// Side-effect-free memory read used by disassemblers, debuggers, and tracing.
    fn peek(&self, addr: u16) -> u8;

    /// Poll and consume a pending NMI edge that asserted mid-instruction during
    /// `BRK` or `IRQ` before the T5 vector fetch, allowing NMI to hijack the vector
    /// to `$FFFA`.
    ///
    /// Legacy hook used by buses that do not override [`Bus6502::poll_nmi_line`]
    /// (such as `sys-nes`, which maintains its own 1-cycle-delayed `prev_nmi_pending`
    /// pipeline). Buses that override [`Bus6502::poll_nmi_line`] get native cycle-exact
    /// T0..T3 NMI hijack handling automatically inside [`Cpu6502`].
    #[inline]
    fn take_nmi_hijack(&mut self) -> bool {
        false
    }

    /// Optional per-cycle bus tick invoked once at the start of every CPU clock cycle
    /// (including `RDY`/`HALT`-stalled cycles, `RESET`, `WAI`, `STP`, and `JAM` idle cycles).
    ///
    /// Default no-op: compiles away with zero overhead on buses that advance peripherals
    /// inside `read`/`write` (such as `sys-nes`), while letting cycle-exact systems like
    /// Commodore 64 (`sys-c64`), Atari 2600/7800 (`sys-atari`), and Atari Lynx (`sys-lynx`)
    /// advance peripherals on every CPU cycle.
    #[inline]
    fn on_cycle(&mut self) {}

    /// Optional hardware `RDY` stall input (`true` = `RDY` pulled low, e.g., C64 VIC-II
    /// `BA` low during badlines and sprite DMA, Atari 2600 TIA `WSYNC`, or Lynx Suzy DMA).
    ///
    /// - On NMOS variants (`Nmos6502`, `Mos6507`, `Sally6502C`), `RDY` stalls only **read**
    ///   cycles (never write cycles).
    /// - On CMOS [`Cpu6502Variant::Wdc65SC02`] and [`Cpu6502Variant::Gte65SC02`], `RDY` stalls
    ///   **both read and write** cycles per 65C02/65SC02 hardware.
    ///
    /// Default `false`: compiles completely away via static dispatch when unused.
    #[inline]
    fn rdy_low(&self) -> bool {
        false
    }

    /// Optional hardware `HALT` bus-stealing DMA input (`true` = `HALT` asserted low, e.g.,
    /// Atari 7800 MARIA DMA halting 6502C "SALLY" or Atari Lynx Suzy bus request halting Mikey).
    ///
    /// - On [`Cpu6502Variant::Sally6502C`], `HALT` completes any in-flight write cycle(s) and
    ///   relinquishes the bus on the next read cycle, invoking [`Bus6502::on_halt_cycle`]
    ///   alongside [`Bus6502::on_cycle`] for each yielded DMA cycle.
    /// - On [`Cpu6502Variant::Wdc65SC02`] and [`Cpu6502Variant::Gte65SC02`], `HALT` stalls both
    ///   read and write cycles, invoking [`Bus6502::on_halt_cycle`] alongside
    ///   [`Bus6502::on_cycle`] for each yielded DMA cycle.
    /// - Ignored on [`Cpu6502Variant::Nmos6502`] and [`Cpu6502Variant::Mos6507`].
    ///
    /// Default `false`: compiles completely away via static dispatch when unused.
    #[inline]
    fn halt_low(&self) -> bool {
        false
    }

    /// Optional notification invoked once per bus cycle that the CPU actually yields while
    /// [`Bus6502::halt_low`] is asserted (never invoked during in-flight SALLY write cycles).
    ///
    /// Lets DMA controllers such as Atari 7800 MARIA or Atari Lynx Suzy decrement their exact
    /// remaining DMA cycle budget only once the CPU has truly released the bus.
    #[inline]
    fn on_halt_cycle(&mut self) {}

    /// Optional MOS 6510 `AEC` (Address Enable Control) tri-state input (`true` = external
    /// DMA owns the bus and the CPU address/data bus is tri-stated; `false` = CPU still
    /// drives the address bus and performs live read accesses during `RDY`-stalled stun cycles).
    ///
    /// On a real C64 MOS 6510, VIC-II pulls `BA` (`rdy_low`) low 3 cycles before pulling `AEC`
    /// low; during those 3 stun cycles (`rdy_low() == true && !aec_low()`), the CPU performs
    /// live reads of `addr` (e.g., clearing CIA ICR on `$DC0D`/`$DD0D` on the first stun cycle).
    ///
    /// Default returns `self.rdy_low()`, preserving backwards compatibility for buses that only
    /// implement `rdy_low()`.
    #[inline]
    fn aec_low(&self) -> bool {
        self.rdy_low()
    }

    /// Optional per-cycle live `/IRQ` line probe (`Some(true)` = asserted, `Some(false)` = idle).
    ///
    /// When overridden to return `Some`, [`Cpu6502`] samples `/IRQ` on every Φ2 cycle and
    /// latches IRQ acceptance on the penultimate cycle of each instruction (skipping cycle 3
    /// of a same-page taken branch), matching real MOS 6502 / MOS 6510 hardware for
    /// `CLI`/`SEI`/`PLP`/`RTI`, final-cycle acknowledges (`LDA $DC0D`), and RMW clears
    /// (`ASL $D019`).
    ///
    /// Default `None`: preserves 100% backwards compatibility for callers driving interrupts via
    /// [`Cpu6502::set_irq_line`].
    #[inline]
    fn poll_irq_line(&self) -> Option<bool> {
        None
    }

    /// Optional per-cycle live `/NMI` line probe (`Some(true)` = asserted, `Some(false)` = idle).
    ///
    /// When overridden to return `Some`, [`Cpu6502`] performs per-cycle rising-edge detection,
    /// latches NMI acceptance on the penultimate cycle of each instruction (skipping cycle 3
    /// of a same-page taken branch), and enforces the real NMOS 6502 T0..T3 `BRK`/`IRQ` NMI
    /// hijack window (edges arriving on T4..T6 fire after the handler's first instruction).
    ///
    /// Default `None`: preserves 100% backwards compatibility for callers driving interrupts via
    /// [`Cpu6502::set_nmi_line`] / [`Cpu6502::trigger_nmi`] and [`Bus6502::take_nmi_hijack`].
    #[inline]
    fn poll_nmi_line(&self) -> Option<bool> {
        None
    }
}

#[cfg(feature = "serde")]
const fn default_address_mask_u16() -> u16 {
    0xFFFF
}

#[cfg(feature = "serde")]
const fn default_true() -> bool {
    true
}

/// Configuration selecting silicon variant, decimal mode, address bus width, and interrupt pins.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Cpu6502Config {
    /// Enable BCD arithmetic in `ADC`/`SBC`/`ARR`.
    /// `true` for MOS 6502 / 6510 / 6507 / SALLY / 65SC02, `false` for Ricoh 2A03 (NES).
    pub decimal_mode: bool,
    /// Silicon variant controlling ISA extensions, halt hooks, and CMOS fixes.
    #[cfg_attr(feature = "serde", serde(default))]
    pub variant: Cpu6502Variant,
    /// External address-bus bit mask applied to every bus access (`0xFFFF` or `0x1FFF` on 6507).
    #[cfg_attr(feature = "serde", serde(default = "default_address_mask_u16"))]
    pub address_mask: u16,
    /// Whether external hardware `IRQ`/`NMI` pins are active (`false` on MOS 6507).
    #[cfg_attr(feature = "serde", serde(default = "default_true"))]
    pub interrupts_enabled: bool,
}

impl Cpu6502Config {
    /// Configuration for the NES Ricoh 2A03 (NMOS 6502 with decimal arithmetic disabled).
    pub const fn ricoh_2a03() -> Self {
        Self {
            decimal_mode: false,
            variant: Cpu6502Variant::Nmos6502,
            address_mask: 0xFFFF,
            interrupts_enabled: true,
        }
    }

    /// Configuration for the standard NMOS MOS 6502 (decimal arithmetic enabled).
    pub const fn mos_6502() -> Self {
        Self {
            decimal_mode: true,
            variant: Cpu6502Variant::Nmos6502,
            address_mask: 0xFFFF,
            interrupts_enabled: true,
        }
    }

    /// Configuration for the Commodore 64 MOS 6510 (NMOS 6502 ISA with BCD decimal mode enabled;
    /// on-chip `$00`/`$01` I/O port and PLA banking are decoded by the system bus).
    pub const fn mos_6510() -> Self {
        Self::mos_6502()
    }

    /// Configuration for the Atari 2600 MOS 6507 (NMOS 6502 with 13-bit `$0000..=$1FFF` address
    /// bus masking, no external `IRQ`/`NMI` pins, `RDY` read stalls for TIA `WSYNC`, and BCD
    /// decimal mode enabled).
    pub const fn mos_6507() -> Self {
        Self {
            decimal_mode: true,
            variant: Cpu6502Variant::Mos6507,
            address_mask: 0x1FFF,
            interrupts_enabled: false,
        }
    }

    /// Configuration for the Atari 7800 Atari 6502C "SALLY" (NMOS 6502 with `HALT` bus-stealing
    /// DMA support for MARIA, 16-bit address bus, `IRQ`/`NMI`, and BCD decimal mode enabled).
    pub const fn sally_6502c() -> Self {
        Self {
            decimal_mode: true,
            variant: Cpu6502Variant::Sally6502C,
            address_mask: 0xFFFF,
            interrupts_enabled: true,
        }
    }

    /// Configuration for the WDC 65SC02 / W65C02S CMOS core (full 65C02/65SC02 ISA including
    /// Rockwell bit ops & `WAI`/`STP`, CMOS `PC - 1` dummy reads, CMOS decimal mode & `JMP ($xxFF)`
    /// fixes, and `RDY`/`HALT` read+write stalls).
    pub const fn wdc_65sc02() -> Self {
        Self {
            decimal_mode: true,
            variant: Cpu6502Variant::Wdc65SC02,
            address_mask: 0xFFFF,
            interrupts_enabled: true,
        }
    }

    /// Configuration for the GTE / CMD 65SC02 CMOS core (exact Atari Lynx Mikey silicon: core
    /// 178-opcode CMOS 65SC02 ISA where `RMB`/`SMB`/`BBR`/`BBS`/`WAI`/`STP` are 1-byte 1-cycle
    /// NOPs, CMOS `PC - 1` dummy reads, CMOS decimal mode & `JMP ($xxFF)` fixes, and `RDY`/`HALT`
    /// read+write stalls).
    pub const fn gte_65sc02() -> Self {
        Self {
            decimal_mode: true,
            variant: Cpu6502Variant::Gte65SC02,
            address_mask: 0xFFFF,
            interrupts_enabled: true,
        }
    }
}

impl Default for Cpu6502Config {
    fn default() -> Self {
        Self::ricoh_2a03()
    }
}

/// Snapshot of CPU state captured immediately before an instruction executes.
///
/// Matches the fields required by `nestest` golden logs and `DebugInspector`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Cpu6502Trace {
    /// Program counter of the instruction.
    pub pc: u16,
    /// Primary opcode byte.
    pub opcode: u8,
    /// Raw instruction bytes (up to 3 bytes; entries beyond `len` are 0).
    pub bytes: [u8; 3],
    /// Encoded instruction length in bytes (`1..=3`).
    pub len: u8,
    /// Accumulator before execution.
    pub a: u8,
    /// Index register X before execution.
    pub x: u8,
    /// Index register Y before execution.
    pub y: u8,
    /// Stack pointer before execution.
    pub sp: u8,
    /// Processor status register (`P`) before execution.
    pub p: u8,
    /// Total elapsed CPU cycles before execution.
    pub cycles: u64,
}

/// Clean-room MOS 6502 / Ricoh 2A03 / MOS 6510 / MOS 6507 / 6502C SALLY / WDC 65SC02 CPU core.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Cpu6502 {
    /// Accumulator.
    pub a: u8,
    /// Index register X.
    pub x: u8,
    /// Index register Y.
    pub y: u8,
    /// Stack pointer (`$0100 | sp`).
    pub sp: u8,
    /// Program counter.
    pub pc: u16,
    /// Processor status flags (`NV-BDIZC`).
    pub p: u8,
    /// Total CPU cycles executed.
    pub cycles: u64,
    /// Enable BCD arithmetic in `ADC`/`SBC`/`ARR` (`false` on Ricoh 2A03).
    pub decimal_mode: bool,
    /// Active silicon variant (`Nmos6502`, `Mos6507`, `Sally6502C`, or `Wdc65SC02`).
    #[cfg_attr(feature = "serde", serde(default))]
    variant: Cpu6502Variant,
    /// Address-bus bit mask applied to every bus read/write/peek (`0xFFFF`, or `0x1FFF` on 6507).
    #[cfg_attr(feature = "serde", serde(default = "default_address_mask_u16"))]
    address_mask: u16,
    /// Whether external hardware `IRQ`/`NMI` pins are active (`false` on MOS 6507).
    #[cfg_attr(feature = "serde", serde(default = "default_true"))]
    interrupts_enabled: bool,
    /// Current state of the NMI input line (for rising-edge detection).
    nmi_line: bool,
    /// Latched pending NMI edge awaiting service.
    nmi_pending: bool,
    /// Current state of the level-sensitive IRQ line.
    irq_line: bool,
    /// Previous `I` flag sampled before `CLI`/`SEI`/`PLP` to model 6502
    /// penultimate-cycle IRQ polling latency in legacy `set_irq_line` mode.
    delayed_irq_i: Option<bool>,
    /// Penultimate-cycle latched IRQ acceptance for the next instruction boundary
    /// (used when `Bus6502::poll_irq_line` returns `Some`).
    #[cfg_attr(feature = "serde", serde(default))]
    irq_pending_next: bool,
    /// Penultimate-cycle latched NMI acceptance for the next instruction boundary
    /// (used when `Bus6502::poll_nmi_line` returns `Some`).
    #[cfg_attr(feature = "serde", serde(default))]
    nmi_pending_next: bool,
    /// True after executing an NMOS `JAM`/`KIL` undocumented halt opcode until reset.
    jammed: bool,
    /// True while halted inside CMOS `WAI` (`$CB`) awaiting `IRQ`, `NMI`, or `RESET`.
    #[cfg_attr(feature = "serde", serde(default))]
    waiting: bool,
    /// True while halted inside CMOS `STP` (`$DB`) awaiting hardware `RESET`.
    #[cfg_attr(feature = "serde", serde(default))]
    stopped: bool,
}

impl Default for Cpu6502 {
    fn default() -> Self {
        Self::new(Cpu6502Config::ricoh_2a03())
    }
}

impl Cpu6502 {
    /// Construct a CPU in power-on register state (not yet having fetched the reset vector).
    pub const fn new(config: Cpu6502Config) -> Self {
        Self {
            a: 0,
            x: 0,
            y: 0,
            sp: 0xFD,
            pc: 0x0000,
            p: flags::I | flags::U,
            cycles: 0,
            decimal_mode: config.decimal_mode,
            variant: config.variant,
            address_mask: config.address_mask,
            interrupts_enabled: config.interrupts_enabled,
            nmi_line: false,
            nmi_pending: false,
            irq_line: false,
            delayed_irq_i: None,
            irq_pending_next: false,
            nmi_pending_next: false,
            jammed: false,
            waiting: false,
            stopped: false,
        }
    }

    /// Construct a Ricoh 2A03 (NES) CPU with decimal mode disabled.
    pub const fn new_2a03() -> Self {
        Self::new(Cpu6502Config::ricoh_2a03())
    }

    /// Construct a standard NMOS MOS 6502 CPU with decimal mode enabled.
    pub const fn new_6502() -> Self {
        Self::new(Cpu6502Config::mos_6502())
    }

    /// Construct a Commodore 64 MOS 6510 CPU (NMOS 6502 ISA with BCD decimal mode enabled).
    pub const fn new_6510() -> Self {
        Self::new(Cpu6502Config::mos_6510())
    }

    /// Construct an Atari 2600 MOS 6507 CPU (13-bit address bus, no external IRQ/NMI pins).
    pub const fn new_6507() -> Self {
        Self::new(Cpu6502Config::mos_6507())
    }

    /// Construct an Atari 7800 Atari 6502C "SALLY" CPU (NMOS 6502 + `HALT` bus-stealing DMA).
    pub const fn new_sally() -> Self {
        Self::new(Cpu6502Config::sally_6502c())
    }

    /// Construct a WDC 65SC02 / W65C02S CMOS CPU (with Rockwell bit ops and `WAI`/`STP`).
    pub const fn new_65sc02() -> Self {
        Self::new(Cpu6502Config::wdc_65sc02())
    }

    /// Construct a GTE / CMD 65SC02 CMOS CPU (exact Atari Lynx Mikey silicon without Rockwell
    /// `RMB`/`SMB`/`BBR`/`BBS` or WDC `WAI`/`STP`).
    pub const fn new_gte_65sc02() -> Self {
        Self::new(Cpu6502Config::gte_65sc02())
    }

    /// Active silicon variant for this CPU instance.
    #[inline]
    pub const fn variant(&self) -> Cpu6502Variant {
        self.variant
    }

    /// External address-bus bit mask applied to every bus access (`0xFFFF`, or `0x1FFF` on 6507).
    #[inline]
    pub const fn address_mask(&self) -> u16 {
        self.address_mask
    }

    /// Returns whether external hardware `IRQ`/`NMI` pins are active (`false` on MOS 6507).
    #[inline]
    pub const fn interrupts_enabled(&self) -> bool {
        self.interrupts_enabled
    }

    /// Power-on initialization followed by the 7-cycle hardware RESET sequence.
    ///
    /// Leaves `A=0, X=0, Y=0, SP=0xFD, P=0x24, cycles=7` and `PC` loaded from `$FFFC..=$FFFD`
    /// (masked by `self.address_mask`, i.e., `$1FFC..=$1FFD` on MOS 6507).
    pub fn power_on<B: Bus6502>(&mut self, bus: &mut B) {
        self.a = 0;
        self.x = 0;
        self.y = 0;
        self.sp = 0x00;
        self.p = flags::I | flags::U;
        self.cycles = 0;
        self.nmi_line = false;
        self.nmi_pending = false;
        self.irq_line = false;
        self.delayed_irq_i = None;
        self.irq_pending_next = false;
        self.nmi_pending_next = false;
        self.jammed = false;
        self.waiting = false;
        self.stopped = false;
        self.reset(bus);
    }

    /// Execute the 7-cycle hardware RESET sequence.
    ///
    /// Matches MOS 6502 / 2A03 / 6510 / 6507 / SALLY / 65SC02 reset behavior: preserves `A`, `X`,
    /// `Y`, decrements `SP` by 3 via suppressed stack writes (dummy reads), sets `I = 1`, clears
    /// `D` on CMOS `Wdc65SC02`, clears `jammed`/`waiting`/`stopped` and any pending interrupt
    /// latches, routes all reads through `bus_read` (honoring `address_mask`, `HALT`, `RDY`, and
    /// `AEC`), loads `PC` from `$FFFC..=$FFFD`, and adds the elapsed cycles (7 when unstalled).
    pub fn reset<B: Bus6502>(&mut self, bus: &mut B) {
        self.jammed = false;
        self.waiting = false;
        self.stopped = false;
        self.nmi_pending = false;
        self.irq_pending_next = false;
        self.nmi_pending_next = false;
        self.delayed_irq_i = None;
        let mut cyc = exec::StepCtx::default();
        // T0, T1: dummy reads at PC
        let _ = self.bus_read(bus, self.pc, &mut cyc);
        let _ = self.bus_read(bus, self.pc, &mut cyc);
        // T2, T3, T4: 3 suppressed stack pushes (reads) decrementing SP
        let _ = self.bus_read(bus, 0x0100 | u16::from(self.sp), &mut cyc);
        self.sp = self.sp.wrapping_sub(1);
        let _ = self.bus_read(bus, 0x0100 | u16::from(self.sp), &mut cyc);
        self.sp = self.sp.wrapping_sub(1);
        let _ = self.bus_read(bus, 0x0100 | u16::from(self.sp), &mut cyc);
        self.sp = self.sp.wrapping_sub(1);
        self.set_flag(flags::I, true);
        if self.variant.is_cmos() {
            self.set_flag(flags::D, false);
        }
        self.p |= flags::U;
        // T5, T6: fetch reset vector
        let lo = self.bus_read(bus, vectors::RESET, &mut cyc);
        let hi = self.bus_read(bus, vectors::RESET.wrapping_add(1), &mut cyc);
        self.pc = u16::from_le_bytes([lo, hi]);
        // Reset suppresses any pending interrupt edges accrued during the reset sequence.
        self.nmi_pending = false;
        self.irq_pending_next = false;
        self.nmi_pending_next = false;
        self.cycles = self.cycles.wrapping_add(u64::from(cyc.cycles));
    }

    /// Drive the edge-triggered NMI input line (`true` = asserted / active).
    ///
    /// A `false -> true` transition latches a pending NMI when [`Self::interrupts_enabled`] is
    /// `true` (ignored on 28-pin MOS 6507 which has no external NMI pin).
    #[inline]
    pub fn set_nmi_line(&mut self, asserted: bool) {
        if !self.interrupts_enabled {
            return;
        }
        if asserted && !self.nmi_line {
            self.nmi_pending = true;
        }
        self.nmi_line = asserted;
    }

    /// Directly trigger a pending NMI edge (convenience wrapper for pulse-style callers;
    /// ignored on MOS 6507 where [`Self::interrupts_enabled`] is `false`).
    #[inline]
    pub fn trigger_nmi(&mut self) {
        if self.interrupts_enabled {
            self.nmi_pending = true;
        }
    }

    /// Query whether an NMI edge is currently latched and awaiting service.
    #[inline]
    pub const fn nmi_pending(&self) -> bool {
        self.nmi_pending
    }

    /// Query the current state of the NMI input line.
    #[inline]
    pub const fn nmi_line(&self) -> bool {
        self.nmi_line
    }

    /// Drive the level-sensitive IRQ input line (`true` = asserted / active;
    /// ignored on MOS 6507 where [`Self::interrupts_enabled`] is `false`).
    #[inline]
    pub fn set_irq_line(&mut self, asserted: bool) {
        if self.interrupts_enabled {
            self.irq_line = asserted;
        }
    }

    /// Query whether the IRQ input line is currently asserted.
    #[inline]
    pub const fn irq_line(&self) -> bool {
        self.irq_line
    }

    /// Query whether the CPU is halted by an NMOS undocumented `JAM`/`KIL` opcode.
    #[inline]
    pub const fn is_jammed(&self) -> bool {
        self.jammed
    }

    /// Query whether the CPU is waiting inside a WDC 65SC02 `WAI` (`$CB`) instruction.
    #[inline]
    pub const fn is_waiting(&self) -> bool {
        self.waiting
    }

    /// Query whether the CPU is stopped inside a WDC 65SC02 `STP` (`$DB`) instruction.
    #[inline]
    pub const fn is_stopped(&self) -> bool {
        self.stopped
    }

    /// Charge `count` bus-stolen DMA stall cycles (e.g., Atari 7800 MARIA DMA or Atari Lynx
    /// Suzy blitter bursts accounted at an instruction boundary), advancing `self.cycles`,
    /// ticking [`Bus6502::on_cycle`], and polling bus interrupt lines (`poll_nmi_line` /
    /// `poll_irq_line`) once per stolen cycle so edges asserted during DMA are never lost.
    #[inline]
    pub fn stall_cycles<B: Bus6502>(&mut self, bus: &mut B, count: u32) {
        let mut cyc = exec::StepCtx::default();
        for _ in 0..count {
            bus.on_cycle();
            self.sample_bus_interrupts(bus, &mut cyc, false);
        }
        if cyc.saw_irq_poll {
            self.irq_pending_next = cyc.curr_irq_take;
            self.delayed_irq_i = None;
        }
        if cyc.saw_nmi_poll {
            self.nmi_pending_next = cyc.curr_nmi_take;
        }
        self.cycles = self.cycles.wrapping_add(u64::from(count));
    }

    /// Return whether a specific processor status flag bit is set.
    #[inline]
    pub const fn get_flag(&self, mask: u8) -> bool {
        (self.p & mask) != 0
    }

    /// Set or clear a processor status flag bit.
    #[inline]
    pub fn set_flag(&mut self, mask: u8, value: bool) {
        if value {
            self.p |= mask;
        } else {
            self.p &= !mask;
        }
    }

    /// Set the status register while enforcing architectural bit 5 (`U = 1`) and bit 4 (`B = 0`).
    #[inline]
    pub fn set_p(&mut self, val: u8) {
        self.p = (val & !flags::B) | flags::U;
    }

    /// Capture a side-effect-free trace snapshot of the current instruction at `self.pc`.
    pub fn trace_snapshot<B: Bus6502>(&self, bus: &B) -> Cpu6502Trace {
        let mask = self.address_mask;
        let opcode = bus.peek(self.pc & mask);
        let table = opcode_table_for(self.variant);
        let info = &table[usize::from(opcode)];
        let len = info.mode.instruction_len();
        let mut bytes = [0u8; 3];
        bytes[0] = opcode;
        if len >= 2 {
            bytes[1] = bus.peek(self.pc.wrapping_add(1) & mask);
        }
        if len >= 3 {
            bytes[2] = bus.peek(self.pc.wrapping_add(2) & mask);
        }
        Cpu6502Trace {
            pc: self.pc,
            opcode,
            bytes,
            len,
            a: self.a,
            x: self.x,
            y: self.y,
            sp: self.sp,
            p: self.p,
            cycles: self.cycles,
        }
    }

    /// Execute one instruction (or service a pending NMI/IRQ) and return elapsed CPU cycles.
    ///
    /// This is the hot-loop execution entry point: zero dynamic dispatch, zero allocations.
    /// Saturates at `u8::MAX` only if a bus holds `RDY`/`HALT` low for more than 255 cycles in a
    /// single instruction (see [`Cpu6502::step_exact`] for exact `u32` cycle counts; `self.cycles`
    /// always records the exact un-clamped total).
    #[inline]
    pub fn step<B: Bus6502>(&mut self, bus: &mut B) -> u8 {
        self.step_internal(bus).min(u32::from(u8::MAX)) as u8
    }

    /// Execute one instruction (or service a pending NMI/IRQ) and return the exact elapsed CPU
    /// cycle count as `u32` (including any `RDY`/`HALT` stall cycles).
    #[inline]
    pub fn step_exact<B: Bus6502>(&mut self, bus: &mut B) -> u32 {
        self.step_internal(bus)
    }

    /// Capture a pre-execution trace snapshot, execute one step, and return `(cycles, trace)`.
    pub fn step_with_trace<B: Bus6502>(&mut self, bus: &mut B) -> (u8, Cpu6502Trace) {
        let trace = self.trace_snapshot(bus);
        let cyc = self.step_internal(bus).min(u32::from(u8::MAX)) as u8;
        (cyc, trace)
    }

    /// Execute instructions until at least `target_cycles` have elapsed, returning actual cycles run.
    pub fn run_cycles<B: Bus6502>(&mut self, bus: &mut B, target_cycles: u32) -> u32 {
        let mut elapsed = 0u32;
        while elapsed < target_cycles {
            elapsed = elapsed.saturating_add(self.step_internal(bus));
        }
        elapsed
    }

    /// Serialize CPU state into a deterministic 20-byte little-endian snapshot.
    ///
    /// Backward-compatible bit-for-bit with existing NES 2A03 and C64 6510 20-byte snapshots:
    /// bytes `17..=19` and bits `5..=7` of byte `15` remain `0` for `Nmos6502` with full 16-bit
    /// bus and interrupts enabled, while encoding `variant`, `waiting`, `stopped`,
    /// `!interrupts_enabled`, and `address_mask ^ 0xFFFF` for 6507, SALLY, and 65SC02.
    pub fn to_bytes(&self) -> [u8; 20] {
        let mut out = [0u8; 20];
        out[0] = self.a;
        out[1] = self.x;
        out[2] = self.y;
        out[3] = self.sp;
        let pc = self.pc.to_le_bytes();
        out[4] = pc[0];
        out[5] = pc[1];
        out[6] = self.p;
        let cyc = self.cycles.to_le_bytes();
        out[7..15].copy_from_slice(&cyc);
        let mut bits = 0u8;
        if self.decimal_mode {
            bits |= 1 << 0;
        }
        if self.nmi_line {
            bits |= 1 << 1;
        }
        if self.nmi_pending {
            bits |= 1 << 2;
        }
        if self.irq_line {
            bits |= 1 << 3;
        }
        if self.jammed {
            bits |= 1 << 4;
        }
        if self.waiting {
            bits |= 1 << 5;
        }
        if self.stopped {
            bits |= 1 << 6;
        }
        if !self.interrupts_enabled {
            bits |= 1 << 7;
        }
        out[15] = bits;
        let mut ext_flags = match self.delayed_irq_i {
            None => 0u8,
            Some(false) => 1,
            Some(true) => 2,
        };
        if self.irq_pending_next {
            ext_flags |= 1 << 2;
        }
        if self.nmi_pending_next {
            ext_flags |= 1 << 3;
        }
        out[16] = ext_flags;
        out[17] = self.variant as u8;
        let inv_mask = (self.address_mask ^ 0xFFFF).to_le_bytes();
        out[18] = inv_mask[0];
        out[19] = inv_mask[1];
        out
    }

    /// Restore CPU state from a 20-byte snapshot produced by [`Cpu6502::to_bytes`].
    ///
    /// Enforces architectural processor status invariants (`B = 0`, `U = 1`).
    pub fn from_bytes(bytes: &[u8; 20]) -> Self {
        let bits = bytes[15];
        let ext_flags = bytes[16];
        let delayed_irq_i = match ext_flags & 0x03 {
            1 => Some(false),
            2 => Some(true),
            _ => None,
        };
        let variant = Cpu6502Variant::from_u8(bytes[17]).unwrap_or(Cpu6502Variant::Nmos6502);
        let address_mask = u16::from_le_bytes([bytes[18], bytes[19]]) ^ 0xFFFF;
        let mut cyc = [0u8; 8];
        cyc.copy_from_slice(&bytes[7..15]);
        Self {
            a: bytes[0],
            x: bytes[1],
            y: bytes[2],
            sp: bytes[3],
            pc: u16::from_le_bytes([bytes[4], bytes[5]]),
            p: (bytes[6] & !flags::B) | flags::U,
            cycles: u64::from_le_bytes(cyc),
            decimal_mode: (bits & (1 << 0)) != 0,
            variant,
            address_mask,
            interrupts_enabled: (bits & (1 << 7)) == 0,
            nmi_line: (bits & (1 << 1)) != 0,
            nmi_pending: (bits & (1 << 2)) != 0,
            irq_line: (bits & (1 << 3)) != 0,
            jammed: (bits & (1 << 4)) != 0,
            waiting: (bits & (1 << 5)) != 0,
            stopped: (bits & (1 << 6)) != 0,
            irq_pending_next: (ext_flags & (1 << 2)) != 0,
            nmi_pending_next: (ext_flags & (1 << 3)) != 0,
            delayed_irq_i,
        }
    }
}
