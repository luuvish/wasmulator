// SPDX-License-Identifier: MIT
//! Clean-room Sharp SM83 (Game Boy / Game Boy Color) CPU core.
//!
//! Designed for zero dynamic dispatch and zero heap allocation in hot loops:
//! callers implement [`BusSm83`] on their concrete system bus and invoke
//! [`CpuSm83::step`] so the execution loop monomorphizes completely at compile time.
//!
//! # Architecture Highlights
//! - `#![no_std]` (`alloc`, `std`, and `serde` feature flags) and `#![forbid(unsafe_code)]`.
//! - Exact M-cycle timing (`4` T-cycles per M-cycle) at `4.194304 MHz` (DMG / CGB normal)
//!   and `8.388608 MHz` (CGB double-speed via `KEY1`/`STOP`).
//! - Every memory read, memory write, and internal M-cycle ticks [`BusSm83`] in exact
//!   hardware order, matching `SingleStepTests/sm83` bus traces and GB/GBC MMIO timing.
//! - All 256 base opcodes (including the 11 hardware-locking illegal opcodes) and all
//!   256 `CB`-prefixed opcodes, exact `DAA` / `ADD SP, e8` / `LD HL, SP+e8` flags,
//!   `HALT` bug, `EI` 1-instruction delay, `EI; HALT` pending-IRQ return quirk,
//!   `STOP` speed-switch handshake, and 5-M-cycle interrupt dispatch with mid-dispatch
//!   `IE`-push (`$FFFF`) interrupt cancellation/re-prioritization.
//! - Post-boot DMG / DMG0 / MGB / CGB register state helpers and a side-effect-free
//!   SM83 disassembler for `DebugInspector` / TUI integration.

#![no_std]
#![forbid(unsafe_code)]

#[cfg(feature = "alloc")]
extern crate alloc;

#[cfg(feature = "std")]
extern crate std;

mod alu;
pub mod disasm;
mod exec;

pub use disasm::{disassemble_at, disassemble_bytes, DisassembledInstruction, OpcodeSpace};

/// Nominal DMG / CGB normal-speed CPU clock frequency (`4.194304 MHz`).
pub const DMG_CLOCK_HZ: u32 = 4_194_304;

/// CGB double-speed CPU clock frequency (`8.388608 MHz`).
pub const CGB_DOUBLE_SPEED_CLOCK_HZ: u32 = 8_388_608;

/// Number of CPU T-cycles per SM83 machine cycle (M-cycle).
pub const T_CYCLES_PER_M_CYCLE: u8 = 4;

/// Standard CGB oscillator stabilization stall duration during a `KEY1`/`STOP`
/// speed switch (in M-cycles).
pub const CGB_SPEED_SWITCH_M_CYCLES: u16 = 2050;

/// SM83 processor status (`F`) flag bit masks (`ZNHC0000`).
///
/// The lower 4 bits of `F` are hardwired to `0` on SM83 hardware.
pub mod flags {
    /// Zero flag (bit 7).
    pub const Z: u8 = 0x80;
    /// Subtract / BCD negative flag (bit 6).
    pub const N: u8 = 0x40;
    /// Half-Carry flag (bit 5).
    pub const H: u8 = 0x20;
    /// Carry flag (bit 4).
    pub const C: u8 = 0x10;
    /// Mask of all physically implemented upper flag bits (`Z | N | H | C`).
    pub const MASK: u8 = 0xF0;
}

/// Hardware interrupt enable/flag bit indices and masks (`IE` at `$FFFF`, `IF` at `$FF0F`).
pub mod interrupts {
    /// VBlank interrupt bit index (`0`, vector `$0040`).
    pub const VBLANK_BIT: u8 = 0;
    /// LCD STAT interrupt bit index (`1`, vector `$0048`).
    pub const STAT_BIT: u8 = 1;
    /// Timer overflow interrupt bit index (`2`, vector `$0050`).
    pub const TIMER_BIT: u8 = 2;
    /// Serial transfer interrupt bit index (`3`, vector `$0058`).
    pub const SERIAL_BIT: u8 = 3;
    /// Joypad input interrupt bit index (`4`, vector `$0060`).
    pub const JOYPAD_BIT: u8 = 4;

    /// VBlank interrupt bit mask (`0x01`).
    pub const VBLANK: u8 = 1 << VBLANK_BIT;
    /// LCD STAT interrupt bit mask (`0x02`).
    pub const STAT: u8 = 1 << STAT_BIT;
    /// Timer interrupt bit mask (`0x04`).
    pub const TIMER: u8 = 1 << TIMER_BIT;
    /// Serial interrupt bit mask (`0x08`).
    pub const SERIAL: u8 = 1 << SERIAL_BIT;
    /// Joypad interrupt bit mask (`0x10`).
    pub const JOYPAD: u8 = 1 << JOYPAD_BIT;
    /// Mask covering all 5 SM83 hardware interrupt lines (`0x1F`).
    pub const ALL: u8 = 0x1F;

    /// Compute the interrupt vector address for a hardware interrupt bit (`0..=4`).
    #[inline]
    pub const fn vector_for_bit(bit: u8) -> u16 {
        0x0040 + ((bit as u16) << 3)
    }
}

/// Hardware interrupt vector addresses.
pub mod vectors {
    /// Cancelled interrupt dispatch vector (`$0000`, reached when an `IE`-push cancels all IRQs).
    pub const CANCELLED: u16 = 0x0000;
    /// VBlank interrupt vector (`$0040`).
    pub const VBLANK: u16 = 0x0040;
    /// LCD STAT interrupt vector (`$0048`).
    pub const STAT: u16 = 0x0048;
    /// Timer interrupt vector (`$0050`).
    pub const TIMER: u16 = 0x0050;
    /// Serial interrupt vector (`$0058`).
    pub const SERIAL: u16 = 0x0058;
    /// Joypad interrupt vector (`$0060`).
    pub const JOYPAD: u16 = 0x0060;
}

/// Hardware revision / operating profile for post-boot fast-boot initialization.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[repr(u8)]
pub enum HardwareModel {
    /// Original Japanese DMG-0 revision.
    Dmg0 = 0,
    /// Standard Game Boy DMG (DMG-ABC; default monochrome profile).
    #[default]
    Dmg = 1,
    /// Game Boy Pocket / Light (`MGB`).
    Mgb = 2,
    /// Game Boy Color (`CGB`) running a CGB-native / CGB-enhanced cartridge.
    Cgb = 3,
    /// Game Boy Color (`CGB`) running a monochrome cartridge in DMG compatibility mode.
    CgbDmgCompat = 4,
}

impl HardwareModel {
    /// Select [`HardwareModel::Cgb`] or [`HardwareModel::Dmg`] from cartridge header byte `$0143`
    /// (bit 7 set = CGB-enhanced `0x80` or CGB-only `0xC0`).
    #[inline]
    pub const fn from_cgb_flag(cgb_flag: u8) -> Self {
        if (cgb_flag & 0x80) != 0 {
            Self::Cgb
        } else {
            Self::Dmg
        }
    }

    /// Return `true` if this model supports CGB double-speed mode (`KEY1`/`STOP`).
    #[inline]
    pub const fn is_cgb(self) -> bool {
        matches!(self, Self::Cgb | Self::CgbDmgCompat)
    }
}

/// Bus-negotiated outcome of executing the `STOP` (`0x10`) instruction.
///
/// Game Boy `STOP` behavior depends on external hardware registers (`KEY1` at `$FF4D`,
/// joypad `P1` at `$FF00`, `DIV` at `$FF04`, and `IE & IF`). Returning a [`StopOutcome`]
/// from [`BusSm83::on_stop`] lets the system bus implement exact DMG/CGB hardware rules
/// while keeping standalone CPU unit tests and `SingleStepTests/sm83` vectors clean.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum StopOutcome {
    /// Enter `STOP` mode immediately without consuming an extra byte (`PC` remains at `opcode + 1`).
    EnterStop,
    /// Consume/skip the trailing padding byte (`PC += 1`) and enter `STOP` mode.
    EnterStopSkipByte,
    /// Consume/skip the trailing padding byte (`PC += 1`) and enter `HALT` mode instead of `STOP`
    /// (occurs when a joypad button is held with no pending interrupt).
    EnterHaltSkipByte,
    /// Perform a CGB `KEY1` double-speed switch without entering `STOP` mode.
    ///
    /// The CPU stalls for `stall_m_cycles` (standard hardware: [`CGB_SPEED_SWITCH_M_CYCLES`],
    /// ticking [`BusSm83::tick_internal`] each M-cycle) and toggles [`CpuSm83::double_speed`].
    SpeedSwitch {
        /// Advance `PC` past the trailing padding byte (`true` when no interrupt was pending).
        skip_byte: bool,
        /// Number of stabilization stall M-cycles before normal execution resumes.
        stall_m_cycles: u16,
    },
    /// Continue execution immediately without halting or stopping (button held + IRQ pending).
    Continue,
}

/// Static-dispatch Sharp SM83 memory and system bus interface.
///
/// Implementing this trait directly on a concrete Game Boy bus eliminates virtual calls
/// and lets the compiler inline fast memory/MMIO dispatch directly into [`CpuSm83::step`].
///
/// # M-Cycle Contract
/// Every M-cycle (4 CPU T-cycles) executed by [`CpuSm83::step`] invokes **exactly one** of:
/// - [`BusSm83::read_opcode`] (defaults to [`BusSm83::read`]) — M1 opcode fetch (`r-m`)
/// - [`BusSm83::read`] — data/operand memory read (`r-m`)
/// - [`BusSm83::write`] — memory write (`w-m`)
/// - [`BusSm83::tick_internal`] — internal / idle M-cycle with no bus transfer (`---`)
///
/// Concrete GB/GBC system buses advance Timer, APU, PPU, and DMA by 1 M-cycle inside
/// each of `read`, `write`, and `tick_internal`, yielding exact cycle-accurate peripheral
/// synchronization for both DMG normal speed (4 dots/M-cycle) and CGB double speed
/// (2 dots/M-cycle).
pub trait BusSm83 {
    /// Read one byte from the 16-bit address space (consumes 1 M-cycle = 4 T-cycles).
    fn read(&mut self, addr: u16) -> u8;

    /// Write one byte to the 16-bit address space (consumes 1 M-cycle = 4 T-cycles).
    fn write(&mut self, addr: u16, val: u8);

    /// Side-effect-free memory read used by disassemblers, debuggers, and tracing.
    fn peek(&self, addr: u16) -> u8;

    /// Fetch an instruction opcode byte during an M1 cycle (consumes 1 M-cycle = 4 T-cycles).
    ///
    /// Defaults to [`BusSm83::read`]. Override if your bus or tracer distinguishes M1 fetches.
    #[inline]
    fn read_opcode(&mut self, addr: u16) -> u8 {
        self.read(addr)
    }

    /// Advance the bus by one internal / idle M-cycle (4 T-cycles) with no external
    /// memory read or write (`---`).
    #[inline]
    fn tick_internal(&mut self) {}

    /// Query the bitmask of currently pending enabled interrupts (`IE & IF & 0x1F`).
    ///
    /// Bit 0 = VBlank (`$0040`), Bit 1 = STAT (`$0048`), Bit 2 = Timer (`$0050`),
    /// Bit 3 = Serial (`$0058`), Bit 4 = Joypad (`$0060`).
    ///
    /// Called at instruction boundaries, during `HALT`, and **mid-interrupt-dispatch**
    /// immediately after pushing the upper `PC` byte (M3) so writes to `IE` (`$FFFF`)
    /// when `SP == 0x0000` can cancel or re-prioritize the dispatch (`ie_push` quirk).
    #[inline]
    fn pending_interrupts(&self) -> u8 {
        0
    }

    /// Acknowledge (clear) the dispatched interrupt `bit` (`0..=4`) in `IF` (`$FF0F`).
    ///
    /// Not invoked if an `IE`-push cancelled the interrupt mid-dispatch (vector `$0000`).
    #[inline]
    fn acknowledge_interrupt(&mut self, _bit: u8) {}

    /// Notify the bus that the CPU executed `STOP` (`0x10`) and query the resulting action.
    ///
    /// `double_speed` is the CPU's current speed state (`false` = 4.194304 MHz,
    /// `true` = 8.388608 MHz); `pending_irqs` is `self.pending_interrupts() & 0x1F`.
    ///
    /// Defaults to [`StopOutcome::EnterStop`]. A CGB system bus inspects `KEY1` (`$FF4D`),
    /// joypad `P1` (`$FF00`), resets `DIV` (`$FF04`) as required, and returns
    /// [`StopOutcome::SpeedSwitch`] when bit 0 of `KEY1` is armed.
    #[inline]
    fn on_stop(&mut self, _double_speed: bool, _pending_irqs: u8) -> StopOutcome {
        StopOutcome::EnterStop
    }

    /// Query whether an external wake condition (e.g. joypad button low line on `P1`)
    /// releases the CPU from `STOP` mode.
    #[inline]
    fn stop_wake_requested(&self) -> bool {
        false
    }

    /// Notification emitted when a CGB double-speed switch completes and
    /// [`CpuSm83::double_speed`] has transitioned to `new_double_speed`.
    #[inline]
    fn on_speed_changed(&mut self, _new_double_speed: bool) {}

    /// Optional hook fired when the 16-bit Increment/Decrement Unit (IDU) drives `addr`
    /// onto the address bus (`INC/DEC rr`, `LD (HL+/-), A`, `LD A, (HL+/-)`, stack ops).
    ///
    /// Used by DMG-accurate system buses to trigger OAM corruption when `addr` lies in
    /// `$FE00..=$FEFF` during PPU Mode 2. Compiles to nothing when not overridden.
    #[inline]
    fn on_idu_access(&mut self, _addr: u16) {}
}

/// Snapshot of Sharp SM83 CPU state captured immediately before an instruction executes.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CpuSm83Trace {
    /// Program counter before execution.
    pub pc: u16,
    /// Raw encoded instruction bytes (indices `len..3` are 0).
    pub bytes: [u8; 3],
    /// Encoded instruction length in bytes (`1..=3`).
    pub len: u8,
    /// `AF` register pair before execution.
    pub af: u16,
    /// `BC` register pair before execution.
    pub bc: u16,
    /// `DE` register pair before execution.
    pub de: u16,
    /// `HL` register pair before execution.
    pub hl: u16,
    /// Stack pointer before execution.
    pub sp: u16,
    /// Interrupt Master Enable (`IME`) before execution.
    pub ime: bool,
    /// Pending `EI` 1-instruction delay latch before execution.
    pub ei_delay: bool,
    /// Whether the CPU is currently halted (`HALT`).
    pub halted: bool,
    /// Whether the CPU is currently stopped (`STOP`).
    pub stopped: bool,
    /// Whether CGB double-speed mode (`8.388608 MHz`) is active.
    pub double_speed: bool,
    /// Total elapsed CPU T-cycles before execution.
    pub cycles: u64,
}

/// Deterministic fixed-size serialized state length in bytes for [`CpuSm83::to_bytes`].
pub const CPU_SM83_STATE_BYTES: usize = 24;

/// Clean-room Sharp SM83 CPU core.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CpuSm83 {
    /// Accumulator (`A`).
    pub a: u8,
    /// Flags register (`F`: `Z N H C 0 0 0 0`; lower 4 bits are always 0).
    pub f: u8,
    /// General-purpose register `B`.
    pub b: u8,
    /// General-purpose register `C`.
    pub c: u8,
    /// General-purpose register `D`.
    pub d: u8,
    /// General-purpose register `E`.
    pub e: u8,
    /// General-purpose register `H`.
    pub h: u8,
    /// General-purpose register `L`.
    pub l: u8,
    /// 16-bit Stack Pointer (`SP`).
    pub sp: u16,
    /// 16-bit Program Counter (`PC`).
    pub pc: u16,
    /// Interrupt Master Enable flip-flop (`IME`).
    pub ime: bool,
    /// Pending `EI` delay flag: promotes `IME = true` after the following instruction completes.
    pub ei_delay: bool,
    /// True while halted after executing `HALT` (`0x76`) until an enabled interrupt becomes pending.
    pub halted: bool,
    /// True when the DMG/CGB `HALT` bug armed (`IME == 0` with pending interrupt on `HALT`),
    /// suppressing the `PC` increment on the very next opcode fetch.
    pub halt_bug: bool,
    /// True while in low-power `STOP` mode (`0x10`) until a wake event or reset.
    pub stopped: bool,
    /// Active CGB double-speed clock mode (`false` = 4.194304 MHz, `true` = 8.388608 MHz).
    pub double_speed: bool,
    /// Remaining CGB speed-switch oscillator stabilization stall M-cycles (`0` = not switching).
    pub speed_switch_remaining: u16,
    /// True after executing one of the 11 illegal SM83 opcodes that lock the CPU until reset.
    pub jammed: bool,
    /// Total elapsed CPU T-cycles executed (`4 * total_m_cycles`).
    pub cycles: u64,
}

impl Default for CpuSm83 {
    fn default() -> Self {
        Self::new()
    }
}

impl CpuSm83 {
    /// Construct a Sharp SM83 CPU in clean power-on state (`PC = 0x0000`, all registers 0).
    ///
    /// Use this when executing a boot ROM from `$0000`, or call [`CpuSm83::post_boot`]
    /// for Clean-Room Instant Fast-Boot directly to `$0100`.
    pub const fn new() -> Self {
        Self {
            a: 0,
            f: 0,
            b: 0,
            c: 0,
            d: 0,
            e: 0,
            h: 0,
            l: 0,
            sp: 0,
            pc: 0,
            ime: false,
            ei_delay: false,
            halted: false,
            halt_bug: false,
            stopped: false,
            double_speed: false,
            speed_switch_remaining: 0,
            jammed: false,
            cycles: 0,
        }
    }

    /// Construct a Sharp SM83 CPU initialized to exact post-boot-ROM register state
    /// (`PC = 0x0100`, `SP = 0xFFFE`) for the specified [`HardwareModel`].
    pub const fn post_boot(model: HardwareModel) -> Self {
        let (a, f, b, c, d, e, h, l) = match model {
            HardwareModel::Dmg0 => (0x01, 0x00, 0xFF, 0x13, 0x00, 0xC1, 0x84, 0x03),
            HardwareModel::Dmg => (0x01, 0xB0, 0x00, 0x13, 0x00, 0xD8, 0x01, 0x4D),
            HardwareModel::Mgb => (0xFF, 0xB0, 0x00, 0x13, 0x00, 0xD8, 0x01, 0x4D),
            HardwareModel::Cgb => (0x11, 0x80, 0x00, 0x00, 0xFF, 0x56, 0x00, 0x0D),
            HardwareModel::CgbDmgCompat => (0x11, 0x80, 0x00, 0x00, 0x00, 0x08, 0x00, 0x7C),
        };
        Self {
            a,
            f,
            b,
            c,
            d,
            e,
            h,
            l,
            sp: 0xFFFE,
            pc: 0x0100,
            ime: false,
            ei_delay: false,
            halted: false,
            halt_bug: false,
            stopped: false,
            double_speed: false,
            speed_switch_remaining: 0,
            jammed: false,
            cycles: 0,
        }
    }

    /// Construct a DMG (or MGB) post-boot CPU with header-checksum-dependent `F` flags.
    ///
    /// On DMG/MGB boot ROM exit, `F` is `$B0` (`Z=1, H=1, C=1`) when cartridge header
    /// checksum (`$014D`) is nonzero, and `$80` (`Z=1, H=0, C=0`) when `$014D == 0x00`.
    pub const fn post_boot_dmg_with_checksum(model: HardwareModel, header_checksum: u8) -> Self {
        let mut cpu = Self::post_boot(model);
        if matches!(model, HardwareModel::Dmg | HardwareModel::Mgb) {
            cpu.f = if header_checksum == 0 { 0x80 } else { 0xB0 };
        }
        cpu
    }

    /// Convenience constructor for standard DMG post-boot fast-boot state (`AF=$01B0`).
    #[inline]
    pub const fn new_dmg_post_boot() -> Self {
        Self::post_boot(HardwareModel::Dmg)
    }

    /// Convenience constructor for CGB post-boot fast-boot state (`AF=$1180`).
    #[inline]
    pub const fn new_cgb_post_boot() -> Self {
        Self::post_boot(HardwareModel::Cgb)
    }

    /// Cold power-on reset to `$0000` (clears all registers, latches, and cycle counter).
    pub fn power_on(&mut self) {
        *self = Self::new();
    }

    /// Reset directly to clean-room post-boot state for `model` (clears cycle counter).
    pub fn reset_post_boot(&mut self, model: HardwareModel) {
        *self = Self::post_boot(model);
    }

    // ---- Clock & speed helpers ----

    /// Return the active CPU clock frequency in Hz (`4_194_304` normal, `8_388_608` CGB double-speed).
    #[inline]
    pub const fn clock_hz(&self) -> u32 {
        if self.double_speed {
            CGB_DOUBLE_SPEED_CLOCK_HZ
        } else {
            DMG_CLOCK_HZ
        }
    }

    /// Return how many 4.194304 MHz PPU dot clocks correspond to 1 CPU M-cycle
    /// (`4` in normal speed, `2` in CGB double-speed).
    #[inline]
    pub const fn dot_cycles_per_m_cycle(&self) -> u8 {
        if self.double_speed {
            2
        } else {
            4
        }
    }

    /// Return total elapsed CPU machine cycles (`cycles / 4`).
    #[inline]
    pub const fn m_cycles(&self) -> u64 {
        self.cycles / 4
    }

    /// Query whether a CGB double-speed switch stabilization stall is currently in progress.
    #[inline]
    pub const fn is_switching_speed(&self) -> bool {
        self.speed_switch_remaining > 0
    }

    // ---- 16-bit register pair accessors ----

    /// Read the 16-bit `AF` register pair (lower 4 bits of `F` always read as 0).
    #[inline]
    pub const fn af(&self) -> u16 {
        u16::from_be_bytes([self.a, self.f & flags::MASK])
    }

    /// Write the 16-bit `AF` register pair (lower 4 bits of `F` are masked to 0).
    #[inline]
    pub fn set_af(&mut self, val: u16) {
        let [hi, lo] = val.to_be_bytes();
        self.a = hi;
        self.f = lo & flags::MASK;
    }

    /// Write `F`, masking off the hardwired-zero lower 4 bits.
    #[inline]
    pub fn set_f(&mut self, val: u8) {
        self.f = val & flags::MASK;
    }

    /// Read the 16-bit `BC` register pair.
    #[inline]
    pub const fn bc(&self) -> u16 {
        u16::from_be_bytes([self.b, self.c])
    }

    /// Write the 16-bit `BC` register pair.
    #[inline]
    pub fn set_bc(&mut self, val: u16) {
        let [hi, lo] = val.to_be_bytes();
        self.b = hi;
        self.c = lo;
    }

    /// Read the 16-bit `DE` register pair.
    #[inline]
    pub const fn de(&self) -> u16 {
        u16::from_be_bytes([self.d, self.e])
    }

    /// Write the 16-bit `DE` register pair.
    #[inline]
    pub fn set_de(&mut self, val: u16) {
        let [hi, lo] = val.to_be_bytes();
        self.d = hi;
        self.e = lo;
    }

    /// Read the 16-bit `HL` register pair.
    #[inline]
    pub const fn hl(&self) -> u16 {
        u16::from_be_bytes([self.h, self.l])
    }

    /// Write the 16-bit `HL` register pair.
    #[inline]
    pub fn set_hl(&mut self, val: u16) {
        let [hi, lo] = val.to_be_bytes();
        self.h = hi;
        self.l = lo;
    }

    // ---- Flag helpers ----

    /// Return whether a specific flag mask in `F` is set.
    #[inline]
    pub const fn get_flag(&self, mask: u8) -> bool {
        (self.f & mask) != 0
    }

    /// Set or clear a specific flag mask in `F` (lower 4 bits always remain 0).
    #[inline]
    pub fn set_flag(&mut self, mask: u8, value: bool) {
        if value {
            self.f = (self.f | mask) & flags::MASK;
        } else {
            self.f &= !mask;
        }
    }

    /// Query whether the CPU is currently halted (`HALT`).
    #[inline]
    pub const fn is_halted(&self) -> bool {
        self.halted
    }

    /// Query whether the CPU is currently stopped (`STOP`).
    #[inline]
    pub const fn is_stopped(&self) -> bool {
        self.stopped
    }

    /// Query whether the CPU is locked up after executing an illegal opcode.
    #[inline]
    pub const fn is_jammed(&self) -> bool {
        self.jammed
    }

    // ---- Execution & tracing ----

    /// Capture a side-effect-free trace snapshot of the current instruction at `self.pc`.
    pub fn trace_snapshot<B: BusSm83>(&self, bus: &B) -> CpuSm83Trace {
        let dis = disassemble_at(bus, self.pc);
        CpuSm83Trace {
            pc: self.pc,
            bytes: dis.bytes,
            len: dis.len,
            af: self.af(),
            bc: self.bc(),
            de: self.de(),
            hl: self.hl(),
            sp: self.sp,
            ime: self.ime,
            ei_delay: self.ei_delay,
            halted: self.halted,
            stopped: self.stopped,
            double_speed: self.double_speed,
            cycles: self.cycles,
        }
    }

    /// Execute one instruction (or service a 5-M-cycle interrupt, or tick 1 M-cycle while
    /// halted/stopped/speed-switching/jammed) and return elapsed CPU **T-cycles**
    /// (always a multiple of 4: `4, 8, 12, 16, 20, 24`).
    ///
    /// Hot-loop execution entry point: zero dynamic dispatch, zero heap allocations.
    #[inline]
    pub fn step<B: BusSm83>(&mut self, bus: &mut B) -> u8 {
        self.step_m_cycles(bus) * T_CYCLES_PER_M_CYCLE
    }

    /// Execute one step and return elapsed **M-cycles** (`1..=6`).
    #[inline]
    pub fn step_m_cycles<B: BusSm83>(&mut self, bus: &mut B) -> u8 {
        self.step_internal(bus)
    }

    /// Capture a pre-execution trace snapshot, execute one step, and return `(t_cycles, trace)`.
    pub fn step_with_trace<B: BusSm83>(&mut self, bus: &mut B) -> (u8, CpuSm83Trace) {
        let trace = self.trace_snapshot(bus);
        let t_cycles = self.step(bus);
        (t_cycles, trace)
    }

    /// Execute steps until at least `target_t_cycles` CPU T-cycles have elapsed,
    /// returning the actual T-cycles executed.
    pub fn run_cycles<B: BusSm83>(&mut self, bus: &mut B, target_t_cycles: u32) -> u32 {
        let mut elapsed = 0u32;
        while elapsed < target_t_cycles {
            elapsed += u32::from(self.step(bus));
        }
        elapsed
    }

    // ---- Deterministic SaveState binary serialization ----

    /// Serialize complete CPU state into a deterministic 24-byte little-endian snapshot.
    pub fn to_bytes(&self) -> [u8; CPU_SM83_STATE_BYTES] {
        let mut out = [0u8; CPU_SM83_STATE_BYTES];
        out[0] = self.a;
        out[1] = self.f & flags::MASK;
        out[2] = self.b;
        out[3] = self.c;
        out[4] = self.d;
        out[5] = self.e;
        out[6] = self.h;
        out[7] = self.l;
        out[8..10].copy_from_slice(&self.sp.to_le_bytes());
        out[10..12].copy_from_slice(&self.pc.to_le_bytes());
        out[12..20].copy_from_slice(&self.cycles.to_le_bytes());
        out[20..22].copy_from_slice(&self.speed_switch_remaining.to_le_bytes());
        let mut bits = 0u8;
        if self.ime {
            bits |= 1 << 0;
        }
        if self.ei_delay {
            bits |= 1 << 1;
        }
        if self.halted {
            bits |= 1 << 2;
        }
        if self.halt_bug {
            bits |= 1 << 3;
        }
        if self.stopped {
            bits |= 1 << 4;
        }
        if self.double_speed {
            bits |= 1 << 5;
        }
        if self.jammed {
            bits |= 1 << 6;
        }
        out[22] = bits;
        out[23] = 0;
        out
    }

    /// Restore complete CPU state from a 24-byte snapshot produced by [`CpuSm83::to_bytes`].
    pub fn from_bytes(bytes: &[u8; CPU_SM83_STATE_BYTES]) -> Self {
        let mut cyc = [0u8; 8];
        cyc.copy_from_slice(&bytes[12..20]);
        let bits = bytes[22];
        Self {
            a: bytes[0],
            f: bytes[1] & flags::MASK,
            b: bytes[2],
            c: bytes[3],
            d: bytes[4],
            e: bytes[5],
            h: bytes[6],
            l: bytes[7],
            sp: u16::from_le_bytes([bytes[8], bytes[9]]),
            pc: u16::from_le_bytes([bytes[10], bytes[11]]),
            cycles: u64::from_le_bytes(cyc),
            speed_switch_remaining: u16::from_le_bytes([bytes[20], bytes[21]]),
            ime: (bits & (1 << 0)) != 0,
            ei_delay: (bits & (1 << 1)) != 0,
            halted: (bits & (1 << 2)) != 0,
            halt_bug: (bits & (1 << 3)) != 0,
            stopped: (bits & (1 << 4)) != 0,
            double_speed: (bits & (1 << 5)) != 0,
            jammed: (bits & (1 << 6)) != 0,
        }
    }
}
