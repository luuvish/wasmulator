// SPDX-License-Identifier: MIT
//! Mega-CD Gate Array IPC, Memory Arbitration, Sub-CPU Timers & Level 1–6 Interrupt Controller:
//! - Main 68k Gate Array (`$A12000..=$A1203F`): Sub Reset/BusReq (`SRES`/`SBRQ`), `IFL2` (`INT2`),
//!   PRG-RAM Write-Protect (`WP`) & `128 KiB` Bank Select (`BK1:BK0`), Word RAM `2M`/`1M` handoff
//!   (`DMNA`/`RET`), writable BIOS `HINT` vector (`$A12006` -> `$000072`), CDC host read, 12-bit
//!   Stopwatch, and `COMFLAGS` / `COMCMD0..7` / `COMSTAT0..7` mailboxes.
//! - Sub 68k Gate Array (`$FF8000..=$FF81FF`): LEDs, Word RAM `MODE`/`PM`/`RET`, CDC regs/DMA,
//!   12-bit Stopwatch (writable reset), programmable `INT3` Timer (`$FF8030`), Level 1–6 IRQ mask
//!   (`$FF8032`: `INT1 GFX`, `INT2 MDINT`, `INT3 TIMER`, `INT4 CDD`, `INT5 CDC`, `INT6 SUBCODE`),
//!   CDD serial regs & fader, Font Color Expansion, ASIC Stamp Blitter, and Subcode buffer.

use serde::{Deserialize, Serialize};

use crate::asic::PriorityMode;
use crate::profile::{MCD_TIMER_PRESCALER_CYCLES, MCD_WORD_RAM_BANK_BYTES};

/// Sub-CPU Level 1–6 IRQ bit masks in `$FF8032` (`IRQ_MASK`) and pending latch.
pub mod sub_irq {
    /// Level 1 (`bit 1`): ASIC Affine Graphics completion (`GFX`).
    pub const GFX: u8 = 1 << 1;
    /// Level 2 (`bit 2`): Main 68k → Sub 68k interrupt (`MDINT` / `IFL2`).
    pub const MDINT: u8 = 1 << 2;
    /// Level 3 (`bit 3`): Programmable Sub-CPU Timer (`TIMER`).
    pub const TIMER: u8 = 1 << 3;
    /// Level 4 (`bit 4`): CDD 75 Hz drive controller interrupt (`CDD`).
    pub const CDD: u8 = 1 << 4;
    /// Level 5 (`bit 5`): Sanyo LC89510 CDC decode / DMA interrupt (`CDC`).
    pub const CDC: u8 = 1 << 5;
    /// Level 6 (`bit 6`): Subcode buffer ready interrupt (`SUBCODE`).
    pub const SUBCODE: u8 = 1 << 6;
    /// Mask of all 6 valid Sub-CPU IRQ bits (`bits 6..1`).
    pub const ALL_MASK: u8 = GFX | MDINT | TIMER | CDD | CDC | SUBCODE;
}

/// Gate Array IPC, memory control, stopwatch, programmable timer, and Sub-CPU IRQ state.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct McdGateArray {
    // ---- Sub-CPU Reset & Bus Request (`$A12000`) ----
    /// `SRES` (`$A12000` bit 0): `true` = Sub 68k running, `false` = Sub 68k held in reset.
    pub sub_reset_released: bool,
    /// `SBRQ` (`$A12000` bit 1): `true` = Main 68k owns Sub PRG-RAM bus (Sub 68k halted).
    pub sub_bus_req: bool,
    /// Edge strobe raised on `SRES` `0 -> 1` transition so `McdMachine` resets Sub `CpuM68k`.
    pub sub_reset_strobe: bool,
    /// Front-panel LED control byte (`$FF8000` high byte: bit 1 = Green, bit 0 = Red).
    pub led_ctrl: u8,

    // ---- PRG-RAM Write Protect & Banking (`$A12002` / `$FF8002`) ----
    /// PRG-RAM write-protect count (`0..=255`, protects bytes `0..(wp * 512)` from Sub writes).
    pub prg_wp: u8,
    /// Active `128 KiB` PRG-RAM bank (`0..=3`) mapped into Main 68k `$020000..=$03FFFF`.
    pub prg_bank: u8,

    // ---- Shared Word RAM `2M` / `1M` Arbitration (`$A12002` / `$FF8002`) ----
    /// `false` = `2M` Mode (single `256 KiB` bank), `true` = `1M` Mode (dual `128 KiB` banks).
    pub word_ram_1m: bool,
    /// Pending `1M -> 2M` switch requested by Sub (`MODE=0, RET=0`) awaiting Main `DMNA=1`.
    pub pending_2m_switch: bool,
    /// `DMNA` bit: in `2M` mode `true` means Main handed Word RAM to Sub; in `1M` mode `true`
    /// indicates a bank swap or `1M -> 2M` switch request is latched.
    pub dmna: bool,
    /// `RET` bit:
    /// - In `2M` mode: `true` = Main owns all `256 KiB`, `false` = Sub owns all `256 KiB`.
    /// - In `1M` mode: `false` = Main owns Bank 0 / Sub owns Bank 1; `true` = Main owns Bank 1 / Sub owns Bank 0.
    pub ret: bool,
    /// Word RAM Priority Mode (`$FF8003` bits `4..3`).
    pub priority_mode: PriorityMode,

    // ---- Main BIOS `HINT` Vector Override (`$A12006`) ----
    /// Low 16 bits of Main 68k Level 4 H-Interrupt vector (`$000072..=$000073` in BIOS window).
    pub hint_vector: u16,

    // ---- Communication Mailboxes (`$A1200E..=$A1202F` / `$FF800E..=$FF802F`) ----
    /// Main-writable communication flag byte (`$A1200E` / `$FF800E`).
    pub com_flag_main: u8,
    /// Sub-writable communication flag byte (`$A1200F` / `$FF800F`).
    pub com_flag_sub: u8,
    /// 8 × 16-bit Main → Sub command words (`COMCMD0..7`).
    pub com_cmd: [u16; 8],
    /// 8 × 16-bit Sub → Main status words (`COMSTAT0..7`).
    pub com_stat: [u16; 8],
    /// Tight-sync yield hint set when Main writes a Gate Array IPC register.
    pub comm_yield_hint: bool,

    // ---- 12-Bit Stopwatch & Programmable Sub Timer (`$FF800C`, `$FF8030`) ----
    /// 12-bit free-running stopwatch counter (`0..=0x0FFF`, increments every `384` Sub cycles).
    pub stopwatch: u16,
    /// Sub-CPU cycle accumulator for the `384`-cycle Stopwatch & Timer prescaler.
    pub prescaler_accum: u32,
    /// Programmable Sub Timer reload value (`$FF8030`, `0` = disabled, `1..=255`).
    pub timer_reload: u8,
    /// Live programmable Sub Timer countdown value.
    pub timer_counter: u8,

    // ---- Sub-CPU Level 1–6 Interrupt Controller (`$FF8032`) ----
    /// Enabled Sub-CPU IRQ mask (`bits 6..1`).
    pub irq_mask: u8,
    /// Latched pending Sub-CPU IRQ bits (`bits 6..1`).
    pub irq_pending: u8,
}

impl Default for McdGateArray {
    fn default() -> Self {
        Self::new()
    }
}

impl McdGateArray {
    pub fn new() -> Self {
        Self {
            sub_reset_released: false,
            sub_bus_req: true,
            sub_reset_strobe: true,
            led_ctrl: 0,
            prg_wp: 0,
            prg_bank: 0,
            word_ram_1m: false,
            pending_2m_switch: false,
            dmna: false,
            ret: true, // Power-on default: 2M mode owned by Main 68k (`RET = 1`)
            priority_mode: PriorityMode::Off,
            hint_vector: 0xFFFF,
            com_flag_main: 0,
            com_flag_sub: 0,
            com_cmd: [0; 8],
            com_stat: [0; 8],
            comm_yield_hint: false,
            stopwatch: 0,
            prescaler_accum: 0,
            timer_reload: 0,
            timer_counter: 0,
            irq_mask: 0,
            irq_pending: 0,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// True when the Sub 68000 is allowed to execute instructions (`SRES = 1` and `SBRQ = 0`).
    #[inline]
    pub const fn sub_can_run(&self) -> bool {
        self.sub_reset_released && !self.sub_bus_req
    }

    /// True when the Main 68000 can read/write the active `128 KiB` PRG-RAM window at
    /// `$020000..=$03FFFF` (`SBRQ = 1` or Sub held in reset).
    #[inline]
    pub const fn main_owns_prg_window(&self) -> bool {
        self.sub_bus_req || !self.sub_reset_released
    }

    /// Number of bytes from PRG-RAM `$000000` protected against Sub-CPU writes (`WP * 512`).
    #[inline]
    pub const fn prg_write_protect_bytes(&self) -> u32 {
        (self.prg_wp as u32) << 9
    }

    /// True when Main 68k owns Word RAM in `2M` mode (in `1M` mode Main always owns one bank).
    #[inline]
    pub const fn main_owns_word_ram_2m(&self) -> bool {
        !self.word_ram_1m && self.ret
    }

    /// True when Sub 68k owns Word RAM in `2M` mode.
    #[inline]
    pub const fn sub_owns_word_ram_2m(&self) -> bool {
        !self.word_ram_1m && !self.ret
    }

    /// Byte offset (`0` or `0x20000`) of Main 68k's active `128 KiB` Word RAM bank in `1M` mode.
    #[inline]
    pub const fn main_1m_bank_offset(&self) -> usize {
        if self.ret {
            MCD_WORD_RAM_BANK_BYTES
        } else {
            0
        }
    }

    /// Byte offset (`0` or `0x20000`) of Sub 68k's active `128 KiB` Word RAM bank in `1M` mode.
    #[inline]
    pub const fn sub_1m_bank_offset(&self) -> usize {
        if self.ret {
            0
        } else {
            MCD_WORD_RAM_BANK_BYTES
        }
    }

    // ---- Main 68k Gate Array Registers (`$A12000`..`$A12003`) ----

    /// Reads Main `$A12000` (`RESET / BUSREQ / INT2`).
    #[inline]
    pub const fn read_main_ctrl16(&self) -> u16 {
        let ien2 = if (self.irq_mask & sub_irq::MDINT) != 0 {
            0x8000
        } else {
            0
        };
        let ifl2 = if (self.irq_pending & sub_irq::MDINT) != 0 {
            0x0100
        } else {
            0
        };
        let sbrq = if self.sub_bus_req { 0x0002 } else { 0 };
        let sres = if self.sub_reset_released { 0x0001 } else { 0 };
        ien2 | ifl2 | sbrq | sres
    }

    /// Writes Main `$A12000` (even byte = `IFL2`, odd byte = `SBRQ` / `SRES`).
    pub fn write_main_ctrl_hi(&mut self, val: u8) {
        // Real hardware gates `IFL2` on `IEN2` (`$FF8033` bit 2): ignored when `IEN2 == 0`.
        if (val & 0x01) != 0 && (self.irq_mask & sub_irq::MDINT) != 0 {
            self.raise_sub_irq(sub_irq::MDINT);
            self.comm_yield_hint = true;
        }
    }

    pub fn write_main_ctrl_lo(&mut self, val: u8) {
        let next_sres = (val & 0x01) != 0;
        let next_sbrq = (val & 0x02) != 0;
        // Latch Sub 68k reset strobe whenever `!SRES` (executed only once `SRES=1 && SBRQ=0`).
        if !next_sres || !self.sub_reset_released {
            self.sub_reset_strobe = true;
        }
        self.sub_reset_released = next_sres;
        self.sub_bus_req = next_sbrq;
        self.comm_yield_hint = true;
    }

    /// Reads Main `$A12002` (`WP | BK | MODE | DMNA | RET`).
    #[inline]
    pub const fn read_main_mem_mode16(&self) -> u16 {
        let hi = (self.prg_wp as u16) << 8;
        let lo = (((self.prg_bank & 0x03) as u16) << 6)
            | if self.word_ram_1m { 0x0004 } else { 0 }
            | if self.dmna { 0x0002 } else { 0 }
            | if self.ret { 0x0001 } else { 0 };
        hi | lo
    }

    /// Writes Main `$A12002` high byte (`WP`).
    #[inline]
    pub fn write_main_wp(&mut self, val: u8) {
        self.prg_wp = val;
    }

    /// Writes Main `$A12003` low byte (`BK1:BK0` and `DMNA`).
    pub fn write_main_mem_mode_lo(&mut self, val: u8) {
        self.prg_bank = (val >> 6) & 0x03;
        if (val & 0x02) != 0 {
            if !self.word_ram_1m {
                // 2M Mode: Main writing `DMNA = 1` transfers Word RAM ownership to Sub 68k!
                self.dmna = true;
                self.ret = false;
            } else if self.pending_2m_switch {
                // Complete pending `1M -> 2M` switch requested by Sub (`MODE=0, RET=0`)!
                self.word_ram_1m = false;
                self.pending_2m_switch = false;
                self.ret = false;
                self.dmna = true;
            } else {
                // 1M Mode: Main writing `DMNA = 1` latches bank-swap request for Sub 68k.
                self.dmna = true;
            }
            self.comm_yield_hint = true;
        }
    }

    // ---- Sub 68k Gate Array Registers (`$FF8000`..`$FF8003`, `$FF8030..$FF8033`) ----

    /// Reads Sub `$FF8000` (`LED_CTRL | VERSION | RES0`).
    #[inline]
    pub const fn read_sub_ctrl16(&self) -> u16 {
        // Bit 0 (`RES0`) always reads `1` once peripheral reset completes.
        ((self.led_ctrl as u16) << 8) | 0x0001
    }

    /// Reads Sub `$FF8002` (`WP | PM | MODE | DMNA | RET`).
    #[inline]
    pub const fn read_sub_mem_mode16(&self) -> u16 {
        let hi = (self.prg_wp as u16) << 8;
        let lo = (((self.priority_mode as u8 & 0x03) as u16) << 3)
            | if self.word_ram_1m { 0x0004 } else { 0 }
            | if self.dmna { 0x0002 } else { 0 }
            | if self.ret { 0x0001 } else { 0 };
        hi | lo
    }

    /// Writes Sub `$FF8003` low byte (`PM1:PM0`, `MODE`, `RET`).
    pub fn write_sub_mem_mode_lo(&mut self, val: u8) {
        self.priority_mode = PriorityMode::from_bits((val >> 3) & 0x03);
        let next_1m = (val & 0x04) != 0;
        let req_ret = (val & 0x01) != 0;

        if next_1m != self.word_ram_1m {
            if next_1m {
                // Entering 1M Mode: Sub selects bank via `RET`; clear pending `DMNA`.
                self.word_ram_1m = true;
                self.pending_2m_switch = false;
                self.ret = req_ret;
                self.dmna = false;
            } else if req_ret {
                // Returning to 2M Mode with `RET = 1`: immediately gives full 2M Word RAM to Main.
                self.word_ram_1m = false;
                self.pending_2m_switch = false;
                self.ret = true;
                self.dmna = false;
            } else {
                // Returning to 2M Mode with `RET = 0`: stay in 1M mode and set `DMNA = 1` until
                // Main relinquishes its 1M bank by writing `DMNA = 1` to `$A12003`.
                self.pending_2m_switch = true;
                self.dmna = true;
            }
        } else if !self.word_ram_1m {
            // 2M Mode: Sub writing `RET = 1` returns Word RAM to Main 68k (`DMNA = 0`).
            if req_ret {
                self.ret = true;
                self.dmna = false;
            }
        } else {
            // 1M Mode: Sub stays in 1M (canceling any pending 2M request); changing `RET`
            // atomically swaps Bank 0 <-> Bank 1 between CPUs and clears `DMNA`.
            self.pending_2m_switch = false;
            if req_ret != self.ret {
                self.ret = req_ret;
                self.dmna = false;
            }
        }
    }

    /// Writes `$FF8030` / `$FF8031` (`INT_TIMER` reload value).
    pub fn write_timer_reload(&mut self, val: u8) {
        self.timer_reload = val;
        self.timer_counter = val;
    }

    /// Writes `$FF8032` / `$FF8033` (`IRQ_MASK` bits `6..1`), clearing disabled pending bits.
    pub fn write_irq_mask(&mut self, val: u8) {
        self.irq_mask = val & sub_irq::ALL_MASK;
        self.irq_pending &= self.irq_mask;
    }

    /// Asserts a Sub-CPU IRQ bit (`sub_irq::*`).
    #[inline]
    pub fn raise_sub_irq(&mut self, mask: u8) {
        self.irq_pending |= mask & sub_irq::ALL_MASK;
    }

    /// Clears a Sub-CPU IRQ bit (`sub_irq::*`).
    #[inline]
    pub fn clear_sub_irq(&mut self, mask: u8) {
        self.irq_pending &= !(mask & sub_irq::ALL_MASK);
    }

    /// Returns the highest currently asserted and unmasked Sub-CPU interrupt level (`0..=6`).
    #[inline]
    pub const fn sub_irq_level(&self) -> u8 {
        let active = self.irq_pending & self.irq_mask & sub_irq::ALL_MASK;
        if (active & sub_irq::SUBCODE) != 0 {
            6
        } else if (active & sub_irq::CDC) != 0 {
            5
        } else if (active & sub_irq::CDD) != 0 {
            4
        } else if (active & sub_irq::TIMER) != 0 {
            3
        } else if (active & sub_irq::MDINT) != 0 {
            2
        } else if (active & sub_irq::GFX) != 0 {
            1
        } else {
            0
        }
    }

    /// Acknowledges Sub-CPU interrupt `level` (`1..=6`), clearing its pending edge latch.
    #[inline]
    pub fn ack_sub_irq(&mut self, level: u8) {
        if (1..=6).contains(&level) {
            self.irq_pending &= !(1u8 << level);
        }
    }

    /// Advances the 12-bit Stopwatch and programmable `INT3` Sub Timer by `sub_cycles` (`12.5 MHz`).
    pub fn tick_timers(&mut self, sub_cycles: u32) {
        self.prescaler_accum = self.prescaler_accum.saturating_add(sub_cycles);
        while self.prescaler_accum >= MCD_TIMER_PRESCALER_CYCLES {
            self.prescaler_accum -= MCD_TIMER_PRESCALER_CYCLES;
            self.stopwatch = (self.stopwatch.wrapping_add(1)) & 0x0FFF;

            if self.timer_reload != 0 {
                // Real hardware fires `INT3` on `0 -> reload` underflow (`(N + 1) * 384` Sub cycles).
                if self.timer_counter == 0 {
                    self.timer_counter = self.timer_reload;
                    self.raise_sub_irq(sub_irq::TIMER);
                } else {
                    self.timer_counter -= 1;
                }
            }
        }
    }
}
