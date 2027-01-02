// SPDX-License-Identifier: MIT
//! Dual MOS 8520 Complex Interface Adapter (`CIAA` `$BFE001` -> Level 2 `PORTS`,
//! `CIAB` `$BFD000` -> Level 6 `EXTER`) and Amiga serial keyboard handshake controller.
//!
//! - Cycle-accurate 16-bit Timers A & B (continuous, one-shot, and Timer B cascaded on Timer A underflow)
//! - Authentic 24-bit **binary** (non-BCD) TOD counters (VSync-clocked on CIAA, HSync-clocked on CIAB)
//!   with read-latch (`TODHI` latches, `TODLO` releases), write-halt, and 24-bit `ALARM` IRQ
//! - `CIAA` serial keyboard (`SDR` + `ICR bit 3 SP` IRQ + `CRA bit 6 SPMODE` handshake) fed from
//!   `InputFrame.keyboard_matrix[0..13]` (`row = sc >> 3`, `col = sc & 7`, rawkeys `$00..=$67`)
//! - `CIAA` `PRA bit 0` (`OVL` Kickstart ROM overlay) and `PRA bit 1` (power-LED low-pass filter)
//! - `CIAB` `PRB` floppy motor/select/step/dir/side signals and `ICR bit 4 FLG` disk index pulse.

use serde::{Deserialize, Serialize};

/// Number of active Amiga keyboard matrix rows (`$00..=$67` -> rows `0..13`).
pub const AMIGA_KBD_ROWS: usize = 13;
/// Maximum valid Amiga rawkey scan code (`$67` = Right Amiga).
pub const AMIGA_MAX_RAWKEY: u8 = 0x67;
/// Fixed ring-buffer capacity for queued serial keyboard scan codes (zero heap alloc).
const KBD_FIFO_CAP: usize = 32;

/// CIA 8520 Interrupt Control Register (`ICR`) bit masks.
pub mod icr {
    /// Timer A underflow.
    pub const TA: u8 = 1 << 0;
    /// Timer B underflow.
    pub const TB: u8 = 1 << 1;
    /// 24-bit TOD Alarm match.
    pub const ALRM: u8 = 1 << 2;
    /// Serial Port (`SDR`) transfer complete.
    pub const SP: u8 = 1 << 3;
    /// External `/FLAG` edge (Centronics / Floppy `/INDEX`).
    pub const FLG: u8 = 1 << 4;
    /// Composite Interrupt Request bit (bit 7 on read; set/clear selector on write).
    pub const IR: u8 = 1 << 7;
    /// All 5 maskable interrupt source bits.
    pub const MASK_ALL: u8 = 0x1F;
}

/// Complete serializable MOS 8520 CIA state.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Cia8520 {
    pub pra: u8,
    pub prb: u8,
    pub ddra: u8,
    pub ddrb: u8,

    /// Timer A current 16-bit counter & 16-bit reload latch.
    pub ta: u16,
    pub ta_latch: u16,
    /// Timer B current 16-bit counter & 16-bit reload latch.
    pub tb: u16,
    pub tb_latch: u16,

    /// 24-bit binary Time-of-Day counter, read latch, and alarm comparator.
    pub tod: u32,
    pub tod_latch: u32,
    pub tod_alarm: u32,
    pub tod_latched: bool,
    pub tod_stopped: bool,

    /// 8-bit serial shift register (`SDR`).
    pub sdr: u8,
    /// Remaining Timer A underflows (16 = 8 bits) for active `SPMODE=1` serial output (`0` = idle).
    pub sp_out_shifts: u8,
    /// Pending interrupt flags (`bits 0..4`).
    pub icr_data: u8,
    /// Enabled interrupt mask (`bits 0..4`).
    pub icr_mask: u8,
    /// Control Register A (`$E`).
    pub cra: u8,
    /// Control Register B (`$F`).
    pub crb: u8,
}

impl Default for Cia8520 {
    fn default() -> Self {
        Self::new_ciaa()
    }
}

impl Cia8520 {
    /// Creates a power-on `CIAA` matching real MOS 8520 reset (`DDRA = 0x00, PRA = 0x00`).
    /// External pull-up resistors pull inputs high (`OVL` bit 0 = 1 -> Kickstart overlay active,
    /// `/LED` bit 1 = 1 -> dim/filter OFF until Kickstart configures `DDRA`).
    pub fn new_ciaa() -> Self {
        Self {
            pra: 0x00,
            prb: 0xFF,
            ddra: 0x00,
            ddrb: 0x00,
            ta: 0xFFFF,
            ta_latch: 0xFFFF,
            tb: 0xFFFF,
            tb_latch: 0xFFFF,
            tod: 0,
            tod_latch: 0,
            tod_alarm: 0,
            tod_latched: false,
            tod_stopped: false,
            sdr: 0xFF,
            sp_out_shifts: 0,
            icr_data: 0,
            icr_mask: 0,
            cra: 0,
            crb: 0,
        }
    }

    /// Creates a power-on `CIAB` (all floppy selects inactive high, motor off).
    pub fn new_ciab() -> Self {
        Self {
            pra: 0xFF,
            prb: 0xFF, // /MTR=1, /SEL3..0=1, /SIDE=1, DIR=1, /STEP=1
            ddra: 0xC0,
            ddrb: 0xFF,
            ta: 0xFFFF,
            ta_latch: 0xFFFF,
            tb: 0xFFFF,
            tb_latch: 0xFFFF,
            tod: 0,
            tod_latch: 0,
            tod_alarm: 0,
            tod_latched: false,
            tod_stopped: false,
            sdr: 0,
            sp_out_shifts: 0,
            icr_data: 0,
            icr_mask: 0,
            cra: 0,
            crb: 0,
        }
    }

    /// Returns `true` when any unmasked CIA interrupt flag is pending.
    #[inline]
    pub const fn irq_active(&self) -> bool {
        (self.icr_data & self.icr_mask & icr::MASK_ALL) != 0
    }

    /// Effective output value of `PRA` (bits driven as inputs read as `1` pull-up).
    #[inline]
    pub const fn effective_pra_out(&self) -> u8 {
        (self.pra & self.ddra) | !self.ddra
    }

    /// Effective output value of `PRB` (bits driven as inputs read as `1` pull-up).
    #[inline]
    pub const fn effective_prb_out(&self) -> u8 {
        (self.prb & self.ddrb) | !self.ddrb
    }

    /// `CIAA` Kickstart ROM overlay bit (`PRA bit 0 == 1` maps ROM over `$000000`).
    #[inline]
    pub const fn ovl_active(&self) -> bool {
        (self.effective_pra_out() & 0x01) != 0
    }

    /// `CIAA` Power LED / audio low-pass filter active (`PRA bit 1 == 0` means LED bright -> filter ON).
    #[inline]
    pub const fn led_filter_active(&self) -> bool {
        (self.effective_pra_out() & 0x02) == 0
    }

    /// Sets an `ICR` flag bit (e.g. `icr::SP`, `icr::FLG`).
    #[inline]
    pub fn raise_flag(&mut self, bit: u8) {
        self.icr_data |= bit & icr::MASK_ALL;
    }

    /// Advances Timer A and Timer B by `e_clocks` CIA E-clock ticks (`CCK / 5`).
    pub fn tick_e_clocks(&mut self, e_clocks: u32) {
        if e_clocks == 0 {
            return;
        }

        // Timer A: runs on E-clock when CRA bit 0 (START) = 1 and CRA bit 5 (INMODE) = 0.
        let mut ta_underflows: u32 = 0;
        if (self.cra & 0x01) != 0 && (self.cra & 0x20) == 0 {
            let mut rem = e_clocks;
            while rem > 0 {
                let cur = u32::from(self.ta);
                if rem >= cur.saturating_add(1) {
                    rem -= cur.saturating_add(1);
                    ta_underflows += 1;
                    self.icr_data |= icr::TA;
                    self.ta = self.ta_latch;
                    if (self.cra & 0x08) != 0 {
                        // One-shot mode: stop Timer A.
                        self.cra &= !0x01;
                        break;
                    }
                    // Prevent pathological spin when latch == 0
                    if self.ta_latch == 0 && rem > 0 {
                        ta_underflows += rem;
                        self.icr_data |= icr::TA;
                        break;
                    }
                } else {
                    self.ta = (cur - rem) as u16;
                    break;
                }
            }
        }

        // Serial Port output mode (SPMODE=1): clocks out 8 bits across 16 Timer A underflows.
        if ta_underflows > 0 && (self.cra & 0x40) != 0 && self.sp_out_shifts > 0 {
            if ta_underflows >= u32::from(self.sp_out_shifts) {
                self.sp_out_shifts = 0;
                self.icr_data |= icr::SP;
            } else {
                self.sp_out_shifts -= ta_underflows as u8;
            }
        }

        // Timer B: CRB bits 6..5 select input source:
        // 00 = E-clock, 01 = CNT, 10 = Timer A underflow, 11 = Timer A underflow while CNT high.
        if (self.crb & 0x01) != 0 {
            let tb_ticks = match (self.crb >> 5) & 0x03 {
                0 => e_clocks,
                2 | 3 => ta_underflows,
                _ => 0,
            };
            if tb_ticks > 0 {
                let mut rem = tb_ticks;
                while rem > 0 {
                    let cur = u32::from(self.tb);
                    if rem >= cur.saturating_add(1) {
                        rem -= cur.saturating_add(1);
                        self.icr_data |= icr::TB;
                        self.tb = self.tb_latch;
                        if (self.crb & 0x08) != 0 {
                            self.crb &= !0x01;
                            break;
                        }
                        if self.tb_latch == 0 && rem > 0 {
                            self.icr_data |= icr::TB;
                            break;
                        }
                    } else {
                        self.tb = (cur - rem) as u16;
                        break;
                    }
                }
            }
        }
    }

    /// Clocks the 24-bit binary TOD counter once (VSync on `CIAA`, HSync on `CIAB`).
    #[inline]
    pub fn tick_tod(&mut self) {
        if self.tod_stopped {
            return;
        }
        self.tod = self.tod.wrapping_add(1) & 0x00FF_FFFF;
        if self.tod == self.tod_alarm {
            self.icr_data |= icr::ALRM;
        }
    }

    /// Reads CIA register `reg` (`0..=15`) given live external input pins `pra_in` and `prb_in`.
    pub fn read_reg(&mut self, reg: u8, pra_in: u8, prb_in: u8) -> u8 {
        match reg & 0x0F {
            0x00 => (self.pra & self.ddra) | (pra_in & !self.ddra),
            0x01 => (self.prb & self.ddrb) | (prb_in & !self.ddrb),
            0x02 => self.ddra,
            0x03 => self.ddrb,
            0x04 => (self.ta & 0xFF) as u8,
            0x05 => (self.ta >> 8) as u8,
            0x06 => (self.tb & 0xFF) as u8,
            0x07 => (self.tb >> 8) as u8,
            0x08 => {
                // Reading TODLO returns low byte and unlatches TOD.
                let val = if self.tod_latched {
                    self.tod_latch
                } else {
                    self.tod
                };
                self.tod_latched = false;
                (val & 0xFF) as u8
            }
            0x09 => {
                let val = if self.tod_latched {
                    self.tod_latch
                } else {
                    self.tod
                };
                ((val >> 8) & 0xFF) as u8
            }
            0x0A => {
                // Reading TODHI latches the 24-bit TOD snapshot until TODLO is read.
                if !self.tod_latched {
                    self.tod_latch = self.tod;
                    self.tod_latched = true;
                }
                ((self.tod_latch >> 16) & 0xFF) as u8
            }
            0x0B => 0xFF, // Unused on MOS 8520
            0x0C => self.sdr,
            0x0D => {
                let mut val = self.icr_data & icr::MASK_ALL;
                if self.irq_active() {
                    val |= icr::IR;
                }
                self.icr_data = 0;
                val
            }
            0x0E => self.cra & !0x10, // LOAD strobe always reads 0
            0x0F => self.crb & !0x10,
            _ => 0xFF,
        }
    }

    /// Side-effect-free register peek for debugger inspection.
    pub fn peek_reg(&self, reg: u8, pra_in: u8, prb_in: u8) -> u8 {
        match reg & 0x0F {
            0x00 => (self.pra & self.ddra) | (pra_in & !self.ddra),
            0x01 => (self.prb & self.ddrb) | (prb_in & !self.ddrb),
            0x02 => self.ddra,
            0x03 => self.ddrb,
            0x04 => (self.ta & 0xFF) as u8,
            0x05 => (self.ta >> 8) as u8,
            0x06 => (self.tb & 0xFF) as u8,
            0x07 => (self.tb >> 8) as u8,
            0x08 => (self.tod & 0xFF) as u8,
            0x09 => ((self.tod >> 8) & 0xFF) as u8,
            0x0A => ((self.tod >> 16) & 0xFF) as u8,
            0x0C => self.sdr,
            0x0D => {
                let mut val = self.icr_data & icr::MASK_ALL;
                if self.irq_active() {
                    val |= icr::IR;
                }
                val
            }
            0x0E => self.cra & !0x10,
            0x0F => self.crb & !0x10,
            _ => 0xFF,
        }
    }

    /// Writes CIA register `reg` (`0..=15`).
    pub fn write_reg(&mut self, reg: u8, val: u8) {
        match reg & 0x0F {
            0x00 => self.pra = val,
            0x01 => self.prb = val,
            0x02 => self.ddra = val,
            0x03 => self.ddrb = val,
            0x04 => self.ta_latch = (self.ta_latch & 0xFF00) | u16::from(val),
            0x05 => {
                self.ta_latch = (self.ta_latch & 0x00FF) | (u16::from(val) << 8);
                // Writing TAHI loads Timer A immediately if stopped (or always in one-shot).
                if (self.cra & 0x01) == 0 {
                    self.ta = self.ta_latch;
                }
                if (self.cra & 0x08) != 0 {
                    self.ta = self.ta_latch;
                    self.cra |= 0x01;
                }
            }
            0x06 => self.tb_latch = (self.tb_latch & 0xFF00) | u16::from(val),
            0x07 => {
                self.tb_latch = (self.tb_latch & 0x00FF) | (u16::from(val) << 8);
                if (self.crb & 0x01) == 0 {
                    self.tb = self.tb_latch;
                }
                if (self.crb & 0x08) != 0 {
                    self.tb = self.tb_latch;
                    self.crb |= 0x01;
                }
            }
            0x08 => {
                if (self.crb & 0x80) != 0 {
                    self.tod_alarm = (self.tod_alarm & 0x00FF_FF00) | u32::from(val);
                } else {
                    self.tod = (self.tod & 0x00FF_FF00) | u32::from(val);
                    self.tod_stopped = false;
                }
                if self.tod == self.tod_alarm {
                    self.icr_data |= icr::ALRM;
                }
            }
            0x09 => {
                if (self.crb & 0x80) != 0 {
                    self.tod_alarm = (self.tod_alarm & 0x00FF_00FF) | (u32::from(val) << 8);
                    if self.tod == self.tod_alarm {
                        self.icr_data |= icr::ALRM;
                    }
                } else {
                    self.tod = (self.tod & 0x00FF_00FF) | (u32::from(val) << 8);
                    self.tod_stopped = true;
                }
            }
            0x0A => {
                if (self.crb & 0x80) != 0 {
                    self.tod_alarm = (self.tod_alarm & 0x0000_FFFF) | (u32::from(val) << 16);
                    if self.tod == self.tod_alarm {
                        self.icr_data |= icr::ALRM;
                    }
                } else {
                    self.tod = (self.tod & 0x0000_FFFF) | (u32::from(val) << 16);
                    self.tod_stopped = true;
                }
            }
            0x0B => {}
            0x0C => {
                self.sdr = val;
                // In serial output mode (SPMODE=1), shifting requires 16 Timer A underflows while
                // Timer A is running (CRA bit 0 == 1). Never fire immediately when Timer A is stopped
                // (real Kickstart keyboard.device writes 0x00 with Timer A stopped for KDAT handshake!).
                if (self.cra & 0x40) != 0 {
                    self.sp_out_shifts = 16;
                }
            }
            0x0D => {
                if (val & icr::IR) != 0 {
                    self.icr_mask |= val & icr::MASK_ALL;
                } else {
                    self.icr_mask &= !(val & icr::MASK_ALL);
                }
            }
            0x0E => {
                if (val & 0x10) != 0 {
                    self.ta = self.ta_latch;
                }
                self.cra = val & !0x10;
                if (self.cra & 0x40) == 0 {
                    self.sp_out_shifts = 0;
                }
            }
            0x0F => {
                if (val & 0x10) != 0 {
                    self.tb = self.tb_latch;
                }
                self.crb = val & !0x10;
            }
            _ => {}
        }
    }
}

/// Serial Amiga keyboard controller wired to `CIAA` (`SDR` + `ICR bit 3 SP` + `CRA bit 6 SPMODE`).
///
/// Packs valid Amiga rawkey scan codes `$00..=$67` from `InputFrame.keyboard_matrix[0..13]`
/// (`row = sc >> 3`, `col = sc & 7`) into hardware-accurate inverted serial bytes:
/// `sdr_byte = !((rawkey << 1) | up_bit)` where `up_bit = 0` on key press and `1` on release.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AmigaKeyboard {
    prev_matrix: [u8; AMIGA_KBD_ROWS],
    fifo: [u8; KBD_FIFO_CAP],
    head: u8,
    tail: u8,
    count: u8,
    /// Waiting for guest handshake (`CRA bit 6 SPMODE` pulse `1 -> 0` or timeout).
    awaiting_handshake: bool,
    handshake_seen_high: bool,
    handshake_timeout: u16,
    /// Total rawkey transitions queued (for telemetry / HLE diagnostics).
    pub key_events_total: u32,
    /// Most recent decoded rawkey (`0x00..=0x67`, bit 7 = release).
    pub last_rawkey: u8,
}

impl Default for AmigaKeyboard {
    fn default() -> Self {
        Self::new()
    }
}

impl AmigaKeyboard {
    pub fn new() -> Self {
        Self {
            prev_matrix: [0; AMIGA_KBD_ROWS],
            fifo: [0; KBD_FIFO_CAP],
            head: 0,
            tail: 0,
            count: 0,
            awaiting_handshake: false,
            handshake_seen_high: false,
            handshake_timeout: 0,
            key_events_total: 0,
            last_rawkey: 0xFF,
        }
    }

    pub fn reset(&mut self) {
        self.prev_matrix.fill(0);
        self.head = 0;
        self.tail = 0;
        self.count = 0;
        self.awaiting_handshake = false;
        self.handshake_seen_high = false;
        self.handshake_timeout = 0;
        self.last_rawkey = 0xFF;
    }

    #[inline]
    pub fn pressed_count(&self) -> u8 {
        self.prev_matrix.iter().map(|b| b.count_ones() as u8).sum()
    }

    #[inline]
    pub fn matrix(&self) -> &[u8; AMIGA_KBD_ROWS] {
        &self.prev_matrix
    }

    fn push_raw_event(&mut self, rawkey: u8, released: bool) {
        let code = (rawkey << 1) | u8::from(released);
        let wire_byte = !code;
        if usize::from(self.count) < KBD_FIFO_CAP {
            self.fifo[usize::from(self.tail)] = wire_byte;
            self.tail = (self.tail + 1) % (KBD_FIFO_CAP as u8);
            self.count += 1;
        }
        self.last_rawkey = rawkey | if released { 0x80 } else { 0x00 };
        self.key_events_total = self.key_events_total.wrapping_add(1);
    }

    fn pop_wire_byte(&mut self) -> Option<u8> {
        if self.count == 0 {
            return None;
        }
        let b = self.fifo[usize::from(self.head)];
        self.head = (self.head + 1) % (KBD_FIFO_CAP as u8);
        self.count -= 1;
        Some(b)
    }

    /// Diffs the live 16-byte `InputFrame.keyboard_matrix` (using active rows `0..13`, `$00..=$67`)
    /// and queues Amiga make/break serial packets into the keyboard FIFO.
    pub fn update_from_matrix(&mut self, matrix: &[u8; 16], ciaa: &mut Cia8520) {
        for (row, &new_bits) in matrix.iter().take(AMIGA_KBD_ROWS).enumerate() {
            let old_bits = self.prev_matrix[row];
            let changed = old_bits ^ new_bits;
            if changed != 0 {
                for col in 0..8u8 {
                    let mask = 1u8 << col;
                    if (changed & mask) != 0 {
                        let sc = ((row as u8) << 3) | col;
                        if sc <= AMIGA_MAX_RAWKEY {
                            let released = (new_bits & mask) == 0;
                            self.push_raw_event(sc, released);
                        }
                    }
                }
                self.prev_matrix[row] = new_bits;
            }
        }
        self.try_shift_next(ciaa);
    }

    /// Observes `CIAA CRA` writes for keyboard serial handshake (`SPMODE` bit 6: `1 -> 0`).
    pub fn on_ciaa_cra_write(&mut self, cra: u8, ciaa: &mut Cia8520) {
        if !self.awaiting_handshake {
            return;
        }
        let spmode_out = (cra & 0x40) != 0;
        if spmode_out {
            self.handshake_seen_high = true;
        } else if self.handshake_seen_high {
            self.awaiting_handshake = false;
            self.handshake_seen_high = false;
            self.handshake_timeout = 0;
            self.try_shift_next(ciaa);
        }
    }

    /// Advances handshake watchdog once per scanline so polling software without SPMODE handshake
    /// never stalls the queue permanently.
    pub fn tick_scanline(&mut self, ciaa: &mut Cia8520) {
        if self.awaiting_handshake {
            if self.handshake_timeout > 0 {
                self.handshake_timeout -= 1;
            } else {
                self.awaiting_handshake = false;
                self.handshake_seen_high = false;
                self.try_shift_next(ciaa);
            }
        } else if self.count > 0 {
            self.try_shift_next(ciaa);
        }
    }

    fn try_shift_next(&mut self, ciaa: &mut Cia8520) {
        // Only shift a new key byte into CIAA SDR when CIAA serial port is in input mode (SPMODE=0)
        // and previous byte was acknowledged.
        if self.awaiting_handshake || (ciaa.cra & 0x40) != 0 {
            return;
        }
        if let Some(wire_byte) = self.pop_wire_byte() {
            ciaa.sdr = wire_byte;
            ciaa.raise_flag(icr::SP);
            self.awaiting_handshake = true;
            self.handshake_seen_high = false;
            // ~120 scanlines (~8 ms) failsafe if guest doesn't toggle SPMODE
            self.handshake_timeout = 120;
        }
    }
}

/// Decodes a `CIAA SDR` wire byte back into `(rawkey, released)` for diagnostics & tests.
#[inline]
pub const fn decode_amiga_sdr_byte(wire_byte: u8) -> (u8, bool) {
    let raw = !wire_byte;
    (raw >> 1, (raw & 1) != 0)
}
