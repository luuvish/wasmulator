// SPDX-License-Identifier: MIT
//! Clean-room Motorola MC68901 Multi-Function Peripheral (MFP) at `$E88000..$E8803F`
//! (odd byte addresses `$01..=$2F`).
//!
//! Features:
//! - 8-bit GPIP with programmable active-edge interrupts (`AER` / `DDR`):
//!   - Bit 0: RTC Alarm
//!   - Bit 1: EXPON (External Power)
//!   - Bit 2: POWSW (Power Switch)
//!   - Bit 3: `/FMIRQ` (YM2151 OPM active-low IRQ -> channel 3, vector `VR + 3`)
//!   - Bit 4: `VDISP` (Vertical Display active; falling edge -> VBlank IRQ, channel 6)
//!   - Bit 5: Unused (`1`)
//!   - Bit 6: `/CIRQ` (CRTC `R09` raster compare IRQ -> channel 14, vector `VR + 14`)
//!   - Bit 7: `HSYNC` (`1` in H-Disp, `0` in H-Blank -> channel 15, vector `VR + 15`)
//! - 4 hardware timers (Timer A, B, C, D) clocked from the 4.000 MHz X68000 peripheral clock
//!   (prescalers `/4, /10, /16, /50, /64, /100, /200`, plus Timer A/B event-count mode `0x08`).
//! - USART keyboard scan-code receiver (`$01..=$73` make / `0x80 | code` break) with FIFO,
//!   RX-buffer-full IRQ (channel 12) and TX-buffer-empty IRQ (channel 10).
//! - 16-channel prioritized vectored interrupt controller (`IERA/B`, `IPRA/B`, `ISRA/B`, `IMRA/B`,
//!   `VR` auto-EOI & software-EOI) routed to 68k IRQ Level 6.

use serde::{Deserialize, Serialize};

/// MC68901 MFP timer prescale divisors indexed by control nibble `1..=7`.
const PRESCALERS: [u32; 8] = [0, 4, 10, 16, 50, 64, 100, 200];

/// GPIP pin bitmasks on Sharp X68000.
pub mod gpip {
    pub const ALARM: u8 = 1 << 0;
    pub const EXPON: u8 = 1 << 1;
    pub const POWSW: u8 = 1 << 2;
    pub const FMIRQ_N: u8 = 1 << 3;
    pub const VDISP: u8 = 1 << 4;
    pub const UNUSED_5: u8 = 1 << 5;
    pub const CIRQ_N: u8 = 1 << 6;
    pub const HSYNC: u8 = 1 << 7;
}

/// Fixed-capacity ring buffer for USART keyboard scan codes (zero heap allocation).
const KBD_FIFO_CAP: usize = 32;

/// Clean-room Motorola MC68901 MFP controller.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Mc68901Mfp {
    /// External input pin levels sampled by GPIP.
    pub gpip_in: u8,
    /// Output latch written to GPIP (bits selected by DDR).
    pub gpip_out: u8,
    /// Active Edge Register (`0` = falling edge, `1` = rising edge).
    pub aer: u8,
    /// Data Direction Register (`0` = input, `1` = output).
    pub ddr: u8,

    /// Interrupt Enable Registers A (`ch 8..=15`) & B (`ch 0..=7`).
    pub iera: u8,
    pub ierb: u8,
    /// Interrupt Pending Registers A & B.
    pub ipra: u8,
    pub iprb: u8,
    /// Interrupt In-Service Registers A & B.
    pub isra: u8,
    pub isrb: u8,
    /// Interrupt Mask Registers A & B.
    pub imra: u8,
    pub imrb: u8,
    /// Vector Register (`vr & 0xF0` = vector base, `vr & 0x08` = Software EOI mode).
    pub vr: u8,

    /// Timer Control Registers (`TACR`, `TBCR`, `TCDCR`).
    pub tacr: u8,
    pub tbcr: u8,
    pub tcdcr: u8,
    /// Timer Data Reload Latches (`TADR`, `TBDR`, `TCDR`, `TDDR`).
    pub tadr_reload: u8,
    pub tbdr_reload: u8,
    pub tcdr_reload: u8,
    pub tddr_reload: u8,
    /// Active Timer Down-Counters (`0` represents 256).
    pub tadr: u8,
    pub tbdr: u8,
    pub tcdr: u8,
    pub tddr: u8,
    /// Prescaler remainder accumulators (in 4 MHz MFP clock ticks).
    pub ta_accum: u32,
    pub tb_accum: u32,
    pub tc_accum: u32,
    pub td_accum: u32,

    /// USART registers (`SCR`, `UCR`, `RSR`, `TSR`, `UDR`).
    pub scr: u8,
    pub ucr: u8,
    pub rsr: u8,
    pub tsr: u8,
    pub udr_rx: u8,
    pub udr_tx: u8,

    /// Queued keyboard scan codes waiting for USART RX delivery.
    pub rx_fifo: [u8; KBD_FIFO_CAP],
    pub rx_head: u8,
    pub rx_len: u8,
    /// Previous 15×8 keyboard matrix state for make/break edge detection.
    pub prev_kbd_matrix: [u8; 16],
}

impl Default for Mc68901Mfp {
    fn default() -> Self {
        Self::new()
    }
}

impl Mc68901Mfp {
    pub const fn new() -> Self {
        Self {
            // Active-low IRQ lines high (/FMIRQ=1, /CIRQ=1, /ALARM=1, /EXPON=1),
            // active-low front power switch ON (/POWSW=0), VDISP=1, HSYNC=1.
            gpip_in: 0xFB,
            gpip_out: 0x00,
            aer: 0x00,
            ddr: 0x00,
            iera: 0x00,
            ierb: 0x00,
            ipra: 0x00,
            iprb: 0x00,
            isra: 0x00,
            isrb: 0x00,
            imra: 0x00,
            imrb: 0x00,
            vr: 0x40,
            tacr: 0x00,
            tbcr: 0x00,
            tcdcr: 0x00,
            tadr_reload: 0x00,
            tbdr_reload: 0x00,
            tcdr_reload: 0x00,
            tddr_reload: 0x00,
            tadr: 0x00,
            tbdr: 0x00,
            tcdr: 0x00,
            tddr: 0x00,
            ta_accum: 0,
            tb_accum: 0,
            tc_accum: 0,
            td_accum: 0,
            scr: 0x00,
            ucr: 0x88,
            rsr: 0x01,
            tsr: 0x81, // Buffer empty (bit 7) + TX enabled (bit 0)
            udr_rx: 0x00,
            udr_tx: 0x00,
            rx_fifo: [0; KBD_FIFO_CAP],
            rx_head: 0,
            rx_len: 0,
            prev_kbd_matrix: [0; 16],
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Returns the combined GPIP value seen on read (`(gpip_out & ddr) | (gpip_in & !ddr)`).
    #[inline]
    pub const fn read_gpip(&self) -> u8 {
        (self.gpip_out & self.ddr) | (self.gpip_in & !self.ddr)
    }

    /// Updates a single external GPIP input pin and triggers edge-sensitive interrupts per `AER`.
    #[inline]
    pub fn set_gpip_pin(&mut self, mask: u8, high: bool) {
        let prev = (self.gpip_in & mask) != 0;
        if prev == high {
            return;
        }
        if high {
            self.gpip_in |= mask;
        } else {
            self.gpip_in &= !mask;
        }
        let rising_active = (self.aer & mask) != 0;
        let triggered = if rising_active {
            !prev && high
        } else {
            prev && !high
        };
        if triggered {
            self.latch_gpip_irq(mask);
        }
        // Timer A event count mode (TACR == 0x08) counts active edges on TAI (GPIP4 / VDISP).
        if mask == gpip::VDISP && (self.tacr & 0x0F) == 0x08 && triggered {
            self.clock_timer_a_once();
        }
        // Timer B event count mode (TBCR == 0x08) counts active edges on TBI (GPIP3 / HSYNC).
        if mask == gpip::HSYNC && (self.tbcr & 0x0F) == 0x08 && triggered {
            self.clock_timer_b_once();
        }
    }

    /// Directly triggers a CRTC R09 raster-compare pulse on GPIP6 (`/CIRQ` active-low).
    #[inline]
    pub fn trigger_crtc_raster_irq(&mut self) {
        self.set_gpip_pin(gpip::CIRQ_N, false);
        self.set_gpip_pin(gpip::CIRQ_N, true);
    }

    /// Updates active-low YM2151 OPM IRQ state on GPIP3 (`/FMIRQ`).
    #[inline]
    pub fn set_opm_irq(&mut self, active: bool) {
        self.set_gpip_pin(gpip::FMIRQ_N, !active);
    }

    /// Updates V-Disp (`true` during visible lines, `false` during V-Blank) on GPIP4.
    #[inline]
    pub fn set_vdisp(&mut self, in_display: bool) {
        self.set_gpip_pin(gpip::VDISP, in_display);
    }

    /// Updates H-Sync (`true` during active horizontal display, `false` during H-Blank) on GPIP7.
    #[inline]
    pub fn set_hsync(&mut self, in_display: bool) {
        self.set_gpip_pin(gpip::HSYNC, in_display);
    }

    #[inline]
    fn latch_gpip_irq(&mut self, mask: u8) {
        match mask {
            gpip::HSYNC => self.set_pending_a(1 << 7),
            gpip::CIRQ_N => self.set_pending_a(1 << 6),
            gpip::UNUSED_5 => self.set_pending_b(1 << 7),
            gpip::VDISP => self.set_pending_b(1 << 6),
            gpip::FMIRQ_N => self.set_pending_b(1 << 3),
            gpip::POWSW => self.set_pending_b(1 << 2),
            gpip::EXPON => self.set_pending_b(1 << 1),
            gpip::ALARM => self.set_pending_b(1 << 0),
            _ => {}
        }
    }

    #[inline]
    fn set_pending_a(&mut self, bit: u8) {
        if (self.iera & bit) != 0 {
            self.ipra |= bit;
        }
    }

    #[inline]
    fn set_pending_b(&mut self, bit: u8) {
        if (self.ierb & bit) != 0 {
            self.iprb |= bit;
        }
    }

    /// Queues a raw X68000 keyboard scan code (`0x01..=0x73` make, `0x81..=0xF3` break) into USART RX.
    pub fn push_keyboard_scancode(&mut self, code: u8) {
        if (self.rsr & 0x01) == 0 {
            return;
        }
        if (self.rsr & 0x80) == 0 {
            self.udr_rx = code;
            self.rsr |= 0x80; // Buffer Full
            self.set_pending_a(1 << 4); // USART RX Buffer Full (channel 12)
        } else if usize::from(self.rx_len) < KBD_FIFO_CAP {
            let tail = (usize::from(self.rx_head) + usize::from(self.rx_len)) % KBD_FIFO_CAP;
            self.rx_fifo[tail] = code;
            self.rx_len += 1;
        }
    }

    /// Scans the 15×8 active-high keyboard matrix from `InputFrame` and emits make/break scan codes.
    pub fn update_keyboard_matrix(&mut self, matrix: &[u8; 16]) {
        for (row, &curr) in matrix.iter().enumerate().take(15) {
            let prev = self.prev_kbd_matrix[row];
            let diff = prev ^ curr;
            if diff == 0 {
                continue;
            }
            for col in 0..8usize {
                let mask = 1u8 << col;
                if (diff & mask) != 0 {
                    let scancode = ((row as u8) << 3) | (col as u8);
                    if scancode == 0 || scancode > 0x73 {
                        continue;
                    }
                    if (curr & mask) != 0 {
                        self.push_keyboard_scancode(scancode);
                    } else {
                        self.push_keyboard_scancode(scancode | 0x80);
                    }
                }
            }
            self.prev_kbd_matrix[row] = curr;
        }
    }

    #[inline]
    fn clock_timer_a_once(&mut self) {
        self.tadr = self.tadr.wrapping_sub(1);
        if self.tadr == 0 {
            self.tadr = self.tadr_reload;
            self.set_pending_a(1 << 5); // Timer A (channel 13)
        }
    }

    #[inline]
    fn clock_timer_b_once(&mut self) {
        self.tbdr = self.tbdr.wrapping_sub(1);
        if self.tbdr == 0 {
            self.tbdr = self.tbdr_reload;
            self.set_pending_a(1 << 0); // Timer B (channel 8)
        }
    }

    /// Advances all 4 MFP timers by `mfp_cycles` (4.000 MHz peripheral clock ticks).
    pub fn step_cycles(&mut self, mfp_cycles: u32) {
        if mfp_cycles == 0 {
            return;
        }

        // Timer A (delay mode: TACR bits 2..0 in 1..=7, bit 3 == 0)
        let ta_mode = self.tacr & 0x0F;
        if (1..=7).contains(&ta_mode) {
            let div = PRESCALERS[usize::from(ta_mode)];
            self.ta_accum = self.ta_accum.wrapping_add(mfp_cycles);
            while self.ta_accum >= div {
                self.ta_accum -= div;
                self.clock_timer_a_once();
            }
        }

        // Timer B (delay mode: TBCR bits 2..0 in 1..=7, bit 3 == 0)
        let tb_mode = self.tbcr & 0x0F;
        if (1..=7).contains(&tb_mode) {
            let div = PRESCALERS[usize::from(tb_mode)];
            self.tb_accum = self.tb_accum.wrapping_add(mfp_cycles);
            while self.tb_accum >= div {
                self.tb_accum -= div;
                self.clock_timer_b_once();
            }
        }

        // Timer C (TCDCR bits 6..4 in 1..=7)
        let tc_mode = (self.tcdcr >> 4) & 0x07;
        if tc_mode != 0 {
            let div = PRESCALERS[usize::from(tc_mode)];
            self.tc_accum = self.tc_accum.wrapping_add(mfp_cycles);
            while self.tc_accum >= div {
                self.tc_accum -= div;
                self.tcdr = self.tcdr.wrapping_sub(1);
                if self.tcdr == 0 {
                    self.tcdr = self.tcdr_reload;
                    self.set_pending_b(1 << 5); // Timer C (channel 5)
                }
            }
        }

        // Timer D (TCDCR bits 2..0 in 1..=7)
        let td_mode = self.tcdcr & 0x07;
        if td_mode != 0 {
            let div = PRESCALERS[usize::from(td_mode)];
            self.td_accum = self.td_accum.wrapping_add(mfp_cycles);
            while self.td_accum >= div {
                self.td_accum -= div;
                self.tddr = self.tddr.wrapping_sub(1);
                if self.tddr == 0 {
                    self.tddr = self.tddr_reload;
                    self.set_pending_b(1 << 4); // Timer D (channel 4)
                }
            }
        }
    }

    /// Returns the highest-priority pending unmasked MFP channel (`0..=15`) if not blocked
    /// by an equal-or-higher in-service interrupt.
    #[inline]
    pub fn highest_pending_channel(&self) -> Option<u8> {
        let pending = (u16::from(self.ipra & self.imra) << 8) | u16::from(self.iprb & self.imrb);
        if pending == 0 {
            return None;
        }
        let in_service = (u16::from(self.isra) << 8) | u16::from(self.isrb);
        let top_pending = 15 - (pending.leading_zeros() as u8);
        if in_service != 0 {
            let top_in_service = 15 - (in_service.leading_zeros() as u8);
            if top_pending <= top_in_service {
                return None;
            }
        }
        Some(top_pending)
    }

    /// Returns `true` when MFP is asserting 68k IRQ Level 6.
    #[inline]
    pub fn irq_active(&self) -> bool {
        self.highest_pending_channel().is_some()
    }

    /// Acknowledges the highest-priority MFP interrupt during a 68k Level 6 IACK cycle and
    /// returns the 8-bit exception vector `(VR & 0xF0) | channel`.
    pub fn acknowledge_irq(&mut self) -> Option<u8> {
        let ch = self.highest_pending_channel()?;
        if ch >= 8 {
            let bit = 1u8 << (ch - 8);
            self.ipra &= !bit;
            if (self.vr & 0x08) != 0 {
                // Software End-Of-Interrupt mode sets ISR bit until ISR write clears it.
                self.isra |= bit;
            }
        } else {
            let bit = 1u8 << ch;
            self.iprb &= !bit;
            if (self.vr & 0x08) != 0 {
                self.isrb |= bit;
            }
        }
        Some((self.vr & 0xF0) | ch)
    }

    /// Reads an MC68901 MFP register (`reg = (addr >> 1) & 0x1F`, odd byte addresses `$E88001..$E8802F`).
    pub fn read_reg(&mut self, reg: u8) -> u8 {
        match reg {
            0x00 => self.read_gpip(),
            0x01 => self.aer,
            0x02 => self.ddr,
            0x03 => self.iera,
            0x04 => self.ierb,
            0x05 => self.ipra,
            0x06 => self.iprb,
            0x07 => self.isra,
            0x08 => self.isrb,
            0x09 => self.imra,
            0x0A => self.imrb,
            0x0B => self.vr,
            0x0C => self.tacr,
            0x0D => self.tbcr,
            0x0E => self.tcdcr,
            0x0F => self.tadr,
            0x10 => self.tbdr,
            0x11 => self.tcdr,
            0x12 => self.tddr,
            0x13 => self.scr,
            0x14 => self.ucr,
            0x15 => self.rsr,
            0x16 => self.tsr,
            0x17 => {
                let val = self.udr_rx;
                if self.rx_len > 0 {
                    let head = usize::from(self.rx_head);
                    self.udr_rx = self.rx_fifo[head];
                    self.rx_head = ((head + 1) % KBD_FIFO_CAP) as u8;
                    self.rx_len -= 1;
                    self.rsr |= 0x80;
                    self.set_pending_a(1 << 4);
                } else {
                    self.rsr &= !0x80; // Clear Buffer Full
                }
                val
            }
            _ => 0xFF,
        }
    }

    /// Side-effect-free peek for debuggers.
    pub const fn peek_reg(&self, reg: u8) -> u8 {
        match reg {
            0x00 => self.read_gpip(),
            0x01 => self.aer,
            0x02 => self.ddr,
            0x03 => self.iera,
            0x04 => self.ierb,
            0x05 => self.ipra,
            0x06 => self.iprb,
            0x07 => self.isra,
            0x08 => self.isrb,
            0x09 => self.imra,
            0x0A => self.imrb,
            0x0B => self.vr,
            0x0C => self.tacr,
            0x0D => self.tbcr,
            0x0E => self.tcdcr,
            0x0F => self.tadr,
            0x10 => self.tbdr,
            0x11 => self.tcdr,
            0x12 => self.tddr,
            0x13 => self.scr,
            0x14 => self.ucr,
            0x15 => self.rsr,
            0x16 => self.tsr,
            0x17 => self.udr_rx,
            _ => 0xFF,
        }
    }

    /// Writes an MC68901 MFP register (`reg = (addr >> 1) & 0x1F`).
    pub fn write_reg(&mut self, reg: u8, val: u8) {
        match reg {
            0x00 => self.gpip_out = val,
            0x01 => self.aer = val,
            0x02 => self.ddr = val,
            0x03 => {
                self.iera = val;
                self.ipra &= val;
            }
            0x04 => {
                self.ierb = val;
                self.iprb &= val;
            }
            0x05 => self.ipra &= val,
            0x06 => self.iprb &= val,
            0x07 => self.isra &= val,
            0x08 => self.isrb &= val,
            0x09 => self.imra = val,
            0x0A => self.imrb = val,
            0x0B => {
                self.vr = val & 0xF8;
                if (self.vr & 0x08) == 0 {
                    // Switching to Auto-EOI clears all In-Service bits immediately.
                    self.isra = 0;
                    self.isrb = 0;
                }
            }
            0x0C => {
                if (val & 0x10) != 0 {
                    self.ta_accum = 0;
                }
                self.tacr = val & 0x0F;
            }
            0x0D => {
                if (val & 0x10) != 0 {
                    self.tb_accum = 0;
                }
                self.tbcr = val & 0x0F;
            }
            0x0E => {
                self.tcdcr = val & 0x77;
            }
            0x0F => {
                self.tadr_reload = val;
                if (self.tacr & 0x0F) == 0 {
                    self.tadr = val;
                    self.ta_accum = 0;
                }
            }
            0x10 => {
                self.tbdr_reload = val;
                if (self.tbcr & 0x0F) == 0 {
                    self.tbdr = val;
                    self.tb_accum = 0;
                }
            }
            0x11 => {
                self.tcdr_reload = val;
                if ((self.tcdcr >> 4) & 0x07) == 0 {
                    self.tcdr = val;
                    self.tc_accum = 0;
                }
            }
            0x12 => {
                self.tddr_reload = val;
                if (self.tcdcr & 0x07) == 0 {
                    self.tddr = val;
                    self.td_accum = 0;
                }
            }
            0x13 => self.scr = val,
            0x14 => self.ucr = val & 0xFE,
            0x15 => {
                self.rsr = (self.rsr & 0x80) | (val & 0x7F);
            }
            0x16 => {
                self.tsr = (self.tsr & 0xC0) | (val & 0x3F);
            }
            0x17 => {
                self.udr_tx = val;
                self.tsr |= 0x80; // TX Buffer Empty immediately
                if (self.tsr & 0x01) != 0 {
                    self.set_pending_a(1 << 2); // USART TX Empty (channel 10)
                }
            }
            _ => {}
        }
    }
}
