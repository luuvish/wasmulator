// SPDX-License-Identifier: MIT
//! Complete clean-room Fujitsu FM Towns motherboard chipset:
//! - Dual Intel 8259A PIC (`$0000/$0002` Master IRQ 0..7, `$0010/$0012` Slave IRQ 8..15,
//!   cascaded on Master IRQ 7; default Towns vector bases `0x40` / `0x48`)
//! - Dual Intel 8253 PIT (`$0040..$0046` Timer #0 + `$0050..$0056` Timer #1 @ `307.2 kHz`,
//!   `$0060` timer IRQ / beeper control)
//! - NEC uPD71071 4-channel 16-bit DMAC (`$00A0..$00AF` with 32-bit FM Towns physical address
//!   extension for Ch0 FDD, Ch1 SCSI, Ch2 Expansion, Ch3 CD-ROM)
//! - Ricoh RF5C01 (RP5C15) Real-Time Clock (`$0070` data / `$0080` strobe, deterministic epoch)
//! - 8 KiB Battery-Backed CMOS RAM (`$000D_8000..$000D_9FFF` / `$C214_0000..$C214_1FFF` / I/O `$3000..$3FFF`)
//! - FM Towns Serial Keyboard Controller (`$0600/$0602/$0604`, 16×8 JIS/Intl matrix -> IRQ1)
//! - 2P 2/6-Button Towns Pads + 2-Button Bus Mouse (`$04D0/$04D2/$04D6`)
//! - FM Towns system control ports (`$0020`, `$0026` 1 µs free-running timer, `$0030/$0031` Machine ID,
//!   `$0404`, `$0480` low-1MiB ROM/VRAM map control).

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{button_bits, InputFrame};

use crate::profile::{FmTownsProfile, FMTOWNS_CMOS_BYTES};

/// Authentic Fujitsu FM Towns PIT input clock (`307.2 kHz`).
pub const FMTOWNS_PIT_CLOCK_HZ: u32 = 307_200;

/// Authentic FM Towns Dual i8259A IRQ line assignments (`0..7` Master, `8..15` Slave).
pub mod irq {
    /// IRQ0: PIT Timer #0 Ch0 interval timer (`INT 40h`).
    pub const TIMER: u8 = 0;
    /// IRQ1: FM Towns Keyboard serial controller (`INT 41h`).
    pub const KEYBOARD: u8 = 1;
    /// IRQ2: RS-232C Serial (`INT 42h`).
    pub const RS232C: u8 = 2;
    /// IRQ6: uPD765A Floppy Disk Controller (`INT 46h`).
    pub const FDC: u8 = 6;
    /// IRQ7: Slave i8259A Cascade line on Master PIC.
    pub const CASCADE: u8 = 7;
    /// IRQ8: SCSI Hard Disk Controller (`INT 48h`).
    pub const SCSI: u8 = 8;
    /// IRQ9: Towns CD-ROM CDC Controller (`INT 49h`).
    pub const CDC: u8 = 9;
    /// IRQ11: Towns CRTC VSYNC / HSYNC Line-Compare (`INT 4Bh`).
    pub const VSYNC: u8 = 11;
    /// IRQ12: Centronics Printer (`INT 4Ch`).
    pub const PRINTER: u8 = 12;
    /// IRQ13: Sound (YM2612 FM Timer / RF5C68 PCM) (`INT 4Dh`).
    pub const SOUND: u8 = 13;
}

// ============================================================================
// Dual Intel 8259A Programmable Interrupt Controller (PIC)
// ============================================================================

/// Single Intel 8259A PIC chip state.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Pic8259 {
    pub irr: u8,
    pub isr: u8,
    pub imr: u8,
    pub vector_base: u8,
    pub icw_step: u8,
    pub icw1: u8,
    pub icw3: u8,
    pub icw4: u8,
    pub read_isr: bool,
    pub auto_eoi: bool,
}

impl Pic8259 {
    pub const fn new(vector_base: u8, default_imr: u8) -> Self {
        Self {
            irr: 0,
            isr: 0,
            imr: default_imr,
            vector_base,
            icw_step: 0,
            icw1: 0x11,
            icw3: 0,
            icw4: 0x01,
            read_isr: false,
            auto_eoi: false,
        }
    }

    #[inline]
    pub fn raise(&mut self, line: u8) {
        self.irr |= 1u8 << (line & 7);
    }

    #[inline]
    pub fn lower(&mut self, line: u8) {
        self.irr &= !(1u8 << (line & 7));
    }

    #[inline]
    pub fn pending_line(&self) -> Option<u8> {
        let pending = self.irr & !self.imr;
        if pending == 0 {
            return None;
        }
        let highest_pending = pending.trailing_zeros() as u8;
        if self.isr != 0 {
            let highest_in_service = self.isr.trailing_zeros() as u8;
            if highest_pending >= highest_in_service {
                return None;
            }
        }
        Some(highest_pending)
    }

    #[inline]
    pub fn ack_line(&mut self, line: u8) -> u8 {
        let bit = 1u8 << (line & 7);
        self.irr &= !bit;
        if !self.auto_eoi {
            self.isr |= bit;
        }
        (self.vector_base & 0xF8) | (line & 7)
    }

    #[inline]
    pub const fn read_cmd(&self) -> u8 {
        if self.read_isr {
            self.isr
        } else {
            self.irr
        }
    }

    #[inline]
    pub const fn read_data(&self) -> u8 {
        self.imr
    }

    pub fn write_cmd(&mut self, val: u8) {
        if (val & 0x10) != 0 {
            // ICW1
            self.icw1 = val;
            self.icw_step = 1;
            self.imr = 0;
            self.isr = 0;
            self.irr = 0;
            self.read_isr = false;
            self.auto_eoi = false;
        } else if (val & 0x08) == 0 {
            // OCW2 (EOI)
            match (val >> 5) & 7 {
                1 => {
                    if self.isr != 0 {
                        let bit = 1u8 << self.isr.trailing_zeros();
                        self.isr &= !bit;
                    }
                }
                3 => {
                    self.isr &= !(1u8 << (val & 7));
                }
                _ => {}
            }
        } else if (val & 0x02) != 0 {
            // OCW3
            self.read_isr = (val & 0x01) != 0;
        }
    }

    pub fn write_data(&mut self, val: u8) {
        match self.icw_step {
            0 => self.imr = val,
            1 => {
                self.vector_base = val & 0xF8;
                if (self.icw1 & 0x02) != 0 {
                    self.icw_step = if (self.icw1 & 0x01) != 0 { 3 } else { 0 };
                } else {
                    self.icw_step = 2;
                }
            }
            2 => {
                self.icw3 = val;
                self.icw_step = if (self.icw1 & 0x01) != 0 { 3 } else { 0 };
            }
            3 => {
                self.icw4 = val;
                self.auto_eoi = (val & 0x02) != 0;
                self.icw_step = 0;
            }
            _ => self.icw_step = 0,
        }
    }
}

/// FM Towns Dual i8259A PIC (Master `$0000/$0002`, Slave `$0010/$0012`, cascaded on Master IRQ7).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DualPic {
    pub master: Pic8259,
    pub slave: Pic8259,
}

impl Default for DualPic {
    fn default() -> Self {
        Self::new()
    }
}

impl DualPic {
    pub const fn new() -> Self {
        // Default Towns BIOS PIC configuration: Master base 0x40, Slave base 0x48.
        // Unmask IRQ0 (Timer), IRQ1 (Kbd), IRQ6 (FDC), IRQ7 (Slave) on master;
        // unmask IRQ8 (SCSI), IRQ9 (CDC), IRQ11 (VSYNC), IRQ13 (Sound) on slave.
        Self {
            master: Pic8259::new(0x40, 0x3C),
            slave: Pic8259::new(0x48, 0xD4),
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    #[inline]
    pub fn raise_irq(&mut self, irq_num: u8) {
        if irq_num < 8 {
            self.master.raise(irq_num);
        } else if irq_num < 16 {
            self.slave.raise(irq_num - 8);
            self.sync_cascade();
        }
    }

    #[inline]
    pub fn lower_irq(&mut self, irq_num: u8) {
        if irq_num < 8 {
            self.master.lower(irq_num);
        } else if irq_num < 16 {
            self.slave.lower(irq_num - 8);
            self.sync_cascade();
        }
    }

    #[inline]
    fn sync_cascade(&mut self) {
        if self.slave.pending_line().is_some() {
            self.master.raise(irq::CASCADE);
        } else {
            self.master.lower(irq::CASCADE);
        }
    }

    /// Acknowledges the highest-priority pending unmasked IRQ across Master & Slave.
    pub fn ack_irq(&mut self) -> Option<u8> {
        self.sync_cascade();
        let line = self.master.pending_line()?;
        if line == irq::CASCADE {
            if let Some(sline) = self.slave.pending_line() {
                let _ = self.master.ack_line(irq::CASCADE);
                let vec = self.slave.ack_line(sline);
                self.sync_cascade();
                return Some(vec);
            }
            return None;
        }
        Some(self.master.ack_line(line))
    }
}

// ============================================================================
// Intel 8253 Programmable Interval Timer (PIT)
// ============================================================================

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PitChannel {
    pub reload: u16,
    pub counter: u16,
    pub latch: u16,
    pub latched: bool,
    pub rw_mode: u8,
    pub mode: u8,
    pub bcd: bool,
    pub read_hi: bool,
    pub write_hi: bool,
    pub out_high: bool,
    pub running: bool,
}

impl Default for PitChannel {
    fn default() -> Self {
        Self::new()
    }
}

impl PitChannel {
    pub const fn new() -> Self {
        Self {
            reload: 0,
            counter: 0,
            latch: 0,
            latched: false,
            rw_mode: 3,
            mode: 3,
            bcd: false,
            read_hi: false,
            write_hi: false,
            out_high: true,
            running: false,
        }
    }

    #[inline]
    pub const fn effective_reload(&self) -> u32 {
        if self.reload == 0 {
            65_536
        } else {
            self.reload as u32
        }
    }

    pub fn write_ctrl(&mut self, val: u8) {
        let rw = (val >> 4) & 3;
        if rw == 0 {
            self.latch = self.counter;
            self.latched = true;
            self.read_hi = false;
            return;
        }
        self.rw_mode = rw;
        self.mode = (val >> 1) & 7;
        self.bcd = (val & 1) != 0;
        self.read_hi = false;
        self.write_hi = false;
        self.out_high = self.mode != 0;
    }

    pub fn write_data(&mut self, val: u8) {
        match self.rw_mode {
            1 => {
                self.reload = (self.reload & 0xFF00) | u16::from(val);
                self.counter = self.reload;
                self.running = true;
            }
            2 => {
                self.reload = (self.reload & 0x00FF) | (u16::from(val) << 8);
                self.counter = self.reload;
                self.running = true;
            }
            _ => {
                if !self.write_hi {
                    self.reload = (self.reload & 0xFF00) | u16::from(val);
                    self.write_hi = true;
                } else {
                    self.reload = (self.reload & 0x00FF) | (u16::from(val) << 8);
                    self.write_hi = false;
                    self.counter = self.reload;
                    self.running = true;
                }
            }
        }
    }

    pub fn read_data(&mut self) -> u8 {
        let v = if self.latched {
            self.latch
        } else {
            self.counter
        };
        match self.rw_mode {
            1 => {
                self.latched = false;
                (v & 0xFF) as u8
            }
            2 => {
                self.latched = false;
                (v >> 8) as u8
            }
            _ => {
                if !self.read_hi {
                    self.read_hi = true;
                    (v & 0xFF) as u8
                } else {
                    self.read_hi = false;
                    self.latched = false;
                    (v >> 8) as u8
                }
            }
        }
    }

    /// Advances this PIT channel by `ticks` input clocks; returns `true` on terminal reload/IRQ edge.
    pub fn step_ticks(&mut self, ticks: u32) -> bool {
        if !self.running || ticks == 0 {
            return false;
        }
        let period = self.effective_reload();
        let cur = if self.counter == 0 {
            period
        } else {
            u32::from(self.counter)
        };
        if ticks < cur {
            self.counter = (cur - ticks) as u16;
            false
        } else {
            let rem = (ticks - cur) % period;
            let next = if rem == 0 { period } else { period - rem };
            self.counter = (next & 0xFFFF) as u16;
            match self.mode {
                0 => {
                    self.out_high = true;
                    self.running = false;
                }
                2 | 3 | 6 | 7 => {
                    self.out_high = !self.out_high;
                }
                _ => {
                    self.out_high = true;
                }
            }
            true
        }
    }
}

/// Single 3-channel Intel 8253 PIT block (`$0040..$0046` or `$0050..$0056`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Pit8253 {
    pub ch: [PitChannel; 3],
    pub accum: u64,
}

impl Default for Pit8253 {
    fn default() -> Self {
        Self::new()
    }
}

impl Pit8253 {
    pub const fn new() -> Self {
        Self {
            ch: [PitChannel::new(), PitChannel::new(), PitChannel::new()],
            accum: 0,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    pub fn write_ctrl(&mut self, val: u8) {
        let sel = usize::from((val >> 6) & 3);
        if sel < 3 {
            self.ch[sel].write_ctrl(val);
        }
    }

    pub fn write_ch(&mut self, ch: usize, val: u8) {
        if ch < 3 {
            self.ch[ch].write_data(val);
        }
    }

    pub fn read_ch(&mut self, ch: usize) -> u8 {
        if ch < 3 {
            self.ch[ch].read_data()
        } else {
            0xFF
        }
    }

    /// Steps PIT by `cpu_cycles` at `cpu_clock_hz` -> returns `(ch0_irq, ch1_irq, ch2_irq)`.
    pub fn step_cpu_cycles(&mut self, cpu_cycles: u32, cpu_clock_hz: u32) -> (bool, bool, bool) {
        let denom = u64::from(cpu_clock_hz.max(1));
        self.accum += u64::from(cpu_cycles) * u64::from(FMTOWNS_PIT_CLOCK_HZ);
        let ticks = (self.accum / denom) as u32;
        self.accum %= denom;
        if ticks == 0 {
            return (false, false, false);
        }
        let c0 = self.ch[0].step_ticks(ticks);
        let c1 = self.ch[1].step_ticks(ticks);
        let c2 = self.ch[2].step_ticks(ticks);
        (c0, c1, c2)
    }

    /// Computes active Channel 1 beeper frequency in Hz (or `0.0` if stopped).
    #[inline]
    pub fn beeper_freq_hz(&self) -> f32 {
        if !self.ch[1].running {
            return 0.0;
        }
        let div = self.ch[1].effective_reload();
        if div == 0 {
            0.0
        } else {
            (FMTOWNS_PIT_CLOCK_HZ as f32) / (div as f32)
        }
    }
}

// ============================================================================
// NEC uPD71071 4-Channel 16-bit DMAC ($00A0..=$00AF)
// ============================================================================

/// Single uPD71071 DMA channel (Ch0=FDD, Ch1=SCSI, Ch2=Exp, Ch3=CD-ROM).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Upd71071Channel {
    pub base_addr: u32,
    pub cur_addr: u32,
    pub base_count: u16,
    pub cur_count: u16,
    pub mode: u8,
}

impl Upd71071Channel {
    /// True when channel transfers in 16-bit word units (`mode bit 0 == 1`).
    #[inline]
    pub const fn is_word_mode(&self) -> bool {
        (self.mode & 0x01) != 0
    }

    /// True when transfer writes from I/O device into guest memory (`mode bits 3..2 == 01`).
    #[inline]
    pub const fn is_io_to_mem(&self) -> bool {
        ((self.mode >> 2) & 0x03) == 1
    }

    /// True when transfer reads from guest memory into I/O device (`mode bits 3..2 == 10`).
    #[inline]
    pub const fn is_mem_to_io(&self) -> bool {
        ((self.mode >> 2) & 0x03) == 2
    }

    /// True when auto-initialization reloads `cur_addr`/`cur_count` on Terminal Count.
    #[inline]
    pub const fn auto_init(&self) -> bool {
        (self.mode & 0x10) != 0
    }

    /// Address step per byte/word transfer (`-1` or `+1` in bytes/words).
    #[inline]
    pub const fn decrement(&self) -> bool {
        (self.mode & 0x20) != 0
    }

    /// Remaining transfer unit count (`cur_count + 1`, bytes or 16-bit words).
    #[inline]
    pub const fn remaining_units(&self) -> u32 {
        (self.cur_count as u32) + 1
    }
}

/// Complete NEC uPD71071 4-Channel 16-bit DMAC with FM Towns 32-bit address extension.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Upd71071Dmac {
    pub ch: [Upd71071Channel; 4],
    pub selected_ch: u8,
    pub base_view: bool,
    pub word_bus: bool,
    pub device_ctrl: u16,
    pub status: u8,
    pub request: u8,
    pub mask: u8,
}

impl Default for Upd71071Dmac {
    fn default() -> Self {
        Self::new()
    }
}

impl Upd71071Dmac {
    pub const fn new() -> Self {
        Self {
            ch: [Upd71071Channel {
                base_addr: 0,
                cur_addr: 0,
                base_count: 0,
                cur_count: 0,
                mode: 0,
            }; 4],
            selected_ch: 0,
            base_view: false,
            word_bus: true,
            device_ctrl: 0,
            status: 0,
            request: 0,
            mask: 0x0F, // All 4 channels masked on reset
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    #[inline]
    pub const fn is_channel_enabled(&self, channel: usize) -> bool {
        channel < 4 && (self.mask & (1u8 << channel)) == 0 && (self.device_ctrl & 0x0004) == 0
    }

    #[inline]
    pub fn set_tc(&mut self, channel: usize) {
        if channel < 4 {
            self.status |= 1u8 << channel;
            if self.ch[channel].auto_init() {
                self.ch[channel].cur_addr = self.ch[channel].base_addr;
                self.ch[channel].cur_count = self.ch[channel].base_count;
            } else {
                self.ch[channel].cur_count = 0xFFFF;
            }
        }
    }

    pub fn read_port(&mut self, port: u16) -> u8 {
        let idx = usize::from(self.selected_ch & 3);
        let c = self.ch[idx];
        let count = if self.base_view {
            c.base_count
        } else {
            c.cur_count
        };
        let addr = if self.base_view {
            c.base_addr
        } else {
            c.cur_addr
        };
        match port {
            0x00A0 => u8::from(self.word_bus) << 1,
            0x00A1 => (self.selected_ch & 3) | (u8::from(self.base_view) << 2),
            0x00A2 => (count & 0xFF) as u8,
            0x00A3 => (count >> 8) as u8,
            0x00A4 => (addr & 0xFF) as u8,
            0x00A5 => ((addr >> 8) & 0xFF) as u8,
            0x00A6 => ((addr >> 16) & 0xFF) as u8,
            0x00A7 => ((addr >> 24) & 0xFF) as u8,
            0x00A8 => (self.device_ctrl & 0xFF) as u8,
            0x00A9 => (self.device_ctrl >> 8) as u8,
            0x00AA => c.mode,
            0x00AB => {
                let st = self.status;
                // Reading Status clears latched TC flags (bits 0..3)
                self.status &= 0xF0;
                st
            }
            0x00AE => self.request,
            0x00AF => self.mask,
            _ => 0xFF,
        }
    }

    pub fn write_port(&mut self, port: u16, val: u8) {
        let idx = usize::from(self.selected_ch & 3);
        match port {
            0x00A0 => {
                if (val & 0x01) != 0 {
                    self.reset();
                }
                self.word_bus = (val & 0x02) != 0;
            }
            0x00A1 => {
                self.selected_ch = val & 3;
                self.base_view = (val & 0x04) != 0;
            }
            0x00A2 => {
                let c = &mut self.ch[idx];
                c.base_count = (c.base_count & 0xFF00) | u16::from(val);
                if !self.base_view {
                    c.cur_count = (c.cur_count & 0xFF00) | u16::from(val);
                }
            }
            0x00A3 => {
                let c = &mut self.ch[idx];
                c.base_count = (c.base_count & 0x00FF) | (u16::from(val) << 8);
                if !self.base_view {
                    c.cur_count = (c.cur_count & 0x00FF) | (u16::from(val) << 8);
                }
            }
            0x00A4 => {
                let c = &mut self.ch[idx];
                c.base_addr = (c.base_addr & 0xFFFF_FF00) | u32::from(val);
                if !self.base_view {
                    c.cur_addr = (c.cur_addr & 0xFFFF_FF00) | u32::from(val);
                }
            }
            0x00A5 => {
                let c = &mut self.ch[idx];
                c.base_addr = (c.base_addr & 0xFFFF_00FF) | (u32::from(val) << 8);
                if !self.base_view {
                    c.cur_addr = (c.cur_addr & 0xFFFF_00FF) | (u32::from(val) << 8);
                }
            }
            0x00A6 => {
                let c = &mut self.ch[idx];
                c.base_addr = (c.base_addr & 0xFF00_FFFF) | (u32::from(val) << 16);
                if !self.base_view {
                    c.cur_addr = (c.cur_addr & 0xFF00_FFFF) | (u32::from(val) << 16);
                }
            }
            0x00A7 => {
                // FM Towns 32-bit physical DMA high byte
                let c = &mut self.ch[idx];
                c.base_addr = (c.base_addr & 0x00FF_FFFF) | (u32::from(val) << 24);
                if !self.base_view {
                    c.cur_addr = (c.cur_addr & 0x00FF_FFFF) | (u32::from(val) << 24);
                }
            }
            0x00A8 => {
                self.device_ctrl = (self.device_ctrl & 0xFF00) | u16::from(val);
            }
            0x00A9 => {
                self.device_ctrl = (self.device_ctrl & 0x00FF) | (u16::from(val) << 8);
            }
            0x00AA => {
                self.ch[idx].mode = val;
            }
            0x00AE => {
                self.request = val & 0x0F;
            }
            0x00AF => {
                self.mask = val & 0x0F;
            }
            _ => {}
        }
    }
}

// ============================================================================
// Ricoh RF5C01 (RP5C15) Real-Time Clock ($0070 Data / $0080 Strobe)
// ============================================================================

/// Deterministic Ricoh RF5C01 / RP5C15 calendar RTC (epoch `1993-04-01 00:00:00` Thu).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RtcRf5c01 {
    pub year: u8,   // 0..=99 (93 -> 1993)
    pub month: u8,  // 1..=12
    pub day: u8,    // 1..=31
    pub dow: u8,    // 0=Sun..=6=Sat
    pub hour: u8,   // 0..=23
    pub minute: u8, // 0..=59
    pub second: u8, // 0..=59
    pub frame_accum: u16,
    pub mode_reg: u8,
    pub reg_addr: u8,
    pub data_latch: u8,
    pub bank1_regs: [u8; 13],
}

impl Default for RtcRf5c01 {
    fn default() -> Self {
        Self::new()
    }
}

impl RtcRf5c01 {
    pub const fn new() -> Self {
        let mut bank1 = [0u8; 13];
        bank1[0x0A] = 1; // 24-hour mode enabled
        bank1[0x0B] = 1; // 1993 is leap+1
        Self {
            year: 93,
            month: 4,
            day: 1,
            dow: 4, // Thursday
            hour: 0,
            minute: 0,
            second: 0,
            frame_accum: 0,
            mode_reg: 0x08, // Timer enable bit 3 set, Bank 0
            reg_addr: 0,
            data_latch: 0,
            bank1_regs: bank1,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Advances deterministic calendar clock by 1 video frame (`fps` frames per second).
    pub fn tick_frame(&mut self, fps: u16) {
        if (self.mode_reg & 0x08) == 0 {
            return;
        }
        self.frame_accum = self.frame_accum.wrapping_add(1);
        if self.frame_accum >= fps.max(1) {
            self.frame_accum = 0;
            self.tick_second();
        }
    }

    pub fn tick_second(&mut self) {
        self.second += 1;
        if self.second < 60 {
            return;
        }
        self.second = 0;
        self.minute += 1;
        if self.minute < 60 {
            return;
        }
        self.minute = 0;
        self.hour += 1;
        if self.hour < 24 {
            return;
        }
        self.hour = 0;
        self.dow = (self.dow + 1) % 7;
        let max_day = match self.month {
            2 => {
                if self.year.is_multiple_of(4) {
                    29
                } else {
                    28
                }
            }
            4 | 6 | 9 | 11 => 30,
            _ => 31,
        };
        self.day += 1;
        if self.day > max_day {
            self.day = 1;
            self.month += 1;
            if self.month > 12 {
                self.month = 1;
                self.year = (self.year + 1) % 100;
            }
        }
    }

    /// Reads 4-bit BCD register `reg` (`0..=15`) according to current mode bank.
    pub fn read_reg(&self, reg: u8) -> u8 {
        let r = reg & 0x0F;
        match r {
            0x0D => self.mode_reg & 0x0F,
            0x0E | 0x0F => 0,
            _ if (self.mode_reg & 0x01) != 0 => self.bank1_regs[usize::from(r)] & 0x0F,
            0x00 => self.second % 10,
            0x01 => self.second / 10,
            0x02 => self.minute % 10,
            0x03 => self.minute / 10,
            0x04 => self.hour % 10,
            0x05 => self.hour / 10,
            0x06 => self.dow & 0x07,
            0x07 => self.day % 10,
            0x08 => self.day / 10,
            0x09 => self.month % 10,
            0x0A => self.month / 10,
            0x0B => self.year % 10,
            0x0C => self.year / 10,
            _ => 0,
        }
    }

    /// Writes 4-bit BCD value to register `reg` (`0..=15`).
    pub fn write_reg(&mut self, reg: u8, val: u8) {
        let r = reg & 0x0F;
        let nib = val & 0x0F;
        match r {
            0x0D => self.mode_reg = nib,
            0x0E => {}
            0x0F => {
                if (nib & 0x01) != 0 {
                    self.frame_accum = 0;
                }
            }
            _ if (self.mode_reg & 0x01) != 0 => {
                self.bank1_regs[usize::from(r)] = nib;
            }
            0x00 => self.second = ((self.second / 10) * 10 + nib.min(9)).min(59),
            0x01 => self.second = (nib.min(5) * 10 + (self.second % 10)).min(59),
            0x02 => self.minute = ((self.minute / 10) * 10 + nib.min(9)).min(59),
            0x03 => self.minute = (nib.min(5) * 10 + (self.minute % 10)).min(59),
            0x04 => self.hour = ((self.hour / 10) * 10 + nib.min(9)).min(23),
            0x05 => self.hour = (nib.min(2) * 10 + (self.hour % 10)).min(23),
            0x06 => self.dow = nib % 7,
            0x07 => self.day = ((self.day / 10) * 10 + nib.min(9)).clamp(1, 31),
            0x08 => self.day = (nib.min(3) * 10 + (self.day % 10)).clamp(1, 31),
            0x09 => self.month = ((self.month / 10) * 10 + nib.min(9)).clamp(1, 12),
            0x0A => self.month = (nib.min(1) * 10 + (self.month % 10)).clamp(1, 12),
            0x0B => self.year = ((self.year / 10) * 10 + nib.min(9)).min(99),
            0x0C => self.year = (nib.min(9) * 10 + (self.year % 10)).min(99),
            _ => {}
        }
    }

    /// Reads FM Towns port `$0070` (lower nibble = selected RTC register data).
    #[inline]
    pub fn read_data_port(&self) -> u8 {
        self.read_reg(self.reg_addr) & 0x0F
    }

    /// Writes FM Towns port `$0070` (latches nibble for subsequent `$0080` strobe).
    #[inline]
    pub fn write_data_port(&mut self, val: u8) {
        self.data_latch = val & 0x0F;
    }

    /// Writes FM Towns port `$0080` (RTC register select/write control strobe).
    ///
    /// - `bit 7` (`0x80`): Address Latch Enable (latches `data_latch` into `reg_addr`)
    /// - `bit 2` (`0x04`): Write Strobe (writes `data_latch` into `reg_addr`)
    /// - `bit 1` (`0x02`): Read Strobe
    pub fn write_ctrl_port(&mut self, val: u8) {
        if (val & 0x80) != 0 {
            self.reg_addr = self.data_latch & 0x0F;
        }
        if (val & 0x04) != 0 {
            self.write_reg(self.reg_addr, self.data_latch);
        }
    }

    /// Packs current RTC date/time into 7 BCD bytes `[YY, MM, DD, DOW, HH, MI, SS]`.
    pub const fn to_bcd_bytes(&self) -> [u8; 7] {
        [
            ((self.year / 10) << 4) | (self.year % 10),
            ((self.month / 10) << 4) | (self.month % 10),
            ((self.day / 10) << 4) | (self.day % 10),
            self.dow & 7,
            ((self.hour / 10) << 4) | (self.hour % 10),
            ((self.minute / 10) << 4) | (self.minute % 10),
            ((self.second / 10) << 4) | (self.second % 10),
        ]
    }
}

// ============================================================================
// FM Towns Serial Keyboard Controller ($0600 / $0602 / $0604)
// ============================================================================

/// FM Towns 16×8 Keyboard Serial Controller producing 2-byte Towns scan packets + IRQ1.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FmTownsKeyboard {
    pub prev_matrix: [u8; 16],
    pub layout: u8,
    pub fifo: VecDeque<u8>,
    pub irq_enabled: bool,
    pub irq_pending: bool,
    pub last_data: u8,
}

impl Default for FmTownsKeyboard {
    fn default() -> Self {
        Self::new()
    }
}

impl FmTownsKeyboard {
    pub fn new() -> Self {
        Self {
            prev_matrix: [0u8; 16],
            layout: 0,
            fifo: VecDeque::with_capacity(64),
            irq_enabled: true,
            irq_pending: false,
            last_data: 0,
        }
    }

    pub fn reset(&mut self) {
        self.prev_matrix = [0u8; 16];
        self.fifo.clear();
        self.irq_enabled = true;
        self.irq_pending = false;
        self.last_data = 0;
    }

    /// Computes active modifier bits for FM Towns keyboard packet byte 0:
    /// bit 2 = SHIFT (`0x53`), bit 3 = CTRL (`0x52`), bit 4 = ALT (`0x56`).
    #[inline]
    fn modifier_bits(matrix: &[u8; 16]) -> u8 {
        let mut m = 0u8;
        let is_set = |sc: u8| -> bool { (matrix[(sc >> 3) as usize] & (1u8 << (sc & 7))) != 0 };
        if is_set(0x53) {
            m |= 0x04; // SHIFT
        }
        if is_set(0x52) {
            m |= 0x08; // CTRL
        }
        if is_set(0x56) {
            m |= 0x10; // ALT
        }
        m
    }

    /// Diffs the 16×8 keyboard matrix and enqueues 2-byte FM Towns make/break scan packets.
    /// Returns `true` if a new keyboard IRQ1 should be raised.
    pub fn apply_matrix(&mut self, matrix: [u8; 16], layout: u8) -> bool {
        self.layout = layout;
        let mods = Self::modifier_bits(&matrix);
        let mut raised = false;
        for (row, &row_bits) in matrix.iter().enumerate() {
            let diff = row_bits ^ self.prev_matrix[row];
            if diff == 0 {
                continue;
            }
            for col in 0..8usize {
                let bit = 1u8 << col;
                if (diff & bit) != 0 {
                    let sc = ((row << 3) | col) as u8;
                    let pressed = (row_bits & bit) != 0;
                    if self.fifo.len() < 62 {
                        let header = if pressed { 0xA0 | mods } else { 0xB0 | mods };
                        self.fifo.push_back(header);
                        self.fifo.push_back(sc & 0x7F);
                        raised = true;
                    }
                }
            }
        }
        self.prev_matrix = matrix;
        if raised && self.irq_enabled {
            self.irq_pending = true;
            true
        } else {
            false
        }
    }

    #[inline]
    pub fn read_data(&mut self) -> u8 {
        if let Some(b) = self.fifo.pop_front() {
            self.last_data = b;
            if self.fifo.is_empty() {
                self.irq_pending = false;
            }
            b
        } else {
            self.last_data
        }
    }

    #[inline]
    pub fn read_status(&self) -> u8 {
        // bit 0 = RxRDY (data available in FIFO), bit 1 = TxRDY (always ready)
        let mut st = 0x02u8;
        if !self.fifo.is_empty() {
            st |= 0x01;
        }
        st
    }

    pub fn write_cmd(&mut self, val: u8) {
        if val == 0xA1 || val == 0xA0 {
            self.fifo.clear();
            self.irq_pending = false;
        }
    }

    #[inline]
    pub const fn read_irq_ctrl(&self) -> u8 {
        (if self.irq_enabled { 1 } else { 0 }) | (if self.irq_pending { 2 } else { 0 })
    }

    pub fn write_irq_ctrl(&mut self, val: u8) {
        self.irq_enabled = (val & 0x01) != 0;
        if !self.irq_enabled {
            self.irq_pending = false;
        }
    }

    /// Count of currently pressed keys across all 128 matrix positions.
    #[inline]
    pub fn pressed_key_count(&self) -> u8 {
        let mut n = 0u8;
        for &row in &self.prev_matrix {
            n = n.saturating_add(row.count_ones() as u8);
        }
        n
    }
}

// ============================================================================
// 2P 2/6-Button FM Towns Pads & 2-Button Bus Mouse ($04D0 / $04D2 / $04D6)
// ============================================================================

/// FM Towns Gameport controller handling 2P 2/6-button Towns Pads + 2-button Bus Mouse.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FmTownsGameport {
    /// Active-high 32-bit `InputFrame::pad_buttons` for P1 and P2.
    pub pads: [u32; 2],
    /// Accumulated relative Bus Mouse deltas clamped to signed 8-bit (`-127..=127`).
    pub mouse_dx: i16,
    pub mouse_dy: i16,
    /// Bus Mouse buttons (`bit 0` = Left, `bit 1` = Right).
    pub mouse_buttons: u8,
    /// Last value written to `$04D6` COM/Strobe output register.
    pub com_out: u8,
    /// Mouse 4-nibble readout phase (`0=X_hi, 1=X_lo, 2=Y_hi, 3=Y_lo`).
    pub mouse_phase: u8,
    /// Latched 8-bit mouse deltas for current 4-nibble readout sequence.
    pub mouse_latched_x: i8,
    pub mouse_latched_y: i8,
}

impl FmTownsGameport {
    pub const fn new() -> Self {
        Self {
            pads: [0; 2],
            mouse_dx: 0,
            mouse_dy: 0,
            mouse_buttons: 0,
            com_out: 0,
            mouse_phase: 0,
            mouse_latched_x: 0,
            mouse_latched_y: 0,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Updates pad and relative mouse states from canonical 128-byte [`InputFrame`].
    pub fn apply_input(&mut self, input: &InputFrame) {
        self.pads[0] = input.pad_buttons[0] | input.pad_buttons[2];
        self.pads[1] = input.pad_buttons[1] | input.pad_buttons[3];
        self.mouse_dx = self
            .mouse_dx
            .saturating_add(input.pointer_x)
            .clamp(-127, 127);
        self.mouse_dy = self
            .mouse_dy
            .saturating_add(input.pointer_y)
            .clamp(-127, 127);
        self.mouse_buttons = input.pointer_buttons & 0x03;
    }

    /// Encodes one 6-button Towns Pad port byte (active-low bits `0..5`).
    ///
    /// - When `extended == false` (`COM = 0`):
    ///   - `bit 0`: UP, `bit 1`: DOWN, `bit 2`: LEFT, `bit 3`: RIGHT, `bit 4`: A, `bit 5`: B
    ///   - `SELECT` pulls LEFT+RIGHT low simultaneously (`bits 2 & 3 = 0`)
    ///   - `RUN` (`START`) pulls UP+DOWN low simultaneously (`bits 0 & 1 = 0`)
    /// - When `extended == true` (`COM = 1`, 6-button Towns Pad extra buttons):
    ///   - `bit 0`: Z, `bit 1`: Y, `bit 2`: X, `bit 3`: C (`R | L`), `bit 4`: A, `bit 5`: B
    #[inline]
    pub const fn encode_pad_byte(bits: u32, extended: bool) -> u8 {
        let mut out = 0x3Fu8; // Active-low 6-bit pad lines (bits 7..6 = 0)
        if !extended {
            if (bits & button_bits::UP) != 0 {
                out &= !0x01;
            }
            if (bits & button_bits::DOWN) != 0 {
                out &= !0x02;
            }
            if (bits & button_bits::LEFT) != 0 {
                out &= !0x04;
            }
            if (bits & button_bits::RIGHT) != 0 {
                out &= !0x08;
            }
            if (bits & button_bits::SELECT) != 0 {
                out &= !0x0C; // LEFT + RIGHT
            }
            if (bits & button_bits::START) != 0 {
                out &= !0x03; // UP + DOWN (RUN)
            }
            if (bits & button_bits::A) != 0 {
                out &= !0x10;
            }
            if (bits & button_bits::B) != 0 {
                out &= !0x20;
            }
        } else {
            if (bits & button_bits::Z) != 0 {
                out &= !0x01;
            }
            if (bits & button_bits::Y) != 0 {
                out &= !0x02;
            }
            if (bits & button_bits::X) != 0 {
                out &= !0x04;
            }
            if (bits & (button_bits::R | button_bits::L)) != 0 {
                out &= !0x08;
            }
            if (bits & button_bits::A) != 0 {
                out &= !0x10;
            }
            if (bits & button_bits::B) != 0 {
                out &= !0x20;
            }
        }
        out
    }

    /// Reads Port 1 (`$04D0`): Player 1 Towns Pad (or 2-button Bus Mouse when Mouse strobe active).
    pub fn read_port1(&self) -> u8 {
        // When bit 0 of com_out is low and bit 4 toggles mouse mode, or standard pad readout:
        if (self.com_out & 0x40) != 0 {
            // Explicit Bus Mouse nibble readout on Port 1
            return self.read_mouse_nibble();
        }
        let extended = (self.com_out & 0x10) != 0;
        Self::encode_pad_byte(self.pads[0], extended)
    }

    /// Reads Port 2 (`$04D2`): Player 2 Towns Pad (or Bus Mouse when Mouse strobe bit 7 set).
    pub fn read_port2(&self) -> u8 {
        if (self.com_out & 0x80) != 0 {
            return self.read_mouse_nibble();
        }
        let extended = (self.com_out & 0x20) != 0;
        Self::encode_pad_byte(self.pads[1], extended)
    }

    /// Reads one 4-bit nibble of the FM Towns Bus Mouse + active-low Left/Right buttons.
    #[inline]
    pub fn read_mouse_nibble(&self) -> u8 {
        let nib = match self.mouse_phase & 3 {
            0 => ((self.mouse_latched_x as u8) >> 4) & 0x0F,
            1 => (self.mouse_latched_x as u8) & 0x0F,
            2 => ((self.mouse_latched_y as u8) >> 4) & 0x0F,
            _ => (self.mouse_latched_y as u8) & 0x0F,
        };
        let mut btns = 0x30u8;
        if (self.mouse_buttons & 0x01) != 0 {
            btns &= !0x10; // Left button active-low
        }
        if (self.mouse_buttons & 0x02) != 0 {
            btns &= !0x20; // Right button active-low
        }
        btns | nib
    }

    /// Writes `$04D6` COM/Strobe register (selects 6-button extended phase & advances mouse latch).
    pub fn write_com(&mut self, val: u8) {
        let prev_strobe = (self.com_out & 0x10) != 0;
        let next_strobe = (val & 0x10) != 0;
        let prev_mouse = (self.com_out & 0xC0) != 0;
        let next_mouse = (val & 0xC0) != 0;
        if next_mouse && !prev_mouse {
            self.mouse_latched_x = self.mouse_dx.clamp(-127, 127) as i8;
            self.mouse_latched_y = self.mouse_dy.clamp(-127, 127) as i8;
            self.mouse_dx = 0;
            self.mouse_dy = 0;
            self.mouse_phase = 0;
        } else if next_mouse && prev_strobe != next_strobe {
            self.mouse_phase = (self.mouse_phase + 1) & 3;
        }
        self.com_out = val;
    }

    /// Consumes and returns accumulated `(dx, dy, buttons)` for HLE Towns Mouse BIOS (`INT 90h`).
    pub fn consume_mouse_deltas(&mut self) -> (i8, i8, u8) {
        let dx = self.mouse_dx.clamp(-127, 127) as i8;
        let dy = self.mouse_dy.clamp(-127, 127) as i8;
        self.mouse_dx = 0;
        self.mouse_dy = 0;
        (dx, dy, self.mouse_buttons)
    }
}

// ============================================================================
// Complete FM Towns Motherboard Chipset
// ============================================================================

/// Complete Fujitsu FM Towns motherboard chipset state (serializable into SaveState).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FmTownsChipset {
    pub pic: DualPic,
    pub pit0: Pit8253,
    pub pit1: Pit8253,
    pub dma: Upd71071Dmac,
    pub rtc: RtcRf5c01,
    pub kbd: FmTownsKeyboard,
    pub gameport: FmTownsGameport,
    /// Active hardware profile (determines `$0030/$0031` Machine ID & clock ratios).
    pub profile: FmTownsProfile,
    /// `$0020` system control / soft-reset flag.
    pub soft_reset_requested: bool,
    /// `$0028` NMI mask (`bit 0 = 1` enables NMI).
    pub nmi_mask: u8,
    /// `$0060` Timer IRQ0 & Beeper control (`bit 0` = Timer0 IRQ flag, `bit 7` = Timer0 IRQ enable, `bit 2` = Beeper enable).
    pub timer_ctrl_60: u8,
    /// `$0404` Low-memory VRAM/BIOS window control (`bit 7 = 1` maps VRAM/BIOS in 1 MiB space).
    pub sys_mem_ctrl_404: u8,
    /// `$0480` Boot ROM / VRAM low-window switch (`bit 0 = 0` maps BIOS at `$F8000..$FFFFF`, `1` = RAM).
    pub rom_vram_ctrl_480: u8,
    /// `$0484` System wait / A20 gate control (`true` by default on 386DX FM Towns).
    pub a20_enabled: bool,
    /// Free-running 1 µs counter (`$0026/$0027`, increments at 1 MHz).
    pub free_run_us: u16,
    pub free_run_accum: u64,
    /// Kanji ROM I/O port address latches (`$FF94` JIS hi, `$FF95` JIS lo, `$FF96`/`$FF97` row read).
    pub kanji_jis_hi: u8,
    pub kanji_jis_lo: u8,
    pub kanji_row_cursor: u8,
    /// 8 KiB battery-backed CMOS RAM (`$C214_0000..$C214_1FFF`, `$000D_8000..$000D_9FFF`, I/O `$3000..$4FFF`).
    pub cmos_ram: Vec<u8>,
    pub cmos_dirty: bool,
}

impl FmTownsChipset {
    pub fn new(profile: FmTownsProfile) -> Self {
        let mut cmos = vec![0u8; FMTOWNS_CMOS_BYTES];
        Self::init_default_cmos(&mut cmos, profile);
        Self {
            pic: DualPic::new(),
            pit0: Pit8253::new(),
            pit1: Pit8253::new(),
            dma: Upd71071Dmac::new(),
            rtc: RtcRf5c01::new(),
            kbd: FmTownsKeyboard::new(),
            gameport: FmTownsGameport::new(),
            profile,
            soft_reset_requested: false,
            nmi_mask: 0,
            timer_ctrl_60: 0x80, // Timer0 IRQ enabled, beeper off
            sys_mem_ctrl_404: 0x80,
            rom_vram_ctrl_480: 0x00, // Boot ROM mirrored at $F8000..$FFFFF at reset
            a20_enabled: true,
            free_run_us: 0,
            free_run_accum: 0,
            kanji_jis_hi: 0x21,
            kanji_jis_lo: 0x21,
            kanji_row_cursor: 0,
            cmos_ram: cmos,
            cmos_dirty: false,
        }
    }

    /// Initializes clean-room default FM Towns CMOS header & boot priority order
    /// (CD-ROM -> FDD0 -> HDD0) with valid 16-bit additive checksum.
    pub fn init_default_cmos(cmos: &mut [u8], profile: FmTownsProfile) {
        if cmos.len() < 64 {
            return;
        }
        cmos.fill(0);
        // Clean-room magic header ("FMTOWNS\0")
        cmos[0..8].copy_from_slice(b"FMTOWNS\0");
        // Boot priority order: 0 = CD-ROM, 1 = FDD0, 2 = HDD0
        cmos[0x08] = 0x00;
        cmos[0x09] = 0x01;
        cmos[0x0A] = 0x02;
        cmos[0x0B] = profile.default_ram_mb();
        let id = profile.machine_id_word().to_le_bytes();
        cmos[0x0C] = id[0];
        cmos[0x0D] = id[1];
        // Simple deterministic checksum in bytes 0x0E..0x10
        let mut sum = 0u16;
        for &b in &cmos[0..0x0E] {
            sum = sum.wrapping_add(u16::from(b));
        }
        let [lo, hi] = sum.to_le_bytes();
        cmos[0x0E] = lo;
        cmos[0x0F] = hi;
    }

    /// Resets volatile chipset registers while preserving battery-backed 8 KiB CMOS RAM.
    pub fn reset(&mut self, profile: FmTownsProfile) {
        self.profile = profile;
        self.pic.reset();
        self.pit0.reset();
        self.pit1.reset();
        self.dma.reset();
        self.kbd.reset();
        self.gameport.reset();
        self.soft_reset_requested = false;
        self.nmi_mask = 0;
        self.timer_ctrl_60 = 0x80;
        self.sys_mem_ctrl_404 = 0x80;
        self.rom_vram_ctrl_480 = 0x00;
        self.a20_enabled = true;
        self.free_run_us = 0;
        self.free_run_accum = 0;
        self.kanji_jis_hi = 0x21;
        self.kanji_jis_lo = 0x21;
        self.kanji_row_cursor = 0;
    }

    /// Reads 1 byte from the 8 KiB battery-backed CMOS RAM.
    #[inline]
    pub fn read_cmos(&self, offset: usize) -> u8 {
        self.cmos_ram
            .get(offset & (FMTOWNS_CMOS_BYTES - 1))
            .copied()
            .unwrap_or(0)
    }

    /// Writes 1 byte into the 8 KiB battery-backed CMOS RAM and marks CMOS dirty.
    #[inline]
    pub fn write_cmos(&mut self, offset: usize, val: u8) {
        let idx = offset & (FMTOWNS_CMOS_BYTES - 1);
        if idx < self.cmos_ram.len() && self.cmos_ram[idx] != val {
            self.cmos_ram[idx] = val;
            self.cmos_dirty = true;
        }
    }

    /// Loads external 8 KiB CMOS save bytes (Slot `4`).
    pub fn load_cmos_bytes(&mut self, bytes: &[u8]) {
        self.cmos_ram.resize(FMTOWNS_CMOS_BYTES, 0);
        self.cmos_ram.fill(0);
        let n = bytes.len().min(FMTOWNS_CMOS_BYTES);
        self.cmos_ram[..n].copy_from_slice(&bytes[..n]);
        self.cmos_dirty = false;
    }

    /// Steps PIT #0, PIT #1, and the 1 µs free-running counter by `cpu_cycles`.
    pub fn step_cycles(&mut self, cpu_cycles: u32) {
        let clock = self.profile.cpu_clock_hz();
        let (t0_irq, _t1, _t2) = self.pit0.step_cpu_cycles(cpu_cycles, clock);
        if t0_irq && (self.timer_ctrl_60 & 0x80) != 0 {
            self.timer_ctrl_60 |= 0x01;
            self.pic.raise_irq(irq::TIMER);
        }
        let _ = self.pit1.step_cpu_cycles(cpu_cycles, clock);

        // Advance 1 µs free-running counter (`$0026/$0027`)
        self.free_run_accum += u64::from(cpu_cycles) * 1_000_000u64;
        let denom = u64::from(clock.max(1));
        let us = (self.free_run_accum / denom) as u16;
        self.free_run_accum %= denom;
        self.free_run_us = self.free_run_us.wrapping_add(us);
    }

    /// Returns active PIT #0 Ch1 beeper frequency in Hz when enabled via `$0060 bit 2`.
    #[inline]
    pub fn active_beeper_hz(&self) -> f32 {
        if (self.timer_ctrl_60 & 0x04) != 0 {
            self.pit0.beeper_freq_hz()
        } else {
            0.0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pic_cascade_pit_beeper_rtc_dmac_and_input_unit_checks() {
        // 1. Dual PIC cascade & EOI
        let mut pic = DualPic::new();
        pic.raise_irq(irq::VSYNC); // IRQ11 -> Slave line 3 -> vector 0x4B
        assert_eq!(pic.ack_irq(), Some(0x4B));
        assert_eq!(pic.ack_irq(), None);
        pic.slave.write_cmd(0x20);
        pic.master.write_cmd(0x20);
        pic.raise_irq(irq::TIMER); // IRQ0 -> Master line 0 -> vector 0x40
        assert_eq!(pic.ack_irq(), Some(0x40));

        // 2. PIT Ch1 beeper frequency calculation
        let mut pit = Pit8253::new();
        pit.write_ctrl(0x76); // Ch1 LSB/MSB Mode 3
        pit.write_ch(1, 0x33);
        pit.write_ch(1, 0x01); // divider 307 -> ~1000.65 Hz
        assert!((pit.beeper_freq_hz() - 1000.65).abs() < 2.0);

        // 3. uPD71071 32-bit address & auto-init reload
        let mut dmac = Upd71071Dmac::new();
        dmac.write_port(0x00A1, 0x01); // Ch1
        dmac.write_port(0x00A2, 0xFF);
        dmac.write_port(0x00A3, 0x01); // count = 511 (512 units)
        dmac.write_port(0x00A4, 0x00);
        dmac.write_port(0x00A5, 0x10);
        dmac.write_port(0x00A6, 0x02);
        dmac.write_port(0x00A7, 0x80); // 0x8002_1000
        dmac.write_port(0x00AA, 0x15); // auto-init + I/O->Mem + word mode
        assert_eq!(dmac.ch[1].cur_addr, 0x8002_1000);
        assert!(dmac.ch[1].is_word_mode() && dmac.ch[1].is_io_to_mem() && dmac.ch[1].auto_init());
        dmac.ch[1].cur_addr = 0x8002_1200;
        dmac.set_tc(1);
        assert_eq!(dmac.ch[1].cur_addr, 0x8002_1000); // Auto-init reloaded!

        // 4. Ricoh RF5C01 deterministic RTC register read/write & date rollover
        let mut rtc = RtcRf5c01::new();
        rtc.write_data_port(0x0B); // Year low nibble register
        rtc.write_ctrl_port(0x80); // Address latch
        assert_eq!(rtc.read_data_port(), 3); // 1993 -> '3'
        for _ in 0..60 {
            rtc.tick_frame(60);
        }
        assert_eq!(rtc.second, 1);

        // 5. Keyboard 16x8 matrix serial make/break packets
        let mut kbd = FmTownsKeyboard::new();
        let mut mat = [0u8; 16];
        mat[0] = 0x02; // Scan code 0x01 (ESC)
        assert!(kbd.apply_matrix(mat, 1));
        assert_eq!(kbd.read_data(), 0xA0); // Make header
        assert_eq!(kbd.read_data(), 0x01); // ESC scan code
        assert!(kbd.apply_matrix([0u8; 16], 1));
        assert_eq!(kbd.read_data(), 0xB0); // Break header
        assert_eq!(kbd.read_data(), 0x01);

        // 6. Bus Mouse 4-nibble readout
        let mut gp = FmTownsGameport::new();
        let mut inp = InputFrame::neutral();
        inp.pointer_x = 0x3A;
        inp.pointer_y = -16; // 0xF0
        inp.pointer_buttons = 0x01; // Left
        gp.apply_input(&inp);
        gp.write_com(0x40); // Latch mouse on port 1 (phase 0 = X_hi)
        assert_eq!(gp.read_port1(), 0x23); // Left low (bit 4=0, bit 5=1) | 0x3
        gp.write_com(0x50); // Toggle strobe -> phase 1 (X_lo)
        assert_eq!(gp.read_port1(), 0x2A);
        gp.write_com(0x40); // Phase 2 (Y_hi = 0xF)
        assert_eq!(gp.read_port1(), 0x2F);
        gp.write_com(0x50); // Phase 3 (Y_lo = 0x0)
        assert_eq!(gp.read_port1(), 0x20);
    }
}
