// SPDX-License-Identifier: MIT
//! Complete clean-room NEC PC-9801 / PC-9821 motherboard chipset:
//! - Dual Intel 8259A PIC (Master `$00/$02` IRQ0..7, Slave `$08/$0A` IRQ8..15)
//! - Intel 8253/8254 PIT (`$71/$73/$75/$77` Ch0 IRQ0, Ch1 beeper, Ch2 serial)
//! - Intel 8237A 4-channel DMA + PC-98 24-bit bank registers (`$01..$1F`, `$21/$23/$25/$27`)
//! - NEC uPD4990A Calendar RTC (`$20` serial + deterministic BCD clock for `INT 1Ch`)
//! - Intel 8255 PPI (`$31/$33/$35/$37` system switches, buzzer gate `$37` `0x06`/`0x07`)
//! - Intel 8251 USART Keyboard (`$41/$43`, 16×8 scan matrix -> IRQ1 FIFO) & Serial (`$30/$32`)
//! - PC-98 Bus Mouse i8255 (`$7FD9..=$7FDF` relative delta + 2 buttons + IRQ13)
//! - A20 Gate (`$F2`/`$F6`), CPU Reset (`$F0`), ITF Switch (`$53D`), DMA Bank (`$439`), PCI stubs.

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};
use wasmulator_core_api::InputFrame;

// ============================================================================
// Dual Intel 8259A Programmable Interrupt Controller (PIC)
// ============================================================================

/// PC-98 IRQ line numbers (0..7 = Master, 8..15 = Slave).
pub mod irq {
    pub const PIT: u8 = 0;
    pub const KEYBOARD: u8 = 1;
    pub const VSYNC: u8 = 2;
    pub const RS232C: u8 = 4;
    pub const CASCADE: u8 = 7;
    pub const PRINTER: u8 = 8;
    pub const HDD_IDE: u8 = 9;
    pub const FDD_640K: u8 = 10;
    pub const FDD_1M: u8 = 11;
    pub const SOUND: u8 = 12;
    pub const MOUSE: u8 = 13;
}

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

    pub fn read_cmd(&self) -> u8 {
        if self.read_isr {
            self.isr
        } else {
            self.irr
        }
    }

    pub fn read_data(&self) -> u8 {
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
                    // Non-specific EOI: clear highest-priority ISR bit
                    if self.isr != 0 {
                        let bit = 1u8 << self.isr.trailing_zeros();
                        self.isr &= !bit;
                    }
                }
                3 => {
                    // Specific EOI
                    self.isr &= !(1u8 << (val & 7));
                }
                _ => {}
            }
        } else {
            // OCW3
            if (val & 0x02) != 0 {
                self.read_isr = (val & 0x01) != 0;
            }
        }
    }

    pub fn write_data(&mut self, val: u8) {
        match self.icw_step {
            0 => {
                // OCW1: IMR
                self.imr = val;
            }
            1 => {
                // ICW2: vector base
                self.vector_base = val & 0xF8;
                if (self.icw1 & 0x02) != 0 {
                    // Single mode -> skip ICW3
                    self.icw_step = if (self.icw1 & 0x01) != 0 { 3 } else { 0 };
                } else {
                    self.icw_step = 2;
                }
            }
            2 => {
                // ICW3: cascade
                self.icw3 = val;
                self.icw_step = if (self.icw1 & 0x01) != 0 { 3 } else { 0 };
            }
            3 => {
                // ICW4
                self.icw4 = val;
                self.auto_eoi = (val & 0x02) != 0;
                self.icw_step = 0;
            }
            _ => {
                self.icw_step = 0;
            }
        }
    }
}

/// PC-98 Dual i8259A PIC (Master `$00/$02` + Slave `$08/$0A` cascaded on Master IRQ7).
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
        // Authentic PC-98 BIOS default: Master base 0x08 (INT 08h..0Fh), Slave base 0x10 (INT 10h..17h).
        // Unmask IRQ0 (PIT), IRQ1 (Keyboard), IRQ2 (VSync), IRQ7 (Slave cascade) on master;
        // unmask IRQ9 (HDD), IRQ10/11 (FDD), IRQ12 (Sound), IRQ13 (Mouse) on slave.
        Self {
            master: Pic8259::new(0x08, 0x78),
            slave: Pic8259::new(0x10, 0xC1),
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

    /// Acknowledges highest-priority pending unmasked IRQ across Master & Slave.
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
            self.master.lower(irq::CASCADE);
            return None;
        }
        Some(self.master.ack_line(line))
    }

    pub fn write_master_cmd(&mut self, val: u8) {
        self.master.write_cmd(val);
        self.sync_cascade();
    }

    pub fn write_master_data(&mut self, val: u8) {
        self.master.write_data(val);
        self.sync_cascade();
    }

    pub fn write_slave_cmd(&mut self, val: u8) {
        self.slave.write_cmd(val);
        self.sync_cascade();
    }

    pub fn write_slave_data(&mut self, val: u8) {
        self.slave.write_data(val);
        self.sync_cascade();
    }
}

// ============================================================================
// Intel 8253 / 8254 Programmable Interval Timer (PIT: `$71/$73/$75/$77`)
// ============================================================================

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PitChannel {
    pub reload: u16,
    pub counter: u32,
    pub mode: u8,
    pub access_mode: u8,
    pub write_hi: bool,
    pub read_hi: bool,
    pub latched: Option<u16>,
    pub active: bool,
    pub output: bool,
    pub bcd: bool,
}

impl PitChannel {
    pub const fn new(reload: u16) -> Self {
        Self {
            reload,
            counter: if reload == 0 { 65536 } else { reload as u32 },
            mode: 3,
            access_mode: 3,
            write_hi: false,
            read_hi: false,
            latched: None,
            active: false,
            output: true,
            bcd: false,
        }
    }

    #[inline]
    pub const fn effective_reload(&self) -> u32 {
        if self.reload == 0 {
            65536
        } else {
            self.reload as u32
        }
    }

    pub fn write_data(&mut self, val: u8) {
        match self.access_mode {
            1 => {
                self.reload = (self.reload & 0xFF00) | u16::from(val);
                self.counter = self.effective_reload();
                self.active = true;
            }
            2 => {
                self.reload = (self.reload & 0x00FF) | (u16::from(val) << 8);
                self.counter = self.effective_reload();
                self.active = true;
            }
            _ => {
                if !self.write_hi {
                    self.reload = (self.reload & 0xFF00) | u16::from(val);
                    self.write_hi = true;
                } else {
                    self.reload = (self.reload & 0x00FF) | (u16::from(val) << 8);
                    self.write_hi = false;
                    self.counter = self.effective_reload();
                    self.active = true;
                }
            }
        }
    }

    pub fn read_data(&mut self) -> u8 {
        let cur = self.latched.unwrap_or((self.counter & 0xFFFF) as u16);
        match self.access_mode {
            1 => {
                self.latched = None;
                (cur & 0xFF) as u8
            }
            2 => {
                self.latched = None;
                (cur >> 8) as u8
            }
            _ => {
                if !self.read_hi {
                    self.read_hi = true;
                    (cur & 0xFF) as u8
                } else {
                    self.read_hi = false;
                    self.latched = None;
                    (cur >> 8) as u8
                }
            }
        }
    }

    /// Steps channel by `ticks` PIT clock cycles; returns `true` if terminal count fired.
    pub fn step(&mut self, ticks: u32) -> bool {
        if !self.active || ticks == 0 {
            return false;
        }
        if ticks >= self.counter {
            let reload = self.effective_reload().max(1);
            let over = ticks - self.counter;
            match self.mode {
                0 | 1 | 4 | 5 => {
                    self.counter = 0;
                    self.active = false;
                    self.output = true;
                }
                _ => {
                    self.counter = reload - (over % reload);
                    self.output = !self.output;
                }
            }
            true
        } else {
            self.counter -= ticks;
            false
        }
    }
}

/// PC-98 i8253/i8254 PIT (`$71` Ch0, `$73` Ch1, `$75` Ch2, `$77` Control).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Pit8253 {
    pub ch: [PitChannel; 3],
    pub cycle_rem: u64,
}

impl Default for Pit8253 {
    fn default() -> Self {
        Self::new()
    }
}

impl Pit8253 {
    pub const fn new() -> Self {
        // Ch1 default ~2 kHz beeper (`2_457_600 / 1229 ≈ 2000 Hz`).
        Self {
            ch: [
                PitChannel::new(0),
                PitChannel::new(1229),
                PitChannel::new(16),
            ],
            cycle_rem: 0,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    pub fn write_ctrl(&mut self, val: u8) {
        let sel = usize::from((val >> 6) & 3);
        if sel == 3 {
            // Read-back command (i8254)
            for i in 0..3 {
                if (val & (1u8 << (i + 1))) != 0 && (val & 0x20) == 0 {
                    self.ch[i].latched = Some((self.ch[i].counter & 0xFFFF) as u16);
                    self.ch[i].read_hi = false;
                }
            }
            return;
        }
        let acc = (val >> 4) & 3;
        if acc == 0 {
            // Counter Latch
            self.ch[sel].latched = Some((self.ch[sel].counter & 0xFFFF) as u16);
            self.ch[sel].read_hi = false;
        } else {
            self.ch[sel].access_mode = acc;
            self.ch[sel].mode = (val >> 1) & 7;
            self.ch[sel].bcd = (val & 1) != 0;
            self.ch[sel].write_hi = false;
            self.ch[sel].read_hi = false;
            self.ch[sel].latched = None;
            if self.ch[sel].mode == 0 {
                self.ch[sel].output = false;
            }
        }
    }

    /// Computes PIT Ch1 speaker frequency in Hz (`pit_clock_hz / reload`).
    #[inline]
    pub fn beeper_freq_hz(&self, pit_clock_hz: u32) -> u32 {
        let div = self.ch[1].effective_reload().max(1);
        (pit_clock_hz / div).clamp(20, 20_000)
    }

    /// Advances all 3 PIT channels by `cpu_cycles`; returns `true` when Ch0 fires IRQ0.
    pub fn advance_cpu_cycles(
        &mut self,
        cpu_cycles: u32,
        cpu_clock_hz: u32,
        pit_clock_hz: u32,
    ) -> bool {
        if cpu_cycles == 0 || cpu_clock_hz == 0 {
            return false;
        }
        let total = self.cycle_rem + u64::from(cpu_cycles) * u64::from(pit_clock_hz);
        let ticks = (total / u64::from(cpu_clock_hz)) as u32;
        self.cycle_rem = total % u64::from(cpu_clock_hz);
        if ticks == 0 {
            return false;
        }
        let irq0 = self.ch[0].step(ticks);
        let _ = self.ch[1].step(ticks);
        let _ = self.ch[2].step(ticks);
        irq0
    }
}

// ============================================================================
// Intel 8237A 4-Channel DMA Controller + PC-98 24-bit Bank Registers
// ============================================================================

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DmaChannel {
    pub base_addr: u16,
    pub cur_addr: u16,
    pub base_count: u16,
    pub cur_count: u16,
    pub bank: u8,
    pub mode: u8,
    pub masked: bool,
}

impl DmaChannel {
    #[inline]
    pub const fn phys_addr(&self) -> u32 {
        ((self.bank as u32) << 16) | (self.cur_addr as u32)
    }

    #[inline]
    pub const fn transfer_bytes(&self) -> usize {
        (self.cur_count as usize) + 1
    }

    #[inline]
    pub const fn is_write_to_mem(&self) -> bool {
        // i8237A mode bits 3..2: `01` = write to memory (device -> RAM), `10` = read from memory (RAM -> device)
        ((self.mode >> 2) & 3) == 1
    }

    #[inline]
    pub const fn is_read_from_mem(&self) -> bool {
        ((self.mode >> 2) & 3) == 2
    }
}

/// PC-98 i8237A 4-channel DMA (`$01..$1F` odd ports + `$21/$23/$25/$27` bank ports).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Dma8237 {
    pub ch: [DmaChannel; 4],
    pub flip_flop: bool,
    pub command: u8,
    pub status: u8,
}

impl Default for Dma8237 {
    fn default() -> Self {
        Self::new()
    }
}

impl Dma8237 {
    pub const fn new() -> Self {
        let mut ch = [DmaChannel {
            base_addr: 0,
            cur_addr: 0,
            base_count: 0,
            cur_count: 0,
            bank: 0,
            mode: 0,
            masked: true,
        }; 4];
        ch[0].masked = false;
        Self {
            ch,
            flip_flop: false,
            command: 0,
            status: 0,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    pub fn read_port(&mut self, port: u16) -> u8 {
        match port {
            0x01 | 0x05 | 0x09 | 0x0D => {
                let c = usize::from((port - 1) >> 2);
                let val = self.ch[c].cur_addr;
                let out = if self.flip_flop {
                    (val >> 8) as u8
                } else {
                    (val & 0xFF) as u8
                };
                self.flip_flop = !self.flip_flop;
                out
            }
            0x03 | 0x07 | 0x0B | 0x0F => {
                let c = usize::from((port - 3) >> 2);
                let val = self.ch[c].cur_count;
                let out = if self.flip_flop {
                    (val >> 8) as u8
                } else {
                    (val & 0xFF) as u8
                };
                self.flip_flop = !self.flip_flop;
                out
            }
            0x11 => {
                let st = self.status;
                self.status &= 0xF0;
                st
            }
            0x21 => self.ch[1].bank,
            0x23 => self.ch[2].bank,
            0x25 => self.ch[3].bank,
            0x27 => self.ch[0].bank,
            _ => 0xFF,
        }
    }

    pub fn write_port(&mut self, port: u16, val: u8) {
        match port {
            0x01 | 0x05 | 0x09 | 0x0D => {
                let c = usize::from((port - 1) >> 2);
                if !self.flip_flop {
                    self.ch[c].base_addr = (self.ch[c].base_addr & 0xFF00) | u16::from(val);
                    self.ch[c].cur_addr = self.ch[c].base_addr;
                } else {
                    self.ch[c].base_addr = (self.ch[c].base_addr & 0x00FF) | (u16::from(val) << 8);
                    self.ch[c].cur_addr = self.ch[c].base_addr;
                }
                self.flip_flop = !self.flip_flop;
            }
            0x03 | 0x07 | 0x0B | 0x0F => {
                let c = usize::from((port - 3) >> 2);
                if !self.flip_flop {
                    self.ch[c].base_count = (self.ch[c].base_count & 0xFF00) | u16::from(val);
                    self.ch[c].cur_count = self.ch[c].base_count;
                } else {
                    self.ch[c].base_count =
                        (self.ch[c].base_count & 0x00FF) | (u16::from(val) << 8);
                    self.ch[c].cur_count = self.ch[c].base_count;
                }
                self.flip_flop = !self.flip_flop;
            }
            0x11 => self.command = val,
            0x15 => {
                let c = usize::from(val & 3);
                self.ch[c].masked = (val & 0x04) != 0;
            }
            0x17 => {
                let c = usize::from(val & 3);
                self.ch[c].mode = val;
            }
            0x19 => self.flip_flop = false,
            0x1B => self.reset(),
            0x1D => {
                for ch in &mut self.ch {
                    ch.masked = false;
                }
            }
            0x1F => {
                for (i, ch) in self.ch.iter_mut().enumerate() {
                    ch.masked = (val & (1u8 << i)) != 0;
                }
            }
            0x21 => self.ch[1].bank = val,
            0x23 => self.ch[2].bank = val,
            0x25 => self.ch[3].bank = val,
            0x27 => self.ch[0].bank = val,
            _ => {}
        }
    }
}

// ============================================================================
// NEC uPD4990A Calendar RTC (`$20` serial + deterministic BCD clock)
// ============================================================================

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RtcUpd4990a {
    /// Deterministic BCD fields `[year_2digit, month, day, dow, hour, minute, second]`.
    pub year: u8,
    pub month: u8,
    pub day: u8,
    pub dow: u8,
    pub hour: u8,
    pub minute: u8,
    pub second: u8,
    pub frame_accum: u16,
    pub shift_reg: u64,
    pub cmd_reg: u8,
    pub last_port20: u8,
}

impl Default for RtcUpd4990a {
    fn default() -> Self {
        Self::new()
    }
}

impl RtcUpd4990a {
    /// Deterministic power-on timestamp: `1995-08-24 (Thu) 12:00:00`.
    pub const fn new() -> Self {
        Self {
            year: 95,
            month: 8,
            day: 24,
            dow: 4,
            hour: 12,
            minute: 0,
            second: 0,
            frame_accum: 0,
            shift_reg: 0,
            cmd_reg: 0,
            last_port20: 0,
        }
    }

    #[inline]
    pub const fn to_bcd(v: u8) -> u8 {
        ((v / 10) << 4) | (v % 10)
    }

    #[inline]
    pub const fn from_bcd(v: u8) -> u8 {
        (v >> 4).saturating_mul(10).saturating_add(v & 0x0F)
    }

    /// Encodes authentic PC-98 `INT 1Ch AH=00h` 6-byte BCD timestamp:
    /// `[year_bcd, (month << 4) | dow, day_bcd, hour_bcd, min_bcd, sec_bcd]`.
    pub const fn to_int1c_bytes(&self) -> [u8; 6] {
        [
            Self::to_bcd(self.year % 100),
            ((self.month & 0x0F) << 4) | (self.dow & 0x07),
            Self::to_bcd(self.day),
            Self::to_bcd(self.hour),
            Self::to_bcd(self.minute),
            Self::to_bcd(self.second),
        ]
    }

    /// Decodes PC-98 `INT 1Ch AH=01h` 6-byte BCD timestamp.
    pub fn set_from_int1c_bytes(&mut self, b: [u8; 6]) {
        self.year = Self::from_bcd(b[0]) % 100;
        self.month = ((b[1] >> 4) & 0x0F).clamp(1, 12);
        self.dow = b[1] & 0x07;
        self.day = Self::from_bcd(b[2]).clamp(1, 31);
        self.hour = Self::from_bcd(b[3]) % 24;
        self.minute = Self::from_bcd(b[4]) % 60;
        self.second = Self::from_bcd(b[5]) % 60;
    }

    /// Deterministically advances RTC by 1 video frame (~56..60 frames/sec).
    pub fn tick_frame(&mut self, fps_approx: u16) {
        self.frame_accum += 1;
        if self.frame_accum >= fps_approx.max(1) {
            self.frame_accum = 0;
            self.second += 1;
            if self.second >= 60 {
                self.second = 0;
                self.minute += 1;
                if self.minute >= 60 {
                    self.minute = 0;
                    self.hour += 1;
                    if self.hour >= 24 {
                        self.hour = 0;
                        self.dow = (self.dow + 1) % 7;
                        self.day += 1;
                        if self.day > 28 {
                            self.day = 1;
                            self.month += 1;
                            if self.month > 12 {
                                self.month = 1;
                                self.year = (self.year + 1) % 100;
                            }
                        }
                    }
                }
            }
        }
    }

    /// Writes uPD4990A serial port `$20` (bits 2..0 = cmd, bit 3 = STB, bit 4 = CLK, bit 5 = DATA).
    pub fn write_port20(&mut self, val: u8) {
        let prev = self.last_port20;
        self.last_port20 = val;
        // Rising edge of STB (bit 3) latches command
        if (prev & 0x08) == 0 && (val & 0x08) != 0 {
            self.cmd_reg = val & 0x07;
            if self.cmd_reg == 3 {
                // Time Read: load 48-bit BCD calendar into shift register
                let b = self.to_int1c_bytes();
                self.shift_reg = (u64::from(b[5]))
                    | (u64::from(b[4]) << 8)
                    | (u64::from(b[3]) << 16)
                    | (u64::from(b[2]) << 24)
                    | (u64::from(b[1]) << 32)
                    | (u64::from(b[0]) << 40);
            }
        }
        // Rising edge of CLK (bit 4) shifts out LSB
        if (prev & 0x10) == 0 && (val & 0x10) != 0 && self.cmd_reg == 1 {
            self.shift_reg >>= 1;
        }
    }

    /// Current serial DATA-OUT bit (read via PPI `$33` bit 0).
    #[inline]
    pub const fn data_out_bit(&self) -> u8 {
        (self.shift_reg & 1) as u8
    }
}

// ============================================================================
// PC-98 Keyboard Controller (i8251 `$41/$43` + 16×8 Scan Code Matrix)
// ============================================================================

/// Translates PC-98 scan code (`0x00..=0x7F`) + shift flag to basic ASCII for HLE `INT 18h`.
pub fn pc98_scancode_to_ascii(sc: u8, shift: bool) -> u8 {
    match sc {
        0x00 => 0x1B, // ESC
        0x01 => {
            if shift {
                b'!'
            } else {
                b'1'
            }
        }
        0x02 => {
            if shift {
                b'"'
            } else {
                b'2'
            }
        }
        0x03 => {
            if shift {
                b'#'
            } else {
                b'3'
            }
        }
        0x04 => {
            if shift {
                b'$'
            } else {
                b'4'
            }
        }
        0x05 => {
            if shift {
                b'%'
            } else {
                b'5'
            }
        }
        0x06 => {
            if shift {
                b'&'
            } else {
                b'6'
            }
        }
        0x07 => {
            if shift {
                b'\''
            } else {
                b'7'
            }
        }
        0x08 => {
            if shift {
                b'('
            } else {
                b'8'
            }
        }
        0x09 => {
            if shift {
                b')'
            } else {
                b'9'
            }
        }
        0x0A => b'0',
        0x0B => {
            if shift {
                b'='
            } else {
                b'-'
            }
        }
        0x0C => {
            if shift {
                b'~'
            } else {
                b'^'
            }
        }
        0x0D => {
            if shift {
                b'|'
            } else {
                b'\\'
            }
        }
        0x0E => 0x08, // BS
        0x0F => 0x09, // TAB
        0x10 => {
            if shift {
                b'Q'
            } else {
                b'q'
            }
        }
        0x11 => {
            if shift {
                b'W'
            } else {
                b'w'
            }
        }
        0x12 => {
            if shift {
                b'E'
            } else {
                b'e'
            }
        }
        0x13 => {
            if shift {
                b'R'
            } else {
                b'r'
            }
        }
        0x14 => {
            if shift {
                b'T'
            } else {
                b't'
            }
        }
        0x15 => {
            if shift {
                b'Y'
            } else {
                b'y'
            }
        }
        0x16 => {
            if shift {
                b'U'
            } else {
                b'u'
            }
        }
        0x17 => {
            if shift {
                b'I'
            } else {
                b'i'
            }
        }
        0x18 => {
            if shift {
                b'O'
            } else {
                b'o'
            }
        }
        0x19 => {
            if shift {
                b'P'
            } else {
                b'p'
            }
        }
        0x1A => {
            if shift {
                b'`'
            } else {
                b'@'
            }
        }
        0x1B => {
            if shift {
                b'{'
            } else {
                b'['
            }
        }
        0x1C => 0x0D, // RETURN
        0x1D => {
            if shift {
                b'A'
            } else {
                b'a'
            }
        }
        0x1E => {
            if shift {
                b'S'
            } else {
                b's'
            }
        }
        0x1F => {
            if shift {
                b'D'
            } else {
                b'd'
            }
        }
        0x20 => {
            if shift {
                b'F'
            } else {
                b'f'
            }
        }
        0x21 => {
            if shift {
                b'G'
            } else {
                b'g'
            }
        }
        0x22 => {
            if shift {
                b'H'
            } else {
                b'h'
            }
        }
        0x23 => {
            if shift {
                b'J'
            } else {
                b'j'
            }
        }
        0x24 => {
            if shift {
                b'K'
            } else {
                b'k'
            }
        }
        0x25 => {
            if shift {
                b'L'
            } else {
                b'l'
            }
        }
        0x26 => {
            if shift {
                b'+'
            } else {
                b';'
            }
        }
        0x27 => {
            if shift {
                b'*'
            } else {
                b':'
            }
        }
        0x28 => {
            if shift {
                b'}'
            } else {
                b']'
            }
        }
        0x29 => {
            if shift {
                b'Z'
            } else {
                b'z'
            }
        }
        0x2A => {
            if shift {
                b'X'
            } else {
                b'x'
            }
        }
        0x2B => {
            if shift {
                b'C'
            } else {
                b'c'
            }
        }
        0x2C => {
            if shift {
                b'V'
            } else {
                b'v'
            }
        }
        0x2D => {
            if shift {
                b'B'
            } else {
                b'b'
            }
        }
        0x2E => {
            if shift {
                b'N'
            } else {
                b'n'
            }
        }
        0x2F => {
            if shift {
                b'M'
            } else {
                b'm'
            }
        }
        0x30 => {
            if shift {
                b'<'
            } else {
                b','
            }
        }
        0x31 => {
            if shift {
                b'>'
            } else {
                b'.'
            }
        }
        0x32 => {
            if shift {
                b'?'
            } else {
                b'/'
            }
        }
        0x33 => b'_',
        0x34 => b' ', // SPACE
        0x40 => b'-',
        0x41 => b'/',
        0x42 => b'7',
        0x43 => b'8',
        0x44 => b'9',
        0x45 => b'*',
        0x46 => b'4',
        0x47 => b'5',
        0x48 => b'6',
        0x49 => b'+',
        0x4A => b'1',
        0x4B => b'2',
        0x4C => b'3',
        0x4D => b'=',
        0x4E => b'0',
        0x4F => b',',
        0x50 => b'.',
        _ => 0x00,
    }
}

/// PC-98 Keyboard i8251 USART (`$41`/`$43`) + 16×8 scan matrix & HLE BIOS key buffer.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Pc98Keyboard {
    pub matrix: [u8; 16],
    pub prev_matrix: [u8; 16],
    pub usart_fifo: VecDeque<u8>,
    pub bios_key_fifo: VecDeque<(u8, u8)>, // (scan_code, ascii)
    pub usart_cmd: u8,
    pub last_byte: u8,
}

impl Pc98Keyboard {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn reset(&mut self) {
        self.matrix = [0; 16];
        self.prev_matrix = [0; 16];
        self.usart_fifo.clear();
        self.bios_key_fifo.clear();
        self.usart_cmd = 0x15;
        self.last_byte = 0;
    }

    /// Computes authentic PC-98 `INT 18h AH=02h` shift status byte:
    /// bit 0=SHIFT (`0x70`), bit 1=CAPS (`0x71`), bit 2=KANA (`0x72`), bit 3=GRPH (`0x73`), bit 4=CTRL (`0x74`).
    #[inline]
    pub const fn shift_status(&self) -> u8 {
        let mut st = 0u8;
        if (self.matrix[0x70 >> 3] & (1 << (0x70 & 7))) != 0 {
            st |= 0x01;
        }
        if (self.matrix[0x71 >> 3] & (1 << (0x71 & 7))) != 0 {
            st |= 0x02;
        }
        if (self.matrix[0x72 >> 3] & (1 << (0x72 & 7))) != 0 {
            st |= 0x04;
        }
        if (self.matrix[0x73 >> 3] & (1 << (0x73 & 7))) != 0 {
            st |= 0x08;
        }
        if (self.matrix[0x74 >> 3] & (1 << (0x74 & 7))) != 0 {
            st |= 0x10;
        }
        st
    }

    /// Applies the new `InputFrame::keyboard_matrix`, returning `true` if IRQ1 should fire.
    pub fn apply_matrix(&mut self, new_matrix: [u8; 16]) -> bool {
        self.prev_matrix = self.matrix;
        self.matrix = new_matrix;
        let shift = (self.shift_status() & 0x01) != 0;
        let mut raised = false;

        for row in 0..16usize {
            let diff = self.matrix[row] ^ self.prev_matrix[row];
            if diff == 0 {
                continue;
            }
            for col in 0..8usize {
                let bit = 1u8 << col;
                if (diff & bit) != 0 {
                    let sc = ((row << 3) | col) as u8;
                    let pressed = (self.matrix[row] & bit) != 0;
                    if pressed {
                        if self.usart_fifo.len() < 32 {
                            self.usart_fifo.push_back(sc);
                        }
                        // Ignore pure modifier make codes for BIOS ASCII buffer
                        if !(0x70..=0x74).contains(&sc) && self.bios_key_fifo.len() < 32 {
                            let ascii = pc98_scancode_to_ascii(sc, shift);
                            self.bios_key_fifo.push_back((sc, ascii));
                        }
                        raised = true;
                    } else {
                        if self.usart_fifo.len() < 32 {
                            self.usart_fifo.push_back(sc | 0x80);
                        }
                        raised = true;
                    }
                }
            }
        }
        raised
    }

    pub fn read_data(&mut self) -> u8 {
        if let Some(b) = self.usart_fifo.pop_front() {
            self.last_byte = b;
        }
        self.last_byte
    }

    pub fn read_status(&self) -> u8 {
        let mut st = 0x85; // DSR | TxRDY | TxEMPTY
        if !self.usart_fifo.is_empty() {
            st |= 0x02; // RxRDY
        }
        st
    }
}

// ============================================================================
// PC-98 Bus Mouse (i8255 `$7FD9`, `$7FDB`, `$7FDD`, `$7FDF`, IRQ13)
// ============================================================================

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Pc98BusMouse {
    pub accum_x: i16,
    pub accum_y: i16,
    pub latched_x: i8,
    pub latched_y: i8,
    pub buttons: u8, // bit 0 = Left, bit 1 = Right (active-high internal)
    pub port_c: u8,
    pub ctrl: u8,
    pub irq_rate_reg: u8, // `$BFDB` interrupt frequency divider
}

impl Default for Pc98BusMouse {
    fn default() -> Self {
        Self::new()
    }
}

impl Pc98BusMouse {
    pub const fn new() -> Self {
        Self {
            accum_x: 0,
            accum_y: 0,
            latched_x: 0,
            latched_y: 0,
            buttons: 0,
            port_c: 0x10, // IRQ13 disabled initially
            ctrl: 0x93,
            irq_rate_reg: 0,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Accumulates relative mouse deltas and buttons from [`InputFrame`].
    pub fn apply_input(&mut self, input: &InputFrame) {
        self.accum_x = self
            .accum_x
            .saturating_add(input.pointer_x)
            .clamp(-127, 127);
        self.accum_y = self
            .accum_y
            .saturating_add(input.pointer_y)
            .clamp(-127, 127);
        self.buttons = input.pointer_buttons & 0x03;
    }

    #[inline]
    pub const fn irq_enabled(&self) -> bool {
        (self.port_c & 0x10) == 0
    }

    /// Reads Bus Mouse Port A (`$7FD9`):
    /// - bits `3..0`: latched X/Y nibble selected by `port_c` bits `6..5`
    /// - bit 7: Left button (active-low: `0` = pressed)
    /// - bit 6: Middle/unused (`1`)
    /// - bit 5: Right button (active-low: `0` = pressed)
    /// - bit 4: unused (`0`)
    pub fn read_port_a(&self) -> u8 {
        let nibble = match (self.port_c >> 5) & 3 {
            0 => (self.latched_x as u8) & 0x0F,
            1 => ((self.latched_x as u8) >> 4) & 0x0F,
            2 => (self.latched_y as u8) & 0x0F,
            _ => ((self.latched_y as u8) >> 4) & 0x0F,
        };
        let mut out = 0xE0 | nibble;
        if (self.buttons & 0x01) != 0 {
            out &= !0x80; // Left pressed
        }
        if (self.buttons & 0x02) != 0 {
            out &= !0x20; // Right pressed
        }
        out
    }

    pub fn write_port_c(&mut self, val: u8) {
        let prev_hc = (self.port_c & 0x80) != 0;
        let next_hc = (val & 0x80) != 0;
        if !prev_hc && next_hc {
            // Rising edge of HC latches current deltas and resets accumulators
            self.latched_x = self.accum_x.clamp(-127, 127) as i8;
            self.latched_y = self.accum_y.clamp(-127, 127) as i8;
            self.accum_x = 0;
            self.accum_y = 0;
        }
        self.port_c = val;
    }

    pub fn write_ctrl(&mut self, val: u8) {
        if (val & 0x80) != 0 {
            self.ctrl = val;
        } else {
            // i8255 BSR on Port C
            let bit = (val >> 1) & 7;
            let next = if (val & 1) != 0 {
                self.port_c | (1u8 << bit)
            } else {
                self.port_c & !(1u8 << bit)
            };
            self.write_port_c(next);
        }
    }
}

// ============================================================================
// Unified PC-98 Chipset Aggregate
// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Pc98Chipset {
    pub pic: DualPic,
    pub pit: Pit8253,
    pub dma: Dma8237,
    pub rtc: RtcUpd4990a,
    pub kbd: Pc98Keyboard,
    pub mouse: Pc98BusMouse,
    /// i8255 System PPI (`$31` DIPSW2, `$33` system status, `$35` port C control, `$37` mode/BSR).
    pub ppi_dipsw2: u8,
    pub ppi_port_c: u8,
    pub ppi_ctrl: u8,
    /// RS-232C i8251 USART (`$30` data, `$32` status/cmd).
    pub serial_tx_last: u8,
    pub serial_cmd: u8,
    /// A20 address line gate (`$F2`/`$F6`).
    pub a20_enabled: bool,
    /// ITF ROM active flag (`$53D`: `true` at cold boot if BYO `pc98-itf` mounted; `$53D=0x10` hides ITF).
    pub itf_active: bool,
    /// Port `$439` extended DMA/memory control.
    pub port_439: u8,
    /// Port `$F0` soft-reset requested flag (used by 286 PM -> real-mode reset).
    pub soft_reset_requested: bool,
    /// PCI config address stub (`$CF8`).
    pub pci_cfg_addr: u32,
}

impl Default for Pc98Chipset {
    fn default() -> Self {
        Self::new()
    }
}

impl Pc98Chipset {
    pub fn new() -> Self {
        Self {
            pic: DualPic::new(),
            pit: Pit8253::new(),
            dma: Dma8237::new(),
            rtc: RtcUpd4990a::new(),
            kbd: Pc98Keyboard::new(),
            mouse: Pc98BusMouse::new(),
            ppi_dipsw2: 0xBD, // Standard 80×25, GDC 5 MHz (SW2-8 UP), 16-color, normal boot
            ppi_port_c: 0xF8, // Bit 3 = 1 (buzzer OFF)
            ppi_ctrl: 0x92,
            serial_tx_last: 0,
            serial_cmd: 0x15,
            a20_enabled: false,
            itf_active: false,
            port_439: 0x04,
            soft_reset_requested: false,
            pci_cfg_addr: 0,
        }
    }

    pub fn reset(&mut self, has_itf_rom: bool) {
        self.pic.reset();
        self.pit.reset();
        self.dma.reset();
        self.kbd.reset();
        self.mouse.reset();
        self.ppi_port_c = 0xF8; // Buzzer OFF
        self.a20_enabled = false;
        self.itf_active = has_itf_rom;
        self.port_439 = 0x04;
        self.soft_reset_requested = false;
    }

    /// True when PIT Ch1 buzzer gate is ON (PPI Port C bit 3 == `0`).
    #[inline]
    pub const fn buzzer_enabled(&self) -> bool {
        (self.ppi_port_c & 0x08) == 0
    }

    /// Writes PPI Control/BSR port `$37` (`0x06` = clear bit 3 = buzzer ON, `0x07` = set bit 3 = buzzer OFF).
    pub fn write_ppi_ctrl(&mut self, val: u8) {
        if (val & 0x80) != 0 {
            self.ppi_ctrl = val;
        } else {
            let bit = (val >> 1) & 7;
            if (val & 1) != 0 {
                self.ppi_port_c |= 1u8 << bit;
            } else {
                self.ppi_port_c &= !(1u8 << bit);
            }
        }
    }

    /// Reads PPI Port B (`$33`: bit 0 = RTC data out, bit 3 = 1 for 24.8 kHz 640×400 CRT,
    /// bit 4 = 1 RAM parity OK, bit 5 = 0 for 5/10 MHz clock ID).
    #[inline]
    pub const fn read_ppi_port_b(&self) -> u8 {
        0x18 | (self.rtc.data_out_bit() & 0x01)
    }
}
