// SPDX-License-Identifier: MIT
//! Integrated Toshiba TMP95C061 (TLCS-900/H) On-Chip Peripherals:
//! - Programmable Clock Gear divider (`/1`, `/2`, `/4`, `/8`, `/16`, SFR `$80`)
//! - 4-Channel MicroDMA (`DMAS0..3`, `DMAD0..3`, `DMAC0..3`, `DMAM0..3`, `DMA0V..3V` `$7C..$7F`)
//! - 4 × 8-Bit Timers (`T0..T3`, SFR `$20..$29`, prescalers `ΦT1`/`ΦT4`/`ΦT16`/`ΦT256`,
//!   `TI0` external/HBlank clock, `T0->T1` and `T2->T3` cascade & 16-bit modes)
//! - 2 × 16-Bit Timers (`T4` & `T5`, SFR `$30..$49`, dual compare & clear-on-match)
//! - Watchdog Timer (`WDMOD` `$6E`, `WDCR` `$6F`, `$4E` clear, `$B1` disable)
//! - Prioritized Interrupt Controller (`INTE0AD..INTETC23` `$70..$7A`, `IIMC` `$7B`,
//!   priority levels `0..=6`, `IFF` `0..=7` mask, `NMI` and `INTWD` non-maskable dispatch)

use crate::regs::Width;
use crate::{Tlcs900hBus, ADDR_MASK};

/// TMP95C061 internal SFR byte offsets (`0x000000..=0x0000FF`).
pub mod sfr {
    /// Timer Run Control Register (`T0RUN..T5RUN`, `PRRUN`).
    pub const TRUN: u8 = 0x20;
    /// 8-bit Timer 0 compare/reload register (W).
    pub const TREG0: u8 = 0x22;
    /// 8-bit Timer 1 compare/reload register (W).
    pub const TREG1: u8 = 0x23;
    /// Timer 0/1 Mode Register.
    pub const T01MOD: u8 = 0x24;
    /// Timer 0/1 Flip-Flop Control Register.
    pub const TFFCR: u8 = 0x25;
    /// 8-bit Timer 2 compare/reload register (W).
    pub const TREG2: u8 = 0x26;
    /// 8-bit Timer 3 compare/reload register (W).
    pub const TREG3: u8 = 0x27;
    /// Timer 2/3 Mode Register.
    pub const T23MOD: u8 = 0x28;
    /// Timer Double Buffer Control Register.
    pub const TRDC: u8 = 0x29;

    /// 16-bit Timer 4 Compare Register A low byte.
    pub const TREG4L: u8 = 0x30;
    /// 16-bit Timer 4 Compare Register A high byte.
    pub const TREG4H: u8 = 0x31;
    /// 16-bit Timer 4 Compare Register B low byte.
    pub const TREG5L: u8 = 0x32;
    /// 16-bit Timer 4 Compare Register B high byte.
    pub const TREG5H: u8 = 0x33;
    /// Timer 4 Capture Register 1 low/high.
    pub const CAP1L: u8 = 0x34;
    pub const CAP1H: u8 = 0x35;
    /// Timer 4 Capture Register 2 low/high.
    pub const CAP2L: u8 = 0x36;
    pub const CAP2H: u8 = 0x37;
    /// 16-bit Timer 4 Mode Register.
    pub const T4MOD: u8 = 0x38;
    /// 16-bit Timer 4 Flip-Flop Control.
    pub const T4FFCR: u8 = 0x39;
    /// Timer 4/5 Control Register.
    pub const T45CR: u8 = 0x3A;

    /// 16-bit Timer 5 Compare Register A low byte.
    pub const TREG6L: u8 = 0x40;
    /// 16-bit Timer 5 Compare Register A high byte.
    pub const TREG6H: u8 = 0x41;
    /// 16-bit Timer 5 Compare Register B low byte.
    pub const TREG7L: u8 = 0x42;
    /// 16-bit Timer 5 Compare Register B high byte.
    pub const TREG7H: u8 = 0x43;
    /// Timer 5 Capture Register 3 low/high.
    pub const CAP3L: u8 = 0x44;
    pub const CAP3H: u8 = 0x45;
    /// Timer 5 Capture Register 4 low/high.
    pub const CAP4L: u8 = 0x46;
    pub const CAP4H: u8 = 0x47;
    /// 16-bit Timer 5 Mode Register.
    pub const T5MOD: u8 = 0x48;
    /// 16-bit Timer 5 Flip-Flop Control.
    pub const T5FFCR: u8 = 0x49;

    /// 10-bit A/D Converter Result Register 0/4 Low (`bits 7..6` = `D1..D0`, R).
    pub const ADREG04L: u8 = 0x60;
    /// 10-bit A/D Converter Result Register 0/4 High (`bits 7..0` = `D9..D2`, R).
    pub const ADREG04H: u8 = 0x61;
    /// 10-bit A/D Converter Result Register 1/5 Low (`bits 7..6` = `D1..D0`, R).
    pub const ADREG15L: u8 = 0x62;
    /// 10-bit A/D Converter Result Register 1/5 High (`bits 7..0` = `D9..D2`, R).
    pub const ADREG15H: u8 = 0x63;
    /// 10-bit A/D Converter Result Register 2/6 Low (`bits 7..6` = `D1..D0`, R).
    pub const ADREG26L: u8 = 0x64;
    /// 10-bit A/D Converter Result Register 2/6 High (`bits 7..0` = `D9..D2`, R).
    pub const ADREG26H: u8 = 0x65;
    /// 10-bit A/D Converter Result Register 3/7 Low (`bits 7..6` = `D1..D0`, R).
    pub const ADREG37L: u8 = 0x66;
    /// 10-bit A/D Converter Result Register 3/7 High (`bits 7..0` = `D9..D2`, R).
    pub const ADREG37H: u8 = 0x67;
    /// 10-bit A/D Converter Mode Register (`EOCF` bit 7, `ADBF` bit 6, `ADS` bit 2, `ADCH` bits 1..0).
    pub const ADMOD: u8 = 0x6D;

    /// Watchdog Timer Mode Register.
    pub const WDMOD: u8 = 0x6E;
    /// Watchdog Timer Control Register (`0x4E` = clear, `0xB1` = disable).
    pub const WDCR: u8 = 0x6F;

    /// Interrupt Enable/Priority Register: `INT0` (lo) & `INTAD` (hi).
    pub const INTE0AD: u8 = 0x70;
    /// Interrupt Enable/Priority Register: `INT4`/VBlank (lo) & `INT5`/Z80 (hi).
    pub const INTE45: u8 = 0x71;
    /// Interrupt Enable/Priority Register: `INT6` (lo) & `INT7` (hi).
    pub const INTE67: u8 = 0x72;
    /// Interrupt Enable/Priority Register: `INTT0` (lo) & `INTT1` (hi).
    pub const INTET01: u8 = 0x73;
    /// Interrupt Enable/Priority Register: `INTT2` (lo) & `INTT3` (hi).
    pub const INTET23: u8 = 0x74;
    /// Interrupt Enable/Priority Register: `INTTR4` (lo) & `INTTR5` (hi).
    pub const INTET45: u8 = 0x75;
    /// Interrupt Enable/Priority Register: `INTTR6` (lo) & `INTTR7` (hi).
    pub const INTET67: u8 = 0x76;
    /// Interrupt Enable/Priority Register: `INTRX0` (lo) & `INTTX0` (hi).
    pub const INTES0: u8 = 0x77;
    /// Interrupt Enable/Priority Register: `INTRX1` (lo) & `INTTX1` (hi).
    pub const INTES1: u8 = 0x78;
    /// Interrupt Enable/Priority Register: `INTTC0` (lo) & `INTTC1` (hi).
    pub const INTETC01: u8 = 0x79;
    /// Interrupt Enable/Priority Register: `INTTC2` (lo) & `INTTC3` (hi).
    pub const INTETC23: u8 = 0x7A;
    /// Interrupt Input Mode Control.
    pub const IIMC: u8 = 0x7B;

    /// MicroDMA Channel 0 Start Vector Register.
    pub const DMA0V: u8 = 0x7C;
    /// MicroDMA Channel 1 Start Vector Register.
    pub const DMA1V: u8 = 0x7D;
    /// MicroDMA Channel 2 Start Vector Register.
    pub const DMA2V: u8 = 0x7E;
    /// MicroDMA Channel 3 Start Vector Register.
    pub const DMA3V: u8 = 0x7F;

    /// Clock Gear Control Register (`bits 2..0`: `0=/1, 1=/2, 2=/4, 3=/8, 4=/16`).
    pub const CLKGEAR: u8 = 0x80;
}

/// Programmable TLCS-900/H clock gear divider (`f_CPU = f_OSC / divider`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[repr(u8)]
pub enum ClockGear {
    /// Full speed (`6.144 MHz` on NGP, divider `1`).
    #[default]
    Div1 = 0,
    /// Half speed (`3.072 MHz` on NGP, divider `2`).
    Div2 = 1,
    /// Quarter speed (`1.536 MHz` on NGP, divider `4`).
    Div4 = 2,
    /// Eighth speed (`768 kHz` on NGP, divider `8`).
    Div8 = 3,
    /// Sixteenth speed (`384 kHz` on NGP, divider `16`).
    Div16 = 4,
}

impl ClockGear {
    /// Decode raw register bits (`0..=4`; values `>= 4` select `/16`).
    #[inline]
    pub const fn from_bits(val: u8) -> Self {
        match val & 0x07 {
            0 => Self::Div1,
            1 => Self::Div2,
            2 => Self::Div4,
            3 => Self::Div8,
            _ => Self::Div16,
        }
    }

    /// Return the raw 3-bit register encoding (`0..=4`).
    #[inline]
    pub const fn to_bits(self) -> u8 {
        self as u8
    }

    /// Return the integer master-clock divider (`1`, `2`, `4`, `8`, or `16`).
    #[inline]
    pub const fn divider(self) -> u32 {
        1u32 << (self as u32)
    }
}

/// TMP95C061 hardware interrupt sources with fixed vector codes (`0xFFFF00 + vec * 4`).
///
/// The numeric `u8` representation equals the hardware vector index and MicroDMA start vector code.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[repr(u8)]
pub enum IrqSource {
    /// Non-Maskable Interrupt (`0xFFFF20`, power button on NGP).
    Nmi = 0x08,
    /// Watchdog Timer Non-Maskable Interrupt (`0xFFFF24`).
    Watchdog = 0x09,
    /// External `INT0` (`0xFFFF28`, RTC Alarm on NGP, `INTE0AD` low).
    Int0 = 0x0A,
    /// External `INT4` (`0xFFFF2C`, VBlank on NGP, `INTE45` low).
    Int4 = 0x0B,
    /// External `INT5` (`0xFFFF30`, Z80->TLCS-900H IRQ on NGP, `INTE45` high).
    Int5 = 0x0C,
    /// External `INT6` (`0xFFFF34`, `INTE67` low).
    Int6 = 0x0D,
    /// External `INT7` (`0xFFFF38`, `INTE67` high).
    Int7 = 0x0E,
    /// 8-bit Timer 0 Match (`0xFFFF40`, HBlank / TI0 on NGP, `INTET01` low).
    Timer0 = 0x10,
    /// 8-bit Timer 1 Match (`0xFFFF44`, `INTET01` high).
    Timer1 = 0x11,
    /// 8-bit Timer 2 Match (`0xFFFF48`, `INTET23` low).
    Timer2 = 0x12,
    /// 8-bit Timer 3 Match (`0xFFFF4C`, `INTET23` high).
    Timer3 = 0x13,
    /// 16-bit Timer 4 Compare A (`TREG4`, `0xFFFF50`, `INTET45` low).
    Timer4A = 0x14,
    /// 16-bit Timer 4 Compare B (`TREG5`, `0xFFFF54`, `INTET45` high).
    Timer4B = 0x15,
    /// 16-bit Timer 5 Compare A (`TREG6`, `0xFFFF58`, `INTET67` low).
    Timer5A = 0x16,
    /// 16-bit Timer 5 Compare B (`TREG7`, `0xFFFF5C`, `INTET67` high).
    Timer5B = 0x17,
    /// Serial Channel 0 RX (`0xFFFF60`, `INTES0` low).
    Serial0Rx = 0x18,
    /// Serial Channel 0 TX (`0xFFFF64`, `INTES0` high).
    Serial0Tx = 0x19,
    /// Serial Channel 1 RX (`0xFFFF68`, `INTES1` low).
    Serial1Rx = 0x1A,
    /// Serial Channel 1 TX (`0xFFFF6C`, `INTES1` high).
    Serial1Tx = 0x1B,
    /// A/D Converter End (`0xFFFF70`, `INTE0AD` high).
    Adc = 0x1C,
    /// MicroDMA Channel 0 Terminal Count (`0xFFFF74`, `INTETC01` low).
    Dma0End = 0x1D,
    /// MicroDMA Channel 1 Terminal Count (`0xFFFF78`, `INTETC01` high).
    Dma1End = 0x1E,
    /// MicroDMA Channel 2 Terminal Count (`0xFFFF7C`, `INTETC23` low).
    Dma2End = 0x1F,
    /// MicroDMA Channel 3 Terminal Count (`0xFFFF80`, `INTETC23` high).
    Dma3End = 0x20,
}

/// Ordered list of all 22 maskable TMP95C061 interrupt sources (in tie-break priority order).
pub const MASKABLE_IRQ_SOURCES: [IrqSource; 22] = [
    IrqSource::Int0,
    IrqSource::Int4,
    IrqSource::Int5,
    IrqSource::Int6,
    IrqSource::Int7,
    IrqSource::Timer0,
    IrqSource::Timer1,
    IrqSource::Timer2,
    IrqSource::Timer3,
    IrqSource::Timer4A,
    IrqSource::Timer4B,
    IrqSource::Timer5A,
    IrqSource::Timer5B,
    IrqSource::Serial0Rx,
    IrqSource::Serial0Tx,
    IrqSource::Serial1Rx,
    IrqSource::Serial1Tx,
    IrqSource::Adc,
    IrqSource::Dma0End,
    IrqSource::Dma1End,
    IrqSource::Dma2End,
    IrqSource::Dma3End,
];

impl IrqSource {
    /// Hardware vector code (`0x08..=0x20`; vector table entry is `0xFFFF00 + code * 4`).
    #[inline]
    pub const fn vector_code(self) -> u8 {
        self as u8
    }

    /// 24-bit vector table entry address (`0xFFFF00 + vector_code * 4`).
    #[inline]
    pub const fn vector_addr(self) -> u32 {
        0x00FF_FF00 | ((self as u32) << 2)
    }

    /// Whether this source is non-maskable (`Nmi` or `Watchdog`).
    #[inline]
    pub const fn is_non_maskable(self) -> bool {
        matches!(self, Self::Nmi | Self::Watchdog)
    }

    /// MicroDMA terminal-count interrupt source for channel `0..=3`.
    #[inline]
    pub const fn dma_end(ch: usize) -> Self {
        match ch {
            0 => Self::Dma0End,
            1 => Self::Dma1End,
            2 => Self::Dma2End,
            _ => Self::Dma3End,
        }
    }

    /// Mapping into `(inte_reg_index: 0..11, is_high_nibble: bool)` for maskable sources.
    #[inline]
    pub const fn inte_slot(self) -> Option<(usize, bool)> {
        match self {
            Self::Int0 => Some((0, false)),
            Self::Adc => Some((0, true)),
            Self::Int4 => Some((1, false)),
            Self::Int5 => Some((1, true)),
            Self::Int6 => Some((2, false)),
            Self::Int7 => Some((2, true)),
            Self::Timer0 => Some((3, false)),
            Self::Timer1 => Some((3, true)),
            Self::Timer2 => Some((4, false)),
            Self::Timer3 => Some((4, true)),
            Self::Timer4A => Some((5, false)),
            Self::Timer4B => Some((5, true)),
            Self::Timer5A => Some((6, false)),
            Self::Timer5B => Some((6, true)),
            Self::Serial0Rx => Some((7, false)),
            Self::Serial0Tx => Some((7, true)),
            Self::Serial1Rx => Some((8, false)),
            Self::Serial1Tx => Some((8, true)),
            Self::Dma0End => Some((9, false)),
            Self::Dma1End => Some((9, true)),
            Self::Dma2End => Some((10, false)),
            Self::Dma3End => Some((10, true)),
            Self::Nmi | Self::Watchdog => None,
        }
    }
}

/// Decoded MicroDMA transfer addressing mode from `DMAM[4:0]`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum MicroDmaMode {
    /// Destination increments by transfer width, source fixed (`I/O -> Mem`).
    DestInc,
    /// Destination decrements by transfer width, source fixed.
    DestDec,
    /// Source increments by transfer width, destination fixed (`Mem -> I/O`).
    SrcInc,
    /// Source decrements by transfer width, destination fixed.
    SrcDec,
    /// Both source and destination remain fixed.
    Fixed,
    /// Counter-only mode (`DMAC` decrements with no bus transfer).
    Counter,
}

/// Single TMP95C061 MicroDMA channel (`0..=3`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MicroDmaChannel {
    /// 24-bit source address (`DMASn`, accessed via `LDC`).
    pub dmas: u32,
    /// 24-bit destination address (`DMADn`, accessed via `LDC`).
    pub dmad: u32,
    /// 16-bit remaining transfer count (`DMACn`; `0` represents 65,536 transfers).
    pub dmac: u16,
    /// 5-bit transfer mode & width register (`DMAMn`).
    pub dmam: u8,
    /// Start vector code (`DMAnV`, SFR `$7C..$7F`, bits 4..0; `0` = disabled).
    pub start_vector: u8,
}

impl MicroDmaChannel {
    /// Transfer element width encoded in `DMAM[1:0]`.
    #[inline]
    pub const fn transfer_width(&self) -> Width {
        match self.dmam & 0x03 {
            0 => Width::Byte,
            1 => Width::Word,
            _ => Width::Long,
        }
    }

    /// Addressing mode encoded in `DMAM[4:2]`.
    #[inline]
    pub const fn transfer_mode(&self) -> MicroDmaMode {
        match (self.dmam >> 2) & 0x07 {
            0 => MicroDmaMode::DestInc,
            1 => MicroDmaMode::DestDec,
            2 => MicroDmaMode::SrcInc,
            3 => MicroDmaMode::SrcDec,
            4 => MicroDmaMode::Fixed,
            _ => MicroDmaMode::Counter,
        }
    }

    /// Execute one single MicroDMA transfer step against `bus`.
    /// Returns `true` if `DMAC` wrapped to `0` (terminal count reached).
    pub fn execute_one<B: Tlcs900hBus>(&mut self, ch: u8, bus: &mut B) -> bool {
        let width = self.transfer_width();
        let step = width.bytes();
        let mode = self.transfer_mode();
        let src = self.dmas & ADDR_MASK;
        let dst = self.dmad & ADDR_MASK;

        if mode != MicroDmaMode::Counter {
            match width {
                Width::Byte => {
                    let v = bus.read8(src);
                    bus.write8(dst, v);
                }
                Width::Word => {
                    let v = bus.read16(src);
                    bus.write16(dst, v);
                }
                Width::Long => {
                    let v = bus.read32(src);
                    bus.write32(dst, v);
                }
            }
            match mode {
                MicroDmaMode::DestInc => self.dmad = self.dmad.wrapping_add(step) & ADDR_MASK,
                MicroDmaMode::DestDec => self.dmad = self.dmad.wrapping_sub(step) & ADDR_MASK,
                MicroDmaMode::SrcInc => self.dmas = self.dmas.wrapping_add(step) & ADDR_MASK,
                MicroDmaMode::SrcDec => self.dmas = self.dmas.wrapping_sub(step) & ADDR_MASK,
                MicroDmaMode::Fixed | MicroDmaMode::Counter => {}
            }
            bus.on_micro_dma(ch, src, dst, step as u8);
        }

        self.dmac = self.dmac.wrapping_sub(1);
        if self.dmac == 0 {
            self.start_vector = 0;
            true
        } else {
            false
        }
    }
}

/// 4 × 8-Bit Timers (`T0..T3`) with prescaler (`ΦT1`/`ΦT4`/`ΦT16`/`ΦT256`),
/// external `TI0` (HBlank) input, and `T0+T1` / `T2+T3` cascade & 16-bit modes.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Timers8Bit {
    /// `TRUN` (`$20`): bits 0..3 = `T0..T3`, bits 4..5 = `T4..T5`, bit 7 = `PRRUN`.
    pub trun: u8,
    /// `TREG0..3` active compare/reload latches (`0` = 256 counts).
    pub treg: [u8; 4],
    /// `TRDC` (`$29`) double-buffer shadow registers for `TREG0` (index `0`) and `TREG2` (index `1`).
    pub treg_buf: [u8; 2],
    /// Live 8-bit up-counters for `T0..T3`.
    pub counter: [u8; 4],
    /// `T01MOD` (`$24`): mode & clock select for `T0` and `T1`.
    pub t01mod: u8,
    /// `TFFCR` (`$25`): flip-flop control for `T0`/`T1`.
    pub tffcr: u8,
    /// `T23MOD` (`$28`): mode & clock select for `T2` and `T3`.
    pub t23mod: u8,
    /// `TRDC` (`$29`): double-buffer control.
    pub trdc: u8,
    /// Shared prescaler tick counter (`0..4096` master clocks).
    pub prescaler_clocks: u32,
}

/// Events produced by ticking the 8-bit and 16-bit timers.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct TimerIrqEvents {
    pub t0: bool,
    pub t1: bool,
    pub t2: bool,
    pub t3: bool,
    pub t4a: bool,
    pub t4b: bool,
    pub t5a: bool,
    pub t5b: bool,
}

impl Timers8Bit {
    /// Reset all 8-bit timer registers and counters.
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Update `TRUN` (`$20`). Stopping a timer clears its live up-counter to 0 and commits
    /// any pending `TRDC` double-buffered `TREG0`/`TREG2` reload value.
    pub fn write_trun(&mut self, val: u8) {
        for i in 0..4 {
            if (val & (1 << i)) == 0 {
                self.counter[i] = 0;
            }
        }
        if (val & 0x01) == 0 {
            self.treg[0] = self.treg_buf[0];
        }
        if (val & 0x04) == 0 {
            self.treg[2] = self.treg_buf[1];
        }
        if (val & 0x80) == 0 {
            self.prescaler_clocks = 0;
        }
        self.trun = val;
    }

    /// Write `TREGn` (`0..=3`), honoring TMP95C061 `TRDC` (`$29`) double-buffering on `TREG0`
    /// (`bit 0`) and `TREG2` (`bit 1`) while the corresponding timer is running.
    #[inline]
    pub fn write_treg(&mut self, idx: usize, val: u8) {
        match idx {
            0 => {
                self.treg_buf[0] = val;
                if (self.trdc & 0x01) == 0 || (self.trun & 0x01) == 0 {
                    self.treg[0] = val;
                }
            }
            2 => {
                self.treg_buf[1] = val;
                if (self.trdc & 0x02) == 0 || (self.trun & 0x04) == 0 {
                    self.treg[2] = val;
                }
            }
            1 | 3 => self.treg[idx] = val,
            _ => {}
        }
    }

    /// Write `TRDC` (`$29`, bits `1..=0`: `T2DE`/`T0DE`). Disabling double-buffering switches
    /// the active comparator directly to the buffered `TREG0`/`TREG2` latch.
    #[inline]
    pub fn write_trdc(&mut self, val: u8) {
        self.trdc = val & 0x03;
        if (self.trdc & 0x01) == 0 {
            self.treg[0] = self.treg_buf[0];
        }
        if (self.trdc & 0x02) == 0 {
            self.treg[2] = self.treg_buf[1];
        }
    }

    /// Increment a single 8-bit timer `idx` by 1 tick; returns `true` on match with `treg[idx]`.
    #[inline]
    fn step_one_8bit(&mut self, idx: usize) -> bool {
        self.counter[idx] = self.counter[idx].wrapping_add(1);
        if self.counter[idx] == self.treg[idx] {
            self.counter[idx] = 0;
            if idx == 0 && (self.trdc & 0x01) != 0 {
                self.treg[0] = self.treg_buf[0];
            } else if idx == 2 && (self.trdc & 0x02) != 0 {
                self.treg[2] = self.treg_buf[1];
            }
            true
        } else {
            false
        }
    }

    /// Clock a 16-bit cascaded pair (`lo_idx` + `hi_idx`, e.g., `T0+T1` or `T2+T3`).
    /// Returns `true` when the 16-bit value matches `(treg[hi] << 8) | treg[lo]`.
    #[inline]
    fn step_pair_16bit(&mut self, lo: usize, hi: usize) -> bool {
        let cur = (u16::from(self.counter[hi]) << 8) | u16::from(self.counter[lo]);
        let next = cur.wrapping_add(1);
        let target = (u16::from(self.treg[hi]) << 8) | u16::from(self.treg[lo]);
        if next == target {
            self.counter[lo] = 0;
            self.counter[hi] = 0;
            if lo == 0 && (self.trdc & 0x01) != 0 {
                self.treg[0] = self.treg_buf[0];
            } else if lo == 2 && (self.trdc & 0x02) != 0 {
                self.treg[2] = self.treg_buf[1];
            }
            true
        } else {
            self.counter[lo] = next as u8;
            self.counter[hi] = (next >> 8) as u8;
            false
        }
    }

    /// Pulse the external `TI0` clock pin (wired to K1GE/K2GE HBlank on Neo Geo Pocket).
    /// Returns `(t0_fired, t1_fired)`.
    pub fn clock_ti0(&mut self) -> (bool, bool) {
        if (self.trun & 0x01) == 0 || (self.t01mod & 0x03) != 0 {
            return (false, false);
        }
        let is_16bit = (self.t01mod >> 6) == 1;
        if is_16bit {
            if (self.trun & 0x02) != 0 && self.step_pair_16bit(0, 1) {
                return (false, true);
            }
            return (false, false);
        }
        let t0_hit = self.step_one_8bit(0);
        let mut t1_hit = false;
        if t0_hit && (self.trun & 0x02) != 0 && ((self.t01mod >> 2) & 0x03) == 0 {
            t1_hit = self.step_one_8bit(1);
        }
        (t0_hit, t1_hit)
    }

    /// Advance internal prescaler clocks by `clocks` master cycles and tick all enabled
    /// internal-clock 8-bit timers. Returns `(t1_edges, t4_edges, t16_edges)` for 16-bit timers
    /// along with `T0..T3` match flags.
    pub fn tick(&mut self, clocks: u32) -> ((u32, u32, u32), [bool; 4]) {
        let mut fired = [false; 4];
        if (self.trun & 0x80) == 0 || clocks == 0 {
            return ((0, 0, 0), fired);
        }

        let prev = self.prescaler_clocks;
        let next = prev.wrapping_add(clocks);
        // Prescaler divisors on TMP95C061 (6.144 MHz): ΦT1 = /16, ΦT4 = /64, ΦT16 = /256, ΦT256 = /4096.
        let t1_ticks = (next >> 4).wrapping_sub(prev >> 4);
        self.prescaler_clocks = next & 0x0FFF_FFFF;
        if t1_ticks == 0 {
            return ((0, 0, 0), fired);
        }
        let t4_ticks = (next >> 6).wrapping_sub(prev >> 6);
        let t16_ticks = (next >> 8).wrapping_sub(prev >> 8);
        if (self.trun & 0x0F) == 0 {
            return ((t1_ticks, t4_ticks, t16_ticks), fired);
        }
        let t256_ticks = (next >> 12).wrapping_sub(prev >> 12);

        // Timer 0 & Timer 1
        let t01_16bit = (self.t01mod >> 6) == 1;
        let t0_ticks = match self.t01mod & 0x03 {
            0 => 0, // External TI0 (clocked via clock_ti0)
            1 => t1_ticks,
            2 => t4_ticks,
            _ => t16_ticks,
        };
        if t01_16bit {
            if (self.trun & 0x03) == 0x03 {
                for _ in 0..t0_ticks {
                    if self.step_pair_16bit(0, 1) {
                        fired[1] = true;
                    }
                }
            }
        } else {
            let mut t0_overflows = 0u32;
            if (self.trun & 0x01) != 0 {
                for _ in 0..t0_ticks {
                    if self.step_one_8bit(0) {
                        fired[0] = true;
                        t0_overflows += 1;
                    }
                }
            }
            if (self.trun & 0x02) != 0 {
                let t1_src_ticks = match (self.t01mod >> 2) & 0x03 {
                    0 => t0_overflows, // Cascade from Timer 0!
                    1 => t1_ticks,
                    2 => t16_ticks,
                    _ => t256_ticks,
                };
                for _ in 0..t1_src_ticks {
                    if self.step_one_8bit(1) {
                        fired[1] = true;
                    }
                }
            }
        }

        // Timer 2 & Timer 3
        let t23_16bit = (self.t23mod >> 6) == 1;
        let t2_ticks = match self.t23mod & 0x03 {
            0 => 0,
            1 => t1_ticks,
            2 => t4_ticks,
            _ => t16_ticks,
        };
        if t23_16bit {
            if (self.trun & 0x0C) == 0x0C {
                for _ in 0..t2_ticks {
                    if self.step_pair_16bit(2, 3) {
                        fired[3] = true;
                    }
                }
            }
        } else {
            let mut t2_overflows = 0u32;
            if (self.trun & 0x04) != 0 {
                for _ in 0..t2_ticks {
                    if self.step_one_8bit(2) {
                        fired[2] = true;
                        t2_overflows += 1;
                    }
                }
            }
            if (self.trun & 0x08) != 0 {
                let t3_src_ticks = match (self.t23mod >> 2) & 0x03 {
                    0 => t2_overflows, // Cascade from Timer 2!
                    1 => t1_ticks,
                    2 => t16_ticks,
                    _ => t256_ticks,
                };
                for _ in 0..t3_src_ticks {
                    if self.step_one_8bit(3) {
                        fired[3] = true;
                    }
                }
            }
        }

        ((t1_ticks, t4_ticks, t16_ticks), fired)
    }

    /// Return master clock cycles until the next internally-clocked 8-bit timer (`T0..T3`)
    /// match event, or `None` if `PRRUN == 0` or no internally-clocked 8-bit timer is running.
    pub fn clocks_until_next_event(&self) -> Option<u32> {
        if (self.trun & 0x80) == 0 || (self.trun & 0x0F) == 0 {
            return None;
        }
        let prev = self.prescaler_clocks;
        let mut best: Option<u32> = None;

        // Timer 0 & Timer 1
        let t01_16bit = (self.t01mod >> 6) == 1;
        let t0_div = prescaler_div_t02(self.t01mod & 0x03);
        if t01_16bit {
            if (self.trun & 0x03) == 0x03 && t0_div != 0 {
                let cur = (u16::from(self.counter[1]) << 8) | u16::from(self.counter[0]);
                let target = (u16::from(self.treg[1]) << 8) | u16::from(self.treg[0]);
                let k = ticks_to_match_16(cur, target);
                best = min_opt(best, clocks_for_k_ticks(prev, t0_div, k));
            }
        } else {
            if (self.trun & 0x01) != 0 && t0_div != 0 {
                let k = ticks_to_match_8(self.counter[0], self.treg[0]);
                best = min_opt(best, clocks_for_k_ticks(prev, t0_div, k));
            }
            if (self.trun & 0x02) != 0 {
                let t1_div = prescaler_div_t13((self.t01mod >> 2) & 0x03);
                if t1_div != 0 {
                    let k = ticks_to_match_8(self.counter[1], self.treg[1]);
                    best = min_opt(best, clocks_for_k_ticks(prev, t1_div, k));
                }
            }
        }

        // Timer 2 & Timer 3
        let t23_16bit = (self.t23mod >> 6) == 1;
        let t2_div = prescaler_div_t02(self.t23mod & 0x03);
        if t23_16bit {
            if (self.trun & 0x0C) == 0x0C && t2_div != 0 {
                let cur = (u16::from(self.counter[3]) << 8) | u16::from(self.counter[2]);
                let target = (u16::from(self.treg[3]) << 8) | u16::from(self.treg[2]);
                let k = ticks_to_match_16(cur, target);
                best = min_opt(best, clocks_for_k_ticks(prev, t2_div, k));
            }
        } else {
            if (self.trun & 0x04) != 0 && t2_div != 0 {
                let k = ticks_to_match_8(self.counter[2], self.treg[2]);
                best = min_opt(best, clocks_for_k_ticks(prev, t2_div, k));
            }
            if (self.trun & 0x08) != 0 {
                let t3_div = prescaler_div_t13((self.t23mod >> 2) & 0x03);
                if t3_div != 0 {
                    let k = ticks_to_match_8(self.counter[3], self.treg[3]);
                    best = min_opt(best, clocks_for_k_ticks(prev, t3_div, k));
                }
            }
        }

        best
    }
}

#[inline]
const fn prescaler_div_t02(sel: u8) -> u32 {
    match sel & 0x03 {
        0 => 0,
        1 => 16,
        2 => 64,
        _ => 256,
    }
}

#[inline]
const fn prescaler_div_t13(sel: u8) -> u32 {
    match sel & 0x03 {
        0 => 0,
        1 => 16,
        2 => 256,
        _ => 4096,
    }
}

#[inline]
const fn ticks_to_match_8(counter: u8, target: u8) -> u32 {
    let diff = target.wrapping_sub(counter);
    if diff == 0 {
        256
    } else {
        diff as u32
    }
}

#[inline]
const fn ticks_to_match_16(counter: u16, target: u16) -> u32 {
    let diff = target.wrapping_sub(counter);
    if diff == 0 {
        65_536
    } else {
        diff as u32
    }
}

#[inline]
const fn clocks_for_k_ticks(prev: u32, div: u32, k: u32) -> u32 {
    let first = div - (prev & (div - 1));
    first + (k - 1) * div
}

#[inline]
const fn min_opt(cur: Option<u32>, val: u32) -> Option<u32> {
    match cur {
        Some(c) if c <= val => Some(c),
        _ => Some(val),
    }
}

#[inline]
const fn min_opt_opt(a: Option<u32>, b: Option<u32>) -> Option<u32> {
    match (a, b) {
        (Some(x), Some(y)) => Some(if x <= y { x } else { y }),
        (Some(x), None) => Some(x),
        (None, Some(y)) => Some(y),
        (None, None) => None,
    }
}

/// 2 × 16-Bit Timers (`T4` & `T5`) with dual compare registers (`TREG4/5`, `TREG6/7`)
/// and capture registers (`CAP1..4`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Timers16Bit {
    /// Live 16-bit up-counters (`UC4`, `UC5`).
    pub counter: [u16; 2],
    /// Compare register A (`TREG4` for T4, `TREG6` for T5).
    pub treg_a: [u16; 2],
    /// Compare register B (`TREG5` for T4, `TREG7` for T5).
    pub treg_b: [u16; 2],
    /// Capture registers (`CAP1`, `CAP2`, `CAP3`, `CAP4`).
    pub cap: [u16; 4],
    /// `T4MOD` (`$38`) and `T5MOD` (`$48`): bits 1..0 = clock (`TI`/`ΦT1`/`ΦT4`/`ΦT16`),
    /// bit 2 = clear counter on compare B (`TREG5`/`TREG7`) match.
    pub mode: [u8; 2],
    /// `T4FFCR` (`$39`) and `T5FFCR` (`$49`).
    pub ffcr: [u8; 2],
    /// `T45CR` (`$3A`).
    pub t45cr: u8,
}

impl Timers16Bit {
    /// Reset both 16-bit timers.
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Clear a timer counter when its `TRUN` bit (`T4RUN`/`T5RUN`) is cleared.
    pub fn sync_run_bits(&mut self, trun: u8) {
        if (trun & 0x10) == 0 {
            self.counter[0] = 0;
        }
        if (trun & 0x20) == 0 {
            self.counter[1] = 0;
        }
    }

    /// Advance 16-bit timers `T4` and `T5` using prescaler tick counts `(ΦT1, ΦT4, ΦT16)`.
    /// Returns `[t4a, t4b, t5a, t5b]` match flags.
    pub fn tick(&mut self, trun: u8, prescaler_ticks: (u32, u32, u32)) -> [bool; 4] {
        let mut fired = [false; 4];
        let (t1, t4, t16) = prescaler_ticks;
        if (trun & 0x30) == 0 || t1 == 0 {
            return fired;
        }
        for ch in 0..2 {
            if (trun & (0x10 << ch)) == 0 {
                continue;
            }
            let ticks = match self.mode[ch] & 0x03 {
                0 => 0, // External TI4/TI5
                1 => t1,
                2 => t4,
                _ => t16,
            };
            let clear_on_b = (self.mode[ch] & 0x04) != 0;
            for _ in 0..ticks {
                self.counter[ch] = self.counter[ch].wrapping_add(1);
                if self.counter[ch] == self.treg_a[ch] {
                    fired[ch * 2] = true;
                }
                if self.counter[ch] == self.treg_b[ch] {
                    fired[ch * 2 + 1] = true;
                    if clear_on_b {
                        self.counter[ch] = 0;
                    }
                }
            }
        }
        fired
    }

    /// Return master clock cycles until the next internally-clocked 16-bit timer (`T4`/`T5`)
    /// compare A or B match event, or `None` if disabled.
    pub fn clocks_until_next_event(&self, trun: u8, prescaler_clocks: u32) -> Option<u32> {
        if (trun & 0x80) == 0 || (trun & 0x30) == 0 {
            return None;
        }
        let mut best: Option<u32> = None;
        for ch in 0..2 {
            if (trun & (0x10 << ch)) == 0 {
                continue;
            }
            let div = prescaler_div_t02(self.mode[ch] & 0x03);
            if div == 0 {
                continue;
            }
            let ka = ticks_to_match_16(self.counter[ch], self.treg_a[ch]);
            let kb = ticks_to_match_16(self.counter[ch], self.treg_b[ch]);
            let k = if ka < kb { ka } else { kb };
            best = min_opt(best, clocks_for_k_ticks(prescaler_clocks, div, k));
        }
        best
    }
}

/// TMP95C061 10-bit 4-Channel A/D Converter (`ADREG04L/H..ADREG37L/H` `$60..$67`, `ADMOD` `$6D`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AdcUnit {
    /// `ADMOD` (`$6D`): bit 7 = `EOCF` (end of conversion), bit 6 = `ADBF` (busy),
    /// bit 5 = `REPEAT`, bit 4 = `SCAN`, bit 3 = `SPEED`, bit 2 = `ADS` (start), bits 1..0 = `ADCH`.
    pub admod: u8,
    /// Live 10-bit analog input levels (`AN0..AN3`, `0x0000..=0x03FF`; defaults to `0x03FF` = full AA battery).
    pub channel_inputs: [u16; 4],
    /// Latched 10-bit conversion results (`ADREG04`, `ADREG15`, `ADREG26`, `ADREG37`).
    pub results: [u16; 4],
}

impl Default for AdcUnit {
    fn default() -> Self {
        Self::new()
    }
}

impl AdcUnit {
    /// Create a fresh ADC block with full 10-bit (`0x03FF`) analog inputs ready for conversion.
    pub const fn new() -> Self {
        Self {
            admod: 0x00,
            channel_inputs: [0x03FF; 4],
            results: [0x0000; 4],
        }
    }

    /// Reset ADC mode and latched conversion results while preserving analog input rails (`0x03FF`).
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Read `ADREGxxL` (low 2 bits in `bits 7..6`, e.g., `0xC0` for `0x03FF`) or `ADREGxxH`
    /// (upper 8 bits, e.g., `0xFF` for `0x03FF`) for channel `ch` (`0..=3`).
    #[inline]
    pub const fn read_adreg(&self, ch: usize, high_byte: bool) -> u8 {
        let raw = self.results[ch & 0x03] & 0x03FF;
        if high_byte {
            (raw >> 2) as u8
        } else {
            ((raw & 0x03) << 6) as u8
        }
    }

    /// Write `ADMOD` (`$6D`). When `ADS` (bit 2) is set, completes conversion of the selected
    /// channel (or `0..=ADCH` in `SCAN` mode), sets `EOCF` (bit 7), clears `ADBF`/`ADS`, and
    /// returns `true` so the caller latches `IrqSource::Adc`.
    #[inline]
    pub fn write_admod(&mut self, val: u8) -> bool {
        if (val & 0x04) != 0 {
            let ch = usize::from(val & 0x03);
            if (val & 0x10) != 0 {
                // Scan mode converts channels 0..=ch
                for i in 0..=ch {
                    self.results[i] = self.channel_inputs[i] & 0x03FF;
                }
            } else {
                self.results[ch] = self.channel_inputs[ch] & 0x03FF;
            }
            // Clear ADS (bit 2) and ADBF (bit 6); set EOCF (bit 7).
            self.admod = (val & 0x3B) | 0x80;
            true
        } else {
            // Preserve read-only EOCF status bit while updating configuration bits.
            self.admod = (self.admod & 0x80) | (val & 0x3B);
            false
        }
    }
}

/// TMP95C061 Watchdog Timer (`WDMOD` `$6E`, `WDCR` `$6F`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct WatchdogTimer {
    /// `WDMOD` (`$6E`): bit 7 = `WDTE`, bits 6..5 = period (`2^15 / 2^17 / 2^19 / 2^21`),
    /// bit 2 = `RESCR` (hardware reset on overflow vs `INTWD` NMI).
    pub wdmod: u8,
    /// Elapsed clocks since last clear.
    pub counter: u32,
}

impl Default for WatchdogTimer {
    fn default() -> Self {
        Self::new()
    }
}

/// Outcome when advancing the watchdog timer.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum WatchdogEvent {
    None,
    /// Raised non-maskable `INTWD` interrupt (`RESCR == 0`).
    Interrupt,
    /// Triggered hardware watchdog reset (`RESCR == 1`).
    Reset,
}

impl WatchdogTimer {
    /// Create a watchdog timer in disabled default state (software can enable via `WDMOD`).
    pub const fn new() -> Self {
        Self {
            wdmod: 0x00,
            counter: 0,
        }
    }

    /// Reset watchdog to disabled clean state.
    pub fn reset(&mut self) {
        self.wdmod = 0x00;
        self.counter = 0;
    }

    /// Write `WDMOD` (`$6E`).
    #[inline]
    pub fn write_wdmod(&mut self, val: u8) {
        self.wdmod = val;
        if (val & 0x80) == 0 {
            self.counter = 0;
        }
    }

    /// Write `WDCR` (`$6F`): `0x4E` clears the counter; `0xB1` disables the watchdog.
    #[inline]
    pub fn write_wdcr(&mut self, val: u8) {
        match val {
            0x4E => self.counter = 0,
            0xB1 => {
                self.wdmod &= !0x80;
                self.counter = 0;
            }
            _ => {}
        }
    }

    /// Threshold clock period encoded in `WDMOD[6:5]` (`2^15`, `2^17`, `2^19`, `2^21`).
    #[inline]
    pub const fn threshold(&self) -> u32 {
        match (self.wdmod >> 5) & 0x03 {
            0 => 1 << 15,
            1 => 1 << 17,
            2 => 1 << 19,
            _ => 1 << 21,
        }
    }

    /// Advance the watchdog counter by `clocks`.
    pub fn tick(&mut self, clocks: u32) -> WatchdogEvent {
        if (self.wdmod & 0x80) == 0 {
            return WatchdogEvent::None;
        }
        self.counter = self.counter.saturating_add(clocks);
        let limit = self.threshold();
        if self.counter >= limit {
            self.counter -= limit;
            if (self.wdmod & 0x04) != 0 {
                WatchdogEvent::Reset
            } else {
                WatchdogEvent::Interrupt
            }
        } else {
            WatchdogEvent::None
        }
    }

    /// Return master clock cycles until the next watchdog overflow event, or `None` if disabled.
    #[inline]
    pub const fn clocks_until_next_event(&self) -> Option<u32> {
        if (self.wdmod & 0x80) == 0 {
            return None;
        }
        let limit = self.threshold();
        if self.counter >= limit {
            Some(1)
        } else {
            Some(limit - self.counter)
        }
    }
}

/// TMP95C061 Prioritized Interrupt Controller (`INTE0AD..INTETC23` `$70..$7A`, `IIMC` `$7B`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct InterruptController {
    /// 11 `INTExx` registers (`$70..=$7A`).
    /// Low nibble: bits 2..0 = priority (`0..=6`), bit 3 = pending latch.
    /// High nibble: bits 6..4 = priority (`0..=6`), bit 7 = pending latch.
    pub inte: [u8; 11],
    /// `IIMC` (`$7B`) Interrupt Input Mode Control.
    pub iimc: u8,
    /// Pending non-maskable `NMI` latch (`0xFFFF20`).
    pub nmi_pending: bool,
    /// Pending non-maskable `INTWD` latch (`0xFFFF24`).
    pub watchdog_pending: bool,
}

impl InterruptController {
    /// Reset all priority masks and pending latches.
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Read an `INTExx` register (`idx = 0..11` corresponding to `$70..=$7A`).
    #[inline]
    pub fn read_inte(&self, idx: usize) -> u8 {
        self.inte[idx]
    }

    /// Write an `INTExx` register (`idx = 0..11`): updates priority levels (`bits 2..0, 6..4`);
    /// writing `0` to bit 3 or bit 7 clears the corresponding pending latch (writing `1` leaves
    /// existing pending state intact, matching TMP95C061 hardware).
    #[inline]
    pub fn write_inte(&mut self, idx: usize, val: u8) {
        let old = self.inte[idx];
        let lo_pend = if (val & 0x08) == 0 { 0 } else { old & 0x08 };
        let hi_pend = if (val & 0x80) == 0 { 0 } else { old & 0x80 };
        self.inte[idx] = (val & 0x77) | lo_pend | hi_pend;
    }

    /// Program the priority level (`0..=7`, `0` = disabled) of a maskable source directly.
    pub fn set_priority(&mut self, source: IrqSource, level: u8) {
        let lvl = level & 0x07;
        if let Some((idx, hi)) = source.inte_slot() {
            if hi {
                self.inte[idx] = (self.inte[idx] & 0x8F) | (lvl << 4);
            } else {
                self.inte[idx] = (self.inte[idx] & 0xF8) | lvl;
            }
        }
    }

    /// Return the configured priority level (`0..=7`; `7` for NMI/Watchdog).
    #[inline]
    pub fn priority(&self, source: IrqSource) -> u8 {
        match source.inte_slot() {
            Some((idx, false)) => self.inte[idx] & 0x07,
            Some((idx, true)) => (self.inte[idx] >> 4) & 0x07,
            None => 7,
        }
    }

    /// Latch a pending interrupt request for `source`.
    #[inline]
    pub fn set_pending(&mut self, source: IrqSource) {
        match source {
            IrqSource::Nmi => self.nmi_pending = true,
            IrqSource::Watchdog => self.watchdog_pending = true,
            _ => {
                if let Some((idx, hi)) = source.inte_slot() {
                    self.inte[idx] |= if hi { 0x80 } else { 0x08 };
                }
            }
        }
    }

    /// Clear the pending latch for `source`.
    #[inline]
    pub fn clear_pending(&mut self, source: IrqSource) {
        match source {
            IrqSource::Nmi => self.nmi_pending = false,
            IrqSource::Watchdog => self.watchdog_pending = false,
            _ => {
                if let Some((idx, hi)) = source.inte_slot() {
                    self.inte[idx] &= if hi { !0x80 } else { !0x08 };
                }
            }
        }
    }

    /// Check whether `source` currently has a pending interrupt request.
    #[inline]
    pub fn is_pending(&self, source: IrqSource) -> bool {
        match source {
            IrqSource::Nmi => self.nmi_pending,
            IrqSource::Watchdog => self.watchdog_pending,
            _ => match source.inte_slot() {
                Some((idx, false)) => (self.inte[idx] & 0x08) != 0,
                Some((idx, true)) => (self.inte[idx] & 0x80) != 0,
                None => false,
            },
        }
    }

    /// Check in O(1) whether ANY interrupt source (NMI, Watchdog, or any maskable pending latch)
    /// currently has its pending latch set.
    #[inline]
    pub const fn has_any_pending(&self) -> bool {
        if self.nmi_pending || self.watchdog_pending {
            return true;
        }
        let lo = u64::from_ne_bytes([
            self.inte[0],
            self.inte[1],
            self.inte[2],
            self.inte[3],
            self.inte[4],
            self.inte[5],
            self.inte[6],
            self.inte[7],
        ]);
        let hi = u32::from_ne_bytes([self.inte[8], self.inte[9], self.inte[10], 0]);
        ((lo & 0x8888_8888_8888_8888) | ((hi as u64) & 0x0088_8888)) != 0
    }

    /// Check in O(1) whether at least one maskable source is BOTH pending (`bit 3`/`bit 7` = 1)
    /// AND enabled with valid maskable priority `prio in 1..=6` satisfying `prio >= max(iff & 7, 1)`
    /// (SWAR exact check across all 22 nibbles).
    ///
    /// On TMP95C061 silicon, `IFF == 7` (`DI`) unconditionally blocks all maskable interrupts,
    /// and maskable priority `7` is reserved/prohibited (non-deliverable).
    #[inline]
    pub const fn has_actionable_maskable(&self, iff: u8) -> bool {
        let eff_iff = iff & 0x07;
        if eff_iff == 7 {
            return false;
        }
        let min_level = if eff_iff == 0 { 1 } else { eff_iff };
        // A 4-bit nibble `n = (pending << 3) | prio` (0..=15) is actionable iff
        // `8 + min_level <= n <= 14` (pending=1, prio >= min_level, and prio != 7):
        // - `n >= 8 + min_level`  <=> `((n + (8 - min_level)) & 0x10) != 0`
        // - `n <= 14` (prio != 7) <=> `((n + 1) & 0x10) == 0`  (i.e. `!(n + 1) & 0x10 != 0`)
        // Because `n <= 15` and `k <= 7`, neither `n + k <= 22` nor `n + 1 <= 16` can carry
        // across byte lanes.
        let k = (8 - min_level) as u32;
        let k_u32 = k * 0x0101_0101;
        let k_u64 = (k as u64) * 0x0101_0101_0101_0101;
        const ONE_U32: u32 = 0x0101_0101;
        const ONE_U64: u64 = 0x0101_0101_0101_0101;
        let lo = u64::from_ne_bytes([
            self.inte[0],
            self.inte[1],
            self.inte[2],
            self.inte[3],
            self.inte[4],
            self.inte[5],
            self.inte[6],
            self.inte[7],
        ]);
        let hi = u32::from_ne_bytes([self.inte[8], self.inte[9], self.inte[10], 0]);
        let lo0 = lo & 0x0F0F_0F0F_0F0F_0F0F;
        let lo1 = (lo >> 4) & 0x0F0F_0F0F_0F0F_0F0F;
        let hi0 = hi & 0x0F0F_0F0F;
        let hi1 = (hi >> 4) & 0x0F0F_0F0F;
        let lo_act = ((lo0 + k_u64) & !(lo0 + ONE_U64)) | ((lo1 + k_u64) & !(lo1 + ONE_U64));
        let hi_act = ((hi0 + k_u32) & !(hi0 + ONE_U32)) | ((hi1 + k_u32) & !(hi1 + ONE_U32));
        ((lo_act & 0x1010_1010_1010_1010) | ((hi_act & 0x1010_1010) as u64)) != 0
    }

    /// Check in O(1) whether ANY interrupt (NMI, Watchdog, or enabled unmasked maskable IRQ)
    /// can currently be accepted under `iff`.
    #[inline]
    pub const fn has_actionable_pending(&self, iff: u8) -> bool {
        self.nmi_pending || self.watchdog_pending || self.has_actionable_maskable(iff)
    }

    /// Select the highest-priority pending interrupt acceptable under `iff` (`0..=7`).
    ///
    /// Rules on Toshiba TLCS-900/H:
    /// - `NMI` and `INTWD` are non-maskable (always accepted with level `7`, `NMI > INTWD`).
    /// - Maskable sources with priority `0` or `7` are disabled/non-deliverable.
    /// - `IFF = 7` (`DI`) unconditionally masks all maskable interrupts (`1..=6`).
    /// - Maskable sources with priority `1..=6` are accepted iff `priority >= eff_iff`
    ///   where `eff_iff = (iff & 7).max(1)` (so `IFF = 0` or `1` accepts `1..=6`, `IFF = 6`
    ///   accepts `6`, and `IFF = 7` masks all maskable sources).
    /// - Ties among equal priorities break in favor of the earlier source in [`MASKABLE_IRQ_SOURCES`].
    #[inline]
    pub fn highest_pending(&self, iff: u8) -> Option<(IrqSource, u8)> {
        if self.nmi_pending {
            return Some((IrqSource::Nmi, 7));
        }
        if self.watchdog_pending {
            return Some((IrqSource::Watchdog, 7));
        }
        if !self.has_actionable_maskable(iff) {
            return None;
        }
        self.highest_maskable_pending_slow(iff)
    }

    #[cold]
    fn highest_maskable_pending_slow(&self, iff: u8) -> Option<(IrqSource, u8)> {
        let eff_iff = iff & 0x07;
        if eff_iff == 7 {
            return None;
        }
        let min_level = if eff_iff == 0 { 1 } else { eff_iff };
        let mut best: Option<(IrqSource, u8)> = None;
        for src in MASKABLE_IRQ_SOURCES {
            if !self.is_pending(src) {
                continue;
            }
            let lvl = self.priority(src);
            if lvl == 0 || lvl >= 7 || lvl < min_level {
                continue;
            }
            match best {
                Some((_, best_lvl)) if lvl <= best_lvl => {}
                _ => best = Some((src, lvl)),
            }
        }
        best
    }
}

/// Complete TMP95C061 on-chip peripheral block embedded inside [`crate::CpuTlcs900h`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Tmp95c061Peripherals {
    /// Programmable clock gear divider (`/1`, `/2`, `/4`, `/8`, `/16`).
    pub clock_gear: ClockGear,
    /// 4 independent MicroDMA channels (`0..=3`).
    pub micro_dma: [MicroDmaChannel; 4],
    /// 4 × 8-bit timers (`T0..T3`) and shared prescaler.
    pub timers8: Timers8Bit,
    /// 2 × 16-bit timers (`T4`, `T5`).
    pub timers16: Timers16Bit,
    /// 10-bit 4-channel A/D Converter (`ADREG04..37`, `ADMOD`).
    pub adc: AdcUnit,
    /// Watchdog timer (`WDMOD`/`WDCR`).
    pub wdt: WatchdogTimer,
    /// Prioritized interrupt controller (`INTE*`, `IIMC`, `NMI`, `INTWD`).
    pub intc: InterruptController,
}

impl Tmp95c061Peripherals {
    /// Create a fresh peripheral block in power-on reset state.
    pub const fn new() -> Self {
        Self {
            clock_gear: ClockGear::Div1,
            micro_dma: [
                MicroDmaChannel {
                    dmas: 0,
                    dmad: 0,
                    dmac: 0,
                    dmam: 0,
                    start_vector: 0,
                },
                MicroDmaChannel {
                    dmas: 0,
                    dmad: 0,
                    dmac: 0,
                    dmam: 0,
                    start_vector: 0,
                },
                MicroDmaChannel {
                    dmas: 0,
                    dmad: 0,
                    dmac: 0,
                    dmam: 0,
                    start_vector: 0,
                },
                MicroDmaChannel {
                    dmas: 0,
                    dmad: 0,
                    dmac: 0,
                    dmam: 0,
                    start_vector: 0,
                },
            ],
            timers8: Timers8Bit {
                trun: 0,
                treg: [0; 4],
                treg_buf: [0; 2],
                counter: [0; 4],
                t01mod: 0,
                tffcr: 0,
                t23mod: 0,
                trdc: 0,
                prescaler_clocks: 0,
            },
            timers16: Timers16Bit {
                counter: [0; 2],
                treg_a: [0; 2],
                treg_b: [0; 2],
                cap: [0; 4],
                mode: [0; 2],
                ffcr: [0; 2],
                t45cr: 0,
            },
            adc: AdcUnit::new(),
            wdt: WatchdogTimer::new(),
            intc: InterruptController {
                inte: [0; 11],
                iimc: 0,
                nmi_pending: false,
                watchdog_pending: false,
            },
        }
    }

    /// Reset all integrated peripherals to hardware reset defaults.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Advance timers and watchdog by `clocks` master cycles and latch resulting IRQs.
    /// Returns `true` if the watchdog timer triggered a hardware reset (`RESCR = 1`).
    #[inline]
    pub fn tick(&mut self, clocks: u32) -> bool {
        if clocks == 0 || ((self.timers8.trun & 0x80) == 0 && (self.wdt.wdmod & 0x80) == 0) {
            return false;
        }
        self.tick_active(clocks)
    }

    fn tick_active(&mut self, clocks: u32) -> bool {
        let (prescaler_ticks, t8_fired) = self.timers8.tick(clocks);
        if t8_fired[0] {
            self.intc.set_pending(IrqSource::Timer0);
        }
        if t8_fired[1] {
            self.intc.set_pending(IrqSource::Timer1);
        }
        if t8_fired[2] {
            self.intc.set_pending(IrqSource::Timer2);
        }
        if t8_fired[3] {
            self.intc.set_pending(IrqSource::Timer3);
        }

        let t16_fired = self.timers16.tick(self.timers8.trun, prescaler_ticks);
        if t16_fired[0] {
            self.intc.set_pending(IrqSource::Timer4A);
        }
        if t16_fired[1] {
            self.intc.set_pending(IrqSource::Timer4B);
        }
        if t16_fired[2] {
            self.intc.set_pending(IrqSource::Timer5A);
        }
        if t16_fired[3] {
            self.intc.set_pending(IrqSource::Timer5B);
        }

        match self.wdt.tick(clocks) {
            WatchdogEvent::None => false,
            WatchdogEvent::Interrupt => {
                self.intc.set_pending(IrqSource::Watchdog);
                false
            }
            WatchdogEvent::Reset => true,
        }
    }

    /// Return the exact master clock cycles until the earliest enabled timer (`T0..T5`) or
    /// watchdog event, or `None` if all internal timers and the watchdog are idle.
    #[inline]
    pub fn clocks_until_next_event(&self) -> Option<u32> {
        let mut best: Option<u32> = None;
        if (self.timers8.trun & 0x80) != 0 {
            best = min_opt_opt(best, self.timers8.clocks_until_next_event());
            best = min_opt_opt(
                best,
                self.timers16
                    .clocks_until_next_event(self.timers8.trun, self.timers8.prescaler_clocks),
            );
        }
        if (self.wdt.wdmod & 0x80) != 0 {
            best = min_opt_opt(best, self.wdt.clocks_until_next_event());
        }
        best
    }

    /// Check in O(1) whether at least one MicroDMA channel is armed (`start_vector != 0`).
    #[inline]
    pub const fn has_active_micro_dma(&self) -> bool {
        (self.micro_dma[0].start_vector
            | self.micro_dma[1].start_vector
            | self.micro_dma[2].start_vector
            | self.micro_dma[3].start_vector)
            != 0
    }

    /// Pulse the external `TI0` timer input (HBlank on Neo Geo Pocket) and latch `INTT0`/`INTT1`.
    pub fn clock_ti0(&mut self) {
        let (t0, t1) = self.timers8.clock_ti0();
        if t0 {
            self.intc.set_pending(IrqSource::Timer0);
        }
        if t1 {
            self.intc.set_pending(IrqSource::Timer1);
        }
    }

    /// Service all pending maskable interrupt sources whose vector matches one or more
    /// MicroDMA channel `start_vector`s (`DMA0V..DMA3V`) and whose priority is enabled
    /// and unmasked by `iff`.
    ///
    /// Multiple channels bound to the same trigger (e.g., Ch0 + Ch1 on `INTT0` for HBlank
    /// parallax splits) all execute in channel order `0..=3`, and the triggering interrupt
    /// latch is consumed so the CPU ISR is not entered. When a channel's `DMAC` hits `0`,
    /// its `INTTCn` terminal-count interrupt is latched.
    ///
    /// Returns the total MicroDMA base cycles consumed (`8` per executed channel transfer).
    #[inline]
    pub fn service_micro_dma<B: Tlcs900hBus>(&mut self, iff: u8, bus: &mut B) -> u32 {
        self.service_micro_dma_with_sfr(iff, false, bus)
    }

    /// Service pending MicroDMA channels, optionally routing `< 0x100` source/destination
    /// accesses through TMP95C061 internal SFR decode (`$20..=$80`) when `internal_sfr_decode`
    /// is enabled.
    #[inline]
    pub fn service_micro_dma_with_sfr<B: Tlcs900hBus>(
        &mut self,
        iff: u8,
        internal_sfr_decode: bool,
        bus: &mut B,
    ) -> u32 {
        if !self.has_active_micro_dma() || !self.intc.has_actionable_maskable(iff) {
            return 0;
        }
        self.service_micro_dma_slow(iff, internal_sfr_decode, bus)
    }

    #[inline]
    fn dma_read8<B: Tlcs900hBus>(&self, internal_sfr_decode: bool, bus: &mut B, addr: u32) -> u8 {
        let masked = addr & ADDR_MASK;
        if internal_sfr_decode && masked < 0x100 {
            if let Some(v) = self.read_sfr(masked as u8) {
                return v;
            }
        }
        bus.read8(masked)
    }

    #[inline]
    fn dma_write8<B: Tlcs900hBus>(
        &mut self,
        internal_sfr_decode: bool,
        bus: &mut B,
        addr: u32,
        val: u8,
    ) {
        let masked = addr & ADDR_MASK;
        if internal_sfr_decode && masked < 0x100 && self.write_sfr(masked as u8, val) {
            return;
        }
        bus.write8(masked, val);
    }

    fn execute_micro_dma_channel<B: Tlcs900hBus>(
        &mut self,
        ch: usize,
        internal_sfr_decode: bool,
        bus: &mut B,
    ) -> bool {
        let width = self.micro_dma[ch].transfer_width();
        let step = width.bytes();
        let mode = self.micro_dma[ch].transfer_mode();
        let src = self.micro_dma[ch].dmas & ADDR_MASK;
        let dst = self.micro_dma[ch].dmad & ADDR_MASK;

        if mode != MicroDmaMode::Counter {
            if !internal_sfr_decode || (src >= 0x100 && dst >= 0x100) {
                match width {
                    Width::Byte => {
                        let v = bus.read8(src);
                        bus.write8(dst, v);
                    }
                    Width::Word => {
                        let v = bus.read16(src);
                        bus.write16(dst, v);
                    }
                    Width::Long => {
                        let v = bus.read32(src);
                        bus.write32(dst, v);
                    }
                }
            } else {
                match width {
                    Width::Byte => {
                        let v = self.dma_read8(true, bus, src);
                        self.dma_write8(true, bus, dst, v);
                    }
                    Width::Word => {
                        let b0 = self.dma_read8(true, bus, src);
                        let b1 = self.dma_read8(true, bus, src.wrapping_add(1));
                        self.dma_write8(true, bus, dst, b0);
                        self.dma_write8(true, bus, dst.wrapping_add(1), b1);
                    }
                    Width::Long => {
                        let b0 = self.dma_read8(true, bus, src);
                        let b1 = self.dma_read8(true, bus, src.wrapping_add(1));
                        let b2 = self.dma_read8(true, bus, src.wrapping_add(2));
                        let b3 = self.dma_read8(true, bus, src.wrapping_add(3));
                        self.dma_write8(true, bus, dst, b0);
                        self.dma_write8(true, bus, dst.wrapping_add(1), b1);
                        self.dma_write8(true, bus, dst.wrapping_add(2), b2);
                        self.dma_write8(true, bus, dst.wrapping_add(3), b3);
                    }
                }
            }

            match mode {
                MicroDmaMode::DestInc => {
                    self.micro_dma[ch].dmad = self.micro_dma[ch].dmad.wrapping_add(step) & ADDR_MASK
                }
                MicroDmaMode::DestDec => {
                    self.micro_dma[ch].dmad = self.micro_dma[ch].dmad.wrapping_sub(step) & ADDR_MASK
                }
                MicroDmaMode::SrcInc => {
                    self.micro_dma[ch].dmas = self.micro_dma[ch].dmas.wrapping_add(step) & ADDR_MASK
                }
                MicroDmaMode::SrcDec => {
                    self.micro_dma[ch].dmas = self.micro_dma[ch].dmas.wrapping_sub(step) & ADDR_MASK
                }
                MicroDmaMode::Fixed | MicroDmaMode::Counter => {}
            }
            bus.on_micro_dma(ch as u8, src, dst, step as u8);
        }

        self.micro_dma[ch].dmac = self.micro_dma[ch].dmac.wrapping_sub(1);
        if self.micro_dma[ch].dmac == 0 {
            self.micro_dma[ch].start_vector = 0;
            true
        } else {
            false
        }
    }

    fn service_micro_dma_slow<B: Tlcs900hBus>(
        &mut self,
        iff: u8,
        internal_sfr_decode: bool,
        bus: &mut B,
    ) -> u32 {
        let eff_iff = iff & 0x07;
        if eff_iff == 7 {
            return 0;
        }
        let min_level = if eff_iff == 0 { 1 } else { eff_iff };
        let mut cycles = 0u32;

        for src in MASKABLE_IRQ_SOURCES {
            if !self.intc.is_pending(src) {
                continue;
            }
            let lvl = self.intc.priority(src);
            if lvl == 0 || lvl >= 7 || lvl < min_level {
                continue;
            }
            let vec = src.vector_code();
            let mut matched = false;
            for ch in 0..4 {
                if self.micro_dma[ch].start_vector == vec {
                    matched = true;
                    let completed = self.execute_micro_dma_channel(ch, internal_sfr_decode, bus);
                    cycles += 8;
                    if completed {
                        self.intc.set_pending(IrqSource::dma_end(ch));
                    }
                }
            }
            if matched {
                self.intc.clear_pending(src);
            }
        }

        cycles
    }

    /// Read a TMP95C061 internal SFR byte (`0x20..=0x80`).
    /// Returns `None` for addresses outside the TMP95C061 on-chip peripheral map so external
    /// system buses (e.g., `sys-ngp` Z80/joystick/DAC ports) can handle them.
    pub fn read_sfr(&self, offset: u8) -> Option<u8> {
        match offset {
            sfr::TRUN => Some(self.timers8.trun),
            // TREG0..3 are write-only on TMP95C061 silicon (reads return 0xFF).
            sfr::TREG0 | sfr::TREG1 | sfr::TREG2 | sfr::TREG3 => Some(0xFF),
            sfr::T01MOD => Some(self.timers8.t01mod),
            sfr::TFFCR => Some(self.timers8.tffcr),
            sfr::T23MOD => Some(self.timers8.t23mod),
            sfr::TRDC => Some(self.timers8.trdc),

            sfr::TREG4L => Some(self.timers16.treg_a[0] as u8),
            sfr::TREG4H => Some((self.timers16.treg_a[0] >> 8) as u8),
            sfr::TREG5L => Some(self.timers16.treg_b[0] as u8),
            sfr::TREG5H => Some((self.timers16.treg_b[0] >> 8) as u8),
            sfr::CAP1L => Some(self.timers16.cap[0] as u8),
            sfr::CAP1H => Some((self.timers16.cap[0] >> 8) as u8),
            sfr::CAP2L => Some(self.timers16.cap[1] as u8),
            sfr::CAP2H => Some((self.timers16.cap[1] >> 8) as u8),
            sfr::T4MOD => Some(self.timers16.mode[0]),
            sfr::T4FFCR => Some(self.timers16.ffcr[0]),
            sfr::T45CR => Some(self.timers16.t45cr),

            sfr::TREG6L => Some(self.timers16.treg_a[1] as u8),
            sfr::TREG6H => Some((self.timers16.treg_a[1] >> 8) as u8),
            sfr::TREG7L => Some(self.timers16.treg_b[1] as u8),
            sfr::TREG7H => Some((self.timers16.treg_b[1] >> 8) as u8),
            sfr::CAP3L => Some(self.timers16.cap[2] as u8),
            sfr::CAP3H => Some((self.timers16.cap[2] >> 8) as u8),
            sfr::CAP4L => Some(self.timers16.cap[3] as u8),
            sfr::CAP4H => Some((self.timers16.cap[3] >> 8) as u8),
            sfr::T5MOD => Some(self.timers16.mode[1]),
            sfr::T5FFCR => Some(self.timers16.ffcr[1]),

            sfr::ADREG04L..=sfr::ADREG37H => {
                let idx = offset - sfr::ADREG04L;
                Some(self.adc.read_adreg(usize::from(idx >> 1), (idx & 1) != 0))
            }
            sfr::ADMOD => Some(self.adc.admod),

            sfr::WDMOD => Some(self.wdt.wdmod),
            sfr::WDCR => Some(0x00),

            sfr::INTE0AD..=sfr::INTETC23 => Some(self.intc.read_inte(usize::from(offset - 0x70))),
            sfr::IIMC => Some(self.intc.iimc),

            sfr::DMA0V => Some(self.micro_dma[0].start_vector),
            sfr::DMA1V => Some(self.micro_dma[1].start_vector),
            sfr::DMA2V => Some(self.micro_dma[2].start_vector),
            sfr::DMA3V => Some(self.micro_dma[3].start_vector),

            sfr::CLKGEAR => Some(self.clock_gear.to_bits()),
            _ => None,
        }
    }

    /// Write a TMP95C061 internal SFR byte (`0x20..=0x80`).
    /// Returns `true` if the offset matched an on-chip peripheral register.
    pub fn write_sfr(&mut self, offset: u8, val: u8) -> bool {
        match offset {
            sfr::TRUN => {
                self.timers8.write_trun(val);
                self.timers16.sync_run_bits(val);
            }
            sfr::TREG0 => self.timers8.write_treg(0, val),
            sfr::TREG1 => self.timers8.write_treg(1, val),
            sfr::T01MOD => self.timers8.t01mod = val,
            sfr::TFFCR => self.timers8.tffcr = val,
            sfr::TREG2 => self.timers8.write_treg(2, val),
            sfr::TREG3 => self.timers8.write_treg(3, val),
            sfr::T23MOD => self.timers8.t23mod = val,
            sfr::TRDC => self.timers8.write_trdc(val),

            sfr::TREG4L => {
                self.timers16.treg_a[0] = (self.timers16.treg_a[0] & 0xFF00) | u16::from(val);
            }
            sfr::TREG4H => {
                self.timers16.treg_a[0] =
                    (self.timers16.treg_a[0] & 0x00FF) | (u16::from(val) << 8);
            }
            sfr::TREG5L => {
                self.timers16.treg_b[0] = (self.timers16.treg_b[0] & 0xFF00) | u16::from(val);
            }
            sfr::TREG5H => {
                self.timers16.treg_b[0] =
                    (self.timers16.treg_b[0] & 0x00FF) | (u16::from(val) << 8);
            }
            sfr::CAP1L | sfr::CAP1H | sfr::CAP2L | sfr::CAP2H => {}
            sfr::T4MOD => self.timers16.mode[0] = val,
            sfr::T4FFCR => self.timers16.ffcr[0] = val,
            sfr::T45CR => self.timers16.t45cr = val,

            sfr::TREG6L => {
                self.timers16.treg_a[1] = (self.timers16.treg_a[1] & 0xFF00) | u16::from(val);
            }
            sfr::TREG6H => {
                self.timers16.treg_a[1] =
                    (self.timers16.treg_a[1] & 0x00FF) | (u16::from(val) << 8);
            }
            sfr::TREG7L => {
                self.timers16.treg_b[1] = (self.timers16.treg_b[1] & 0xFF00) | u16::from(val);
            }
            sfr::TREG7H => {
                self.timers16.treg_b[1] =
                    (self.timers16.treg_b[1] & 0x00FF) | (u16::from(val) << 8);
            }
            sfr::CAP3L | sfr::CAP3H | sfr::CAP4L | sfr::CAP4H => {}
            sfr::T5MOD => self.timers16.mode[1] = val,
            sfr::T5FFCR => self.timers16.ffcr[1] = val,

            sfr::ADREG04L..=sfr::ADREG37H => {}
            sfr::ADMOD => {
                if self.adc.write_admod(val) {
                    self.intc.set_pending(IrqSource::Adc);
                }
            }

            sfr::WDMOD => self.wdt.write_wdmod(val),
            sfr::WDCR => self.wdt.write_wdcr(val),

            sfr::INTE0AD..=sfr::INTETC23 => {
                self.intc.write_inte(usize::from(offset - 0x70), val);
            }
            sfr::IIMC => self.intc.iimc = val,

            sfr::DMA0V => self.micro_dma[0].start_vector = val & 0x1F,
            sfr::DMA1V => self.micro_dma[1].start_vector = val & 0x1F,
            sfr::DMA2V => self.micro_dma[2].start_vector = val & 0x1F,
            sfr::DMA3V => self.micro_dma[3].start_vector = val & 0x1F,

            sfr::CLKGEAR => self.clock_gear = ClockGear::from_bits(val),
            _ => return false,
        }
        true
    }
}
