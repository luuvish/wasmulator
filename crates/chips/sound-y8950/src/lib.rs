// SPDX-License-Identifier: MIT
//! Clean-room Yamaha Y8950 (MSX-AUDIO) FM + 4-bit Delta-T ADPCM audio synthesizer.
//!
//! Combines:
//! - OPL1-compatible 9-channel 2-operator FM synthesizer (or 6 melody + 5 rhythm
//!   percussion instruments: BD, SD, TOM, TC, HH) with AM/VIB LFOs, KSL/KSR,
//!   feedback, additive/FM connection, and CSM speech mode.
//! - 4-bit Yamaha Delta-T ADPCM playback & recording engine backed by internal
//!   sample RAM (up to 256 KiB) with `$0F` register RAM access and `EOS`/`BRDY` flags.
//! - Timer 1 (`80 µs`) and Timer 2 (`320 µs`) with `$04` IRQ mask/reset and status register.
//! - External keyboard and 4-bit general-purpose I/O port hooks via [`Y8950IoPorts`].
//!
//! Pure `#![no_std]` (+ `alloc`), `#![forbid(unsafe_code)]`, deterministic integer
//! fixed-point synthesis, and zero heap allocations in sample-generation hot loops.

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod adpcm;
pub mod fm;
pub mod tables;

use adpcm::{FLAG_BRDY, FLAG_EOS};
use fm::{EgState, FmChannel, FmOperator, EG_SILENCE};
use tables::OFFSET_TO_SLOT;

/// Master input clocks per internal FM/ADPCM sample (`3.579545 MHz / 72 ≈ 49,716 Hz`).
pub const CLOCKS_PER_SAMPLE: u32 = 72;

/// FM samples per Timer 1 tick (`4 * 72 = 288` master clocks ≈ `80.46 µs`).
pub const TIMER1_SAMPLES_PER_TICK: u8 = 4;

/// FM samples per Timer 2 tick (`16 * 72 = 1152` master clocks ≈ `321.83 µs`).
pub const TIMER2_SAMPLES_PER_TICK: u8 = 16;

/// Status bit 7: Composite IRQ pending flag.
pub const STATUS_IRQ: u8 = 0x80;
/// Status bit 6: Timer 1 overflow flag (`FT1`).
pub const STATUS_TIMER1: u8 = 0x40;
/// Status bit 5: Timer 2 overflow flag (`FT2`).
pub const STATUS_TIMER2: u8 = 0x20;
/// Status bit 4: ADPCM End of Sample (`EOS`).
pub const STATUS_EOS: u8 = 0x10;
/// Status bit 3: ADPCM Buffer Ready (`BRDY`).
pub const STATUS_BRDY: u8 = 0x08;
/// Status bit 0: ADPCM engine busy flag (`PCM_BSY`).
pub const STATUS_ADPCM_BUSY: u8 = 0x01;

/// Re-export key FM & ADPCM types at crate root for ergonomics.
pub use adpcm::{
    decode_nibble, encode_sample, AdpcmEngine, ADPCM_STEP_MAX, ADPCM_STEP_MIN,
    DEFAULT_ADPCM_RAM_SIZE,
};
pub use fm::{
    EgState as Y8950EgState, FmChannel as Y8950FmChannel, FmEngine, FmOperator as Y8950FmOperator,
    EG_SILENCE as Y8950_EG_SILENCE,
};

/// External I/O port hooks for Y8950 Keyboard (`$05`/`$06`) and 4-bit I/O pins (`$18`/`$19`).
///
/// Mirrors `wasmulator_sound_psg::PsgIoPorts` so MSX boards can attach music keyboards,
/// DAC/ADC switches, or cartridge control lines without dynamic dispatch.
pub trait Y8950IoPorts {
    /// Read external MSX-AUDIO keyboard input register (`$05`).
    fn read_keyboard(&mut self) -> u8 {
        0xFF
    }
    /// Write external MSX-AUDIO keyboard scan output register (`$06`).
    fn write_keyboard(&mut self, _val: u8) {}
    /// Read external 4-bit I/O port pins (`$19` bits 3..0 when configured as inputs in `$18`).
    fn read_io_port(&mut self) -> u8 {
        0x0F
    }
    /// Write external 4-bit I/O port output latch (`$19` bits 3..0 when configured as outputs in `$18`).
    fn write_io_port(&mut self, _val: u8) {}
}

/// Default no-op external I/O implementation for boards without wired Y8950 keyboard/IO pins.
#[derive(Copy, Clone, Debug, Default)]
pub struct NoIoPorts;

impl Y8950IoPorts for NoIoPorts {}

#[cfg(feature = "serde")]
mod serde_u8_256 {
    use core::fmt;
    use serde::de::{self, SeqAccess, Visitor};
    use serde::{Deserializer, Serializer};

    pub fn serialize<S: Serializer>(arr: &[u8; 256], serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_bytes(arr)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<[u8; 256], D::Error> {
        struct Bytes256Visitor;

        impl<'de> Visitor<'de> for Bytes256Visitor {
            type Value = [u8; 256];

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a 256-byte array")
            }

            fn visit_bytes<E: de::Error>(self, v: &[u8]) -> Result<Self::Value, E> {
                if v.len() != 256 {
                    return Err(E::invalid_length(v.len(), &self));
                }
                let mut out = [0u8; 256];
                out.copy_from_slice(v);
                Ok(out)
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut out = [0u8; 256];
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = seq
                        .next_element()?
                        .ok_or_else(|| de::Error::invalid_length(i, &self))?;
                }
                Ok(out)
            }
        }

        deserializer.deserialize_bytes(Bytes256Visitor)
    }
}

/// Clean-room Yamaha Y8950 (MSX-AUDIO) chip state.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Y8950 {
    /// Latched register address (`$00..=$FF`).
    addr_latch: u8,
    /// Shadow register mirror for inspection and debugging.
    #[cfg_attr(feature = "serde", serde(with = "serde_u8_256"))]
    regs: [u8; 256],

    /// OPL1 9-channel FM + 5-instrument rhythm engine.
    fm: FmEngine,
    /// 4-bit Delta-T ADPCM + sample RAM engine.
    adpcm: AdpcmEngine,

    /// Timer 1 reload preset (`$02`).
    timer1_latch: u8,
    /// Timer 2 reload preset (`$03`).
    timer2_latch: u8,
    /// Timer 1 active 8-bit up-counter.
    timer1_counter: u8,
    /// Timer 2 active 8-bit up-counter.
    timer2_counter: u8,
    /// Timer 1 FM-sample prescaler (`0..4`).
    timer1_prescaler: u8,
    /// Timer 2 FM-sample prescaler (`0..16`).
    timer2_prescaler: u8,
    /// Timer 1 enabled (`$04` bit 0).
    timer1_running: bool,
    /// Timer 2 enabled (`$04` bit 1).
    timer2_running: bool,

    /// Status flag mask bits from `$04` (`0x78`: T1, T2, EOS, BRDY).
    irq_mask: u8,
    /// Active unmasked status flags (`0x78`: T1, T2, EOS, BRDY).
    status_flags: u8,

    /// 4-bit I/O direction control (`$18`, `1` = output, `0` = input).
    io_dir: u8,
    /// 4-bit I/O output data latch (`$19`).
    io_data_latch: u8,
    /// Keyboard output latch (`$06`).
    keyboard_out: u8,

    /// Fractional master-clock remainder (`0..72`) when clocking via `step_cycles`.
    clock_accum: u32,
    /// Last mixed mono 16-bit sample (FM + ADPCM).
    last_sample: i16,
}

impl Default for Y8950 {
    fn default() -> Self {
        Self::new()
    }
}

impl Y8950 {
    /// Construct a new Y8950 with the full 256 KiB ADPCM sample RAM in power-on reset state.
    pub fn new() -> Self {
        Self::with_ram_size(DEFAULT_ADPCM_RAM_SIZE)
    }

    /// Construct a new Y8950 with a custom power-of-two ADPCM sample RAM size (`1 KiB..=256 KiB`).
    pub fn with_ram_size(ram_size: usize) -> Self {
        Self {
            addr_latch: 0,
            regs: [0; 256],
            fm: FmEngine::new(),
            adpcm: AdpcmEngine::new(ram_size),
            timer1_latch: 0,
            timer2_latch: 0,
            timer1_counter: 0,
            timer2_counter: 0,
            timer1_prescaler: 0,
            timer2_prescaler: 0,
            timer1_running: false,
            timer2_running: false,
            irq_mask: 0,
            status_flags: 0,
            io_dir: 0,
            io_data_latch: 0,
            keyboard_out: 0,
            clock_accum: 0,
            last_sample: 0,
        }
    }

    /// Reset chip registers, FM, ADPCM, timers, and sample RAM cleanly to power-on state.
    pub fn reset(&mut self) {
        let ram_len = self.adpcm.ram.len();
        *self = Self::with_ram_size(ram_len);
    }

    /// Latch the active register address (MSX-AUDIO port `$C0` write).
    #[inline]
    pub fn write_address(&mut self, addr: u8) {
        self.addr_latch = addr;
    }

    /// Return the currently latched register address.
    #[inline]
    pub const fn address_latch(&self) -> u8 {
        self.addr_latch
    }

    /// Write data to the currently latched register using [`NoIoPorts`].
    #[inline]
    pub fn write_data(&mut self, val: u8) {
        let mut io = NoIoPorts;
        self.write_data_with_io(val, &mut io);
    }

    /// Convenience helper to latch `reg` and write `val` using [`NoIoPorts`].
    #[inline]
    pub fn write_register(&mut self, reg: u8, val: u8) {
        self.write_address(reg);
        self.write_data(val);
    }

    /// Write data to the currently latched register with external I/O port callbacks.
    pub fn write_data_with_io<I: Y8950IoPorts>(&mut self, val: u8, io: &mut I) {
        let reg = self.addr_latch;
        self.regs[usize::from(reg)] = val;

        match reg {
            0x02 => {
                self.timer1_latch = val;
            }
            0x03 => {
                self.timer2_latch = val;
            }
            0x04 => {
                if (val & 0x80) != 0 {
                    // IRQ_RST clears all latched status flags without modifying masks/timers.
                    self.status_flags = 0;
                } else {
                    self.irq_mask = val & 0x78;
                    self.status_flags &= !self.irq_mask;

                    let st1 = (val & 0x01) != 0;
                    if st1 && !self.timer1_running {
                        self.timer1_counter = self.timer1_latch;
                        self.timer1_prescaler = 0;
                    }
                    self.timer1_running = st1;

                    let st2 = (val & 0x02) != 0;
                    if st2 && !self.timer2_running {
                        self.timer2_counter = self.timer2_latch;
                        self.timer2_prescaler = 0;
                    }
                    self.timer2_running = st2;
                }
            }
            0x06 => {
                self.keyboard_out = val;
                io.write_keyboard(val);
            }
            0x07 => {
                let flags = self.adpcm.write_ctrl1(val);
                self.raise_flags(flags);
            }
            0x08 => {
                self.fm.csm_mode = (val & 0x80) != 0;
                self.fm.note_sel = (val & 0x40) != 0;
                self.adpcm.write_ctrl2(val);
            }
            0x09 => self.adpcm.write_start_lo(val),
            0x0A => self.adpcm.write_start_hi(val),
            0x0B => self.adpcm.write_stop_lo(val),
            0x0C => self.adpcm.write_stop_hi(val),
            0x0D => self.adpcm.write_prescale_lo(val),
            0x0E => self.adpcm.write_prescale_hi(val),
            0x0F => {
                let flags = self.adpcm.write_data_reg(val);
                self.raise_flags(flags);
            }
            0x10 => self.adpcm.write_delta_n_lo(val),
            0x11 => self.adpcm.write_delta_n_hi(val),
            0x12 => self.adpcm.write_level(val),
            0x18 => {
                self.io_dir = val & 0x0F;
                if self.io_dir != 0 {
                    io.write_io_port(self.io_data_latch & self.io_dir);
                }
            }
            0x19 => {
                self.io_data_latch = val & 0x0F;
                if self.io_dir != 0 {
                    io.write_io_port(self.io_data_latch & self.io_dir);
                }
            }
            0x20..=0x35 => {
                let slot = OFFSET_TO_SLOT[usize::from(reg - 0x20)];
                if slot != 0xFF {
                    self.fm.write_operator_20(usize::from(slot), val);
                }
            }
            0x40..=0x55 => {
                let slot = OFFSET_TO_SLOT[usize::from(reg - 0x40)];
                if slot != 0xFF {
                    self.fm.write_operator_40(usize::from(slot), val);
                }
            }
            0x60..=0x75 => {
                let slot = OFFSET_TO_SLOT[usize::from(reg - 0x60)];
                if slot != 0xFF {
                    self.fm.write_operator_60(usize::from(slot), val);
                }
            }
            0x80..=0x95 => {
                let slot = OFFSET_TO_SLOT[usize::from(reg - 0x80)];
                if slot != 0xFF {
                    self.fm.write_operator_80(usize::from(slot), val);
                }
            }
            0xA0..=0xA8 => {
                self.fm.write_channel_a0(usize::from(reg - 0xA0), val);
            }
            0xB0..=0xB8 => {
                self.fm.write_channel_b0(usize::from(reg - 0xB0), val);
            }
            0xBD => {
                self.fm.write_rhythm_bd(val);
            }
            0xC0..=0xC8 => {
                self.fm.write_channel_c0(usize::from(reg - 0xC0), val);
            }
            _ => {}
        }
    }

    /// Read the Y8950 status register (MSX-AUDIO port `$C0` read).
    ///
    /// Bits: `7 = IRQ`, `6 = FT1`, `5 = FT2`, `4 = EOS`, `3 = BRDY`, `0 = PCM_BSY`.
    #[inline]
    pub const fn read_status(&self) -> u8 {
        let flags = self.status_flags & 0x78;
        let irq = if flags != 0 { STATUS_IRQ } else { 0 };
        let busy = if self.adpcm.is_busy() {
            STATUS_ADPCM_BUSY
        } else {
            0
        };
        irq | flags | busy
    }

    /// Return `true` when the composite IRQ line (`status` bit 7) is asserted.
    #[inline]
    pub const fn irq_pending(&self) -> bool {
        (self.status_flags & 0x78) != 0
    }

    /// Read data from the currently latched register using [`NoIoPorts`].
    #[inline]
    pub fn read_data(&mut self) -> u8 {
        let mut io = NoIoPorts;
        self.read_data_with_io(&mut io)
    }

    /// Read data from the currently latched register with external I/O port callbacks.
    pub fn read_data_with_io<I: Y8950IoPorts>(&mut self, io: &mut I) -> u8 {
        match self.addr_latch {
            0x05 => io.read_keyboard(),
            0x0F => {
                let (byte, flags) = self.adpcm.read_data_reg();
                self.raise_flags(flags);
                byte
            }
            0x19 => {
                let ext = io.read_io_port() & 0x0F;
                (self.io_data_latch & self.io_dir) | (ext & !self.io_dir)
            }
            0x1A => self.adpcm.pcm_data_byte(),
            _ => 0xFF,
        }
    }

    /// Non-mutating register shadow read for inspection/debugging.
    #[inline]
    pub const fn peek_register(&self, reg: u8) -> u8 {
        self.regs[reg as usize]
    }

    /// Set the external ADC input sample used during ADPCM recording mode (`$07` REC=1).
    #[inline]
    pub fn set_adc_input(&mut self, sample: i16) {
        self.adpcm.adc_input = sample;
    }

    /// Read-only view of internal ADPCM sample RAM.
    #[inline]
    pub fn adpcm_ram(&self) -> &[u8] {
        &self.adpcm.ram
    }

    /// Mutable view of internal ADPCM sample RAM (for host preload/inspection).
    #[inline]
    pub fn adpcm_ram_mut(&mut self) -> &mut [u8] {
        &mut self.adpcm.ram
    }

    /// Access FM engine state for inspection and testing.
    #[inline]
    pub const fn fm(&self) -> &FmEngine {
        &self.fm
    }

    /// Access ADPCM engine state for inspection and testing.
    #[inline]
    pub const fn adpcm(&self) -> &AdpcmEngine {
        &self.adpcm
    }

    /// Inspect an FM operator (`0..18`).
    #[inline]
    pub const fn operator(&self, slot: usize) -> &FmOperator {
        &self.fm.operators[slot]
    }

    /// Inspect an FM channel (`0..9`).
    #[inline]
    pub const fn channel(&self, ch: usize) -> &FmChannel {
        &self.fm.channels[ch]
    }

    /// Return whether FM rhythm mode (`$BD` bit 5) is active.
    #[inline]
    pub const fn is_rhythm_mode(&self) -> bool {
        self.fm.is_rhythm_mode()
    }

    /// Return the most recent FM-only mono sample.
    #[inline]
    pub const fn last_fm_sample(&self) -> i16 {
        self.fm.last_sample
    }

    /// Return the most recent ADPCM-only mono sample.
    #[inline]
    pub const fn last_adpcm_sample(&self) -> i16 {
        self.adpcm.last_output
    }

    /// Return the most recent mixed mono 16-bit sample without advancing clocks.
    #[inline]
    pub const fn current_sample_i16(&self) -> i16 {
        self.last_sample
    }

    /// Return the most recent mixed stereo 16-bit sample `(L, R)` without advancing clocks.
    #[inline]
    pub const fn current_sample_stereo_i16(&self) -> (i16, i16) {
        (self.last_sample, self.last_sample)
    }

    /// Return the most recent mixed mono `f32` sample (`-1.0..=1.0`).
    #[inline]
    pub fn current_sample_f32(&self) -> f32 {
        f32::from(self.last_sample) * (1.0 / 32768.0)
    }

    /// Advance by `master_cycles` of the 3.579545 MHz clock (one internal sample per 72 cycles).
    pub fn step_cycles(&mut self, master_cycles: u32) {
        let total = self.clock_accum + master_cycles;
        let samples = total / CLOCKS_PER_SAMPLE;
        self.clock_accum = total % CLOCKS_PER_SAMPLE;
        for _ in 0..samples {
            self.clock_sample();
        }
    }

    /// Advance one internal sample (`~49,716 Hz`), stepping Timers, FM, and ADPCM.
    ///
    /// Zero heap allocations; pure integer fixed-point synthesis.
    pub fn clock_sample(&mut self) -> i16 {
        self.step_timers();
        let fm_out = i32::from(self.fm.clock_sample());
        let (adpcm_out, adpcm_flags) = self.adpcm.clock_sample();
        if adpcm_flags != 0 {
            self.raise_flags(adpcm_flags);
        }
        let mixed = (fm_out + i32::from(adpcm_out)).clamp(-32_768, 32_767) as i16;
        self.last_sample = mixed;
        mixed
    }

    /// Advance one internal sample and return stereo `(L, R)` signed 16-bit PCM.
    #[inline]
    pub fn clock_sample_stereo(&mut self) -> (i16, i16) {
        let s = self.clock_sample();
        (s, s)
    }

    /// Advance one internal sample and return normalized mono `f32` in `-1.0..=1.0`.
    #[inline]
    pub fn clock_sample_f32(&mut self) -> f32 {
        f32::from(self.clock_sample()) * (1.0 / 32768.0)
    }

    /// Advance one internal sample and return normalized stereo `(f32, f32)` in `-1.0..=1.0`.
    #[inline]
    pub fn clock_sample_stereo_f32(&mut self) -> (f32, f32) {
        let s = self.clock_sample_f32();
        (s, s)
    }

    #[inline]
    fn raise_flags(&mut self, flags: u8) {
        let unmasked = flags & 0x78 & !self.irq_mask;
        self.status_flags |= unmasked;
    }

    #[inline]
    fn step_timers(&mut self) {
        if self.timer1_running {
            self.timer1_prescaler += 1;
            if self.timer1_prescaler >= TIMER1_SAMPLES_PER_TICK {
                self.timer1_prescaler = 0;
                let (next, overflow) = self.timer1_counter.overflowing_add(1);
                if overflow {
                    self.timer1_counter = self.timer1_latch;
                    self.raise_flags(STATUS_TIMER1);
                    if self.fm.csm_mode {
                        self.fm.trigger_csm_pulse();
                    }
                } else {
                    self.timer1_counter = next;
                }
            }
        }

        if self.timer2_running {
            self.timer2_prescaler += 1;
            if self.timer2_prescaler >= TIMER2_SAMPLES_PER_TICK {
                self.timer2_prescaler = 0;
                let (next, overflow) = self.timer2_counter.overflowing_add(1);
                if overflow {
                    self.timer2_counter = self.timer2_latch;
                    self.raise_flags(STATUS_TIMER2);
                } else {
                    self.timer2_counter = next;
                }
            }
        }
    }

    /// Return active EG silence constant (`511`) and `EgState` re-exports check helper.
    #[inline]
    pub const fn eg_silence() -> u16 {
        EG_SILENCE
    }

    /// Return current status of `BRDY` (`status` bit 3) and `EOS` (`status` bit 4).
    #[inline]
    pub const fn adpcm_flags(&self) -> (bool, bool) {
        (
            (self.status_flags & FLAG_BRDY) != 0,
            (self.status_flags & FLAG_EOS) != 0,
        )
    }

    /// Convenience helper confirming operator EG state for callers.
    #[inline]
    pub const fn operator_eg_state(&self, slot: usize) -> EgState {
        self.fm.operators[slot].eg_state
    }
}
