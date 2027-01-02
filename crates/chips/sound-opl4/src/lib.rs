// SPDX-License-Identifier: MIT
//! Clean-room Yamaha YMF278B (OPL4 / MoonSound) audio synthesizer core.
//!
//! Combines:
//! - **OPL3-compatible FM Engine** (100% built-in clean-room synthesis, zero proprietary ROM):
//!   two register banks (`FM1`/`FM2`), up to 18 2-operator or 6 4-operator + 6 2-operator
//!   channels, all 8 OPL3 waveforms, 4-channel/stereo panning, OPL2/OPL3 compatibility (`NEW`),
//!   rhythm mode, CSM, and Timer 1/2 + IRQ.
//! - **24-channel PCM Wavetable Engine** (YMF278B Wave registers):
//!   runtime-loaded optional wavebank (`load_wavebank` supporting BYO `yrw801` or CC0/MIT open
//!   replacement wavebank), writable PCM SRAM (512 KiB default, up to 2 MiB), `$02..=$06` memory
//!   read/write access, 12-byte wave header parsing (8/12/16-bit PCM), pitch interpolation,
//!   ADSR + pseudo-reverb + damp, 16-level stereo panning, and FM/PCM global mix levels.
//! - **Graceful no-wavebank mode**: FM operates normally, ROM PCM emits safe silence (`0`),
//!   and exposes `wavebank_loaded()` and non-blocking `missing_wavebank_notice()` state.
//! - **Compact SaveStates**: `serde` serialization and [`Opl4SaveState`] exclude the immutable
//!   wavebank ROM bytes while preserving all registers, channel states, timers, and writable SRAM.
//!
//! Pure `#![no_std]` (+ `alloc`), `#![forbid(unsafe_code)]`, deterministic integer fixed-point
//! synthesis, and zero heap allocations in sample-generation hot loops.

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod fm;
pub mod tables;
pub mod wave;

use alloc::vec::Vec;

use fm::{FmChannel, FmEgState, FmOperator};
use tables::{atten_to_gain_15, MIX_LEVEL_ATTEN, OFFSET_TO_SLOT};
use wave::{SampleFormat, WaveChannel, WaveEgState, WaveHeader};

/// Master input clock frequency of YMF278B OPL4 (`33.8688 MHz`).
pub const MASTER_CLOCK_HZ: u32 = 33_868_800;

/// Internal output sample rate (`33,868,800 / 768 = 44,100 Hz`).
pub const SAMPLE_RATE_HZ: u32 = 44_100;

/// Master clocks per internal stereo sample (`768`).
pub const CLOCKS_PER_SAMPLE: u32 = 768;

/// IBM PC / AdLib / Sound Blaster OPL2/OPL3 master crystal clock (`14.31818 MHz`).
pub const PC_OPL3_MASTER_CLOCK_HZ: u32 = 14_318_180;

/// IBM PC / AdLib / Sound Blaster OPL2/OPL3 master clocks per internal stereo sample (`288`).
pub const PC_OPL3_CLOCKS_PER_SAMPLE: u32 = 288;

/// IBM PC / AdLib / Sound Blaster OPL2/OPL3 native output sample rate
/// (`14,318,180 / 288 = 49,715.9027... Hz`, rounded to `49,716 Hz`).
pub const PC_OPL3_SAMPLE_RATE_HZ: u32 = 49_716;

#[cfg(feature = "serde")]
const fn default_sample_rate_hz() -> u32 {
    SAMPLE_RATE_HZ
}

/// MSX Z80 clock frequency (`3.579545 MHz`) for exact Bresenham stepping via [`Opl4::step_msx_cycles`].
pub const MSX_CLOCK_HZ: u32 = 3_579_545;

/// Status bit 7: Composite IRQ pending flag.
pub const STATUS_IRQ: u8 = 0x80;
/// Status bit 6: Timer 1 overflow flag (`FT1`, 80 µs).
pub const STATUS_TIMER1: u8 = 0x40;
/// Status bit 5: Timer 2 overflow flag (`FT2`, 320 µs).
pub const STATUS_TIMER2: u8 = 0x20;

/// Re-export key FM and Wave types at crate root.
pub use fm::{
    FmChannel as Opl4FmChannel, FmEgState as Opl4FmEgState, FmOperator as Opl4FmOperator, Opl3Fm,
    EG_SILENCE,
};
pub use wave::{
    Opl4Wave, SampleFormat as Opl4SampleFormat, WaveChannel as Opl4WaveChannel,
    WaveEgState as Opl4WaveEgState, WaveHeader as Opl4WaveHeader, DEFAULT_PCM_SRAM_SIZE,
    MAX_PCM_SRAM_SIZE, YMF278B_DEVICE_ID,
};

/// Runtime status of the optional external OPL4 PCM wavebank ROM.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum WavebankStatus {
    /// No wavebank loaded; FM works normally and ROM PCM emits safe silence.
    Unloaded,
    /// Runtime wavebank loaded (`byte_len` bytes, excluded from SaveStates).
    Loaded { byte_len: usize },
}

/// Compact serializable SaveState snapshot of [`Opl4`] excluding immutable wavebank ROM bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Opl4SaveState {
    pub fm1_addr_latch: u8,
    pub fm2_addr_latch: u8,
    pub wave_addr_latch: u8,
    pub opl4_mode: bool,
    pub fm: Opl3Fm,
    pub wave: Opl4Wave,
    pub timer1_latch: u8,
    pub timer2_latch: u8,
    pub timer1_counter: u8,
    pub timer2_counter: u8,
    pub timer1_accum: u32,
    pub timer2_accum: u32,
    pub timer1_running: bool,
    pub timer2_running: bool,
    pub irq_mask: u8,
    pub status_flags: u8,
    pub master_clock_accum: u32,
    pub msx_clock_accum: u64,
    pub last_stereo: (i16, i16),
    /// Configured internal sample rate in Hz (`44,100` for MSX OPL4; `49,716` for IBM PC OPL2/3).
    #[cfg_attr(feature = "serde", serde(default = "default_sample_rate_hz"))]
    pub sample_rate_hz: u32,
}

/// Clean-room Yamaha YMF278B (OPL4 / MoonSound) synthesizer.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Opl4 {
    fm1_addr_latch: u8,
    fm2_addr_latch: u8,
    wave_addr_latch: u8,
    /// OPL4 Wave engine enable (`$105` bit 1 = `NEW2`).
    opl4_mode: bool,

    /// OPL3-compatible 2-bank FM engine.
    fm: Opl3Fm,
    /// 24-channel PCM wavetable engine (including writable PCM SRAM).
    wave: Opl4Wave,

    /// Timer 1 reload preset (`$002`, 80 µs / tick).
    timer1_latch: u8,
    /// Timer 2 reload preset (`$003`, 320 µs / tick).
    timer2_latch: u8,
    timer1_counter: u8,
    timer2_counter: u8,
    /// Exact integer Bresenham accumulator for 80 µs Timer 1 (`12,500 Hz` vs `44,100 Hz`).
    timer1_accum: u32,
    /// Exact integer Bresenham accumulator for 320 µs Timer 2 (`3,125 Hz` vs `44,100 Hz`).
    timer2_accum: u32,
    timer1_running: bool,
    timer2_running: bool,
    /// Mask bits from `$004` (`0x60`: MASK_T1, MASK_T2).
    irq_mask: u8,
    /// Active unmasked timer status flags (`0x60`: FT1, FT2).
    status_flags: u8,

    /// Fractional 33.8688 MHz master-clock remainder (`0..768`).
    master_clock_accum: u32,
    /// Fractional MSX Z80-clock Bresenham accumulator (`0..3_579_545`).
    msx_clock_accum: u64,
    /// Most recent mixed stereo 16-bit output `(L, R)`.
    last_stereo: (i16, i16),
    /// Configured internal sample rate in Hz used for Timer 1/2 dividers (`44,100` default for
    /// MSX YMF278B OPL4; `49,716` for IBM PC AdLib/SB16 YMF262 OPL2/OPL3).
    #[cfg_attr(feature = "serde", serde(default = "default_sample_rate_hz"))]
    sample_rate_hz: u32,

    /// Optional runtime-loaded immutable wavebank ROM (strictly excluded from serde SaveStates).
    #[cfg_attr(feature = "serde", serde(skip))]
    wavebank_rom: Vec<u8>,
}

impl Default for Opl4 {
    fn default() -> Self {
        Self::new()
    }
}

impl Opl4 {
    /// Construct a new OPL4 in power-on reset state (512 KiB PCM SRAM, 44,100 Hz MSX rate,
    /// no wavebank loaded).
    pub fn new() -> Self {
        Self::with_sram_size_and_rate(DEFAULT_PCM_SRAM_SIZE, SAMPLE_RATE_HZ)
    }

    /// Construct a new IBM PC AdLib / Sound Blaster OPL2/OPL3 instance clocked at the authentic
    /// `49,716 Hz` (`14.31818 MHz / 288`) PC sample rate with minimal `4 KiB` unused wave SRAM.
    pub fn new_pc_opl3() -> Self {
        Self::with_sram_size_and_rate(4096, PC_OPL3_SAMPLE_RATE_HZ)
    }

    /// Construct a new OPL4 with a custom power-of-two PCM SRAM size (`4 KiB..=2 MiB`) at the
    /// default MSX `44,100 Hz` sample rate.
    pub fn with_sram_size(sram_size: usize) -> Self {
        Self::with_sram_size_and_rate(sram_size, SAMPLE_RATE_HZ)
    }

    /// Construct a new OPL4 with a custom PCM SRAM size and internal sample rate in Hz
    /// (e.g. [`SAMPLE_RATE_HZ`] = `44,100` for MSX or [`PC_OPL3_SAMPLE_RATE_HZ`] = `49,716` for PC).
    pub fn with_sram_size_and_rate(sram_size: usize, sample_rate_hz: u32) -> Self {
        Self {
            fm1_addr_latch: 0,
            fm2_addr_latch: 0,
            wave_addr_latch: 0,
            opl4_mode: false,
            fm: Opl3Fm::new(),
            wave: Opl4Wave::new(sram_size),
            timer1_latch: 0,
            timer2_latch: 0,
            timer1_counter: 0,
            timer2_counter: 0,
            timer1_accum: 0,
            timer2_accum: 0,
            timer1_running: false,
            timer2_running: false,
            irq_mask: 0,
            status_flags: 0,
            master_clock_accum: 0,
            msx_clock_accum: 0,
            last_stereo: (0, 0),
            sample_rate_hz: sample_rate_hz.max(1),
            wavebank_rom: Vec::new(),
        }
    }

    /// Reset all mutable registers, FM/Wave channels, timers, and SRAM while keeping any loaded
    /// wavebank ROM and configured `sample_rate_hz`.
    pub fn reset(&mut self) {
        let sram_len = self.wave.sram.len();
        let rate_hz = self.sample_rate_hz;
        let rom = core::mem::take(&mut self.wavebank_rom);
        *self = Self::with_sram_size_and_rate(sram_len, rate_hz);
        self.wavebank_rom = rom;
    }

    /// Return the configured internal output sample rate in Hz (`44,100` default; `49,716` for PC).
    #[inline]
    pub const fn sample_rate_hz(&self) -> u32 {
        self.sample_rate_hz
    }

    /// Set the internal output sample rate in Hz (used to parameterize the 80 µs Timer 1 and
    /// 320 µs Timer 2 dividers; clamped to `>= 1`).
    #[inline]
    pub fn set_sample_rate_hz(&mut self, sample_rate_hz: u32) {
        self.sample_rate_hz = sample_rate_hz.max(1);
    }

    /// Load an immutable runtime PCM wavebank (user BYO `yrw801` 2 MiB ROM or CC0/MIT open wavebank).
    ///
    /// Wavebank bytes are excluded from SaveStates to keep snapshots compact.
    pub fn load_wavebank(&mut self, data: &[u8]) {
        self.wavebank_rom.clear();
        let copy_len = data.len().min(MAX_PCM_SRAM_SIZE);
        self.wavebank_rom.extend_from_slice(&data[..copy_len]);
        self.wave.missing_wavebank_notice = false;
        for ch in &mut self.wave.channels {
            ch.missing_rom_source = false;
        }
    }

    /// Unload the runtime wavebank ROM; ROM PCM channels revert to safe silence.
    pub fn unload_wavebank(&mut self) {
        self.wavebank_rom.clear();
    }

    /// Return `true` if a runtime PCM wavebank is currently loaded.
    #[inline]
    pub fn wavebank_loaded(&self) -> bool {
        !self.wavebank_rom.is_empty()
    }

    /// Return the byte length of the currently loaded wavebank (`0` if none).
    #[inline]
    pub fn wavebank_size(&self) -> usize {
        self.wavebank_rom.len()
    }

    /// Return structured wavebank load status for host UIs.
    #[inline]
    pub fn wavebank_status(&self) -> WavebankStatus {
        if self.wavebank_rom.is_empty() {
            WavebankStatus::Unloaded
        } else {
            WavebankStatus::Loaded {
                byte_len: self.wavebank_rom.len(),
            }
        }
    }

    /// Return `true` if guest software attempted ROM PCM playback while no wavebank was loaded.
    ///
    /// Hosts can poll this non-blocking flag to inform the user that FM is playing normally
    /// while OPL4 PCM wavetable voices are muted pending a BYO or open wavebank.
    #[inline]
    pub const fn missing_wavebank_notice(&self) -> bool {
        self.wave.missing_wavebank_notice
    }

    /// Clear the non-blocking missing-wavebank notice flag after host acknowledgement.
    #[inline]
    pub fn clear_missing_wavebank_notice(&mut self) {
        self.wave.missing_wavebank_notice = false;
    }

    /// Read-only view of writable PCM SRAM.
    #[inline]
    pub fn pcm_sram(&self) -> &[u8] {
        &self.wave.sram
    }

    /// Mutable view of writable PCM SRAM.
    #[inline]
    pub fn pcm_sram_mut(&mut self) -> &mut [u8] {
        &mut self.wave.sram
    }

    /// Return whether OPL3 extended FM mode (`$105` bit 0 = `NEW`) is active.
    #[inline]
    pub const fn is_opl3_mode(&self) -> bool {
        self.fm.is_opl3_mode()
    }

    /// Return whether OPL4 PCM wavetable mode (`$105` bit 1 = `NEW2`) is active.
    #[inline]
    pub const fn is_opl4_mode(&self) -> bool {
        self.opl4_mode
    }

    /// Latch FM Bank 1 register address (MoonSound port `$C4` write).
    #[inline]
    pub fn write_fm1_address(&mut self, addr: u8) {
        self.fm1_addr_latch = addr;
    }

    /// Write FM Bank 1 register data (MoonSound port `$C5` write).
    #[inline]
    pub fn write_fm1_data(&mut self, val: u8) {
        self.write_fm_register(0, self.fm1_addr_latch, val);
    }

    /// Latch FM Bank 2 register address (MoonSound port `$C6` write).
    #[inline]
    pub fn write_fm2_address(&mut self, addr: u8) {
        self.fm2_addr_latch = addr;
    }

    /// Write FM Bank 2 register data (MoonSound port `$C7` write).
    #[inline]
    pub fn write_fm2_data(&mut self, val: u8) {
        self.write_fm_register(1, self.fm2_addr_latch, val);
    }

    /// Write directly to FM bank (`0` = FM1, `1` = FM2) register `reg`.
    pub fn write_fm_register(&mut self, bank: u8, reg: u8, val: u8) {
        let bank_idx = usize::from(bank & 1);

        if bank_idx == 1 {
            match reg {
                0x04 => {
                    if self.fm.opl3_mode {
                        self.fm.four_op_sel = val & 0x3F;
                    }
                    return;
                }
                0x05 => {
                    self.fm.opl3_mode = (val & 0x01) != 0;
                    self.opl4_mode = (val & 0x02) != 0;
                    if !self.fm.opl3_mode {
                        self.fm.four_op_sel = 0;
                    }
                    return;
                }
                _ => {}
            }
        } else {
            match reg {
                0x01 => {
                    self.fm.wse = (val & 0x20) != 0;
                    return;
                }
                0x02 => {
                    self.timer1_latch = val;
                    return;
                }
                0x03 => {
                    self.timer2_latch = val;
                    return;
                }
                0x04 => {
                    if (val & 0x80) != 0 {
                        self.status_flags = 0;
                    } else {
                        self.irq_mask = val & 0x60;
                        self.status_flags &= !self.irq_mask;

                        let st1 = (val & 0x01) != 0;
                        if st1 && !self.timer1_running {
                            self.timer1_counter = self.timer1_latch;
                            self.timer1_accum = 0;
                        }
                        self.timer1_running = st1;

                        let st2 = (val & 0x02) != 0;
                        if st2 && !self.timer2_running {
                            self.timer2_counter = self.timer2_latch;
                            self.timer2_accum = 0;
                        }
                        self.timer2_running = st2;
                    }
                    return;
                }
                0x08 => {
                    self.fm.csm_mode = (val & 0x80) != 0;
                    self.fm.note_sel = (val & 0x40) != 0;
                    return;
                }
                0xBD => {
                    self.fm.write_rhythm_bd(val);
                    return;
                }
                _ => {}
            }
        }

        match reg {
            0x20..=0x35 => {
                let slot = OFFSET_TO_SLOT[usize::from(reg - 0x20)];
                if slot != 0xFF {
                    self.fm.write_operator_20(bank_idx, usize::from(slot), val);
                }
            }
            0x40..=0x55 => {
                let slot = OFFSET_TO_SLOT[usize::from(reg - 0x40)];
                if slot != 0xFF {
                    self.fm.write_operator_40(bank_idx, usize::from(slot), val);
                }
            }
            0x60..=0x75 => {
                let slot = OFFSET_TO_SLOT[usize::from(reg - 0x60)];
                if slot != 0xFF {
                    self.fm.write_operator_60(bank_idx, usize::from(slot), val);
                }
            }
            0x80..=0x95 => {
                let slot = OFFSET_TO_SLOT[usize::from(reg - 0x80)];
                if slot != 0xFF {
                    self.fm.write_operator_80(bank_idx, usize::from(slot), val);
                }
            }
            0xA0..=0xA8 => {
                self.fm
                    .write_channel_a0(bank_idx, usize::from(reg - 0xA0), val);
            }
            0xB0..=0xB8 => {
                self.fm
                    .write_channel_b0(bank_idx, usize::from(reg - 0xB0), val);
            }
            0xC0..=0xC8 => {
                self.fm
                    .write_channel_c0(bank_idx, usize::from(reg - 0xC0), val);
            }
            0xE0..=0xF5 => {
                let slot = OFFSET_TO_SLOT[usize::from(reg - 0xE0)];
                if slot != 0xFF {
                    self.fm.write_operator_e0(bank_idx, usize::from(slot), val);
                }
            }
            _ => {}
        }
    }

    /// Read the OPL4 FM status register (MoonSound port `$C4` read).
    ///
    /// Bits: `7 = IRQ`, `6 = FT1`, `5 = FT2`.
    #[inline]
    pub const fn read_status(&self) -> u8 {
        let flags = self.status_flags & 0x60;
        let irq = if flags != 0 { STATUS_IRQ } else { 0 };
        irq | flags
    }

    /// Return `true` when the composite timer IRQ line is asserted.
    #[inline]
    pub const fn irq_pending(&self) -> bool {
        (self.status_flags & 0x60) != 0
    }

    /// Latch Wave register address (MoonSound port `$7E` write).
    #[inline]
    pub fn write_wave_address(&mut self, addr: u8) {
        self.wave_addr_latch = addr;
    }

    /// Write data to the latched Wave register (MoonSound port `$7F` write).
    #[inline]
    pub fn write_wave_data(&mut self, val: u8) {
        self.write_wave_register(self.wave_addr_latch, val);
    }

    /// Read data from the latched Wave register (MoonSound port `$7F` read).
    #[inline]
    pub fn read_wave_data(&mut self) -> u8 {
        self.read_wave_register(self.wave_addr_latch)
    }

    /// Write directly to a Wave register (`$00..=$FF`).
    ///
    /// Per YMF278B spec, Wave registers accept writes when OPL4 mode (`$105` bit 1 = `NEW2`)
    /// is enabled; `$02` is also accessible whenever OPL4 mode is enabled.
    pub fn write_wave_register(&mut self, reg: u8, val: u8) {
        if !self.opl4_mode {
            return;
        }
        self.wave.write_register(reg, val, &self.wavebank_rom);
    }

    /// Read directly from a Wave register (`$00..=$FF`).
    pub fn read_wave_register(&mut self, reg: u8) -> u8 {
        if !self.opl4_mode {
            return 0xFF;
        }
        self.wave.read_register(reg, &self.wavebank_rom)
    }

    /// Inspect FM engine state.
    #[inline]
    pub const fn fm(&self) -> &Opl3Fm {
        &self.fm
    }

    /// Inspect Wave engine state.
    #[inline]
    pub const fn wave(&self) -> &Opl4Wave {
        &self.wave
    }

    /// Inspect one FM operator (`bank: 0..2`, `slot: 0..18`).
    #[inline]
    pub const fn fm_operator(&self, bank: usize, slot: usize) -> &FmOperator {
        &self.fm.operators[bank][slot]
    }

    /// Inspect one FM channel (`bank: 0..2`, `ch: 0..9`).
    #[inline]
    pub const fn fm_channel(&self, bank: usize, ch: usize) -> &FmChannel {
        &self.fm.channels[bank][ch]
    }

    /// Inspect one PCM wave channel (`ch: 0..24`).
    #[inline]
    pub const fn wave_channel(&self, ch: usize) -> &WaveChannel {
        &self.wave.channels[ch]
    }

    /// Return last FM-only stereo output `(L, R)` before global mix scaling.
    #[inline]
    pub const fn last_fm_stereo(&self) -> (i16, i16) {
        self.fm.last_stereo
    }

    /// Return last FM 4-channel outputs `[A, B, C, D]`.
    #[inline]
    pub const fn last_fm_quad(&self) -> [i16; 4] {
        self.fm.last_quad
    }

    /// Return last Wave-only stereo output `(L, R)` before global mix scaling.
    #[inline]
    pub const fn last_wave_stereo(&self) -> (i16, i16) {
        self.wave.last_stereo
    }

    /// Return most recent mixed stereo 16-bit output `(L, R)` without advancing clocks.
    #[inline]
    pub const fn current_sample_stereo_i16(&self) -> (i16, i16) {
        self.last_stereo
    }

    /// Return most recent mixed stereo normalized `(f32, f32)` in `-1.0..=1.0`.
    #[inline]
    pub fn current_sample_stereo_f32(&self) -> (f32, f32) {
        (
            f32::from(self.last_stereo.0) * (1.0 / 32768.0),
            f32::from(self.last_stereo.1) * (1.0 / 32768.0),
        )
    }

    /// Advance by `master_cycles` of the 33.8688 MHz OPL4 master clock (`768` clocks/sample).
    pub fn step_cycles(&mut self, master_cycles: u32) {
        let total = self.master_clock_accum + master_cycles;
        let samples = total / CLOCKS_PER_SAMPLE;
        self.master_clock_accum = total % CLOCKS_PER_SAMPLE;
        for _ in 0..samples {
            self.clock_sample();
        }
    }

    /// Advance by `z80_cycles` of the 3.579545 MHz MSX system clock using exact integer Bresenham math.
    pub fn step_msx_cycles(&mut self, z80_cycles: u32) {
        let total = self.msx_clock_accum + u64::from(z80_cycles) * u64::from(SAMPLE_RATE_HZ);
        let denom = u64::from(MSX_CLOCK_HZ);
        let samples = total / denom;
        self.msx_clock_accum = total % denom;
        for _ in 0..samples {
            self.clock_sample();
        }
    }

    /// Advance by `pc_master_cycles` of the 14.31818 MHz IBM PC OPL2/OPL3 crystal clock
    /// (`288` clocks/sample -> `49,716 Hz`), returning the number of samples stepped.
    pub fn step_pc_cycles(&mut self, pc_master_cycles: u32) -> u32 {
        let total = self.master_clock_accum + pc_master_cycles;
        let samples = total / PC_OPL3_CLOCKS_PER_SAMPLE;
        self.master_clock_accum = total % PC_OPL3_CLOCKS_PER_SAMPLE;
        for _ in 0..samples {
            self.clock_sample_at_pc_rate();
        }
        samples
    }

    /// Advance one internal stereo sample at the configured [`Self::sample_rate_hz`] (`44,100 Hz`
    /// default for MSX OPL4; `49,716 Hz` when constructed via [`Self::new_pc_opl3`] or configured
    /// via [`Self::set_sample_rate_hz`]), stepping Timers, OPL3 FM, and 24-ch PCM Wave.
    ///
    /// Zero heap allocations; pure integer fixed-point synthesis.
    pub fn clock_sample(&mut self) -> (i16, i16) {
        let rate = self.sample_rate_hz;
        self.clock_sample_with_timer_rate(rate)
    }

    /// Advance one internal stereo sample explicitly using the IBM PC `49,716 Hz`
    /// (`14.31818 MHz / 288`) Timer 1/2 divider rate regardless of `self.sample_rate_hz`.
    ///
    /// Zero heap allocations; pure integer fixed-point synthesis.
    #[inline]
    pub fn clock_sample_at_pc_rate(&mut self) -> (i16, i16) {
        self.clock_sample_with_timer_rate(PC_OPL3_SAMPLE_RATE_HZ)
    }

    /// Advance one internal stereo sample at the IBM PC `49,716 Hz` rate and return normalized
    /// `(f32, f32)` in `-1.0..=1.0`.
    #[inline]
    pub fn clock_sample_at_pc_rate_f32(&mut self) -> (f32, f32) {
        let (l, r) = self.clock_sample_at_pc_rate();
        (
            f32::from(l) * (1.0 / 32768.0),
            f32::from(r) * (1.0 / 32768.0),
        )
    }

    #[inline]
    fn clock_sample_with_timer_rate(&mut self, timer_rate_hz: u32) -> (i16, i16) {
        self.step_timers_at_rate(timer_rate_hz);
        let (fm_l, fm_r) = self.fm.clock_sample();
        let (wv_l, wv_r) = self.wave.clock_sample(self.opl4_mode, &self.wavebank_rom);

        // Apply global $F8 FM mix and $F9 PCM mix stereo attenuation (0..-18 dB or mute).
        let fm_gain_l = atten_to_gain_15(MIX_LEVEL_ATTEN[usize::from(self.wave.fm_mix & 0x07)]);
        let fm_gain_r =
            atten_to_gain_15(MIX_LEVEL_ATTEN[usize::from((self.wave.fm_mix >> 3) & 0x07)]);
        let wv_gain_l = atten_to_gain_15(MIX_LEVEL_ATTEN[usize::from(self.wave.pcm_mix & 0x07)]);
        let wv_gain_r =
            atten_to_gain_15(MIX_LEVEL_ATTEN[usize::from((self.wave.pcm_mix >> 3) & 0x07)]);

        let out_l = ((i32::from(fm_l) * fm_gain_l) >> 15) + ((i32::from(wv_l) * wv_gain_l) >> 15);
        let out_r = ((i32::from(fm_r) * fm_gain_r) >> 15) + ((i32::from(wv_r) * wv_gain_r) >> 15);

        let stereo = (
            out_l.clamp(-32_768, 32_767) as i16,
            out_r.clamp(-32_768, 32_767) as i16,
        );
        self.last_stereo = stereo;
        stereo
    }

    /// Advance one internal stereo sample and return normalized `(f32, f32)` in `-1.0..=1.0`.
    #[inline]
    pub fn clock_sample_f32(&mut self) -> (f32, f32) {
        let (l, r) = self.clock_sample();
        (
            f32::from(l) * (1.0 / 32768.0),
            f32::from(r) * (1.0 / 32768.0),
        )
    }

    /// Capture a compact [`Opl4SaveState`] snapshot (excludes immutable wavebank ROM bytes).
    pub fn save_state(&self) -> Opl4SaveState {
        Opl4SaveState {
            fm1_addr_latch: self.fm1_addr_latch,
            fm2_addr_latch: self.fm2_addr_latch,
            wave_addr_latch: self.wave_addr_latch,
            opl4_mode: self.opl4_mode,
            fm: self.fm.clone(),
            wave: self.wave.clone(),
            timer1_latch: self.timer1_latch,
            timer2_latch: self.timer2_latch,
            timer1_counter: self.timer1_counter,
            timer2_counter: self.timer2_counter,
            timer1_accum: self.timer1_accum,
            timer2_accum: self.timer2_accum,
            timer1_running: self.timer1_running,
            timer2_running: self.timer2_running,
            irq_mask: self.irq_mask,
            status_flags: self.status_flags,
            master_clock_accum: self.master_clock_accum,
            msx_clock_accum: self.msx_clock_accum,
            last_stereo: self.last_stereo,
            sample_rate_hz: self.sample_rate_hz,
        }
    }

    /// Restore mutable state from an [`Opl4SaveState`] while preserving the loaded immutable wavebank ROM.
    pub fn load_state(&mut self, state: &Opl4SaveState) {
        self.fm1_addr_latch = state.fm1_addr_latch;
        self.fm2_addr_latch = state.fm2_addr_latch;
        self.wave_addr_latch = state.wave_addr_latch;
        self.opl4_mode = state.opl4_mode;
        self.fm = state.fm.clone();
        self.wave = state.wave.clone();
        self.timer1_latch = state.timer1_latch;
        self.timer2_latch = state.timer2_latch;
        self.timer1_counter = state.timer1_counter;
        self.timer2_counter = state.timer2_counter;
        self.timer1_accum = state.timer1_accum;
        self.timer2_accum = state.timer2_accum;
        self.timer1_running = state.timer1_running;
        self.timer2_running = state.timer2_running;
        self.irq_mask = state.irq_mask;
        self.status_flags = state.status_flags;
        self.master_clock_accum = state.master_clock_accum;
        self.msx_clock_accum = state.msx_clock_accum;
        self.last_stereo = state.last_stereo;
        self.sample_rate_hz = state.sample_rate_hz.max(1);
    }

    /// Replace all mutable fields from a deserialized [`Opl4`] while retaining `self`'s loaded wavebank ROM.
    pub fn restore_preserving_wavebank(&mut self, mut restored: Self) {
        restored.wavebank_rom = core::mem::take(&mut self.wavebank_rom);
        restored.sample_rate_hz = restored.sample_rate_hz.max(1);
        *self = restored;
    }

    #[inline]
    fn step_timers_at_rate(&mut self, rate_hz: u32) {
        let rate = rate_hz.max(1);
        // Exact 80 us Timer 1 tick rate (12,500 Hz vs sample rate).
        if self.timer1_running {
            self.timer1_accum += 12_500;
            while self.timer1_accum >= rate {
                self.timer1_accum -= rate;
                let (next, overflow) = self.timer1_counter.overflowing_add(1);
                if overflow {
                    self.timer1_counter = self.timer1_latch;
                    if (self.irq_mask & STATUS_TIMER1) == 0 {
                        self.status_flags |= STATUS_TIMER1;
                    }
                    if self.fm.csm_mode {
                        self.fm.trigger_csm_pulse();
                    }
                } else {
                    self.timer1_counter = next;
                }
            }
        }

        // Exact 320 us Timer 2 tick rate (3,125 Hz vs sample rate).
        if self.timer2_running {
            self.timer2_accum += 3_125;
            while self.timer2_accum >= rate {
                self.timer2_accum -= rate;
                let (next, overflow) = self.timer2_counter.overflowing_add(1);
                if overflow {
                    self.timer2_counter = self.timer2_latch;
                    if (self.irq_mask & STATUS_TIMER2) == 0 {
                        self.status_flags |= STATUS_TIMER2;
                    }
                } else {
                    self.timer2_counter = next;
                }
            }
        }
    }

    /// Reference helper for WaveHeader / SampleFormat / EG state inspection.
    #[inline]
    pub const fn wave_header(&self, ch: usize) -> &WaveHeader {
        &self.wave.channels[ch].header
    }

    #[inline]
    pub const fn wave_sample_format(&self, ch: usize) -> SampleFormat {
        self.wave.channels[ch].header.format
    }

    #[inline]
    pub const fn wave_eg_state(&self, ch: usize) -> WaveEgState {
        self.wave.channels[ch].eg_state
    }

    #[inline]
    pub const fn fm_eg_state(&self, bank: usize, slot: usize) -> FmEgState {
        self.fm.operators[bank][slot].eg_state
    }
}
