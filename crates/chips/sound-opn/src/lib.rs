// SPDX-License-Identifier: MIT
//! Clean-room Yamaha OPN family FM synthesizer crate (`YM2203` / `YM2608` / `YM2612`).
//!
//! Designed for direct shared reuse across:
//! - **Phase 10 PC-8801**: `OpnVariant::Ym2203` (OPN: 3 FM + 3 SSG) and
//!   `OpnVariant::Ym2608` (OPNA / Sound Board II: 6 FM + 3 SSG + 6-ch Procedural Rhythm + 256 KiB ADPCM-B)
//! - **Phase 11 Mega Drive / Genesis**: `OpnVariant::Ym2612` (OPN2: 6 FM + Ch6 PCM DAC + optional ladder quantization)
//! - **Phase 13 PC-9801**: `OpnVariant::Ym2203` (PC-9801-26K) and `OpnVariant::Ym2608` (PC-9801-86)
//!
//! Pure `#![no_std]` (+ `alloc`), `#![forbid(unsafe_code)]`, zero `dyn`, and zero heap
//! allocation in sample-generation hot loops.

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod adpcm;
pub mod fm;
pub mod rhythm;
pub mod tables;

pub use adpcm::{
    decode_nibble, encode_sample, AdpcmB, ADPCM_RAM_SIZE, ADPCM_STEP_MAX, ADPCM_STEP_MIN,
    FLAG_BRDY, FLAG_EOS, FLAG_ZERO,
};
pub use fm::{EgState, FmChannel, FmEngine, FmOperator, EG_SILENCE};
pub use rhythm::{RhythmInstrument, RhythmSynth, RhythmVoice, RHYTHM_CHANNEL_COUNT};
pub use wasmulator_sound_psg::{NoIoPorts, Psg, PsgIoPorts, PsgVariant};

/// Status flag bit 0: Timer A overflow (`TA`).
pub const STATUS_TIMER_A: u8 = 0x01;
/// Status flag bit 1: Timer B overflow (`TB`).
pub const STATUS_TIMER_B: u8 = 0x02;
/// Extended status flag bit 2: ADPCM-B End of Sample (`EOS`, YM2608).
pub const STATUS_EOS: u8 = FLAG_EOS;
/// Extended status flag bit 3: ADPCM-B Buffer Ready (`BRDY`, YM2608).
pub const STATUS_BRDY: u8 = FLAG_BRDY;
/// Extended status flag bit 4: ADPCM-B Zero / Limit reached (`ZERO`, YM2608).
pub const STATUS_ZERO: u8 = FLAG_ZERO;
/// Extended status flag bit 5: ADPCM-B active busy (`PCM_BSY`, YM2608).
pub const STATUS_PCM_BUSY: u8 = 0x20;
/// Status flag bit 7: Chip busy (`BUSY`, always `0` when ready).
pub const STATUS_BUSY: u8 = 0x80;

/// YM2608 hardware ID returned when reading Port 0 register `$FF`.
pub const YM2608_DEVICE_ID: u8 = 0x01;

/// Hardware chip variant selecting FM channel count, SSG, Rhythm, ADPCM-B, and DAC features.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum OpnVariant {
    /// Yamaha YM2203 (OPN): 3 FM channels + 3-channel YM2149 SSG + prescaler select (`$2D..$2F`).
    Ym2203,
    /// Yamaha YM2608 (OPNA / Sound Board II): 6 FM channels + SSG + LFO + stereo pan +
    /// 6-channel clean-room procedural Rhythm Synth + 256 KiB ADPCM-B Delta-T.
    Ym2608,
    /// Yamaha YM2612 (OPN2): 6 FM channels + LFO + stereo pan + Channel 6 8-bit/9-bit PCM DAC
    /// + optional discrete YM2612 ladder quantization.
    Ym2612,
}

/// Guest-only deterministic SaveState snapshot of an [`OpnChip`].
///
/// Includes the 256 KiB ADPCM-B external DRAM **only** for [`OpnVariant::Ym2608`];
/// `Ym2203` and `Ym2612` snapshots omit `rhythm` and `adpcm` completely (`None`).
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct OpnSnapshot {
    pub variant: OpnVariant,
    pub clock_hz: u32,
    pub addr_port0: u8,
    pub addr_port1: u8,
    pub last_addr_port: u8,
    pub prescaler_mode: u8,
    pub sch_mode: bool,
    pub irq_enable_29: u8,
    pub flag_mask_10: u8,
    pub status_flags: u8,
    pub timer_a_latch: u16,
    pub timer_a_counter: u16,
    pub timer_a_load: bool,
    pub timer_a_enable: bool,
    pub timer_b_latch: u8,
    pub timer_b_counter: u8,
    pub timer_b_prescaler: u8,
    pub timer_b_load: bool,
    pub timer_b_enable: bool,
    pub dac_data: u8,
    pub dac_enable: bool,
    pub ladder_effect: bool,
    pub clock_accum: u32,
    pub fm: FmEngine,
    pub psg: Option<Psg>,
    pub rhythm: Option<RhythmSynth>,
    pub adpcm: Option<AdpcmB>,
}

/// Unified Yamaha OPN (`YM2203` / `YM2608` / `YM2612`) sound chip emulator.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct OpnChip {
    variant: OpnVariant,
    clock_hz: u32,

    /// Latched register addresses for Port 0 and Port 1.
    addr_port0: u8,
    addr_port1: u8,
    /// Last port whose address register was written (`0` or `1`), used by `read_data`.
    last_addr_port: u8,

    /// YM2203 prescaler mode (`0` = `$2D` FM/6 SSG/4, `1` = `$2E` FM/3 SSG/2, `2` = `$2F` FM/2 SSG/1).
    prescaler_mode: u8,

    /// YM2608 `$29` bit 7 (`SCH`: `false` = 3ch YM2203 compat, `true` = 6ch OPNA mode).
    sch_mode: bool,
    /// YM2608 `$29` bits `4..0` IRQ enable mask (`ZERO, BRDY, EOS, TB, TA`; resets to `0x03`).
    irq_enable_29: u8,
    /// YM2608 Port 1 `$10` bits `4..0` status flag mask (`1` = masked; resets to `0x1C`).
    flag_mask_10: u8,
    /// Latched unmasked status flags (`bits 4..0 = ZERO, BRDY, EOS, TB, TA`).
    status_flags: u8,

    /// Timer A 10-bit reload preset (`$24`/`$25`, `0..=1023`).
    timer_a_latch: u16,
    /// Timer A active 10-bit up-counter (`overflows every (1024 - TA) FM samples`).
    timer_a_counter: u16,
    /// Timer A running flag (`$27` bit 0).
    timer_a_load: bool,
    /// Timer A overflow status flag enable (`$27` bit 2).
    timer_a_enable: bool,

    /// Timer B 8-bit reload preset (`$26`, `0..=255`).
    timer_b_latch: u8,
    /// Timer B active 8-bit up-counter (`overflows every 16 * (256 - TB) FM samples`).
    timer_b_counter: u8,
    /// Timer B 4-bit FM-sample prescaler (`0..16`).
    timer_b_prescaler: u8,
    /// Timer B running flag (`$27` bit 1).
    timer_b_load: bool,
    /// Timer B overflow status flag enable (`$27` bit 3).
    timer_b_enable: bool,

    /// YM2612 Channel 6 PCM DAC 8-bit unsigned sample (`$2A`, reset `0x80` = zero).
    dac_data: u8,
    /// YM2612 Channel 6 PCM DAC enable (`$2B` bit 7).
    dac_enable: bool,
    /// Optional discrete YM2612 9-bit DAC crossover ladder quantization effect.
    ladder_effect: bool,

    /// Master clock remainder accumulator when stepping via [`OpnChip::step_cycles`].
    clock_accum: u32,

    /// 4-operator FM core (shared across all 3 variants).
    fm: FmEngine,
    /// Integrated YM2149 SSG (present on YM2203 & YM2608; `None` on YM2612).
    psg: Option<Psg>,
    /// 6-channel clean-room procedural Rhythm Synth (present on YM2608 only).
    rhythm: Option<RhythmSynth>,
    /// 256 KiB ADPCM-B Delta-T engine (present on YM2608 only).
    adpcm: Option<AdpcmB>,
}

impl OpnChip {
    /// Construct a new OPN family chip of `variant` clocked at `clock_hz`.
    ///
    /// Typical hardware master clocks:
    /// - `OpnVariant::Ym2203`: `3_993_600` Hz (PC-8801mkIISR)
    /// - `OpnVariant::Ym2608`: `7_987_200` Hz (PC-8801MA Sound Board II)
    /// - `OpnVariant::Ym2612`: `7_670_454` Hz (Mega Drive NTSC) / `7_600_489` Hz (PAL)
    pub fn new(variant: OpnVariant, clock_hz: u32) -> Self {
        let psg = match variant {
            OpnVariant::Ym2203 | OpnVariant::Ym2608 => Some(Psg::new(PsgVariant::Ym2149)),
            OpnVariant::Ym2612 => None,
        };
        let (rhythm, adpcm) = match variant {
            OpnVariant::Ym2608 => (Some(RhythmSynth::new()), Some(AdpcmB::new())),
            OpnVariant::Ym2203 | OpnVariant::Ym2612 => (None, None),
        };
        Self {
            variant,
            clock_hz: clock_hz.max(1),
            addr_port0: 0,
            addr_port1: 0,
            last_addr_port: 0,
            prescaler_mode: 0,
            sch_mode: matches!(variant, OpnVariant::Ym2612),
            irq_enable_29: 0x03, // Timer A & B IRQs enabled on power-on (YM2203 compat)
            flag_mask_10: 0x1C,  // YM2608 reset: ZERO, BRDY, EOS masked; TA, TB unmasked
            status_flags: 0,
            timer_a_latch: 0,
            timer_a_counter: 0,
            timer_a_load: false,
            timer_a_enable: false,
            timer_b_latch: 0,
            timer_b_counter: 0,
            timer_b_prescaler: 0,
            timer_b_load: false,
            timer_b_enable: false,
            dac_data: 0x80,
            dac_enable: false,
            ladder_effect: false,
            clock_accum: 0,
            fm: FmEngine::new(),
            psg,
            rhythm,
            adpcm,
        }
    }

    /// Reset chip registers, FM/SSG/Rhythm/ADPCM state, and timers to power-on defaults.
    pub fn reset(&mut self) {
        let ladder = self.ladder_effect;
        *self = Self::new(self.variant, self.clock_hz);
        self.ladder_effect = ladder;
    }

    /// Return the configured chip variant.
    #[inline]
    pub const fn variant(&self) -> OpnVariant {
        self.variant
    }

    /// Return the configured master input clock frequency in Hz.
    #[inline]
    pub const fn clock_hz(&self) -> u32 {
        self.clock_hz
    }

    /// Enable or disable the optional discrete YM2612 9-bit DAC ladder crossover quantization.
    #[inline]
    pub fn set_ladder_effect(&mut self, enabled: bool) {
        self.ladder_effect = enabled;
    }

    /// Return whether YM2612 ladder quantization is currently enabled.
    #[inline]
    pub const fn ladder_effect(&self) -> bool {
        self.ladder_effect
    }

    /// Return master clocks per internal FM output sample.
    ///
    /// - `Ym2203`: `72` (`$2D`, `/6` prescaler), `36` (`$2E`, `/3`), or `24` (`$2F`, `/2`)
    /// - `Ym2608`: `144` (`7.9872 MHz / 144 = 55,466.67 Hz`)
    /// - `Ym2612`: `144` (`7.670454 MHz / 144 = 53,267.04 Hz`)
    #[inline]
    pub const fn clocks_per_sample(&self) -> u32 {
        match self.variant {
            OpnVariant::Ym2203 => match self.prescaler_mode {
                1 => 36,
                2 => 24,
                _ => 72,
            },
            OpnVariant::Ym2608 | OpnVariant::Ym2612 => 144,
        }
    }

    /// Return PSG input clock cycles elapsed per internal FM sample.
    ///
    /// In `PsgVariant::Ym2149`, tone frequency is `f_psg / (16 * TP)`.
    /// - `Ym2203` `$2D` (FM/6, SSG/4): `36` cycles/FM sample -> `f_clock / (32 * TP)`
    /// - `Ym2203` `$2E` (FM/3, SSG/2): `36` cycles/FM sample -> `f_clock / (16 * TP)`
    /// - `Ym2203` `$2F` (FM/2, SSG/1): `48` cycles/FM sample -> `f_clock / (8 * TP)`
    /// - `Ym2608`: `36` cycles/FM sample -> `f_clock / (64 * TP)` (identical pitch to YM2203 @ 4 MHz)
    #[inline]
    const fn psg_cycles_per_sample(&self) -> u32 {
        match self.variant {
            OpnVariant::Ym2203 => match self.prescaler_mode {
                1 => 36,
                2 => 48,
                _ => 36,
            },
            OpnVariant::Ym2608 => 36,
            OpnVariant::Ym2612 => 0,
        }
    }

    /// Return the internal native audio sample rate in Hz (for resampling via `DrcResampler`).
    #[inline]
    pub fn sample_rate_hz(&self) -> f64 {
        f64::from(self.clock_hz) / f64::from(self.clocks_per_sample())
    }

    /// Latch the active Port 0 register address.
    #[inline]
    pub fn write_addr_port0(&mut self, addr: u8) {
        self.addr_port0 = addr;
        self.last_addr_port = 0;
        if let Some(psg) = self.psg.as_mut() {
            if addr < 0x10 {
                psg.write_address(addr);
            }
        }
        // On YM2203, `$2D`/`$2E`/`$2F` prescaler select registers strobe on address selection too.
        if matches!(self.variant, OpnVariant::Ym2203) {
            match addr {
                0x2D => self.prescaler_mode = 0,
                0x2E => self.prescaler_mode = 1,
                0x2F => self.prescaler_mode = 2,
                _ => {}
            }
        }
    }

    /// Latch the active Port 1 register address (YM2608 & YM2612; ignored on YM2203).
    #[inline]
    pub fn write_addr_port1(&mut self, addr: u8) {
        if matches!(self.variant, OpnVariant::Ym2203) {
            return;
        }
        self.addr_port1 = addr;
        self.last_addr_port = 1;
    }

    /// Write data to the currently latched Port 0 register.
    pub fn write_data_port0(&mut self, val: u8, io: &mut impl PsgIoPorts) {
        let reg = self.addr_port0;
        match reg {
            0x00..=0x0F => {
                if let Some(psg) = self.psg.as_mut() {
                    psg.write_address(reg);
                    psg.write_data_with_io(val, io);
                }
            }
            0x10 => {
                if let Some(rhythm) = self.rhythm.as_mut() {
                    rhythm.write_key_control(val);
                }
            }
            0x11 => {
                if let Some(rhythm) = self.rhythm.as_mut() {
                    rhythm.write_total_level(val);
                }
            }
            0x18..=0x1D => {
                if let Some(rhythm) = self.rhythm.as_mut() {
                    rhythm.write_channel_reg(usize::from(reg - 0x18), val);
                }
            }
            0x22 => {
                if !matches!(self.variant, OpnVariant::Ym2203) {
                    self.fm.write_lfo(val);
                }
            }
            0x24 => {
                self.timer_a_latch = (self.timer_a_latch & 0x0003) | (u16::from(val) << 2);
            }
            0x25 => {
                self.timer_a_latch = (self.timer_a_latch & 0x03FC) | u16::from(val & 0x03);
            }
            0x26 => {
                self.timer_b_latch = val;
            }
            0x27 => {
                self.write_timer_control(val);
            }
            0x28 => {
                self.write_key_on_reg(val);
            }
            0x29 if matches!(self.variant, OpnVariant::Ym2608) => {
                self.sch_mode = (val & 0x80) != 0;
                self.irq_enable_29 = val & 0x1F;
            }
            0x2A if matches!(self.variant, OpnVariant::Ym2612) => {
                self.dac_data = val;
            }
            0x2B if matches!(self.variant, OpnVariant::Ym2612) => {
                self.dac_enable = (val & 0x80) != 0;
            }
            0x2D if matches!(self.variant, OpnVariant::Ym2203) => {
                self.prescaler_mode = 0;
            }
            0x2E if matches!(self.variant, OpnVariant::Ym2203) => {
                self.prescaler_mode = 1;
            }
            0x2F if matches!(self.variant, OpnVariant::Ym2203) => {
                self.prescaler_mode = 2;
            }
            0x30..=0xB6 => {
                let allow_pan_lfo = !matches!(self.variant, OpnVariant::Ym2203);
                self.fm.write_port_reg(0, reg, val, allow_pan_lfo);
            }
            _ => {}
        }
    }

    /// Write data to the currently latched Port 1 register (YM2608 & YM2612; ignored on YM2203).
    pub fn write_data_port1(&mut self, val: u8, _io: &mut impl PsgIoPorts) {
        if matches!(self.variant, OpnVariant::Ym2203) {
            return;
        }
        let reg = self.addr_port1;
        match reg {
            0x00..=0x0D if matches!(self.variant, OpnVariant::Ym2608) => {
                let mut raised = 0u8;
                if let Some(adpcm) = self.adpcm.as_mut() {
                    match reg {
                        0x00 => raised = adpcm.write_ctrl1(val),
                        0x01 => adpcm.write_ctrl2(val),
                        0x02 => adpcm.write_start_lo(val),
                        0x03 => adpcm.write_start_hi(val),
                        0x04 => adpcm.write_stop_lo(val),
                        0x05 => adpcm.write_stop_hi(val),
                        0x06 => adpcm.write_prescale_lo(val),
                        0x07 => adpcm.write_prescale_hi(val),
                        0x08 => raised = adpcm.write_data_reg(val),
                        0x09 => adpcm.write_delta_n_lo(val),
                        0x0A => adpcm.write_delta_n_hi(val),
                        0x0B => adpcm.write_level(val),
                        0x0C => adpcm.write_limit_lo(val),
                        0x0D => adpcm.write_limit_hi(val),
                        _ => {}
                    }
                }
                if raised != 0 {
                    self.raise_status_flags(raised);
                }
            }
            0x10 if matches!(self.variant, OpnVariant::Ym2608) => {
                if (val & 0x80) != 0 {
                    // IRQ_RESET clears all latched status flags without modifying mask bits.
                    self.status_flags = 0;
                } else {
                    self.flag_mask_10 = val & 0x1F;
                    self.status_flags &= !self.flag_mask_10;
                }
            }
            0x30..=0xB6 => {
                self.fm.write_port_reg(1, reg, val, true);
            }
            _ => {}
        }
    }

    /// Convenience helper to write Port 0 register `reg` with `val`.
    #[inline]
    pub fn write_reg_port0(&mut self, reg: u8, val: u8, io: &mut impl PsgIoPorts) {
        self.write_addr_port0(reg);
        self.write_data_port0(val, io);
    }

    /// Convenience helper to write Port 1 register `reg` with `val`.
    #[inline]
    pub fn write_reg_port1(&mut self, reg: u8, val: u8, io: &mut impl PsgIoPorts) {
        self.write_addr_port1(reg);
        self.write_data_port1(val, io);
    }

    fn write_timer_control(&mut self, val: u8) {
        self.fm.set_ch3_mode(val >> 6);

        // Bits 4 & 5: Reset Timer A / Timer B overflow status flags.
        if (val & 0x10) != 0 {
            self.status_flags &= !STATUS_TIMER_A;
        }
        if (val & 0x20) != 0 {
            self.status_flags &= !STATUS_TIMER_B;
        }

        // Bits 2 & 3: Enable Timer A / Timer B overflow status flag setting.
        self.timer_a_enable = (val & 0x04) != 0;
        self.timer_b_enable = (val & 0x08) != 0;

        // Bits 0 & 1: Load/Start Timer A / Timer B (0 -> 1 rising edge reloads counter).
        let new_load_a = (val & 0x01) != 0;
        if new_load_a && !self.timer_a_load {
            self.timer_a_counter = self.timer_a_latch;
        }
        self.timer_a_load = new_load_a;

        let new_load_b = (val & 0x02) != 0;
        if new_load_b && !self.timer_b_load {
            self.timer_b_counter = self.timer_b_latch;
            self.timer_b_prescaler = 0;
        }
        self.timer_b_load = new_load_b;
    }

    fn write_key_on_reg(&mut self, val: u8) {
        let ch_bits = val & 0x07;
        let ch = match ch_bits {
            0..=2 => usize::from(ch_bits),
            4..=6 => match self.variant {
                OpnVariant::Ym2203 => return,
                OpnVariant::Ym2608 if !self.sch_mode => return,
                OpnVariant::Ym2608 | OpnVariant::Ym2612 => usize::from(ch_bits - 1),
            },
            _ => return,
        };
        let op_mask = (val >> 4) & 0x0F;
        self.fm.write_key_on(ch, op_mask);
    }

    #[inline]
    fn raise_status_flags(&mut self, flags: u8) {
        let mask = match self.variant {
            OpnVariant::Ym2608 => !self.flag_mask_10 & 0x1F,
            OpnVariant::Ym2203 | OpnVariant::Ym2612 => STATUS_TIMER_A | STATUS_TIMER_B,
        };
        self.status_flags |= flags & mask;
    }

    /// Read primary status register (Port 0 read: Timer B bit 1, Timer A bit 0).
    #[inline]
    pub const fn read_status(&self) -> u8 {
        match self.variant {
            OpnVariant::Ym2608 => self.status_flags & !self.flag_mask_10 & 0x03,
            OpnVariant::Ym2203 | OpnVariant::Ym2612 => self.status_flags & 0x03,
        }
    }

    /// Read extended status register (Port 1 read on YM2608: `PCM_BSY, ZERO, BRDY, EOS, TB, TA`).
    ///
    /// On YM2203 and YM2612, mirrors [`OpnChip::read_status`].
    #[inline]
    pub fn read_status_ext(&self) -> u8 {
        match self.variant {
            OpnVariant::Ym2608 => {
                let flags = self.status_flags & !self.flag_mask_10 & 0x1F;
                let pcm_busy = match self.adpcm.as_ref() {
                    Some(a) if a.is_busy() => STATUS_PCM_BUSY,
                    _ => 0,
                };
                pcm_busy | flags
            }
            OpnVariant::Ym2203 | OpnVariant::Ym2612 => self.read_status(),
        }
    }

    /// Read Port 0 data register explicitly (SSG `$00..$0F`, YM2608 `$FF` device ID).
    pub fn read_data_port0(&mut self, io: &mut impl PsgIoPorts) -> u8 {
        match self.variant {
            OpnVariant::Ym2203 => {
                if self.addr_port0 < 0x10 {
                    if let Some(psg) = self.psg.as_mut() {
                        psg.write_address(self.addr_port0);
                        return psg.read_data_with_io(io);
                    }
                }
                0x00
            }
            OpnVariant::Ym2608 => {
                if self.addr_port0 < 0x10 {
                    if let Some(psg) = self.psg.as_mut() {
                        psg.write_address(self.addr_port0);
                        return psg.read_data_with_io(io);
                    }
                }
                if self.addr_port0 == 0xFF {
                    return YM2608_DEVICE_ID;
                }
                0x00
            }
            OpnVariant::Ym2612 => self.read_status(),
        }
    }

    /// Read Port 1 data register explicitly (YM2608 ADPCM-B `$08` DRAM read and `$0F` PCM read).
    pub fn read_data_port1(&mut self) -> u8 {
        match self.variant {
            OpnVariant::Ym2608 => match self.addr_port1 {
                0x08 => {
                    let mut byte = 0u8;
                    let mut raised = 0u8;
                    if let Some(adpcm) = self.adpcm.as_mut() {
                        let (b, f) = adpcm.read_data_reg();
                        byte = b;
                        raised = f;
                    }
                    if raised != 0 {
                        self.raise_status_flags(raised);
                    }
                    byte
                }
                0x0F => self.adpcm.as_ref().map_or(0, AdpcmB::pcm_data_byte),
                _ => 0x00,
            },
            OpnVariant::Ym2612 => self.read_status(),
            OpnVariant::Ym2203 => 0xFF,
        }
    }

    /// Read data from the most recently addressed port (`Port 0` or `Port 1`).
    ///
    /// - Port 0 `$00..=$0F`: reads SSG register (including external joypad ports `$0E`/`$0F` via `io`).
    /// - Port 0 `$FF` (YM2608): returns `0x01` (`YM2608_DEVICE_ID`).
    /// - Port 1 `$08` (YM2608): reads external ADPCM-B DRAM (with 2-byte hardware prefetch).
    /// - YM2612: returns [`OpnChip::read_status`].
    pub fn read_data(&mut self, io: &mut impl PsgIoPorts) -> u8 {
        if matches!(self.variant, OpnVariant::Ym2608) && self.last_addr_port == 1 {
            self.read_data_port1()
        } else {
            self.read_data_port0(io)
        }
    }

    /// Return `true` when the chip's composite IRQ output line is asserted.
    ///
    /// - `Ym2203` / `Ym2612`: asserted when Timer A or Timer B overflow flag is set.
    /// - `Ym2608`: asserted when any unmasked status flag (`!$10`) is also enabled in `$29` bits `4..0`.
    #[inline]
    pub const fn irq_pending(&self) -> bool {
        match self.variant {
            OpnVariant::Ym2608 => {
                let visible = self.status_flags & !self.flag_mask_10 & 0x1F;
                (visible & self.irq_enable_29) != 0
            }
            OpnVariant::Ym2203 | OpnVariant::Ym2612 => (self.status_flags & 0x03) != 0,
        }
    }

    /// Step Timer A (`1024 - TA` FM samples ≈ `18 µs * (1024 - TA)` @ 4/8 MHz) and
    /// Timer B (`16 * (256 - TB)` FM samples ≈ `288 µs * (256 - TB)` @ 4/8 MHz).
    #[inline]
    fn step_timers(&mut self) {
        if self.timer_a_load {
            self.timer_a_counter += 1;
            if self.timer_a_counter >= 1024 {
                self.timer_a_counter = self.timer_a_latch;
                if self.timer_a_enable {
                    self.raise_status_flags(STATUS_TIMER_A);
                }
                if self.fm.ch3_mode == 2 {
                    self.fm.trigger_csm_pulse();
                }
            }
        }

        if self.timer_b_load {
            self.timer_b_prescaler += 1;
            if self.timer_b_prescaler >= 16 {
                self.timer_b_prescaler = 0;
                let (next, overflow) = self.timer_b_counter.overflowing_add(1);
                if overflow {
                    self.timer_b_counter = self.timer_b_latch;
                    if self.timer_b_enable {
                        self.raise_status_flags(STATUS_TIMER_B);
                    }
                } else {
                    self.timer_b_counter = next;
                }
            }
        }
    }

    /// Advance the chip by one internal FM sample and return stereo `(left, right)` in `[-1.0, 1.0]`.
    ///
    /// Zero heap allocations and zero dynamic dispatch in the hot loop.
    pub fn step_sample(&mut self, _io: &mut impl PsgIoPorts) -> (f32, f32) {
        // 1. Timers A & B (and CSM Timer-A pulse if enabled)
        self.step_timers();

        // 2. 4-Operator FM synthesis
        let (active_ch, stereo_pan, ym2612_dac, fm_scale) = match self.variant {
            OpnVariant::Ym2203 => (3, false, None, 1.0f32 / 32_768.0),
            OpnVariant::Ym2608 => {
                let chs = if self.sch_mode { 6 } else { 3 };
                (chs, true, None, 1.0f32 / 40_960.0)
            }
            OpnVariant::Ym2612 => {
                let dac_14 = (i32::from(self.dac_data) - 128) << 6;
                (
                    6,
                    true,
                    Some((self.dac_enable, dac_14, self.ladder_effect)),
                    1.0f32 / 40_960.0,
                )
            }
        };

        let (fm_l, fm_r) = self.fm.step_sample(active_ch, stereo_pan, ym2612_dac);
        let mut left = (fm_l as f32) * fm_scale;
        let mut right = (fm_r as f32) * fm_scale;

        // 3. Integrated YM2149 SSG (YM2203 & YM2608, mono centered)
        let psg_cycles = self.psg_cycles_per_sample();
        if let Some(psg) = self.psg.as_mut() {
            psg.step_cycles(psg_cycles);
            let ssg = psg.sample_f32() * 0.45;
            left += ssg;
            right += ssg;
        }

        // 4. YM2608 6-channel procedural Rhythm Synth
        if let Some(rhythm) = self.rhythm.as_mut() {
            let (rl, rr) = rhythm.step_sample();
            left += (rl as f32) * (1.0 / 40_960.0);
            right += (rr as f32) * (1.0 / 40_960.0);
        }

        // 5. YM2608 256 KiB ADPCM-B Delta-T
        if let Some(adpcm) = self.adpcm.as_mut() {
            let ((al, ar), flags) = adpcm.clock_sample();
            if flags != 0 {
                self.raise_status_flags(flags);
            }
            left += f32::from(al) * (1.0 / 65_536.0);
            right += f32::from(ar) * (1.0 / 65_536.0);
        }

        // Preserve clean digital headroom on YM2608 when 6 FM + 3 SSG + 6 Rhythm + ADPCM play
        // simultaneously so post-resampler Sinc ringing stays strictly within [-1.0, 1.0].
        if matches!(self.variant, OpnVariant::Ym2608) {
            left *= 0.62;
            right *= 0.62;
        }

        (left.clamp(-1.0, 1.0), right.clamp(-1.0, 1.0))
    }

    /// Advance by `master_cycles` of the chip input clock, invoking `on_sample` for each generated sample.
    pub fn step_cycles<I: PsgIoPorts, F: FnMut(f32, f32)>(
        &mut self,
        master_cycles: u32,
        io: &mut I,
        mut on_sample: F,
    ) {
        let step = self.clocks_per_sample();
        let total = self.clock_accum.saturating_add(master_cycles);
        let samples = total / step;
        self.clock_accum = total % step;
        for _ in 0..samples {
            let (l, r) = self.step_sample(io);
            on_sample(l, r);
        }
    }

    /// Inspect the internal 4-operator FM engine.
    #[inline]
    pub const fn fm(&self) -> &FmEngine {
        &self.fm
    }

    /// Inspect the integrated PSG/SSG (present on YM2203 & YM2608).
    #[inline]
    pub const fn psg(&self) -> Option<&Psg> {
        self.psg.as_ref()
    }

    /// Inspect the 6-channel procedural Rhythm Synth (present on YM2608).
    #[inline]
    pub const fn rhythm(&self) -> Option<&RhythmSynth> {
        self.rhythm.as_ref()
    }

    /// Inspect the ADPCM-B engine (present on YM2608).
    #[inline]
    pub const fn adpcm(&self) -> Option<&AdpcmB> {
        self.adpcm.as_ref()
    }

    /// Read-only view of YM2608 256 KiB external ADPCM DRAM (`&[]` on YM2203/YM2612).
    #[inline]
    pub fn adpcm_ram(&self) -> &[u8] {
        self.adpcm.as_ref().map_or(&[], |a| &a.ram)
    }

    /// Mutable view of YM2608 256 KiB external ADPCM DRAM (`None` on YM2203/YM2612).
    #[inline]
    pub fn adpcm_ram_mut(&mut self) -> Option<&mut [u8]> {
        self.adpcm.as_mut().map(|a| a.ram.as_mut_slice())
    }

    /// Capture a guest-only deterministic SaveState snapshot.
    pub fn save_snapshot(&self) -> OpnSnapshot {
        OpnSnapshot {
            variant: self.variant,
            clock_hz: self.clock_hz,
            addr_port0: self.addr_port0,
            addr_port1: self.addr_port1,
            last_addr_port: self.last_addr_port,
            prescaler_mode: self.prescaler_mode,
            sch_mode: self.sch_mode,
            irq_enable_29: self.irq_enable_29,
            flag_mask_10: self.flag_mask_10,
            status_flags: self.status_flags,
            timer_a_latch: self.timer_a_latch,
            timer_a_counter: self.timer_a_counter,
            timer_a_load: self.timer_a_load,
            timer_a_enable: self.timer_a_enable,
            timer_b_latch: self.timer_b_latch,
            timer_b_counter: self.timer_b_counter,
            timer_b_prescaler: self.timer_b_prescaler,
            timer_b_load: self.timer_b_load,
            timer_b_enable: self.timer_b_enable,
            dac_data: self.dac_data,
            dac_enable: self.dac_enable,
            ladder_effect: self.ladder_effect,
            clock_accum: self.clock_accum,
            fm: self.fm.clone(),
            psg: self.psg.clone(),
            rhythm: self.rhythm.clone(),
            adpcm: self.adpcm.clone(),
        }
    }

    /// Restore complete chip state bit-exactly from a snapshot produced by [`OpnChip::save_snapshot`].
    pub fn load_snapshot(&mut self, snap: &OpnSnapshot) {
        self.variant = snap.variant;
        self.clock_hz = snap.clock_hz.max(1);
        self.addr_port0 = snap.addr_port0;
        self.addr_port1 = snap.addr_port1;
        self.last_addr_port = snap.last_addr_port & 1;
        self.prescaler_mode = snap.prescaler_mode.min(2);
        self.sch_mode = snap.sch_mode;
        self.irq_enable_29 = snap.irq_enable_29 & 0x1F;
        self.flag_mask_10 = snap.flag_mask_10 & 0x1F;
        self.status_flags = snap.status_flags & 0x1F;
        self.timer_a_latch = snap.timer_a_latch & 0x03FF;
        self.timer_a_counter = snap.timer_a_counter & 0x03FF;
        self.timer_a_load = snap.timer_a_load;
        self.timer_a_enable = snap.timer_a_enable;
        self.timer_b_latch = snap.timer_b_latch;
        self.timer_b_counter = snap.timer_b_counter;
        self.timer_b_prescaler = snap.timer_b_prescaler & 0x0F;
        self.timer_b_load = snap.timer_b_load;
        self.timer_b_enable = snap.timer_b_enable;
        self.dac_data = snap.dac_data;
        self.dac_enable = snap.dac_enable;
        self.ladder_effect = snap.ladder_effect;
        self.clock_accum = snap.clock_accum;
        self.fm = snap.fm.clone();
        self.psg = match snap.variant {
            OpnVariant::Ym2203 | OpnVariant::Ym2608 => Some(
                snap.psg
                    .clone()
                    .unwrap_or_else(|| Psg::new(PsgVariant::Ym2149)),
            ),
            OpnVariant::Ym2612 => None,
        };
        self.rhythm = match snap.variant {
            OpnVariant::Ym2608 => Some(snap.rhythm.clone().unwrap_or_default()),
            OpnVariant::Ym2203 | OpnVariant::Ym2612 => None,
        };
        self.adpcm = match snap.variant {
            OpnVariant::Ym2608 => {
                let mut a = snap.adpcm.clone().unwrap_or_default();
                a.normalize_ram();
                Some(a)
            }
            OpnVariant::Ym2203 | OpnVariant::Ym2612 => None,
        };
    }
}
