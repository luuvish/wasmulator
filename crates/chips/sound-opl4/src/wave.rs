// SPDX-License-Identifier: MIT
//! Clean-room Yamaha YMF278B (OPL4) 24-channel PCM Wavetable synthesizer engine.
//!
//! Strictly clean-room and zero-proprietary-ROM:
//! - Accepts an optional runtime-loaded immutable wavebank (`yrw801` 2 MiB format
//!   or CC0/MIT open replacement wavebank) excluded from SaveStates.
//! - Maintains writable PCM SRAM (default 512 KiB, up to 2 MiB in the 4 MiB address space)
//!   with `$02..=$06` memory read/write register access and custom `WTB` header tables.
//! - Parses 12-byte YMF278B wave headers (8-bit, 12-bit, 16-bit linear PCM; start/loop/end;
//!   LFO/VIB/AM; AR/D1R/DL/D2R/RR/RC envelope), octave + F-number pitch interpolation,
//!   Total Level direct/smoothed ramp, pseudo-reverb, damp, and 16-level stereo panning.
//! - When no wavebank is loaded, ROM waves emit safe silence (`0`) and raise a
//!   non-blocking host notice flag while OPL3 FM synthesis continues unaffected.

use alloc::vec;
use alloc::vec::Vec;

use crate::tables::{
    atten_to_gain_15, eg_rate_inc, ATTEN_SILENCE, WAVE_AM_DEPTH, WAVE_LFO_INC, WAVE_PAN_ATTEN,
    WAVE_VIB_DEPTH,
};

/// Default writable PCM SRAM size on MoonSound (512 KiB).
pub const DEFAULT_PCM_SRAM_SIZE: usize = 512 * 1024;

/// Maximum writable PCM SRAM size supported in the YMF278B 4 MiB external bus (2 MiB).
pub const MAX_PCM_SRAM_SIZE: usize = 2 * 1024 * 1024;

/// Maximum ROM wavebank window size (2 MiB: `0x000000..=0x1FFFFF`).
pub const WAVE_ROM_WINDOW: u32 = 0x20_0000;

/// YMF278B chip device ID returned in Wave register `$02` bits 7..5 (`0b001` = `0x20`).
pub const YMF278B_DEVICE_ID: u8 = 0x20;

/// Linear PCM sample encoding format specified in Wave Table Header byte 0 bits `7..6`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SampleFormat {
    /// 8-bit signed linear PCM (1 byte/sample).
    Pcm8,
    /// 12-bit signed linear PCM (2 samples packed across 3 bytes).
    Pcm12,
    /// 16-bit big-endian signed linear PCM (2 bytes/sample).
    Pcm16,
}

impl SampleFormat {
    #[inline]
    pub const fn from_bits(bits: u8) -> Self {
        match bits & 0x03 {
            1 => Self::Pcm12,
            2 => Self::Pcm16,
            _ => Self::Pcm8,
        }
    }

    #[inline]
    pub const fn to_bits(self) -> u8 {
        match self {
            Self::Pcm8 => 0,
            Self::Pcm12 => 1,
            Self::Pcm16 => 2,
        }
    }
}

/// Decoded 12-byte YMF278B Wave Table Header.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct WaveHeader {
    pub format: SampleFormat,
    /// 22-bit byte start address in the 4 MiB external wave address space.
    pub start_addr: u32,
    /// 16-bit loop point offset in samples relative to `start_addr`.
    pub loop_addr: u16,
    /// 16-bit inclusive last sample index relative to `start_addr` (inverted in raw header).
    pub end_addr: u16,
    /// 3-bit LFO frequency (`0..=7`).
    pub lfo_freq: u8,
    /// 3-bit Vibrato depth (`0..=7`).
    pub vib_depth: u8,
    /// 4-bit Attack Rate (`0..=15`).
    pub ar: u8,
    /// 4-bit Decay 1 Rate (`0..=15`).
    pub d1r: u8,
    /// 4-bit Decay Level (`0..=15`).
    pub dl: u8,
    /// 4-bit Decay 2 Rate (`0..=15`).
    pub d2r: u8,
    /// 4-bit Rate Correction (`0..=15`; `15` = disabled).
    pub rc: u8,
    /// 4-bit Release Rate (`0..=15`).
    pub rr: u8,
    /// 3-bit AM depth (`0..=7`).
    pub am_depth: u8,
}

impl Default for WaveHeader {
    fn default() -> Self {
        Self::empty()
    }
}

impl WaveHeader {
    pub const fn empty() -> Self {
        Self {
            format: SampleFormat::Pcm8,
            start_addr: 0,
            loop_addr: 0,
            end_addr: 0,
            lfo_freq: 0,
            vib_depth: 0,
            ar: 0,
            d1r: 0,
            dl: 0,
            d2r: 0,
            rc: 15,
            rr: 0,
            am_depth: 0,
        }
    }

    /// Parse a 12-byte hardware YMF278B wave header.
    pub const fn parse(b: &[u8; 12]) -> Self {
        let format = SampleFormat::from_bits(b[0] >> 6);
        let start_addr = (((b[0] & 0x3F) as u32) << 16) | ((b[1] as u32) << 8) | (b[2] as u32);
        let loop_addr = ((b[3] as u16) << 8) | (b[4] as u16);
        let raw_end = ((b[5] as u16) << 8) | (b[6] as u16);
        let end_addr = !raw_end;
        let lfo_freq = (b[7] >> 3) & 0x07;
        let vib_depth = b[7] & 0x07;
        let ar = (b[8] >> 4) & 0x0F;
        let d1r = b[8] & 0x0F;
        let dl = (b[9] >> 4) & 0x0F;
        let d2r = b[9] & 0x0F;
        let rc = (b[10] >> 4) & 0x0F;
        let rr = b[10] & 0x0F;
        let am_depth = b[11] & 0x07;
        Self {
            format,
            start_addr,
            loop_addr,
            end_addr,
            lfo_freq,
            vib_depth,
            ar,
            d1r,
            dl,
            d2r,
            rc,
            rr,
            am_depth,
        }
    }

    /// Encode this header back into the exact 12-byte YMF278B hardware layout.
    pub const fn encode(&self) -> [u8; 12] {
        let raw_end = !self.end_addr;
        [
            ((self.format.to_bits() & 0x03) << 6) | (((self.start_addr >> 16) as u8) & 0x3F),
            ((self.start_addr >> 8) & 0xFF) as u8,
            (self.start_addr & 0xFF) as u8,
            (self.loop_addr >> 8) as u8,
            (self.loop_addr & 0xFF) as u8,
            (raw_end >> 8) as u8,
            (raw_end & 0xFF) as u8,
            ((self.lfo_freq & 0x07) << 3) | (self.vib_depth & 0x07),
            ((self.ar & 0x0F) << 4) | (self.d1r & 0x0F),
            ((self.dl & 0x0F) << 4) | (self.d2r & 0x0F),
            ((self.rc & 0x0F) << 4) | (self.rr & 0x0F),
            self.am_depth & 0x07,
        ]
    }
}

/// Wave channel envelope generator state machine phase.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum WaveEgState {
    Off,
    Attack,
    Decay1,
    Decay2,
    Release,
    Damp,
}

/// State of one of the 24 YMF278B PCM Wavetable channels.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct WaveChannel {
    /// 9-bit wave number (`0..=511`).
    pub wave_num: u16,
    /// Decoded wave table header (from last `$08 + ch` load, with register overrides).
    pub header: WaveHeader,
    /// 10-bit F-Number (`0..=1023`).
    pub fnum: u16,
    /// Signed 4-bit Octave (`-8..=+7`).
    pub octave: i8,
    /// Pseudo-reverb enable (`$38 + ch` bit 3).
    pub pseudo_reverb: bool,
    /// Target 7-bit Total Level (`$50 + ch` bits 7..1, `0..=127`, `0.375 dB/step`).
    pub target_tl: u8,
    /// Current smoothed TL in 9-bit EG units (`0..=254`, `0.1875 dB/step`).
    pub current_tl: u16,
    /// Level Direct (`$50 + ch` bit 0: `true` = immediate TL jump).
    pub level_direct: bool,
    /// Key-on latch (`$68 + ch` bit 7).
    pub key_on: bool,
    /// Damp flag (`$68 + ch` bit 6).
    pub damp: bool,
    /// LFO reset flag (`$68 + ch` bit 5).
    pub lfo_reset: bool,
    /// Output channel bus select (`$68 + ch` bit 4: `false` = DO1, `true` = DO2).
    pub output_bus: bool,
    /// 4-bit stereo panning (`$68 + ch` bits 3..0, `0..=15`).
    pub pan: u8,

    /// 16.16 fixed-point sample position (`pos = phase >> 16`, `frac = phase & 0xFFFF`).
    pub phase: u32,
    /// 24-bit per-channel LFO phase accumulator.
    pub lfo_phase: u32,
    /// Current envelope phase.
    pub eg_state: WaveEgState,
    /// Current 9-bit envelope attenuation (`0` = max, `511` = silence).
    pub eg_level: u16,
    /// True if the currently loaded header/sample targets Wave ROM while no wavebank is loaded.
    pub missing_rom_source: bool,
    /// Last computed stereo output `(left, right)` for this channel.
    pub last_stereo: (i16, i16),
}

impl Default for WaveChannel {
    fn default() -> Self {
        Self::new()
    }
}

impl WaveChannel {
    pub const fn new() -> Self {
        Self {
            wave_num: 0,
            header: WaveHeader::empty(),
            fnum: 0,
            octave: 0,
            pseudo_reverb: false,
            target_tl: 127,
            current_tl: 254,
            level_direct: false,
            key_on: false,
            damp: false,
            lfo_reset: false,
            output_bus: false,
            pan: 0,
            phase: 0,
            lfo_phase: 0,
            eg_state: WaveEgState::Off,
            eg_level: ATTEN_SILENCE,
            missing_rom_source: false,
            last_stereo: (0, 0),
        }
    }

    #[inline]
    fn rate_correction(&self) -> u8 {
        if self.header.rc >= 15 {
            return 0;
        }
        let oct = i32::from(self.octave);
        let rc = i32::from(self.header.rc);
        let f_msb = i32::from((self.fnum >> 9) & 1);
        let raw = (oct + rc) * 2 + f_msb;
        raw.clamp(0, 15) as u8
    }

    fn step_eg(&mut self, eg_timer: u32) {
        // Smooth TL ramp when level_direct == false.
        let target_tl_9 = u16::from(self.target_tl) << 1;
        if self.level_direct {
            self.current_tl = target_tl_9;
        } else if self.current_tl < target_tl_9 {
            self.current_tl = self.current_tl.saturating_add(1).min(target_tl_9);
        } else if self.current_tl > target_tl_9 {
            self.current_tl = self.current_tl.saturating_sub(1).max(target_tl_9);
        }

        let rc = self.rate_correction();
        let eff = |base: u8| -> u8 {
            if base == 0 {
                0
            } else {
                (base * 4 + rc).min(63)
            }
        };

        match self.eg_state {
            WaveEgState::Off => {
                self.eg_level = ATTEN_SILENCE;
            }
            WaveEgState::Attack => {
                let r = eff(self.header.ar);
                if r >= 60 {
                    self.eg_level = 0;
                    self.eg_state = WaveEgState::Decay1;
                } else {
                    let inc = eg_rate_inc(r, eg_timer);
                    if inc > 0 {
                        let delta = ((u32::from(self.eg_level) * u32::from(inc)) >> 3) + 1;
                        self.eg_level = self.eg_level.saturating_sub(delta as u16);
                        if self.eg_level == 0 {
                            self.eg_state = WaveEgState::Decay1;
                        }
                    }
                }
            }
            WaveEgState::Decay1 => {
                let dl_target = if self.header.dl == 15 {
                    ATTEN_SILENCE
                } else {
                    u16::from(self.header.dl) << 4
                };
                if self.eg_level >= dl_target {
                    self.eg_state = WaveEgState::Decay2;
                } else {
                    let inc = eg_rate_inc(eff(self.header.d1r), eg_timer);
                    self.eg_level = self.eg_level.saturating_add(inc).min(ATTEN_SILENCE);
                    if self.eg_level >= dl_target {
                        self.eg_state = WaveEgState::Decay2;
                    }
                }
            }
            WaveEgState::Decay2 => {
                let inc = eg_rate_inc(eff(self.header.d2r), eg_timer);
                self.eg_level = self.eg_level.saturating_add(inc).min(ATTEN_SILENCE);
                if self.eg_level >= ATTEN_SILENCE {
                    self.eg_state = WaveEgState::Off;
                }
            }
            WaveEgState::Release => {
                let rate = if self.pseudo_reverb && self.eg_level >= 96 {
                    // Pseudo-reverb slows release rate below -18 dB to rate 5.
                    self.header.rr.min(5)
                } else {
                    self.header.rr
                };
                let inc = eg_rate_inc(eff(rate), eg_timer);
                self.eg_level = self.eg_level.saturating_add(inc).min(ATTEN_SILENCE);
                if self.eg_level >= ATTEN_SILENCE {
                    self.eg_state = WaveEgState::Off;
                }
            }
            WaveEgState::Damp => {
                // Fast damp rate (~1.3 ms to silence).
                let inc = eg_rate_inc(60, eg_timer);
                self.eg_level = self.eg_level.saturating_add(inc).min(ATTEN_SILENCE);
                if self.eg_level >= ATTEN_SILENCE {
                    self.eg_state = WaveEgState::Off;
                }
            }
        }
    }

    #[inline]
    fn phase_step_16_16(&self, vib_delta: i32) -> u32 {
        let base_mantissa = (1024i32 + i32::from(self.fnum & 0x3FF) + vib_delta).clamp(1, 4095);
        let base_16_16 = (base_mantissa as u32) << 6;
        if self.octave >= 0 {
            base_16_16 << (self.octave as u32)
        } else {
            base_16_16 >> ((-self.octave) as u32)
        }
    }
}

/// Complete YMF278B 24-channel PCM Wavetable state (excluding immutable ROM bytes in serde).
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Opl4Wave {
    /// 24 PCM wavetable channels.
    pub channels: [WaveChannel; 24],
    /// Wave Table Header base (`$02` bits 4..2, `0..=7`).
    pub wave_table_base: u8,
    /// Memory type (`$02` bit 1: `false` = 2 MiB ROM + SRAM, `true` = 1 MiB ROM + SRAM).
    pub mem_type: bool,
    /// CPU memory access enable (`$02` bit 0).
    pub mem_access: bool,
    /// 22-bit auto-incrementing CPU memory read/write address (`$03..=$05`).
    pub mem_addr: u32,
    /// Global FM stereo mix register (`$F8`: bits 5..3 = R, bits 2..0 = L).
    pub fm_mix: u8,
    /// Global PCM stereo mix register (`$F9`: bits 5..3 = R, bits 2..0 = L).
    pub pcm_mix: u8,
    /// Global Wave EG timer.
    pub eg_timer: u32,
    /// Non-blocking host notice flag: set when guest attempts ROM PCM playback with no wavebank.
    pub missing_wavebank_notice: bool,
    /// Last mixed PCM stereo output (before `$F9` global mix attenuation).
    pub last_stereo: (i16, i16),
    /// Writable PCM SRAM (default 512 KiB, up to 2 MiB; serialized in SaveStates).
    pub sram: Vec<u8>,
}

impl Default for Opl4Wave {
    fn default() -> Self {
        Self::new(DEFAULT_PCM_SRAM_SIZE)
    }
}

impl Opl4Wave {
    pub fn new(sram_size: usize) -> Self {
        let clamped = sram_size.clamp(4096, MAX_PCM_SRAM_SIZE);
        let size = clamped.next_power_of_two().min(MAX_PCM_SRAM_SIZE);
        Self {
            channels: [WaveChannel::new(); 24],
            wave_table_base: 0,
            mem_type: false,
            mem_access: false,
            mem_addr: 0,
            fm_mix: 0,
            pcm_mix: 0,
            eg_timer: 0,
            missing_wavebank_notice: false,
            last_stereo: (0, 0),
            sram: vec![0u8; size],
        }
    }

    #[inline]
    pub const fn rom_boundary(&self) -> u32 {
        if self.mem_type {
            0x10_0000 // 1 MiB ROM + 3 MiB SRAM space
        } else {
            WAVE_ROM_WINDOW // 2 MiB ROM + 2 MiB SRAM space
        }
    }

    #[inline]
    pub fn is_rom_address(&self, addr: u32) -> bool {
        (addr & 0x3F_FFFF) < self.rom_boundary()
    }

    /// Read one byte from the 4 MiB external wave memory bus (ROM or writable SRAM).
    #[inline]
    pub fn read_memory(&self, addr: u32, wavebank_rom: &[u8]) -> u8 {
        let a = addr & 0x3F_FFFF;
        let boundary = self.rom_boundary();
        if a < boundary {
            let idx = a as usize;
            if idx < wavebank_rom.len() {
                wavebank_rom[idx]
            } else {
                0
            }
        } else if !self.sram.is_empty() {
            let sram_off = (a - boundary) as usize;
            let mask = self.sram.len() - 1;
            self.sram[sram_off & mask]
        } else {
            0
        }
    }

    /// Write one byte to the 4 MiB external wave memory bus (writes to ROM space are ignored).
    #[inline]
    pub fn write_memory(&mut self, addr: u32, val: u8) {
        let a = addr & 0x3F_FFFF;
        let boundary = self.rom_boundary();
        if a >= boundary && !self.sram.is_empty() {
            let sram_off = (a - boundary) as usize;
            let mask = self.sram.len() - 1;
            self.sram[sram_off & mask] = val;
        }
    }

    /// Compute the 22-bit header address for `wave_num` (`0..=511`).
    #[inline]
    pub const fn header_address(&self, wave_num: u16) -> u32 {
        let wn = (wave_num & 0x1FF) as u32;
        if wn < 384 || self.wave_table_base == 0 {
            wn * 12
        } else {
            ((self.wave_table_base as u32) << 19) + (wn - 384) * 12
        }
    }

    /// Write a Wave register (`$00..=$FF`).
    pub fn write_register(&mut self, reg: u8, val: u8, wavebank_rom: &[u8]) {
        match reg {
            0x02 => {
                self.wave_table_base = (val >> 2) & 0x07;
                self.mem_type = (val & 0x02) != 0;
                self.mem_access = (val & 0x01) != 0;
            }
            0x03 => {
                self.mem_addr = (self.mem_addr & 0x00_FFFF) | (u32::from(val & 0x3F) << 16);
            }
            0x04 => {
                self.mem_addr = (self.mem_addr & 0x3F_00FF) | (u32::from(val) << 8);
            }
            0x05 => {
                self.mem_addr = (self.mem_addr & 0x3F_FF00) | u32::from(val);
            }
            0x06 => {
                if self.mem_access {
                    let addr = self.mem_addr;
                    self.write_memory(addr, val);
                    self.mem_addr = (self.mem_addr + 1) & 0x3F_FFFF;
                }
            }
            0x08..=0x1F => {
                let ch = usize::from(reg - 0x08);
                let wave_num = (self.channels[ch].wave_num & 0x100) | u16::from(val);
                self.channels[ch].wave_num = wave_num;
                self.load_channel_header(ch, wavebank_rom);
            }
            0x20..=0x37 => {
                let ch = usize::from(reg - 0x20);
                let c = &mut self.channels[ch];
                c.wave_num = (c.wave_num & 0x0FF) | (u16::from(val & 0x01) << 8);
                c.fnum = (c.fnum & 0x380) | u16::from((val >> 1) & 0x7F);
            }
            0x38..=0x4F => {
                let ch = usize::from(reg - 0x38);
                let c = &mut self.channels[ch];
                let raw_oct = (val >> 4) & 0x0F;
                c.octave = if (raw_oct & 0x08) != 0 {
                    (raw_oct as i8) - 16
                } else {
                    raw_oct as i8
                };
                c.pseudo_reverb = (val & 0x08) != 0;
                c.fnum = (c.fnum & 0x07F) | (u16::from(val & 0x07) << 7);
            }
            0x50..=0x67 => {
                let ch = usize::from(reg - 0x50);
                let c = &mut self.channels[ch];
                c.target_tl = (val >> 1) & 0x7F;
                c.level_direct = (val & 0x01) != 0;
                if c.level_direct {
                    c.current_tl = u16::from(c.target_tl) << 1;
                }
            }
            0x68..=0x7F => {
                let ch = usize::from(reg - 0x68);
                let new_key = (val & 0x80) != 0;
                let new_damp = (val & 0x40) != 0;
                let c = &mut self.channels[ch];
                let prev_key = c.key_on;

                c.damp = new_damp;
                c.lfo_reset = (val & 0x20) != 0;
                c.output_bus = (val & 0x10) != 0;
                c.pan = val & 0x0F;
                if c.lfo_reset {
                    c.lfo_phase = 0;
                }

                if new_damp {
                    c.eg_state = WaveEgState::Damp;
                } else if new_key && !prev_key {
                    c.phase = 0;
                    c.eg_level = ATTEN_SILENCE;
                    c.eg_state = WaveEgState::Attack;
                    if c.missing_rom_source && wavebank_rom.is_empty() {
                        self.missing_wavebank_notice = true;
                    }
                } else if !new_key && prev_key && c.eg_state != WaveEgState::Off {
                    c.eg_state = WaveEgState::Release;
                }
                c.key_on = new_key;
            }
            0x80..=0x97 => {
                let ch = usize::from(reg - 0x80);
                self.channels[ch].header.lfo_freq = (val >> 3) & 0x07;
                self.channels[ch].header.vib_depth = val & 0x07;
            }
            0x98..=0xAF => {
                let ch = usize::from(reg - 0x98);
                self.channels[ch].header.ar = (val >> 4) & 0x0F;
                self.channels[ch].header.d1r = val & 0x0F;
            }
            0xB0..=0xC7 => {
                let ch = usize::from(reg - 0xB0);
                self.channels[ch].header.dl = (val >> 4) & 0x0F;
                self.channels[ch].header.d2r = val & 0x0F;
            }
            0xC8..=0xDF => {
                let ch = usize::from(reg - 0xC8);
                self.channels[ch].header.rc = (val >> 4) & 0x0F;
                self.channels[ch].header.rr = val & 0x0F;
            }
            0xE0..=0xF7 => {
                let ch = usize::from(reg - 0xE0);
                self.channels[ch].header.am_depth = val & 0x07;
            }
            0xF8 => {
                self.fm_mix = val & 0x3F;
            }
            0xF9 => {
                self.pcm_mix = val & 0x3F;
            }
            _ => {}
        }
    }

    /// Read a Wave register (`$00..=$FF`).
    pub fn read_register(&mut self, reg: u8, wavebank_rom: &[u8]) -> u8 {
        match reg {
            0x02 => {
                YMF278B_DEVICE_ID
                    | ((self.wave_table_base & 0x07) << 2)
                    | if self.mem_type { 0x02 } else { 0 }
                    | if self.mem_access { 0x01 } else { 0 }
            }
            0x03 => ((self.mem_addr >> 16) & 0x3F) as u8,
            0x04 => ((self.mem_addr >> 8) & 0xFF) as u8,
            0x05 => (self.mem_addr & 0xFF) as u8,
            0x06 => {
                if self.mem_access {
                    let byte = self.read_memory(self.mem_addr, wavebank_rom);
                    self.mem_addr = (self.mem_addr + 1) & 0x3F_FFFF;
                    byte
                } else {
                    0xFF
                }
            }
            0x08..=0x1F => (self.channels[usize::from(reg - 0x08)].wave_num & 0xFF) as u8,
            0x20..=0x37 => {
                let c = &self.channels[usize::from(reg - 0x20)];
                (((c.fnum & 0x7F) as u8) << 1) | ((c.wave_num >> 8) as u8 & 1)
            }
            0x38..=0x4F => {
                let c = &self.channels[usize::from(reg - 0x38)];
                let oct_bits = (c.octave as u8) & 0x0F;
                (oct_bits << 4)
                    | if c.pseudo_reverb { 0x08 } else { 0 }
                    | (((c.fnum >> 7) as u8) & 0x07)
            }
            0x50..=0x67 => {
                let c = &self.channels[usize::from(reg - 0x50)];
                ((c.target_tl & 0x7F) << 1) | if c.level_direct { 1 } else { 0 }
            }
            0x68..=0x7F => {
                let c = &self.channels[usize::from(reg - 0x68)];
                (if c.key_on { 0x80 } else { 0 })
                    | (if c.damp { 0x40 } else { 0 })
                    | (if c.lfo_reset { 0x20 } else { 0 })
                    | (if c.output_bus { 0x10 } else { 0 })
                    | (c.pan & 0x0F)
            }
            0x80..=0x97 => {
                let h = &self.channels[usize::from(reg - 0x80)].header;
                ((h.lfo_freq & 0x07) << 3) | (h.vib_depth & 0x07)
            }
            0x98..=0xAF => {
                let h = &self.channels[usize::from(reg - 0x98)].header;
                ((h.ar & 0x0F) << 4) | (h.d1r & 0x0F)
            }
            0xB0..=0xC7 => {
                let h = &self.channels[usize::from(reg - 0xB0)].header;
                ((h.dl & 0x0F) << 4) | (h.d2r & 0x0F)
            }
            0xC8..=0xDF => {
                let h = &self.channels[usize::from(reg - 0xC8)].header;
                ((h.rc & 0x0F) << 4) | (h.rr & 0x0F)
            }
            0xE0..=0xF7 => self.channels[usize::from(reg - 0xE0)].header.am_depth & 0x07,
            0xF8 => self.fm_mix,
            0xF9 => self.pcm_mix,
            _ => 0xFF,
        }
    }

    fn load_channel_header(&mut self, ch: usize, wavebank_rom: &[u8]) {
        let wave_num = self.channels[ch].wave_num;
        let hdr_addr = self.header_address(wave_num);
        let hdr_in_rom = self.is_rom_address(hdr_addr);

        if hdr_in_rom && wavebank_rom.is_empty() {
            self.channels[ch].header = WaveHeader::empty();
            self.channels[ch].missing_rom_source = true;
            return;
        }

        let mut raw = [0u8; 12];
        for (i, slot) in raw.iter_mut().enumerate() {
            *slot = self.read_memory(hdr_addr + (i as u32), wavebank_rom);
        }
        let header = WaveHeader::parse(&raw);
        let sample_in_rom = self.is_rom_address(header.start_addr);
        self.channels[ch].missing_rom_source = sample_in_rom && wavebank_rom.is_empty();
        self.channels[ch].header = header;
    }

    #[inline]
    fn fetch_pcm_sample(&self, header: &WaveHeader, sample_idx: u32, wavebank_rom: &[u8]) -> i32 {
        match header.format {
            SampleFormat::Pcm8 => {
                let byte = self.read_memory(header.start_addr + sample_idx, wavebank_rom);
                i32::from(byte as i8) << 8
            }
            SampleFormat::Pcm12 => {
                let pair_base = header.start_addr + (sample_idx >> 1) * 3;
                let mid = self.read_memory(pair_base + 1, wavebank_rom);
                let (hi, lo_nib) = if (sample_idx & 1) == 0 {
                    (self.read_memory(pair_base, wavebank_rom), (mid >> 4) & 0x0F)
                } else {
                    (self.read_memory(pair_base + 2, wavebank_rom), mid & 0x0F)
                };
                let packed16 = ((u16::from(hi)) << 8) | (u16::from(lo_nib) << 4);
                i32::from(packed16 as i16)
            }
            SampleFormat::Pcm16 => {
                let addr = header.start_addr + sample_idx * 2;
                let hi = self.read_memory(addr, wavebank_rom);
                let lo = self.read_memory(addr + 1, wavebank_rom);
                i32::from(i16::from_be_bytes([hi, lo]))
            }
        }
    }

    /// Advance all 24 PCM wavetable channels by one 44,100 Hz sample and return stereo `(L, R)`.
    ///
    /// Zero heap allocations; pure integer fixed-point synthesis.
    pub fn clock_sample(&mut self, opl4_enabled: bool, wavebank_rom: &[u8]) -> (i16, i16) {
        self.eg_timer = self.eg_timer.wrapping_add(1);
        if !opl4_enabled {
            self.last_stereo = (0, 0);
            return (0, 0);
        }

        let rom_boundary = self.rom_boundary();
        let rom_missing = wavebank_rom.is_empty();
        let eg_timer = self.eg_timer;
        let mut mix_l: i32 = 0;
        let mut mix_r: i32 = 0;

        for ch_idx in 0..24 {
            if self.channels[ch_idx].eg_state == WaveEgState::Off {
                self.channels[ch_idx].last_stereo = (0, 0);
                continue;
            }

            // Step per-channel envelope and LFO.
            self.channels[ch_idx].step_eg(eg_timer);
            if self.channels[ch_idx].eg_state == WaveEgState::Off {
                self.channels[ch_idx].last_stereo = (0, 0);
                continue;
            }

            let c = &mut self.channels[ch_idx];
            if !c.lfo_reset {
                let inc = WAVE_LFO_INC[usize::from(c.header.lfo_freq & 0x07)];
                c.lfo_phase = c.lfo_phase.wrapping_add(inc) & 0xFF_FFFF;
            }

            // Triangle LFO shape from top 8 bits of 24-bit lfo_phase:
            // unipolar 0..=127 for AM, bipolar -64..=+63 for VIB.
            let lfo_top = (c.lfo_phase >> 16) as u16;
            let tri_uni = if lfo_top < 128 {
                lfo_top
            } else {
                255 - lfo_top
            };
            let tri_bi = i32::from(tri_uni) - 64;

            let am_peak = WAVE_AM_DEPTH[usize::from(c.header.am_depth & 0x07)];
            let am_atten = (u32::from(am_peak) * u32::from(tri_uni)) >> 7;

            let vib_scale = WAVE_VIB_DEPTH[usize::from(c.header.vib_depth & 0x07)];
            let vib_delta = (tri_bi * vib_scale) >> 6;

            let header = c.header;
            let phase = c.phase;
            let step = c.phase_step_16_16(vib_delta);
            let eg_level = c.eg_level;
            let current_tl = c.current_tl;
            let pan = c.pan;
            let uses_rom = (header.start_addr & 0x3F_FFFF) < rom_boundary;
            let missing_rom = c.missing_rom_source || (uses_rom && rom_missing);

            // Advance 16.16 phase with exact O(1) loop wrap.
            let end_u32 = u32::from(header.end_addr);
            let loop_u32 = u32::from(header.loop_addr);
            let mut next_phase = phase.wrapping_add(step);
            let next_pos = next_phase >> 16;
            if next_pos > end_u32 {
                if end_u32 >= loop_u32 {
                    let loop_len = end_u32 - loop_u32 + 1;
                    let excess = next_pos - loop_u32;
                    let wrapped = loop_u32 + (excess % loop_len);
                    next_phase = (wrapped << 16) | (next_phase & 0xFFFF);
                } else {
                    next_phase = end_u32 << 16;
                }
            }
            c.phase = next_phase;

            // Safe silence mode when ROM wavebank is not loaded.
            if missing_rom && rom_missing {
                self.missing_wavebank_notice = true;
                self.channels[ch_idx].last_stereo = (0, 0);
                continue;
            }

            // Fetch and linearly interpolate PCM sample pair.
            let pos = (phase >> 16).min(end_u32);
            let pos_next = if pos >= end_u32 {
                if end_u32 >= loop_u32 {
                    loop_u32
                } else {
                    end_u32
                }
            } else {
                pos + 1
            };
            let frac = (phase & 0xFFFF) as i32;
            let s0 = self.fetch_pcm_sample(&header, pos, wavebank_rom);
            let s1 = self.fetch_pcm_sample(&header, pos_next, wavebank_rom);
            let interp = s0 + (((s1 - s0) * frac) >> 16);

            // Combine EG + smoothed TL + AM + 16-level stereo panpot attenuation.
            let base_atten = (u32::from(eg_level) + u32::from(current_tl) + am_atten)
                .min(u32::from(ATTEN_SILENCE)) as u16;
            let (pan_l, pan_r) = WAVE_PAN_ATTEN[usize::from(pan & 0x0F)];
            let atten_l = base_atten.saturating_add(pan_l).min(ATTEN_SILENCE);
            let atten_r = base_atten.saturating_add(pan_r).min(ATTEN_SILENCE);

            // Scale per-channel contribution (>> 2 gives clean polyphonic headroom across 24 channels).
            let ch_l = ((interp * atten_to_gain_15(atten_l)) >> 17) as i16;
            let ch_r = ((interp * atten_to_gain_15(atten_r)) >> 17) as i16;
            self.channels[ch_idx].last_stereo = (ch_l, ch_r);
            mix_l += i32::from(ch_l);
            mix_r += i32::from(ch_r);
        }

        let stereo = (
            mix_l.clamp(-32_768, 32_767) as i16,
            mix_r.clamp(-32_768, 32_767) as i16,
        );
        self.last_stereo = stereo;
        stereo
    }
}
