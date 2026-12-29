// SPDX-License-Identifier: MIT
//! Clean-room PSP `sceSasCore` 32-voice software audio synthesizer.
//!
//! Synthesizes up to 32 voices at 44.1 kHz into configurable sample grains (e.g., 256 or 512
//! stereo frames per call), supporting:
//! - VAG 4-bit ADPCM (inline buffer or zero-copy guest-RAM callback),
//! - 16-bit signed PCM (inline buffer or guest-RAM callback),
//! - programmable LFSR noise generator,
//! - per-voice pitch (`0x1000` = 1.0x) with linear interpolation,
//! - hardware-style ADSR envelopes (`0..=0x4000_0000` height, linear/bent/exponential curves),
//! - stereo dry/wet bus volumes (`-0x1000..=0x1000`),
//! - clean-room multi-tap comb/allpass stereo reverb tank (`SasRevType`), and
//! - deterministic `serde` SaveState serialization with zero hot-loop heap allocations.

use alloc::vec;
use alloc::vec::Vec;

use crate::vag::{VagBlockFlags, VagDecoder, VAG_BLOCK_BYTES, VAG_BLOCK_SAMPLES};

/// Maximum number of concurrent voices supported by `SasCore`.
pub const SAS_MAX_VOICES: usize = 32;

/// Native output sample rate of `sceSasCore` in Hz.
pub const SAS_SAMPLE_RATE_HZ: u32 = 44_100;

/// Default synthesis grain size in stereo frames.
pub const SAS_DEFAULT_GRAIN_SIZE: usize = 256;

/// Minimum supported grain size in stereo frames.
pub const SAS_MIN_GRAIN_SIZE: usize = 32;

/// Maximum supported grain size in stereo frames.
pub const SAS_MAX_GRAIN_SIZE: usize = 4096;

/// Unity playback pitch (`1.0x` = 44,100 Hz).
pub const SAS_PITCH_BASE: u32 = 0x1000;

/// Maximum playback pitch (`4.0x`).
pub const SAS_PITCH_MAX: u32 = 0x4000;

/// Unity dry/wet voice and reverb volume (`1.0x`).
pub const SAS_VOLUME_MAX: i32 = 0x1000;

/// Maximum ADSR envelope height (`0x4000_0000`).
pub const SAS_ENVELOPE_HEIGHT_MAX: i32 = 0x4000_0000;

/// Output buffer layout mode for `SasCore`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SasOutputMode {
    /// Interleaved stereo `(L0, R0, L1, R1, ...)` (`grain_size * 2` samples).
    #[default]
    Stereo = 0,
    /// Mono mix (`grain_size` samples, averaged `(L + R) / 2`).
    Mono = 1,
}

/// Hardware-style wet reverb/effect preset (`PSP_SAS_EFFECT_TYPE_*`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SasRevType {
    #[default]
    Off,
    Room,
    StudioA,
    StudioB,
    StudioC,
    Hall,
    Space,
    Echo,
    Delay,
    Pipe,
}

impl SasRevType {
    /// Convert a PSP `sceSasRevType` numeric ID (`-1..=8`) to [`SasRevType`].
    #[inline]
    pub const fn from_psp_id(id: i32) -> Option<Self> {
        match id {
            -1 => Some(Self::Off),
            0 => Some(Self::Room),
            1 => Some(Self::StudioA),
            2 => Some(Self::StudioB),
            3 => Some(Self::StudioC),
            4 => Some(Self::Hall),
            5 => Some(Self::Space),
            6 => Some(Self::Echo),
            7 => Some(Self::Delay),
            8 => Some(Self::Pipe),
            _ => None,
        }
    }

    /// Convert to the corresponding PSP `sceSasRevType` numeric ID (`-1..=8`).
    #[inline]
    pub const fn to_psp_id(self) -> i32 {
        match self {
            Self::Off => -1,
            Self::Room => 0,
            Self::StudioA => 1,
            Self::StudioB => 2,
            Self::StudioC => 3,
            Self::Hall => 4,
            Self::Space => 5,
            Self::Echo => 6,
            Self::Delay => 7,
            Self::Pipe => 8,
        }
    }
}

/// Envelope curve mode for each ADSR segment.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SasAdsrCurve {
    #[default]
    LinearIncrease = 0,
    LinearDecrease = 1,
    LinearBent = 2,
    ExpDecrease = 3,
    ExpIncrease = 4,
    Direct = 5,
}

impl SasAdsrCurve {
    /// Map a PSP `PSP_SAS_ADSR_CURVE_MODE_*` integer to [`SasAdsrCurve`].
    #[inline]
    pub const fn from_psp_mode(mode: u32) -> Self {
        match mode {
            0 => Self::LinearIncrease,
            1 => Self::LinearDecrease,
            2 => Self::LinearBent,
            3 => Self::ExpDecrease,
            4 => Self::ExpIncrease,
            _ => Self::Direct,
        }
    }
}

/// Current stage of a voice's ADSR envelope generator.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SasAdsrStage {
    #[default]
    Off,
    Attack,
    Decay,
    Sustain,
    Release,
}

/// Per-voice hardware-style ADSR envelope state.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SasAdsr {
    pub stage: SasAdsrStage,
    pub height: i32,
    pub attack_rate: i32,
    pub decay_rate: i32,
    pub sustain_rate: i32,
    pub release_rate: i32,
    pub sustain_level: i32,
    pub attack_curve: SasAdsrCurve,
    pub decay_curve: SasAdsrCurve,
    pub sustain_curve: SasAdsrCurve,
    pub release_curve: SasAdsrCurve,
}

impl Default for SasAdsr {
    fn default() -> Self {
        Self {
            stage: SasAdsrStage::Off,
            height: 0,
            attack_rate: SAS_ENVELOPE_HEIGHT_MAX,
            decay_rate: 0,
            sustain_rate: 0,
            release_rate: SAS_ENVELOPE_HEIGHT_MAX,
            sustain_level: SAS_ENVELOPE_HEIGHT_MAX,
            attack_curve: SasAdsrCurve::LinearIncrease,
            decay_curve: SasAdsrCurve::ExpDecrease,
            sustain_curve: SasAdsrCurve::LinearDecrease,
            release_curve: SasAdsrCurve::ExpDecrease,
        }
    }
}

impl SasAdsr {
    /// Start the attack phase on key-on.
    #[inline]
    pub fn key_on(&mut self) {
        self.height = 0;
        self.stage = SasAdsrStage::Attack;
    }

    /// Transition into the release phase on key-off.
    #[inline]
    pub fn key_off(&mut self) {
        if self.stage != SasAdsrStage::Off {
            self.stage = SasAdsrStage::Release;
        }
    }

    /// Decode PSP/SPU packed 16-bit `adsr1` + `adsr2` simple ADSR registers into rates and curves.
    pub fn set_simple_adsr(&mut self, adsr1: u16, adsr2: u16) {
        let attack_exp = (adsr1 & 0x8000) != 0;
        let attack_raw = ((adsr1 >> 8) & 0x7F) as u32;
        let decay_raw = ((adsr1 >> 4) & 0x0F) as u32;
        let sl_raw = (adsr1 & 0x0F) as i32;

        let sustain_exp = (adsr2 & 0x8000) != 0;
        let sustain_dec = (adsr2 & 0x4000) != 0;
        let sustain_raw = ((adsr2 >> 6) & 0x7F) as u32;
        let release_exp = (adsr2 & 0x0020) != 0;
        let release_raw = (adsr2 & 0x1F) as u32;

        self.attack_curve = if attack_exp {
            SasAdsrCurve::LinearBent
        } else {
            SasAdsrCurve::LinearIncrease
        };
        self.decay_curve = SasAdsrCurve::ExpDecrease;
        self.sustain_curve = match (sustain_dec, sustain_exp) {
            (false, false) => SasAdsrCurve::LinearIncrease,
            (false, true) => SasAdsrCurve::ExpIncrease,
            (true, false) => SasAdsrCurve::LinearDecrease,
            (true, true) => SasAdsrCurve::ExpDecrease,
        };
        self.release_curve = if release_exp {
            SasAdsrCurve::ExpDecrease
        } else {
            SasAdsrCurve::LinearDecrease
        };

        self.attack_rate = Self::packed_rate_7bit(attack_raw);
        self.decay_rate = Self::packed_rate_4bit(decay_raw);
        self.sustain_level = ((sl_raw + 1) << 26).min(SAS_ENVELOPE_HEIGHT_MAX);
        self.sustain_rate = if sustain_raw == 0x7F {
            0
        } else {
            Self::packed_rate_7bit(sustain_raw)
        };
        self.release_rate = Self::packed_rate_5bit(release_raw);
    }

    #[inline]
    fn packed_rate_7bit(raw: u32) -> i32 {
        if raw == 0 {
            return SAS_ENVELOPE_HEIGHT_MAX;
        }
        let shift = (raw >> 2).min(30);
        let step = 7 - (raw & 3);
        let base = ((step as u64) << 27) >> shift;
        (base as i32).clamp(1, SAS_ENVELOPE_HEIGHT_MAX)
    }

    #[inline]
    fn packed_rate_5bit(raw: u32) -> i32 {
        if raw == 0 {
            return SAS_ENVELOPE_HEIGHT_MAX;
        }
        if raw >= 31 {
            return 0;
        }
        let shift = raw.min(29);
        (SAS_ENVELOPE_HEIGHT_MAX >> shift).max(1)
    }

    #[inline]
    fn packed_rate_4bit(raw: u32) -> i32 {
        if raw == 0 {
            return SAS_ENVELOPE_HEIGHT_MAX;
        }
        let shift = raw.min(29);
        (SAS_ENVELOPE_HEIGHT_MAX >> shift).max(1)
    }

    /// Advance the envelope by one 44.1 kHz sample and return `true` while still active.
    #[inline]
    pub fn step(&mut self) -> bool {
        match self.stage {
            SasAdsrStage::Off => {
                self.height = 0;
                return false;
            }
            SasAdsrStage::Attack => {
                let rate = self.attack_rate.max(0);
                self.height = match self.attack_curve {
                    SasAdsrCurve::Direct => SAS_ENVELOPE_HEIGHT_MAX,
                    SasAdsrCurve::LinearIncrease => self
                        .height
                        .saturating_add(rate)
                        .min(SAS_ENVELOPE_HEIGHT_MAX),
                    SasAdsrCurve::LinearBent => {
                        let bend_point = (SAS_ENVELOPE_HEIGHT_MAX / 4) * 3;
                        let step = if self.height < bend_point {
                            rate
                        } else {
                            (rate >> 2).max(if rate > 0 { 1 } else { 0 })
                        };
                        self.height
                            .saturating_add(step)
                            .min(SAS_ENVELOPE_HEIGHT_MAX)
                    }
                    SasAdsrCurve::ExpIncrease => {
                        if rate == 0 {
                            self.height
                        } else {
                            let rem = SAS_ENVELOPE_HEIGHT_MAX - self.height;
                            let step = (((i64::from(rate) * i64::from(rem)) >> 30) as i32).max(1);
                            self.height
                                .saturating_add(step)
                                .min(SAS_ENVELOPE_HEIGHT_MAX)
                        }
                    }
                    SasAdsrCurve::LinearDecrease | SasAdsrCurve::ExpDecrease => {
                        // Unusual decreasing curve in Attack: treat as direct ramp so key-on works.
                        self.height
                            .saturating_add(rate)
                            .min(SAS_ENVELOPE_HEIGHT_MAX)
                    }
                };
                if self.height >= SAS_ENVELOPE_HEIGHT_MAX {
                    self.height = SAS_ENVELOPE_HEIGHT_MAX;
                    self.stage = SasAdsrStage::Decay;
                }
            }
            SasAdsrStage::Decay => {
                let target = self.sustain_level.clamp(0, SAS_ENVELOPE_HEIGHT_MAX);
                if self.height <= target {
                    self.height = target;
                    self.stage = SasAdsrStage::Sustain;
                } else {
                    let rate = self.decay_rate.max(0);
                    if rate == 0 {
                        // Zero decay rate: jump immediately when sustain_level == MAX, else hold.
                        if target >= SAS_ENVELOPE_HEIGHT_MAX {
                            self.stage = SasAdsrStage::Sustain;
                        }
                    } else {
                        self.height =
                            Self::step_decrease(self.height, rate, self.decay_curve, target);
                        if self.height <= target {
                            self.height = target;
                            self.stage = SasAdsrStage::Sustain;
                        }
                    }
                }
            }
            SasAdsrStage::Sustain => {
                let rate = self.sustain_rate.max(0);
                if rate > 0 {
                    match self.sustain_curve {
                        SasAdsrCurve::LinearIncrease | SasAdsrCurve::LinearBent => {
                            self.height = self
                                .height
                                .saturating_add(rate)
                                .min(SAS_ENVELOPE_HEIGHT_MAX);
                        }
                        SasAdsrCurve::ExpIncrease => {
                            let rem = SAS_ENVELOPE_HEIGHT_MAX - self.height;
                            let step = (((i64::from(rate) * i64::from(rem)) >> 30) as i32).max(1);
                            self.height = self
                                .height
                                .saturating_add(step)
                                .min(SAS_ENVELOPE_HEIGHT_MAX);
                        }
                        SasAdsrCurve::LinearDecrease | SasAdsrCurve::ExpDecrease => {
                            self.height =
                                Self::step_decrease(self.height, rate, self.sustain_curve, 0);
                            if self.height <= 0 {
                                self.height = 0;
                                self.stage = SasAdsrStage::Off;
                                return false;
                            }
                        }
                        SasAdsrCurve::Direct => {
                            self.height = self.sustain_level.clamp(0, SAS_ENVELOPE_HEIGHT_MAX);
                        }
                    }
                }
            }
            SasAdsrStage::Release => {
                let rate = self.release_rate.max(0);
                if rate == 0 {
                    // Zero release rate silences cleanly to avoid stuck infinite voices.
                    self.height = 0;
                    self.stage = SasAdsrStage::Off;
                    return false;
                }
                self.height = Self::step_decrease(self.height, rate, self.release_curve, 0);
                if self.height <= 0 {
                    self.height = 0;
                    self.stage = SasAdsrStage::Off;
                    return false;
                }
            }
        }
        true
    }

    #[inline]
    fn step_decrease(height: i32, rate: i32, curve: SasAdsrCurve, target: i32) -> i32 {
        match curve {
            SasAdsrCurve::Direct => target,
            SasAdsrCurve::ExpDecrease => {
                let step = (((i64::from(rate) * i64::from(height)) >> 30) as i32).max(1);
                height.saturating_sub(step).max(target)
            }
            _ => height.saturating_sub(rate).max(target),
        }
    }

    /// Return current gain in `0..=0x8000` (`height >> 15`).
    #[inline]
    pub const fn gain_q15(&self) -> i32 {
        (self.height >> 15) & 0xFFFF
    }
}

/// Configured waveform source of a single [`SasVoice`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SasVoiceSource {
    #[default]
    None,
    /// VAG ADPCM data stored inside the voice's inline byte buffer.
    VagInline { loop_mode: bool },
    /// 16-bit signed PCM data stored inside the voice's inline sample buffer.
    PcmInline { loop_start: u32, loop_mode: bool },
    /// VAG ADPCM data located in guest RAM (`addr`, `size` in bytes).
    VagGuest {
        addr: u32,
        size: u32,
        loop_mode: bool,
    },
    /// 16-bit signed PCM data located in guest RAM (`addr`, `sample_count` in i16 samples).
    PcmGuest {
        addr: u32,
        sample_count: u32,
        loop_start: u32,
        loop_mode: bool,
    },
    /// Hardware-style programmable LFSR noise source (`clock` in `0..=63`).
    Noise { clock: u8 },
}

/// State of one of the 32 voices in [`SasCore`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SasVoice {
    pub source: SasVoiceSource,
    pub playing: bool,
    pub paused: bool,
    pub ended: bool,
    pub pitch: u32,
    pub dry_left: i32,
    pub dry_right: i32,
    pub wet_left: i32,
    pub wet_right: i32,
    pub adsr: SasAdsr,

    vag_decoder: VagDecoder,
    vag_block_offset: u32,
    vag_loop_offset: u32,
    vag_block_flags: VagBlockFlags,
    vag_decoded: [i16; VAG_BLOCK_SAMPLES],
    vag_sample_pos: u8,
    vag_block_loaded: bool,

    pcm_pos: u32,
    cur_sample: i16,
    next_sample: i16,
    phase_frac: u32,

    noise_lfsr: u16,
    noise_accum: u32,

    inline_vag: Vec<u8>,
    inline_pcm: Vec<i16>,
}

impl Default for SasVoice {
    fn default() -> Self {
        Self::new()
    }
}

impl SasVoice {
    /// Construct a fresh idle voice.
    pub fn new() -> Self {
        Self {
            source: SasVoiceSource::None,
            playing: false,
            paused: false,
            ended: true,
            pitch: SAS_PITCH_BASE,
            dry_left: SAS_VOLUME_MAX,
            dry_right: SAS_VOLUME_MAX,
            wet_left: 0,
            wet_right: 0,
            adsr: SasAdsr::default(),
            vag_decoder: VagDecoder::new(),
            vag_block_offset: 0,
            vag_loop_offset: 0,
            vag_block_flags: VagBlockFlags(0),
            vag_decoded: [0; VAG_BLOCK_SAMPLES],
            vag_sample_pos: VAG_BLOCK_SAMPLES as u8,
            vag_block_loaded: false,
            pcm_pos: 0,
            cur_sample: 0,
            next_sample: 0,
            phase_frac: 0,
            noise_lfsr: 0xACE1,
            noise_accum: 0,
            inline_vag: Vec::new(),
            inline_pcm: Vec::new(),
        }
    }

    /// Reset playback cursor and start playing on key-on.
    pub fn key_on(&mut self) {
        if matches!(self.source, SasVoiceSource::None) {
            self.playing = false;
            self.ended = true;
            return;
        }
        self.playing = true;
        self.ended = false;
        self.vag_decoder.reset();
        self.vag_block_offset = 0;
        self.vag_loop_offset = 0;
        self.vag_block_flags = VagBlockFlags(0);
        self.vag_decoded = [0; VAG_BLOCK_SAMPLES];
        self.vag_sample_pos = VAG_BLOCK_SAMPLES as u8;
        self.vag_block_loaded = false;
        self.pcm_pos = 0;
        self.cur_sample = 0;
        self.next_sample = 0;
        self.phase_frac = 0;
        self.noise_accum = 0;
        if self.noise_lfsr == 0 {
            self.noise_lfsr = 0xACE1;
        }
        self.adsr.key_on();
    }

    /// Trigger envelope release phase on key-off.
    pub fn key_off(&mut self) {
        self.adsr.key_off();
    }

    /// Prime `cur_sample` and `next_sample` before interpolating the first sample after key-on.
    #[inline]
    fn ensure_primed<F: FnMut(u32, &mut [u8])>(&mut self, read_mem: &mut F) {
        if self.vag_block_loaded {
            return;
        }
        match self.source {
            SasVoiceSource::VagInline { .. } | SasVoiceSource::VagGuest { .. } => {
                if let Some(s0) = self.fetch_next_vag_sample(read_mem) {
                    self.cur_sample = s0;
                    self.next_sample = self.fetch_next_vag_sample(read_mem).unwrap_or(s0);
                    self.vag_block_loaded = true;
                } else {
                    self.playing = false;
                    self.ended = true;
                }
            }
            SasVoiceSource::PcmInline { .. } | SasVoiceSource::PcmGuest { .. } => {
                if let Some(s0) = self.fetch_next_pcm_sample(read_mem) {
                    self.cur_sample = s0;
                    self.next_sample = self.fetch_next_pcm_sample(read_mem).unwrap_or(s0);
                    self.vag_block_loaded = true;
                } else {
                    self.playing = false;
                    self.ended = true;
                }
            }
            SasVoiceSource::Noise { .. } => {
                self.vag_block_loaded = true;
            }
            SasVoiceSource::None => {
                self.playing = false;
                self.ended = true;
            }
        }
    }

    /// Fetch the next raw 16-bit sample from the VAG source, decoding blocks on demand.
    fn fetch_next_vag_sample<F: FnMut(u32, &mut [u8])>(&mut self, read_mem: &mut F) -> Option<i16> {
        let (total_size, loop_mode, guest_addr) = match self.source {
            SasVoiceSource::VagInline { loop_mode } => {
                (self.inline_vag.len() as u32, loop_mode, None)
            }
            SasVoiceSource::VagGuest {
                addr,
                size,
                loop_mode,
            } => (size, loop_mode, Some(addr)),
            _ => return None,
        };

        if usize::from(self.vag_sample_pos) >= VAG_BLOCK_SAMPLES {
            // Check end-of-block flags from the previously decoded block (if any was decoded).
            if self.vag_block_loaded {
                if self.vag_block_flags.should_jump_to_loop() && loop_mode {
                    self.vag_block_offset = self.vag_loop_offset;
                } else if self.vag_block_flags.should_stop_after_block()
                    || (self.vag_block_flags.is_loop_end() && !loop_mode)
                {
                    return None;
                }
            }

            if total_size < VAG_BLOCK_BYTES as u32 {
                return None;
            }

            if self.vag_block_offset.saturating_add(VAG_BLOCK_BYTES as u32) > total_size {
                if loop_mode {
                    self.vag_block_offset = self.vag_loop_offset;
                    if self.vag_block_offset == 0 {
                        self.vag_decoder.reset();
                    }
                    if self.vag_block_offset.saturating_add(VAG_BLOCK_BYTES as u32) > total_size {
                        return None;
                    }
                } else {
                    return None;
                }
            }

            let mut raw_block = [0u8; VAG_BLOCK_BYTES];
            let block_offset = self.vag_block_offset;
            if let Some(base_addr) = guest_addr {
                read_mem(base_addr.wrapping_add(block_offset), &mut raw_block);
            } else {
                let start = block_offset as usize;
                let end = start + VAG_BLOCK_BYTES;
                raw_block.copy_from_slice(&self.inline_vag[start..end]);
            }

            let hdr = self
                .vag_decoder
                .decode_block(&raw_block, &mut self.vag_decoded);
            if hdr.flags.is_end_marker() {
                self.vag_block_flags = hdr.flags;
                return None;
            }
            if hdr.flags.is_loop_start() {
                self.vag_loop_offset = block_offset;
            }
            self.vag_block_flags = hdr.flags;
            self.vag_block_offset = block_offset.saturating_add(VAG_BLOCK_BYTES as u32);
            self.vag_sample_pos = 0;
            self.vag_block_loaded = true;
        }

        let sample = self.vag_decoded[usize::from(self.vag_sample_pos)];
        self.vag_sample_pos += 1;
        Some(sample)
    }

    /// Fetch the next raw 16-bit sample from the PCM source.
    fn fetch_next_pcm_sample<F: FnMut(u32, &mut [u8])>(&mut self, read_mem: &mut F) -> Option<i16> {
        match self.source {
            SasVoiceSource::PcmInline {
                loop_start,
                loop_mode,
            } => {
                let len = self.inline_pcm.len() as u32;
                if len == 0 {
                    return None;
                }
                if self.pcm_pos >= len {
                    if loop_mode {
                        self.pcm_pos = loop_start.min(len - 1);
                    } else {
                        return None;
                    }
                }
                let s = self.inline_pcm[self.pcm_pos as usize];
                self.pcm_pos += 1;
                Some(s)
            }
            SasVoiceSource::PcmGuest {
                addr,
                sample_count,
                loop_start,
                loop_mode,
            } => {
                if sample_count == 0 {
                    return None;
                }
                if self.pcm_pos >= sample_count {
                    if loop_mode {
                        self.pcm_pos = loop_start.min(sample_count - 1);
                    } else {
                        return None;
                    }
                }
                let mut bytes = [0u8; 2];
                let byte_off = self.pcm_pos.wrapping_mul(2);
                read_mem(addr.wrapping_add(byte_off), &mut bytes);
                self.pcm_pos += 1;
                Some(i16::from_le_bytes(bytes))
            }
            _ => None,
        }
    }

    /// Step the programmable 16-bit Galois LFSR noise generator.
    #[inline]
    fn step_noise(&mut self, clock: u8) -> i16 {
        // Higher clock (0..=63) steps the LFSR more frequently (from ~172 Hz to 44.1 kHz).
        let clk = u32::from(clock.min(63));
        // Step rate scaled into 0..=4096 per sample so clock=63 updates every sample.
        let step_inc = 16 + clk * 64;
        self.noise_accum = self.noise_accum.wrapping_add(step_inc);
        while self.noise_accum >= 4096 {
            self.noise_accum -= 4096;
            let lsb = self.noise_lfsr & 1;
            self.noise_lfsr >>= 1;
            if lsb != 0 {
                self.noise_lfsr ^= 0xB400;
            }
            if self.noise_lfsr == 0 {
                self.noise_lfsr = 0xACE1;
            }
        }
        self.noise_lfsr as i16
    }

    /// Produce one enveloped sample for this voice (or `0` if idle/paused/ended).
    #[inline]
    fn render_sample<F: FnMut(u32, &mut [u8])>(&mut self, read_mem: &mut F) -> i32 {
        if !self.playing || self.paused || self.ended {
            return 0;
        }

        if !self.adsr.step() {
            self.playing = false;
            self.ended = true;
            return 0;
        }

        self.ensure_primed(read_mem);
        if !self.playing || self.ended {
            return 0;
        }

        let raw_sample: i32 = match self.source {
            SasVoiceSource::Noise { clock } => i32::from(self.step_noise(clock)),
            SasVoiceSource::VagInline { .. }
            | SasVoiceSource::VagGuest { .. }
            | SasVoiceSource::PcmInline { .. }
            | SasVoiceSource::PcmGuest { .. } => {
                let frac = self.phase_frac as i32;
                let inv_frac = (SAS_PITCH_BASE as i32) - frac;
                let interp = (i32::from(self.cur_sample) * inv_frac
                    + i32::from(self.next_sample) * frac)
                    >> 12;

                let pitch = self.pitch.min(SAS_PITCH_MAX);
                self.phase_frac = self.phase_frac.wrapping_add(pitch);
                let steps = self.phase_frac >> 12;
                self.phase_frac &= 0x0FFF;

                let is_vag = matches!(
                    self.source,
                    SasVoiceSource::VagInline { .. } | SasVoiceSource::VagGuest { .. }
                );
                for _ in 0..steps {
                    self.cur_sample = self.next_sample;
                    let fetched = if is_vag {
                        self.fetch_next_vag_sample(read_mem)
                    } else {
                        self.fetch_next_pcm_sample(read_mem)
                    };
                    match fetched {
                        Some(s) => self.next_sample = s,
                        None => {
                            self.next_sample = 0;
                            self.playing = false;
                            self.ended = true;
                            break;
                        }
                    }
                }
                interp
            }
            SasVoiceSource::None => {
                self.playing = false;
                self.ended = true;
                return 0;
            }
        };

        let gain = self.adsr.gain_q15();
        (raw_sample * gain) >> 15
    }
}

/// Fixed-point Schroeder/Moorer multi-tap comb + allpass stereo reverb engine for `SasCore`.
///
/// Pre-allocates all delay lines once at creation time so `process_sample` performs zero
/// heap allocations and runs identically across all CPU architectures and WASM.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SasReverb {
    pub rev_type: SasRevType,
    pub delay: u8,
    pub feedback: u8,
    pub wet_left: i32,
    pub wet_right: i32,
    pub dry_on: bool,
    pub wet_on: bool,

    // 4 stereo comb delay lines (L and R interleaved buffers stored separately for cache locality).
    comb_l: [Vec<i16>; 4],
    comb_r: [Vec<i16>; 4],
    comb_idx_l: [usize; 4],
    comb_idx_r: [usize; 4],
    comb_lp_l: [i32; 4],
    comb_lp_r: [i32; 4],

    // 2 stereo allpass diffuser delay lines.
    ap_l: [Vec<i16>; 2],
    ap_r: [Vec<i16>; 2],
    ap_idx_l: [usize; 2],
    ap_idx_r: [usize; 2],

    // Dedicated long stereo delay line for Echo / Delay presets (8192 samples = ~185 ms).
    echo_l: Vec<i16>,
    echo_r: Vec<i16>,
    echo_idx: usize,
}

const COMB_CAP_L: [usize; 4] = [1557, 1617, 1491, 1422];
const COMB_CAP_R: [usize; 4] = [1580, 1640, 1514, 1445];
const AP_CAP_L: [usize; 2] = [225, 556];
const AP_CAP_R: [usize; 2] = [248, 579];
const ECHO_CAP: usize = 8192;

#[derive(Copy, Clone)]
struct ReverbPreset {
    comb_len_scale_q8: u16, // 64..=256 (0.25x..1.0x of COMB_CAP)
    base_feedback_q15: i32, // 0..=29500
    damp_q15: i32,          // 0..=28000 (higher = darker)
    cross_feed_q15: i32,    // 0..=12000 stereo spread
    allpass_gain_q15: i32,  // ~16384 (0.5)
    is_echo_mode: bool,
    echo_multitap: bool,
}

impl Default for SasReverb {
    fn default() -> Self {
        Self::new()
    }
}

impl SasReverb {
    /// Allocate and zero-initialize all stereo reverb delay lines.
    pub fn new() -> Self {
        Self {
            rev_type: SasRevType::Off,
            delay: 64,
            feedback: 64,
            wet_left: 0,
            wet_right: 0,
            dry_on: true,
            wet_on: false,
            comb_l: [
                vec![0; COMB_CAP_L[0]],
                vec![0; COMB_CAP_L[1]],
                vec![0; COMB_CAP_L[2]],
                vec![0; COMB_CAP_L[3]],
            ],
            comb_r: [
                vec![0; COMB_CAP_R[0]],
                vec![0; COMB_CAP_R[1]],
                vec![0; COMB_CAP_R[2]],
                vec![0; COMB_CAP_R[3]],
            ],
            comb_idx_l: [0; 4],
            comb_idx_r: [0; 4],
            comb_lp_l: [0; 4],
            comb_lp_r: [0; 4],
            ap_l: [vec![0; AP_CAP_L[0]], vec![0; AP_CAP_L[1]]],
            ap_r: [vec![0; AP_CAP_R[0]], vec![0; AP_CAP_R[1]]],
            ap_idx_l: [0; 2],
            ap_idx_r: [0; 2],
            echo_l: vec![0; ECHO_CAP],
            echo_r: vec![0; ECHO_CAP],
            echo_idx: 0,
        }
    }

    /// Clear all delay-line histories without reallocating.
    pub fn clear_buffers(&mut self) {
        for i in 0..4 {
            self.comb_l[i].fill(0);
            self.comb_r[i].fill(0);
            self.comb_idx_l[i] = 0;
            self.comb_idx_r[i] = 0;
            self.comb_lp_l[i] = 0;
            self.comb_lp_r[i] = 0;
        }
        for i in 0..2 {
            self.ap_l[i].fill(0);
            self.ap_r[i].fill(0);
            self.ap_idx_l[i] = 0;
            self.ap_idx_r[i] = 0;
        }
        self.echo_l.fill(0);
        self.echo_r.fill(0);
        self.echo_idx = 0;
    }

    #[inline]
    const fn preset(rev_type: SasRevType) -> ReverbPreset {
        match rev_type {
            SasRevType::Off => ReverbPreset {
                comb_len_scale_q8: 128,
                base_feedback_q15: 0,
                damp_q15: 0,
                cross_feed_q15: 0,
                allpass_gain_q15: 0,
                is_echo_mode: false,
                echo_multitap: false,
            },
            SasRevType::Room => ReverbPreset {
                comb_len_scale_q8: 96,
                base_feedback_q15: 19_000,
                damp_q15: 10_000,
                cross_feed_q15: 4_000,
                allpass_gain_q15: 16_384,
                is_echo_mode: false,
                echo_multitap: false,
            },
            SasRevType::StudioA => ReverbPreset {
                comb_len_scale_q8: 112,
                base_feedback_q15: 20_500,
                damp_q15: 12_000,
                cross_feed_q15: 4_500,
                allpass_gain_q15: 16_384,
                is_echo_mode: false,
                echo_multitap: false,
            },
            SasRevType::StudioB => ReverbPreset {
                comb_len_scale_q8: 148,
                base_feedback_q15: 22_500,
                damp_q15: 11_000,
                cross_feed_q15: 5_500,
                allpass_gain_q15: 16_384,
                is_echo_mode: false,
                echo_multitap: false,
            },
            SasRevType::StudioC => ReverbPreset {
                comb_len_scale_q8: 184,
                base_feedback_q15: 24_500,
                damp_q15: 9_500,
                cross_feed_q15: 6_500,
                allpass_gain_q15: 16_384,
                is_echo_mode: false,
                echo_multitap: false,
            },
            SasRevType::Hall => ReverbPreset {
                comb_len_scale_q8: 224,
                base_feedback_q15: 26_500,
                damp_q15: 8_000,
                cross_feed_q15: 8_500,
                allpass_gain_q15: 17_500,
                is_echo_mode: false,
                echo_multitap: false,
            },
            SasRevType::Space => ReverbPreset {
                comb_len_scale_q8: 256,
                base_feedback_q15: 28_500,
                damp_q15: 4_500,
                cross_feed_q15: 10_500,
                allpass_gain_q15: 18_500,
                is_echo_mode: false,
                echo_multitap: false,
            },
            SasRevType::Echo => ReverbPreset {
                comb_len_scale_q8: 256,
                base_feedback_q15: 22_000,
                damp_q15: 6_000,
                cross_feed_q15: 6_000,
                allpass_gain_q15: 12_000,
                is_echo_mode: true,
                echo_multitap: true,
            },
            SasRevType::Delay => ReverbPreset {
                comb_len_scale_q8: 256,
                base_feedback_q15: 18_000,
                damp_q15: 2_500,
                cross_feed_q15: 0,
                allpass_gain_q15: 0,
                is_echo_mode: true,
                echo_multitap: false,
            },
            SasRevType::Pipe => ReverbPreset {
                comb_len_scale_q8: 72,
                base_feedback_q15: 27_000,
                damp_q15: 2_000,
                cross_feed_q15: 3_000,
                allpass_gain_q15: 20_000,
                is_echo_mode: false,
                echo_multitap: false,
            },
        }
    }

    /// Process one stereo wet-bus sample `(in_l, in_r)` and return stereo reverb return `(out_l, out_r)`.
    ///
    /// Zero heap allocations; guaranteed bounded and deterministic.
    #[inline]
    pub fn process_sample(&mut self, in_l: i32, in_r: i32) -> (i32, i32) {
        if !self.wet_on || self.rev_type == SasRevType::Off {
            return (0, 0);
        }

        let p = Self::preset(self.rev_type);
        let delay_clamped = usize::from(self.delay.min(127));
        let fb_clamped = i32::from(self.feedback.min(127));

        let (wet_l, wet_r) = if p.is_echo_mode {
            // Delay line length in 256..=ECHO_CAP scaled by `delay` (0..=127).
            let tap_len = (256 + ((delay_clamped * (ECHO_CAP - 256)) / 127)).min(ECHO_CAP);
            let read_idx = (self.echo_idx + ECHO_CAP - tap_len) % ECHO_CAP;
            let delayed_l = i32::from(self.echo_l[read_idx]);
            let delayed_r = i32::from(self.echo_r[read_idx]);

            // Feedback gain scaled by user feedback parameter (clamped <= 29000 / 32768 ~ 0.885).
            let fb_gain = ((p.base_feedback_q15 * (64 + fb_clamped)) >> 7).clamp(0, 29_000);
            let write_l = if p.echo_multitap {
                let cross = (delayed_r * p.cross_feed_q15) >> 15;
                in_l + (((delayed_l + cross) * fb_gain) >> 15)
            } else {
                in_l + ((delayed_l * fb_gain) >> 15)
            };
            let write_r = if p.echo_multitap {
                let cross = (delayed_l * p.cross_feed_q15) >> 15;
                in_r + (((delayed_r + cross) * fb_gain) >> 15)
            } else {
                in_r + ((delayed_r * fb_gain) >> 15)
            };

            self.echo_l[self.echo_idx] = write_l.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
            self.echo_r[self.echo_idx] = write_r.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
            self.echo_idx = (self.echo_idx + 1) % ECHO_CAP;

            (delayed_l, delayed_r)
        } else {
            // Adjust comb feedback gently by `feedback` parameter while keeping stability (< 0.91).
            let fb_q15 = (p.base_feedback_q15 + ((fb_clamped - 64) * 55)).clamp(4_096, 29_800);
            let damp_q15 = p.damp_q15;
            let one_minus_damp = 32_768 - damp_q15;
            let len_scale = (usize::from(p.comb_len_scale_q8) * (192 + delay_clamped)) >> 8;

            // Gentle input attenuation so 4 parallel combs don't saturate prematurely.
            let feed_l = (in_l + ((in_r * p.cross_feed_q15) >> 15)) >> 2;
            let feed_r = (in_r + ((in_l * p.cross_feed_q15) >> 15)) >> 2;

            let mut acc_l = 0i32;
            let mut acc_r = 0i32;

            for i in 0..4 {
                // Left comb
                let eff_len_l = ((COMB_CAP_L[i] * len_scale) >> 8).clamp(64, COMB_CAP_L[i]);
                let idx_l = self.comb_idx_l[i] % eff_len_l;
                let out_l = i32::from(self.comb_l[i][idx_l]);
                self.comb_lp_l[i] =
                    ((out_l * one_minus_damp) + (self.comb_lp_l[i] * damp_q15)) >> 15;
                let next_l = feed_l + ((self.comb_lp_l[i] * fb_q15) >> 15);
                self.comb_l[i][idx_l] = next_l.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
                self.comb_idx_l[i] = (idx_l + 1) % eff_len_l;
                acc_l += out_l;

                // Right comb
                let eff_len_r = ((COMB_CAP_R[i] * len_scale) >> 8).clamp(64, COMB_CAP_R[i]);
                let idx_r = self.comb_idx_r[i] % eff_len_r;
                let out_r = i32::from(self.comb_r[i][idx_r]);
                self.comb_lp_r[i] =
                    ((out_r * one_minus_damp) + (self.comb_lp_r[i] * damp_q15)) >> 15;
                let next_r = feed_r + ((self.comb_lp_r[i] * fb_q15) >> 15);
                self.comb_r[i][idx_r] = next_r.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
                self.comb_idx_r[i] = (idx_r + 1) % eff_len_r;
                acc_r += out_r;
            }

            // 2 cascaded stereo allpass diffusers.
            let g = p.allpass_gain_q15;
            let mut ap_sig_l = acc_l;
            let mut ap_sig_r = acc_r;
            for i in 0..2 {
                let idx_l = self.ap_idx_l[i];
                let buf_l = i32::from(self.ap_l[i][idx_l]);
                let v_l = ap_sig_l + ((buf_l * g) >> 15);
                self.ap_l[i][idx_l] = v_l.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
                self.ap_idx_l[i] = (idx_l + 1) % AP_CAP_L[i];
                ap_sig_l = buf_l - ((v_l * g) >> 15);

                let idx_r = self.ap_idx_r[i];
                let buf_r = i32::from(self.ap_r[i][idx_r]);
                let v_r = ap_sig_r + ((buf_r * g) >> 15);
                self.ap_r[i][idx_r] = v_r.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
                self.ap_idx_r[i] = (idx_r + 1) % AP_CAP_R[i];
                ap_sig_r = buf_r - ((v_r * g) >> 15);
            }

            (ap_sig_l, ap_sig_r)
        };

        let out_l = (wet_l * self.wet_left) >> 12;
        let out_r = (wet_r * self.wet_right) >> 12;
        (out_l, out_r)
    }
}

/// 32-voice PSP `sceSasCore` software synthesizer.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SasCore {
    grain_size: usize,
    output_mode: SasOutputMode,
    voices: Vec<SasVoice>,
    reverb: SasReverb,
}

impl Default for SasCore {
    fn default() -> Self {
        Self::new(SAS_DEFAULT_GRAIN_SIZE)
    }
}

impl SasCore {
    /// Create a new 32-voice `SasCore` configured for `grain_size` samples per mixing call.
    pub fn new(grain_size: usize) -> Self {
        let mut voices = Vec::with_capacity(SAS_MAX_VOICES);
        for _ in 0..SAS_MAX_VOICES {
            voices.push(SasVoice::new());
        }
        Self {
            grain_size: grain_size.clamp(SAS_MIN_GRAIN_SIZE, SAS_MAX_GRAIN_SIZE),
            output_mode: SasOutputMode::Stereo,
            voices,
            reverb: SasReverb::new(),
        }
    }

    /// Reset all 32 voices and clear the reverb tank, preserving the configured grain size.
    pub fn reset(&mut self) {
        for v in &mut self.voices {
            *v = SasVoice::new();
        }
        self.reverb.rev_type = SasRevType::Off;
        self.reverb.delay = 64;
        self.reverb.feedback = 64;
        self.reverb.wet_left = 0;
        self.reverb.wet_right = 0;
        self.reverb.dry_on = true;
        self.reverb.wet_on = false;
        self.reverb.clear_buffers();
    }

    /// Return the configured grain size in samples.
    #[inline]
    pub const fn grain_size(&self) -> usize {
        self.grain_size
    }

    /// Set the synthesis grain size (clamped to `32..=4096`).
    #[inline]
    pub fn set_grain_size(&mut self, grain_size: usize) {
        self.grain_size = grain_size.clamp(SAS_MIN_GRAIN_SIZE, SAS_MAX_GRAIN_SIZE);
    }

    /// Return current output mode (`Stereo` or `Mono`).
    #[inline]
    pub const fn output_mode(&self) -> SasOutputMode {
        self.output_mode
    }

    /// Set output mode (`Stereo` or `Mono`).
    #[inline]
    pub fn set_output_mode(&mut self, mode: SasOutputMode) {
        self.output_mode = mode;
    }

    /// Inspect voice `voice` (`0..32`).
    #[inline]
    pub fn voice(&self, voice: usize) -> Option<&SasVoice> {
        self.voices.get(voice)
    }

    /// Inspect the stereo reverb engine.
    #[inline]
    pub const fn reverb(&self) -> &SasReverb {
        &self.reverb
    }

    /// Bind an inline VAG ADPCM byte buffer to `voice`.
    pub fn set_voice_vag(&mut self, voice: usize, data: &[u8], loop_mode: bool) -> bool {
        let Some(v) = self.voices.get_mut(voice) else {
            return false;
        };
        v.inline_vag.clear();
        v.inline_vag.extend_from_slice(data);
        v.inline_pcm.clear();
        v.source = SasVoiceSource::VagInline { loop_mode };
        v.vag_block_offset = 0;
        v.vag_loop_offset = 0;
        v.vag_sample_pos = VAG_BLOCK_SAMPLES as u8;
        v.vag_block_loaded = false;
        v.vag_decoder.reset();
        true
    }

    /// Bind a guest-RAM VAG ADPCM buffer `(addr, size)` to `voice` (zero buffer copy).
    pub fn set_voice_vag_guest(
        &mut self,
        voice: usize,
        addr: u32,
        size: u32,
        loop_mode: bool,
    ) -> bool {
        let Some(v) = self.voices.get_mut(voice) else {
            return false;
        };
        v.inline_vag.clear();
        v.inline_pcm.clear();
        v.source = SasVoiceSource::VagGuest {
            addr,
            size,
            loop_mode,
        };
        v.vag_block_offset = 0;
        v.vag_loop_offset = 0;
        v.vag_sample_pos = VAG_BLOCK_SAMPLES as u8;
        v.vag_block_loaded = false;
        v.vag_decoder.reset();
        true
    }

    /// Bind an inline 16-bit signed PCM buffer to `voice`.
    pub fn set_voice_pcm(
        &mut self,
        voice: usize,
        samples: &[i16],
        loop_start: u32,
        loop_mode: bool,
    ) -> bool {
        let Some(v) = self.voices.get_mut(voice) else {
            return false;
        };
        v.inline_vag.clear();
        v.inline_pcm.clear();
        v.inline_pcm.extend_from_slice(samples);
        v.source = SasVoiceSource::PcmInline {
            loop_start,
            loop_mode,
        };
        v.pcm_pos = 0;
        v.vag_block_loaded = false;
        true
    }

    /// Bind a guest-RAM 16-bit signed PCM buffer to `voice` (zero buffer copy).
    pub fn set_voice_pcm_guest(
        &mut self,
        voice: usize,
        addr: u32,
        sample_count: u32,
        loop_start: u32,
        loop_mode: bool,
    ) -> bool {
        let Some(v) = self.voices.get_mut(voice) else {
            return false;
        };
        v.inline_vag.clear();
        v.inline_pcm.clear();
        v.source = SasVoiceSource::PcmGuest {
            addr,
            sample_count,
            loop_start,
            loop_mode,
        };
        v.pcm_pos = 0;
        v.vag_block_loaded = false;
        true
    }

    /// Configure `voice` as a programmable noise generator (`clock` in `0..=63`).
    pub fn set_voice_noise(&mut self, voice: usize, clock: u8) -> bool {
        let Some(v) = self.voices.get_mut(voice) else {
            return false;
        };
        v.inline_vag.clear();
        v.inline_pcm.clear();
        v.source = SasVoiceSource::Noise {
            clock: clock.min(63),
        };
        v.vag_block_loaded = false;
        true
    }

    /// Clear `voice`'s source and stop playback.
    pub fn clear_voice(&mut self, voice: usize) -> bool {
        let Some(v) = self.voices.get_mut(voice) else {
            return false;
        };
        v.inline_vag.clear();
        v.inline_pcm.clear();
        v.source = SasVoiceSource::None;
        v.playing = false;
        v.ended = true;
        true
    }

    /// Trigger key-on for `voice`.
    pub fn set_key_on(&mut self, voice: usize) -> bool {
        let Some(v) = self.voices.get_mut(voice) else {
            return false;
        };
        v.key_on();
        true
    }

    /// Trigger key-off (ADSR release) for `voice`.
    pub fn set_key_off(&mut self, voice: usize) -> bool {
        let Some(v) = self.voices.get_mut(voice) else {
            return false;
        };
        v.key_off();
        true
    }

    /// Pause or resume all voices whose bit is set in `voice_mask`.
    pub fn set_pause(&mut self, voice_mask: u32, paused: bool) {
        for (i, v) in self.voices.iter_mut().enumerate() {
            if (voice_mask & (1u32 << i)) != 0 {
                v.paused = paused;
            }
        }
    }

    /// Set playback pitch (`0x1000` = 1.0x, clamped to `0..=0x4000`).
    pub fn set_pitch(&mut self, voice: usize, pitch: u32) -> bool {
        let Some(v) = self.voices.get_mut(voice) else {
            return false;
        };
        v.pitch = pitch.min(SAS_PITCH_MAX);
        true
    }

    /// Set stereo dry and wet send volumes (`-0x1000..=0x1000`).
    pub fn set_volume(
        &mut self,
        voice: usize,
        dry_left: i32,
        dry_right: i32,
        wet_left: i32,
        wet_right: i32,
    ) -> bool {
        let Some(v) = self.voices.get_mut(voice) else {
            return false;
        };
        v.dry_left = dry_left.clamp(-SAS_VOLUME_MAX, SAS_VOLUME_MAX);
        v.dry_right = dry_right.clamp(-SAS_VOLUME_MAX, SAS_VOLUME_MAX);
        v.wet_left = wet_left.clamp(-SAS_VOLUME_MAX, SAS_VOLUME_MAX);
        v.wet_right = wet_right.clamp(-SAS_VOLUME_MAX, SAS_VOLUME_MAX);
        true
    }

    /// Set ADSR rates (`0..=0x4000_0000`).
    pub fn set_adsr_rates(
        &mut self,
        voice: usize,
        attack: i32,
        decay: i32,
        sustain: i32,
        release: i32,
    ) -> bool {
        let Some(v) = self.voices.get_mut(voice) else {
            return false;
        };
        v.adsr.attack_rate = attack.clamp(0, SAS_ENVELOPE_HEIGHT_MAX);
        v.adsr.decay_rate = decay.clamp(0, SAS_ENVELOPE_HEIGHT_MAX);
        v.adsr.sustain_rate = sustain.clamp(0, SAS_ENVELOPE_HEIGHT_MAX);
        v.adsr.release_rate = release.clamp(0, SAS_ENVELOPE_HEIGHT_MAX);
        true
    }

    /// Set ADSR curve shapes for all four stages.
    pub fn set_adsr_curves(
        &mut self,
        voice: usize,
        attack: SasAdsrCurve,
        decay: SasAdsrCurve,
        sustain: SasAdsrCurve,
        release: SasAdsrCurve,
    ) -> bool {
        let Some(v) = self.voices.get_mut(voice) else {
            return false;
        };
        v.adsr.attack_curve = attack;
        v.adsr.decay_curve = decay;
        v.adsr.sustain_curve = sustain;
        v.adsr.release_curve = release;
        true
    }

    /// Set ADSR sustain level (`0..=0x4000_0000`).
    pub fn set_sustain_level(&mut self, voice: usize, sustain_level: i32) -> bool {
        let Some(v) = self.voices.get_mut(voice) else {
            return false;
        };
        v.adsr.sustain_level = sustain_level.clamp(0, SAS_ENVELOPE_HEIGHT_MAX);
        true
    }

    /// Configure ADSR from packed 16-bit `adsr1` + `adsr2` simple ADSR registers.
    pub fn set_simple_adsr(&mut self, voice: usize, adsr1: u16, adsr2: u16) -> bool {
        let Some(v) = self.voices.get_mut(voice) else {
            return false;
        };
        v.adsr.set_simple_adsr(adsr1, adsr2);
        true
    }

    /// Select the stereo wet reverb effect preset (`__sceSasRevType`).
    pub fn set_reverb_type(&mut self, rev_type: SasRevType) {
        if self.reverb.rev_type != rev_type {
            self.reverb.rev_type = rev_type;
            self.reverb.clear_buffers();
        }
    }

    /// Configure reverb delay (`0..=127`) and feedback (`0..=127`) (`__sceSasRevParam`).
    pub fn set_reverb_param(&mut self, delay: u8, feedback: u8) {
        self.reverb.delay = delay.min(127);
        self.reverb.feedback = feedback.min(127);
    }

    /// Configure stereo wet reverb output volume (`-0x1000..=0x1000`) (`__sceSasRevEVOL`).
    pub fn set_reverb_volume(&mut self, left: i32, right: i32) {
        self.reverb.wet_left = left.clamp(-SAS_VOLUME_MAX, SAS_VOLUME_MAX);
        self.reverb.wet_right = right.clamp(-SAS_VOLUME_MAX, SAS_VOLUME_MAX);
    }

    /// Enable/disable dry and wet effect output buses (`__sceSasRevVON`).
    pub fn set_reverb_enable(&mut self, dry_on: bool, wet_on: bool) {
        self.reverb.dry_on = dry_on;
        self.reverb.wet_on = wet_on;
    }

    /// Return the 32-bit voice end-flag bitmask (`1 << i` set when voice `i` has ended).
    pub fn end_flags(&self) -> u32 {
        let mut mask = 0u32;
        for (i, v) in self.voices.iter().enumerate() {
            if v.ended || !v.playing {
                mask |= 1u32 << i;
            }
        }
        mask
    }

    /// Return the 32-bit voice pause-flag bitmask (`1 << i` set when voice `i` is paused).
    pub fn pause_flags(&self) -> u32 {
        let mut mask = 0u32;
        for (i, v) in self.voices.iter().enumerate() {
            if v.paused {
                mask |= 1u32 << i;
            }
        }
        mask
    }

    /// Return current ADSR envelope height (`0..=0x4000_0000`) for `voice`.
    #[inline]
    pub fn envelope_height(&self, voice: usize) -> i32 {
        self.voices.get(voice).map_or(0, |v| v.adsr.height)
    }

    /// Fill `out` with all 32 voices' current ADSR envelope heights.
    pub fn all_envelope_heights(&self, out: &mut [i32; SAS_MAX_VOICES]) {
        for (dst, v) in out.iter_mut().zip(self.voices.iter()) {
            *dst = v.adsr.height;
        }
    }

    /// Synthesize one grain using only inline buffers (and noise voices) into `out`.
    ///
    /// For [`SasOutputMode::Stereo`], `out` receives interleaved `[L0, R0, ...]` (`frames * 2`
    /// elements). Returns the number of frames written. Zero heap allocations.
    pub fn mix_grain(&mut self, out: &mut [i16]) -> usize {
        self.mix_grain_with_memory(out, |_, dst| dst.fill(0))
    }

    /// Synthesize one grain with a guest-RAM reader callback for `VagGuest`/`PcmGuest` voices.
    ///
    /// Zero heap allocations in the synthesis hot loop.
    pub fn mix_grain_with_memory<F>(&mut self, out: &mut [i16], mut read_mem: F) -> usize
    where
        F: FnMut(u32, &mut [u8]),
    {
        match self.output_mode {
            SasOutputMode::Stereo => {
                let frames = (out.len() / 2).min(self.grain_size);
                for f in 0..frames {
                    let (l, r) = self.mix_one_stereo_frame(&mut read_mem);
                    out[f * 2] = l;
                    out[f * 2 + 1] = r;
                }
                frames
            }
            SasOutputMode::Mono => {
                let frames = out.len().min(self.grain_size);
                for slot in out.iter_mut().take(frames) {
                    let (l, r) = self.mix_one_stereo_frame(&mut read_mem);
                    *slot = ((i32::from(l) + i32::from(r)) >> 1) as i16;
                }
                frames
            }
        }
    }

    /// Synthesize one grain and mix it additively into existing stereo buffer `in_out` scaled by
    /// `(left_vol, right_vol)` (`-0x1000..=0x1000`), matching `__sceSasCoreWithMix`.
    pub fn mix_grain_additive<F>(
        &mut self,
        in_out: &mut [i16],
        left_vol: i32,
        right_vol: i32,
        mut read_mem: F,
    ) -> usize
    where
        F: FnMut(u32, &mut [u8]),
    {
        let lv = left_vol.clamp(-SAS_VOLUME_MAX, SAS_VOLUME_MAX);
        let rv = right_vol.clamp(-SAS_VOLUME_MAX, SAS_VOLUME_MAX);
        let frames = (in_out.len() / 2).min(self.grain_size);
        for f in 0..frames {
            let (l, r) = self.mix_one_stereo_frame(&mut read_mem);
            let cur_l = (i32::from(in_out[f * 2]) * lv) >> 12;
            let cur_r = (i32::from(in_out[f * 2 + 1]) * rv) >> 12;
            in_out[f * 2] = (cur_l + i32::from(l)).clamp(i16::MIN as i32, i16::MAX as i32) as i16;
            in_out[f * 2 + 1] =
                (cur_r + i32::from(r)).clamp(i16::MIN as i32, i16::MAX as i32) as i16;
        }
        frames
    }

    #[inline]
    fn mix_one_stereo_frame<F: FnMut(u32, &mut [u8])>(&mut self, read_mem: &mut F) -> (i16, i16) {
        let mut dry_l = 0i32;
        let mut dry_r = 0i32;
        let mut wet_l = 0i32;
        let mut wet_r = 0i32;

        for voice in &mut self.voices {
            if !voice.playing || voice.paused || voice.ended {
                continue;
            }
            let sample = voice.render_sample(read_mem);
            if sample != 0 {
                dry_l += (sample * voice.dry_left) >> 12;
                dry_r += (sample * voice.dry_right) >> 12;
                if voice.wet_left != 0 || voice.wet_right != 0 {
                    wet_l += (sample * voice.wet_left) >> 12;
                    wet_r += (sample * voice.wet_right) >> 12;
                }
            }
        }

        let (rev_l, rev_r) = self.reverb.process_sample(wet_l, wet_r);

        let mut out_l = 0i32;
        let mut out_r = 0i32;
        if self.reverb.dry_on {
            out_l += dry_l;
            out_r += dry_r;
        }
        if self.reverb.wet_on {
            out_l += rev_l;
            out_r += rev_r;
        }

        (
            out_l.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
            out_r.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
        )
    }
}
