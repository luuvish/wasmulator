// SPDX-License-Identifier: MIT
//! 64-Channel Yamaha AICA Sound Engine (`0x0000..=0x1FFF`, `0x80` bytes per channel).
//!
//! Implements all Dreamcast AICA per-channel synthesis stages with zero dynamic dispatch
//! and deterministic `no_std` fixed-point arithmetic:
//! - Sample formats (`PCMS`): 16-bit signed PCM, 8-bit signed PCM, 4-bit Yamaha ADPCM
//!   (looping & one-shot), 4-bit ADPCM streaming, and deterministic LFSR noise (`SSCTL`).
//! - Pitch/octave (`OCT` signed `-8..=+7`, `FNS` 10-bit) 18-bit fractional phase accumulator
//!   with exact linear sample interpolation.
//! - 5-stage ADSR Envelope Generator (`AR`, `D1R`, `D2R`, `RR`, `DL`, `KRS`, `LPSLNK`, `TL`)
//!   evaluated via the 1024-entry exponential dB-to-linear LUT.
//! - Per-channel LFO (`LFORE`, `LFOF`, `PLFOWS`/`PLFOS`, `ALFOWS`/`ALFOS` — Saw, Square,
//!   Triangle, Noise).
//! - Unconditionally stable 2-pole resonant State-Variable Low-Pass Filter (`Q`, `FLV0..FLV4`,
//!   `FAR`/`FD1R`/`FD2R`/`FRR`), bypassed cleanly when flat/open (`Q == 0` and cutoff `>= 0x1FF8`)
//!   so unmodified PCM is bit-clean.
//! - Direct send & pan (`DISDL`/`DIPAN`) and DSP `MIXS` input send (`ISEL`/`IMXL`).

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::adpcm::AdpcmState;
use crate::tables::{
    filter_freq_coeff, DB_TO_LINEAR_LUT, EG_ATTACK_STEP, EG_DECAY_STEP, EG_MAX, FILTER_DAMP_LUT,
    FILTER_RATE_STEP, LFO_PHASE_INC,
};
use crate::AICA_RAM_MASK;

/// Fixed-point fractional bits for the sample phase accumulator (`18` bits -> exact at `OCT = -8`).
const PHASE_FRAC_BITS: u32 = 18;
/// One full sample in fixed-point phase units (`1 << 18`).
const PHASE_ONE: u32 = 1 << PHASE_FRAC_BITS;
/// Fractional mask (`(1 << 18) - 1`).
const PHASE_FRAC_MASK: u32 = PHASE_ONE - 1;

/// Maximum 13-bit filter cutoff level (`0x1FFF`).
pub const FILTER_MAX_LEVEL: u16 = 0x1FFF;
/// Cutoff threshold at or above which the 2-pole LPF is bypassed when `Q == 0`.
pub const FILTER_BYPASS_THRESHOLD: u16 = 0x1FF8;

/// Sample format selected by channel `PCMS` bits (`[8:7]` of `+0x00`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum SampleFormat {
    /// 16-bit signed linear PCM (little-endian).
    Pcm16 = 0,
    /// 8-bit signed linear PCM.
    Pcm8 = 1,
    /// 4-bit Yamaha ADPCM (saves/restores loop predictor state at `LSA`).
    Adpcm = 2,
    /// 4-bit Yamaha ADPCM streaming (preserves running predictor across ring wraps).
    AdpcmStream = 3,
}

impl SampleFormat {
    /// Decode 2-bit `PCMS` field into a [`SampleFormat`].
    #[inline]
    pub const fn from_bits(bits: u8) -> Self {
        match bits & 3 {
            0 => Self::Pcm16,
            1 => Self::Pcm8,
            2 => Self::Adpcm,
            _ => Self::AdpcmStream,
        }
    }
}

/// 5-stage Amplitude Envelope Generator phase.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[repr(u8)]
pub enum EgState {
    Attack = 0,
    Decay1 = 1,
    Decay2 = 2,
    Release = 3,
    Off = 4,
}

impl EgState {
    /// Hardware 2-bit `SGC` monitor encoding (`0=Attack, 1=Decay1, 2=Decay2, 3=Release/Off`).
    #[inline]
    pub const fn sgc_bits(self) -> u8 {
        match self {
            Self::Attack => 0,
            Self::Decay1 => 1,
            Self::Decay2 => 2,
            Self::Release | Self::Off => 3,
        }
    }
}

/// 5-stage Resonant Low-Pass Filter Envelope phase (`FLV0..FLV4`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[repr(u8)]
pub enum FilterEgState {
    Attack = 0,
    Decay1 = 1,
    Decay2 = 2,
    Release = 3,
    Hold = 4,
}

/// Complete state for one of the 64 Yamaha AICA sound channels.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct Channel {
    // ---- Memory-mapped register fields (`+0x00..=+0x44`) ----
    /// Key-On Bit (`+0x00` bit 14; applied globally on `KYONEX`).
    pub kyonb: bool,
    /// Sound Source Control (`+0x00` bit 10: `0` = Wave RAM, `1` = Noise).
    pub ssctl: bool,
    /// Loop Control (`+0x00` bit 9: `0` = One-shot, `1` = Forward loop).
    pub lpctl: bool,
    /// Sample Format (`+0x00` bits `8:7`: `0=PCM16, 1=PCM8, 2=ADPCM, 3=ADPCM Stream`).
    pub pcms: u8,
    /// 23-bit Wave RAM start byte address (`+0x00[6:0]` << 16 | `+0x04[15:0]`).
    pub sa: u32,
    /// Loop Start Address in samples relative to `SA` (`+0x08`).
    pub lsa: u16,
    /// Loop End Address in samples relative to `SA` (`+0x0C`).
    pub lea: u16,
    /// Attack Rate `0..=31` (`+0x10[4:0]`).
    pub ar: u8,
    /// Decay 1 Rate `0..=31` (`+0x10[10:6]`).
    pub d1r: u8,
    /// Decay 2 Rate `0..=31` (`+0x10[15:11]`).
    pub d2r: u8,
    /// Release Rate `0..=31` (`+0x14[4:0]`).
    pub rr: u8,
    /// Decay Level `0..=31` (`+0x14[9:5]`).
    pub dl: u8,
    /// Key Rate Scaling `0..=15`, `15` = disabled (`+0x14[13:10]`).
    pub krs: u8,
    /// Loop Start Link (`+0x14` bit 14).
    pub lpslnk: bool,
    /// Octave raw 4-bit two's complement `-8..=+7` (`+0x18[14:11]`).
    pub oct: u8,
    /// Frequency Number Switch `0..=1023` (`+0x18[9:0]`).
    pub fns: u16,
    /// LFO Reset (`+0x1C` bit 15).
    pub lfore: bool,
    /// LFO Frequency `0..=31` (`+0x1C[14:10]`).
    pub lfof: u8,
    /// Pitch LFO Waveform `0..=3` (`+0x1C[9:8]`).
    pub plfows: u8,
    /// Pitch LFO Sensitivity `0..=7` (`+0x1C[7:5]`).
    pub plfos: u8,
    /// Amplitude LFO Waveform `0..=3` (`+0x1C[4:3]`).
    pub alfows: u8,
    /// Amplitude LFO Sensitivity `0..=7` (`+0x1C[2:0]`).
    pub alfos: u8,
    /// DSP Input Select `0..=15` (`+0x20[3:0]`).
    pub isel: u8,
    /// DSP Input Mix Level `0..=15` (`+0x20[7:4]`).
    pub imxl: u8,
    /// Direct Pan `0..=31` (`+0x24[4:0]`).
    pub dipan: u8,
    /// Direct Send Level `0..=15` (`+0x24[11:8]`).
    pub disdl: u8,
    /// Filter Resonance `0..=31` (`+0x28[4:0]`).
    pub q: u8,
    /// Low-Pass Filter Off / Bypass (`+0x28` bit 5: `1` = bypass resonant LPF completely).
    #[cfg_attr(feature = "serde", serde(default))]
    pub lpoff: bool,
    /// Total Level attenuation `0..=255` (`+0x28[15:8]`).
    pub tl: u8,
    /// Filter Cutoff Levels `FLV0..FLV4` (`+0x2C..+0x3C`, 13-bit `0..=0x1FFF`).
    pub flv: [u16; 5],
    /// Filter Attack Rate `0..=31` (`+0x40[12:8]`).
    pub far: u8,
    /// Filter Decay 1 Rate `0..=31` (`+0x40[4:0]`).
    pub fd1r: u8,
    /// Filter Decay 2 Rate `0..=31` (`+0x44[12:8]`).
    pub fd2r: u8,
    /// Filter Release Rate `0..=31` (`+0x44[4:0]`).
    pub frr: u8,

    // ---- Runtime synthesis state ----
    /// True while voice is active (producing audio).
    pub active: bool,
    /// Latched key-on state used to detect edges on global `KYONEX`.
    pub key_on_latched: bool,
    /// Monitor `LP` flag (set on loop wrap or end-of-sample, cleared on `0x2810` read or key-on).
    pub lp_flag: bool,
    /// True once playback has reached or passed `LSA` (used by `LPSLNK`).
    pub passed_lsa: bool,
    /// Current integer sample position relative to `SA`.
    pub sample_pos: u32,
    /// 18-bit fractional phase accumulator (`0..PHASE_ONE`).
    pub phase_frac: u32,
    /// Current 5-stage Amplitude EG phase.
    pub eg_state: EgState,
    /// Current Amplitude EG attenuation in `10.16` fixed-point (`0` = 0 dB .. `EG_MAX` = silent).
    pub eg_val: i32,
    /// Running Yamaha ADPCM decoder state.
    pub adpcm: AdpcmState,
    /// True once ADPCM `cur`/`next` samples have been primed after key-on.
    pub adpcm_primed: bool,
    /// True once ADPCM loop predictor state at `LSA` has been saved (`PCMS == 2`).
    pub adpcm_loop_saved: bool,
    /// Saved ADPCM predictor state just prior to decoding sample `LSA` (`PCMS == 2`).
    pub adpcm_loop_state: AdpcmState,
    /// Current decoded ADPCM sample `sample[sample_pos]`.
    pub adpcm_cur: i16,
    /// Lookahead decoded ADPCM sample `sample[adpcm_next_pos]`.
    pub adpcm_next: i16,
    /// Sample index corresponding to `adpcm_next`.
    pub adpcm_next_pos: u32,
    /// LFO fractional accumulator (`8.16`, upper byte = 8-bit `lfo_phase`).
    pub lfo_acc: u32,
    /// Deterministic 16-bit LFSR for LFO noise waveform (`WS == 3`).
    pub lfo_noise: u16,
    /// Deterministic 16-bit LFSR for channel white noise (`SSCTL == 1`).
    pub noise_lfsr: u16,
    /// Current 5-stage Filter EG phase.
    pub fe_state: FilterEgState,
    /// Current Filter EG cutoff level in `13.16` fixed-point (`0..=(0x1FFF << 16)`).
    pub fv_fixed: i32,
    /// 2-pole SVF band-pass delay state (`Q8` fixed-point).
    pub lpf_bp: i32,
    /// 2-pole SVF low-pass delay state (`Q8` fixed-point).
    pub lpf_lp: i32,
}

impl Default for Channel {
    fn default() -> Self {
        Self::new()
    }
}

impl Channel {
    /// Construct a silent, inactive channel with flat/open default filter cutoffs (`0x1FFF`)
    /// so unmodified PCM passes bit-clean when filter registers are not explicitly narrowed.
    pub const fn new() -> Self {
        Self {
            kyonb: false,
            ssctl: false,
            lpctl: false,
            pcms: 0,
            sa: 0,
            lsa: 0,
            lea: 0,
            ar: 0,
            d1r: 0,
            d2r: 0,
            rr: 0,
            dl: 0,
            krs: 15,
            lpslnk: false,
            oct: 0,
            fns: 0,
            lfore: false,
            lfof: 0,
            plfows: 0,
            plfos: 0,
            alfows: 0,
            alfos: 0,
            isel: 0,
            imxl: 0,
            dipan: 0,
            disdl: 0,
            q: 0,
            lpoff: false,
            tl: 0,
            flv: [FILTER_MAX_LEVEL; 5],
            far: 0,
            fd1r: 0,
            fd2r: 0,
            frr: 0,

            active: false,
            key_on_latched: false,
            lp_flag: false,
            passed_lsa: false,
            sample_pos: 0,
            phase_frac: 0,
            eg_state: EgState::Off,
            eg_val: EG_MAX,
            adpcm: AdpcmState::new(),
            adpcm_primed: false,
            adpcm_loop_saved: false,
            adpcm_loop_state: AdpcmState::new(),
            adpcm_cur: 0,
            adpcm_next: 0,
            adpcm_next_pos: 0,
            lfo_acc: 0,
            lfo_noise: 0xACE1,
            noise_lfsr: 0xBEEF,
            fe_state: FilterEgState::Hold,
            fv_fixed: (FILTER_MAX_LEVEL as i32) << 16,
            lpf_bp: 0,
            lpf_lp: 0,
        }
    }

    /// Reset channel registers and runtime synthesis state.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Signed 4-bit octave `-8..=+7`.
    #[inline]
    pub const fn signed_oct(&self) -> i32 {
        let raw = (self.oct & 0x0F) as i32;
        if raw >= 8 {
            raw - 16
        } else {
            raw
        }
    }

    /// Current 13-bit filter cutoff (`0..=0x1FFF`).
    #[inline]
    pub const fn current_fv(&self) -> u16 {
        let raw = self.fv_fixed >> 16;
        if raw < 0 {
            0
        } else if raw > FILTER_MAX_LEVEL as i32 {
            FILTER_MAX_LEVEL
        } else {
            raw as u16
        }
    }

    /// Current 13-bit EG monitor level (`0x0000` = loudest .. `0x1FFF` = silent).
    #[inline]
    pub const fn monitor_eg_13bit(&self) -> u16 {
        let raw = (self.eg_val >> 13) & 0x1FFF;
        raw as u16
    }

    /// Current 2-bit `SGC` monitor state.
    #[inline]
    pub const fn sgc_bits(&self) -> u8 {
        self.eg_state.sgc_bits()
    }

    /// Read a 16-bit channel register at intra-channel aligned offset (`0x00..=0x44`).
    pub fn read_reg(&self, reg_offset: u32) -> u16 {
        match reg_offset & 0x7C {
            0x00 => {
                // KYONEX always reads back 0.
                ((self.kyonb as u16) << 14)
                    | ((self.ssctl as u16) << 10)
                    | ((self.lpctl as u16) << 9)
                    | (u16::from(self.pcms & 3) << 7)
                    | (((self.sa >> 16) as u16) & 0x7F)
            }
            0x04 => (self.sa & 0xFFFF) as u16,
            0x08 => self.lsa,
            0x0C => self.lea,
            0x10 => {
                (u16::from(self.d2r & 0x1F) << 11)
                    | (u16::from(self.d1r & 0x1F) << 6)
                    | u16::from(self.ar & 0x1F)
            }
            0x14 => {
                ((self.lpslnk as u16) << 14)
                    | (u16::from(self.krs & 0x0F) << 10)
                    | (u16::from(self.dl & 0x1F) << 5)
                    | u16::from(self.rr & 0x1F)
            }
            0x18 => (u16::from(self.oct & 0x0F) << 11) | (self.fns & 0x03FF),
            0x1C => {
                ((self.lfore as u16) << 15)
                    | (u16::from(self.lfof & 0x1F) << 10)
                    | (u16::from(self.plfows & 3) << 8)
                    | (u16::from(self.plfos & 7) << 5)
                    | (u16::from(self.alfows & 3) << 3)
                    | u16::from(self.alfos & 7)
            }
            0x20 => (u16::from(self.imxl & 0x0F) << 4) | u16::from(self.isel & 0x0F),
            0x24 => (u16::from(self.disdl & 0x0F) << 8) | u16::from(self.dipan & 0x1F),
            0x28 => {
                (u16::from(self.tl) << 8)
                    | ((self.lpoff as u16) << 5)
                    | u16::from(self.q & 0x1F)
            }
            0x2C => self.flv[0] & FILTER_MAX_LEVEL,
            0x30 => self.flv[1] & FILTER_MAX_LEVEL,
            0x34 => self.flv[2] & FILTER_MAX_LEVEL,
            0x38 => self.flv[3] & FILTER_MAX_LEVEL,
            0x3C => self.flv[4] & FILTER_MAX_LEVEL,
            0x40 => (u16::from(self.far & 0x1F) << 8) | u16::from(self.fd1r & 0x1F),
            0x44 => (u16::from(self.fd2r & 0x1F) << 8) | u16::from(self.frr & 0x1F),
            _ => 0,
        }
    }

    /// Write a masked 16-bit channel register at intra-channel aligned offset (`0x00..=0x44`).
    ///
    /// Returns `true` if `KYONEX` (`+0x00` bit 15) was written as `1` (triggering global key-on/off).
    pub fn write_reg(&mut self, reg_offset: u32, val: u16, mask: u16) -> bool {
        let off = reg_offset & 0x7C;
        let cur = self.read_reg(off);
        let next = (cur & !mask) | (val & mask);

        match off {
            0x00 => {
                self.kyonb = (next & (1 << 14)) != 0;
                self.ssctl = (next & (1 << 10)) != 0;
                self.lpctl = (next & (1 << 9)) != 0;
                self.pcms = ((next >> 7) & 3) as u8;
                self.sa = (self.sa & 0x0000_FFFF) | (u32::from(next & 0x7F) << 16);
                ((val & mask) & (1 << 15)) != 0
            }
            0x04 => {
                self.sa = (self.sa & 0x007F_0000) | u32::from(next);
                false
            }
            0x08 => {
                self.lsa = next;
                false
            }
            0x0C => {
                self.lea = next;
                false
            }
            0x10 => {
                self.d2r = ((next >> 11) & 0x1F) as u8;
                self.d1r = ((next >> 6) & 0x1F) as u8;
                self.ar = (next & 0x1F) as u8;
                false
            }
            0x14 => {
                self.lpslnk = (next & (1 << 14)) != 0;
                self.krs = ((next >> 10) & 0x0F) as u8;
                self.dl = ((next >> 5) & 0x1F) as u8;
                self.rr = (next & 0x1F) as u8;
                false
            }
            0x18 => {
                self.oct = ((next >> 11) & 0x0F) as u8;
                self.fns = next & 0x03FF;
                false
            }
            0x1C => {
                self.lfore = (next & (1 << 15)) != 0;
                self.lfof = ((next >> 10) & 0x1F) as u8;
                self.plfows = ((next >> 8) & 3) as u8;
                self.plfos = ((next >> 5) & 7) as u8;
                self.alfows = ((next >> 3) & 3) as u8;
                self.alfos = (next & 7) as u8;
                if self.lfore {
                    self.lfo_acc = 0;
                }
                false
            }
            0x20 => {
                self.imxl = ((next >> 4) & 0x0F) as u8;
                self.isel = (next & 0x0F) as u8;
                false
            }
            0x24 => {
                self.disdl = ((next >> 8) & 0x0F) as u8;
                self.dipan = (next & 0x1F) as u8;
                false
            }
            0x28 => {
                self.tl = ((next >> 8) & 0xFF) as u8;
                self.lpoff = (next & 0x20) != 0;
                self.q = (next & 0x1F) as u8;
                false
            }
            0x2C => {
                self.flv[0] = next & FILTER_MAX_LEVEL;
                if !self.active {
                    self.fv_fixed = i32::from(self.flv[0]) << 16;
                }
                false
            }
            0x30 => {
                self.flv[1] = next & FILTER_MAX_LEVEL;
                false
            }
            0x34 => {
                self.flv[2] = next & FILTER_MAX_LEVEL;
                false
            }
            0x38 => {
                self.flv[3] = next & FILTER_MAX_LEVEL;
                false
            }
            0x3C => {
                self.flv[4] = next & FILTER_MAX_LEVEL;
                false
            }
            0x40 => {
                self.far = ((next >> 8) & 0x1F) as u8;
                self.fd1r = (next & 0x1F) as u8;
                false
            }
            0x44 => {
                self.fd2r = ((next >> 8) & 0x1F) as u8;
                self.frr = (next & 0x1F) as u8;
                false
            }
            _ => false,
        }
    }

    /// Apply a global `KYONEX` trigger to this channel based on its `KYONB` and latched state.
    pub fn apply_kyonex(&mut self) {
        if self.kyonb {
            if !self.key_on_latched || !self.active {
                self.key_on();
            }
        } else if self.key_on_latched {
            self.key_off();
        }
    }

    /// Start (key-on) this channel from sample `0`.
    pub fn key_on(&mut self) {
        self.active = true;
        self.key_on_latched = true;
        self.lp_flag = false;
        self.sample_pos = 0;
        self.phase_frac = 0;
        self.passed_lsa = self.lsa == 0;

        self.adpcm.reset();
        self.adpcm_primed = false;
        self.adpcm_loop_saved = false;
        self.adpcm_loop_state.reset();
        self.adpcm_cur = 0;
        self.adpcm_next = 0;
        self.adpcm_next_pos = 0;

        // Amplitude EG initialization
        let eff_ar = self.effective_rate(self.ar);
        if eff_ar >= 62 {
            self.eg_val = 0;
            if self.lpslnk && !self.passed_lsa {
                self.eg_state = EgState::Attack;
            } else {
                self.eg_state = EgState::Decay1;
            }
        } else {
            self.eg_val = EG_MAX;
            self.eg_state = EgState::Attack;
        }

        // Filter EG initialization
        self.fv_fixed = i32::from(self.flv[0]) << 16;
        self.fe_state = FilterEgState::Attack;
        self.lpf_bp = 0;
        self.lpf_lp = 0;

        if self.lfore {
            self.lfo_acc = 0;
        }
    }

    /// Release (key-off) this channel into the Release envelope phase.
    pub fn key_off(&mut self) {
        self.key_on_latched = false;
        if self.active && !matches!(self.eg_state, EgState::Release | EgState::Off) {
            self.eg_state = EgState::Release;
            self.fe_state = FilterEgState::Release;
        }
    }

    /// Compute the effective 6-bit EG rate (`0..=63`) applying `KRS` (`0..=14`, `15` = off).
    #[inline]
    fn effective_rate(&self, raw_rate: u8) -> usize {
        if raw_rate == 0 {
            return 0;
        }
        let base = i32::from(raw_rate) * 2;
        if self.krs == 15 {
            return base.clamp(0, 63) as usize;
        }
        // Key rate scaling shifts effective rate by octave + KRS offset.
        let oct = self.signed_oct();
        let fns_msb = i32::from((self.fns >> 9) & 1);
        let scaled = base + oct + fns_msb + i32::from(self.krs) * 2 - 14;
        scaled.clamp(1, 63) as usize
    }

    /// Step the 16-bit LFSR used for noise generation.
    #[inline]
    fn next_lfsr(state: &mut u16) -> u16 {
        let s = if *state == 0 { 0xACE1 } else { *state };
        let bit = ((s ^ (s >> 2) ^ (s >> 3) ^ (s >> 5)) & 1) << 15;
        let next = (s >> 1) | bit;
        *state = next;
        next
    }

    /// Step the per-channel LFO and return `(pitch_lfo_i8, amp_lfo_u8)`.
    #[inline]
    fn step_lfo(&mut self) -> (i32, u32) {
        if self.lfore {
            self.lfo_acc = 0;
            return (0, 0);
        }

        let prev_phase = (self.lfo_acc >> 16) as u8;
        let phase = prev_phase;

        let plfo = if self.plfos > 0 {
            match self.plfows & 3 {
                // 0: Sawtooth (-128..=+127)
                0 => i32::from(phase) - 128,
                // 1: Square (+127 / -128)
                1 => {
                    if phase < 128 {
                        127
                    } else {
                        -128
                    }
                }
                // 2: Triangle (0 -> +127 -> 0 -> -128 -> 0)
                2 => {
                    if phase < 64 {
                        i32::from(phase) * 2
                    } else if phase < 192 {
                        255 - i32::from(phase) * 2
                    } else {
                        (i32::from(phase) - 256) * 2
                    }
                }
                // 3: Noise
                _ => i32::from((self.lfo_noise & 0xFF) as i8),
            }
        } else {
            0
        };

        let alfo = if self.alfos > 0 {
            match self.alfows & 3 {
                // 0: Sawtooth (0..=255)
                0 => u32::from(phase),
                // 1: Square (0 / 255)
                1 => {
                    if phase < 128 {
                        0
                    } else {
                        255
                    }
                }
                // 2: Triangle (0 -> 254 -> 0)
                2 => {
                    if phase < 128 {
                        u32::from(phase) << 1
                    } else {
                        u32::from(255 - phase) << 1
                    }
                }
                // 3: Noise
                _ => u32::from(self.lfo_noise & 0xFF),
            }
        } else {
            0
        };

        let inc = LFO_PHASE_INC[(self.lfof & 0x1F) as usize];
        self.lfo_acc = self.lfo_acc.wrapping_add(inc) & 0x00FF_FFFF;
        let new_phase = (self.lfo_acc >> 16) as u8;
        if new_phase != prev_phase {
            let _ = Self::next_lfsr(&mut self.lfo_noise);
        }

        (plfo, alfo)
    }

    /// Compute the 18-bit fractional phase step per sample including pitch LFO modulation.
    #[inline]
    fn phase_step(&self, plfo: i32) -> u32 {
        let mut eff_fns = 1024i32 + i32::from(self.fns & 0x03FF);
        if self.plfos > 0 && !self.lfore {
            let delta = (plfo << self.plfos) >> 6;
            eff_fns = (eff_fns + delta).max(1);
        }
        let base = (eff_fns as u32) << 8; // 1024 << 8 == 1 << 18 == PHASE_ONE
        let oct = self.signed_oct();
        if oct >= 0 {
            base << (oct as u32)
        } else {
            (base >> ((-oct) as u32)).max(1)
        }
    }

    /// Fetch a raw PCM16 or PCM8 sample at `idx` from 2 MiB Wave RAM.
    #[inline]
    fn read_pcm_sample(&self, wave_ram: &[u8], idx: u32) -> i32 {
        let sa = self.sa as usize;
        match SampleFormat::from_bits(self.pcms) {
            SampleFormat::Pcm16 => {
                let addr = (sa + ((idx as usize) << 1)) & AICA_RAM_MASK;
                let lo = wave_ram[addr];
                let hi = wave_ram[(addr + 1) & AICA_RAM_MASK];
                i32::from(i16::from_le_bytes([lo, hi]))
            }
            SampleFormat::Pcm8 => {
                let addr = (sa + (idx as usize)) & AICA_RAM_MASK;
                i32::from(wave_ram[addr] as i8) << 8
            }
            SampleFormat::Adpcm | SampleFormat::AdpcmStream => 0,
        }
    }

    /// Read the 4-bit Yamaha ADPCM nibble at sample index `idx` from Wave RAM.
    #[inline]
    fn read_adpcm_nibble(&self, wave_ram: &[u8], idx: u32) -> u8 {
        let addr = ((self.sa as usize) + ((idx as usize) >> 1)) & AICA_RAM_MASK;
        let byte = wave_ram[addr];
        if (idx & 1) == 0 {
            byte & 0x0F
        } else {
            byte >> 4
        }
    }

    /// Decode the ADPCM nibble at `idx`, saving loop predictor state before `LSA` when `PCMS == 2`.
    #[inline]
    fn decode_adpcm_sample(&mut self, wave_ram: &[u8], idx: u32) -> i16 {
        if self.pcms == 2 && !self.adpcm_loop_saved && idx == u32::from(self.lsa) {
            self.adpcm_loop_state = self.adpcm;
            self.adpcm_loop_saved = true;
        }
        let nib = self.read_adpcm_nibble(wave_ram, idx);
        self.adpcm.decode_nibble(nib)
    }

    /// Advance an ADPCM lookahead index by 1 sample, handling loop wrap & predictor restore.
    fn decode_next_adpcm(&mut self, wave_ram: &[u8], prev_idx: u32) -> (u32, i16) {
        let unbounded_stream = self.pcms == 3 && self.lea == 0;
        if unbounded_stream {
            let max_nibbles = (AICA_RAM_MASK as u32 + 1) * 2;
            let next_idx = (prev_idx + 1) & (max_nibbles - 1);
            let s = self.decode_adpcm_sample(wave_ram, next_idx);
            return (next_idx, s);
        }

        let next_idx = prev_idx + 1;
        if next_idx < u32::from(self.lea) {
            let s = self.decode_adpcm_sample(wave_ram, next_idx);
            (next_idx, s)
        } else if self.lpctl && self.lea > self.lsa {
            let wrap_idx = u32::from(self.lsa);
            if self.pcms == 2 && self.adpcm_loop_saved {
                self.adpcm = self.adpcm_loop_state;
            }
            let s = self.decode_adpcm_sample(wave_ram, wrap_idx);
            (wrap_idx, s)
        } else {
            // One-shot tail: hold final sample cleanly.
            (prev_idx, self.adpcm_next)
        }
    }

    /// Prime the ADPCM `cur` and `next` samples on the first rendered sample after key-on.
    fn prime_adpcm(&mut self, wave_ram: &[u8]) {
        self.adpcm_primed = true;
        self.adpcm_cur = self.decode_adpcm_sample(wave_ram, 0);
        self.adpcm_next = self.adpcm_cur;
        let (next_pos, next_val) = self.decode_next_adpcm(wave_ram, 0);
        self.adpcm_next_pos = next_pos;
        self.adpcm_next = next_val;
    }

    /// Advance the 5-stage Amplitude Envelope Generator by one sample.
    #[inline]
    fn step_eg(&mut self) {
        match self.eg_state {
            EgState::Attack => {
                if self.eg_val > 0 {
                    let eff = self.effective_rate(self.ar);
                    if eff >= 62 {
                        self.eg_val = 0;
                    } else if eff > 0 {
                        // Exponential-like attack curve with guaranteed floor so it always reaches 0.
                        let base_step = EG_ATTACK_STEP[eff];
                        let shaped = (((i64::from(self.eg_val) * i64::from(base_step))
                            / i64::from(EG_MAX)) as i32)
                            .max(base_step >> 2)
                            .max(1);
                        self.eg_val = (self.eg_val - shaped).max(0);
                    }
                }
                if self.eg_val == 0 && (!self.lpslnk || self.passed_lsa) {
                    self.eg_state = EgState::Decay1;
                }
            }
            EgState::Decay1 => {
                let dl_target = (i32::from(self.dl & 0x1F) << 5) << 16;
                if self.eg_val >= dl_target {
                    self.eg_state = EgState::Decay2;
                } else {
                    let eff = self.effective_rate(self.d1r);
                    if eff > 0 {
                        self.eg_val = (self.eg_val + EG_DECAY_STEP[eff]).min(EG_MAX);
                    }
                    if self.eg_val >= dl_target {
                        self.eg_state = EgState::Decay2;
                    }
                }
            }
            EgState::Decay2 => {
                let eff = self.effective_rate(self.d2r);
                if eff > 0 {
                    self.eg_val = (self.eg_val + EG_DECAY_STEP[eff]).min(EG_MAX);
                }
            }
            EgState::Release => {
                let eff = self.effective_rate(self.rr);
                if eff > 0 {
                    self.eg_val = (self.eg_val + EG_DECAY_STEP[eff]).min(EG_MAX);
                }
                if self.eg_val >= EG_MAX {
                    self.eg_val = EG_MAX;
                    self.eg_state = EgState::Off;
                    self.active = false;
                }
            }
            EgState::Off => {
                self.eg_val = EG_MAX;
                self.active = false;
            }
        }
    }

    /// Move `fv_fixed` toward `target` at rate `rate` (`0..=31`). Returns `true` when reached.
    #[inline]
    fn move_fv_toward(&mut self, target_level: u16, rate: u8) -> bool {
        let target = i32::from(target_level & FILTER_MAX_LEVEL) << 16;
        if self.fv_fixed == target {
            return true;
        }
        let step = FILTER_RATE_STEP[(rate & 0x1F) as usize];
        if step == 0 {
            return false;
        }
        if self.fv_fixed < target {
            self.fv_fixed = (self.fv_fixed + step).min(target);
        } else {
            self.fv_fixed = (self.fv_fixed - step).max(target);
        }
        self.fv_fixed == target
    }

    /// Advance the 5-stage Resonant Low-Pass Filter Envelope (`FLV0..FLV4`).
    #[inline]
    fn step_filter_eg(&mut self) {
        match self.fe_state {
            FilterEgState::Attack => {
                if self.move_fv_toward(self.flv[1], self.far) {
                    self.fe_state = FilterEgState::Decay1;
                }
            }
            FilterEgState::Decay1 => {
                if self.move_fv_toward(self.flv[2], self.fd1r) {
                    self.fe_state = FilterEgState::Decay2;
                }
            }
            FilterEgState::Decay2 => {
                if self.move_fv_toward(self.flv[3], self.fd2r) {
                    self.fe_state = FilterEgState::Hold;
                }
            }
            FilterEgState::Release => {
                let _ = self.move_fv_toward(self.flv[4], self.frr);
            }
            FilterEgState::Hold => {}
        }
    }

    /// Apply the 2-pole resonant State-Variable Low-Pass Filter (2x oversampled for stability).
    ///
    /// Cleanly bypassed when `LPOFF` (`+0x28` bit 5) is set or when flat/open (`Q == 0` and
    /// cutoff `>= 0x1FF8`) so unmodified PCM passes bit-clean.
    #[inline]
    fn apply_lpf(&mut self, sample: i32) -> i32 {
        if self.lpoff {
            return sample;
        }
        let fv = self.current_fv();
        if self.q == 0 && fv >= FILTER_BYPASS_THRESHOLD {
            return sample;
        }

        let f = i64::from(filter_freq_coeff(fv));
        let q_damp = i64::from(FILTER_DAMP_LUT[(self.q & 0x1F) as usize]);

        // Work in Q8 sub-sample precision (sample << 8) to avoid low-cutoff quantization stall.
        let input = i64::from(sample) << 8;
        let mut bp = i64::from(self.lpf_bp);
        let mut lp = i64::from(self.lpf_lp);
        const STATE_CLAMP: i64 = 32768 * 4 * 256;

        // 2x oversampled SVF ticks guarantee unconditional stability & accurate high cutoffs.
        for _ in 0..2 {
            let hp = input - lp - ((q_damp * bp) >> 15);
            bp = (bp + ((f * hp) >> 15)).clamp(-STATE_CLAMP, STATE_CLAMP);
            lp = (lp + ((f * bp) >> 15)).clamp(-STATE_CLAMP, STATE_CLAMP);
        }

        self.lpf_bp = bp as i32;
        self.lpf_lp = lp as i32;
        (lp >> 8).clamp(-32768, 32767) as i32
    }

    /// Render one `44.1 kHz` sample for this channel and advance phase, EG, LFO, and filter.
    ///
    /// Returns the post-EG, post-TL, post-ALFO, post-LPF 16-bit signed sample (`i32` in
    /// `-32768..=32767`), or `0` if the channel is inactive.
    pub fn step_sample(&mut self, wave_ram: &[u8]) -> i32 {
        if !self.active {
            return 0;
        }

        let (plfo, alfo) = self.step_lfo();
        let format = SampleFormat::from_bits(self.pcms);

        // 1. Sample fetch + linear interpolation
        let raw_sample: i32 = if self.ssctl {
            // Deterministic LFSR White Noise source.
            i32::from(Self::next_lfsr(&mut self.noise_lfsr) as i16)
        } else {
            match format {
                SampleFormat::Pcm16 | SampleFormat::Pcm8 => {
                    let s0 = self.read_pcm_sample(wave_ram, self.sample_pos);
                    if self.phase_frac == 0 {
                        s0
                    } else {
                        let next_pos = if self.sample_pos + 1 < u32::from(self.lea) {
                            self.sample_pos + 1
                        } else if self.lpctl && self.lea > self.lsa {
                            u32::from(self.lsa)
                        } else {
                            self.sample_pos
                        };
                        let s1 = self.read_pcm_sample(wave_ram, next_pos);
                        s0 + (((i64::from(s1 - s0) * i64::from(self.phase_frac)) >> PHASE_FRAC_BITS)
                            as i32)
                    }
                }
                SampleFormat::Adpcm | SampleFormat::AdpcmStream => {
                    if !self.adpcm_primed {
                        self.prime_adpcm(wave_ram);
                    }
                    let s0 = i32::from(self.adpcm_cur);
                    if self.phase_frac == 0 {
                        s0
                    } else {
                        let s1 = i32::from(self.adpcm_next);
                        s0 + (((i64::from(s1 - s0) * i64::from(self.phase_frac)) >> PHASE_FRAC_BITS)
                            as i32)
                    }
                }
            }
        };

        // 2. Resonant 2-pole low-pass filter (bypassed bit-clean when flat/open)
        let filtered = self.apply_lpf(raw_sample);

        // 3. Amplitude attenuation: EG (10-bit) + TL (8-bit << 2) + ALFO
        let eg_atten = ((self.eg_val >> 16) as u32).min(1023);
        let tl_atten = u32::from(self.tl) << 2;
        let alfo_atten = if self.alfos > 0 && !self.lfore {
            (alfo << 2) >> (7 - self.alfos)
        } else {
            0
        };
        let total_atten = (eg_atten + tl_atten + alfo_atten).min(1023) as usize;
        let gain = i32::from(DB_TO_LINEAR_LUT[total_atten]);
        let output = ((filtered * gain) >> 15).clamp(-32768, 32767);

        // 4. Advance sample phase (and ADPCM decoder / loop wrap / one-shot stop)
        if !self.ssctl {
            let step = self.phase_step(plfo);
            let total_frac = self.phase_frac + step;
            let advance = total_frac >> PHASE_FRAC_BITS;
            self.phase_frac = total_frac & PHASE_FRAC_MASK;

            match format {
                SampleFormat::Pcm16 | SampleFormat::Pcm8 => {
                    if advance > 0 {
                        let next = self.sample_pos + advance;
                        let lea = u32::from(self.lea);
                        let lsa = u32::from(self.lsa);
                        if next >= lsa {
                            self.passed_lsa = true;
                        }
                        if next >= lea {
                            self.lp_flag = true;
                            if self.lpctl && lea > lsa {
                                let loop_len = lea - lsa;
                                self.sample_pos = lsa + ((next - lea) % loop_len);
                            } else {
                                self.sample_pos = lea;
                                self.active = false;
                                self.eg_state = EgState::Off;
                                self.eg_val = EG_MAX;
                            }
                        } else {
                            self.sample_pos = next;
                        }
                    }
                }
                SampleFormat::Adpcm | SampleFormat::AdpcmStream => {
                    let unbounded_stream = self.pcms == 3 && self.lea == 0;
                    let lea = u32::from(self.lea);
                    let lsa = u32::from(self.lsa);
                    let max_nibbles = (AICA_RAM_MASK as u32 + 1) * 2;
                    for _ in 0..advance {
                        if !self.active {
                            break;
                        }
                        self.adpcm_cur = self.adpcm_next;
                        if unbounded_stream {
                            self.sample_pos = (self.sample_pos + 1) & (max_nibbles - 1);
                            if self.sample_pos >= lsa {
                                self.passed_lsa = true;
                            }
                        } else if self.sample_pos + 1 >= lea {
                            self.lp_flag = true;
                            self.passed_lsa = true;
                            if self.lpctl && lea > lsa {
                                self.sample_pos = lsa;
                            } else {
                                self.sample_pos = lea;
                                self.active = false;
                                self.eg_state = EgState::Off;
                                self.eg_val = EG_MAX;
                                break;
                            }
                        } else {
                            self.sample_pos += 1;
                            if self.sample_pos >= lsa {
                                self.passed_lsa = true;
                            }
                        }

                        let (next_pos, next_val) =
                            self.decode_next_adpcm(wave_ram, self.adpcm_next_pos);
                        self.adpcm_next_pos = next_pos;
                        self.adpcm_next = next_val;
                    }
                }
            }
        }

        // 5. Advance Amplitude EG and Filter EG
        if self.active {
            self.step_eg();
            self.step_filter_eg();
        }

        output
    }
}
