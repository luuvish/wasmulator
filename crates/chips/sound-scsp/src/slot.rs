// SPDX-License-Identifier: MIT
//! 32-Slot Yamaha YMF292-F SCSP FM/PCM Synthesizer Engine (`0x100000..=0x1003FF`,
//! `0x20` bytes per slot).
//!
//! Implements all Sega Saturn SCSP per-slot synthesis stages with zero dynamic dispatch
//! and deterministic `no_std` fixed-point arithmetic:
//! - Sample formats (`PCM8B`): 16-bit big-endian signed PCM, 8-bit signed PCM, deterministic
//!   LFSR noise (`SSCTL = 1`), zero source (`SSCTL = 2`), and sign/bit inversion (`SBCTL`).
//! - 4 Loop modes (`LPCTL`): Off (one-shot), Normal forward loop, Reverse loop, and
//!   Alternating (ping-pong) loop across `SA`/`LSA`/`LEA`.
//! - Pitch/octave (`OCT` signed `-8..=+7`, `FNS` 10-bit) 18-bit fractional phase accumulator
//!   with exact linear sample interpolation.
//! - Inter-slot FM Phase Modulation (`MDL` 4-bit depth, `MDXSL`/`MDYSL` 6-bit indices into
//!   the 64-entry `SOUS` Sound Stack ring buffer, plus `STWINH` stack write inhibit).
//! - 4-stage ADSR Envelope Generator (`AR`, `D1R`, `D2R`, `RR`, `DL`, `KRS`, `LPSLNK`,
//!   `EGHOLD`, `SDIR` EG/TL bypass, `TL`) evaluated via the 1024-entry dB-to-linear LUT.
//! - Per-slot LFO (`LFORE`, `LFOF`, `PLFOWS`/`PLFOS`, `ALFOWS`/`ALFOS` — Saw, Square,
//!   Triangle, Noise).
//! - Direct stereo mix (`DISDL`/`DIPAN`), DSP `MIXS` send (`ISEL`/`IMXL`), and DSP effect
//!   return (`EFSDL`/`EFPAN` on slots `0..15` for `EFREG[0..15]` and slots `16..17` for
//!   external CD-DA `EXTS[0..1]`).

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::tables::{DB_TO_LINEAR_LUT, EG_ATTACK_STEP, EG_DECAY_STEP, EG_MAX, LFO_PHASE_INC};
use crate::{SCSP_RAM_MASK, SCSP_SOUS_SIZE};

/// Fixed-point fractional bits for the sample phase accumulator (`18` bits -> exact at `OCT = -8`).
const PHASE_FRAC_BITS: u32 = 18;
/// One full sample in fixed-point phase units (`1 << 18`).
const PHASE_ONE: u32 = 1 << PHASE_FRAC_BITS;
/// Fractional mask (`(1 << 18) - 1`).
const PHASE_FRAC_MASK: u32 = PHASE_ONE - 1;

/// Sound source selected by slot `SSCTL` (`+0x00` bits `8:7`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum SoundSource {
    /// Sound RAM PCM waveform (8-bit or 16-bit big-endian signed).
    Pcm = 0,
    /// Internal deterministic LFSR white noise generator.
    Noise = 1,
    /// Constant zero (silence).
    Zero = 2,
}

impl SoundSource {
    /// Decode 2-bit `SSCTL` field into a [`SoundSource`].
    #[inline]
    pub const fn from_bits(bits: u8) -> Self {
        match bits & 3 {
            0 => Self::Pcm,
            1 => Self::Noise,
            _ => Self::Zero,
        }
    }
}

/// Loop mode selected by slot `LPCTL` (`+0x00` bits `6:5`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum LoopMode {
    /// One-shot playback from `0` to `LEA`, stopping when `LEA` is reached.
    Off = 0,
    /// Normal forward loop: `0 -> LEA`, then `LSA -> LEA` repeating forward.
    Normal = 1,
    /// Reverse loop: forward lead-in `0 -> LSA`, then `LEA-1 -> LSA` repeating backward.
    Reverse = 2,
    /// Alternating (ping-pong) loop: bounces cleanly between `LSA` and `LEA`.
    Alternating = 3,
}

impl LoopMode {
    /// Decode 2-bit `LPCTL` field into a [`LoopMode`].
    #[inline]
    pub const fn from_bits(bits: u8) -> Self {
        match bits & 3 {
            0 => Self::Off,
            1 => Self::Normal,
            2 => Self::Reverse,
            _ => Self::Alternating,
        }
    }
}

/// 4-stage ADSR Amplitude Envelope Generator phase (plus `Off`).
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

/// Compute the 6-bit `MDXSL`/`MDYSL` Sound Stack offset so `carrier_slot` reads
/// `modulator_slot`'s output from the 64-entry `SOUS` ring buffer.
///
/// - `prev_sample == false`: selects the most recently written output of `modulator_slot`
///   (same sample if `modulator_slot < carrier_slot`, or `t - 1` if `modulator_slot >= carrier_slot`,
///   giving `0x20` for self-feedback).
/// - `prev_sample == true`: selects one sample earlier (`t - 1` if `modulator_slot < carrier_slot`,
///   or `t - 2` if `modulator_slot >= carrier_slot`, giving `0x00` for self-feedback).
#[inline]
pub const fn mdxsl_for_slot(carrier_slot: usize, modulator_slot: usize, prev_sample: bool) -> u8 {
    let car = (carrier_slot & 31) as isize;
    let mod_s = (modulator_slot & 31) as isize;
    let base: isize = if mod_s < car {
        // Modulator already ran in the current sample -> offset in 33..=63 (latest) or 1..=31 (prev).
        if prev_sample {
            32 - (car - mod_s)
        } else {
            64 - (car - mod_s)
        }
    } else {
        // Modulator is self or later -> latest is previous sample (32 + diff), older is (diff).
        if prev_sample {
            mod_s - car
        } else {
            32 + (mod_s - car)
        }
    };
    (base & 63) as u8
}

/// Complete state for one of the 32 Yamaha YMF292-F SCSP sound slots.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct Slot {
    // ---- Memory-mapped register fields (`+0x00..=+0x16`) ----
    /// Key-On Bit (`+0x00` bit 11; applied globally on `KYONEX`).
    pub kyonb: bool,
    /// Sign/Bit inversion control (`+0x00` bits `10:9`: `0=normal, 1=inv 14:0, 2=inv sign, 3=inv all`).
    pub sbctl: u8,
    /// Sound Source Control (`+0x00` bits `8:7`: `0=PCM, 1=Noise, 2/3=Zero`).
    pub ssctl: u8,
    /// Loop Control (`+0x00` bits `6:5`: `0=Off, 1=Normal, 2=Reverse, 3=Alternating`).
    pub lpctl: u8,
    /// 8-bit PCM select (`+0x00` bit 4: `false` = 16-bit BE signed PCM, `true` = 8-bit signed PCM).
    pub pcm8b: bool,
    /// 20-bit Sound RAM start byte address (`+0x00[3:0] << 16 | +0x02[15:0]`).
    pub sa: u32,
    /// Loop Start Address in samples relative to `SA` (`+0x04`).
    pub lsa: u16,
    /// Loop End Address in samples relative to `SA` (`+0x06`).
    pub lea: u16,
    /// Attack Rate `0..=31` (`+0x08[4:0]`).
    pub ar: u8,
    /// Envelope Generator Hold during Attack (`+0x08` bit 5).
    pub eghold: bool,
    /// Decay 1 Rate `0..=31` (`+0x08[10:6]`).
    pub d1r: u8,
    /// Decay 2 Rate `0..=31` (`+0x08[15:11]`).
    pub d2r: u8,
    /// Release Rate `0..=31` (`+0x0A[4:0]`).
    pub rr: u8,
    /// Decay Level `0..=31` (`+0x0A[9:5]`).
    pub dl: u8,
    /// Key Rate Scaling `0..=15`, `15` = disabled (`+0x0A[13:10]`).
    pub krs: u8,
    /// Loop Start Link (`+0x0A` bit 14: holds Attack until `LSA` is reached).
    pub lpslnk: bool,
    /// Stack Write Inhibit (`+0x0C` bit 9: inhibits writing this slot's output to `SOUS`).
    pub stwinh: bool,
    /// Sound Direct / EG+TL Bypass (`+0x0C` bit 8: bypasses EG, `TL`, and `ALFO` at 0 dB).
    pub sdir: bool,
    /// Total Level attenuation `0..=255` (`+0x0C[7:0]`).
    pub tl: u8,
    /// FM Modulation Level `0..=15` (`+0x0E[15:12]`, `0` = FM disabled).
    pub mdl: u8,
    /// FM X Modulation Input Select `0..=63` (`+0x0E[11:6]`, indexes `SOUS` ring buffer).
    pub mdxsl: u8,
    /// FM Y Modulation Input Select `0..=63` (`+0x0E[5:0]`, indexes `SOUS` ring buffer).
    pub mdysl: u8,
    /// Octave raw 4-bit two's complement `-8..=+7` (`+0x10[14:11]`).
    pub oct: u8,
    /// Frequency Number Switch `0..=1023` (`+0x10[9:0]`).
    pub fns: u16,
    /// LFO Reset (`+0x12` bit 15).
    pub lfore: bool,
    /// LFO Frequency `0..=31` (`+0x12[14:10]`).
    pub lfof: u8,
    /// Pitch LFO Waveform `0..=3` (`+0x12[9:8]`: `0=Saw, 1=Square, 2=Tri, 3=Noise`).
    pub plfows: u8,
    /// Pitch LFO Sensitivity `0..=7` (`+0x12[7:5]`).
    pub plfos: u8,
    /// Amplitude LFO Waveform `0..=3` (`+0x12[4:3]`: `0=Saw, 1=Square, 2=Tri, 3=Noise`).
    pub alfows: u8,
    /// Amplitude LFO Sensitivity `0..=7` (`+0x12[2:0]`).
    pub alfos: u8,
    /// DSP Input Select `0..=15` (`+0x14[6:3]`, selects `MIXS[0..15]`).
    pub isel: u8,
    /// DSP Input Mixing Level `0..=7` (`+0x14[2:0]`, 3-bit send level).
    pub imxl: u8,
    /// Direct Send Level `0..=7` (`+0x16[15:13]`, 3-bit send level).
    pub disdl: u8,
    /// Direct Pan `0..=31` (`+0x16[12:8]`).
    pub dipan: u8,
    /// Effect Return Send Level `0..=7` (`+0x16[7:5]`, slots `0..15`=`EFREG`, `16..17`=`EXTS`).
    pub efsdl: u8,
    /// Effect Return Pan `0..=31` (`+0x16[4:0]`, slots `0..15`=`EFREG`, `16..17`=`EXTS`).
    pub efpan: u8,

    // ---- Runtime synthesis state ----
    /// True while slot is active (producing audio).
    pub active: bool,
    /// Latched key-on state used to detect edges on global `KYONEX`.
    pub key_on_latched: bool,
    /// True once playback has reached or passed `LSA` (used by `LPSLNK` and Reverse/FM).
    pub passed_lsa: bool,
    /// True when playing in reverse direction (for `LPCTL = 2` Reverse and `LPCTL = 3` Alternating).
    pub backward: bool,
    /// Current integer sample position relative to `SA`.
    pub sample_pos: u32,
    /// 18-bit fractional phase accumulator (`0..PHASE_ONE`).
    pub phase_frac: u32,
    /// Current ADSR Amplitude EG phase.
    pub eg_state: EgState,
    /// Current Amplitude EG attenuation in `10.16` fixed-point (`0` = 0 dB .. `EG_MAX` = silent).
    pub eg_val: i32,
    /// LFO fractional accumulator (`8.16`, upper byte = 8-bit `lfo_phase`).
    pub lfo_acc: u32,
    /// Deterministic 16-bit LFSR for LFO noise waveform (`WS == 3`).
    pub lfo_noise: u16,
    /// Deterministic 16-bit LFSR for slot white noise (`SSCTL == 1`).
    pub noise_lfsr: u16,
}

impl Default for Slot {
    fn default() -> Self {
        Self::new()
    }
}

impl Slot {
    /// Construct a freshly reset, silent SCSP slot.
    pub const fn new() -> Self {
        Self {
            kyonb: false,
            sbctl: 0,
            ssctl: 0,
            lpctl: 0,
            pcm8b: false,
            sa: 0,
            lsa: 0,
            lea: 0,
            ar: 0,
            eghold: false,
            d1r: 0,
            d2r: 0,
            rr: 0,
            dl: 0,
            krs: 15,
            lpslnk: false,
            stwinh: false,
            sdir: false,
            tl: 0,
            mdl: 0,
            mdxsl: 0,
            mdysl: 0,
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
            disdl: 0,
            dipan: 0,
            efsdl: 0,
            efpan: 0,

            active: false,
            key_on_latched: false,
            passed_lsa: false,
            backward: false,
            sample_pos: 0,
            phase_frac: 0,
            eg_state: EgState::Off,
            eg_val: EG_MAX,
            lfo_acc: 0,
            lfo_noise: 0xACE1,
            noise_lfsr: 0xBEEF,
        }
    }

    /// Reset all slot registers and runtime synthesis state.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Decoded [`SoundSource`] (`SSCTL`).
    #[inline]
    pub const fn sound_source(&self) -> SoundSource {
        SoundSource::from_bits(self.ssctl)
    }

    /// Decoded [`LoopMode`] (`LPCTL`).
    #[inline]
    pub const fn loop_mode(&self) -> LoopMode {
        LoopMode::from_bits(self.lpctl)
    }

    /// Returns `true` when Sound Direct (`SDIR` / EG+TL bypass) is enabled.
    #[inline]
    pub const fn is_eg_bypassed(&self) -> bool {
        self.sdir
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

    /// Current 2-bit `SGC` monitor state (`0=Attack, 1=Decay1, 2=Decay2, 3=Release/Off`).
    #[inline]
    pub const fn sgc_bits(&self) -> u8 {
        self.eg_state.sgc_bits()
    }

    /// Current 4-bit `CA` monitor value (upper 4 bits of 16-bit sample position: `CA[15:12]`).
    #[inline]
    pub const fn monitor_ca_4bit(&self) -> u8 {
        ((self.sample_pos >> 12) & 0x0F) as u8
    }

    /// Current 5-bit `EG` monitor attenuation (`0` = 0 dB max .. `31` = silent).
    #[inline]
    pub const fn monitor_eg_5bit(&self) -> u8 {
        let atten = if self.eghold && matches!(self.eg_state, EgState::Attack) {
            0
        } else {
            (self.eg_val >> 16) & 0x3FF
        };
        ((atten >> 5) & 0x1F) as u8
    }

    /// Read a 16-bit slot register at intra-slot even offset (`0x00..=0x1E`).
    pub fn read_reg(&self, reg_offset: u32) -> u16 {
        match reg_offset & 0x1E {
            0x00 => {
                // KYONEX (bit 12) always reads back 0.
                ((self.kyonb as u16) << 11)
                    | (u16::from(self.sbctl & 3) << 9)
                    | (u16::from(self.ssctl & 3) << 7)
                    | (u16::from(self.lpctl & 3) << 5)
                    | ((self.pcm8b as u16) << 4)
                    | (((self.sa >> 16) as u16) & 0x0F)
            }
            0x02 => (self.sa & 0xFFFF) as u16,
            0x04 => self.lsa,
            0x06 => self.lea,
            0x08 => {
                (u16::from(self.d2r & 0x1F) << 11)
                    | (u16::from(self.d1r & 0x1F) << 6)
                    | ((self.eghold as u16) << 5)
                    | u16::from(self.ar & 0x1F)
            }
            0x0A => {
                ((self.lpslnk as u16) << 14)
                    | (u16::from(self.krs & 0x0F) << 10)
                    | (u16::from(self.dl & 0x1F) << 5)
                    | u16::from(self.rr & 0x1F)
            }
            0x0C => ((self.stwinh as u16) << 9) | ((self.sdir as u16) << 8) | u16::from(self.tl),
            0x0E => {
                (u16::from(self.mdl & 0x0F) << 12)
                    | (u16::from(self.mdxsl & 0x3F) << 6)
                    | u16::from(self.mdysl & 0x3F)
            }
            0x10 => (u16::from(self.oct & 0x0F) << 11) | (self.fns & 0x03FF),
            0x12 => {
                ((self.lfore as u16) << 15)
                    | (u16::from(self.lfof & 0x1F) << 10)
                    | (u16::from(self.plfows & 3) << 8)
                    | (u16::from(self.plfos & 7) << 5)
                    | (u16::from(self.alfows & 3) << 3)
                    | u16::from(self.alfos & 7)
            }
            0x14 => (u16::from(self.isel & 0x0F) << 3) | u16::from(self.imxl & 0x07),
            0x16 => {
                (u16::from(self.disdl & 0x07) << 13)
                    | (u16::from(self.dipan & 0x1F) << 8)
                    | (u16::from(self.efsdl & 0x07) << 5)
                    | u16::from(self.efpan & 0x1F)
            }
            _ => 0,
        }
    }

    /// Write a masked 16-bit slot register at intra-slot even offset (`0x00..=0x1E`).
    ///
    /// Returns `true` if `KYONEX` (`+0x00` bit 12) was written as `1` (triggering global key-on/off).
    pub fn write_reg(&mut self, reg_offset: u32, val: u16, mask: u16) -> bool {
        let off = reg_offset & 0x1E;
        let cur = self.read_reg(off);
        let next = (cur & !mask) | (val & mask);

        match off {
            0x00 => {
                self.kyonb = (next & (1 << 11)) != 0;
                self.sbctl = ((next >> 9) & 3) as u8;
                self.ssctl = ((next >> 7) & 3) as u8;
                self.lpctl = ((next >> 5) & 3) as u8;
                self.pcm8b = (next & (1 << 4)) != 0;
                self.sa = (self.sa & 0x0000_FFFF) | (u32::from(next & 0x0F) << 16);
                ((val & mask) & (1 << 12)) != 0
            }
            0x02 => {
                self.sa = (self.sa & 0x000F_0000) | u32::from(next);
                false
            }
            0x04 => {
                self.lsa = next;
                false
            }
            0x06 => {
                self.lea = next;
                false
            }
            0x08 => {
                self.d2r = ((next >> 11) & 0x1F) as u8;
                self.d1r = ((next >> 6) & 0x1F) as u8;
                self.eghold = (next & (1 << 5)) != 0;
                self.ar = (next & 0x1F) as u8;
                false
            }
            0x0A => {
                self.lpslnk = (next & (1 << 14)) != 0;
                self.krs = ((next >> 10) & 0x0F) as u8;
                self.dl = ((next >> 5) & 0x1F) as u8;
                self.rr = (next & 0x1F) as u8;
                false
            }
            0x0C => {
                self.stwinh = (next & (1 << 9)) != 0;
                self.sdir = (next & (1 << 8)) != 0;
                self.tl = (next & 0xFF) as u8;
                false
            }
            0x0E => {
                self.mdl = ((next >> 12) & 0x0F) as u8;
                self.mdxsl = ((next >> 6) & 0x3F) as u8;
                self.mdysl = (next & 0x3F) as u8;
                false
            }
            0x10 => {
                self.oct = ((next >> 11) & 0x0F) as u8;
                self.fns = next & 0x03FF;
                false
            }
            0x12 => {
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
            0x14 => {
                self.isel = ((next >> 3) & 0x0F) as u8;
                self.imxl = (next & 0x07) as u8;
                false
            }
            0x16 => {
                self.disdl = ((next >> 13) & 0x07) as u8;
                self.dipan = ((next >> 8) & 0x1F) as u8;
                self.efsdl = ((next >> 5) & 0x07) as u8;
                self.efpan = (next & 0x1F) as u8;
                false
            }
            _ => false,
        }
    }

    /// Apply a global `KYONEX` trigger to this slot based on its `KYONB` edge (`0 -> 1` triggers
    /// key-on; `1 -> 0` triggers key-off; unchanged `KYONB` leaves playing and finished slots
    /// undisturbed so finished one-shots never spuriously re-fire on another slot's `KYONEX`).
    pub fn apply_kyonex(&mut self) {
        if self.kyonb {
            if !self.key_on_latched {
                self.key_on();
            }
        } else if self.key_on_latched {
            self.key_off();
        }
    }

    /// Start (key-on) this slot.
    pub fn key_on(&mut self) {
        self.active = true;
        self.key_on_latched = true;
        self.phase_frac = 0;

        if self.loop_mode() == LoopMode::Reverse && self.lsa == 0 && self.lea > 0 {
            self.sample_pos = u32::from(self.lea - 1);
            self.backward = true;
            self.passed_lsa = true;
        } else {
            self.sample_pos = 0;
            self.backward = false;
            self.passed_lsa = self.lsa == 0;
        }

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

        if self.lfore {
            self.lfo_acc = 0;
        }
    }

    /// Release (key-off) this slot into the Release envelope phase.
    pub fn key_off(&mut self) {
        self.key_on_latched = false;
        if self.active && !matches!(self.eg_state, EgState::Release | EgState::Off) {
            if self.eghold && self.eg_state == EgState::Attack {
                self.eg_val = 0;
            }
            self.eg_state = EgState::Release;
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

    /// Step the per-slot LFO and return `(pitch_lfo_i32, amp_lfo_u32)`.
    #[inline]
    fn step_lfo(&mut self) -> (i32, u32) {
        if self.lfore {
            self.lfo_acc = 0;
            return (0, 0);
        }

        let phase = (self.lfo_acc >> 16) as u8;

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
        if new_phase != phase {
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

    /// Fetch a raw 16-bit big-endian or 8-bit signed PCM sample at `idx` from 512 KiB Sound RAM.
    #[inline]
    fn read_pcm_sample(&self, sound_ram: &[u8], idx: u32) -> i32 {
        let sa = self.sa as usize;
        if self.pcm8b {
            let addr = (sa + (idx as usize)) & SCSP_RAM_MASK;
            i32::from(sound_ram[addr] as i8) << 8
        } else {
            let addr = (sa + ((idx as usize) << 1)) & SCSP_RAM_MASK;
            let hi = sound_ram[addr];
            let lo = sound_ram[(addr + 1) & SCSP_RAM_MASK];
            i32::from(i16::from_be_bytes([hi, lo]))
        }
    }

    /// Apply `SBCTL` sign/bit inversion to a raw 16-bit sample.
    #[inline]
    fn apply_sbctl(&self, sample: i32) -> i32 {
        match self.sbctl & 3 {
            0 => sample,
            1 => i32::from((sample as i16) ^ 0x7FFF),
            2 => i32::from(((sample as u16) ^ 0x8000) as i16),
            _ => i32::from((sample as i16) ^ -1),
        }
    }

    /// Next sample index in the current playback direction (for unmodulated linear interpolation).
    #[inline]
    fn next_interp_pos(&self) -> u32 {
        let lea = u32::from(self.lea);
        let lsa = u32::from(self.lsa);
        if self.backward {
            if self.sample_pos > lsa {
                self.sample_pos - 1
            } else {
                match self.loop_mode() {
                    LoopMode::Reverse if lea > lsa => lea - 1,
                    LoopMode::Alternating => self.sample_pos,
                    _ => self.sample_pos,
                }
            }
        } else if self.loop_mode() == LoopMode::Reverse && self.sample_pos + 1 >= lsa && lea > lsa {
            lea - 1
        } else if self.sample_pos + 1 < lea {
            self.sample_pos + 1
        } else {
            match self.loop_mode() {
                LoopMode::Normal if lea > lsa => lsa,
                LoopMode::Reverse if lea > lsa => lea - 1,
                LoopMode::Alternating => self.sample_pos,
                _ => self.sample_pos,
            }
        }
    }

    /// Fetch PCM sample with linear interpolation and optional inter-slot FM phase modulation
    /// (`MDL > 0`, reading `MDXSL` and `MDYSL` from the 64-entry `SOUS` Sound Stack).
    fn fetch_pcm_interpolated(
        &self,
        sound_ram: &[u8],
        sous: &[i16; SCSP_SOUS_SIZE],
        sous_ptr: u8,
    ) -> i32 {
        if self.mdl > 0 {
            let x_idx = (usize::from(sous_ptr) + usize::from(self.mdxsl & 0x3F)) & 63;
            let y_idx = (usize::from(sous_ptr) + usize::from(self.mdysl & 0x3F)) & 63;
            let md = (i32::from(sous[x_idx]) + i32::from(sous[y_idx])) >> 1;
            if md != 0 {
                let mod_fp = i64::from(md) << (u32::from(self.mdl & 0x0F) + 3);
                let base_fp = if self.backward {
                    (i64::from(self.sample_pos) << PHASE_FRAC_BITS) - i64::from(self.phase_frac)
                } else {
                    (i64::from(self.sample_pos) << PHASE_FRAC_BITS) + i64::from(self.phase_frac)
                };
                let eff_fp = base_fp + mod_fp;

                let lsa_fp = i64::from(self.lsa) << PHASE_FRAC_BITS;
                let lea_fp = i64::from(self.lea) << PHASE_FRAC_BITS;
                let wrapped_fp = if self.loop_mode() != LoopMode::Off && self.lea > self.lsa {
                    let loop_fp = lea_fp - lsa_fp;
                    if self.lsa == 0 || self.passed_lsa {
                        lsa_fp + (eff_fp - lsa_fp).rem_euclid(loop_fp)
                    } else if eff_fp < 0 {
                        eff_fp.rem_euclid(lea_fp)
                    } else if eff_fp >= lea_fp {
                        lsa_fp + (eff_fp - lsa_fp).rem_euclid(loop_fp)
                    } else {
                        eff_fp
                    }
                } else if self.lea > 0 {
                    eff_fp.clamp(0, (i64::from(self.lea) - 1) << PHASE_FRAC_BITS)
                } else {
                    0
                };

                let idx0 = (wrapped_fp >> PHASE_FRAC_BITS) as u32;
                let frac = (wrapped_fp & i64::from(PHASE_FRAC_MASK)) as u32;
                let s0 = self.read_pcm_sample(sound_ram, idx0);
                if frac == 0 {
                    return s0;
                }
                let idx1 = if idx0 + 1 < u32::from(self.lea) {
                    idx0 + 1
                } else if self.loop_mode() != LoopMode::Off && self.lea > self.lsa {
                    u32::from(self.lsa)
                } else {
                    idx0
                };
                let s1 = self.read_pcm_sample(sound_ram, idx1);
                return s0 + (((i64::from(s1 - s0) * i64::from(frac)) >> PHASE_FRAC_BITS) as i32);
            }
        }

        let s0 = self.read_pcm_sample(sound_ram, self.sample_pos);
        if self.phase_frac == 0 {
            s0
        } else {
            let s1 = self.read_pcm_sample(sound_ram, self.next_interp_pos());
            s0 + (((i64::from(s1 - s0) * i64::from(self.phase_frac)) >> PHASE_FRAC_BITS) as i32)
        }
    }

    /// Advance sample position by `advance` integer samples according to `LPCTL`.
    fn advance_position(&mut self, advance: u32) {
        let lea = u32::from(self.lea);
        let lsa = u32::from(self.lsa);

        match self.loop_mode() {
            LoopMode::Off => {
                let next = self.sample_pos + advance;
                if next >= lsa {
                    self.passed_lsa = true;
                }
                if next >= lea {
                    self.sample_pos = lea;
                    self.active = false;
                    self.eg_state = EgState::Off;
                    self.eg_val = EG_MAX;
                } else {
                    self.sample_pos = next;
                }
            }
            LoopMode::Normal => {
                let next = self.sample_pos + advance;
                if next >= lsa {
                    self.passed_lsa = true;
                }
                if next >= lea {
                    if lea > lsa {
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
            LoopMode::Reverse => {
                if !self.backward {
                    // Forward lead-in from 0 -> LSA, then reverse loop LEA-1 -> LSA.
                    let next = self.sample_pos + advance;
                    if next >= lsa {
                        self.passed_lsa = true;
                        if lea > lsa {
                            self.backward = true;
                            let loop_len = lea - lsa;
                            let over = next - lsa;
                            self.sample_pos = (lea - 1) - (over % loop_len);
                        } else {
                            self.sample_pos = lsa;
                        }
                    } else {
                        self.sample_pos = next;
                    }
                } else if lea > lsa {
                    let pos_i = i64::from(self.sample_pos) - i64::from(advance);
                    if pos_i < i64::from(lsa) {
                        let loop_len = i64::from(lea - lsa);
                        let under = (i64::from(lsa) - 1) - pos_i;
                        self.sample_pos = (lea - 1) - ((under % loop_len) as u32);
                    } else {
                        self.sample_pos = pos_i as u32;
                    }
                } else {
                    self.sample_pos = lsa;
                }
            }
            LoopMode::Alternating => {
                if lea <= lsa {
                    self.sample_pos = lsa;
                    return;
                }
                let loop_len = lea - lsa;
                if !self.backward {
                    let next = self.sample_pos + advance;
                    if next >= lsa {
                        self.passed_lsa = true;
                    }
                    if next < lea {
                        self.sample_pos = next;
                    } else {
                        let over = next - lea;
                        let flips = over / loop_len;
                        let rem = over % loop_len;
                        if (flips & 1) == 0 {
                            self.backward = true;
                            self.sample_pos = (lea - 1) - rem;
                        } else {
                            self.backward = false;
                            self.sample_pos = lsa + rem;
                        }
                    }
                } else {
                    let pos_i = i64::from(self.sample_pos) - i64::from(advance);
                    if pos_i >= i64::from(lsa) {
                        self.sample_pos = pos_i as u32;
                    } else {
                        let under = ((i64::from(lsa) - 1) - pos_i) as u32;
                        let flips = under / loop_len;
                        let rem = under % loop_len;
                        if (flips & 1) == 0 {
                            self.backward = false;
                            self.sample_pos = lsa + rem;
                        } else {
                            self.backward = true;
                            self.sample_pos = (lea - 1) - rem;
                        }
                    }
                }
            }
        }
    }

    /// Advance the 4-stage ADSR Amplitude Envelope Generator by one sample.
    #[inline]
    fn step_eg(&mut self) {
        match self.eg_state {
            EgState::Attack => {
                if self.eg_val > 0 {
                    let eff = self.effective_rate(self.ar);
                    if eff >= 62 {
                        self.eg_val = 0;
                    } else if eff > 0 {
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

    /// Render one `44.1 kHz` sample for this slot and advance phase, EG, and LFO.
    ///
    /// Returns the post-EG, post-TL, post-ALFO 16-bit signed sample (`i32` in `-32768..=32767`),
    /// or `0` if the slot is inactive.
    pub fn step_sample(
        &mut self,
        sound_ram: &[u8],
        sous: &[i16; SCSP_SOUS_SIZE],
        sous_ptr: u8,
    ) -> i32 {
        if !self.active {
            return 0;
        }

        let (plfo, alfo) = self.step_lfo();

        // 1. Source fetch (PCM with FM + interpolation, LFSR Noise, or Zero) + SBCTL
        let raw_sample = match self.sound_source() {
            SoundSource::Pcm => {
                let s = self.fetch_pcm_interpolated(sound_ram, sous, sous_ptr);
                self.apply_sbctl(s)
            }
            SoundSource::Noise => {
                let s = i32::from(Self::next_lfsr(&mut self.noise_lfsr) as i16);
                self.apply_sbctl(s)
            }
            SoundSource::Zero => 0,
        };

        // 2. Amplitude scaling (SDIR bypasses EG, TL, and ALFO at 0 dB)
        let output = if self.sdir {
            raw_sample.clamp(-32768, 32767)
        } else {
            let eg_atten = if self.eghold && self.eg_state == EgState::Attack {
                0
            } else {
                ((self.eg_val >> 16) as u32).min(1023)
            };
            let tl_atten = u32::from(self.tl) << 2;
            let alfo_atten = if self.alfos > 0 && !self.lfore {
                (alfo << 2) >> (7 - self.alfos)
            } else {
                0
            };
            let total_atten = (eg_atten + tl_atten + alfo_atten).min(1023) as usize;
            let gain = i32::from(DB_TO_LINEAR_LUT[total_atten]);
            ((raw_sample * gain) >> 15).clamp(-32768, 32767)
        };

        // 3. Advance sample phase (for PCM source)
        if self.sound_source() == SoundSource::Pcm {
            let step = self.phase_step(plfo);
            let total_frac = self.phase_frac + step;
            let advance = total_frac >> PHASE_FRAC_BITS;
            self.phase_frac = total_frac & PHASE_FRAC_MASK;
            if advance > 0 {
                self.advance_position(advance);
            }
        }

        // 4. Advance Amplitude EG
        if self.active {
            self.step_eg();
        }

        output
    }
}
