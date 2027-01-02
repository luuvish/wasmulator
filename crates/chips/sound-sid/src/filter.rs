// SPDX-License-Identifier: MIT
//! Clean-room analog-modeled multimode State-Variable Filter (SVF) for the MOS 6581 & MOS 8580 SID.
//!
//! Architecture:
//! - 11-bit cutoff register `FC` (`0..=2047`) mapped through distinct 33-point piecewise curves:
//!   - [`SidModel::Mos6581`]: nonlinear NMOS S-curve (`~220 Hz` warm floor, expressive midrange
//!     knee around `FC = 768..1280`, saturating softly near `~11.8 kHz`).
//!   - [`SidModel::Mos8580`]: clean linear HMOS-II response (`~30 Hz` to `~12.5 kHz`).
//! - 4-bit resonance `RES` (`0..=15`) controlling bandpass damping `1/Q` (`Q ≈ 0.71..4.0` on 6581,
//!   `Q ≈ 0.71..6.67` on 8580).
//! - Pure fixed-point `i64` symplectic State-Variable Filter (zero floating-point FMA/libm drift
//!   across native CLI & `wasm32-unknown-unknown`) with simultaneous `LP`, `BP`, and `HP` outputs
//!   matching real SID inverting-integrator relative polarity (`LP + HP` = exact notch).
//! - MOS 6581 warm asymmetric Padé soft-saturation & subtle voltage-dependent cutoff modulation
//!   vs MOS 8580 clean linear filter stage.

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::{reg, SidModel};

/// Fractional precision bits for filter integrator state (`1 << 12 = 4096`).
const FILTER_FRAC_BITS: u32 = 12;

/// Fractional precision bits for angular cutoff frequency coefficient `w0` (`1 << 20`).
const W0_FRAC_BITS: u32 = 20;

/// Fixed-point representation of `2 * pi * 2^20` (`6_588_397`).
const TWO_PI_Q20: u64 = 6_588_397;

/// Maximum safe `w0` in Q20 (`~0.14 rad/sample`, well below stability ceiling `sqrt(2)`).
const MAX_W0_Q20: i32 = 146_800;

/// Safety clamp on Q12 integrator state (`±2.0e9` keeps `v * KNEE_6581` far below `i64::MAX`).
const STATE_CLAMP_Q12: i64 = 2_000_000_000;

/// Soft-saturation knee for MOS 6581 analog distortion (~6.7× single-voice peak in Q12).
///
/// Gives a single resonant voice a juicy ~+9 dB analog peak before smoothly compressing
/// multi-voice chords and high-resonance sweeps without harsh digital clipping.
const KNEE_6581_Q12: i64 = 900_000_000;

/// 33-point piecewise MOS 6581 nonlinear cutoff frequency curve in Hz (`FC = i * 64`, `i = 0..=32`).
///
/// Captures the characteristic NMOS S-curve: warm ~220 Hz floor, slow initial climb, steep
/// expressive midrange knee across `FC = 768..1280`, and smooth upper roll-off toward `11.8 kHz`.
pub const CUTOFF_HZ_6581: [u16; 33] = [
    220, 245, 280, 325, 380, 445, 520, 610, // FC 0..=448
    720, 855, 1_020, 1_215, 1_450, 1_760, 2_150, 2_630, // FC 512..=960
    3_200, 3_920, 4_740, 5_580, 6_400, 7_180, 7_900, 8_540, // FC 1024..=1472
    9_100, 9_600, 10_040, 10_440, 10_800, 11_110, 11_380, 11_610, // FC 1536..=1984
    11_800, // FC 2048
];

/// 33-point piecewise MOS 8580 clean linear cutoff frequency curve in Hz (`FC = i * 64`, `i = 0..=32`).
///
/// Spans `30 Hz` to `12,500 Hz` cleanly and linearly (~`6.09 Hz` per `FC` step).
pub const CUTOFF_HZ_8580: [u16; 33] = [
    30, 418, 806, 1_194, 1_582, 1_970, 2_358, 2_746, // FC 0..=448
    3_134, 3_522, 3_910, 4_298, 4_686, 5_074, 5_462, 5_850, // FC 512..=960
    6_238, 6_626, 7_014, 7_402, 7_790, 8_178, 8_566, 8_954, // FC 1024..=1472
    9_342, 9_730, 10_118, 10_506, 10_894, 11_282, 11_670, 12_058, // FC 1536..=1984
    12_500, // FC 2048
];

/// MOS 6581 resonance damping factor `d = 1/Q` in Q12 (`4096 = 1.0`), `RES = 0..=15`.
///
/// Smoothly spans `Q ≈ 0.71` (`RES = 0`) to warm resonant `Q = 5.0` (`RES = 15`).
const DAMPING_6581_Q12: [i64; 16] = [
    5_734, 5_160, 4_640, 4_180, 3_760, 3_380, 3_040, 2_720, 2_430, 2_160, 1_910, 1_680, 1_460,
    1_240, 1_030, 819,
];

/// MOS 8580 resonance damping factor `d = 1/Q` in Q12 (`4096 = 1.0`), `RES = 0..=15`.
///
/// Spans Butterworth maximally flat `Q ≈ 0.707` (`RES = 0`) to sharp `Q ≈ 6.67` (`RES = 15`).
const DAMPING_8580_Q12: [i64; 16] = [
    5_793, 5_020, 4_360, 3_780, 3_280, 2_850, 2_480, 2_150, 1_870, 1_620, 1_400, 1_210, 1_040, 890,
    745, 614,
];

/// Interpolate the nominal analog cutoff frequency in Hz for 11-bit `fc` (`0..=2047`) and `model`.
#[inline]
pub const fn cutoff_hz_for_model(fc: u16, model: SidModel) -> u32 {
    let clamped = if fc > 0x07FF { 0x07FF } else { fc };
    let idx = (clamped >> 6) as usize;
    let frac = (clamped & 0x3F) as u32;
    let table = match model {
        SidModel::Mos6581 => &CUTOFF_HZ_6581,
        SidModel::Mos8580 => &CUTOFF_HZ_8580,
    };
    let y0 = table[idx] as u32;
    let y1 = table[idx + 1] as u32;
    // Exact linear interpolation across 64-unit segments (`y1 >= y0` everywhere).
    y0 + (((y1 - y0) * frac + 32) >> 6)
}

/// Smooth asymmetric Padé soft-saturator modeling MOS 6581 NMOS integrator nonlinearity.
///
/// Monotonic, C1-continuous, unity small-signal slope, and strictly bounded inside `(-K, +K)`.
#[inline]
const fn soft_sat_6581(v: i64) -> i64 {
    let clamped = if v < -STATE_CLAMP_Q12 {
        -STATE_CLAMP_Q12
    } else if v > STATE_CLAMP_Q12 {
        STATE_CLAMP_Q12
    } else {
        v
    };
    let abs_v = clamped.abs();
    // Subtle positive asymmetry introduces warm 2nd-harmonic NMOS character.
    let asym = if clamped > 0 { abs_v >> 3 } else { 0 };
    (clamped * KNEE_6581_Q12) / (KNEE_6581_Q12 + abs_v + asym)
}

/// Deterministic SaveState snapshot of [`SidFilter`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct SidFilterSnapshot {
    pub cutoff: u16,
    pub res_filt: u8,
    pub mode_vol: u8,
    pub vlp: i64,
    pub vbp: i64,
    pub vhp: i64,
}

/// Clean-room analog-modeled multimode State-Variable Filter (`$15..=$18`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct SidFilter {
    /// 11-bit filter cutoff register (`0..=2047`).
    cutoff: u16,
    /// Resonance (`bits 7..=4`) and voice/external routing (`bits 3..=0`) register (`$17`).
    res_filt: u8,
    /// Filter mode (`3OFF|HP|BP|LP`, `bits 7..=4`) and master volume (`bits 3..=0`) (`$18`).
    mode_vol: u8,
    /// Cached cutoff frequency in Hz for the active model.
    cutoff_hz: u32,
    /// Cached angular frequency coefficient `w0 = 2 * pi * fc / f_clk` in Q20.
    w0_q20: i32,
    /// Low-pass integrator state (Q12).
    vlp: i64,
    /// Band-pass integrator state (Q12).
    vbp: i64,
    /// Last high-pass output state (Q12).
    vhp: i64,
}

impl Default for SidFilter {
    fn default() -> Self {
        Self::new(SidModel::Mos6581, crate::SID_PAL_CLOCK_HZ)
    }
}

impl SidFilter {
    /// Construct a reset SID filter configured for `model` at `clock_hz`.
    #[inline]
    pub const fn new(model: SidModel, clock_hz: u32) -> Self {
        let hz = cutoff_hz_for_model(0, model);
        let clk = if clock_hz == 0 { 1 } else { clock_hz };
        let w0 = Self::compute_w0_q20(hz, clk);
        Self {
            cutoff: 0,
            res_filt: 0,
            mode_vol: 0,
            cutoff_hz: hz,
            w0_q20: w0,
            vlp: 0,
            vbp: 0,
            vhp: 0,
        }
    }

    /// Compute cached `w0` in Q20 from `cutoff_hz` and `clock_hz`.
    #[inline]
    const fn compute_w0_q20(cutoff_hz: u32, clock_hz: u32) -> i32 {
        let clk = if clock_hz == 0 { 1 } else { clock_hz } as u64;
        let raw = ((cutoff_hz as u64) * TWO_PI_Q20) / clk;
        if raw < 1 {
            1
        } else if raw > MAX_W0_Q20 as u64 {
            MAX_W0_Q20
        } else {
            raw as i32
        }
    }

    /// Reset all filter registers and integrator states while recomputing cached coefficients.
    #[inline]
    pub fn reset(&mut self, model: SidModel, clock_hz: u32) {
        *self = Self::new(model, clock_hz);
    }

    /// Recompute cached `cutoff_hz` and `w0_q20` after a cutoff, model, or clock change.
    #[inline]
    pub(crate) fn update_coefficients(&mut self, model: SidModel, clock_hz: u32) {
        self.cutoff &= 0x07FF;
        self.cutoff_hz = cutoff_hz_for_model(self.cutoff, model);
        self.w0_q20 = Self::compute_w0_q20(self.cutoff_hz, clock_hz);
    }

    // -------------------------------------------------------------------------
    // Register writes
    // -------------------------------------------------------------------------

    #[inline]
    pub(crate) fn write_fc_lo(&mut self, val: u8, model: SidModel, clock_hz: u32) {
        self.cutoff = (self.cutoff & 0x07F8) | u16::from(val & 0x07);
        self.update_coefficients(model, clock_hz);
    }

    #[inline]
    pub(crate) fn write_fc_hi(&mut self, val: u8, model: SidModel, clock_hz: u32) {
        self.cutoff = (self.cutoff & 0x0007) | (u16::from(val) << 3);
        self.update_coefficients(model, clock_hz);
    }

    #[inline]
    pub(crate) fn write_res_filt(&mut self, val: u8) {
        self.res_filt = val;
    }

    #[inline]
    pub(crate) fn write_mode_vol(&mut self, val: u8) {
        self.mode_vol = val;
    }

    // -------------------------------------------------------------------------
    // Public read-only getters
    // -------------------------------------------------------------------------

    /// 11-bit cutoff register value (`0..=2047`).
    #[inline]
    pub const fn cutoff(&self) -> u16 {
        self.cutoff
    }

    /// Effective analog cutoff frequency in Hz for the active chip model.
    #[inline]
    pub const fn cutoff_hz(&self) -> u32 {
        self.cutoff_hz
    }

    /// 4-bit filter resonance (`RES`, `0..=15`).
    #[inline]
    pub const fn resonance(&self) -> u8 {
        (self.res_filt >> 4) & 0x0F
    }

    /// Raw `$17` (`RES_FILT`) register byte.
    #[inline]
    pub const fn res_filt(&self) -> u8 {
        self.res_filt
    }

    /// Raw `$18` (`MODE_VOL`) register byte.
    #[inline]
    pub const fn mode_vol(&self) -> u8 {
        self.mode_vol
    }

    /// Return `true` if voice `voice_idx` (`0..3`) is routed into the filter.
    #[inline]
    pub const fn voice_routed(&self, voice_idx: usize) -> bool {
        voice_idx < 3 && (self.res_filt & (1u8 << voice_idx)) != 0
    }

    /// Return `true` if external audio input (`EXT IN`) is routed into the filter (`FILTEX`).
    #[inline]
    pub const fn ext_routed(&self) -> bool {
        (self.res_filt & reg::FILTEX) != 0
    }

    /// Return `true` if Low-Pass (`LP`) output is enabled.
    #[inline]
    pub const fn lp_enabled(&self) -> bool {
        (self.mode_vol & reg::FILTER_LP) != 0
    }

    /// Return `true` if Band-Pass (`BP`) output is enabled.
    #[inline]
    pub const fn bp_enabled(&self) -> bool {
        (self.mode_vol & reg::FILTER_BP) != 0
    }

    /// Return `true` if High-Pass (`HP`) output is enabled.
    #[inline]
    pub const fn hp_enabled(&self) -> bool {
        (self.mode_vol & reg::FILTER_HP) != 0
    }

    /// Return `true` if `3OFF` (`$18` bit 7) disconnects Voice 3 from the unfiltered mix.
    #[inline]
    pub const fn voice3_off(&self) -> bool {
        (self.mode_vol & reg::VOICE3_OFF) != 0
    }

    /// 4-bit master output volume (`VOL`, `0..=15`).
    #[inline]
    pub const fn master_volume(&self) -> u8 {
        self.mode_vol & 0x0F
    }

    /// Current low-pass integrator state (Q12 fixed-point).
    #[inline]
    pub const fn state_lp(&self) -> i64 {
        self.vlp
    }

    /// Current band-pass integrator state (Q12 fixed-point).
    #[inline]
    pub const fn state_bp(&self) -> i64 {
        self.vbp
    }

    /// Current high-pass output state (Q12 fixed-point).
    #[inline]
    pub const fn state_hp(&self) -> i64 {
        self.vhp
    }

    /// Cached angular cutoff frequency coefficient `w0` in Q20 (for hoisted batch stepping).
    #[inline(always)]
    pub(crate) const fn w0_q20(&self) -> i32 {
        self.w0_q20
    }

    /// Cached damping factor `1/Q` in Q12 for `IS_6581`.
    #[inline(always)]
    pub(crate) const fn damping_q12<const IS_6581: bool>(&self) -> i64 {
        let res_idx = ((self.res_filt >> 4) & 0x0F) as usize;
        if IS_6581 {
            DAMPING_6581_Q12[res_idx]
        } else {
            DAMPING_8580_Q12[res_idx]
        }
    }

    /// Extract integrator state triple `(vlp, vbp, vhp)` for register-resident batch stepping.
    #[inline(always)]
    pub(crate) const fn states(&self) -> (i64, i64, i64) {
        (self.vlp, self.vbp, self.vhp)
    }

    /// Write back integrator state triple `(vlp, vbp, vhp)` after register-resident batch stepping.
    #[inline(always)]
    pub(crate) fn set_states(&mut self, vlp: i64, vbp: i64, vhp: i64) {
        self.vlp = vlp;
        self.vbp = vbp;
        self.vhp = vhp;
    }

    // -------------------------------------------------------------------------
    // Per-cycle analog-modeled SVF step
    // -------------------------------------------------------------------------

    /// Register-resident model-specialized single-cycle SVF step for tight batch loops.
    #[inline(always)]
    pub(crate) fn step_regs<const IS_6581: bool>(
        input: i32,
        damp: i64,
        w0_base: i64,
        mode: u8,
        vlp_state: &mut i64,
        vbp_state: &mut i64,
        vhp_state: &mut i64,
    ) -> i32 {
        if input == 0 && *vlp_state == 0 && *vbp_state == 0 && *vhp_state == 0 {
            return 0;
        }

        let x = i64::from(input) << FILTER_FRAC_BITS;
        let (lp_q12, bp_q12, hp_q12) = if IS_6581 {
            let mod_shift = (*vlp_state >> FILTER_FRAC_BITS).clamp(-65_536, 65_536);
            let w0_eff = (w0_base + ((w0_base * mod_shift) >> 19)).clamp(1, i64::from(MAX_W0_Q20));

            let vhp = x - *vlp_state - ((*vbp_state * damp) >> FILTER_FRAC_BITS);
            let vhp_nl = soft_sat_6581(vhp);
            let vbp = (*vbp_state + ((vhp_nl * w0_eff) >> W0_FRAC_BITS))
                .clamp(-STATE_CLAMP_Q12, STATE_CLAMP_Q12);
            let vbp_nl = soft_sat_6581(vbp);
            let vlp = (*vlp_state + ((vbp_nl * w0_eff) >> W0_FRAC_BITS))
                .clamp(-STATE_CLAMP_Q12, STATE_CLAMP_Q12);

            *vhp_state = vhp_nl;
            *vbp_state = vbp;
            *vlp_state = vlp;
            (vlp, vbp_nl, vhp_nl)
        } else {
            let vhp = (x - *vlp_state - ((*vbp_state * damp) >> FILTER_FRAC_BITS))
                .clamp(-STATE_CLAMP_Q12, STATE_CLAMP_Q12);
            let vbp = (*vbp_state + ((vhp * w0_base) >> W0_FRAC_BITS))
                .clamp(-STATE_CLAMP_Q12, STATE_CLAMP_Q12);
            let vlp = (*vlp_state + ((vbp * w0_base) >> W0_FRAC_BITS))
                .clamp(-STATE_CLAMP_Q12, STATE_CLAMP_Q12);

            *vhp_state = vhp;
            *vbp_state = vbp;
            *vlp_state = vlp;
            (vlp, vbp, vhp)
        };

        let mut out_q12: i64 = 0;
        if (mode & reg::FILTER_LP) != 0 {
            // Real SID inverting filter input makes LP & HP inverted relative to unfiltered_in,
            // while BP is in-phase (`-LP + BP - HP`; `LP + HP` notch cancellation is preserved).
            out_q12 -= lp_q12;
        }
        if (mode & reg::FILTER_BP) != 0 {
            out_q12 += bp_q12;
        }
        if (mode & reg::FILTER_HP) != 0 {
            out_q12 -= hp_q12;
        }

        (out_q12 >> FILTER_FRAC_BITS).clamp(i64::from(i32::MIN / 2), i64::from(i32::MAX / 2)) as i32
    }

    /// Step the multimode State-Variable Filter by one Φ2 cycle for `input` and return the
    /// combined selected `LP`/`BP`/`HP` output.
    #[inline]
    pub(crate) fn step_cycle(&mut self, input: i32, model: SidModel) -> i32 {
        let w0 = i64::from(self.w0_q20);
        let mode = self.mode_vol;
        let mut vlp = self.vlp;
        let mut vbp = self.vbp;
        let mut vhp = self.vhp;
        let out = match model {
            SidModel::Mos6581 => Self::step_regs::<true>(
                input,
                self.damping_q12::<true>(),
                w0,
                mode,
                &mut vlp,
                &mut vbp,
                &mut vhp,
            ),
            SidModel::Mos8580 => Self::step_regs::<false>(
                input,
                self.damping_q12::<false>(),
                w0,
                mode,
                &mut vlp,
                &mut vbp,
                &mut vhp,
            ),
        };
        self.vlp = vlp;
        self.vbp = vbp;
        self.vhp = vhp;
        out
    }

    // -------------------------------------------------------------------------
    // Snapshot & Sanitization
    // -------------------------------------------------------------------------

    #[inline]
    pub(crate) fn sanitize(&mut self, model: SidModel, clock_hz: u32) {
        self.cutoff &= 0x07FF;
        self.vlp = self.vlp.clamp(-STATE_CLAMP_Q12, STATE_CLAMP_Q12);
        self.vbp = self.vbp.clamp(-STATE_CLAMP_Q12, STATE_CLAMP_Q12);
        self.vhp = self.vhp.clamp(-STATE_CLAMP_Q12, STATE_CLAMP_Q12);
        self.update_coefficients(model, clock_hz);
    }

    #[inline]
    pub fn save_snapshot(&self) -> SidFilterSnapshot {
        SidFilterSnapshot {
            cutoff: self.cutoff,
            res_filt: self.res_filt,
            mode_vol: self.mode_vol,
            vlp: self.vlp,
            vbp: self.vbp,
            vhp: self.vhp,
        }
    }

    #[inline]
    pub fn load_snapshot(&mut self, snap: &SidFilterSnapshot, model: SidModel, clock_hz: u32) {
        self.cutoff = snap.cutoff;
        self.res_filt = snap.res_filt;
        self.mode_vol = snap.mode_vol;
        self.vlp = snap.vlp;
        self.vbp = snap.vbp;
        self.vhp = snap.vhp;
        self.sanitize(model, clock_hz);
    }
}
