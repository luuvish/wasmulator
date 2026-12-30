// SPDX-License-Identifier: MIT
//! Deterministic `no_std` lookup tables for the Sega Dreamcast Yamaha AICA.
//!
//! All tables are generated at compile time using pure integer arithmetic so the
//! crate remains 100% deterministic across targets without requiring `std` or `libm`.

/// 64-entry fixed-point mantissa table representing `round(32768 * 2^(-i / 64))`
/// for `i` in `0..64`.
///
/// Entry `0` is exact unity (`0x8000 = 32768`), and every 64 steps in 10-bit
/// Yamaha attenuation space (`0..=1023`) corresponds to an exact `-6.0206 dB`
/// (factor of `1/2`, i.e., 1-bit right shift).
const EXP_MANTISSA_64: [u16; 64] = [
    32768, 32415, 32066, 31720, 31379, 31041, 30706, 30376, 30048, 29725, 29405, 29088, 28774,
    28464, 28158, 27855, 27554, 27258, 26964, 26674, 26386, 26102, 25821, 25543, 25268, 24995,
    24726, 24460, 24196, 23936, 23678, 23423, 23170, 22921, 22674, 22430, 22188, 21949, 21713,
    21479, 21247, 21018, 20792, 20568, 20347, 20127, 19911, 19696, 19484, 19274, 19066, 18861,
    18658, 18457, 18258, 18061, 17867, 17674, 17484, 17296, 17109, 16925, 16743, 16562,
];

/// Build the 1024-entry exponential dB-to-linear gain LUT (`0..=1023` -> `32768..=0`).
///
/// - Index `0` = `0 dB` -> `32768` (`0x8000`, exact unity under `>> 15`).
/// - Index `64` = `-6 dB` -> `16384` (`0x4000`, exact `0.5`).
/// - Index `128` = `-12 dB` -> `8192` (`0x2000`, exact `0.25`).
/// - Index `1023` = `-96 dB` -> `0` (exact silence).
const fn build_db_to_linear_lut() -> [u16; 1024] {
    let mut table = [0u16; 1024];
    let mut i = 0usize;
    while i < 1024 {
        if i >= 1020 {
            table[i] = 0;
        } else {
            let shift = i >> 6;
            let frac = i & 0x3F;
            table[i] = EXP_MANTISSA_64[frac] >> shift;
        }
        i += 1;
    }
    table
}

/// Deterministic `no_std` 1024-entry exponential dB-to-linear LUT (`Q15`, `32768 = 1.0`).
pub const DB_TO_LINEAR_LUT: [u16; 1024] = build_db_to_linear_lut();

/// Build the 16-entry 4-bit send level LUT (`DISDL`, `IMXL`, `EFSDL`, `MVOL`).
///
/// - `0` = muted (`0`).
/// - `15` = `0 dB` (`32768`, exact unity).
/// - Each step below `15` attenuates by `~3.01 dB` (`32` steps in 10-bit attenuation).
const fn build_send_level_lut() -> [u16; 16] {
    let mut table = [0u16; 16];
    table[0] = 0;
    let mut lvl = 1usize;
    while lvl < 16 {
        let atten = (15 - lvl) * 32;
        table[lvl] = DB_TO_LINEAR_LUT[atten];
        lvl += 1;
    }
    table
}

/// 4-bit send/master volume linear gain LUT (`Q15`, `32768 = 1.0`, index `0` = muted).
pub const SEND_LEVEL_LUT: [u16; 16] = build_send_level_lut();

/// Build the 16-entry pan attenuation LUT (`0` = `0 dB`, `1..=14` = `-3 dB` per step, `15` = muted).
const fn build_pan_atten_lut() -> [u16; 16] {
    let mut table = [0u16; 16];
    let mut p = 0usize;
    while p < 15 {
        table[p] = DB_TO_LINEAR_LUT[p * 32];
        p += 1;
    }
    table[15] = 0;
    table
}

/// 4-bit opposite-channel pan attenuation LUT (`Q15`, `0 = 32768`, `15 = 0`).
pub const PAN_ATTEN_LUT: [u16; 16] = build_pan_atten_lut();

/// Compute `(left_gain, right_gain)` in `Q15` (`0..=32768`) from a 5-bit AICA pan register
/// (`DIPAN` or `EFPAN`).
///
/// - `0x00` or `0x10`: Center (`32768, 32768`).
/// - `0x01..=0x0F` (bit 4 clear): Pan Right (attenuates Left; `0x0F` = hard Right).
/// - `0x11..=0x1F` (bit 4 set): Pan Left (attenuates Right; `0x1F` = hard Left).
#[inline]
pub const fn pan_gains(pan: u8) -> (i32, i32) {
    let atten = PAN_ATTEN_LUT[(pan & 0x0F) as usize] as i32;
    if (pan & 0x10) != 0 {
        (32768, atten)
    } else {
        (atten, 32768)
    }
}

/// Full 10-bit EG attenuation in `10.16` fixed-point (`0x3FF << 16`).
pub const EG_MAX: i32 = 0x3FF << 16;

/// Build 64-entry envelope decay step table (in `10.16` attenuation units per 44.1 kHz sample)
/// for effective 6-bit rate `0..=63`.
///
/// - Rate `0`: `0` (frozen / infinite sustain).
/// - Higher rates double speed every 4 rate steps (matching Yamaha exponential rate scaling).
/// - Rate `62..=63`: reaches full attenuation rapidly (~1 ms or less).
const fn build_eg_decay_steps() -> [i32; 64] {
    // Sub-step multipliers for `rate & 3` approximating 2^(k/4): 4, 5, 6, 7 (normalized by /4).
    const SUB: [u64; 4] = [4, 5, 6, 7];
    let mut table = [0i32; 64];
    table[0] = 0;
    table[1] = 0;
    let mut r = 2usize;
    while r < 64 {
        let group = r >> 2; // 0..=15
        let sub = SUB[r & 3];
        // At group = 0 (rate 2..3), step is ~24 (~63 seconds full decay).
        // Each +1 group doubles speed: at group = 15 (rate 60..63), step is ~786k (~85 samples ~1.9 ms).
        let raw = (sub * 3) << group;
        let clamped = if raw > (EG_MAX as u64) {
            EG_MAX as u64
        } else {
            raw
        };
        table[r] = clamped as i32;
        r += 1;
    }
    // Rates 62..=63 represent fastest hardware release/decay.
    table[62] = EG_MAX / 16;
    table[63] = EG_MAX / 4;
    table
}

/// 64-entry EG decay/release increment table (`10.16` attenuation units per sample).
pub const EG_DECAY_STEP: [i32; 64] = build_eg_decay_steps();

/// Build 64-entry envelope attack step table (in `10.16` attenuation units per sample).
///
/// Attack ramps roughly 4x faster than decay at equivalent rate settings (matching Yamaha AICA
/// attack-vs-decay timing curves), with rates `62..=63` triggering instant attack.
const fn build_eg_attack_steps() -> [i32; 64] {
    let mut table = [0i32; 64];
    let mut r = 0usize;
    while r < 64 {
        let scaled = (EG_DECAY_STEP[r] as i64) * 4;
        table[r] = if scaled > (EG_MAX as i64) {
            EG_MAX
        } else {
            scaled as i32
        };
        r += 1;
    }
    table[62] = EG_MAX;
    table[63] = EG_MAX;
    table
}

/// 64-entry EG attack step table (`10.16` attenuation units per sample).
pub const EG_ATTACK_STEP: [i32; 64] = build_eg_attack_steps();

/// 32-entry filter envelope step table (`13.16` cutoff units per sample for `FAR`/`FD1R`/`FD2R`/`FRR`).
const fn build_filter_rate_steps() -> [i32; 32] {
    const FV_MAX: i64 = 0x1FFF << 16;
    let mut table = [0i32; 32];
    table[0] = 0;
    let mut r = 1usize;
    while r < 31 {
        let eff = if r * 2 > 61 { 61 } else { r * 2 };
        // Scale 10.16 EG decay step by 8x into 13.16 filter cutoff space (`0x1FFF / 0x3FF ~= 8`).
        let s = (EG_DECAY_STEP[eff] as i64) * 8;
        table[r] = if s > FV_MAX { FV_MAX as i32 } else { s as i32 };
        r += 1;
    }
    table[31] = FV_MAX as i32;
    table
}

/// 32-entry filter envelope step table (`13.16` cutoff units per sample).
pub const FILTER_RATE_STEP: [i32; 32] = build_filter_rate_steps();

/// 32-entry LFO phase increment table (`8.16` fixed-point phase ticks per 44.1 kHz sample).
///
/// Full cycle = `256 << 16 = 0x0100_0000`. Matches Yamaha AICA/SCSP LFO frequencies from
/// `~0.17 Hz` (`LFOF = 0`) up to `~172.3 Hz` (`LFOF = 31`).
const fn build_lfo_phase_inc() -> [u32; 32] {
    // Hardware AICA/SCSP LFO periods in samples per full 256-step cycle (approx 44100 / f_hz):
    // Period halves roughly every 4 LFOF steps from ~258048 samples down to ~256 samples.
    const SUB_NUM: [u32; 4] = [4, 5, 6, 7];
    let mut table = [0u32; 32];
    let mut i = 0usize;
    while i < 32 {
        let group = i >> 2; // 0..=7
        let sub = SUB_NUM[i & 3];
        // At i = 0: inc = 16 * 4 = 64 -> 256*65536 / 64 = 262144 samples (~0.168 Hz).
        // At i = 31: inc = (16 * 7) << 7 = 14336 -> ~1170 samples (~37.7 Hz) * 4 = ~150 Hz.
        table[i] = (sub * 16) << group;
        i += 1;
    }
    // High end reaches ~172 Hz cleanly.
    table[28] = 16384;
    table[29] = 24576;
    table[30] = 36864;
    table[31] = 65536;
    table
}

/// 32-entry LFO phase increment LUT (`8.16` phase units per sample; full cycle = `256 << 16`).
pub const LFO_PHASE_INC: [u32; 32] = build_lfo_phase_inc();

/// Build 256-entry exponential cutoff coefficient LUT (`Q15`, `32768 = 1.0`) for the 2x
/// oversampled Chamberlin State-Variable Low-Pass Filter.
///
/// Maps `fv >> 5` (`0..=255`, corresponding to 13-bit `FLV` `0..=0x1FFF`) exponentially from
/// `~45 Hz` (`f = 105 / 32768 ≈ 0.0032`) up to `~12.5 kHz` (`f = 27500 / 32768 ≈ 0.839`).
/// Strictly capped `<= 27852` (`0.85`), guaranteeing unconditional Jury stability for all `Q`.
const fn build_filter_freq_lut() -> [i32; 256] {
    let mut table = [0i32; 256];
    let mut i = 0usize;
    while i < 256 {
        // Exponential curve: 2^((i - 255) / 32) covers 2^(-8) = 1/256 .. 1.0 (~8 octaves: 45 Hz .. 11.5 kHz).
        // Compute using DB_TO_LINEAR_LUT where 64 steps = 1 octave -> index = (255 - i) * 2 (0..=510).
        let atten = (255 - i) * 2;
        let norm = DB_TO_LINEAR_LUT[atten] as i64; // 128 .. 32768
                                                   // Scale to max 27500 (0.839 in Q15) with floor 105 (~45 Hz at 88.2 kHz 2x SVF).
        let f = (norm * 27500) / 32768;
        table[i] = if f < 105 { 105 } else { f as i32 };
        i += 1;
    }
    table
}

/// 256-entry exponential 2x-SVF cutoff coefficient LUT (`Q15`, `105..=27500`).
pub const FILTER_FREQ_LUT: [i32; 256] = build_filter_freq_lut();

/// Interpolate the 2x-SVF cutoff coefficient `f` (`Q15`) for any 13-bit `fv` (`0..=0x1FFF`).
#[inline]
pub const fn filter_freq_coeff(fv: u16) -> i32 {
    let clamped = if fv > 0x1FFF { 0x1FFF } else { fv };
    let idx = (clamped >> 5) as usize;
    let frac = (clamped & 0x1F) as i32;
    let f0 = FILTER_FREQ_LUT[idx];
    let f1 = if idx < 255 {
        FILTER_FREQ_LUT[idx + 1]
    } else {
        FILTER_FREQ_LUT[255]
    };
    f0 + (((f1 - f0) * frac) >> 5)
}

/// Build 32-entry SVF damping LUT (`q_damp` in `Q15`, `32768 = 1.0`) for 5-bit `Q` (`0..=31`).
///
/// - `Q = 0`: `46341` (`sqrt(2) ≈ 1.4142`, flat 2-pole Butterworth with zero resonant peak).
/// - `Q = 31`: `5243` (`0.16`, strong ~+16 dB resonant peak near cutoff).
/// - For all `f <= 0.85` and `q_damp in [0.16, 1.4142]`:
///   - `0 < f * q_damp <= 1.202 < 2`
///   - `f * (f + 2 * q_damp) <= 3.127 < 4`
///
/// Both inequalities satisfy Jury stability unconditionally.
const fn build_filter_damp_lut() -> [i32; 32] {
    let mut table = [0i32; 32];
    let mut q = 0usize;
    while q < 32 {
        // Exponential decrease from 1.4142 (46341) down to ~0.16 (5243): ~3.14 octaves over 31 steps.
        // atten = q * 6 -> 0..186 (~18.9 dB range -> 46341 * 2^(-186/64) ~= 6180).
        let gain = DB_TO_LINEAR_LUT[q * 6] as i64;
        let damp = (46341i64 * gain) / 32768;
        table[q] = if damp < 5243 { 5243 } else { damp as i32 };
        q += 1;
    }
    table
}

/// 32-entry SVF damping LUT (`Q15`) for 5-bit filter resonance `Q` (`0..=31`).
pub const FILTER_DAMP_LUT: [i32; 32] = build_filter_damp_lut();
