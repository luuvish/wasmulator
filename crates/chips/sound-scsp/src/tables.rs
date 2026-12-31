// SPDX-License-Identifier: MIT
//! Deterministic `no_std` lookup tables for the Sega Saturn Yamaha YMF292-F SCSP.
//!
//! All tables are computed at compile time via pure integer arithmetic so synthesis
//! is bit-identical across native CLI and `wasm32` targets without `std` or `libm`.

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

/// 3-bit SCSP send level LUT (`DISDL`, `IMXL`, `EFSDL` in `0..=7`, `Q15`, `32768 = 1.0`).
///
/// - `0` = muted (`-inf dB`, `0`).
/// - `1..=7` = `-36 dB .. 0 dB` in exact `6 dB` (`1/2`) steps (`512, 1024, ..., 32768`).
pub const SEND_LEVEL_3BIT_LUT: [u16; 8] = [0, 512, 1024, 2048, 4096, 8192, 16384, 32768];

/// Build the 16-entry 4-bit master volume LUT (`MVOL` in `0..=15`).
///
/// - `0` = muted (`0`).
/// - `15` = `0 dB` (`32768`, exact unity).
/// - Each step below `15` attenuates by `~3.01 dB` (`32` steps in 10-bit attenuation).
const fn build_send_level_4bit_lut() -> [u16; 16] {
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

/// 4-bit master volume linear gain LUT (`MVOL`, `Q15`, `32768 = 1.0`, index `0` = muted).
pub const SEND_LEVEL_4BIT_LUT: [u16; 16] = build_send_level_4bit_lut();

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

/// Compute `(left_gain, right_gain)` in `Q15` (`0..=32768`) from a 5-bit SCSP pan register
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
/// - Rates `0..=1`: `0` (frozen / infinite sustain).
/// - Higher rates double speed every 4 rate steps (matching Yamaha exponential rate scaling).
/// - Rates `62..=63`: fastest hardware decay/release.
const fn build_eg_decay_steps() -> [i32; 64] {
    const SUB: [u64; 4] = [4, 5, 6, 7];
    let mut table = [0i32; 64];
    table[0] = 0;
    table[1] = 0;
    let mut r = 2usize;
    while r < 64 {
        let group = r >> 2;
        let sub = SUB[r & 3];
        let raw = (sub * 3) << group;
        let clamped = if raw > (EG_MAX as u64) {
            EG_MAX as u64
        } else {
            raw
        };
        table[r] = clamped as i32;
        r += 1;
    }
    table[62] = EG_MAX / 16;
    table[63] = EG_MAX / 4;
    table
}

/// 64-entry EG decay/release increment table (`10.16` attenuation units per sample).
pub const EG_DECAY_STEP: [i32; 64] = build_eg_decay_steps();

/// Build 64-entry envelope attack step table (`10.16` attenuation units per sample).
///
/// Attack ramps roughly 4x faster than decay at equivalent rate settings, with
/// rates `62..=63` triggering instant attack.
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

/// 32-entry LFO phase increment table (`8.16` fixed-point phase ticks per 44.1 kHz sample).
///
/// Full cycle = `256 << 16 = 0x0100_0000`. Matches Yamaha YMF292-F SCSP LFO frequencies
/// from `~0.17 Hz` (`LFOF = 0`) up to `~172.3 Hz` (`LFOF = 31`).
const fn build_lfo_phase_inc() -> [u32; 32] {
    const SUB_NUM: [u32; 4] = [4, 5, 6, 7];
    let mut table = [0u32; 32];
    let mut i = 0usize;
    while i < 32 {
        let group = i >> 2;
        let sub = SUB_NUM[i & 3];
        table[i] = (sub * 16) << group;
        i += 1;
    }
    table[28] = 16384;
    table[29] = 24576;
    table[30] = 36864;
    table[31] = 65536;
    table
}

/// 32-entry LFO phase increment LUT (`8.16` phase units per sample; full cycle = `256 << 16`).
pub const LFO_PHASE_INC: [u32; 32] = build_lfo_phase_inc();
