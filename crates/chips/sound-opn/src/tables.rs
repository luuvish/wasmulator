// SPDX-License-Identifier: MIT
//! Pure integer fixed-point synthesis tables for Yamaha OPN (YM2203 / YM2608 / YM2612).
//!
//! All tables are mathematically derived from public Yamaha OPN family specifications:
//! - Quarter-wave 256-entry log-sine attenuation table (`4.8` fixed-point log2)
//! - 256-entry exponential mantissa table
//! - Keycode, Detune (`DT1`), Envelope Generator increment, and LFO AMS/PMS tables

/// Quarter-wave log-sine attenuation table (`256` entries, `4.8` fixed-point):
/// `round(-log2(sin((i + 0.5) * pi / 512)) * 256)`.
#[rustfmt::skip]
pub const LOGSIN_TABLE: [u16; 256] = [
    2137, 1731, 1543, 1419, 1326, 1252, 1190, 1137, 1091, 1050, 1013,  979,  949,  920,  894,  869,
     846,  825,  804,  785,  767,  749,  732,  717,  701,  687,  672,  659,  646,  633,  621,  609,
     598,  587,  576,  566,  556,  546,  536,  527,  518,  509,  501,  492,  484,  476,  468,  461,
     453,  446,  439,  432,  425,  418,  411,  405,  399,  392,  386,  380,  375,  369,  363,  358,
     352,  347,  341,  336,  331,  326,  321,  316,  311,  307,  302,  297,  293,  289,  284,  280,
     276,  271,  267,  263,  259,  255,  251,  248,  244,  240,  236,  233,  229,  226,  222,  219,
     215,  212,  209,  205,  202,  199,  196,  193,  190,  187,  184,  181,  178,  175,  172,  169,
     167,  164,  161,  159,  156,  153,  151,  148,  146,  143,  141,  138,  136,  134,  131,  129,
     127,  125,  122,  120,  118,  116,  114,  112,  110,  108,  106,  104,  102,  100,   98,   96,
      94,   92,   91,   89,   87,   85,   83,   82,   80,   78,   77,   75,   74,   72,   70,   69,
      67,   66,   64,   63,   62,   60,   59,   57,   56,   55,   53,   52,   51,   49,   48,   47,
      46,   45,   43,   42,   41,   40,   39,   38,   37,   36,   35,   34,   33,   32,   31,   30,
      29,   28,   27,   26,   25,   24,   23,   23,   22,   21,   20,   20,   19,   18,   17,   17,
      16,   15,   15,   14,   13,   13,   12,   12,   11,   10,   10,    9,    9,    8,    8,    7,
       7,    7,    6,    6,    5,    5,    5,    4,    4,    4,    3,    3,    3,    2,    2,    2,
       2,    1,    1,    1,    1,    1,    1,    1,    0,    0,    0,    0,    0,    0,    0,    0,
];

/// Exponential mantissa lookup table (`256` entries):
/// `round((2^((255 - i) / 256) - 1) * 1024)`.
#[rustfmt::skip]
pub const EXP_TABLE: [u16; 256] = [
    1018, 1013, 1007, 1002,  996,  991,  986,  980,  975,  969,  964,  959,  953,  948,  942,  937,
     932,  927,  921,  916,  911,  906,  900,  895,  890,  885,  880,  874,  869,  864,  859,  854,
     849,  844,  839,  834,  829,  824,  819,  814,  809,  804,  799,  794,  789,  784,  779,  774,
     770,  765,  760,  755,  750,  745,  741,  736,  731,  726,  722,  717,  712,  708,  703,  698,
     693,  689,  684,  680,  675,  670,  666,  661,  657,  652,  648,  643,  639,  634,  630,  625,
     621,  616,  612,  607,  603,  599,  594,  590,  585,  581,  577,  572,  568,  564,  560,  555,
     551,  547,  542,  538,  534,  530,  526,  521,  517,  513,  509,  505,  501,  496,  492,  488,
     484,  480,  476,  472,  468,  464,  460,  456,  452,  448,  444,  440,  436,  432,  428,  424,
     420,  416,  412,  409,  405,  401,  397,  393,  389,  385,  382,  378,  374,  370,  367,  363,
     359,  355,  352,  348,  344,  340,  337,  333,  329,  326,  322,  318,  315,  311,  308,  304,
     300,  297,  293,  290,  286,  283,  279,  276,  272,  268,  265,  262,  258,  255,  251,  248,
     244,  241,  237,  234,  231,  227,  224,  220,  217,  214,  210,  207,  204,  200,  197,  194,
     190,  187,  184,  181,  177,  174,  171,  168,  164,  161,  158,  155,  152,  148,  145,  142,
     139,  136,  133,  130,  126,  123,  120,  117,  114,  111,  108,  105,  102,   99,   96,   93,
      90,   87,   84,   81,   78,   75,   72,   69,   66,   63,   60,   57,   54,   51,   48,   45,
      42,   40,   37,   34,   31,   28,   25,   22,   20,   17,   14,   11,    8,    6,    3,    0,
];

/// Lower 2 bits of 5-bit OPN Keycode (`KC`) indexed by top 4 bits of 11-bit F-Number (`fnum >> 7`).
///
/// `N4 = f11`, `N3 = (f11 && (f10 || f9 || f8)) || (!f11 && f10 && f9 && f8)`.
pub const FNUM_TO_KC_LOW: [u8; 16] = [0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 3, 3, 3, 3, 3, 3];

/// Compute the 5-bit OPN Keycode (`0..=31`) from 3-bit `block` and 11-bit `fnum`.
#[inline]
pub const fn calc_keycode(block: u8, fnum: u16) -> u8 {
    ((block & 0x07) << 2) | FNUM_TO_KC_LOW[((fnum >> 7) & 0x0F) as usize]
}

/// Yamaha OPN Detune magnitude table indexed by `[dt_mag & 3][keycode & 31]`.
///
/// Expressed in 20-bit phase-accumulator LSBs before operator `MUL` scaling.
/// Bit 2 of the 3-bit `DT1` register selects subtraction (`1`) vs addition (`0`).
#[rustfmt::skip]
pub const DETUNE_TABLE: [[u8; 32]; 4] = [
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 6, 6, 7, 8, 8, 8, 8],
    [1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 6, 6, 7, 8, 8, 9, 10, 11, 12, 13, 14, 16, 16, 16, 16],
    [2, 2, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 6, 6, 7, 8, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 20, 22, 22, 22, 22],
];

/// 8-step EG fractional increment patterns for effective rates `4..=47` (indexed by `rate & 3`).
pub const EG_INC_LOW: [[u8; 8]; 4] = [
    [0, 1, 0, 1, 0, 1, 0, 1], // 0.500x
    [0, 1, 0, 1, 1, 1, 0, 1], // 0.625x
    [0, 1, 1, 1, 0, 1, 1, 1], // 0.750x
    [0, 1, 1, 1, 1, 1, 1, 1], // 0.875x
];

/// 8-step EG increment patterns for effective rates `48..=63`.
pub const EG_INC_HIGH: [[u8; 8]; 16] = [
    [1, 1, 1, 1, 1, 1, 1, 1], // 48
    [1, 1, 1, 2, 1, 1, 1, 1], // 49
    [1, 1, 1, 2, 1, 1, 1, 2], // 50
    [1, 1, 2, 2, 1, 1, 2, 2], // 51
    [2, 2, 2, 2, 2, 2, 2, 2], // 52
    [2, 2, 2, 4, 2, 2, 2, 2], // 53
    [2, 2, 2, 4, 2, 2, 2, 4], // 54
    [2, 2, 4, 4, 2, 2, 4, 4], // 55
    [4, 4, 4, 4, 4, 4, 4, 4], // 56
    [4, 4, 4, 8, 4, 4, 4, 4], // 57
    [4, 4, 4, 8, 4, 4, 4, 8], // 58
    [4, 4, 8, 8, 4, 4, 8, 8], // 59
    [8, 8, 8, 8, 8, 8, 8, 8], // 60
    [8, 8, 8, 8, 8, 8, 8, 8], // 61
    [8, 8, 8, 8, 8, 8, 8, 8], // 62
    [8, 8, 8, 8, 8, 8, 8, 8], // 63
];

/// LFO clock dividers in FM samples per 1/128th LFO step (YM2608 / YM2612 `$22` bits `2..0`).
///
/// Yields ~3.98, 5.56, 6.02, 6.37, 6.88, 9.63, 48.1, 72.2 Hz across 128 steps.
pub const LFO_PERIOD_SAMPLES: [u8; 8] = [108, 77, 71, 67, 62, 44, 8, 5];

/// LFO AM shift amounts (`$B4..$B6` bits `5..4`): `0 dB`, `1.4 dB`, `5.9 dB`, `11.8 dB`.
///
/// Applied to 7-bit LFO triangle `0..=126` (in 10-bit EG units, 0.09375 dB/unit).
pub const LFO_AMS_SHIFT: [u8; 4] = [8, 3, 1, 0];

/// LFO PM quarter-wave modulation multipliers `[pms: 0..8][step: 0..8]` in units of `1/512` of `fnum`.
///
/// Peak values at `step = 7` are `[0, 1, 2, 3, 4, 6, 12, 24] / 512`, corresponding to
/// `0, ±3.4, ±6.7, ±10, ±14, ±20, ±40, ±80` cents per Yamaha YM2608/YM2612 specifications.
pub const LFO_PM_TABLE: [[u8; 8]; 8] = [
    [0, 0, 0, 0, 0, 0, 0, 0],      // PMS 0: 0 cents
    [0, 0, 0, 0, 1, 1, 1, 1],      // PMS 1: ±3.4 cents
    [0, 0, 1, 1, 1, 1, 2, 2],      // PMS 2: ±6.7 cents
    [0, 0, 1, 1, 2, 2, 3, 3],      // PMS 3: ±10 cents
    [0, 1, 1, 2, 2, 3, 3, 4],      // PMS 4: ±14 cents
    [0, 1, 2, 2, 3, 4, 5, 6],      // PMS 5: ±20 cents
    [0, 2, 3, 5, 6, 8, 10, 12],    // PMS 6: ±40 cents
    [0, 3, 7, 10, 14, 17, 21, 24], // PMS 7: ±80 cents
];

/// Map OPN register slot index `((reg >> 2) & 3)` to logical operator index (`0=S1, 1=S2, 2=S3, 3=S4`).
///
/// In OPN registers `$30..$9F`, offsets `+0, +4, +8, +C` correspond to `S1, S3, S2, S4`.
pub const REG_SLOT_TO_OP: [usize; 4] = [0, 2, 1, 3];

/// Evaluate a 14-bit signed OPN operator sine sample (`-8168..=+8168`).
///
/// - `phase_10`: 10-bit sine phase (`0..=1023`).
/// - `atten_10`: 10-bit total attenuation (`0..=1023`, `0.09375 dB/step`, `64` = 6 dB = 1 octave).
#[inline]
pub fn eval_sine_14bit(phase_10: u32, atten_10: u32) -> i32 {
    if atten_10 >= 0x3FF {
        return 0;
    }
    let p = (phase_10 & 0x3FF) as usize;
    let negative = (p & 0x200) != 0;
    let q = p & 0xFF;
    let idx = if (p & 0x100) != 0 { 255 - q } else { q };

    // Convert 10-bit EG attenuation (64 units/octave) into 4.8 log2 attenuation (256 units/octave).
    let total = u32::from(LOGSIN_TABLE[idx]) + (atten_10 << 2);
    let shift = total >> 8;
    if shift >= 13 {
        return 0;
    }
    let frac = (total & 0xFF) as usize;
    let mag = ((1024u32 + u32::from(EXP_TABLE[frac])) << 2) >> shift;
    if negative {
        -(mag as i32)
    } else {
        mag as i32
    }
}

/// Convert a 4.8 log2 attenuation value (`256` = 1 octave / ~6.02 dB) into a linear gain in `0..=4084`.
#[inline]
pub fn atten_to_linear_12(atten_log256: u32) -> i32 {
    let shift = atten_log256 >> 8;
    if shift >= 13 {
        return 0;
    }
    let frac = (atten_log256 & 0xFF) as usize;
    (((1024u32 + u32::from(EXP_TABLE[frac])) << 1) >> shift) as i32
}

/// Compute the 10-bit EG increment for an effective rate (`0..=63`) at global `eg_counter`.
#[inline]
pub fn eg_rate_inc(effective_rate: u8, eg_counter: u32) -> u16 {
    if effective_rate < 2 {
        return 0;
    }
    let r = effective_rate.min(63);
    if r >= 48 {
        return u16::from(EG_INC_HIGH[usize::from(r - 48)][(eg_counter & 7) as usize]);
    }
    let rate_hi = r >> 2; // 0..=11
    let shift = 11u32.saturating_sub(u32::from(rate_hi));
    let mask = (1u32 << shift) - 1;
    if (eg_counter & mask) != 0 {
        return 0;
    }
    let step_idx = ((eg_counter >> shift) & 7) as usize;
    if r < 4 {
        // Rates 2 and 3 (rate_hi == 0) step at 0.50x and 0.75x respectively.
        let row = if r == 2 { 0 } else { 2 };
        u16::from(EG_INC_LOW[row][step_idx])
    } else {
        u16::from(EG_INC_LOW[usize::from(r & 3)][step_idx])
    }
}
