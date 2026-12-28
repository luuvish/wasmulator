// SPDX-License-Identifier: MIT
//! Pure integer fixed-point lookup tables for Yamaha YMF278B (OPL4: OPL3 FM + 24-ch PCM Wave).

/// Quarter-wave log-sine table (`256` entries, 4.8 fixed-point attenuation):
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

/// Exponential lookup table (`256` entries):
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

/// Frequency multiplier factors in half-units (`[0.5, 1, 2, ..., 15] * 2`).
pub const MULT_TABLE: [u32; 16] = [1, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 20, 24, 24, 30, 30];

/// Key Scale Level base attenuation table (in 0.375 dB units, indexed by `fnum >> 6`).
pub const KSL_BASE: [i32; 16] = [
    0, 48, 64, 74, 80, 86, 90, 94, 96, 100, 102, 104, 106, 108, 110, 112,
];

/// Mapping from register operator offset (`0x00..=0x15`) to per-bank slot (`0..18`), or `0xFF`.
pub const OFFSET_TO_SLOT: [u8; 22] = [
    0, 1, 2, 3, 4, 5, 0xFF, 0xFF, // 0x00..=0x07
    6, 7, 8, 9, 10, 11, 0xFF, 0xFF, // 0x08..=0x0F
    12, 13, 14, 15, 16, 17, // 0x10..=0x15
];

/// Modulator slot index within a bank for each of the 9 channels (`0..9`).
pub const CH_MOD_SLOT: [usize; 9] = [0, 1, 2, 6, 7, 8, 12, 13, 14];

/// Carrier slot index within a bank for each of the 9 channels (`0..9`).
pub const CH_CAR_SLOT: [usize; 9] = [3, 4, 5, 9, 10, 11, 15, 16, 17];

/// 8-step EG fractional increment patterns for `rate < 48` (indexed by `rate & 3`).
const EG_INC_LOW: [[u8; 8]; 4] = [
    [0, 1, 0, 1, 0, 1, 0, 1], // 1.00x
    [0, 1, 0, 1, 1, 1, 0, 1], // 1.25x
    [0, 1, 1, 1, 0, 1, 1, 1], // 1.50x
    [0, 1, 1, 1, 1, 1, 1, 1], // 1.75x
];

/// 8-step EG multi-step increment patterns for high rates `48..=63` (9-bit EG).
const EG_INC_HIGH: [[u8; 8]; 16] = [
    [1, 1, 1, 1, 1, 1, 1, 1], // 48
    [1, 1, 1, 2, 1, 1, 1, 2], // 49
    [1, 2, 1, 2, 1, 2, 1, 2], // 50
    [1, 2, 2, 2, 1, 2, 2, 2], // 51
    [2, 2, 2, 2, 2, 2, 2, 2], // 52
    [2, 2, 2, 4, 2, 2, 2, 4], // 53
    [2, 4, 2, 4, 2, 4, 2, 4], // 54
    [2, 4, 4, 4, 2, 4, 4, 4], // 55
    [4, 4, 4, 4, 4, 4, 4, 4], // 56
    [4, 4, 4, 8, 4, 4, 4, 8], // 57
    [4, 8, 4, 8, 4, 8, 4, 8], // 58
    [4, 8, 8, 8, 4, 8, 8, 8], // 59
    [8, 8, 8, 8, 8, 8, 8, 8], // 60
    [8, 8, 8, 8, 8, 8, 8, 8], // 61
    [8, 8, 8, 8, 8, 8, 8, 8], // 62
    [8, 8, 8, 8, 8, 8, 8, 8], // 63
];

/// 9-bit attenuation value representing silence (`-96 dB`).
pub const ATTEN_SILENCE: u16 = 511;

/// YMF278B 16-level Wave stereo panpot attenuation `(left_atten, right_atten)` in 0.1875 dB steps.
///
/// - `0`: Center (`0 dB`, `0 dB`)
/// - `1..=6`: Pan right (Left `-3..-18 dB`, Right `0 dB`)
/// - `7`: Hard right (Left muted, Right `0 dB`)
/// - `8`: Muted (both muted)
/// - `9`: Hard left (Left `0 dB`, Right muted)
/// - `10..=15`: Pan left (Left `0 dB`, Right `-18..-3 dB`)
pub const WAVE_PAN_ATTEN: [(u16, u16); 16] = [
    (0, 0),                         // 0: Center
    (16, 0),                        // 1: L -3 dB
    (32, 0),                        // 2: L -6 dB
    (48, 0),                        // 3: L -9 dB
    (64, 0),                        // 4: L -12 dB
    (80, 0),                        // 5: L -15 dB
    (96, 0),                        // 6: L -18 dB
    (ATTEN_SILENCE, 0),             // 7: Hard Right
    (ATTEN_SILENCE, ATTEN_SILENCE), // 8: Mute
    (0, ATTEN_SILENCE),             // 9: Hard Left
    (0, 96),                        // 10: R -18 dB
    (0, 80),                        // 11: R -15 dB
    (0, 64),                        // 12: R -12 dB
    (0, 48),                        // 13: R -9 dB
    (0, 32),                        // 14: R -6 dB
    (0, 16),                        // 15: R -3 dB
];

/// YMF278B global FM/PCM mix attenuation (`$F8`/`$F9` 3-bit field) in 0.1875 dB steps.
///
/// `0` = 0 dB, `1..=6` = `-3..-18 dB`, `7` = mute.
pub const MIX_LEVEL_ATTEN: [u16; 8] = [0, 16, 32, 48, 64, 80, 96, ATTEN_SILENCE];

/// YMF278B Wave LFO 24-bit phase increments per 44,100 Hz sample (`0.168..7.066 Hz`).
pub const WAVE_LFO_INC: [u32; 8] = [64, 768, 1216, 1600, 1984, 2240, 2368, 2688];

/// YMF278B Wave AM peak attenuation depth in 0.1875 dB (9-bit EG) units (`0..12.4 dB`).
pub const WAVE_AM_DEPTH: [u16; 8] = [0, 9, 19, 28, 38, 47, 57, 66];

/// YMF278B Wave VIB peak F-number shift scale (in 1/1024ths of base pitch, `0..±79 cents`).
pub const WAVE_VIB_DEPTH: [i32; 8] = [0, 2, 3, 4, 6, 12, 24, 48];

/// Compute Key Scale Level attenuation in 0.1875 dB (9-bit EG) units.
#[inline]
pub fn calc_ksl(ksl: u8, block: u8, fnum: u16) -> u16 {
    if ksl == 0 {
        return 0;
    }
    let raw = KSL_BASE[usize::from((fnum >> 6) & 0x0F)] - 16 * (7 - i32::from(block & 0x07));
    if raw <= 0 {
        return 0;
    }
    let val = (raw as u16) << 1;
    match ksl & 0x03 {
        1 => val >> 1, // 3.0 dB/oct
        2 => val >> 2, // 1.5 dB/oct
        3 => val,      // 6.0 dB/oct
        _ => 0,
    }
}

/// Compute one-sample 9-bit EG attenuation increment for `effective_rate` (`0..=63`).
#[inline]
pub fn eg_rate_inc(effective_rate: u8, eg_timer: u32) -> u16 {
    if effective_rate < 4 {
        return 0;
    }
    let r = effective_rate.min(63);
    if r >= 48 {
        return u16::from(EG_INC_HIGH[usize::from(r - 48)][(eg_timer & 7) as usize]);
    }
    let shift = 11 - u32::from(r >> 2);
    let mask = (1u32 << shift) - 1;
    if (eg_timer & mask) != 0 {
        return 0;
    }
    let step_idx = ((eg_timer >> shift) & 7) as usize;
    u16::from(EG_INC_LOW[usize::from(r & 3)][step_idx])
}

/// Convert a 9-bit attenuation (`0..=511`, `0.1875 dB/step`) to a 16-bit linear gain (`0..=32768`).
#[inline]
pub fn atten_to_gain_15(atten_9bit: u16) -> i32 {
    if atten_9bit == 0 {
        return 32_768;
    }
    if atten_9bit >= ATTEN_SILENCE {
        return 0;
    }
    let total = u32::from(atten_9bit) << 3;
    let shift = total >> 8;
    if shift >= 15 {
        return 0;
    }
    let frac = (total & 0xFF) as usize;
    (((1024u32 + u32::from(EXP_TABLE[frac])) << 4) >> shift) as i32
}

/// Evaluate all 8 Yamaha OPL3 waveforms (`0..=7`) from 10-bit phase and 4.8 log2 attenuation.
///
/// Output range: `-4084..=+4084`.
/// - `0`: Full sine
/// - `1`: Half-rectified sine (negative half clamped to 0)
/// - `2`: Full-rectified (abs) sine
/// - `3`: Quarter-sine pulse (Q0 and Q2 positive, Q1 and Q3 zero)
/// - `4`: Double-speed sine in first half, zero in second half
/// - `5`: Double-speed abs-sine in first half, zero in second half
/// - `6`: Square wave
/// - `7`: Derived exponential sawtooth / square
#[inline]
pub fn eval_opl3_waveform(phase_10bit: u32, atten_log256: u32, waveform: u8) -> i32 {
    let p = (phase_10bit & 0x3FF) as usize;
    match waveform & 0x07 {
        0 => eval_sine_raw(p, atten_log256, false),
        1 => {
            if (p & 0x200) != 0 {
                0
            } else {
                eval_sine_raw(p, atten_log256, false)
            }
        }
        2 => eval_sine_raw(p & 0x1FF, atten_log256, false),
        3 => {
            if (p & 0x100) != 0 {
                0
            } else {
                eval_sine_raw(p & 0xFF, atten_log256, false)
            }
        }
        4 => {
            if (p & 0x200) != 0 {
                0
            } else {
                eval_sine_raw((p & 0x1FF) << 1, atten_log256, false)
            }
        }
        5 => {
            if (p & 0x200) != 0 {
                0
            } else {
                let p2 = (p & 0x1FF) << 1;
                eval_sine_raw(p2 & 0x1FF, atten_log256, false)
            }
        }
        6 => {
            let negative = (p & 0x200) != 0;
            eval_exp_only(atten_log256, negative)
        }
        7 => {
            let negative = (p & 0x200) != 0;
            let ramp = if negative {
                511 - (p & 0x1FF)
            } else {
                p & 0x1FF
            };
            let total = ((ramp as u32) << 3) + atten_log256;
            eval_exp_only(total, negative)
        }
        _ => unreachable!(),
    }
}

#[inline]
fn eval_sine_raw(p: usize, atten_log256: u32, force_pos: bool) -> i32 {
    let negative = !force_pos && (p & 0x200) != 0;
    let q = p & 0xFF;
    let idx = if (p & 0x100) != 0 { 255 - q } else { q };
    let total = u32::from(LOGSIN_TABLE[idx]) + atten_log256;
    eval_exp_only(total, negative)
}

#[inline]
fn eval_exp_only(total_log256: u32, negative: bool) -> i32 {
    let shift = total_log256 >> 8;
    if shift >= 15 {
        return 0;
    }
    let frac = (total_log256 & 0xFF) as usize;
    let mag = ((1024u32 + u32::from(EXP_TABLE[frac])) << 1) >> shift;
    if negative {
        -(mag as i32)
    } else {
        mag as i32
    }
}
