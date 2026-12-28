// SPDX-License-Identifier: MIT
//! Pure integer fixed-point synthesis lookup tables for Yamaha Y8950 (OPL1 FM).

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

/// Mapping from register operator offset (`0x00..=0x15`) to slot index (`0..18`), or `0xFF` for gaps.
pub const OFFSET_TO_SLOT: [u8; 22] = [
    0, 1, 2, 3, 4, 5, 0xFF, 0xFF, // 0x00..=0x07
    6, 7, 8, 9, 10, 11, 0xFF, 0xFF, // 0x08..=0x0F
    12, 13, 14, 15, 16, 17, // 0x10..=0x15
];

/// Modulator slot index for each of the 9 OPL1 channels.
pub const CH_MOD_SLOT: [usize; 9] = [0, 1, 2, 6, 7, 8, 12, 13, 14];

/// Carrier slot index for each of the 9 OPL1 channels.
pub const CH_CAR_SLOT: [usize; 9] = [3, 4, 5, 9, 10, 11, 15, 16, 17];

/// 8-step EG fractional increment patterns for `rate < 48` (indexed by `rate & 3`).
const EG_INC_LOW: [[u8; 8]; 4] = [
    [0, 1, 0, 1, 0, 1, 0, 1], // 1.00x
    [0, 1, 0, 1, 1, 1, 0, 1], // 1.25x
    [0, 1, 1, 1, 0, 1, 1, 1], // 1.50x
    [0, 1, 1, 1, 1, 1, 1, 1], // 1.75x
];

/// 8-step EG multi-step increment patterns for high rates `48..=63` (9-bit OPL EG).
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

/// Compute Key Scale Level attenuation in 0.1875 dB (9-bit EG) units.
///
/// Hardware KSL register bits: `00` = 0 dB/oct, `01` = 3.0 dB/oct,
/// `10` = 1.5 dB/oct, `11` = 6.0 dB/oct.
#[inline]
pub fn calc_ksl(ksl: u8, block: u8, fnum: u16) -> u16 {
    if ksl == 0 {
        return 0;
    }
    let raw = KSL_BASE[usize::from((fnum >> 6) & 0x0F)] - 16 * (7 - i32::from(block & 0x07));
    if raw <= 0 {
        return 0;
    }
    // Convert from 0.375 dB base (6 dB/oct max 112 -> 42 dB) into 0.1875 dB (9-bit EG) units.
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

/// Evaluate OPL1 pure sine waveform (`-4084..=+4084`) from 10-bit phase and total attenuation.
///
/// `atten_log256` is in 4.8 log2 attenuation units (`8` = 0.1875 dB 9-bit EG step).
#[inline]
pub fn eval_sine(phase_10bit: u32, atten_log256: u32) -> i32 {
    let p = (phase_10bit & 0x3FF) as usize;
    let negative = (p & 0x200) != 0;
    let q = p & 0xFF;
    let idx = if (p & 0x100) != 0 { 255 - q } else { q };
    let total = u32::from(LOGSIN_TABLE[idx]) + atten_log256;
    let shift = total >> 8;
    if shift >= 15 {
        return 0;
    }
    let frac = (total & 0xFF) as usize;
    let mag = ((1024u32 + u32::from(EXP_TABLE[frac])) << 1) >> shift;
    if negative {
        -(mag as i32)
    } else {
        mag as i32
    }
}
