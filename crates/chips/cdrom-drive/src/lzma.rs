// SPDX-License-Identifier: MIT
//! Pure-Rust, `#![forbid(unsafe_code)]`, `no_std + alloc` clean-room LZMA decoder
//! for CHD v5 (`lzma` / `cdlz`) hunk decompression.

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::error::CdError;

const NUM_BIT_MODEL_TOTAL_BITS: u32 = 11;
const BIT_MODEL_TOTAL: u16 = 1 << NUM_BIT_MODEL_TOTAL_BITS; // 2048
const INIT_PROB: u16 = BIT_MODEL_TOTAL / 2; // 1024
const NUM_MOVE_BITS: u32 = 5;
const TOP_VALUE: u32 = 1 << 24;

const NUM_STATES: usize = 12;
const NUM_POS_STATES_MAX: usize = 16;
const NUM_LEN_TO_POS_STATES: usize = 4;
const START_POS_MODEL_INDEX: usize = 4;
const END_POS_MODEL_INDEX: usize = 14;
const NUM_FULL_DISTANCES: usize = 1 << (END_POS_MODEL_INDEX / 2); // 128
const NUM_ALIGN_BITS: usize = 4;
const MATCH_MIN_LEN: usize = 2;

/// LZMA coding properties (`lc`, `lp`, `pb`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct LzmaProps {
    /// Number of literal context bits (`0..=8`, CHD default `3`).
    pub lc: u8,
    /// Number of literal position bits (`0..=4`, CHD default `0`).
    pub lp: u8,
    /// Number of position bits (`0..=4`, CHD default `2`).
    pub pb: u8,
}

impl Default for LzmaProps {
    #[inline]
    fn default() -> Self {
        Self::CHD_DEFAULT
    }
}

impl LzmaProps {
    /// Fixed properties used by CHD v5 `lzma` and `cdlz` hunks (`lc=3, lp=0, pb=2`).
    pub const CHD_DEFAULT: Self = Self {
        lc: 3,
        lp: 0,
        pb: 2,
    };

    /// Decodes a standard 1-byte LZMA properties value (`(pb * 5 + lp) * 9 + lc`, `< 225`).
    pub fn from_byte(byte: u8) -> Result<Self, CdError> {
        if byte >= 9 * 5 * 5 {
            return Err(CdError::CorruptedData(format!(
                "invalid LZMA properties byte 0x{byte:02X}"
            )));
        }
        let lc = byte % 9;
        let rem = byte / 9;
        let lp = rem % 5;
        let pb = rem / 5;
        Ok(Self { lc, lp, pb })
    }

    /// Encodes properties into the standard 1-byte LZMA properties byte.
    #[inline]
    pub const fn to_byte(self) -> u8 {
        (self.pb * 5 + self.lp) * 9 + self.lc
    }

    /// Validates parameter bounds.
    pub fn validate(self) -> Result<(), CdError> {
        if self.lc > 8 || self.lp > 4 || self.pb > 4 || (self.lc + self.lp) > 8 {
            return Err(CdError::CorruptedData(format!(
                "invalid LZMA props lc={} lp={} pb={}",
                self.lc, self.lp, self.pb
            )));
        }
        Ok(())
    }
}

/// LZMA range decoder state.
struct RangeDecoder<'a> {
    src: &'a [u8],
    pos: usize,
    range: u32,
    code: u32,
    overread: usize,
}

impl<'a> RangeDecoder<'a> {
    fn new(src: &'a [u8]) -> Result<Self, CdError> {
        if src.len() < 5 {
            return Err(CdError::CorruptedData(String::from(
                "LZMA stream shorter than 5-byte range coder header",
            )));
        }
        if src[0] != 0x00 {
            return Err(CdError::CorruptedData(format!(
                "invalid LZMA leading byte 0x{:02X} (expected 0x00)",
                src[0]
            )));
        }
        let code = u32::from_be_bytes([src[1], src[2], src[3], src[4]]);
        Ok(Self {
            src,
            pos: 5,
            range: 0xFFFF_FFFF,
            code,
            overread: 0,
        })
    }

    #[inline]
    fn normalize(&mut self) -> Result<(), CdError> {
        if self.range < TOP_VALUE {
            self.range <<= 8;
            let next_byte = if self.pos < self.src.len() {
                let b = self.src[self.pos];
                self.pos += 1;
                b
            } else {
                self.overread += 1;
                if self.overread > 8 {
                    return Err(CdError::CorruptedData(String::from(
                        "unexpected EOF inside LZMA range stream",
                    )));
                }
                0
            };
            self.code = (self.code << 8) | (next_byte as u32);
        }
        Ok(())
    }

    #[inline]
    fn decode_bit(&mut self, prob: &mut u16) -> Result<u32, CdError> {
        let p = *prob as u32;
        let bound = (self.range >> NUM_BIT_MODEL_TOTAL_BITS) * p;
        let bit = if self.code < bound {
            self.range = bound;
            *prob += (BIT_MODEL_TOTAL - *prob) >> NUM_MOVE_BITS;
            0
        } else {
            self.range -= bound;
            self.code -= bound;
            *prob -= *prob >> NUM_MOVE_BITS;
            1
        };
        self.normalize()?;
        Ok(bit)
    }

    fn decode_direct_bits(&mut self, num_bits: usize) -> Result<u32, CdError> {
        let mut res = 0u32;
        for _ in 0..num_bits {
            self.range >>= 1;
            res <<= 1;
            if self.code >= self.range {
                self.code -= self.range;
                res |= 1;
            }
            self.normalize()?;
        }
        Ok(res)
    }

    fn decode_bit_tree(&mut self, probs: &mut [u16], num_bits: usize) -> Result<usize, CdError> {
        let mut m = 1usize;
        for _ in 0..num_bits {
            let bit = self.decode_bit(&mut probs[m])? as usize;
            m = (m << 1) | bit;
        }
        Ok(m - (1 << num_bits))
    }

    fn decode_reverse_bit_tree(
        &mut self,
        probs: &mut [u16],
        num_bits: usize,
    ) -> Result<usize, CdError> {
        let mut m = 1usize;
        let mut symbol = 0usize;
        for i in 0..num_bits {
            let bit = self.decode_bit(&mut probs[m])? as usize;
            m = (m << 1) | bit;
            symbol |= bit << i;
        }
        Ok(symbol)
    }
}

struct LenDecoder {
    choice: u16,
    choice2: u16,
    low: [[u16; 8]; NUM_POS_STATES_MAX],
    mid: [[u16; 8]; NUM_POS_STATES_MAX],
    high: [u16; 256],
}

impl LenDecoder {
    fn new() -> Self {
        Self {
            choice: INIT_PROB,
            choice2: INIT_PROB,
            low: [[INIT_PROB; 8]; NUM_POS_STATES_MAX],
            mid: [[INIT_PROB; 8]; NUM_POS_STATES_MAX],
            high: [INIT_PROB; 256],
        }
    }

    fn decode(&mut self, rc: &mut RangeDecoder<'_>, pos_state: usize) -> Result<usize, CdError> {
        if rc.decode_bit(&mut self.choice)? == 0 {
            rc.decode_bit_tree(&mut self.low[pos_state], 3)
        } else if rc.decode_bit(&mut self.choice2)? == 0 {
            Ok(8 + rc.decode_bit_tree(&mut self.mid[pos_state], 3)?)
        } else {
            Ok(16 + rc.decode_bit_tree(&mut self.high, 8)?)
        }
    }
}

#[inline]
const fn update_state_literal(state: usize) -> usize {
    if state < 4 {
        0
    } else if state < 10 {
        state - 3
    } else {
        state - 6
    }
}

#[inline]
const fn update_state_match(state: usize) -> usize {
    if state < 7 {
        7
    } else {
        10
    }
}

#[inline]
const fn update_state_rep(state: usize) -> usize {
    if state < 7 {
        8
    } else {
        11
    }
}

#[inline]
const fn update_state_short_rep(state: usize) -> usize {
    if state < 7 {
        9
    } else {
        11
    }
}

/// Decodes a raw LZMA stream (starting directly at the 5-byte range coder header, as stored in
/// CHD v5 `lzma` and `cdlz` hunks) into `out` of exact uncompressed size `expected_len`.
pub fn decode_lzma_raw(
    src: &[u8],
    props: LzmaProps,
    expected_len: usize,
) -> Result<Vec<u8>, CdError> {
    let mut out = Vec::with_capacity(expected_len);
    decode_lzma_raw_into(src, props, expected_len, &mut out)?;
    Ok(out)
}

/// Decodes a raw LZMA stream into an existing output buffer (cleared and filled to `expected_len`).
pub fn decode_lzma_raw_into(
    src: &[u8],
    props: LzmaProps,
    expected_len: usize,
    out: &mut Vec<u8>,
) -> Result<(), CdError> {
    props.validate()?;
    out.clear();
    if expected_len == 0 {
        return Ok(());
    }
    out.reserve(expected_len);

    let mut rc = RangeDecoder::new(src)?;

    let pb_mask = (1usize << props.pb) - 1;
    let lp_mask = (1usize << props.lp) - 1;
    let lc = props.lc as usize;

    let mut is_match = [INIT_PROB; NUM_STATES * NUM_POS_STATES_MAX];
    let mut is_rep = [INIT_PROB; NUM_STATES];
    let mut is_rep_g0 = [INIT_PROB; NUM_STATES];
    let mut is_rep_g1 = [INIT_PROB; NUM_STATES];
    let mut is_rep_g2 = [INIT_PROB; NUM_STATES];
    let mut is_rep0_long = [INIT_PROB; NUM_STATES * NUM_POS_STATES_MAX];
    let mut pos_slot_decoder = [[INIT_PROB; 64]; NUM_LEN_TO_POS_STATES];
    let mut pos_decoders = [INIT_PROB; 1 + NUM_FULL_DISTANCES - END_POS_MODEL_INDEX];
    let mut pos_align_decoder = [INIT_PROB; 1 << NUM_ALIGN_BITS];
    let mut len_decoder = LenDecoder::new();
    let mut rep_len_decoder = LenDecoder::new();
    let mut lit_probs = vec![INIT_PROB; 0x300usize << (props.lc + props.lp)];

    let mut state: usize = 0;
    let mut rep0: usize = 0;
    let mut rep1: usize = 0;
    let mut rep2: usize = 0;
    let mut rep3: usize = 0;

    while out.len() < expected_len {
        let pos_state = out.len() & pb_mask;
        let state_pos = (state << 4) + pos_state;

        if rc.decode_bit(&mut is_match[state_pos])? == 0 {
            // Literal byte.
            let prev_byte = out.last().copied().unwrap_or(0) as usize;
            let lit_state = ((out.len() & lp_mask) << lc) + (prev_byte >> (8 - lc));
            let probs = &mut lit_probs[lit_state * 0x300..(lit_state + 1) * 0x300];

            let byte = if state < 7 {
                let mut sym = 1usize;
                while sym < 0x100 {
                    let bit = rc.decode_bit(&mut probs[sym])? as usize;
                    sym = (sym << 1) | bit;
                }
                (sym & 0xFF) as u8
            } else {
                let dist = rep0 + 1;
                if dist > out.len() {
                    return Err(CdError::CorruptedData(String::from(
                        "LZMA matched literal distance exceeds output buffer",
                    )));
                }
                let mut match_byte = out[out.len() - dist] as usize;
                let mut sym = 1usize;
                while sym < 0x100 {
                    let match_bit = (match_byte >> 7) & 1;
                    match_byte <<= 1;
                    let bit = rc.decode_bit(&mut probs[((1 + match_bit) << 8) + sym])? as usize;
                    sym = (sym << 1) | bit;
                    if match_bit != bit {
                        while sym < 0x100 {
                            let b = rc.decode_bit(&mut probs[sym])? as usize;
                            sym = (sym << 1) | b;
                        }
                        break;
                    }
                }
                (sym & 0xFF) as u8
            };

            out.push(byte);
            state = update_state_literal(state);
        } else {
            // Match or Rep match.
            let len = if rc.decode_bit(&mut is_rep[state])? != 0 {
                if rc.decode_bit(&mut is_rep_g0[state])? == 0 {
                    if rc.decode_bit(&mut is_rep0_long[state_pos])? == 0 {
                        // ShortRep (length 1).
                        let dist = rep0 + 1;
                        if dist > out.len() {
                            return Err(CdError::CorruptedData(String::from(
                                "LZMA short rep distance exceeds output buffer",
                            )));
                        }
                        let b = out[out.len() - dist];
                        out.push(b);
                        state = update_state_short_rep(state);
                        continue;
                    }
                } else {
                    let dist = if rc.decode_bit(&mut is_rep_g1[state])? == 0 {
                        rep1
                    } else {
                        let d = if rc.decode_bit(&mut is_rep_g2[state])? == 0 {
                            rep2
                        } else {
                            let d3 = rep3;
                            rep3 = rep2;
                            d3
                        };
                        rep2 = rep1;
                        d
                    };
                    rep1 = rep0;
                    rep0 = dist;
                }
                let l = rep_len_decoder.decode(&mut rc, pos_state)? + MATCH_MIN_LEN;
                state = update_state_rep(state);
                l
            } else {
                rep3 = rep2;
                rep2 = rep1;
                rep1 = rep0;
                let l = len_decoder.decode(&mut rc, pos_state)? + MATCH_MIN_LEN;
                state = update_state_match(state);

                let len_to_pos = (l - MATCH_MIN_LEN).min(NUM_LEN_TO_POS_STATES - 1);
                let pos_slot = rc.decode_bit_tree(&mut pos_slot_decoder[len_to_pos], 6)?;
                if pos_slot < START_POS_MODEL_INDEX {
                    rep0 = pos_slot;
                } else {
                    let num_direct_bits = (pos_slot >> 1) - 1;
                    let mut dist = (2 | (pos_slot & 1)) << num_direct_bits;
                    if pos_slot < END_POS_MODEL_INDEX {
                        let base = dist - pos_slot;
                        dist +=
                            rc.decode_reverse_bit_tree(&mut pos_decoders[base..], num_direct_bits)?;
                    } else {
                        let high_bits =
                            rc.decode_direct_bits(num_direct_bits - NUM_ALIGN_BITS)? as usize;
                        dist += high_bits << NUM_ALIGN_BITS;
                        dist +=
                            rc.decode_reverse_bit_tree(&mut pos_align_decoder, NUM_ALIGN_BITS)?;
                        if dist == 0xFFFF_FFFF {
                            // End-of-stream marker.
                            break;
                        }
                    }
                    rep0 = dist;
                }
                l
            };

            let dist = rep0 + 1;
            if dist > out.len() {
                return Err(CdError::CorruptedData(format!(
                    "LZMA match distance {dist} exceeds current output length {}",
                    out.len()
                )));
            }
            let copy_len = len.min(expected_len - out.len());
            for _ in 0..copy_len {
                let b = out[out.len() - dist];
                out.push(b);
            }
        }
    }

    if out.len() != expected_len {
        return Err(CdError::CorruptedData(format!(
            "LZMA decoded {} bytes, expected {expected_len}",
            out.len()
        )));
    }
    Ok(())
}

/// Decodes a standard 5-byte-properties-prefixed LZMA stream (`[props, dict_le(4), range...]`).
pub fn decode_lzma_with_props(src: &[u8], expected_len: usize) -> Result<Vec<u8>, CdError> {
    if src.len() < 10 {
        return Err(CdError::CorruptedData(String::from(
            "LZMA-with-props stream shorter than 10 bytes",
        )));
    }
    let props = LzmaProps::from_byte(src[0])?;
    decode_lzma_raw(&src[5..], props, expected_len)
}
