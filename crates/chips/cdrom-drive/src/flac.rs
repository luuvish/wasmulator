// SPDX-License-Identifier: MIT
//! Pure-Rust, `#![forbid(unsafe_code)]`, `no_std + alloc` clean-room FLAC stereo 16-bit audio
//! frame & subframe decoder for CHD v5 (`cdfl` / `flac`) hunks.

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::error::CdError;
use crate::hash::{crc16_flac, crc8_flac};

/// MSB-first bit reader over a byte slice for FLAC frames.
struct FlacBitReader<'a> {
    src: &'a [u8],
    byte_pos: usize,
    bit_pos: u8, // 0..8 bits already consumed from src[byte_pos]
}

impl<'a> FlacBitReader<'a> {
    #[inline]
    fn new(src: &'a [u8]) -> Self {
        Self {
            src,
            byte_pos: 0,
            bit_pos: 0,
        }
    }

    #[inline]
    fn byte_pos(&self) -> usize {
        self.byte_pos
    }

    #[inline]
    fn align_to_byte(&mut self) {
        if self.bit_pos != 0 {
            self.bit_pos = 0;
            self.byte_pos += 1;
        }
    }

    #[inline]
    fn read_u8_aligned(&mut self) -> Result<u8, CdError> {
        debug_assert_eq!(self.bit_pos, 0);
        if self.byte_pos >= self.src.len() {
            return Err(CdError::CorruptedData(String::from("unexpected FLAC EOF")));
        }
        let b = self.src[self.byte_pos];
        self.byte_pos += 1;
        Ok(b)
    }

    fn read_bits_u64(&mut self, mut count: u32) -> Result<u64, CdError> {
        if count == 0 {
            return Ok(0);
        }
        let mut acc = 0u64;
        while count > 0 {
            if self.byte_pos >= self.src.len() {
                return Err(CdError::CorruptedData(String::from("unexpected FLAC EOF")));
            }
            let avail = (8 - self.bit_pos) as u32;
            let take = count.min(avail);
            let shift = avail - take;
            let mask = if take == 8 { 0xFF } else { (1u8 << take) - 1 };
            let bits = (self.src[self.byte_pos] >> shift) & mask;
            acc = (acc << take) | (bits as u64);
            self.bit_pos += take as u8;
            if self.bit_pos == 8 {
                self.bit_pos = 0;
                self.byte_pos += 1;
            }
            count -= take;
        }
        Ok(acc)
    }

    #[inline]
    fn read_bits_u32(&mut self, count: u32) -> Result<u32, CdError> {
        Ok(self.read_bits_u64(count)? as u32)
    }

    #[inline]
    fn read_signed_i32(&mut self, bits: u32) -> Result<i32, CdError> {
        if bits == 0 || bits > 32 {
            return Err(CdError::CorruptedData(format!(
                "invalid FLAC signed sample bit width {bits}"
            )));
        }
        let raw = self.read_bits_u64(bits)?;
        let shift = 64 - bits;
        Ok(((raw << shift) as i64 >> shift) as i32)
    }

    /// Reads a unary-coded non-negative integer (counts `0` bits until a terminating `1` bit).
    fn read_unary(&mut self) -> Result<u32, CdError> {
        let mut zeros = 0u32;
        loop {
            if self.byte_pos >= self.src.len() {
                return Err(CdError::CorruptedData(String::from(
                    "unexpected FLAC EOF in unary code",
                )));
            }
            let byte = self.src[self.byte_pos] << self.bit_pos;
            let avail = (8 - self.bit_pos) as u32;
            let lead = byte.leading_zeros();
            if lead < avail {
                zeros = zeros.saturating_add(lead);
                self.bit_pos += (lead + 1) as u8;
                if self.bit_pos == 8 {
                    self.bit_pos = 0;
                    self.byte_pos += 1;
                }
                return Ok(zeros);
            }
            zeros = zeros.saturating_add(avail);
            self.bit_pos = 0;
            self.byte_pos += 1;
            if zeros > (1 << 24) {
                return Err(CdError::CorruptedData(String::from(
                    "runaway unary quotient in FLAC Rice residual",
                )));
            }
        }
    }

    /// Reads a UTF-8 coded integer from a byte-aligned FLAC frame header.
    fn read_utf8_number(&mut self) -> Result<u64, CdError> {
        let b0 = self.read_u8_aligned()?;
        if (b0 & 0x80) == 0 {
            return Ok(b0 as u64);
        }
        let ones = (!b0).leading_zeros();
        if !(2..=7).contains(&ones) {
            return Err(CdError::CorruptedData(format!(
                "invalid FLAC UTF-8 header byte 0x{b0:02X}"
            )));
        }
        let mask = if ones == 7 {
            0
        } else {
            (1u8 << (7 - ones)) - 1
        };
        let mut val = (b0 & mask) as u64;
        for _ in 1..ones {
            let cont = self.read_u8_aligned()?;
            if (cont & 0xC0) != 0x80 {
                return Err(CdError::CorruptedData(String::from(
                    "invalid FLAC UTF-8 continuation byte",
                )));
            }
            val = (val << 6) | ((cont & 0x3F) as u64);
        }
        Ok(val)
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum ChannelAssignment {
    Independent(usize),
    LeftSide,
    RightSide,
    MidSide,
}

impl ChannelAssignment {
    fn channels(self) -> usize {
        match self {
            Self::Independent(n) => n,
            Self::LeftSide | Self::RightSide | Self::MidSide => 2,
        }
    }

    fn channel_bps(self, ch: usize, base_bps: u32) -> u32 {
        match (self, ch) {
            (Self::LeftSide, 1) | (Self::RightSide, 0) | (Self::MidSide, 1) => base_bps + 1,
            _ => base_bps,
        }
    }
}

/// Decodes FLAC Rice / Rice2 partitioned residuals into `out[start..block_size]`.
fn decode_rice_residual(
    br: &mut FlacBitReader<'_>,
    predictor_order: usize,
    block_size: usize,
    out: &mut [i32],
) -> Result<(), CdError> {
    let method = br.read_bits_u32(2)?;
    let (param_bits, escape_param) = match method {
        0 => (4u32, 15u32), // RICE
        1 => (5u32, 31u32), // RICE2
        _ => {
            return Err(CdError::CorruptedData(format!(
                "unsupported FLAC residual coding method {method}"
            )));
        }
    };

    let partition_order = br.read_bits_u32(4)?;
    let num_partitions = 1usize << partition_order;
    if !block_size.is_multiple_of(num_partitions) {
        return Err(CdError::CorruptedData(String::from(
            "FLAC block size not divisible by Rice partition count",
        )));
    }
    let part_size = block_size / num_partitions;
    if part_size < predictor_order {
        return Err(CdError::CorruptedData(String::from(
            "FLAC Rice partition smaller than predictor order",
        )));
    }

    let mut pos = predictor_order;
    for p in 0..num_partitions {
        let count = if p == 0 {
            part_size - predictor_order
        } else {
            part_size
        };
        let rice_param = br.read_bits_u32(param_bits)?;
        if rice_param == escape_param {
            let unencoded_bps = br.read_bits_u32(5)?;
            if unencoded_bps == 0 {
                for slot in &mut out[pos..pos + count] {
                    *slot = 0;
                }
            } else {
                for slot in &mut out[pos..pos + count] {
                    *slot = br.read_signed_i32(unencoded_bps)?;
                }
            }
        } else {
            for slot in &mut out[pos..pos + count] {
                let q = br.read_unary()?;
                let r = br.read_bits_u32(rice_param)?;
                let folded = (q << rice_param) | r;
                // Zig-zag unfold: 0->0, 1->-1, 2->1, 3->-2, ...
                let signed = ((folded >> 1) as i32) ^ -((folded & 1) as i32);
                *slot = signed;
            }
        }
        pos += count;
    }

    Ok(())
}

/// Decodes one FLAC subframe (Constant, Verbatim, Fixed 0..4, or LPC 1..32).
fn decode_subframe(
    br: &mut FlacBitReader<'_>,
    sub_bps: u32,
    block_size: usize,
    out: &mut [i32],
) -> Result<(), CdError> {
    let zero_pad = br.read_bits_u32(1)?;
    if zero_pad != 0 {
        return Err(CdError::CorruptedData(String::from(
            "FLAC subframe leading pad bit is non-zero",
        )));
    }
    let subframe_type = br.read_bits_u32(6)?;
    let has_wasted = br.read_bits_u32(1)? != 0;
    let wasted = if has_wasted { br.read_unary()? + 1 } else { 0 };
    if wasted >= sub_bps {
        return Err(CdError::CorruptedData(String::from(
            "FLAC subframe wasted bits >= sample bits",
        )));
    }
    let eff_bps = sub_bps - wasted;

    match subframe_type {
        // CONSTANT
        0 => {
            let val = br.read_signed_i32(eff_bps)?;
            out[..block_size].fill(val);
        }
        // VERBATIM
        1 => {
            for slot in &mut out[..block_size] {
                *slot = br.read_signed_i32(eff_bps)?;
            }
        }
        // FIXED (order 0..=4)
        8..=12 => {
            let order = (subframe_type - 8) as usize;
            if order > block_size {
                return Err(CdError::CorruptedData(String::from(
                    "FLAC FIXED predictor order exceeds block size",
                )));
            }
            for slot in &mut out[..order] {
                *slot = br.read_signed_i32(eff_bps)?;
            }
            decode_rice_residual(br, order, block_size, out)?;
            match order {
                0 => {}
                1 => {
                    for i in 1..block_size {
                        out[i] = out[i].wrapping_add(out[i - 1]);
                    }
                }
                2 => {
                    for i in 2..block_size {
                        let pred = (out[i - 1] as i64) * 2 - (out[i - 2] as i64);
                        out[i] = out[i].wrapping_add(pred as i32);
                    }
                }
                3 => {
                    for i in 3..block_size {
                        let pred =
                            (out[i - 1] as i64) * 3 - (out[i - 2] as i64) * 3 + (out[i - 3] as i64);
                        out[i] = out[i].wrapping_add(pred as i32);
                    }
                }
                4 => {
                    for i in 4..block_size {
                        let pred = (out[i - 1] as i64) * 4 - (out[i - 2] as i64) * 6
                            + (out[i - 3] as i64) * 4
                            - (out[i - 4] as i64);
                        out[i] = out[i].wrapping_add(pred as i32);
                    }
                }
                _ => unreachable!(),
            }
        }
        // LPC (order 1..=32)
        32..=63 => {
            let order = (subframe_type - 32 + 1) as usize;
            if order > block_size {
                return Err(CdError::CorruptedData(String::from(
                    "FLAC LPC predictor order exceeds block size",
                )));
            }
            for slot in &mut out[..order] {
                *slot = br.read_signed_i32(eff_bps)?;
            }
            let precision_raw = br.read_bits_u32(4)?;
            if precision_raw == 15 {
                return Err(CdError::CorruptedData(String::from(
                    "invalid FLAC LPC precision 15",
                )));
            }
            let qlp_precision = precision_raw + 1;
            let qlp_shift = br.read_signed_i32(5)?;
            if qlp_shift < 0 {
                return Err(CdError::CorruptedData(String::from(
                    "negative FLAC LPC shift",
                )));
            }
            let mut coeffs = [0i64; 32];
            for coeff in &mut coeffs[..order] {
                *coeff = br.read_signed_i32(qlp_precision)? as i64;
            }
            decode_rice_residual(br, order, block_size, out)?;
            for i in order..block_size {
                let mut sum = 0i64;
                for (j, &c) in coeffs[..order].iter().enumerate() {
                    sum += c * (out[i - j - 1] as i64);
                }
                out[i] = out[i].wrapping_add((sum >> qlp_shift) as i32);
            }
        }
        other => {
            return Err(CdError::CorruptedData(format!(
                "reserved FLAC subframe type {other}"
            )));
        }
    }

    if wasted > 0 {
        for slot in &mut out[..block_size] {
            *slot = slot.wrapping_shl(wasted);
        }
    }

    Ok(())
}

/// Decodes a single raw FLAC stereo 16-bit frame from `src`, appending `(left, right)` samples
/// to `out_pairs` and returning the exact number of input bytes consumed.
fn decode_one_stereo_frame(
    src: &[u8],
    out_pairs: &mut Vec<(i16, i16)>,
    ch_buf_l: &mut Vec<i32>,
    ch_buf_r: &mut Vec<i32>,
) -> Result<usize, CdError> {
    let mut br = FlacBitReader::new(src);
    let sync_and_flags = br.read_bits_u32(16)?;
    if (sync_and_flags & 0xFFFC) != 0xFFF8 {
        return Err(CdError::CorruptedData(format!(
            "invalid FLAC frame sync 0x{sync_and_flags:04X}"
        )));
    }
    if (sync_and_flags & 0x0002) != 0 {
        return Err(CdError::CorruptedData(String::from(
            "FLAC frame header reserved bit is set",
        )));
    }

    let bs_code = br.read_bits_u32(4)?;
    let sr_code = br.read_bits_u32(4)?;
    let ch_code = br.read_bits_u32(4)?;
    let bps_code = br.read_bits_u32(3)?;
    let reserved = br.read_bits_u32(1)?;
    if reserved != 0 {
        return Err(CdError::CorruptedData(String::from(
            "FLAC frame header trailing reserved bit is set",
        )));
    }

    // Frame or sample index (UTF-8 coded).
    let _frame_or_sample = br.read_utf8_number()?;

    let block_size = match bs_code {
        1 => 192usize,
        2..=5 => 576usize << (bs_code - 2),
        6 => (br.read_u8_aligned()? as usize) + 1,
        7 => {
            let hi = br.read_u8_aligned()? as usize;
            let lo = br.read_u8_aligned()? as usize;
            ((hi << 8) | lo) + 1
        }
        8..=15 => 256usize << (bs_code - 8),
        _ => {
            return Err(CdError::CorruptedData(String::from(
                "reserved FLAC block size code 0",
            )));
        }
    };

    // Consume uncommon sample rate bytes if present.
    match sr_code {
        12 => {
            let _ = br.read_u8_aligned()?;
        }
        13 | 14 => {
            let _ = br.read_u8_aligned()?;
            let _ = br.read_u8_aligned()?;
        }
        15 => {
            return Err(CdError::CorruptedData(String::from(
                "invalid FLAC sample rate code 15",
            )));
        }
        _ => {}
    }

    let header_end = br.byte_pos();
    let expected_crc8 = br.read_u8_aligned()?;
    let actual_crc8 = crc8_flac(&src[..header_end]);
    if actual_crc8 != expected_crc8 {
        return Err(CdError::CorruptedData(format!(
            "FLAC frame CRC-8 mismatch: expected 0x{expected_crc8:02X}, got 0x{actual_crc8:02X}"
        )));
    }

    let assignment = match ch_code {
        0 => ChannelAssignment::Independent(1),
        1 => ChannelAssignment::Independent(2),
        8 => ChannelAssignment::LeftSide,
        9 => ChannelAssignment::RightSide,
        10 => ChannelAssignment::MidSide,
        other => {
            return Err(CdError::UnsupportedCodec(format!(
                "unsupported FLAC channel assignment {other} for CD audio"
            )));
        }
    };

    let base_bps = match bps_code {
        0 | 4 => 16u32, // 0 = from STREAMINFO (CD audio is always 16-bit)
        1 => 8,
        2 => 12,
        5 => 20,
        6 => 24,
        7 => 32,
        other => {
            return Err(CdError::CorruptedData(format!(
                "reserved FLAC sample size code {other}"
            )));
        }
    };

    ch_buf_l.resize(block_size, 0);
    ch_buf_r.resize(block_size, 0);

    let num_ch = assignment.channels();
    decode_subframe(
        &mut br,
        assignment.channel_bps(0, base_bps),
        block_size,
        ch_buf_l,
    )?;
    if num_ch == 2 {
        decode_subframe(
            &mut br,
            assignment.channel_bps(1, base_bps),
            block_size,
            ch_buf_r,
        )?;
    }

    br.align_to_byte();
    let body_end = br.byte_pos();
    let crc_hi = br.read_u8_aligned()? as u16;
    let crc_lo = br.read_u8_aligned()? as u16;
    let expected_crc16 = (crc_hi << 8) | crc_lo;
    let actual_crc16 = crc16_flac(&src[..body_end]);
    if actual_crc16 != expected_crc16 {
        return Err(CdError::CorruptedData(format!(
            "FLAC frame CRC-16 mismatch: expected 0x{expected_crc16:04X}, got 0x{actual_crc16:04X}"
        )));
    }

    // Reconstruct stereo 16-bit pairs.
    match assignment {
        ChannelAssignment::Independent(1) => {
            for &s in &ch_buf_l[..block_size] {
                let sample = s.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
                out_pairs.push((sample, sample));
            }
        }
        ChannelAssignment::Independent(2) => {
            for i in 0..block_size {
                let l = ch_buf_l[i].clamp(i16::MIN as i32, i16::MAX as i32) as i16;
                let r = ch_buf_r[i].clamp(i16::MIN as i32, i16::MAX as i32) as i16;
                out_pairs.push((l, r));
            }
        }
        ChannelAssignment::LeftSide => {
            for i in 0..block_size {
                let l = ch_buf_l[i];
                let side = ch_buf_r[i];
                let r = l - side;
                out_pairs.push((
                    l.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
                    r.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
                ));
            }
        }
        ChannelAssignment::RightSide => {
            for i in 0..block_size {
                let side = ch_buf_l[i];
                let r = ch_buf_r[i];
                let l = r + side;
                out_pairs.push((
                    l.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
                    r.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
                ));
            }
        }
        ChannelAssignment::MidSide => {
            for i in 0..block_size {
                let side = ch_buf_r[i];
                let mid = (ch_buf_l[i] << 1) | (side & 1);
                let l = (mid + side) >> 1;
                let r = (mid - side) >> 1;
                out_pairs.push((
                    l.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
                    r.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
                ));
            }
        }
        _ => unreachable!(),
    }

    Ok(br.byte_pos())
}

/// Decodes raw FLAC stereo 16-bit frames until `expected_stereo_samples` pairs have been produced.
///
/// Returns `(samples, bytes_consumed)` so CHD `cdfl` can immediately decode the trailing
/// subchannel deflate stream starting at `src[bytes_consumed..]`.
pub fn decode_flac_frames_stereo_i16(
    src: &[u8],
    expected_stereo_samples: usize,
) -> Result<(Vec<(i16, i16)>, usize), CdError> {
    let mut out = Vec::with_capacity(expected_stereo_samples);
    let mut ch_l = vec![0i32; 4096];
    let mut ch_r = vec![0i32; 4096];
    let mut offset = 0usize;

    while out.len() < expected_stereo_samples {
        if offset >= src.len() {
            return Err(CdError::CorruptedData(format!(
                "FLAC stream ended after {} stereo samples (expected {expected_stereo_samples})",
                out.len()
            )));
        }
        let consumed = decode_one_stereo_frame(&src[offset..], &mut out, &mut ch_l, &mut ch_r)?;
        offset += consumed;
    }

    if out.len() > expected_stereo_samples {
        out.truncate(expected_stereo_samples);
    }
    Ok((out, offset))
}

/// Decodes raw FLAC stereo 16-bit audio directly into raw bytes (`big_endian = true` for CHD
/// `cdfl` / `flac` `'B'`, `big_endian = false` for `flac` `'L'`), returning exact bytes consumed.
pub fn decode_flac_pcm_bytes(
    src: &[u8],
    dest: &mut [u8],
    big_endian: bool,
) -> Result<usize, CdError> {
    if !dest.len().is_multiple_of(4) {
        return Err(CdError::InvalidFormat(format!(
            "FLAC stereo 16-bit destination length {} not multiple of 4",
            dest.len()
        )));
    }
    let stereo_samples = dest.len() / 4;
    let (pairs, consumed) = decode_flac_frames_stereo_i16(src, stereo_samples)?;
    for (dst_chunk, &(l, r)) in dest.chunks_exact_mut(4).zip(pairs.iter()) {
        let lb = if big_endian {
            l.to_be_bytes()
        } else {
            l.to_le_bytes()
        };
        let rb = if big_endian {
            r.to_be_bytes()
        } else {
            r.to_le_bytes()
        };
        dst_chunk[0] = lb[0];
        dst_chunk[1] = lb[1];
        dst_chunk[2] = rb[0];
        dst_chunk[3] = rb[1];
    }
    Ok(consumed)
}
