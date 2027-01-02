// SPDX-License-Identifier: MIT
//! Comprehensive unit & integration test suite for `wasmulator-cdrom-drive`.

use wasmulator_cdrom_drive::hash::{crc16_ccitt, crc16_flac, crc32_ieee, crc8_flac};
use wasmulator_cdrom_drive::*;
use wasmulator_core_api::{BlockStorage, MemoryBlockStorage};

// ============================================================================
// Test Helpers: Clean-Room Synthetic ISO9660 Builder
// ============================================================================

struct IsoFileSpec<'a> {
    name: &'a str,
    data: &'a [u8],
}

fn write_iso_dir_record(buf: &mut Vec<u8>, name_bytes: &[u8], lba: u32, size: u32, flags: u8) {
    let mut rec_len = 33 + name_bytes.len();
    if !rec_len.is_multiple_of(2) {
        rec_len += 1;
    }
    let start = buf.len();
    buf.resize(start + rec_len, 0);
    buf[start] = rec_len as u8;
    buf[start + 2..start + 6].copy_from_slice(&lba.to_le_bytes());
    buf[start + 6..start + 10].copy_from_slice(&lba.to_be_bytes());
    buf[start + 10..start + 14].copy_from_slice(&size.to_le_bytes());
    buf[start + 14..start + 18].copy_from_slice(&size.to_be_bytes());
    buf[start + 25] = flags;
    buf[start + 28..start + 30].copy_from_slice(&1u16.to_le_bytes());
    buf[start + 30..start + 32].copy_from_slice(&1u16.to_be_bytes());
    buf[start + 32] = name_bytes.len() as u8;
    buf[start + 33..start + 33 + name_bytes.len()].copy_from_slice(name_bytes);
}

/// Builds a valid synthetic ISO9660 disc image (2048 bytes/sector) containing root files and
/// an optional `BIN` subdirectory.
fn build_synthetic_iso9660_sectors(
    volume_id: &str,
    root_files: &[IsoFileSpec<'_>],
    subdir_name: Option<&str>,
    subdir_files: &[IsoFileSpec<'_>],
) -> Vec<[u8; USER_DATA_SIZE]> {
    // Layout:
    // LBA 0..16: system area (zeros)
    // LBA 16: Primary Volume Descriptor
    // LBA 17: Volume Descriptor Set Terminator
    // LBA 18: Root directory extent (1 sector)
    // LBA 19: Optional subdirectory extent (1 sector)
    // LBA 20+: File data extents
    let root_lba = 18u32;
    let subdir_lba = 19u32;
    let mut next_lba = if subdir_name.is_some() { 20u32 } else { 19u32 };

    let mut root_dir = Vec::new();
    write_iso_dir_record(
        &mut root_dir,
        &[0x00],
        root_lba,
        USER_DATA_SIZE as u32,
        0x02,
    );
    write_iso_dir_record(
        &mut root_dir,
        &[0x01],
        root_lba,
        USER_DATA_SIZE as u32,
        0x02,
    );

    let mut file_extents: Vec<(u32, &[u8])> = Vec::new();
    for f in root_files {
        let lba = next_lba;
        let sectors = (f.data.len() as u32).div_ceil(USER_DATA_SIZE as u32).max(1);
        next_lba += sectors;
        write_iso_dir_record(
            &mut root_dir,
            f.name.as_bytes(),
            lba,
            f.data.len() as u32,
            0x00,
        );
        file_extents.push((lba, f.data));
    }

    let mut sub_dir = Vec::new();
    if let Some(dname) = subdir_name {
        write_iso_dir_record(
            &mut root_dir,
            dname.as_bytes(),
            subdir_lba,
            USER_DATA_SIZE as u32,
            0x02,
        );
        write_iso_dir_record(
            &mut sub_dir,
            &[0x00],
            subdir_lba,
            USER_DATA_SIZE as u32,
            0x02,
        );
        write_iso_dir_record(&mut sub_dir, &[0x01], root_lba, USER_DATA_SIZE as u32, 0x02);
        for f in subdir_files {
            let lba = next_lba;
            let sectors = (f.data.len() as u32).div_ceil(USER_DATA_SIZE as u32).max(1);
            next_lba += sectors;
            write_iso_dir_record(
                &mut sub_dir,
                f.name.as_bytes(),
                lba,
                f.data.len() as u32,
                0x00,
            );
            file_extents.push((lba, f.data));
        }
    }

    let total_sectors = next_lba.max(24) as usize;
    let mut sectors = vec![[0u8; USER_DATA_SIZE]; total_sectors];

    // PVD at LBA 16.
    let pvd = &mut sectors[16];
    pvd[0] = 0x01;
    pvd[1..6].copy_from_slice(b"CD001");
    pvd[6] = 0x01;
    let sys_id = b"PLAYSTATION                     ";
    pvd[8..40].copy_from_slice(sys_id);
    let mut vol_field = [b' '; 32];
    let vbytes = volume_id.as_bytes();
    let vlen = vbytes.len().min(32);
    vol_field[..vlen].copy_from_slice(&vbytes[..vlen]);
    pvd[40..72].copy_from_slice(&vol_field);
    pvd[80..84].copy_from_slice(&(total_sectors as u32).to_le_bytes());
    pvd[84..88].copy_from_slice(&(total_sectors as u32).to_be_bytes());
    pvd[128..130].copy_from_slice(&(USER_DATA_SIZE as u16).to_le_bytes());
    pvd[130..132].copy_from_slice(&(USER_DATA_SIZE as u16).to_be_bytes());
    let mut root_rec = Vec::new();
    write_iso_dir_record(
        &mut root_rec,
        &[0x00],
        root_lba,
        USER_DATA_SIZE as u32,
        0x02,
    );
    pvd[156..156 + root_rec.len()].copy_from_slice(&root_rec);

    // Terminator at LBA 17.
    sectors[17][0] = 0xFF;
    sectors[17][1..6].copy_from_slice(b"CD001");
    sectors[17][6] = 0x01;

    // Directories.
    sectors[root_lba as usize][..root_dir.len()].copy_from_slice(&root_dir);
    if subdir_name.is_some() {
        sectors[subdir_lba as usize][..sub_dir.len()].copy_from_slice(&sub_dir);
    }

    // File extents.
    for (lba, data) in file_extents {
        for (i, chunk) in data.chunks(USER_DATA_SIZE).enumerate() {
            sectors[lba as usize + i][..chunk.len()].copy_from_slice(chunk);
        }
    }

    sectors
}

/// Builds a valid synthetic `PS-X EXE` binary with 2048-byte header + payload.
fn build_synthetic_psx_exe(
    pc: u32,
    gp: u32,
    load_addr: u32,
    sp_base: u32,
    marker: &str,
    payload: &[u8],
) -> Vec<u8> {
    let mut exe = vec![0u8; PSX_EXE_HEADER_SIZE + payload.len()];
    exe[0..8].copy_from_slice(PSX_EXE_MAGIC);
    exe[0x10..0x14].copy_from_slice(&pc.to_le_bytes());
    exe[0x14..0x18].copy_from_slice(&gp.to_le_bytes());
    exe[0x18..0x1C].copy_from_slice(&load_addr.to_le_bytes());
    exe[0x1C..0x20].copy_from_slice(&(payload.len() as u32).to_le_bytes());
    exe[0x30..0x34].copy_from_slice(&sp_base.to_le_bytes());
    let mb = marker.as_bytes();
    let mlen = mb.len().min(0x34);
    exe[0x4C..0x4C + mlen].copy_from_slice(&mb[..mlen]);
    exe[PSX_EXE_HEADER_SIZE..].copy_from_slice(payload);
    exe
}

// ============================================================================
// Test Helpers: Clean-Room BitWriter + LZMA Encoder + FLAC Encoder + CHD Builder
// ============================================================================

struct BitWriter {
    bytes: Vec<u8>,
    cur: u8,
    bits: u8,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            cur: 0,
            bits: 0,
        }
    }

    fn write_bits(&mut self, val: u64, count: u32) {
        for i in (0..count).rev() {
            let bit = ((val >> i) & 1) as u8;
            self.cur = (self.cur << 1) | bit;
            self.bits += 1;
            if self.bits == 8 {
                self.bytes.push(self.cur);
                self.cur = 0;
                self.bits = 0;
            }
        }
    }

    fn write_signed(&mut self, val: i32, count: u32) {
        let mask = if count == 32 {
            u32::MAX as u64
        } else {
            (1u64 << count) - 1
        };
        self.write_bits((val as u32 as u64) & mask, count);
    }

    fn write_unary(&mut self, zeros: u32) {
        for _ in 0..zeros {
            self.write_bits(0, 1);
        }
        self.write_bits(1, 1);
    }

    fn align_zero(&mut self) {
        if self.bits > 0 {
            self.cur <<= 8 - self.bits;
            self.bytes.push(self.cur);
            self.cur = 0;
            self.bits = 0;
        }
    }

    fn into_bytes(mut self) -> Vec<u8> {
        self.align_zero();
        self.bytes
    }
}

/// Clean-room LZMA encoder matching `LzmaProps::CHD_DEFAULT` (`lc=3, lp=0, pb=2`).
/// Exercises literals, matched literals, matches (all distance slots), short reps, and rep0..3!
fn encode_lzma_raw_test(data: &[u8]) -> Vec<u8> {
    const INIT_PROB: u16 = 1024;
    const TOP_VALUE: u32 = 1 << 24;

    struct RangeEncoder {
        out: Vec<u8>,
        low: u64,
        range: u32,
        cache: u8,
        cache_size: u64,
    }

    impl RangeEncoder {
        fn new() -> Self {
            Self {
                out: Vec::new(),
                low: 0,
                range: 0xFFFF_FFFF,
                cache: 0,
                cache_size: 1,
            }
        }

        fn shift_low(&mut self) {
            let low_hi = (self.low >> 32) as u32;
            if low_hi != 0 || (self.low as u32) < 0xFF00_0000 {
                let mut temp = self.cache;
                loop {
                    self.out.push(temp.wrapping_add(low_hi as u8));
                    temp = 0xFF;
                    self.cache_size -= 1;
                    if self.cache_size == 0 {
                        break;
                    }
                }
                self.cache = ((self.low as u32) >> 24) as u8;
            }
            self.cache_size += 1;
            self.low = ((self.low as u32) << 8) as u64;
        }

        fn encode_bit(&mut self, prob: &mut u16, bit: u32) {
            let bound = (self.range >> 11) * (*prob as u32);
            if bit == 0 {
                self.range = bound;
                *prob += (2048 - *prob) >> 5;
            } else {
                self.low += bound as u64;
                self.range -= bound;
                *prob -= *prob >> 5;
            }
            if self.range < TOP_VALUE {
                self.range <<= 8;
                self.shift_low();
            }
        }

        fn encode_direct_bits(&mut self, val: u32, num_bits: usize) {
            for i in (0..num_bits).rev() {
                self.range >>= 1;
                if ((val >> i) & 1) != 0 {
                    self.low += self.range as u64;
                }
                if self.range < TOP_VALUE {
                    self.range <<= 8;
                    self.shift_low();
                }
            }
        }

        fn encode_bit_tree(&mut self, probs: &mut [u16], num_bits: usize, sym: usize) {
            let mut m = 1usize;
            for i in (0..num_bits).rev() {
                let bit = (sym >> i) & 1;
                self.encode_bit(&mut probs[m], bit as u32);
                m = (m << 1) | bit;
            }
        }

        fn encode_reverse_bit_tree(&mut self, probs: &mut [u16], num_bits: usize, mut sym: usize) {
            let mut m = 1usize;
            for _ in 0..num_bits {
                let bit = sym & 1;
                self.encode_bit(&mut probs[m], bit as u32);
                m = (m << 1) | bit;
                sym >>= 1;
            }
        }

        fn finish(mut self) -> Vec<u8> {
            for _ in 0..5 {
                self.shift_low();
            }
            self.out
        }
    }

    struct LenEncoder {
        choice: u16,
        choice2: u16,
        low: [[u16; 8]; 16],
        mid: [[u16; 8]; 16],
        high: [u16; 256],
    }

    impl LenEncoder {
        fn new() -> Self {
            Self {
                choice: INIT_PROB,
                choice2: INIT_PROB,
                low: [[INIT_PROB; 8]; 16],
                mid: [[INIT_PROB; 8]; 16],
                high: [INIT_PROB; 256],
            }
        }

        fn encode(&mut self, rc: &mut RangeEncoder, len_minus_2: usize, pos_state: usize) {
            if len_minus_2 < 8 {
                rc.encode_bit(&mut self.choice, 0);
                rc.encode_bit_tree(&mut self.low[pos_state], 3, len_minus_2);
            } else if len_minus_2 < 16 {
                rc.encode_bit(&mut self.choice, 1);
                rc.encode_bit(&mut self.choice2, 0);
                rc.encode_bit_tree(&mut self.mid[pos_state], 3, len_minus_2 - 8);
            } else {
                rc.encode_bit(&mut self.choice, 1);
                rc.encode_bit(&mut self.choice2, 1);
                rc.encode_bit_tree(&mut self.high, 8, len_minus_2 - 16);
            }
        }
    }

    fn dist_to_pos_slot(dist: usize) -> usize {
        if dist < 4 {
            return dist;
        }
        let msb = (usize::BITS - 1 - dist.leading_zeros()) as usize;
        (msb << 1) + ((dist >> (msb - 1)) & 1)
    }

    let mut rc = RangeEncoder::new();
    let mut is_match = [INIT_PROB; 12 * 16];
    let mut is_rep = [INIT_PROB; 12];
    let mut is_rep_g0 = [INIT_PROB; 12];
    let mut is_rep_g1 = [INIT_PROB; 12];
    let mut is_rep_g2 = [INIT_PROB; 12];
    let mut is_rep0_long = [INIT_PROB; 12 * 16];
    let mut pos_slot_enc = [[INIT_PROB; 64]; 4];
    let mut pos_encoders = [INIT_PROB; 1 + 128 - 14];
    let mut pos_align = [INIT_PROB; 16];
    let mut len_enc = LenEncoder::new();
    let mut rep_len_enc = LenEncoder::new();
    let mut lit_probs = vec![INIT_PROB; 0x300usize << 3]; // lc=3, lp=0

    let mut state = 0usize;
    let mut rep = [0usize; 4];
    let mut pos = 0usize;

    while pos < data.len() {
        let pos_state = pos & 3;
        let state_pos = (state << 4) + pos_state;

        // Check for a rep match first (length >= 1 for rep0, >= 2 for rep1..3).
        let mut best_rep: Option<(usize, usize)> = None;
        for (r_idx, &r_dist) in rep.iter().enumerate() {
            let d = r_dist + 1;
            if d <= pos {
                let mut mlen = 0usize;
                let max_l = (data.len() - pos).min(273);
                while mlen < max_l && data[pos - d + mlen] == data[pos + mlen] {
                    mlen += 1;
                }
                if ((r_idx == 0 && mlen >= 1) || mlen >= 2)
                    && best_rep.is_none_or(|(_, bl)| mlen > bl)
                {
                    best_rep = Some((r_idx, mlen));
                }
            }
        }

        // Also search recent window for a regular match (length >= 3).
        let mut best_match: Option<(usize, usize)> = None;
        if pos >= 2 && data.len() - pos >= 3 {
            let search_start = pos.saturating_sub(4096);
            for cand in (search_start..pos).rev() {
                if data[cand] == data[pos]
                    && data[cand + 1] == data[pos + 1]
                    && data[cand + 2] == data[pos + 2]
                {
                    let mut mlen = 3usize;
                    let max_l = (data.len() - pos).min(273);
                    while mlen < max_l && data[cand + mlen] == data[pos + mlen] {
                        mlen += 1;
                    }
                    let dist = pos - cand - 1;
                    if best_match.is_none_or(|(_, bl)| mlen > bl) {
                        best_match = Some((dist, mlen));
                        if mlen >= 32 {
                            break;
                        }
                    }
                }
            }
        }

        let use_rep = match (best_rep, best_match) {
            (Some((_, rl)), Some((_, ml))) => rl >= ml || rl >= 2,
            (Some(_), None) => true,
            _ => false,
        };

        if use_rep {
            let (r_idx, mlen) = best_rep.unwrap();
            rc.encode_bit(&mut is_match[state_pos], 1);
            rc.encode_bit(&mut is_rep[state], 1);
            if r_idx == 0 {
                rc.encode_bit(&mut is_rep_g0[state], 0);
                if mlen == 1 {
                    rc.encode_bit(&mut is_rep0_long[state_pos], 0);
                    state = if state < 7 { 9 } else { 11 };
                    pos += 1;
                    continue;
                } else {
                    rc.encode_bit(&mut is_rep0_long[state_pos], 1);
                }
            } else {
                rc.encode_bit(&mut is_rep_g0[state], 1);
                if r_idx == 1 {
                    rc.encode_bit(&mut is_rep_g1[state], 0);
                } else {
                    rc.encode_bit(&mut is_rep_g1[state], 1);
                    if r_idx == 2 {
                        rc.encode_bit(&mut is_rep_g2[state], 0);
                    } else {
                        rc.encode_bit(&mut is_rep_g2[state], 1);
                    }
                }
                let chosen = rep[r_idx];
                for j in (1..=r_idx).rev() {
                    rep[j] = rep[j - 1];
                }
                rep[0] = chosen;
            }
            rep_len_enc.encode(&mut rc, mlen - 2, pos_state);
            state = if state < 7 { 8 } else { 11 };
            pos += mlen;
        } else if let Some((dist, mlen)) = best_match {
            rc.encode_bit(&mut is_match[state_pos], 1);
            rc.encode_bit(&mut is_rep[state], 0);
            rep[3] = rep[2];
            rep[2] = rep[1];
            rep[1] = rep[0];
            rep[0] = dist;
            len_enc.encode(&mut rc, mlen - 2, pos_state);
            state = if state < 7 { 7 } else { 10 };

            let len_to_pos = (mlen - 2).min(3);
            let slot = dist_to_pos_slot(dist);
            rc.encode_bit_tree(&mut pos_slot_enc[len_to_pos], 6, slot);
            if slot >= 4 {
                let num_direct = (slot >> 1) - 1;
                let base = (2 | (slot & 1)) << num_direct;
                let footer = dist - base;
                if slot < 14 {
                    rc.encode_reverse_bit_tree(
                        &mut pos_encoders[base - slot..],
                        num_direct,
                        footer,
                    );
                } else {
                    rc.encode_direct_bits((footer >> 4) as u32, num_direct - 4);
                    rc.encode_reverse_bit_tree(&mut pos_align, 4, footer & 0x0F);
                }
            }
            pos += mlen;
        } else {
            // Literal
            rc.encode_bit(&mut is_match[state_pos], 0);
            let prev = if pos > 0 { data[pos - 1] } else { 0 } as usize;
            let lit_state = prev >> 5;
            let probs = &mut lit_probs[lit_state * 0x300..(lit_state + 1) * 0x300];
            let byte = data[pos] as usize;
            if state < 7 {
                let mut sym = 1usize;
                for i in (0..8).rev() {
                    let bit = (byte >> i) & 1;
                    rc.encode_bit(&mut probs[sym], bit as u32);
                    sym = (sym << 1) | bit;
                }
            } else {
                let mut match_byte = data[pos - rep[0] - 1] as usize;
                let mut sym = 1usize;
                let mut matched = true;
                for i in (0..8).rev() {
                    let bit = (byte >> i) & 1;
                    if matched {
                        let mbit = (match_byte >> 7) & 1;
                        match_byte <<= 1;
                        rc.encode_bit(&mut probs[((1 + mbit) << 8) + sym], bit as u32);
                        if mbit != bit {
                            matched = false;
                        }
                    } else {
                        rc.encode_bit(&mut probs[sym], bit as u32);
                    }
                    sym = (sym << 1) | bit;
                }
            }
            state = if state < 4 {
                0
            } else if state < 10 {
                state - 3
            } else {
                state - 6
            };
            pos += 1;
        }
    }

    rc.finish()
}

/// Subframe encoding mode selector for clean-room FLAC test encoder.
#[derive(Copy, Clone)]
enum TestFlacSubframeMode {
    Constant,
    Verbatim,
    Fixed(usize), // order 0..=4
    LpcOrder2, // LPC order 2 with quantized coefficients [12, -4] shift 3 (1.5*s[-1] - 0.5*s[-2])
}

#[derive(Copy, Clone)]
enum TestFlacStereoMode {
    Independent,
    LeftSide,
    RightSide,
    MidSide,
}

fn write_rice_partition(
    bw: &mut BitWriter,
    residuals: &[i32],
    use_rice2: bool,
    rice_param: Option<u32>,
) {
    bw.write_bits(if use_rice2 { 1 } else { 0 }, 2);
    bw.write_bits(0, 4); // partition order 0 (1 partition)
    let param_bits = if use_rice2 { 5 } else { 4 };
    let escape = if use_rice2 { 31 } else { 15 };
    match rice_param {
        None => {
            // Unencoded escape partition
            bw.write_bits(escape as u64, param_bits);
            bw.write_bits(18, 5); // 18-bit signed residuals
            for &r in residuals {
                bw.write_signed(r, 18);
            }
        }
        Some(k) => {
            bw.write_bits(k as u64, param_bits);
            for &r in residuals {
                let folded: u32 = if r >= 0 {
                    (r as u32) << 1
                } else {
                    (((-r) as u32) << 1) - 1
                };
                let q = folded >> k;
                let rem = folded & ((1u32 << k) - 1);
                bw.write_unary(q);
                if k > 0 {
                    bw.write_bits(rem as u64, k);
                }
            }
        }
    }
}

fn encode_flac_subframe(
    bw: &mut BitWriter,
    samples: &[i32],
    bps: u32,
    mode: TestFlacSubframeMode,
    wasted_bits: u32,
    use_rice2: bool,
    rice_param: Option<u32>,
) {
    let shifted: Vec<i32> = if wasted_bits > 0 {
        samples.iter().map(|&s| s >> wasted_bits).collect()
    } else {
        samples.to_vec()
    };
    let eff_bps = bps - wasted_bits;

    bw.write_bits(0, 1); // zero pad
    let type_code = match mode {
        TestFlacSubframeMode::Constant => 0,
        TestFlacSubframeMode::Verbatim => 1,
        TestFlacSubframeMode::Fixed(order) => 8 + order as u64,
        TestFlacSubframeMode::LpcOrder2 => 32 + 1, // order = 2 -> (order - 1) = 1
    };
    bw.write_bits(type_code, 6);
    if wasted_bits > 0 {
        bw.write_bits(1, 1);
        bw.write_unary(wasted_bits - 1);
    } else {
        bw.write_bits(0, 1);
    }

    match mode {
        TestFlacSubframeMode::Constant => {
            bw.write_signed(shifted[0], eff_bps);
        }
        TestFlacSubframeMode::Verbatim => {
            for &s in &shifted {
                bw.write_signed(s, eff_bps);
            }
        }
        TestFlacSubframeMode::Fixed(order) => {
            for &s in &shifted[..order] {
                bw.write_signed(s, eff_bps);
            }
            let mut res = Vec::with_capacity(shifted.len() - order);
            for i in order..shifted.len() {
                let pred = match order {
                    0 => 0,
                    1 => shifted[i - 1],
                    2 => 2 * shifted[i - 1] - shifted[i - 2],
                    3 => 3 * shifted[i - 1] - 3 * shifted[i - 2] + shifted[i - 3],
                    4 => {
                        4 * shifted[i - 1] - 6 * shifted[i - 2] + 4 * shifted[i - 3]
                            - shifted[i - 4]
                    }
                    _ => unreachable!(),
                };
                res.push(shifted[i] - pred);
            }
            write_rice_partition(bw, &res, use_rice2, rice_param);
        }
        TestFlacSubframeMode::LpcOrder2 => {
            // Order 2: coeffs = [12, -4], precision = 6 bits (raw = 5), shift = 3.
            bw.write_signed(shifted[0], eff_bps);
            bw.write_signed(shifted[1], eff_bps);
            bw.write_bits(5, 4); // qlp_precision = 6
            bw.write_signed(3, 5); // qlp_shift = 3
            bw.write_signed(12, 6);
            bw.write_signed(-4, 6);
            let mut res = Vec::with_capacity(shifted.len() - 2);
            for i in 2..shifted.len() {
                let sum = 12i64 * (shifted[i - 1] as i64) + (-4i64) * (shifted[i - 2] as i64);
                let pred = (sum >> 3) as i32;
                res.push(shifted[i] - pred);
            }
            write_rice_partition(bw, &res, use_rice2, rice_param);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_flac_stereo_frame(
    pairs: &[(i16, i16)],
    frame_num: u8,
    stereo_mode: TestFlacStereoMode,
    left_mode: TestFlacSubframeMode,
    right_mode: TestFlacSubframeMode,
    wasted_left: u32,
    use_rice2: bool,
    rice_param: Option<u32>,
) -> Vec<u8> {
    let mut bw = BitWriter::new();
    let n = pairs.len();

    // Frame header: sync 0xFFF8 (fixed blocksize)
    bw.write_bits(0xFFF8, 16);
    bw.write_bits(7, 4); // 16-bit explicit blocksize - 1
    bw.write_bits(9, 4); // 44100 Hz
    let ch_code = match stereo_mode {
        TestFlacStereoMode::Independent => 1,
        TestFlacStereoMode::LeftSide => 8,
        TestFlacStereoMode::RightSide => 9,
        TestFlacStereoMode::MidSide => 10,
    };
    bw.write_bits(ch_code, 4);
    bw.write_bits(4, 3); // 16 bps
    bw.write_bits(0, 1); // reserved
    bw.write_bits(frame_num as u64, 8); // UTF-8 frame number (< 128)
    bw.write_bits((n - 1) as u64, 16); // uncommon 16-bit blocksize

    let crc8 = crc8_flac(&bw.bytes);
    bw.write_bits(crc8 as u64, 8);

    // Channel transform.
    let mut ch0 = Vec::with_capacity(n);
    let mut ch1 = Vec::with_capacity(n);
    let (bps0, bps1) = match stereo_mode {
        TestFlacStereoMode::Independent => {
            for &(l, r) in pairs {
                ch0.push(l as i32);
                ch1.push(r as i32);
            }
            (16, 16)
        }
        TestFlacStereoMode::LeftSide => {
            for &(l, r) in pairs {
                ch0.push(l as i32);
                ch1.push(l as i32 - r as i32);
            }
            (16, 17)
        }
        TestFlacStereoMode::RightSide => {
            for &(l, r) in pairs {
                ch0.push(l as i32 - r as i32);
                ch1.push(r as i32);
            }
            (17, 16)
        }
        TestFlacStereoMode::MidSide => {
            for &(l, r) in pairs {
                let li = l as i32;
                let ri = r as i32;
                ch0.push((li + ri) >> 1);
                ch1.push(li - ri);
            }
            (16, 17)
        }
    };

    encode_flac_subframe(
        &mut bw,
        &ch0,
        bps0,
        left_mode,
        wasted_left,
        use_rice2,
        rice_param,
    );
    encode_flac_subframe(&mut bw, &ch1, bps1, right_mode, 0, use_rice2, rice_param);

    bw.align_zero();
    let crc16 = crc16_flac(&bw.bytes);
    bw.write_bits(crc16 as u64, 16);
    bw.into_bytes()
}

/// Encodes one CHD v5 `cdzl` hunk payload (frames * 2448 -> ECC bitmap + len + deflate base + deflate sub).
fn encode_cdzl_hunk(raw_hunk: &[u8], ecc_mask: u8) -> Vec<u8> {
    let frames = raw_hunk.len() / RAW_SECTOR_WITH_SUB_SIZE;
    let mut base = Vec::with_capacity(frames * RAW_SECTOR_SIZE);
    let mut sub = Vec::with_capacity(frames * SUBCHANNEL_SIZE);
    for f in 0..frames {
        let mut sec = [0u8; RAW_SECTOR_SIZE];
        sec.copy_from_slice(&raw_hunk[f * 2448..f * 2448 + 2352]);
        if ((ecc_mask >> f) & 1) != 0 {
            // Strip sync and P/Q ECC just like MAME chdman!
            sec[0..12].fill(0);
            sec[2076..2352].fill(0);
        }
        base.extend_from_slice(&sec);
        sub.extend_from_slice(&raw_hunk[f * 2448 + 2352..(f + 1) * 2448]);
    }
    let base_comp = miniz_oxide::deflate::compress_to_vec(&base, 6);
    let sub_comp = miniz_oxide::deflate::compress_to_vec(&sub, 6);

    let mut out = Vec::new();
    out.push(ecc_mask); // 1 byte covers up to 8 frames
    out.extend_from_slice(&(base_comp.len() as u16).to_be_bytes());
    out.extend_from_slice(&base_comp);
    out.extend_from_slice(&sub_comp);
    out
}

/// Encodes one CHD v5 `cdlz` hunk payload using our clean-room LZMA encoder + deflate subchannel.
fn encode_cdlz_hunk(raw_hunk: &[u8], ecc_mask: u8) -> Vec<u8> {
    let frames = raw_hunk.len() / RAW_SECTOR_WITH_SUB_SIZE;
    let mut base = Vec::with_capacity(frames * RAW_SECTOR_SIZE);
    let mut sub = Vec::with_capacity(frames * SUBCHANNEL_SIZE);
    for f in 0..frames {
        let mut sec = [0u8; RAW_SECTOR_SIZE];
        sec.copy_from_slice(&raw_hunk[f * 2448..f * 2448 + 2352]);
        if ((ecc_mask >> f) & 1) != 0 {
            sec[0..12].fill(0);
            sec[2076..2352].fill(0);
        }
        base.extend_from_slice(&sec);
        sub.extend_from_slice(&raw_hunk[f * 2448 + 2352..(f + 1) * 2448]);
    }
    let base_comp = encode_lzma_raw_test(&base);
    let sub_comp = miniz_oxide::deflate::compress_to_vec(&sub, 6);

    let mut out = Vec::new();
    out.push(ecc_mask);
    out.extend_from_slice(&(base_comp.len() as u16).to_be_bytes());
    out.extend_from_slice(&base_comp);
    out.extend_from_slice(&sub_comp);
    out
}

/// Encodes one CHD v5 `cdl4` (or `cdlz` LZ4 fallback) hunk payload using `lz4_flex` + deflate sub.
fn encode_cdl4_hunk(raw_hunk: &[u8]) -> Vec<u8> {
    let frames = raw_hunk.len() / RAW_SECTOR_WITH_SUB_SIZE;
    let mut base = Vec::with_capacity(frames * RAW_SECTOR_SIZE);
    let mut sub = Vec::with_capacity(frames * SUBCHANNEL_SIZE);
    for f in 0..frames {
        base.extend_from_slice(&raw_hunk[f * 2448..f * 2448 + 2352]);
        sub.extend_from_slice(&raw_hunk[f * 2448 + 2352..(f + 1) * 2448]);
    }
    let base_comp = lz4_flex::block::compress(&base);
    let sub_comp = miniz_oxide::deflate::compress_to_vec(&sub, 6);
    let mut out = Vec::new();
    out.push(0); // ecc_mask = 0
    out.extend_from_slice(&(base_comp.len() as u16).to_be_bytes());
    out.extend_from_slice(&base_comp);
    out.extend_from_slice(&sub_comp);
    out
}

/// Encodes one CHD v5 `cdfl` audio hunk (big-endian 16-bit stereo samples in raw_hunk -> FLAC + deflate sub).
fn encode_cdfl_hunk(raw_hunk: &[u8]) -> Vec<u8> {
    let frames = raw_hunk.len() / RAW_SECTOR_WITH_SUB_SIZE;
    let mut pairs = Vec::with_capacity(frames * 588);
    let mut sub = Vec::with_capacity(frames * SUBCHANNEL_SIZE);
    for f in 0..frames {
        let sec = &raw_hunk[f * 2448..f * 2448 + 2352];
        for chunk in sec.chunks_exact(4) {
            let l = i16::from_be_bytes([chunk[0], chunk[1]]);
            let r = i16::from_be_bytes([chunk[2], chunk[3]]);
            pairs.push((l, r));
        }
        sub.extend_from_slice(&raw_hunk[f * 2448 + 2352..(f + 1) * 2448]);
    }

    // Split into 4 FLAC frames covering all stereo modes & subframe types!
    let mut out = Vec::new();
    let chunk_size = pairs.len() / 4;
    let configs = [
        (
            TestFlacStereoMode::MidSide,
            TestFlacSubframeMode::Fixed(2),
            TestFlacSubframeMode::Fixed(1),
            false,
            Some(5),
        ),
        (
            TestFlacStereoMode::LeftSide,
            TestFlacSubframeMode::LpcOrder2,
            TestFlacSubframeMode::Verbatim,
            true,
            Some(6),
        ),
        (
            TestFlacStereoMode::RightSide,
            TestFlacSubframeMode::Fixed(3),
            TestFlacSubframeMode::Fixed(4),
            false,
            None,
        ),
        (
            TestFlacStereoMode::Independent,
            TestFlacSubframeMode::Verbatim,
            TestFlacSubframeMode::Fixed(0),
            false,
            Some(8),
        ),
    ];

    for (idx, cfg) in configs.iter().enumerate() {
        let start = idx * chunk_size;
        let end = if idx == 3 {
            pairs.len()
        } else {
            (idx + 1) * chunk_size
        };
        let frame_bytes = encode_flac_stereo_frame(
            &pairs[start..end],
            idx as u8,
            cfg.0,
            cfg.1,
            cfg.2,
            0,
            cfg.3,
            cfg.4,
        );
        out.extend_from_slice(&frame_bytes);
    }

    let sub_comp = miniz_oxide::deflate::compress_to_vec(&sub, 6);
    out.extend_from_slice(&sub_comp);
    out
}

enum TestV5HunkSpec {
    Compressed {
        codec_slot: u8,
        payload: Vec<u8>,
        crc16: u16,
    },
    Uncompressed {
        raw: Vec<u8>,
        crc16: u16,
    },
    SelfRef {
        target_hunk: u32,
    },
    Self0,
    Self1,
}

/// Builds a spec-compliant CHD v5 container with Huffman+RLE compressed map & metadata chain.
fn build_synthetic_chd_v5(
    codecs: [[u8; 4]; 4],
    hunk_bytes: u32,
    unit_bytes: u32,
    metadata: &[([u8; 4], &[u8])],
    hunks: &[TestV5HunkSpec],
) -> Vec<u8> {
    let logical_bytes = hunks.len() as u64 * hunk_bytes as u64;
    let mut file = vec![0u8; CHD_V5_HEADER_LEN];

    // Write hunk payloads immediately after header.
    let first_offs = file.len() as u64;
    let mut raw_types: Vec<u8> = Vec::with_capacity(hunks.len());
    let mut norm_entries: Vec<(u8, u32, u64, u16)> = Vec::with_capacity(hunks.len());
    let mut last_self = 0u64;

    for h in hunks {
        match h {
            TestV5HunkSpec::Compressed {
                codec_slot,
                payload,
                crc16,
            } => {
                let off = file.len() as u64;
                file.extend_from_slice(payload);
                raw_types.push(*codec_slot);
                norm_entries.push((*codec_slot, payload.len() as u32, off, *crc16));
            }
            TestV5HunkSpec::Uncompressed { raw, crc16 } => {
                let off = file.len() as u64;
                file.extend_from_slice(raw);
                raw_types.push(4); // COMP_NONE
                norm_entries.push((4, hunk_bytes, off, *crc16));
            }
            TestV5HunkSpec::SelfRef { target_hunk } => {
                last_self = *target_hunk as u64;
                raw_types.push(5); // COMP_SELF
                norm_entries.push((5, 0, last_self, 0));
            }
            TestV5HunkSpec::Self0 => {
                raw_types.push(9); // COMP_SELF_0
                norm_entries.push((5, 0, last_self, 0));
            }
            TestV5HunkSpec::Self1 => {
                last_self += 1;
                raw_types.push(10); // COMP_SELF_1
                norm_entries.push((5, 0, last_self, 0));
            }
        }
    }

    // Write metadata chain.
    let meta_offset = if metadata.is_empty() {
        0u64
    } else {
        file.len() as u64
    };
    for (i, (tag, data)) in metadata.iter().enumerate() {
        let entry_start = file.len();
        let next_off = if i + 1 < metadata.len() {
            (entry_start + 16 + data.len()) as u64
        } else {
            0u64
        };
        file.extend_from_slice(tag);
        file.push(0x01); // flags
        let len = data.len() as u32;
        file.push(((len >> 16) & 0xFF) as u8);
        file.push(((len >> 8) & 0xFF) as u8);
        file.push((len & 0xFF) as u8);
        file.extend_from_slice(&next_off.to_be_bytes());
        file.extend_from_slice(data);
    }

    // Build canonical fixed 4-bit Huffman table over all 16 map symbols (code == sym in 4 bits!).
    // Tree RLE encoding: repeat length 4 sixteen times ->
    // 1 (escape), 4 (value), 13 (rep = 13+3 = 16)! Wait: 4-bit rep field max is 15 -> 15+3 = 18.
    let mut map_bw = BitWriter::new();
    map_bw.write_bits(1, 4); // RLE escape
    map_bw.write_bits(4, 4); // code length = 4 for all 16 symbols
    map_bw.write_bits(13, 4); // repeat 13 + 3 = 16 times

    // Pass 1: encode compression types (use RLE_SMALL when a run of >= 3 identical types occurs).
    let mut i = 0usize;
    while i < raw_types.len() {
        let cur = raw_types[i];
        map_bw.write_bits(cur as u64, 4);
        let mut run = 1usize;
        while i + run < raw_types.len() && raw_types[i + run] == cur && run < 18 {
            run += 1;
        }
        if run >= 4 {
            // Current symbol already emitted once; remaining run = run - 1 (>= 3) via RLE_SMALL.
            let rem = run - 1;
            map_bw.write_bits(7, 4); // COMP_RLE_SMALL
            map_bw.write_bits((rem - 3) as u64, 4);
            i += run;
        } else {
            i += 1;
        }
    }

    // Pass 2: encode lengths, offsets, CRCs.
    let length_bits = 20u32;
    let hunk_bits = 16u32;
    let parent_unit_bits = 16u32;
    let mut raw_map_12 = Vec::with_capacity(hunks.len() * 12);

    for (raw_type, &(norm_comp, comp_len, offset, crc16)) in
        raw_types.iter().zip(norm_entries.iter())
    {
        match *raw_type {
            0..=3 => {
                map_bw.write_bits(comp_len as u64, length_bits);
                map_bw.write_bits(crc16 as u64, 16);
            }
            4 => {
                map_bw.write_bits(crc16 as u64, 16);
            }
            5 => {
                map_bw.write_bits(offset, hunk_bits);
            }
            9 | 10 => {}
            _ => unreachable!(),
        }
        raw_map_12.push(norm_comp);
        raw_map_12.push(((comp_len >> 16) & 0xFF) as u8);
        raw_map_12.push(((comp_len >> 8) & 0xFF) as u8);
        raw_map_12.push((comp_len & 0xFF) as u8);
        raw_map_12.push(((offset >> 40) & 0xFF) as u8);
        raw_map_12.push(((offset >> 32) & 0xFF) as u8);
        raw_map_12.push(((offset >> 24) & 0xFF) as u8);
        raw_map_12.push(((offset >> 16) & 0xFF) as u8);
        raw_map_12.push(((offset >> 8) & 0xFF) as u8);
        raw_map_12.push((offset & 0xFF) as u8);
        raw_map_12.push(((crc16 >> 8) & 0xFF) as u8);
        raw_map_12.push((crc16 & 0xFF) as u8);
    }

    let comp_map_bytes = map_bw.into_bytes();
    let map_crc = crc16_ccitt(&raw_map_12);
    let map_offset = file.len() as u64;

    // 16-byte compressed map header.
    file.extend_from_slice(&(comp_map_bytes.len() as u32).to_be_bytes());
    file.push(((first_offs >> 40) & 0xFF) as u8);
    file.push(((first_offs >> 32) & 0xFF) as u8);
    file.push(((first_offs >> 24) & 0xFF) as u8);
    file.push(((first_offs >> 16) & 0xFF) as u8);
    file.push(((first_offs >> 8) & 0xFF) as u8);
    file.push((first_offs & 0xFF) as u8);
    file.extend_from_slice(&map_crc.to_be_bytes());
    file.push(length_bits as u8);
    file.push(hunk_bits as u8);
    file.push(parent_unit_bits as u8);
    file.push(0);
    file.extend_from_slice(&comp_map_bytes);

    // Fill 124-byte CHD v5 header.
    file[0..8].copy_from_slice(&CHD_MAGIC);
    file[8..12].copy_from_slice(&(CHD_V5_HEADER_LEN as u32).to_be_bytes());
    file[12..16].copy_from_slice(&5u32.to_be_bytes());
    for (idx, tag) in codecs.iter().enumerate() {
        file[16 + idx * 4..20 + idx * 4].copy_from_slice(tag);
    }
    file[32..40].copy_from_slice(&logical_bytes.to_be_bytes());
    file[40..48].copy_from_slice(&map_offset.to_be_bytes());
    file[48..56].copy_from_slice(&meta_offset.to_be_bytes());
    file[56..60].copy_from_slice(&hunk_bytes.to_be_bytes());
    file[60..64].copy_from_slice(&unit_bytes.to_be_bytes());
    file[84..104].copy_from_slice(&[0x5A; 20]); // synthetic SHA-1

    file
}

// ============================================================================
// 1. MSF / LBA & BCD Round-Trip Tests
// ============================================================================

#[test]
fn msf_lba_and_bcd_round_trips() {
    // Pregap boundary: LBA 0 == 00:02:00
    assert_eq!(Msf::from_lba(0), Msf::PREGAP);
    assert_eq!(Msf::PREGAP.to_lba(), Some(0));
    assert_eq!(Msf::ZERO.to_lba(), None);
    assert_eq!(Msf::new(0, 1, 74).unwrap().to_lba(), None);
    assert_eq!(Msf::ZERO.to_signed_lba(), -150);
    assert_eq!(Msf::new(0, 1, 74).unwrap().to_signed_lba(), -1);
    assert_eq!(Msf::from_signed_lba(-150), Some(Msf::ZERO));
    assert_eq!(Msf::from_signed_lba(-151), None);
    assert_eq!(Msf::from_signed_lba(0), Some(Msf::PREGAP));

    for lba in [
        0u32, 1, 16, 74, 75, 149, 150, 4499, 4500, 45_000, 333_000, 449_849, 549_150,
    ] {
        let msf = Msf::from_lba(lba);
        assert_eq!(msf.to_lba(), Some(lba), "round-trip failed for LBA {lba}");
        assert!(msf.second < 60 && msf.frame < 75);
        if msf.minute <= 99 {
            let bcd = msf.to_bcd().unwrap();
            assert_eq!(Msf::from_bcd(bcd[0], bcd[1], bcd[2]).unwrap(), msf);
        } else {
            assert_eq!(msf.to_bcd(), Err(MsfError::MinuteOutOfBcdRange(msf.minute)));
        }
    }

    // Relative MSF (used in .cue sheets, no 150-sector pregap)
    assert_eq!(Msf::from_relative_lba(0), Msf::ZERO);
    assert_eq!(Msf::from_relative_lba(150), Msf::PREGAP);
    assert_eq!(
        Msf::parse_str("74:59:74").unwrap().to_relative_lba(),
        337_499
    );
    assert_eq!(format!("{}", Msf::new(12, 34, 56).unwrap()), "12:34:56");

    // Validation & BCD errors
    assert_eq!(Msf::new(0, 60, 0), Err(MsfError::InvalidSecond(60)));
    assert_eq!(Msf::new(0, 0, 75), Err(MsfError::InvalidFrame(75)));
    assert_eq!(bcd_to_u8(0x99), Some(99));
    assert_eq!(bcd_to_u8(0x0A), None);
    assert_eq!(bcd_to_u8(0xA0), None);
    assert_eq!(u8_to_bcd(99), Some(0x99));
    assert_eq!(u8_to_bcd(100), None);
    assert_eq!(
        Msf::from_bcd(0x00, 0x60, 0x00),
        Err(MsfError::InvalidSecond(60))
    );
    assert_eq!(
        Msf::from_bcd(0x00, 0x02, 0x75),
        Err(MsfError::InvalidFrame(75))
    );
    assert_eq!(Msf::parse_str("00:02"), Err(MsfError::InvalidString));

    // Arithmetic
    let m = Msf::from_lba(100);
    assert_eq!(m.next_sector().unwrap().to_lba(), Some(101));
    assert_eq!(m.checked_add_sectors(50).unwrap().to_lba(), Some(150));
    assert_eq!(m.checked_sub_sectors(100).unwrap(), Msf::PREGAP);
}

// ============================================================================
// 2. Sector Decoder, XA Subheader, EDC & Reed-Solomon ECC Tests
// ============================================================================

#[test]
fn sector_mode1_and_mode2_edc_ecc_and_xa_subheader() {
    let mut user = [0u8; USER_DATA_SIZE];
    for (i, b) in user.iter_mut().enumerate() {
        *b = ((i * 31 + 7) & 0xFF) as u8;
    }

    // Mode 1 build, header, EDC, ECC verify & CHD restore
    let mut m1 = [0u8; RAW_SECTOR_SIZE];
    build_mode1_sector(42, &user, &mut m1);
    assert!(has_sync(&m1));
    let hdr = parse_header(&m1).unwrap();
    assert_eq!(hdr.mode, 1);
    assert_eq!(hdr.msf.to_lba(), Some(42));
    assert_eq!(
        classify_sector(&m1, TrackMode::Mode1_2352),
        SectorMode::Mode1
    );
    assert!(ecc_verify(&m1, false));
    let mut extracted = [0u8; USER_DATA_SIZE];
    extract_user_data_2048(&m1, TrackMode::Mode1_2352, &mut extracted).unwrap();
    assert_eq!(extracted, user);

    // Strip sync & ECC like CHD, verify corruption detected, then restore bit-exact!
    let orig_m1 = m1;
    m1[0..12].fill(0);
    m1[2076..2352].fill(0);
    assert!(!ecc_verify(&m1, false));
    chd_restore_ecc(&mut m1);
    assert_eq!(m1, orig_m1);
    assert!(ecc_verify(&m1, false));

    // Mode 2 Form 1 build & verify
    let sub1 = XaSubheader {
        file: 1,
        channel: 3,
        submode: xa_submode::DATA | xa_submode::EOR,
        codinginfo: 0,
    };
    let mut m2f1 = [0u8; RAW_SECTOR_SIZE];
    build_mode2_form1_sector(123, sub1, &user, &mut m2f1);
    assert_eq!(
        classify_sector(&m2f1, TrackMode::Mode2_2352),
        SectorMode::Mode2Form1
    );
    assert!(ecc_verify(&m2f1, true));
    assert_eq!(parse_xa_subheader(&m2f1), sub1);
    extract_user_data_2048(&m2f1, TrackMode::Mode2_2352, &mut extracted).unwrap();
    assert_eq!(extracted, user);

    // Mode 2 Form 2 XA audio subheader
    let sub2 = XaSubheader {
        file: 2,
        channel: 7,
        submode: xa_submode::AUDIO | xa_submode::REALTIME | xa_submode::FORM2,
        codinginfo: 0x15, // stereo (1), 18.9 kHz (4), 8-bit (16)
    };
    assert!(sub2.is_xa_adpcm());
    assert!(sub2.is_stereo());
    assert_eq!(sub2.sample_rate_hz(), 18_900);
    assert_eq!(sub2.bits_per_sample(), 8);
    assert!(sub2.matches_filter(2, 7));
    assert!(!sub2.matches_filter(2, 8));

    let mut form2_payload = [0xABu8; MODE2_FORM2_DATA_SIZE];
    form2_payload[0] = 0x12;
    form2_payload[2323] = 0x34;
    let mut m2f2 = [0u8; RAW_SECTOR_SIZE];
    build_mode2_form2_sector(200, sub2, &form2_payload, &mut m2f2);
    assert_eq!(
        classify_sector(&m2f2, TrackMode::Mode2_2352),
        SectorMode::Mode2Form2
    );
    assert_eq!(extract_form2_data_2324(&m2f2), &form2_payload);
    assert!(matches!(
        extract_user_data_2048(&m2f2, TrackMode::Mode2_2352, &mut extracted),
        Err(CdError::NotDataSector { .. })
    ));
}

// ============================================================================
// 3. .cue Multi-Track, .gdi, .m3u & Raw .iso/.bin Tests
// ============================================================================

#[test]
fn cue_multi_file_and_single_file_with_pregap_index00_motorola_and_wav() {
    // Multi-file Redump-style CUE with Mode1/2048 + Audio(INDEX 00/01) + Motorola Audio(PREGAP) + WAV
    let cue_text = "\u{FEFF}REM synthetic multi-track test\r\n\
        FILE \"track 01.iso\" BINARY\r\n\
          TRACK 01 MODE1/2048\r\n\
            INDEX 01 00:00:00\r\n\
        FILE \"track 02.bin\" BINARY\r\n\
          TRACK 02 AUDIO\r\n\
            FLAGS PRE DCP\r\n\
            INDEX 00 00:00:00\r\n\
            INDEX 01 00:00:02\r\n\
        FILE \"track 03.bin\" MOTOROLA\r\n\
          TRACK 03 AUDIO\r\n\
            PREGAP 00:00:03\r\n\
            INDEX 01 00:00:00\r\n\
        FILE \"track 04.wav\" WAVE\r\n\
          TRACK 04 AUDIO\r\n\
            INDEX 01 00:00:00\r\n";

    let sheet = parse_cue(cue_text).unwrap();
    assert_eq!(
        sheet.filenames(),
        vec![
            "track 01.iso",
            "track 02.bin",
            "track 03.bin",
            "track 04.wav"
        ]
    );

    // Track 1: 4 Mode1/2048 sectors
    let mut f1 = vec![0u8; 4 * USER_DATA_SIZE];
    f1[0] = 0x11;
    f1[3 * USER_DATA_SIZE] = 0x44;

    // Track 2: 5 Audio sectors (2 in-file pregap + 3 main)
    let mut f2 = vec![0u8; 5 * RAW_SECTOR_SIZE];
    f2[0..4].copy_from_slice(&[0x01, 0x00, 0x02, 0x00]); // pregap sector
    f2[2 * RAW_SECTOR_SIZE..2 * RAW_SECTOR_SIZE + 4].copy_from_slice(&[0x34, 0x12, 0x78, 0x56]);

    // Track 3: 2 Motorola (big-endian) Audio sectors + 3 virtual pregap sectors
    let mut f3 = vec![0u8; 2 * RAW_SECTOR_SIZE];
    f3[0..4].copy_from_slice(&[0x12, 0x34, 0x56, 0x78]); // BE -> should read as LE [0x34, 0x12, 0x78, 0x56]

    // Track 4: 44-byte RIFF WAVE header + 2 Audio sectors
    let mut f4 = vec![0u8; 44 + 2 * RAW_SECTOR_SIZE];
    f4[0..4].copy_from_slice(b"RIFF");
    f4[8..12].copy_from_slice(b"WAVE");
    f4[12..16].copy_from_slice(b"fmt ");
    f4[16..20].copy_from_slice(&16u32.to_le_bytes());
    f4[36..40].copy_from_slice(b"data");
    f4[40..44].copy_from_slice(&((2 * RAW_SECTOR_SIZE) as u32).to_le_bytes());
    f4[44..48].copy_from_slice(&[0xAA, 0xBB, 0xCC, 0xDD]);

    let files: Vec<Box<dyn BlockStorage>> = vec![
        Box::new(MemoryBlockStorage::new_read_only(f1)),
        Box::new(MemoryBlockStorage::new_read_only(f2)),
        Box::new(MemoryBlockStorage::new_read_only(f3)),
        Box::new(MemoryBlockStorage::new_read_only(f4)),
    ];

    let mut disc = OpenedDisc::open_cue(cue_text, files).unwrap();
    let toc = disc.toc().clone();
    assert_eq!(toc.tracks().len(), 4);
    assert_eq!(toc.total_sectors, 4 + 5 + (3 + 2) + 2); // 16

    // Track 1: LBAs 0..4
    assert_eq!(toc.track(1).unwrap().index1_lba, 0);
    let mut data_buf = [0u8; USER_DATA_SIZE];
    disc.read_sector_data(0, &mut data_buf).unwrap();
    assert_eq!(data_buf[0], 0x11);
    disc.read_sector_data(3, &mut data_buf).unwrap();
    assert_eq!(data_buf[0], 0x44);

    // Track 2: LBAs 4..9, INDEX 01 at LBA 6, flags PRE|DCP = 0x03
    let t2 = toc.track(2).unwrap();
    assert_eq!(t2.start_lba, 4);
    assert_eq!(t2.index1_lba, 6);
    assert_eq!(t2.control, 0x03);
    let mut raw = [0u8; RAW_SECTOR_SIZE];
    disc.read_sector_2352(6, &mut raw).unwrap();
    assert_eq!(&raw[0..4], &[0x34, 0x12, 0x78, 0x56]);

    // Track 3: LBAs 9..14, virtual pregap 9..12 (zeros), INDEX 01 at 12 (Motorola byte-swapped)
    let t3 = toc.track(3).unwrap();
    assert_eq!(t3.start_lba, 9);
    assert_eq!(t3.index1_lba, 12);
    disc.read_sector_2352(10, &mut raw).unwrap();
    assert!(raw.iter().all(|&b| b == 0));
    disc.read_sector_2352(12, &mut raw).unwrap();
    assert_eq!(&raw[0..4], &[0x34, 0x12, 0x78, 0x56]);

    // Track 4: LBAs 14..16 (WAV 44-byte header skipped cleanly!)
    disc.read_sector_2352(14, &mut raw).unwrap();
    assert_eq!(&raw[0..4], &[0xAA, 0xBB, 0xCC, 0xDD]);
}

#[test]
fn gdi_dreamcast_layout_and_m3u_playlist() {
    let gdi = "3\n\
        1 0 4 2352 track01.bin 0\n\
        2 4 0 2352 track02.raw 0\n\
        3 45000 4 2352 \"track 03.bin\" 0\n";
    let sheet = parse_gdi(gdi).unwrap();
    assert_eq!(sheet.tracks.len(), 3);
    assert_eq!(
        sheet.filenames(),
        vec!["track01.bin", "track02.raw", "track 03.bin"]
    );

    let mut t1 = vec![0u8; 4 * RAW_SECTOR_SIZE];
    let mut s0 = [0u8; RAW_SECTOR_SIZE];
    build_mode1_sector(0, &[0xA1; USER_DATA_SIZE], &mut s0);
    t1[0..RAW_SECTOR_SIZE].copy_from_slice(&s0);

    let t2 = vec![0x22u8; 2 * RAW_SECTOR_SIZE];

    let mut t3 = vec![0u8; 4 * RAW_SECTOR_SIZE];
    let mut hd0 = [0u8; RAW_SECTOR_SIZE];
    build_mode1_sector(45_000, &[0xDC; USER_DATA_SIZE], &mut hd0);
    t3[0..RAW_SECTOR_SIZE].copy_from_slice(&hd0);

    let mut disc = OpenedDisc::open_gdi(
        gdi,
        vec![
            Box::new(MemoryBlockStorage::new_read_only(t1)),
            Box::new(MemoryBlockStorage::new_read_only(t2)),
            Box::new(MemoryBlockStorage::new_read_only(t3)),
        ],
    )
    .unwrap();
    assert_eq!(disc.total_sectors(), 45_004);
    assert_eq!(disc.track_at_lba(45_000).unwrap().number, 3);
    assert!(disc.track_at_lba(100).is_none()); // unbacked gap between LD and HD areas

    let mut data = [0u8; USER_DATA_SIZE];
    disc.read_sector_data(45_000, &mut data).unwrap();
    assert!(data.iter().all(|&b| b == 0xDC));

    // Gap sector returns zeroed raw bytes without error.
    let mut raw = [0xFFu8; RAW_SECTOR_SIZE];
    disc.read_sector_2352(1000, &mut raw).unwrap();
    assert!(raw.iter().all(|&b| b == 0));

    // M3U multi-disc playlist parsing
    let m3u = "\u{FEFF}#EXTM3U\r\n\
        # Comment line\r\n\
        \r\n\
        disc1.chd\r\n\
          disc2.cue  \r\n\
        #EXTINF:0,Disc 3\r\n\
        subdir/disc3.chd\r\n";
    let playlist = parse_m3u(m3u);
    assert_eq!(
        playlist.entries,
        vec!["disc1.chd", "disc2.cue", "subdir/disc3.chd"]
    );
}

// ============================================================================
// 4. ISO9660 Synthetic Disc Boot (SYSTEM.CNF + PS-X EXE) over Raw .iso & .bin
// ============================================================================

#[test]
fn iso9660_boots_system_cnf_and_psx_exe_from_raw_iso_and_mode2_bin() {
    let cnf_text =
        "BOOT = cdrom:\\BIN\\DEMO.EXE;1\r\nTCB = 4\r\nEVENT = 10\r\nSTACK = 801FFFF0\r\n";
    let exe_payload: Vec<u8> = (0..3000usize)
        .map(|i| ((i * 13 + 5) & 0xFF) as u8)
        .collect();
    let exe_bytes = build_synthetic_psx_exe(
        0x8001_0000,
        0x8001_8000,
        0x8001_0000,
        0x801F_FFF0,
        "OPEN-TEST-NTSC",
        &exe_payload,
    );

    let sectors = build_synthetic_iso9660_sectors(
        "WASMULATOR_TEST",
        &[IsoFileSpec {
            name: "SYSTEM.CNF;1",
            data: cnf_text.as_bytes(),
        }],
        Some("BIN"),
        &[IsoFileSpec {
            name: "DEMO.EXE;1",
            data: &exe_bytes,
        }],
    );

    // 1. Test raw 2048-byte `.iso` auto-detection
    let mut iso_bytes = Vec::with_capacity(sectors.len() * USER_DATA_SIZE);
    for s in &sectors {
        iso_bytes.extend_from_slice(s);
    }
    let mut iso_disc =
        OpenedDisc::open_auto(Box::new(MemoryBlockStorage::new_read_only(iso_bytes))).unwrap();
    assert_eq!(iso_disc.toc().track(1).unwrap().mode, TrackMode::Mode1_2048);

    let pvd = Iso9660Fs::read_pvd(&mut iso_disc).unwrap();
    assert_eq!(pvd.system_id, "PLAYSTATION");
    assert_eq!(pvd.volume_id, "WASMULATOR_TEST");
    assert_eq!(pvd.logical_block_size, 2048);

    // Case-insensitive & version-stripped path lookup
    assert_eq!(
        Iso9660Fs::read_file(&mut iso_disc, "/system.cnf").unwrap(),
        cnf_text.as_bytes()
    );
    let (cnf, hdr, loaded_exe) = read_boot_executable(&mut iso_disc).unwrap();
    assert_eq!(cnf.boot, "cdrom:\\BIN\\DEMO.EXE;1");
    assert_eq!(cnf.tcb, Some(0x4));
    assert_eq!(cnf.event, Some(0x10));
    assert_eq!(cnf.stack, Some(0x801F_FFF0));
    assert_eq!(hdr.initial_pc, 0x8001_0000);
    assert_eq!(hdr.initial_gp, 0x8001_8000);
    assert_eq!(hdr.load_addr, 0x8001_0000);
    assert_eq!(hdr.file_size, exe_payload.len() as u32);
    assert_eq!(hdr.initial_sp(), Some(0x801F_FFF0));
    assert_eq!(hdr.marker, "OPEN-TEST-NTSC");
    assert_eq!(loaded_exe, exe_bytes);

    // 2. Test raw 2352-byte Mode 2 Form 1 `.bin` auto-detection
    let mut bin_bytes = Vec::with_capacity(sectors.len() * RAW_SECTOR_SIZE);
    for (lba, s) in sectors.iter().enumerate() {
        let mut raw = [0u8; RAW_SECTOR_SIZE];
        build_mode2_form1_sector(
            lba as u32,
            XaSubheader {
                file: 0,
                channel: 0,
                submode: xa_submode::DATA,
                codinginfo: 0,
            },
            s,
            &mut raw,
        );
        bin_bytes.extend_from_slice(&raw);
    }
    let mut bin_disc =
        OpenedDisc::open_auto(Box::new(MemoryBlockStorage::new_read_only(bin_bytes))).unwrap();
    assert_eq!(bin_disc.toc().track(1).unwrap().mode, TrackMode::Mode2_2352);
    let (_, hdr2, loaded_exe2) = read_boot_executable(&mut bin_disc).unwrap();
    assert_eq!(hdr2, hdr);
    assert_eq!(loaded_exe2, exe_bytes);
}

// ============================================================================
// 5. Pure-Rust LZMA & FLAC Codec Standalone Round-Trip Tests
// ============================================================================

#[test]
fn clean_room_lzma_round_trip_literals_matches_and_reps() {
    let mut plain = Vec::new();
    // Mix incompressible-ish pattern, repeated phrases, overlapping RLE runs, and long distances
    plain.extend_from_slice(b"WASMULATOR-CHD-LZMA-TEST-HEADER-0123456789ABCDEF");
    plain.extend_from_slice(&[0x55u8; 96]); // RLE overlapping match (rep0 = 0)
    for i in 0..256u32 {
        plain.push(((i * 73 + 19) & 0xFF) as u8);
    }
    // Repeat earlier chunks at various distances (pos_slot 4..14 and >= 14)
    let snapshot = plain.clone();
    plain.extend_from_slice(&snapshot);
    plain.extend_from_slice(&[0xAAu8; 40]);
    plain.extend_from_slice(&snapshot[10..180]);
    plain.resize(4096, 0x3C);

    let compressed = encode_lzma_raw_test(&plain);
    assert!(compressed.len() < plain.len());
    let decoded = decode_lzma_raw(&compressed, LzmaProps::CHD_DEFAULT, plain.len()).unwrap();
    assert_eq!(decoded, plain);

    // Also test 5-byte props-prefixed helper
    let mut with_props = vec![LzmaProps::CHD_DEFAULT.to_byte(), 0, 0x10, 0, 0];
    with_props.extend_from_slice(&compressed);
    let decoded2 = decode_lzma_with_props(&with_props, plain.len()).unwrap();
    assert_eq!(decoded2, plain);
}

#[test]
fn clean_room_flac_all_subframe_types_and_stereo_modes() {
    // 1. Constant + Wasted bits + Independent
    let constant_pairs = vec![(1234i16 << 2, -5678i16); 128];
    let f_const = encode_flac_stereo_frame(
        &constant_pairs,
        0,
        TestFlacStereoMode::Independent,
        TestFlacSubframeMode::Constant,
        TestFlacSubframeMode::Constant,
        2, // 2 wasted LSBs on left channel
        false,
        Some(0),
    );
    let (dec_const, consumed) = decode_flac_frames_stereo_i16(&f_const, 128).unwrap();
    assert_eq!(consumed, f_const.len());
    assert_eq!(dec_const, constant_pairs);

    // 2. Smooth waveform through Fixed(0..4), LPC(2), Verbatim, RICE & RICE2, Escape partition,
    // and all 4 stereo channel assignments.
    let wave: Vec<(i16, i16)> = (0..256i32)
        .map(|i| {
            let l = ((i * 97 - 6000) + ((i * i) % 311)) as i16;
            let r = l.wrapping_sub(((i * 13) % 250) as i16);
            (l, r)
        })
        .collect();

    for (stereo_mode, lm, rm, rice2, rp) in [
        (
            TestFlacStereoMode::MidSide,
            TestFlacSubframeMode::Fixed(1),
            TestFlacSubframeMode::Fixed(2),
            false,
            Some(6),
        ),
        (
            TestFlacStereoMode::LeftSide,
            TestFlacSubframeMode::LpcOrder2,
            TestFlacSubframeMode::Fixed(3),
            true,
            Some(7),
        ),
        (
            TestFlacStereoMode::RightSide,
            TestFlacSubframeMode::Fixed(4),
            TestFlacSubframeMode::Verbatim,
            false,
            None,
        ),
        (
            TestFlacStereoMode::Independent,
            TestFlacSubframeMode::Fixed(0),
            TestFlacSubframeMode::LpcOrder2,
            true,
            None,
        ),
    ] {
        let encoded = encode_flac_stereo_frame(&wave, 1, stereo_mode, lm, rm, 0, rice2, rp);
        let (decoded, used) = decode_flac_frames_stereo_i16(&encoded, wave.len()).unwrap();
        assert_eq!(used, encoded.len());
        assert_eq!(decoded, wave);
    }
}

// ============================================================================
// 6. Synthetic CHD v5 Full Round-Trip (cdzl + cdlz/LZMA + uncompressed + self + cdfl + subchannel)
// ============================================================================

#[test]
fn chd_v5_streaming_all_codecs_subchannels_iso9660_and_lru_cache() {
    // Build a 2-track disc:
    // Track 1: MODE1_RAW, 22 frames (ISO9660 disc with SYSTEM.CNF + DEMO.EXE; padded to 24 frames in CHD!)
    // Track 2: AUDIO, 8 frames (1 full 8-frame CD-FLAC hunk with Red Book audio + subchannel!)
    // Total CHD frames: 24 (Track 1 padded) + 8 (Track 2) + 8 (Track 3 copy/self test) = 40 frames = 5 hunks!
    // Wait: let's add Track 3 (MODE1_RAW, 8 frames) so we have 5 distinct hunks:
    //   Hunk 0 (frames 0..8):   cdzl (codec 0, with ECC bitmap stripping!)
    //   Hunk 1 (frames 8..16):  uncompressed (COMP_NONE)
    //   Hunk 2 (frames 16..24): cdlz (codec 1, clean-room LZMA + subchannel deflate, holds ISO9660 PVD & files!)
    //   Hunk 3 (frames 24..32): cdfl (codec 2, clean-room CD-FLAC stereo audio + subchannel deflate!)
    //   Hunk 4 (frames 32..40): self-hunk reference to Hunk 0 (tests COMP_SELF!)
    //   Hunk 5 (frames 40..48): cdl4 (codec 3, LZ4 raw block + subchannel deflate!)
    //   Hunk 6 (frames 48..56): self_0 reference (same as Hunk 0, tests COMP_SELF_0!)
    //   Hunk 7 (frames 56..64): self_1 reference (Hunk 1, tests COMP_SELF_1!)

    let cnf_text = "BOOT = cdrom:\\MAIN.EXE;1\nSTACK = 801FFF00\n";
    let exe_payload = vec![0x77u8; 512];
    let exe_bytes = build_synthetic_psx_exe(
        0x8002_0000,
        0,
        0x8002_0000,
        0x801F_FF00,
        "CHD-TEST",
        &exe_payload,
    );

    let iso_sectors = build_synthetic_iso9660_sectors(
        "CHD_V5_DISC",
        &[
            IsoFileSpec {
                name: "SYSTEM.CNF;1",
                data: cnf_text.as_bytes(),
            },
            IsoFileSpec {
                name: "MAIN.EXE;1",
                data: &exe_bytes,
            },
        ],
        None,
        &[],
    );
    assert!(iso_sectors.len() <= 24);
    let track1_frames = iso_sectors.len() as u32; // e.g., 24 (or let's test non-multiple of 4: 22!)
                                                  // Trim iso_sectors to 22 (LBA 0..22 covers PVD=16, term=17, root=18, cnf=19, exe=20..22 -> 22 sectors!)
    let track1_len = 22usize;
    assert!(track1_frames >= 22);

    const FRAMES_PER_HUNK: usize = 8;
    const HUNK_BYTES: usize = FRAMES_PER_HUNK * RAW_SECTOR_WITH_SUB_SIZE; // 19584

    // Prepare 8 raw hunks (64 frames total).
    let mut raw_hunks = vec![vec![0u8; HUNK_BYTES]; 8];

    // Fill Track 1 (CHD frames 0..22; frames 22..24 are 4-frame CHD padding).
    for (lba, iso_sec) in iso_sectors.iter().enumerate().take(track1_len) {
        let mut sec = [0u8; RAW_SECTOR_SIZE];
        build_mode1_sector(lba as u32, iso_sec, &mut sec);
        let h = lba / FRAMES_PER_HUNK;
        let f = lba % FRAMES_PER_HUNK;
        raw_hunks[h][f * 2448..f * 2448 + 2352].copy_from_slice(&sec);
        // Distinct 96-byte subchannel tag per sector!
        let sub_off = f * 2448 + 2352;
        for b in 0..SUBCHANNEL_SIZE {
            raw_hunks[h][sub_off + b] = ((lba as u8).wrapping_mul(7)).wrapping_add(b as u8);
        }
    }

    // Track 2: AUDIO, 8 frames at CHD frames 24..32 (Hunk 3).
    // Remember CHD stores audio tracks in BIG-ENDIAN 16-bit stereo PCM inside the hunk!
    let mut expected_audio_pairs = Vec::new();
    for f in 0..FRAMES_PER_HUNK {
        let mut frame_pairs = Vec::with_capacity(588);
        let base_off = f * 2448;
        for s in 0..588usize {
            let idx = (f * 588 + s) as i32;
            let l = (((idx * 37) % 12000) - 6000) as i16;
            let r = (((idx * 29 + 1000) % 10000) - 5000) as i16;
            frame_pairs.push((l, r));
            raw_hunks[3][base_off + s * 4..base_off + s * 4 + 2].copy_from_slice(&l.to_be_bytes());
            raw_hunks[3][base_off + s * 4 + 2..base_off + s * 4 + 4]
                .copy_from_slice(&r.to_be_bytes());
        }
        expected_audio_pairs.push(frame_pairs);
        let sub_off = base_off + 2352;
        raw_hunks[3][sub_off..sub_off + SUBCHANNEL_SIZE].fill(0xA0 + f as u8);
    }

    // Track 3: MODE1_RAW, 32 frames at CHD frames 32..64 (Hunks 4, 5, 6, 7).
    // Hunk 4 = SelfRef(0), Hunk 5 = cdl4 (custom pattern), Hunk 6 = Self0 (0), Hunk 7 = Self1 (1).
    for f in 0..FRAMES_PER_HUNK {
        let mut sec = [0u8; RAW_SECTOR_SIZE];
        let payload = [0xE0 + f as u8; USER_DATA_SIZE];
        build_mode1_sector(40 + f as u32, &payload, &mut sec);
        raw_hunks[5][f * 2448..f * 2448 + 2352].copy_from_slice(&sec);
        raw_hunks[5][f * 2448 + 2352..(f + 1) * 2448].fill(0x50 + f as u8);
    }

    let h0_comp = encode_cdzl_hunk(&raw_hunks[0], 0xFF); // ECC stripped on all 8 Mode 1 frames!
    let h2_comp = encode_cdlz_hunk(&raw_hunks[2], 0x3F); // ECC stripped on frames 0..6 (valid sectors 16..22)!
    let h3_comp = encode_cdfl_hunk(&raw_hunks[3]);
    let h5_comp = encode_cdl4_hunk(&raw_hunks[5]);

    let hunk_specs = vec![
        TestV5HunkSpec::Compressed {
            codec_slot: 0,
            payload: h0_comp,
            crc16: crc16_ccitt(&raw_hunks[0]),
        },
        TestV5HunkSpec::Uncompressed {
            raw: raw_hunks[1].clone(),
            crc16: crc16_ccitt(&raw_hunks[1]),
        },
        TestV5HunkSpec::Compressed {
            codec_slot: 1,
            payload: h2_comp,
            crc16: crc16_ccitt(&raw_hunks[2]),
        },
        TestV5HunkSpec::Compressed {
            codec_slot: 2,
            payload: h3_comp,
            crc16: crc16_ccitt(&raw_hunks[3]),
        },
        TestV5HunkSpec::SelfRef { target_hunk: 0 },
        TestV5HunkSpec::Compressed {
            codec_slot: 3,
            payload: h5_comp,
            crc16: crc16_ccitt(&raw_hunks[5]),
        },
        TestV5HunkSpec::Self0,
        TestV5HunkSpec::Self1,
    ];

    let meta1 = format!(
        "TRACK:1 TYPE:MODE1_RAW SUBTYPE:RW_RAW FRAMES:{track1_len} PREGAP:0 PGTYPE:MODE1 PGSUB:NONE POSTGAP:0\0"
    );
    let meta2 =
        "TRACK:2 TYPE:AUDIO SUBTYPE:RW_RAW FRAMES:8 PREGAP:2 PGTYPE:AUDIO PGSUB:NONE POSTGAP:0\0";
    let meta3 = "TRACK:3 TYPE:MODE1_RAW SUBTYPE:RW_RAW FRAMES:32 PREGAP:0 PGTYPE:MODE1 PGSUB:NONE POSTGAP:0\0";

    let chd_bytes = build_synthetic_chd_v5(
        [*b"cdzl", *b"cdlz", *b"cdfl", *b"cdl4"],
        HUNK_BYTES as u32,
        RAW_SECTOR_WITH_SUB_SIZE as u32,
        &[
            (*b"CHT2", meta1.as_bytes()),
            (*b"CHT2", meta2.as_bytes()),
            (*b"CHT2", meta3.as_bytes()),
        ],
        &hunk_specs,
    );

    // Open with small LRU cache (2 hunks) to verify cache hits & evictions too!
    let mut chd =
        ChdImage::open_with_cache_capacity(MemoryBlockStorage::new_read_only(chd_bytes.clone()), 2)
            .unwrap();
    assert_eq!(chd.header().version, ChdVersion::V5);
    assert_eq!(chd.toc().tracks().len(), 3);

    // Verify Track 1 (22 frames, disc LBA 0..22), Track 2 (virtual pregap 2 + 8 frames -> LBA 22..32, INDEX 01 at 24)
    let t2 = chd.toc().track(2).unwrap();
    assert_eq!(t2.start_lba, 22);
    assert_eq!(t2.index1_lba, 24);
    assert_eq!(t2.end_lba, 32);

    // 1. Boot ISO9660 directly from the CHD v5 image (reads Hunk 2 `cdlz` LZMA + ECC restore!)
    let (cnf, hdr, loaded_exe) = read_boot_executable(&mut chd).unwrap();
    assert_eq!(cnf.boot, "cdrom:\\MAIN.EXE;1");
    assert_eq!(hdr.initial_pc, 0x8002_0000);
    assert_eq!(loaded_exe, exe_bytes);

    // 2. Verify subchannel extraction on `cdzl` (Hunk 0, LBA 3) and `cdlz` (Hunk 2, LBA 16)
    let mut sub = [0u8; SUBCHANNEL_SIZE];
    chd.read_sector_subchannel(3, &mut sub).unwrap();
    for (b, &v) in sub.iter().enumerate() {
        assert_eq!(v, 3u8.wrapping_mul(7).wrapping_add(b as u8));
    }
    chd.read_sector_subchannel(16, &mut sub).unwrap();
    for (b, &v) in sub.iter().enumerate() {
        assert_eq!(v, 16u8.wrapping_mul(7).wrapping_add(b as u8));
    }

    // 3. Verify Track 2 virtual pregap (LBA 22..24) returns silence, and Track 2 CD-FLAC audio
    //    (LBA 24..32) decodes bit-exact Red Book little-endian PCM + subchannels!
    let mut cdda_pairs = [(0i16, 0i16); CDDA_STEREO_SAMPLES_PER_SECTOR];
    read_cdda_sector_stereo(&mut chd, 22, &mut cdda_pairs).unwrap();
    assert!(cdda_pairs.iter().all(|&(l, r)| l == 0 && r == 0));

    for (f, expected_frame) in expected_audio_pairs.iter().enumerate().take(8) {
        let lba = 24 + f as u32;
        read_cdda_sector_stereo(&mut chd, lba, &mut cdda_pairs).unwrap();
        assert_eq!(
            &cdda_pairs[..],
            &expected_frame[..],
            "CD-FLAC mismatch at frame {f}"
        );
        chd.read_sector_subchannel(lba, &mut sub).unwrap();
        assert!(sub.iter().all(|&b| b == 0xA0 + f as u8));
    }

    // 4. Verify Track 3: Hunk 4 (SelfRef(0)), Hunk 5 (cdl4 LZ4), Hunk 6 (Self0 == Hunk 0), Hunk 7 (Self1 == Hunk 1)!
    let mut sec_a = [0u8; RAW_SECTOR_SIZE];
    let mut sec_b = [0u8; RAW_SECTOR_SIZE];
    chd.read_sector_2352(0, &mut sec_a).unwrap();
    chd.read_sector_2352(32, &mut sec_b).unwrap(); // Track 3 frame 0 = Hunk 4 = SelfRef(0)
    assert_eq!(sec_a, sec_b);

    chd.read_sector_2352(48, &mut sec_b).unwrap(); // Track 3 frame 16 = Hunk 6 = Self0(0)
    assert_eq!(sec_a, sec_b);

    chd.read_sector_2352(8, &mut sec_a).unwrap(); // Track 1 frame 8 = Hunk 1 (Uncompressed)
    chd.read_sector_2352(56, &mut sec_b).unwrap(); // Track 3 frame 24 = Hunk 7 = Self1(1)
    assert_eq!(sec_a, sec_b);

    // Hunk 5 (`cdl4` LZ4)
    let mut data_buf = [0u8; USER_DATA_SIZE];
    chd.read_sector_data(40 + 3, &mut data_buf).unwrap();
    assert!(data_buf.iter().all(|&b| b == 0xE3));
    chd.read_sector_subchannel(40 + 3, &mut sub).unwrap();
    assert!(sub.iter().all(|&b| b == 0x53));

    // Verify LRU cache actually recorded hits!
    let (hits, misses) = chd.cache_stats();
    assert!(hits > 0 && misses > 0);

    // Verify `OpenedDisc::open_auto` auto-detects CHD!
    let opened =
        OpenedDisc::open_auto(Box::new(MemoryBlockStorage::new_read_only(chd_bytes))).unwrap();
    assert_eq!(opened.disc_fingerprint(), chd.disc_fingerprint());
}

#[test]
fn chd_v4_compressed_uncompressed_mini_self_and_parent_error() {
    // Build a synthetic CHD v4 image with 5 hunks of 2448 bytes (1 frame/hunk):
    // Hunk 0: Zlib compressed
    // Hunk 1: Uncompressed
    // Hunk 2: Mini (8-byte repeated pattern)
    // Hunk 3: SelfHunk(0)
    // Hunk 4: ParentHunk -> returns CdError::ParentChdRequired
    const HUNK_SIZE: usize = RAW_SECTOR_WITH_SUB_SIZE;
    let total_hunks = 5u32;

    let mut h0 = vec![0u8; HUNK_SIZE];
    let mut s0 = [0u8; RAW_SECTOR_SIZE];
    build_mode1_sector(0, &[0x42; USER_DATA_SIZE], &mut s0);
    h0[..RAW_SECTOR_SIZE].copy_from_slice(&s0);
    let h0_zlib = miniz_oxide::deflate::compress_to_vec(&h0, 6);

    let mut h1 = vec![0u8; HUNK_SIZE];
    let mut s1 = [0u8; RAW_SECTOR_SIZE];
    build_mode1_sector(1, &[0x99; USER_DATA_SIZE], &mut s1);
    h1[..RAW_SECTOR_SIZE].copy_from_slice(&s1);

    let mini_pattern = 0x1122_3344_5566_7788u64;

    let mut file = vec![0u8; CHD_V4_HEADER_LEN + total_hunks as usize * 16];
    let off0 = file.len() as u64;
    file.extend_from_slice(&h0_zlib);
    let off1 = file.len() as u64;
    file.extend_from_slice(&h1);

    // Metadata (`CDTR` tag test!).
    let meta_off = file.len() as u64;
    let meta = b"TRACK:1 TYPE:MODE1_RAW SUBTYPE:NONE FRAMES:5\0";
    file.extend_from_slice(b"CDTR");
    file.push(0x01);
    let mlen = meta.len() as u32;
    file.push(((mlen >> 16) & 0xFF) as u8);
    file.push(((mlen >> 8) & 0xFF) as u8);
    file.push((mlen & 0xFF) as u8);
    file.extend_from_slice(&0u64.to_be_bytes());
    file.extend_from_slice(meta);

    // Header (108 bytes).
    file[0..8].copy_from_slice(&CHD_MAGIC);
    file[8..12].copy_from_slice(&(CHD_V4_HEADER_LEN as u32).to_be_bytes());
    file[12..16].copy_from_slice(&4u32.to_be_bytes());
    file[20..24].copy_from_slice(&1u32.to_be_bytes()); // ZLIB
    file[24..28].copy_from_slice(&total_hunks.to_be_bytes());
    file[28..36].copy_from_slice(&(total_hunks as u64 * HUNK_SIZE as u64).to_be_bytes());
    file[36..44].copy_from_slice(&meta_off.to_be_bytes());
    file[44..48].copy_from_slice(&(HUNK_SIZE as u32).to_be_bytes());

    // Map entries (16 bytes each at offset 108).
    let write_v4_entry = |buf: &mut [u8], idx: usize, off: u64, crc: u32, len: u32, flags: u8| {
        let base = CHD_V4_HEADER_LEN + idx * 16;
        buf[base..base + 8].copy_from_slice(&off.to_be_bytes());
        buf[base + 8..base + 12].copy_from_slice(&crc.to_be_bytes());
        buf[base + 12..base + 14].copy_from_slice(&((len & 0xFFFF) as u16).to_be_bytes());
        buf[base + 14] = ((len >> 16) & 0xFF) as u8;
        buf[base + 15] = flags;
    };
    write_v4_entry(&mut file, 0, off0, crc32_ieee(&h0), h0_zlib.len() as u32, 1); // COMPRESSED
    write_v4_entry(&mut file, 1, off1, crc32_ieee(&h1), HUNK_SIZE as u32, 2); // UNCOMPRESSED
    write_v4_entry(&mut file, 2, mini_pattern, 0, 0, 3 | 0x10); // MINI, no CRC
    write_v4_entry(&mut file, 3, 0, 0, 0, 4 | 0x10); // SELF_HUNK(0)
    write_v4_entry(&mut file, 4, 0, 0, 0, 5 | 0x10); // PARENT_HUNK

    let mut chd = ChdImage::open(MemoryBlockStorage::new_read_only(file)).unwrap();
    assert_eq!(chd.header().version, ChdVersion::V4);

    let mut data = [0u8; USER_DATA_SIZE];
    chd.read_sector_data(0, &mut data).unwrap();
    assert!(data.iter().all(|&b| b == 0x42));
    chd.read_sector_data(1, &mut data).unwrap();
    assert!(data.iter().all(|&b| b == 0x99));

    // Mini hunk returns repeated 8-byte pattern
    let mut raw = [0u8; RAW_SECTOR_SIZE];
    chd.read_sector_2352(2, &mut raw).unwrap();
    assert_eq!(&raw[0..8], &mini_pattern.to_be_bytes());
    assert_eq!(&raw[8..16], &mini_pattern.to_be_bytes());

    // Self hunk copies hunk 0
    chd.read_sector_data(3, &mut data).unwrap();
    assert!(data.iter().all(|&b| b == 0x42));

    // Parent hunk cleanly returns ParentChdRequired
    assert_eq!(
        chd.read_sector_2352(4, &mut raw),
        Err(CdError::ParentChdRequired)
    );
}

// ============================================================================
// 7. XA-ADPCM 4-bit / 8-bit, Mono / Stereo, Filters & Zig-Zag Resampler Tests
// ============================================================================

#[test]
fn xa_adpcm_4bit_and_8bit_mono_stereo_filters_and_zigzag_resampling() {
    // 1. Verify exact filter math across all 4 XA filter pairs & shift clamping.
    for filter in 0..4u8 {
        let mut ch = XaChannelState::default();
        let param = (filter << 4) | 2; // shift = 2 -> (nib << 12) >> 2 = nib * 1024
        let s0 = ch.decode_sample_4bit(3, param);
        assert_eq!(s0, 3072);
        let expected_s1 = (2048 + ((3072 * XA_FILTER_POS[filter as usize] + 32) >> 6))
            .clamp(-32768, 32767) as i16;
        let s1 = ch.decode_sample_4bit(2, param);
        assert_eq!(s1, expected_s1);
        let expected_s2 = (-1024
            + ((s1 as i32 * XA_FILTER_POS[filter as usize]
                + s0 as i32 * XA_FILTER_NEG[filter as usize]
                + 32)
                >> 6))
            .clamp(-32768, 32767) as i16;
        let s2 = ch.decode_sample_4bit(-1, param);
        assert_eq!(s2, expected_s2);
    }

    // Verify 4-bit shift > 12 clamps to 9: (4 << 12) >> 9 = 32
    let mut clamp_ch = XaChannelState::default();
    assert_eq!(clamp_ch.decode_sample_4bit(4, 0x0F), 32);

    // 2. Full 18-group 2324B sector decoding for all 4 combinations + 44.1 kHz resampling counts.
    let mut form2 = [0u8; MODE2_FORM2_DATA_SIZE];
    for g in 0..XA_SOUND_GROUPS_PER_SECTOR {
        let base = g * XA_SOUND_GROUP_BYTES;
        // Set filter=1 (decaying integrator), shift=6 for all 8 units.
        for u in 0..4 {
            form2[base + u] = 0x16;
            form2[base + 4 + u] = 0x16;
            form2[base + 8 + u] = 0x16;
            form2[base + 12 + u] = 0x16;
        }
        // Distinct non-zero L/R nibbles: low nibble = +2 (L), high nibble = -3 (0xD) (R).
        for row in 0..XA_SAMPLES_PER_UNIT {
            for col in 0..4 {
                form2[base + 16 + row * 4 + col] = 0xD2;
            }
        }
    }

    // 4-bit stereo @ 37.8 kHz -> 2016 native pairs -> 2352 @ 44.1 kHz
    let fmt_4s = XaFormat {
        stereo: true,
        sample_rate_hz: 37_800,
        bits_per_sample: 4,
        emphasis: false,
    };
    let mut dec = XaAdpcmDecoder::new();
    let mut native = Vec::new();
    dec.decode_form2_sector(&form2, fmt_4s.to_codinginfo(), &mut native);
    assert_eq!(native.len(), 2016);
    assert!(native[0].0 > 0 && native[0].1 < 0); // L positive, R negative!

    dec.reset();
    let mut resampled_44k = Vec::new();
    dec.decode_form2_sector_44100(&form2, fmt_4s.to_codinginfo(), &mut resampled_44k);
    assert_eq!(resampled_44k.len(), 2352);

    // 4-bit mono @ 37.8 kHz -> 4032 native pairs (L == R) -> 4704 @ 44.1 kHz
    let fmt_4m = XaFormat {
        stereo: false,
        sample_rate_hz: 37_800,
        bits_per_sample: 4,
        emphasis: false,
    };
    dec.reset();
    native.clear();
    dec.decode_form2_sector(&form2, fmt_4m.to_codinginfo(), &mut native);
    assert_eq!(native.len(), 4032);
    assert!(native.iter().all(|&(l, r)| l == r));

    // 8-bit stereo @ 18.9 kHz -> 1008 native pairs -> 2352 @ 44.1 kHz (3->7 ratio!)
    let fmt_8s = XaFormat {
        stereo: true,
        sample_rate_hz: 18_900,
        bits_per_sample: 8,
        emphasis: false,
    };
    dec.reset();
    resampled_44k.clear();
    dec.decode_form2_sector_44100(&form2, fmt_8s.to_codinginfo(), &mut resampled_44k);
    assert_eq!(resampled_44k.len(), 2352);

    // 8-bit mono @ 18.9 kHz -> 2016 native pairs -> 4704 @ 44.1 kHz
    let fmt_8m = XaFormat {
        stereo: false,
        sample_rate_hz: 18_900,
        bits_per_sample: 8,
        emphasis: false,
    };
    dec.reset();
    native.clear();
    dec.decode_form2_sector(&form2, fmt_8m.to_codinginfo(), &mut native);
    assert_eq!(native.len(), 2016);
    assert!(native.iter().all(|&(l, r)| l == r));

    // 3. Verify exact DC preservation in XaZigZagResampler for both 37.8 kHz and 18.9 kHz!
    for rate in [37_800u32, 18_900u32] {
        let mut r = XaZigZagResampler::new();
        let dc_in = vec![(4321i16, -8765i16); 60];
        let mut dc_out = Vec::new();
        r.resample_stereo(&dc_in, rate, &mut dc_out);
        let expected_len = if rate == 37_800 { 70 } else { 140 };
        assert_eq!(dc_out.len(), expected_len);
        // After 1st block warm-up, every single sample must equal exact DC input!
        for &(l, r_s) in &dc_out[14..] {
            assert_eq!((l, r_s), (4321, -8765));
        }
    }
}

// ============================================================================
// 8. Multi-Disc DiscTray Lid-Open/Close & Hot-Swap State Tests
// ============================================================================

#[test]
fn multi_disc_tray_lid_open_close_latch_and_hot_swap() {
    let make_disc = |vol: &str, marker: u8| -> Box<dyn CdImage> {
        let mut sectors = build_synthetic_iso9660_sectors(
            vol,
            &[IsoFileSpec {
                name: "ID.BIN;1",
                data: &[marker; 16],
            }],
            None,
            &[],
        );
        sectors[0][0] = marker;
        let mut iso = Vec::with_capacity(sectors.len() * USER_DATA_SIZE);
        for s in &sectors {
            iso.extend_from_slice(s);
        }
        Box::new(RawCdImage::open_auto(MemoryBlockStorage::new_read_only(iso)).unwrap())
    };

    // Empty tray checks.
    let mut tray = DiscTray::new();
    assert_eq!(tray.lid_state(), LidState::ClosedEmpty);
    assert!(!tray.has_disc());
    let mut buf = [0u8; USER_DATA_SIZE];
    assert_eq!(tray.read_sector_data(0, &mut buf), Err(CdError::NoDisc));

    // Load 2 discs.
    let d1 = make_disc("MULTI_DISC_1", 0x11);
    let fp1 = d1.disc_fingerprint();
    let d2 = make_disc("MULTI_DISC_2", 0x22);
    let fp2 = d2.disc_fingerprint();
    assert_ne!(fp1, fp2);

    tray = DiscTray::with_discs(vec![d1, d2]);
    assert_eq!(tray.lid_state(), LidState::ClosedWithDisc);
    assert_eq!(tray.active_slot(), Some(0));
    assert!(!tray.is_shell_open_latched());
    tray.read_sector_data(0, &mut buf).unwrap();
    assert_eq!(buf[0], 0x11);

    // Open lid -> reads fail with LidOpen; acknowledge stays true while physically open!
    tray.open_lid();
    assert_eq!(tray.lid_state(), LidState::Open);
    assert!(tray.is_lid_open());
    assert_eq!(tray.read_sector_data(0, &mut buf), Err(CdError::LidOpen));
    assert!(tray.acknowledge_shell_open());
    assert!(tray.is_shell_open_latched());

    // Select Disc 2 while open, then close lid.
    tray.select_disc_while_open(1).unwrap();
    tray.close_lid();
    assert_eq!(tray.lid_state(), LidState::ClosedWithDisc);
    assert_eq!(tray.active_slot(), Some(1));
    // PSX Getstat semantics: first acknowledge returns true, second clears to false!
    assert!(tray.acknowledge_shell_open());
    assert!(!tray.acknowledge_shell_open());

    tray.read_sector_data(0, &mut buf).unwrap();
    assert_eq!(buf[0], 0x22);
    assert_eq!(tray.active_disc().unwrap().disc_fingerprint(), fp2);

    // One-call hot_swap back to Disc 1 latches shell_open and bumps swap_counter.
    let swaps_before = tray.swap_counter();
    tray.hot_swap(0).unwrap();
    assert_eq!(tray.swap_counter(), swaps_before + 1);
    assert!(tray.is_shell_open_latched());
    assert!(tray.acknowledge_shell_open());
    assert!(!tray.acknowledge_shell_open());
    tray.read_sector_data(0, &mut buf).unwrap();
    assert_eq!(buf[0], 0x11);

    // Runtime mount_hot_swap adds Disc 3 and switches cleanly.
    let slot3 = tray.mount_hot_swap(make_disc("MULTI_DISC_3", 0x33));
    assert_eq!(slot3, 2);
    assert_eq!(tray.disc_count(), 3);
    tray.read_sector_data(0, &mut buf).unwrap();
    assert_eq!(buf[0], 0x33);

    // Snapshot & restore round-trip.
    let snap = tray.save_snapshot();
    tray.hot_swap(0).unwrap();
    tray.restore_snapshot(&snap).unwrap();
    assert_eq!(tray.active_slot(), Some(2));
    assert_eq!(tray.lid_state(), snap.lid_state);
    assert_eq!(tray.swap_counter(), snap.swap_counter);

    // Eject opens lid and clears selection.
    tray.eject();
    assert_eq!(tray.lid_state(), LidState::Open);
    assert_eq!(tray.active_slot(), None);
    tray.close_lid();
    assert_eq!(tray.lid_state(), LidState::ClosedEmpty);
    assert_eq!(tray.read_sector_data(0, &mut buf), Err(CdError::NoDisc));
}

// ============================================================================
// 9. Extra Coverage: Single-File CUE, Raw 2336/2448, CHD CHCD/CHGD/Uncompressed/
//    RLE_SMALL/FLAC-L/LZMA/LZ4/cdlz-fallback, Corruption Checks & Serde Bounds
// ============================================================================

#[test]
fn single_file_cue_mode2_2336_and_2448_subchannel_auto_detection() {
    // 1. Single-file `.cue` with Track 1 MODE2/2352, Track 2 AUDIO (INDEX 00/01), Track 3 AUDIO (POSTGAP)
    let cue = "\
        FILE \"single.bin\" BINARY\n\
          TRACK 01 MODE2/2352\n\
            INDEX 01 00:00:00\n\
          TRACK 02 AUDIO\n\
            INDEX 00 00:00:04\n\
            INDEX 01 00:00:06\n\
          TRACK 03 AUDIO\n\
            INDEX 01 00:00:10\n\
            POSTGAP 00:00:02\n";
    let mut bin = vec![0u8; 13 * RAW_SECTOR_SIZE];
    for lba in 0..4u32 {
        let mut s = [0u8; RAW_SECTOR_SIZE];
        build_mode2_form1_sector(
            lba,
            XaSubheader {
                file: 0,
                channel: 0,
                submode: xa_submode::DATA,
                codinginfo: 0,
            },
            &[0x10 + lba as u8; USER_DATA_SIZE],
            &mut s,
        );
        bin[lba as usize * RAW_SECTOR_SIZE..(lba as usize + 1) * RAW_SECTOR_SIZE]
            .copy_from_slice(&s);
    }
    // Track 2 INDEX 00 at file sector 4, INDEX 01 at sector 6..10
    bin[6 * RAW_SECTOR_SIZE..6 * RAW_SECTOR_SIZE + 2].copy_from_slice(&0x1234i16.to_le_bytes());
    // Track 3 INDEX 01 at sector 10..13 (+2 virtual postgap -> end_lba = 15)
    bin[10 * RAW_SECTOR_SIZE..10 * RAW_SECTOR_SIZE + 2]
        .copy_from_slice(&(-0x2345i16).to_le_bytes());

    let mut disc =
        OpenedDisc::open_cue(cue, vec![Box::new(MemoryBlockStorage::new_read_only(bin))]).unwrap();
    assert_eq!(disc.total_sectors(), 15);
    let t2 = disc.toc().track(2).unwrap().clone();
    assert_eq!((t2.start_lba, t2.index1_lba, t2.end_lba), (4, 6, 10));
    let t3 = disc.toc().track(3).unwrap().clone();
    assert_eq!((t3.start_lba, t3.index1_lba, t3.end_lba), (10, 10, 15));

    let mut d = [0u8; USER_DATA_SIZE];
    disc.read_sector_data(3, &mut d).unwrap();
    assert!(d.iter().all(|&b| b == 0x13));

    let mut pairs = [(0i16, 0i16); CDDA_STEREO_SAMPLES_PER_SECTOR];
    read_cdda_sector_stereo(&mut disc, 6, &mut pairs).unwrap();
    assert_eq!(pairs[0].0, 0x1234);
    read_cdda_sector_stereo(&mut disc, 10, &mut pairs).unwrap();
    assert_eq!(pairs[0].0, -0x2345);
    // Virtual postgap sector (LBA 14) is silent.
    read_cdda_sector_stereo(&mut disc, 14, &mut pairs).unwrap();
    assert!(pairs.iter().all(|&(l, r)| l == 0 && r == 0));

    // 2. Raw 2336-byte Mode 2 image auto-detection via PVD at LBA 16 (+8 subheader)
    let iso_secs = build_synthetic_iso9660_sectors("MODE2_2336_TEST", &[], None, &[]);
    let mut raw2336 = vec![0u8; iso_secs.len() * MODE2_RAW_SIZE];
    for (i, sec) in iso_secs.iter().enumerate() {
        let base = i * MODE2_RAW_SIZE;
        raw2336[base + 2] = xa_submode::DATA;
        raw2336[base + 6] = xa_submode::DATA;
        raw2336[base + 8..base + 8 + USER_DATA_SIZE].copy_from_slice(sec);
    }
    let mut m2_disc = RawCdImage::open_auto(MemoryBlockStorage::new_read_only(raw2336)).unwrap();
    assert_eq!(m2_disc.toc().track(1).unwrap().mode, TrackMode::Mode2_2336);
    assert_eq!(
        Iso9660Fs::read_pvd(&mut m2_disc).unwrap().volume_id,
        "MODE2_2336_TEST"
    );

    // 3. Raw 2448-byte (2352 + 96 subchannel) image auto-detection
    let mut raw2448 = vec![0u8; 4 * RAW_SECTOR_WITH_SUB_SIZE];
    for lba in 0..4u32 {
        let mut s = [0u8; RAW_SECTOR_SIZE];
        build_mode1_sector(lba, &[0x60 + lba as u8; USER_DATA_SIZE], &mut s);
        let base = lba as usize * RAW_SECTOR_WITH_SUB_SIZE;
        raw2448[base..base + RAW_SECTOR_SIZE].copy_from_slice(&s);
        raw2448[base + RAW_SECTOR_SIZE..base + RAW_SECTOR_WITH_SUB_SIZE].fill(0x90 + lba as u8);
    }
    let mut sub_disc = RawCdImage::open_auto(MemoryBlockStorage::new_read_only(raw2448)).unwrap();
    assert_eq!(
        sub_disc.toc().track(1).unwrap().subchannel_size,
        SUBCHANNEL_SIZE
    );
    let mut sub = [0u8; SUBCHANNEL_SIZE];
    sub_disc.read_sector_subchannel(2, &mut sub).unwrap();
    assert!(sub.iter().all(|&b| b == 0x92));
}

#[test]
fn chd_v5_extra_codecs_rle_small_chcd_chgd_uncompressed_and_corruption() {
    // 1. Test non-CD CHD v5 codecs (`zlib`, `lzma`, `lz4 `, `flac`) + RLE_SMALL (5 identical codec-0 hunks!)
    let hunk_bytes = 1024u32;
    let unit_bytes = 1024u32;
    let raw_a: Vec<u8> = (0..1024usize)
        .map(|i| ((i / 7) ^ (i & 0x1F)) as u8)
        .collect();
    let raw_b: Vec<u8> = (0..1024usize).map(|i| ((i * 5 + 3) & 0xFF) as u8).collect();
    let raw_c: Vec<u8> = (0..1024usize).map(|i| ((i / 16) * 11) as u8).collect();
    // Little-endian PCM hunk for `flac` ('L' tag)
    let flac_pairs: Vec<(i16, i16)> = (0..256i32)
        .map(|i| ((i * 40 - 4000) as i16, (2000 - i * 25) as i16))
        .collect();
    let mut raw_d = Vec::with_capacity(1024);
    for &(l, r) in &flac_pairs {
        raw_d.extend_from_slice(&l.to_le_bytes());
        raw_d.extend_from_slice(&r.to_le_bytes());
    }
    let mut flac_hunk = vec![b'L'];
    flac_hunk.extend_from_slice(&encode_flac_stereo_frame(
        &flac_pairs,
        0,
        TestFlacStereoMode::MidSide,
        TestFlacSubframeMode::Fixed(2),
        TestFlacSubframeMode::Fixed(1),
        0,
        false,
        Some(4),
    ));

    let comp_zlib = miniz_oxide::deflate::compress_to_vec(&raw_a, 6);
    let comp_lzma = encode_lzma_raw_test(&raw_b);
    let comp_lz4 = lz4_flex::block::compress(&raw_c);

    // 5 consecutive codec-0 (`zlib`) hunks trigger `COMP_RLE_SMALL` in map encoding!
    let specs = vec![
        TestV5HunkSpec::Compressed {
            codec_slot: 0,
            payload: comp_zlib.clone(),
            crc16: crc16_ccitt(&raw_a),
        },
        TestV5HunkSpec::Compressed {
            codec_slot: 0,
            payload: comp_zlib.clone(),
            crc16: crc16_ccitt(&raw_a),
        },
        TestV5HunkSpec::Compressed {
            codec_slot: 0,
            payload: comp_zlib.clone(),
            crc16: crc16_ccitt(&raw_a),
        },
        TestV5HunkSpec::Compressed {
            codec_slot: 0,
            payload: comp_zlib.clone(),
            crc16: crc16_ccitt(&raw_a),
        },
        TestV5HunkSpec::Compressed {
            codec_slot: 0,
            payload: comp_zlib,
            crc16: crc16_ccitt(&raw_a),
        },
        TestV5HunkSpec::Compressed {
            codec_slot: 1,
            payload: comp_lzma,
            crc16: crc16_ccitt(&raw_b),
        },
        TestV5HunkSpec::Compressed {
            codec_slot: 2,
            payload: comp_lz4,
            crc16: crc16_ccitt(&raw_c),
        },
        TestV5HunkSpec::Compressed {
            codec_slot: 3,
            payload: flac_hunk,
            crc16: crc16_ccitt(&raw_d),
        },
    ];

    let chd_bytes = build_synthetic_chd_v5(
        [*b"zlib", *b"lzma", *b"lz4 ", *b"flac"],
        hunk_bytes,
        unit_bytes,
        &[],
        &specs,
    );
    let mut chd = ChdImage::open(MemoryBlockStorage::new_read_only(chd_bytes.clone())).unwrap();
    let mut out = vec![0u8; 1024];
    for h in 0..5 {
        chd.read_raw_hunk(h, &mut out).unwrap();
        assert_eq!(out, raw_a);
    }
    chd.read_raw_hunk(5, &mut out).unwrap();
    assert_eq!(out, raw_b);
    chd.read_raw_hunk(6, &mut out).unwrap();
    assert_eq!(out, raw_c);
    chd.read_raw_hunk(7, &mut out).unwrap();
    assert_eq!(out, raw_d);

    // 2. Verify corrupted hunk CRC-16 is rejected cleanly!
    let mut bad_chd = chd_bytes;
    let map_off = u64::from_be_bytes(bad_chd[40..48].try_into().unwrap()) as usize;
    // Flip a byte in the map CRC-16 field (offset map_off + 10)
    bad_chd[map_off + 10] ^= 0xFF;
    assert!(matches!(
        ChdImage::open(MemoryBlockStorage::new_read_only(bad_chd)),
        Err(CdError::CorruptedData(_))
    ));

    // 3. Verify CHD v5 `cdlz` LZ4 raw-block fallback + binary `CHCD` + Dreamcast `CHGD` + in-file `'V'` pregap!
    let mut raw_cd = vec![0u8; 4 * RAW_SECTOR_WITH_SUB_SIZE];
    for f in 0..4usize {
        let mut s = [0u8; RAW_SECTOR_SIZE];
        build_mode1_sector(f as u32, &[0x30 + f as u8; USER_DATA_SIZE], &mut s);
        raw_cd[f * 2448..f * 2448 + 2352].copy_from_slice(&s);
    }
    let lz4_fallback_payload = encode_cdl4_hunk(&raw_cd);

    // Binary CHCD metadata (1 track, MODE1_RAW = type 1, 4 frames)
    let mut chcd = Vec::new();
    chcd.extend_from_slice(&1u32.to_be_bytes());
    chcd.extend_from_slice(&1u32.to_be_bytes()); // MODE1_RAW
    chcd.extend_from_slice(&0u32.to_be_bytes());
    chcd.extend_from_slice(&2352u32.to_be_bytes());
    chcd.extend_from_slice(&96u32.to_be_bytes());
    chcd.extend_from_slice(&4u32.to_be_bytes());
    chcd.extend_from_slice(&0u32.to_be_bytes());

    let chd_fallback = build_synthetic_chd_v5(
        [*b"cdlz", [0; 4], [0; 4], [0; 4]],
        raw_cd.len() as u32,
        RAW_SECTOR_WITH_SUB_SIZE as u32,
        &[(*b"CHCD", &chcd)],
        &[TestV5HunkSpec::Compressed {
            codec_slot: 0,
            payload: lz4_fallback_payload,
            crc16: crc16_ccitt(&raw_cd),
        }],
    );
    let mut fb_img = ChdImage::open(MemoryBlockStorage::new_read_only(chd_fallback)).unwrap();
    let mut data_out = [0u8; USER_DATA_SIZE];
    fb_img.read_sector_data(2, &mut data_out).unwrap();
    assert!(data_out.iter().all(|&b| b == 0x32));

    // Dreamcast `CHGD` metadata: Track 1 (LD, 4 frames), Track 2 (AUDIO, 4 frames, VAUDIO in-file pregap 2), Track 3 (HD @ LBA 45000, 4 frames)
    let gd1 = b"TRACK:1 TYPE:MODE1_RAW SUBTYPE:NONE FRAMES:4 PAD:0 PREGAP:0 PGTYPE:MODE1 PGSUB:NONE POSTGAP:0\0";
    let gd2 = b"TRACK:2 TYPE:AUDIO SUBTYPE:NONE FRAMES:4 PAD:0 PREGAP:2 PGTYPE:VAUDIO PGSUB:NONE POSTGAP:0\0";
    let gd3 = b"TRACK:3 TYPE:MODE1_RAW SUBTYPE:NONE FRAMES:4 PAD:0 PREGAP:0 PGTYPE:MODE1 PGSUB:NONE POSTGAP:0\0";
    let chd_gd = build_synthetic_chd_v5(
        [*b"cdzl", [0; 4], [0; 4], [0; 4]],
        raw_cd.len() as u32,
        RAW_SECTOR_WITH_SUB_SIZE as u32,
        &[(*b"CHGD", gd1), (*b"CHGD", gd2), (*b"CHGD", gd3)],
        &[
            TestV5HunkSpec::Uncompressed {
                raw: raw_cd.clone(),
                crc16: crc16_ccitt(&raw_cd),
            },
            TestV5HunkSpec::Uncompressed {
                raw: raw_cd.clone(),
                crc16: crc16_ccitt(&raw_cd),
            },
            TestV5HunkSpec::Uncompressed {
                raw: raw_cd.clone(),
                crc16: crc16_ccitt(&raw_cd),
            },
        ],
    );
    let mut gd_img = ChdImage::open(MemoryBlockStorage::new_read_only(chd_gd)).unwrap();
    assert_eq!(gd_img.toc().track(2).unwrap().virtual_pregap, 0);
    assert_eq!(gd_img.toc().track(2).unwrap().file_pregap, 2);
    assert_eq!(gd_img.toc().track(2).unwrap().index1_lba, 6);
    assert_eq!(gd_img.toc().track(3).unwrap().start_lba, 45_000);
    gd_img.read_sector_data(45_001, &mut data_out).unwrap();
    assert!(data_out.iter().all(|&b| b == 0x31));

    // 4. Uncompressed CHD v5 (codecs == [0; 4], hunk 0 = zero, hunk 1 = stored at block 1)
    let hb = 2048usize;
    let mut unc = vec![0u8; hb * 2]; // block 0 = header+map, block 1 = hunk 1 payload
    unc[0..8].copy_from_slice(&CHD_MAGIC);
    unc[8..12].copy_from_slice(&(CHD_V5_HEADER_LEN as u32).to_be_bytes());
    unc[12..16].copy_from_slice(&5u32.to_be_bytes());
    unc[32..40].copy_from_slice(&((hb * 2) as u64).to_be_bytes());
    let map_off_u = CHD_V5_HEADER_LEN as u64;
    unc[40..48].copy_from_slice(&map_off_u.to_be_bytes());
    unc[56..60].copy_from_slice(&(hb as u32).to_be_bytes());
    unc[60..64].copy_from_slice(&(hb as u32).to_be_bytes());
    // Map entries: hunk 0 -> 0 (unwritten zeros), hunk 1 -> block 1
    unc[CHD_V5_HEADER_LEN..CHD_V5_HEADER_LEN + 4].copy_from_slice(&0u32.to_be_bytes());
    unc[CHD_V5_HEADER_LEN + 4..CHD_V5_HEADER_LEN + 8].copy_from_slice(&1u32.to_be_bytes());
    unc[hb..hb * 2].fill(0xCC);
    let mut unc_img = ChdImage::open(MemoryBlockStorage::new_read_only(unc)).unwrap();
    unc_img.read_sector_data(0, &mut data_out).unwrap();
    assert!(data_out.iter().all(|&b| b == 0));
    unc_img.read_sector_data(1, &mut data_out).unwrap();
    assert!(data_out.iter().all(|&b| b == 0xCC));
}

#[test]
fn xa_adpcm_raw_2352_sector_pipeline_and_serde_bounds() {
    fn assert_serde<T: serde::Serialize + serde::de::DeserializeOwned>() {}
    assert_serde::<Msf>();
    assert_serde::<TrackMode>();
    assert_serde::<TrackDescriptor>();
    assert_serde::<DiscToc>();
    assert_serde::<SectorHeader>();
    assert_serde::<XaSubheader>();
    assert_serde::<XaFormat>();
    assert_serde::<XaAdpcmDecoder>();
    assert_serde::<ChdHeader>();
    assert_serde::<PrimaryVolumeDescriptor>();
    assert_serde::<SystemCnf>();
    assert_serde::<PsxExeHeader>();
    assert_serde::<TraySnapshot>();

    // End-to-end: build raw Mode 2 Form 2 XA sector -> RawCdImage -> read_sector_2352 -> XaAdpcmDecoder
    let sub = XaSubheader {
        file: 1,
        channel: 2,
        submode: xa_submode::AUDIO | xa_submode::REALTIME | xa_submode::FORM2,
        codinginfo: XaFormat {
            stereo: true,
            sample_rate_hz: 37_800,
            bits_per_sample: 4,
            emphasis: false,
        }
        .to_codinginfo(),
    };
    let mut payload = [0u8; MODE2_FORM2_DATA_SIZE];
    payload[0..16].fill(0x04); // filter 0, shift 4
    payload[16..128].fill(0x21); // L=+1, R=+2

    let mut sec = [0u8; RAW_SECTOR_SIZE];
    build_mode2_form2_sector(0, sub, &payload, &mut sec);

    let mut disc = RawCdImage::open_auto(MemoryBlockStorage::new_read_only(sec.to_vec())).unwrap();
    let mut read_back = [0u8; RAW_SECTOR_SIZE];
    disc.read_sector_2352(0, &mut read_back).unwrap();
    let parsed_sub = parse_xa_subheader(&read_back);
    assert!(parsed_sub.is_xa_adpcm());
    assert!(parsed_sub.matches_filter(1, 2));

    let mut dec = XaAdpcmDecoder::new();
    let mut samples = Vec::new();
    let fmt = dec.decode_raw_sector_2352(&read_back, &mut samples);
    assert!(fmt.stereo && fmt.bits_per_sample == 4 && fmt.sample_rate_hz == 37_800);
    assert_eq!(samples.len(), 2016);
    assert_eq!(samples[0], (256, 512)); // (1 << 12) >> 4 = 256, (2 << 12) >> 4 = 512
}

/// Synthetic DiscJuggler `.cdi` v2 / v3 / v3.5 container builder for unit testing.
struct SyntheticCdiTrack<'a> {
    mode: u32,
    sector_size_code: u32,
    control: u32,
    start_lba: u32,
    pregap: u32,
    length: u32,
    extra_flag: u32,
    payload: &'a [u8],
}

fn build_synthetic_cdi(version: CdiVersion, sessions: &[&[SyntheticCdiTrack<'_>]]) -> Vec<u8> {
    let mut out = Vec::new();
    for sess in sessions {
        for tr in *sess {
            out.extend_from_slice(tr.payload);
        }
    }
    let header_offset = out.len() as u32;
    let mut meta = Vec::new();
    meta.extend_from_slice(&(sessions.len() as u16).to_le_bytes());
    for sess in sessions {
        meta.extend_from_slice(&(sess.len() as u16).to_le_bytes());
        for tr in *sess {
            meta.extend_from_slice(&tr.extra_flag.to_le_bytes());
            if tr.extra_flag != 0 {
                meta.extend_from_slice(&[0u8; 8]);
            }
            meta.extend_from_slice(&CDI_TRACK_START_MARK);
            meta.extend_from_slice(&CDI_TRACK_START_MARK);
            meta.extend_from_slice(&[0xAB, 0x00, 0x10, 0x02]);
            let name = b"synthetic.cdi";
            meta.push(name.len() as u8);
            meta.extend_from_slice(name);
            meta.extend_from_slice(&[0u8; 11]);
            meta.extend_from_slice(&2u32.to_le_bytes());
            meta.extend_from_slice(&0u32.to_le_bytes());
            // Extended flag 0x8000_0000 + 8 bytes (standard DiscJuggler layout)
            meta.extend_from_slice(&0x8000_0000u32.to_le_bytes());
            meta.extend_from_slice(&[0u8; 8]);
            meta.extend_from_slice(&2u16.to_le_bytes());
            meta.extend_from_slice(&tr.pregap.to_le_bytes());
            meta.extend_from_slice(&tr.length.to_le_bytes());
            meta.extend_from_slice(&[0u8; 6]);
            meta.extend_from_slice(&tr.mode.to_le_bytes());
            meta.extend_from_slice(&[0u8; 12]);
            meta.extend_from_slice(&tr.start_lba.to_le_bytes());
            let total_len = tr.pregap + tr.length;
            meta.extend_from_slice(&total_len.to_le_bytes());
            meta.extend_from_slice(&[0u8; 16]);
            meta.extend_from_slice(&tr.sector_size_code.to_le_bytes());
            meta.extend_from_slice(&tr.control.to_le_bytes());
            meta.extend_from_slice(&[0u8; 25]);
            if version != CdiVersion::V2 {
                meta.extend_from_slice(&[0x00, 0xFF, 0xFF, 0xFF, 0xFF]);
                meta.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
                meta.extend_from_slice(&[0u8; 78]);
            }
        }
        // Session footer: 12B for v2, 13B for v3 / v3.5.
        meta.extend_from_slice(&[0u8; 12]);
        if version != CdiVersion::V2 {
            meta.push(0);
        }
    }
    out.extend_from_slice(&meta);
    let footer_len = (meta.len() + 8) as u32;
    out.extend_from_slice(&version.to_u32().to_le_bytes());
    let header_val = match version {
        CdiVersion::V2 | CdiVersion::V3 => header_offset,
        CdiVersion::V35 => footer_len,
    };
    out.extend_from_slice(&header_val.to_le_bytes());
    out
}

#[test]
fn discjuggler_cdi_v2_v3_v35_multisession_modes_toc_and_sector_reads() {
    // Session 1: Track 1 Audio/2352 (2 pregap + 4 data sectors) at LBA 0
    let mut audio_payload = vec![0u8; 6 * RAW_SECTOR_SIZE];
    // Put recognizable stereo PCM in sector 0 after the 2-sector pregap (index 2).
    let pcm_off = 2 * RAW_SECTOR_SIZE;
    audio_payload[pcm_off..pcm_off + 4].copy_from_slice(&[0x34, 0x12, 0xCD, 0xAB]);

    // Session 2: Track 2 Mode2/2336 (2 pregap + 20 data sectors) at LBA 11_702
    let mut m2_payload = vec![0u8; 22 * MODE2_RAW_SIZE];
    // Sector at LBA 11_702 (index 2 after pregap): IP.BIN marker
    let ip_off = 2 * MODE2_RAW_SIZE;
    m2_payload[ip_off..ip_off + 8].copy_from_slice(&[0, 0, 0x09, 0, 0, 0, 0x09, 0]);
    m2_payload[ip_off + 8..ip_off + 24].copy_from_slice(b"SEGA SEGAKATANA ");
    // Sector at LBA 11_718 (index 2 + 16): ISO9660 PVD signature
    let pvd_off = (2 + 16) * MODE2_RAW_SIZE;
    m2_payload[pvd_off..pvd_off + 8].copy_from_slice(&[0, 0, 0x09, 0, 0, 0, 0x09, 0]);
    m2_payload[pvd_off + 8] = 0x01;
    m2_payload[pvd_off + 9..pvd_off + 14].copy_from_slice(ISO9660_STANDARD_ID);

    for (ver, extra_flag) in [
        (CdiVersion::V2, 0u32),
        (CdiVersion::V3, 0u32),
        (CdiVersion::V35, 0u32),
        (CdiVersion::V35, 1u32),
    ] {
        let s1 = [SyntheticCdiTrack {
            mode: 0,
            sector_size_code: 2, // 2352
            control: 0,
            start_lba: 0,
            pregap: 2,
            length: 4,
            extra_flag,
            payload: &audio_payload,
        }];
        let s2 = [SyntheticCdiTrack {
            mode: 2,
            sector_size_code: 1, // 2336
            control: 4,
            start_lba: 11_702,
            pregap: 2,
            length: 20,
            extra_flag: 0,
            payload: &m2_payload,
        }];
        let cdi_bytes = build_synthetic_cdi(ver, &[&s1, &s2]);

        let mut mem = MemoryBlockStorage::new_read_only(cdi_bytes.clone());
        assert!(
            is_cdi_storage(&mut mem),
            "is_cdi_storage failed for {ver:?}"
        );
        let hdr = parse_cdi_header(&mut mem).expect("parse_cdi_header");
        assert_eq!(hdr.version, ver);
        assert_eq!(hdr.session_count, 2);
        assert_eq!(hdr.toc.session_count(), 2);
        assert_eq!(hdr.toc.tracks.len(), 2);
        assert_eq!(hdr.toc.tracks[0].session, 1);
        assert_eq!(hdr.toc.tracks[0].mode, TrackMode::Audio);
        assert_eq!(hdr.toc.tracks[0].start_lba, 0);
        assert_eq!(hdr.toc.tracks[1].session, 2);
        assert_eq!(hdr.toc.tracks[1].mode, TrackMode::Mode2_2336);
        assert_eq!(hdr.toc.tracks[1].start_lba, 11_702);
        assert_eq!(hdr.toc.total_sectors, 11_722);

        let mut disc =
            OpenedDisc::open_auto(Box::new(MemoryBlockStorage::new_read_only(cdi_bytes)))
                .expect("OpenedDisc::open_auto CDI");
        assert!(matches!(disc, OpenedDisc::Cdi(_)));

        // Read Session 1 Audio LBA 0 (must skip 2-sector pregap!)
        let mut raw = [0u8; RAW_SECTOR_SIZE];
        disc.read_sector_2352(0, &mut raw).unwrap();
        assert_eq!(&raw[0..4], &[0x34, 0x12, 0xCD, 0xAB]);

        // Read unbacked inter-session gap LBA 500 -> clean zero-fill
        raw.fill(0xEE);
        disc.read_sector_2352(500, &mut raw).unwrap();
        assert!(raw.iter().all(|&b| b == 0));

        // Read Session 2 Mode2/2336 IP.BIN (LBA 11_702) and PVD (LBA 11_718)
        let mut ud = [0u8; USER_DATA_SIZE];
        disc.read_sector_data(11_702, &mut ud).unwrap();
        assert_eq!(&ud[0..16], b"SEGA SEGAKATANA ");
        disc.read_sector_data(11_718, &mut ud).unwrap();
        assert_eq!(ud[0], 0x01);
        assert_eq!(&ud[1..6], ISO9660_STANDARD_ID);
    }

    // Also test Mode1/2048 track inside a CDI v2 container + false-positive rejection.
    let mut m1_payload = vec![0u8; 3 * USER_DATA_SIZE];
    m1_payload[USER_DATA_SIZE..USER_DATA_SIZE + 8].copy_from_slice(b"MODE1OK!");
    let s1_m1 = [SyntheticCdiTrack {
        mode: 1,
        sector_size_code: 0, // 2048
        control: 4,
        start_lba: 0,
        pregap: 1,
        length: 2,
        extra_flag: 0,
        payload: &m1_payload,
    }];
    let m1_cdi = build_synthetic_cdi(CdiVersion::V2, &[&s1_m1]);
    let mut m1_disc =
        CdiImage::open(MemoryBlockStorage::new_read_only(m1_cdi)).expect("Mode1/2048 CDI");
    assert_eq!(m1_disc.toc().tracks[0].mode, TrackMode::Mode1_2048);
    let mut ud = [0u8; USER_DATA_SIZE];
    m1_disc.read_sector_data(0, &mut ud).unwrap();
    assert_eq!(&ud[0..8], b"MODE1OK!");

    // False-positive rejection: random blob ending with CDI v3.5 version magic but no start marks.
    let mut bogus = vec![0x55u8; 256];
    bogus[248..252].copy_from_slice(&CDI_V35_VERSION.to_le_bytes());
    bogus[252..256].copy_from_slice(&128u32.to_le_bytes());
    assert!(!is_cdi_storage(&mut MemoryBlockStorage::new_read_only(
        bogus
    )));
}

#[test]
fn megacd_cooked_iso_lcm_301056_bytes_detects_mode1_2048_before_raw_2352() {
    // 301,056 == lcm(2352, 2048) == 147 * 2048 == 128 * 2352.
    // A non-ISO9660 homebrew Mega-CD `.iso` of this exact length has no `\x01CD001` PVD at LBA 16
    // and no 2352-byte sync header, but starts with "SEGADISCSYSTEM" or "SEGABOOTDISC" at byte 0.
    const LCM_LEN: usize = 301_056;
    assert_eq!(LCM_LEN % RAW_SECTOR_SIZE, 0);
    assert_eq!(LCM_LEN % USER_DATA_SIZE, 0);

    for magic in [
        b"SEGADISCSYSTEM  ".as_slice(),
        b"SEGABOOTDISC    ".as_slice(),
    ] {
        let mut iso = vec![0u8; LCM_LEN];
        iso[0..magic.len()].copy_from_slice(magic);
        // Distinct marker at cooked LBA 1, offset 0 (byte 2048).
        iso[USER_DATA_SIZE..USER_DATA_SIZE + 8].copy_from_slice(b"MCD-LBA1");

        let mut disc = OpenedDisc::open_auto(Box::new(MemoryBlockStorage::new_read_only(iso)))
            .expect("Mega-CD cooked 301,056-byte ISO must open cleanly");
        assert_eq!(disc.toc().tracks.len(), 1);
        assert_eq!(disc.toc().tracks[0].mode, TrackMode::Mode1_2048);
        assert_eq!(disc.toc().total_sectors, (LCM_LEN / USER_DATA_SIZE) as u32);

        let mut sec0 = [0u8; USER_DATA_SIZE];
        disc.read_sector_data(0, &mut sec0).unwrap();
        assert_eq!(&sec0[0..magic.len()], magic);

        let mut sec1 = [0u8; USER_DATA_SIZE];
        disc.read_sector_data(1, &mut sec1).unwrap();
        assert_eq!(&sec1[0..8], b"MCD-LBA1");
    }
}
