// SPDX-License-Identifier: MIT
//! Deterministic `no_std` color conversions, fixed-point helpers, math utilities, and 64-bit
//! `xxhash64` content hashing for Sega Saturn VDP1 & VDP2.

/// Expands a 5-bit Sega Saturn color channel (`0..=31`) to full-range 8-bit (`0..=255`).
#[inline]
pub const fn expand5_to_8(c: u16) -> u8 {
    let v = (c & 0x1F) as u8;
    (v << 3) | (v >> 2)
}

/// Decodes a Sega Saturn 15-bit BGR555 color (`bit15=MSB, 14..10=B, 9..5=G, 4..0=R`) into
/// RGBA8888 with the supplied alpha byte.
#[inline]
pub const fn decode_saturn_rgb555(word: u16, alpha: u8) -> [u8; 4] {
    let r = expand5_to_8(word & 0x1F);
    let g = expand5_to_8((word >> 5) & 0x1F);
    let b = expand5_to_8((word >> 10) & 0x1F);
    [r, g, b, alpha]
}

/// Encodes 5-bit `(r, g, b)` components (`0..=31`) and `msb` flag into a Sega Saturn RGB555 word.
#[inline]
pub const fn encode_saturn_rgb555(r5: u8, g5: u8, b5: u8, msb: bool) -> u16 {
    (if msb { 0x8000 } else { 0 })
        | (((b5 as u16) & 0x1F) << 10)
        | (((g5 as u16) & 0x1F) << 5)
        | ((r5 as u16) & 0x1F)
}

/// Decodes a Sega Saturn 24-bit CRAM Mode 2 / RGB888 word (`0x00BB_GGRR`) into RGBA8888.
#[inline]
pub const fn decode_saturn_rgb888(word: u32, alpha: u8) -> [u8; 4] {
    let r = (word & 0xFF) as u8;
    let g = ((word >> 8) & 0xFF) as u8;
    let b = ((word >> 16) & 0xFF) as u8;
    [r, g, b, alpha]
}

/// Encodes `(r, g, b)` bytes and `msb` bit into a Saturn 32-bit RGB888 word (`0xMB_GG_RR` / `0x80BB_GGRR`).
#[inline]
pub const fn encode_saturn_rgb888(r: u8, g: u8, b: u8, msb: bool) -> u32 {
    (if msb { 0x8000_0000 } else { 0 })
        | ((b as u32) << 16)
        | ((g as u32) << 8)
        | (r as u32)
}

/// Halves the RGB channels of a Saturn RGB555 pixel (preserving bit 15 MSB).
#[inline]
pub const fn rgb555_half_lum(word: u16) -> u16 {
    let r = (word & 0x1F) >> 1;
    let g = ((word >> 5) & 0x1F) >> 1;
    let b = ((word >> 10) & 0x1F) >> 1;
    (word & 0x8000) | (b << 10) | (g << 5) | r
}

/// Blends two Saturn RGB555 pixels 50/50 (VDP1 half-transparent color calculation).
#[inline]
pub const fn rgb555_half_blend(src: u16, dst: u16) -> u16 {
    let r = ((src & 0x1F) + (dst & 0x1F)) >> 1;
    let g = (((src >> 5) & 0x1F) + ((dst >> 5) & 0x1F)) >> 1;
    let b = (((src >> 10) & 0x1F) + ((dst >> 10) & 0x1F)) >> 1;
    0x8000 | (b << 10) | (g << 5) | r
}

/// Applies a signed VDP1 Gouraud table entry (`g_i - 16` per 5-bit channel) to a Saturn RGB555 pixel.
#[inline]
pub const fn rgb555_apply_gouraud(base: u16, gr: i32, gg: i32, gb: i32) -> u16 {
    let r = clamp_i32((base & 0x1F) as i32 + gr - 16, 0, 31) as u16;
    let g = clamp_i32(((base >> 5) & 0x1F) as i32 + gg - 16, 0, 31) as u16;
    let b = clamp_i32(((base >> 10) & 0x1F) as i32 + gb - 16, 0, 31) as u16;
    (base & 0x8000) | (b << 10) | (g << 5) | r
}

/// Decodes a 16-bit VDP1 Gouraud table entry into signed normalized additive tint
/// `[(r - 16) / 31.0, (g - 16) / 31.0, (b - 16) / 31.0]` in `[-0.516129, +0.483871]`.
#[inline]
pub fn decode_gouraud_tint(entry: u16) -> [f32; 3] {
    let r = (entry & 0x1F) as i32 - 16;
    let g = ((entry >> 5) & 0x1F) as i32 - 16;
    let b = ((entry >> 10) & 0x1F) as i32 - 16;
    [r as f32 / 31.0, g as f32 / 31.0, b as f32 / 31.0]
}

/// Extracts raw 5-bit `(r, g, b)` components (`0..=31`) from a 16-bit Gouraud table entry.
#[inline]
pub const fn decode_gouraud_5bit(entry: u16) -> [i32; 3] {
    [
        (entry & 0x1F) as i32,
        ((entry >> 5) & 0x1F) as i32,
        ((entry >> 10) & 0x1F) as i32,
    ]
}

/// Sign-extends an `N`-bit unsigned integer stored in a `u32` (for `1 <= bits <= 32`).
#[inline]
pub const fn sign_extend_u32(val: u32, bits: u32) -> i32 {
    let shift = 32 - bits;
    ((val << shift) as i32) >> shift
}

/// Sign-extends an 11-bit Saturn VDP1 coordinate into `i32` (`-1024..=+1023`).
#[inline]
pub const fn sign_extend_11(v: u16) -> i32 {
    (((v << 5) as i16) >> 5) as i32
}

/// Sign-extends a 9-bit Saturn VDP2 Color Offset register (`-256..=+255`).
#[inline]
pub const fn sign_extend_9(v: u16) -> i32 {
    (((v << 7) as i16) >> 7) as i32
}

/// Const-compatible `i32` clamp helper.
#[inline]
pub const fn clamp_i32(v: i32, lo: i32, hi: i32) -> i32 {
    if v < lo {
        lo
    } else if v > hi {
        hi
    } else {
        v
    }
}

/// Deterministic `no_std` square root via Newton-Raphson (bit-exact across native & WASM).
#[inline]
pub fn sqrt_f32(x: f32) -> f32 {
    if !x.is_finite() || x <= 0.0 {
        return 0.0;
    }
    // Fast initial estimate via IEEE-754 exponent halving, followed by 5 Newton steps.
    let bits = x.to_bits();
    let approx_bits = ((bits >> 1) + (0x3F80_0000 >> 1)) & 0x7FFF_FFFF;
    let mut y = f32::from_bits(approx_bits);
    for _ in 0..5 {
        y = 0.5 * (y + x / y);
    }
    y
}

/// Deterministic `no_std` rounding of normalized `[0.0, 1.0]` float into `u8`.
#[inline]
pub fn norm_to_u8(x: f32) -> u8 {
    let c = x.clamp(0.0, 1.0);
    (c * 255.0 + 0.5) as u8
}

/// Clamps Saturn VDP1 internal resolution scaling to `1..=4`.
#[inline]
pub const fn clamp_internal_scale(scale: u8) -> u8 {
    if scale < 1 {
        1
    } else if scale > 4 {
        4
    } else {
        scale
    }
}

/// Deterministic 64-bit `xxhash64` (clean-room safe Rust, `no_std`, bit-exact across native & WASM).
pub fn xxhash64(data: &[u8], seed: u64) -> u64 {
    const P1: u64 = 0x9E37_79B1_85EB_CA87;
    const P2: u64 = 0xC2B2_AE3D_27D4_EB4F;
    const P3: u64 = 0x1656_67B1_9E37_79F9;
    const P4: u64 = 0x85EB_CA77_C2B2_AE63;
    const P5: u64 = 0x27D4_EB2F_1656_67C5;

    #[inline(always)]
    fn round(acc: u64, input: u64) -> u64 {
        acc.wrapping_add(input.wrapping_mul(P2))
            .rotate_left(31)
            .wrapping_mul(P1)
    }
    #[inline(always)]
    fn merge_round(mut acc: u64, val: u64) -> u64 {
        let v = round(0, val);
        acc ^= v;
        acc.wrapping_mul(P1).wrapping_add(P4)
    }
    #[inline(always)]
    fn read_u64(b: &[u8]) -> u64 {
        u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
    }
    #[inline(always)]
    fn read_u32(b: &[u8]) -> u32 {
        u32::from_le_bytes([b[0], b[1], b[2], b[3]])
    }

    let len = data.len();
    let mut h64: u64;
    let rem: &[u8];

    if len >= 32 {
        let mut v1 = seed.wrapping_add(P1).wrapping_add(P2);
        let mut v2 = seed.wrapping_add(P2);
        let mut v3 = seed;
        let mut v4 = seed.wrapping_sub(P1);

        let chunks = data.chunks_exact(32);
        rem = chunks.remainder();
        for c in chunks {
            v1 = round(v1, read_u64(&c[0..8]));
            v2 = round(v2, read_u64(&c[8..16]));
            v3 = round(v3, read_u64(&c[16..24]));
            v4 = round(v4, read_u64(&c[24..32]));
        }

        h64 = v1
            .rotate_left(1)
            .wrapping_add(v2.rotate_left(7))
            .wrapping_add(v3.rotate_left(12))
            .wrapping_add(v4.rotate_left(18));
        h64 = merge_round(h64, v1);
        h64 = merge_round(h64, v2);
        h64 = merge_round(h64, v3);
        h64 = merge_round(h64, v4);
    } else {
        h64 = seed.wrapping_add(P5);
        rem = data;
    }

    h64 = h64.wrapping_add(len as u64);

    let mut i = 0usize;
    let rem_len = rem.len();
    while i + 8 <= rem_len {
        let k1 = round(0, read_u64(&rem[i..i + 8]));
        h64 ^= k1;
        h64 = h64.rotate_left(27).wrapping_mul(P1).wrapping_add(P4);
        i += 8;
    }

    if i + 4 <= rem_len {
        let k1 = u64::from(read_u32(&rem[i..i + 4])).wrapping_mul(P1);
        h64 ^= k1;
        h64 = h64.rotate_left(23).wrapping_mul(P2).wrapping_add(P3);
        i += 4;
    }

    while i < rem_len {
        h64 ^= u64::from(rem[i]).wrapping_mul(P5);
        h64 = h64.rotate_left(11).wrapping_mul(P1);
        i += 1;
    }

    h64 ^= h64 >> 33;
    h64 = h64.wrapping_mul(P2);
    h64 ^= h64 >> 29;
    h64 = h64.wrapping_mul(P3);
    h64 ^= h64 >> 32;
    h64
}

/// Zero-allocation streaming `xxhash64` producing 100% bit-identical digests to [`xxhash64`].
pub(crate) struct XxHash64 {
    seed: u64,
    total_len: u64,
    v1: u64,
    v2: u64,
    v3: u64,
    v4: u64,
    buf: [u8; 32],
    buf_len: usize,
}

impl XxHash64 {
    const P1: u64 = 0x9E37_79B1_85EB_CA87;
    const P2: u64 = 0xC2B2_AE3D_27D4_EB4F;
    const P3: u64 = 0x1656_67B1_9E37_79F9;
    const P4: u64 = 0x85EB_CA77_C2B2_AE63;
    const P5: u64 = 0x27D4_EB2F_1656_67C5;

    #[inline]
    pub(crate) const fn new(seed: u64) -> Self {
        Self {
            seed,
            total_len: 0,
            v1: seed.wrapping_add(Self::P1).wrapping_add(Self::P2),
            v2: seed.wrapping_add(Self::P2),
            v3: seed,
            v4: seed.wrapping_sub(Self::P1),
            buf: [0; 32],
            buf_len: 0,
        }
    }

    #[inline(always)]
    const fn round(acc: u64, input: u64) -> u64 {
        acc.wrapping_add(input.wrapping_mul(Self::P2))
            .rotate_left(31)
            .wrapping_mul(Self::P1)
    }

    #[inline(always)]
    const fn merge_round(mut acc: u64, val: u64) -> u64 {
        let v = Self::round(0, val);
        acc ^= v;
        acc.wrapping_mul(Self::P1).wrapping_add(Self::P4)
    }

    #[inline(always)]
    fn consume_stripe(&mut self, c: &[u8]) {
        self.v1 = Self::round(
            self.v1,
            u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]),
        );
        self.v2 = Self::round(
            self.v2,
            u64::from_le_bytes([c[8], c[9], c[10], c[11], c[12], c[13], c[14], c[15]]),
        );
        self.v3 = Self::round(
            self.v3,
            u64::from_le_bytes([c[16], c[17], c[18], c[19], c[20], c[21], c[22], c[23]]),
        );
        self.v4 = Self::round(
            self.v4,
            u64::from_le_bytes([c[24], c[25], c[26], c[27], c[28], c[29], c[30], c[31]]),
        );
    }

    #[inline]
    pub(crate) fn write(&mut self, mut bytes: &[u8]) {
        self.total_len = self.total_len.wrapping_add(bytes.len() as u64);
        if self.buf_len > 0 {
            let need = 32 - self.buf_len;
            if bytes.len() < need {
                self.buf[self.buf_len..self.buf_len + bytes.len()].copy_from_slice(bytes);
                self.buf_len += bytes.len();
                return;
            }
            self.buf[self.buf_len..32].copy_from_slice(&bytes[..need]);
            let stripe = self.buf;
            self.consume_stripe(&stripe);
            self.buf_len = 0;
            bytes = &bytes[need..];
        }
        let chunks = bytes.chunks_exact(32);
        let rem = chunks.remainder();
        for c in chunks {
            self.consume_stripe(c);
        }
        if !rem.is_empty() {
            self.buf[..rem.len()].copy_from_slice(rem);
            self.buf_len = rem.len();
        }
    }

    #[inline]
    pub(crate) fn finish(self) -> u64 {
        let mut h64 = if self.total_len >= 32 {
            let mut h = self
                .v1
                .rotate_left(1)
                .wrapping_add(self.v2.rotate_left(7))
                .wrapping_add(self.v3.rotate_left(12))
                .wrapping_add(self.v4.rotate_left(18));
            h = Self::merge_round(h, self.v1);
            h = Self::merge_round(h, self.v2);
            h = Self::merge_round(h, self.v3);
            h = Self::merge_round(h, self.v4);
            h
        } else {
            self.seed.wrapping_add(Self::P5)
        };

        h64 = h64.wrapping_add(self.total_len);
        let rem = &self.buf[..self.buf_len];
        let mut i = 0usize;
        while i + 8 <= rem.len() {
            let k1 = Self::round(
                0,
                u64::from_le_bytes([
                    rem[i],
                    rem[i + 1],
                    rem[i + 2],
                    rem[i + 3],
                    rem[i + 4],
                    rem[i + 5],
                    rem[i + 6],
                    rem[i + 7],
                ]),
            );
            h64 ^= k1;
            h64 = h64.rotate_left(27).wrapping_mul(Self::P1).wrapping_add(Self::P4);
            i += 8;
        }
        if i + 4 <= rem.len() {
            let k1 = u64::from(u32::from_le_bytes([
                rem[i],
                rem[i + 1],
                rem[i + 2],
                rem[i + 3],
            ]))
            .wrapping_mul(Self::P1);
            h64 ^= k1;
            h64 = h64.rotate_left(23).wrapping_mul(Self::P2).wrapping_add(Self::P3);
            i += 4;
        }
        while i < rem.len() {
            h64 ^= u64::from(rem[i]).wrapping_mul(Self::P5);
            h64 = h64.rotate_left(11).wrapping_mul(Self::P1);
            i += 1;
        }
        h64 ^= h64 >> 33;
        h64 = h64.wrapping_mul(Self::P2);
        h64 ^= h64 >> 29;
        h64 = h64.wrapping_mul(Self::P3);
        h64 ^= h64 >> 32;
        h64
    }
}
