// SPDX-License-Identifier: MIT
//! Clean-room `no_std` RDRAM memory trait, big-endian helpers, flat test RAM, and `xxhash64`.

use alloc::vec;
use alloc::vec::Vec;

/// Default N64 standard RDRAM size (4 MiB).
pub const N64_RDRAM_4MB: usize = 4 * 1024 * 1024;
/// N64 Expansion Pak RDRAM size (8 MiB).
pub const N64_RDRAM_8MB: usize = 8 * 1024 * 1024;
/// 24-bit physical RDRAM address mask (`0x00FF_FFFF`).
pub const RDRAM_ADDR_MASK: u32 = 0x00FF_FFFF;

/// Static-dispatch (zero `dyn`) RDRAM bus interface used by RSP DMA, HLE RSP, and LLE RDP.
///
/// N64 RDRAM is **big-endian**; multi-byte helpers read/write in big-endian byte order while
/// clamping/wrapping cleanly so out-of-range physical accesses never panic.
pub trait RcpMemory {
    /// Total accessible RDRAM capacity in bytes (typically 4 MiB or 8 MiB).
    fn rdram_len(&self) -> usize;

    /// Reads one byte at physical RDRAM address `addr` (returns `0` if out of bounds).
    fn read_u8(&self, addr: u32) -> u8;

    /// Writes one byte at physical RDRAM address `addr` (no-op if out of bounds).
    fn write_u8(&mut self, addr: u32, val: u8);

    /// Reads a big-endian 16-bit halfword at `addr`.
    #[inline]
    fn read_u16_be(&self, addr: u32) -> u16 {
        let a = addr & RDRAM_ADDR_MASK;
        u16::from_be_bytes([self.read_u8(a), self.read_u8(a.wrapping_add(1))])
    }

    /// Writes a big-endian 16-bit halfword at `addr`.
    #[inline]
    fn write_u16_be(&mut self, addr: u32, val: u16) {
        let a = addr & RDRAM_ADDR_MASK;
        let b = val.to_be_bytes();
        self.write_u8(a, b[0]);
        self.write_u8(a.wrapping_add(1), b[1]);
    }

    /// Reads a big-endian 32-bit word at `addr`.
    #[inline]
    fn read_u32_be(&self, addr: u32) -> u32 {
        let a = addr & RDRAM_ADDR_MASK;
        u32::from_be_bytes([
            self.read_u8(a),
            self.read_u8(a.wrapping_add(1)),
            self.read_u8(a.wrapping_add(2)),
            self.read_u8(a.wrapping_add(3)),
        ])
    }

    /// Writes a big-endian 32-bit word at `addr`.
    #[inline]
    fn write_u32_be(&mut self, addr: u32, val: u32) {
        let a = addr & RDRAM_ADDR_MASK;
        let b = val.to_be_bytes();
        self.write_u8(a, b[0]);
        self.write_u8(a.wrapping_add(1), b[1]);
        self.write_u8(a.wrapping_add(2), b[2]);
        self.write_u8(a.wrapping_add(3), b[3]);
    }

    /// Reads a big-endian 64-bit doubleword at `addr`.
    #[inline]
    fn read_u64_be(&self, addr: u32) -> u64 {
        let a = addr & RDRAM_ADDR_MASK;
        let hi = self.read_u32_be(a) as u64;
        let lo = self.read_u32_be(a.wrapping_add(4)) as u64;
        (hi << 32) | lo
    }

    /// Writes a big-endian 64-bit doubleword at `addr`.
    #[inline]
    fn write_u64_be(&mut self, addr: u32, val: u64) {
        let a = addr & RDRAM_ADDR_MASK;
        self.write_u32_be(a, (val >> 32) as u32);
        self.write_u32_be(a.wrapping_add(4), val as u32);
    }

    /// Bulk-reads `dst.len()` bytes starting at `addr` (zero-filling out-of-bounds tail).
    fn read_slice(&self, addr: u32, dst: &mut [u8]) {
        let base = addr & RDRAM_ADDR_MASK;
        for (i, slot) in dst.iter_mut().enumerate() {
            *slot = self.read_u8(base.wrapping_add(i as u32));
        }
    }

    /// Bulk-writes `src` starting at `addr`.
    fn write_slice(&mut self, addr: u32, src: &[u8]) {
        let base = addr & RDRAM_ADDR_MASK;
        for (i, &b) in src.iter().enumerate() {
            self.write_u8(base.wrapping_add(i as u32), b);
        }
    }
}

/// Owned flat RDRAM buffer for standalone testing, CLI headless rendering, and benchmarks.
#[derive(Clone, Debug)]
pub struct FlatRdram {
    pub data: Vec<u8>,
}

impl FlatRdram {
    /// Allocates a zero-initialized RDRAM buffer of `size` bytes.
    pub fn new(size: usize) -> Self {
        Self {
            data: vec![0u8; size],
        }
    }

    /// Allocates a standard 4 MiB N64 RDRAM buffer.
    pub fn new_4mb() -> Self {
        Self::new(N64_RDRAM_4MB)
    }

    /// Allocates an 8 MiB Expansion Pak RDRAM buffer.
    pub fn new_8mb() -> Self {
        Self::new(N64_RDRAM_8MB)
    }
}

impl RcpMemory for FlatRdram {
    #[inline]
    fn rdram_len(&self) -> usize {
        self.data.len()
    }

    #[inline]
    fn read_u8(&self, addr: u32) -> u8 {
        let idx = (addr & RDRAM_ADDR_MASK) as usize;
        self.data.get(idx).copied().unwrap_or(0)
    }

    #[inline]
    fn write_u8(&mut self, addr: u32, val: u8) {
        let idx = (addr & RDRAM_ADDR_MASK) as usize;
        if let Some(slot) = self.data.get_mut(idx) {
            *slot = val;
        }
    }

    fn read_slice(&self, addr: u32, dst: &mut [u8]) {
        let base = (addr & RDRAM_ADDR_MASK) as usize;
        if base < self.data.len() {
            let avail = (self.data.len() - base).min(dst.len());
            dst[..avail].copy_from_slice(&self.data[base..base + avail]);
            if avail < dst.len() {
                dst[avail..].fill(0);
            }
        } else {
            dst.fill(0);
        }
    }

    fn write_slice(&mut self, addr: u32, src: &[u8]) {
        let base = (addr & RDRAM_ADDR_MASK) as usize;
        if base < self.data.len() {
            let avail = (self.data.len() - base).min(src.len());
            self.data[base..base + avail].copy_from_slice(&src[..avail]);
        }
    }
}

/// Clean-room, `no_std`, deterministic 64-bit XXHash64 for texture & microcode content hashing.
pub fn xxhash64(data: &[u8], seed: u64) -> u64 {
    const P1: u64 = 0x9E37_79B1_85EB_CA87;
    const P2: u64 = 0xC2B2_AE3D_27D4_EB4F;
    const P3: u64 = 0x1656_67B1_9E37_79F9;
    const P4: u64 = 0x85EB_CA77_C2B2_AE63;
    const P5: u64 = 0x27D4_EB2F_1656_67C5;

    #[inline(always)]
    fn round(acc: u64, lane: u64) -> u64 {
        acc.wrapping_add(lane.wrapping_mul(P2))
            .rotate_left(31)
            .wrapping_mul(P1)
    }

    #[inline(always)]
    fn merge_round(acc: u64, val: u64) -> u64 {
        let v = round(0, val);
        (acc ^ v).wrapping_mul(P1).wrapping_add(P4)
    }

    #[inline(always)]
    fn read_le_u64(b: &[u8]) -> u64 {
        u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
    }

    #[inline(always)]
    fn read_le_u32(b: &[u8]) -> u32 {
        u32::from_le_bytes([b[0], b[1], b[2], b[3]])
    }

    let len = data.len();
    let mut idx = 0usize;

    let mut h64 = if len >= 32 {
        let mut v1 = seed.wrapping_add(P1).wrapping_add(P2);
        let mut v2 = seed.wrapping_add(P2);
        let mut v3 = seed;
        let mut v4 = seed.wrapping_sub(P1);

        while idx + 32 <= len {
            v1 = round(v1, read_le_u64(&data[idx..idx + 8]));
            v2 = round(v2, read_le_u64(&data[idx + 8..idx + 16]));
            v3 = round(v3, read_le_u64(&data[idx + 16..idx + 24]));
            v4 = round(v4, read_le_u64(&data[idx + 24..idx + 32]));
            idx += 32;
        }

        let mut h = v1
            .rotate_left(1)
            .wrapping_add(v2.rotate_left(7))
            .wrapping_add(v3.rotate_left(12))
            .wrapping_add(v4.rotate_left(18));
        h = merge_round(h, v1);
        h = merge_round(h, v2);
        h = merge_round(h, v3);
        h = merge_round(h, v4);
        h
    } else {
        seed.wrapping_add(P5)
    };

    h64 = h64.wrapping_add(len as u64);

    while idx + 8 <= len {
        let k1 = round(0, read_le_u64(&data[idx..idx + 8]));
        h64 ^= k1;
        h64 = h64.rotate_left(27).wrapping_mul(P1).wrapping_add(P4);
        idx += 8;
    }

    if idx + 4 <= len {
        let k = (read_le_u32(&data[idx..idx + 4]) as u64).wrapping_mul(P1);
        h64 ^= k;
        h64 = h64.rotate_left(23).wrapping_mul(P2).wrapping_add(P3);
        idx += 4;
    }

    while idx < len {
        h64 ^= (data[idx] as u64).wrapping_mul(P5);
        h64 = h64.rotate_left(11).wrapping_mul(P1);
        idx += 1;
    }

    h64 ^= h64 >> 33;
    h64 = h64.wrapping_mul(P2);
    h64 ^= h64 >> 29;
    h64 = h64.wrapping_mul(P3);
    h64 ^= h64 >> 32;
    h64
}
