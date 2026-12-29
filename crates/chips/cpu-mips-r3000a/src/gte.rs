// SPDX-License-Identifier: MIT
//! Clean-room bit-exact PS1 COP2 Geometry Transformation Engine (GTE) with
//! exact `UNR` Newton-Raphson hardware division, all 23 commands, full `FLAG`
//! saturation semantics, safe `wasm32 simd128` vector multiplication kernels,
//! and an optional PGXP high-precision floating-point vertex side-channel.

/// GTE `FLAG` register (control register 31) bit masks.
pub mod gte_flag {
    /// `IR0` saturated (`0..=0x1000`, bit 12 — excluded from bit 31 checksum).
    pub const IR0_SAT: u32 = 1 << 12;
    /// `SY2` saturated (`-0x400..=+0x3FF`, bit 13).
    pub const SY2_SAT: u32 = 1 << 13;
    /// `SX2` saturated (`-0x400..=+0x3FF`, bit 14).
    pub const SX2_SAT: u32 = 1 << 14;
    /// `MAC0` negative underflow (`< -0x8000_0000`, bit 15).
    pub const MAC0_NEG: u32 = 1 << 15;
    /// `MAC0` positive overflow (`> +0x7FFF_FFFF`, bit 16).
    pub const MAC0_POS: u32 = 1 << 16;
    /// Divide overflow (`H >= SZ3 * 2`, bit 17).
    pub const DIV_OVF: u32 = 1 << 17;
    /// `SZ3` or `OTZ` saturated (`0..=0xFFFF`, bit 18).
    pub const SZ3_OTZ_SAT: u32 = 1 << 18;
    /// Color FIFO `B` saturated (`0..=0xFF`, bit 19 — excluded from bit 31 checksum).
    pub const COLOR_B_SAT: u32 = 1 << 19;
    /// Color FIFO `G` saturated (`0..=0xFF`, bit 20 — excluded from bit 31 checksum).
    pub const COLOR_G_SAT: u32 = 1 << 20;
    /// Color FIFO `R` saturated (`0..=0xFF`, bit 21 — excluded from bit 31 checksum).
    pub const COLOR_R_SAT: u32 = 1 << 21;
    /// `IR3` saturated (bit 22 — excluded from bit 31 checksum!).
    pub const IR3_SAT: u32 = 1 << 22;
    /// `IR2` saturated (bit 23).
    pub const IR2_SAT: u32 = 1 << 23;
    /// `IR1` saturated (bit 24).
    pub const IR1_SAT: u32 = 1 << 24;
    /// `MAC3` 44-bit negative underflow (bit 25).
    pub const MAC3_NEG: u32 = 1 << 25;
    /// `MAC2` 44-bit negative underflow (bit 26).
    pub const MAC2_NEG: u32 = 1 << 26;
    /// `MAC1` 44-bit negative underflow (bit 27).
    pub const MAC1_NEG: u32 = 1 << 27;
    /// `MAC3` 44-bit positive overflow (bit 28).
    pub const MAC3_POS: u32 = 1 << 28;
    /// `MAC2` 44-bit positive overflow (bit 29).
    pub const MAC2_POS: u32 = 1 << 29;
    /// `MAC1` 44-bit positive overflow (bit 30).
    pub const MAC1_POS: u32 = 1 << 30;
    /// Error summary checksum bit (bit 31): set iff `(flag & ERROR_SUMMARY_MASK) != 0`.
    pub const ERROR: u32 = 1 << 31;

    /// Bits `30..=23` and `18..=13` that drive bit 31 (`ERROR`).
    pub const ERROR_SUMMARY_MASK: u32 = 0x7F87_E000;
    /// Writable bits via `CTC2 $31` (`bits 30..=12`).
    pub const WRITE_MASK: u32 = 0x7FFF_F000;
}

/// 44-bit signed MAC1/2/3 upper limit (`+0x7FF_FFFF_FFFF`).
const MAC44_MAX: i64 = (1i64 << 43) - 1;
/// 44-bit signed MAC1/2/3 lower limit (`-0x800_0000_0000`).
const MAC44_MIN: i64 = -(1i64 << 43);

/// Build the exact 257-entry PS1 GTE `UNR` Newton-Raphson initial estimate table
/// at compile time from its closed-form mathematical definition.
const fn build_unr_table() -> [u8; 257] {
    let mut table = [0u8; 257];
    let mut i = 0usize;
    while i < 257 {
        let d = 0x100u32 + (i as u32);
        let q = (0x4_0000u32 / d + 1) >> 1;
        table[i] = if q > 0x101 { (q - 0x101) as u8 } else { 0 };
        i += 1;
    }
    table
}

/// Exact 257-byte PS1 GTE `UNR` hardware division lookup table.
pub const UNR_TABLE: [u8; 257] = build_unr_table();

/// Safe `wasm32 simd128` 3-lane `i16 × i16 -> i32` product helper with
/// 100% bit-identical scalar fallback on non-`wasm32` targets.
///
/// Since `i16::MIN * i16::MIN = 0x4000_0000 <= i32::MAX`, the 32-bit lane
/// products never overflow and are strictly bit-identical across all targets.
#[inline(always)]
fn mul3_i16_to_i32(a: [i16; 3], b: [i16; 3]) -> [i32; 3] {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::{i32x4, i32x4_extract_lane, i32x4_mul};
        let va = i32x4(i32::from(a[0]), i32::from(a[1]), i32::from(a[2]), 0);
        let vb = i32x4(i32::from(b[0]), i32::from(b[1]), i32::from(b[2]), 0);
        let p = i32x4_mul(va, vb);
        [
            i32x4_extract_lane::<0>(p),
            i32x4_extract_lane::<1>(p),
            i32x4_extract_lane::<2>(p),
        ]
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        [
            i32::from(a[0]) * i32::from(b[0]),
            i32::from(a[1]) * i32::from(b[1]),
            i32::from(a[2]) * i32::from(b[2]),
        ]
    }
}

/// Documented hardware cycle duration for a GTE command (`funct = raw & 0x3F`).
#[inline]
pub const fn gte_command_cycles(funct: u8) -> u32 {
    match funct & 0x3F {
        0x01 => 15,       // RTPS
        0x06 => 8,        // NCLIP
        0x0C => 6,        // OP
        0x10 => 8,        // DPCS
        0x11 => 8,        // INTPL
        0x12 => 8,        // MVMVA
        0x13 => 19,       // NCDS
        0x14 => 13,       // CDP
        0x16 => 44,       // NCDT
        0x1A | 0x29 => 8, // DCPL (0x1A is hardware mirror)
        0x1B => 17,       // NCCS
        0x1C => 11,       // CC
        0x1E => 14,       // NCS
        0x20 => 30,       // NCT
        0x28 => 5,        // SQR
        0x2A => 17,       // DPCT
        0x2D => 5,        // AVSZ3
        0x2E => 6,        // AVSZ4
        0x30 => 23,       // RTPT
        0x3D => 5,        // GPF
        0x3E => 5,        // GPL
        0x3F => 39,       // NCCT
        _ => 1,
    }
}

/// Optional PGXP high-precision floating-point projected vertex side-channel.
///
/// Tracked cleanly alongside integer `SXY0..2` / `SZ0..3` during `RTPS`/`RTPT`
/// without ever altering guest integer registers or `FLAG` bits.
#[derive(Copy, Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PgxpVertex {
    /// Sub-pixel projected screen X coordinate.
    pub x: f32,
    /// Sub-pixel projected screen Y coordinate.
    pub y: f32,
    /// High-precision view-space Z depth (`TRZ + (RT3 * V) / 4096`).
    pub z: f32,
    /// Perspective projection depth divisor (`w = z` when valid, for homogeneous clip-space UV correction).
    pub w: f32,
    /// True if this slot holds a valid PGXP vertex computed by `RTPS`/`RTPT`.
    pub valid: bool,
}

impl PgxpVertex {
    /// Invalid/unpopulated PGXP vertex slot.
    pub const INVALID: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
        w: 0.0,
        valid: false,
    };
}

impl Default for PgxpVertex {
    fn default() -> Self {
        Self::INVALID
    }
}

impl PartialEq for PgxpVertex {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.valid == other.valid
            && self.x.to_bits() == other.x.to_bits()
            && self.y.to_bits() == other.y.to_bits()
            && self.z.to_bits() == other.z.to_bits()
            && self.w.to_bits() == other.w.to_bits()
    }
}

impl Eq for PgxpVertex {}

/// Clean-room PS1 COP2 Geometry Transformation Engine (GTE) state.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GteState {
    // ---- Data Registers (0..31) ----
    /// Input vectors `V0`, `V1`, `V2` (`[x, y, z]`).
    pub v: [[i16; 3]; 3],
    /// Input color and GPU command code `[R, G, B, CODE]` (data reg 6).
    pub rgbc: [u8; 4],
    /// Average Z / Ordering Table Z (`u16`, data reg 7).
    pub otz: u16,
    /// Interpolation / intermediate scalars `IR0`, `IR1`, `IR2`, `IR3` (data regs 8..11).
    pub ir: [i16; 4],
    /// Screen XY FIFO `[SXY0, SXY1, SXY2]` where each entry is `[SX, SY]` (data regs 12..14).
    pub sxy: [[i16; 2]; 3],
    /// Screen Z FIFO `[SZ0, SZ1, SZ2, SZ3]` (data regs 16..19).
    pub sz: [u16; 4],
    /// Color FIFO `[RGB0, RGB1, RGB2]` (data regs 20..22).
    pub rgb_fifo: [[u8; 4]; 3],
    /// Prohibited/scratch register `RES1` (data reg 23).
    pub res1: u32,
    /// Multiply-accumulate results `MAC0..MAC3` (data regs 24..27).
    pub mac: [i32; 4],
    /// Leading zero/one count input `LZCS` (data reg 30).
    pub lzcs: i32,
    /// Leading zero/one count result `LZCR` (data reg 31).
    pub lzcr: u32,

    // ---- Control Registers (0..31) ----
    /// Rotation matrix `RT` (3×3 signed Q3.12, ctrl regs 0..4).
    pub rt: [[i16; 3]; 3],
    /// Translation vector `[TRX, TRY, TRZ]` (ctrl regs 5..7).
    pub tr: [i32; 3],
    /// Light source matrix `LLM` (3×3 signed Q3.12, ctrl regs 8..12).
    pub llm: [[i16; 3]; 3],
    /// Background color `[RBK, GBK, BBK]` (ctrl regs 13..15).
    pub bk: [i32; 3],
    /// Light color matrix `LCM` (3×3 signed Q3.12, ctrl regs 16..20).
    pub lcm: [[i16; 3]; 3],
    /// Far color `[RFC, GFC, BFC]` (ctrl regs 21..23).
    pub fc: [i32; 3],
    /// Screen offset `[OFX, OFY]` (signed Q15.16, ctrl regs 24..25).
    pub ofx: i32,
    pub ofy: i32,
    /// Projection plane distance `H` (`u16`, sign-extended on `CFC2` read, ctrl reg 26).
    pub h: u16,
    /// Depth cueing coefficient `DQA` (`i16`, ctrl reg 27).
    pub dqa: i16,
    /// Depth cueing offset `DQB` (`i32`, ctrl reg 28).
    pub dqb: i32,
    /// `AVSZ3` scale factor `ZSF3` (`i16`, ctrl reg 29).
    pub zsf3: i16,
    /// `AVSZ4` scale factor `ZSF4` (`i16`, ctrl reg 30).
    pub zsf4: i16,
    /// Calculation overflow/saturation flags `FLAG` (ctrl reg 31).
    pub flag: u32,

    // ---- Optional PGXP Side-Channel ----
    /// Enable high-precision PGXP side-channel tracking in `RTPS`/`RTPT`.
    pub pgxp_enabled: bool,
    /// High-precision PGXP vertex FIFO mirroring `[SXY0, SXY1, SXY2]`.
    pub pgxp_sxy: [PgxpVertex; 3],
}

impl Default for GteState {
    fn default() -> Self {
        Self::new()
    }
}

impl GteState {
    /// Construct deterministic zero-initialized GTE state (with `LZCR = 32` matching `LZCS = 0`).
    pub const fn new() -> Self {
        Self {
            v: [[0; 3]; 3],
            rgbc: [0; 4],
            otz: 0,
            ir: [0; 4],
            sxy: [[0; 2]; 3],
            sz: [0; 4],
            rgb_fifo: [[0; 4]; 3],
            res1: 0,
            mac: [0; 4],
            lzcs: 0,
            lzcr: 32,
            rt: [[0; 3]; 3],
            tr: [0; 3],
            llm: [[0; 3]; 3],
            bk: [0; 3],
            lcm: [[0; 3]; 3],
            fc: [0; 3],
            ofx: 0,
            ofy: 0,
            h: 0,
            dqa: 0,
            dqb: 0,
            zsf3: 0,
            zsf4: 0,
            flag: 0,
            pgxp_enabled: false,
            pgxp_sxy: [PgxpVertex::INVALID; 3],
        }
    }

    /// Reset GTE registers and PGXP FIFO to power-on state (preserving `pgxp_enabled`).
    pub fn reset(&mut self) {
        let pgxp = self.pgxp_enabled;
        *self = Self::new();
        self.pgxp_enabled = pgxp;
    }

    /// Enable or disable the PGXP high-precision side-channel.
    #[inline]
    pub fn set_pgxp_enabled(&mut self, enabled: bool) {
        self.pgxp_enabled = enabled;
        if !enabled {
            self.pgxp_sxy = [PgxpVertex::INVALID; 3];
        }
    }

    /// Inspect PGXP high-precision vertex FIFO `[SXY0, SXY1, SXY2]`.
    #[inline]
    pub const fn pgxp_vertices(&self) -> &[PgxpVertex; 3] {
        &self.pgxp_sxy
    }

    /// Most recently projected PGXP vertex (corresponding to `SXY2` / `SZ3`).
    #[inline]
    pub const fn pgxp_sxy2(&self) -> PgxpVertex {
        self.pgxp_sxy[2]
    }

    /// Compute leading bits matching bit 31 of `val` (`1..=32`).
    #[inline]
    pub const fn compute_lzcr(val: i32) -> u32 {
        let bits = val as u32;
        if val < 0 {
            (!bits).leading_zeros()
        } else {
            bits.leading_zeros()
        }
    }

    /// Pack `[IR1, IR2, IR3]` into 15-bit `ORGB` (`R5 | (G5 << 5) | (B5 << 10)`).
    #[inline]
    pub const fn read_orgb(&self) -> u32 {
        let r = clamp_i32((self.ir[1] >> 7) as i32, 0, 0x1F) as u32;
        let g = clamp_i32((self.ir[2] >> 7) as i32, 0, 0x1F) as u32;
        let b = clamp_i32((self.ir[3] >> 7) as i32, 0, 0x1F) as u32;
        r | (g << 5) | (b << 10)
    }

    /// Read GTE data register `idx` (`0..32`, `MFC2` / `SWC2`).
    pub const fn read_data(&self, idx: u8) -> u32 {
        match idx & 31 {
            0 => pack_i16_pair(self.v[0][0], self.v[0][1]),
            1 => self.v[0][2] as i32 as u32,
            2 => pack_i16_pair(self.v[1][0], self.v[1][1]),
            3 => self.v[1][2] as i32 as u32,
            4 => pack_i16_pair(self.v[2][0], self.v[2][1]),
            5 => self.v[2][2] as i32 as u32,
            6 => u32::from_le_bytes(self.rgbc),
            7 => self.otz as u32,
            8 => self.ir[0] as i32 as u32,
            9 => self.ir[1] as i32 as u32,
            10 => self.ir[2] as i32 as u32,
            11 => self.ir[3] as i32 as u32,
            12 => pack_i16_pair(self.sxy[0][0], self.sxy[0][1]),
            13 => pack_i16_pair(self.sxy[1][0], self.sxy[1][1]),
            14 | 15 => pack_i16_pair(self.sxy[2][0], self.sxy[2][1]), // SXYP reads SXY2
            16 => self.sz[0] as u32,
            17 => self.sz[1] as u32,
            18 => self.sz[2] as u32,
            19 => self.sz[3] as u32,
            20 => u32::from_le_bytes(self.rgb_fifo[0]),
            21 => u32::from_le_bytes(self.rgb_fifo[1]),
            22 => u32::from_le_bytes(self.rgb_fifo[2]),
            23 => self.res1,
            24 => self.mac[0] as u32,
            25 => self.mac[1] as u32,
            26 => self.mac[2] as u32,
            27 => self.mac[3] as u32,
            28 | 29 => self.read_orgb(), // IRGB and ORGB both read packed IR1..3
            30 => self.lzcs as u32,
            31 => self.lzcr,
            _ => 0,
        }
    }

    /// Write GTE data register `idx` (`0..32`, `MTC2` / `LWC2`).
    pub fn write_data(&mut self, idx: u8, val: u32) {
        match idx & 31 {
            0 => {
                self.v[0][0] = val as i16;
                self.v[0][1] = (val >> 16) as i16;
            }
            1 => self.v[0][2] = val as i16,
            2 => {
                self.v[1][0] = val as i16;
                self.v[1][1] = (val >> 16) as i16;
            }
            3 => self.v[1][2] = val as i16,
            4 => {
                self.v[2][0] = val as i16;
                self.v[2][1] = (val >> 16) as i16;
            }
            5 => self.v[2][2] = val as i16,
            6 => self.rgbc = val.to_le_bytes(),
            7 => self.otz = val as u16,
            8 => self.ir[0] = val as i16,
            9 => self.ir[1] = val as i16,
            10 => self.ir[2] = val as i16,
            11 => self.ir[3] = val as i16,
            12 => {
                self.sxy[0] = [val as i16, (val >> 16) as i16];
                self.pgxp_sxy[0] = PgxpVertex::INVALID;
            }
            13 => {
                self.sxy[1] = [val as i16, (val >> 16) as i16];
                self.pgxp_sxy[1] = PgxpVertex::INVALID;
            }
            14 => {
                self.sxy[2] = [val as i16, (val >> 16) as i16];
                self.pgxp_sxy[2] = PgxpVertex::INVALID;
            }
            15 => {
                // SXYP: pushes SXY FIFO
                self.sxy[0] = self.sxy[1];
                self.sxy[1] = self.sxy[2];
                self.sxy[2] = [val as i16, (val >> 16) as i16];
                self.pgxp_sxy[0] = self.pgxp_sxy[1];
                self.pgxp_sxy[1] = self.pgxp_sxy[2];
                self.pgxp_sxy[2] = PgxpVertex::INVALID;
            }
            16 => self.sz[0] = val as u16,
            17 => self.sz[1] = val as u16,
            18 => self.sz[2] = val as u16,
            19 => self.sz[3] = val as u16,
            20 => self.rgb_fifo[0] = val.to_le_bytes(),
            21 => self.rgb_fifo[1] = val.to_le_bytes(),
            22 => self.rgb_fifo[2] = val.to_le_bytes(),
            23 => self.res1 = val,
            24 => self.mac[0] = val as i32,
            25 => self.mac[1] = val as i32,
            26 => self.mac[2] = val as i32,
            27 => self.mac[3] = val as i32,
            28 => {
                // IRGB: unpack 5-bit R, G, B into IR1, IR2, IR3 shifted left by 7
                self.ir[1] = ((val & 0x1F) << 7) as i16;
                self.ir[2] = (((val >> 5) & 0x1F) << 7) as i16;
                self.ir[3] = (((val >> 10) & 0x1F) << 7) as i16;
            }
            29 => {
                // ORGB is read-only.
            }
            30 => {
                self.lzcs = val as i32;
                self.lzcr = Self::compute_lzcr(self.lzcs);
            }
            31 => {
                // LZCR is read-only.
            }
            _ => {}
        }
    }

    /// Read GTE control register `idx` (`0..32`, `CFC2`).
    pub const fn read_control(&self, idx: u8) -> u32 {
        match idx & 31 {
            0 => pack_i16_pair(self.rt[0][0], self.rt[0][1]),
            1 => pack_i16_pair(self.rt[0][2], self.rt[1][0]),
            2 => pack_i16_pair(self.rt[1][1], self.rt[1][2]),
            3 => pack_i16_pair(self.rt[2][0], self.rt[2][1]),
            4 => self.rt[2][2] as i32 as u32,
            5 => self.tr[0] as u32,
            6 => self.tr[1] as u32,
            7 => self.tr[2] as u32,
            8 => pack_i16_pair(self.llm[0][0], self.llm[0][1]),
            9 => pack_i16_pair(self.llm[0][2], self.llm[1][0]),
            10 => pack_i16_pair(self.llm[1][1], self.llm[1][2]),
            11 => pack_i16_pair(self.llm[2][0], self.llm[2][1]),
            12 => self.llm[2][2] as i32 as u32,
            13 => self.bk[0] as u32,
            14 => self.bk[1] as u32,
            15 => self.bk[2] as u32,
            16 => pack_i16_pair(self.lcm[0][0], self.lcm[0][1]),
            17 => pack_i16_pair(self.lcm[0][2], self.lcm[1][0]),
            18 => pack_i16_pair(self.lcm[1][1], self.lcm[1][2]),
            19 => pack_i16_pair(self.lcm[2][0], self.lcm[2][1]),
            20 => self.lcm[2][2] as i32 as u32,
            21 => self.fc[0] as u32,
            22 => self.fc[1] as u32,
            23 => self.fc[2] as u32,
            24 => self.ofx as u32,
            25 => self.ofy as u32,
            // Hardware quirk: H is unsigned u16 internally, but sign-extended on CFC2 read!
            26 => (self.h as i16) as i32 as u32,
            27 => self.dqa as i32 as u32,
            28 => self.dqb as u32,
            29 => self.zsf3 as i32 as u32,
            30 => self.zsf4 as i32 as u32,
            31 => {
                let f = self.flag & gte_flag::WRITE_MASK;
                if (f & gte_flag::ERROR_SUMMARY_MASK) != 0 {
                    f | gte_flag::ERROR
                } else {
                    f
                }
            }
            _ => 0,
        }
    }

    /// Write GTE control register `idx` (`0..32`, `CTC2`).
    pub fn write_control(&mut self, idx: u8, val: u32) {
        match idx & 31 {
            0 => {
                self.rt[0][0] = val as i16;
                self.rt[0][1] = (val >> 16) as i16;
            }
            1 => {
                self.rt[0][2] = val as i16;
                self.rt[1][0] = (val >> 16) as i16;
            }
            2 => {
                self.rt[1][1] = val as i16;
                self.rt[1][2] = (val >> 16) as i16;
            }
            3 => {
                self.rt[2][0] = val as i16;
                self.rt[2][1] = (val >> 16) as i16;
            }
            4 => self.rt[2][2] = val as i16,
            5 => self.tr[0] = val as i32,
            6 => self.tr[1] = val as i32,
            7 => self.tr[2] = val as i32,
            8 => {
                self.llm[0][0] = val as i16;
                self.llm[0][1] = (val >> 16) as i16;
            }
            9 => {
                self.llm[0][2] = val as i16;
                self.llm[1][0] = (val >> 16) as i16;
            }
            10 => {
                self.llm[1][1] = val as i16;
                self.llm[1][2] = (val >> 16) as i16;
            }
            11 => {
                self.llm[2][0] = val as i16;
                self.llm[2][1] = (val >> 16) as i16;
            }
            12 => self.llm[2][2] = val as i16,
            13 => self.bk[0] = val as i32,
            14 => self.bk[1] = val as i32,
            15 => self.bk[2] = val as i32,
            16 => {
                self.lcm[0][0] = val as i16;
                self.lcm[0][1] = (val >> 16) as i16;
            }
            17 => {
                self.lcm[0][2] = val as i16;
                self.lcm[1][0] = (val >> 16) as i16;
            }
            18 => {
                self.lcm[1][1] = val as i16;
                self.lcm[1][2] = (val >> 16) as i16;
            }
            19 => {
                self.lcm[2][0] = val as i16;
                self.lcm[2][1] = (val >> 16) as i16;
            }
            20 => self.lcm[2][2] = val as i16,
            21 => self.fc[0] = val as i32,
            22 => self.fc[1] = val as i32,
            23 => self.fc[2] = val as i32,
            24 => self.ofx = val as i32,
            25 => self.ofy = val as i32,
            26 => self.h = val as u16,
            27 => self.dqa = val as i16,
            28 => self.dqb = val as i32,
            29 => self.zsf3 = val as i16,
            30 => self.zsf4 = val as i16,
            31 => {
                let f = val & gte_flag::WRITE_MASK;
                self.flag = if (f & gte_flag::ERROR_SUMMARY_MASK) != 0 {
                    f | gte_flag::ERROR
                } else {
                    f
                };
            }
            _ => {}
        }
    }

    // ---- Internal Hardware Arithmetic & Saturation Helpers ----

    /// Check 44-bit signed MAC1/2/3 overflow/underflow (`ch` in `1..=3`),
    /// set corresponding `FLAG` bit, and wrap to 44-bit two's complement.
    #[inline(always)]
    fn check_mac44(&mut self, ch: usize, val: i64) -> i64 {
        if val > MAC44_MAX {
            self.flag |= 1u32 << (31 - ch);
        } else if val < MAC44_MIN {
            self.flag |= 1u32 << (28 - ch);
        }
        (val << 20) >> 20
    }

    /// Check 32-bit signed `MAC0` overflow/underflow and set `FLAG` bits 16/15.
    #[inline(always)]
    fn check_mac0(&mut self, val: i64) -> i64 {
        if val > i32::MAX as i64 {
            self.flag |= gte_flag::MAC0_POS;
        } else if val < i32::MIN as i64 {
            self.flag |= gte_flag::MAC0_NEG;
        }
        val
    }

    /// Saturate `IR1..IR3` (`ch` in `1..=3`) into `0..=0x7FFF` (`lm=true`) or
    /// `-0x8000..=+0x7FFF` (`lm=false`), setting `FLAG` bit `25 - ch` on saturation.
    #[inline(always)]
    fn set_ir(&mut self, ch: usize, val: i32, lm: bool) -> i16 {
        let min = if lm { 0 } else { -0x8000 };
        let res = if val < min {
            self.flag |= 1u32 << (25 - ch);
            min
        } else if val > 0x7FFF {
            self.flag |= 1u32 << (25 - ch);
            0x7FFF
        } else {
            val
        };
        self.ir[ch] = res as i16;
        res as i16
    }

    /// Saturate `IR0` into `0..=0x1000`, setting `FLAG` bit 12 on saturation.
    #[inline(always)]
    fn set_ir0(&mut self, val: i32) {
        let res = if val < 0 {
            self.flag |= gte_flag::IR0_SAT;
            0
        } else if val > 0x1000 {
            self.flag |= gte_flag::IR0_SAT;
            0x1000
        } else {
            val
        };
        self.ir[0] = res as i16;
    }

    /// Saturate `SZ3` or `OTZ` into `0..=0xFFFF`, setting `FLAG` bit 18 on saturation.
    #[inline(always)]
    fn clamp_sz_otz(&mut self, val: i64) -> u16 {
        if val < 0 {
            self.flag |= gte_flag::SZ3_OTZ_SAT;
            0
        } else if val > 0xFFFF {
            self.flag |= gte_flag::SZ3_OTZ_SAT;
            0xFFFF
        } else {
            val as u16
        }
    }

    /// Saturate screen coordinate `SX2` (`bit = 14`) or `SY2` (`bit = 13`) into `-0x400..=+0x3FF`.
    #[inline(always)]
    fn clamp_sxy(&mut self, val: i32, flag_bit: u32) -> i16 {
        if val < -0x400 {
            self.flag |= flag_bit;
            -0x400
        } else if val > 0x3FF {
            self.flag |= flag_bit;
            0x3FF
        } else {
            val as i16
        }
    }

    /// Saturate color FIFO channel (`R`/`G`/`B`) into `0..=0xFF`.
    #[inline(always)]
    fn clamp_color(&mut self, val: i32, flag_bit: u32) -> u8 {
        if val < 0 {
            self.flag |= flag_bit;
            0
        } else if val > 0xFF {
            self.flag |= flag_bit;
            0xFF
        } else {
            val as u8
        }
    }

    /// Push `[MAC1 >> 4, MAC2 >> 4, MAC3 >> 4, RGBC.CODE]` into the RGB color FIFO.
    #[inline]
    fn push_rgb_from_mac(&mut self) {
        let r = self.clamp_color(self.mac[1] >> 4, gte_flag::COLOR_R_SAT);
        let g = self.clamp_color(self.mac[2] >> 4, gte_flag::COLOR_G_SAT);
        let b = self.clamp_color(self.mac[3] >> 4, gte_flag::COLOR_B_SAT);
        let c = self.rgbc[3];
        self.rgb_fifo[0] = self.rgb_fifo[1];
        self.rgb_fifo[1] = self.rgb_fifo[2];
        self.rgb_fifo[2] = [r, g, b, c];
    }

    /// Exact PS1 GTE `UNR` (Unsigned Newton-Raphson) 16-bit hardware division:
    /// approximates `min(0x1FFFF, (H * 0x10000) / SZ3)` bit-identically to PSX silicon.
    ///
    /// Returns `(quotient, overflowed)`.
    #[inline]
    pub const fn unr_divide(h: u16, sz3: u16) -> (u32, bool) {
        let h32 = h as u32;
        let z32 = sz3 as u32;
        if h32 >= (z32 << 1) {
            return (0x1_FFFF, true);
        }

        let shift = sz3.leading_zeros();
        let n = (h as u64) << shift;
        let divisor = z32 << shift; // 0x8000..=0xFFFF
        let idx = ((divisor & 0x7FFF) + 0x40) >> 7;
        let u = (UNR_TABLE[idx as usize] as u32) + 0x101;
        let d_step = 0x200_0080u32.wrapping_sub(divisor.wrapping_mul(u)) >> 8;
        let r = ((u as u64) * (d_step as u64) + 0x80) >> 8;
        let res = ((n * r + 0x8000) >> 16) as u32;
        if res > 0x1_FFFF {
            (0x1_FFFF, false)
        } else {
            (res, false)
        }
    }

    /// Compute one row of `t * 4096 + m[0]*v[0] + m[1]*v[1] + m[2]*v[2]` with
    /// exact per-addition 44-bit MAC overflow checks.
    #[inline(always)]
    fn mat_row_dot(&mut self, ch: usize, trans: i32, row: [i16; 3], vec: [i16; 3]) -> i64 {
        let p = mul3_i16_to_i32(row, vec);
        let mut s = self.check_mac44(ch, i64::from(trans) << 12);
        s = self.check_mac44(ch, s + i64::from(p[0]));
        s = self.check_mac44(ch, s + i64::from(p[1]));
        s = self.check_mac44(ch, s + i64::from(p[2]));
        s
    }

    /// Compute one row of `m[0]*v[0] + m[1]*v[1] + m[2]*v[2]` with per-addition 44-bit checks.
    #[inline(always)]
    fn mat_row_dot_no_trans(&mut self, ch: usize, row: [i16; 3], vec: [i16; 3]) -> i64 {
        let p = mul3_i16_to_i32(row, vec);
        let mut s = self.check_mac44(ch, i64::from(p[0]));
        s = self.check_mac44(ch, s + i64::from(p[1]));
        s = self.check_mac44(ch, s + i64::from(p[2]));
        s
    }

    // ---- Command Implementations ----

    /// Execute one vertex of `RTPS` / `RTPT`.
    fn rtp_vertex(&mut self, v: [i16; 3], shift: u32, lm: bool, do_depth_cue: bool) {
        let rt0 = self.rt[0];
        let rt1 = self.rt[1];
        let rt2 = self.rt[2];
        let [tx, ty, tz] = self.tr;

        let s1 = self.mat_row_dot(1, tx, rt0, v);
        self.mac[1] = (s1 >> shift) as i32;
        self.set_ir(1, self.mac[1], lm);

        let s2 = self.mat_row_dot(2, ty, rt1, v);
        self.mac[2] = (s2 >> shift) as i32;
        self.set_ir(2, self.mac[2], lm);

        let s3 = self.mat_row_dot(3, tz, rt2, v);
        self.mac[3] = (s3 >> shift) as i32;

        // Hardware quirk: SZ3 always clamps (s3 >> 12) regardless of `sf`, and
        // IR3 overflow flag (bit 22) is checked against (s3 >> 12) with lm=false,
        // whereas IR3's stored value clamps MAC3 with the command's `lm`.
        let z_unshifted = s3 >> 12;
        let sz3 = self.clamp_sz_otz(z_unshifted);
        self.sz[0] = self.sz[1];
        self.sz[1] = self.sz[2];
        self.sz[2] = self.sz[3];
        self.sz[3] = sz3;

        if !(-0x8000..=0x7FFF).contains(&z_unshifted) {
            self.flag |= gte_flag::IR3_SAT;
        }
        let ir3_min = if lm { 0 } else { -0x8000 };
        self.ir[3] = clamp_i32(self.mac[3], ir3_min, 0x7FFF) as i16;

        let (q, div_ovf) = Self::unr_divide(self.h, sz3);
        if div_ovf {
            self.flag |= gte_flag::DIV_OVF;
        }

        let sx_mac = self.check_mac0((q as i64) * i64::from(self.ir[1]) + i64::from(self.ofx));
        self.mac[0] = sx_mac as i32;
        let sx = self.clamp_sxy((sx_mac >> 16) as i32, gte_flag::SX2_SAT);

        let sy_mac = self.check_mac0((q as i64) * i64::from(self.ir[2]) + i64::from(self.ofy));
        self.mac[0] = sy_mac as i32;
        let sy = self.clamp_sxy((sy_mac >> 16) as i32, gte_flag::SY2_SAT);

        self.sxy[0] = self.sxy[1];
        self.sxy[1] = self.sxy[2];
        self.sxy[2] = [sx, sy];

        // Optional PGXP high-precision side-channel (zero effect on guest registers/FLAG).
        if self.pgxp_enabled {
            let vx = f64::from(v[0]);
            let vy = f64::from(v[1]);
            let vz = f64::from(v[2]);
            let fx = f64::from(tx)
                + (f64::from(rt0[0]) * vx + f64::from(rt0[1]) * vy + f64::from(rt0[2]) * vz)
                    / 4096.0;
            let fy = f64::from(ty)
                + (f64::from(rt1[0]) * vx + f64::from(rt1[1]) * vy + f64::from(rt1[2]) * vz)
                    / 4096.0;
            let fz = f64::from(tz)
                + (f64::from(rt2[0]) * vx + f64::from(rt2[1]) * vy + f64::from(rt2[2]) * vz)
                    / 4096.0;

            let vert = if !div_ovf && fz > 0.0 {
                let scale = f64::from(self.h) / fz;
                let px = f64::from(self.ofx) / 65536.0 + fx * scale;
                let py = f64::from(self.ofy) / 65536.0 + fy * scale;
                PgxpVertex {
                    x: px as f32,
                    y: py as f32,
                    z: fz as f32,
                    w: fz as f32,
                    valid: true,
                }
            } else {
                PgxpVertex::INVALID
            };
            self.pgxp_sxy[0] = self.pgxp_sxy[1];
            self.pgxp_sxy[1] = self.pgxp_sxy[2];
            self.pgxp_sxy[2] = vert;
        }

        if do_depth_cue {
            let dq_mac = self.check_mac0((q as i64) * i64::from(self.dqa) + i64::from(self.dqb));
            self.mac[0] = dq_mac as i32;
            self.set_ir0((dq_mac >> 12) as i32);
        }
    }

    /// Lighting step L1: `MAC = (LLM * v) >> shift`, `IR = sat(MAC, lm)`.
    fn light_llm(&mut self, v: [i16; 3], shift: u32, lm: bool) {
        let m = self.llm;
        for (r, &row) in m.iter().enumerate() {
            let s = self.mat_row_dot_no_trans(r + 1, row, v);
            self.mac[r + 1] = (s >> shift) as i32;
            self.set_ir(r + 1, self.mac[r + 1], lm);
        }
    }

    /// Lighting step L2: `MAC = (BK * 4096 + LCM * IR) >> shift`, `IR = sat(MAC, lm)`.
    fn light_lcm_bk(&mut self, shift: u32, lm: bool) {
        let ir_in = [self.ir[1], self.ir[2], self.ir[3]];
        let m = self.lcm;
        let bk = self.bk;
        for r in 0..3 {
            let s = self.mat_row_dot(r + 1, bk[r], m[r], ir_in);
            self.mac[r + 1] = (s >> shift) as i32;
            self.set_ir(r + 1, self.mac[r + 1], lm);
        }
    }

    /// Color modulation step C1 (without depth cue): `MAC = ((RGBC << 4) * IR) >> shift`.
    fn modulate_rgbc(&mut self, shift: u32, lm: bool) {
        for r in 0..3 {
            let prod = (i64::from(self.rgbc[r]) << 4) * i64::from(self.ir[r + 1]);
            let s = self.check_mac44(r + 1, prod);
            self.mac[r + 1] = (s >> shift) as i32;
            self.set_ir(r + 1, self.mac[r + 1], lm);
        }
    }

    /// Color modulation step C2 (with depth cue to `FC` via `IR0`).
    fn modulate_rgbc_depth_cue(&mut self, shift: u32, lm: bool) {
        let mut base = [0i64; 3];
        for (r, slot) in base.iter_mut().enumerate() {
            *slot = (i64::from(self.rgbc[r]) << 4) * i64::from(self.ir[r + 1]);
        }
        for (r, &bval) in base.iter().enumerate() {
            let diff = self.check_mac44(r + 1, (i64::from(self.fc[r]) << 12) - bval);
            self.mac[r + 1] = (diff >> shift) as i32;
            self.set_ir(r + 1, self.mac[r + 1], false);
        }
        for (r, &bval) in base.iter().enumerate() {
            let interp = self.check_mac44(
                r + 1,
                bval + i64::from(self.ir[r + 1]) * i64::from(self.ir[0]),
            );
            self.mac[r + 1] = (interp >> shift) as i32;
            self.set_ir(r + 1, self.mac[r + 1], lm);
        }
    }

    /// Depth cueing helper used by `DPCS` (`RGBC`) and `DPCT` (`RGB0`).
    fn depth_cue_color(&mut self, color: [u8; 3], shift: u32, lm: bool) {
        let mut c16 = [0i64; 3];
        for (r, slot) in c16.iter_mut().enumerate() {
            *slot = i64::from(color[r]) << 16;
        }
        for (r, &cv) in c16.iter().enumerate() {
            let diff = self.check_mac44(r + 1, (i64::from(self.fc[r]) << 12) - cv);
            self.mac[r + 1] = (diff >> shift) as i32;
            self.set_ir(r + 1, self.mac[r + 1], false);
        }
        for (r, &cv) in c16.iter().enumerate() {
            let interp = self.check_mac44(
                r + 1,
                cv + i64::from(self.ir[r + 1]) * i64::from(self.ir[0]),
            );
            self.mac[r + 1] = (interp >> shift) as i32;
            self.set_ir(r + 1, self.mac[r + 1], lm);
        }
        self.push_rgb_from_mac();
    }

    /// Execute `MVMVA` (`0x12`), including both hardware edge cases (`mx == 3` and `cv == 2`).
    fn cmd_mvmva(&mut self, cmd: u32, shift: u32, lm: bool) {
        let mx = ((cmd >> 17) & 3) as u8;
        let mv = ((cmd >> 15) & 3) as u8;
        let cv = ((cmd >> 13) & 3) as u8;

        let m: [[i16; 3]; 3] = match mx {
            0 => self.rt,
            1 => self.llm,
            2 => self.lcm,
            _ => {
                // Documented PS1 GTE garbage/reserved matrix for mx == 3.
                let r4 = (i16::from(self.rgbc[0])) << 4;
                [
                    [-r4, r4, self.ir[0]],
                    [self.rt[0][2], self.rt[0][2], self.rt[0][2]],
                    [self.rt[1][1], self.rt[1][1], self.rt[1][1]],
                ]
            }
        };

        let v: [i16; 3] = match mv {
            0 => self.v[0],
            1 => self.v[1],
            2 => self.v[2],
            _ => [self.ir[1], self.ir[2], self.ir[3]],
        };

        let t: [i32; 3] = match cv {
            0 => self.tr,
            1 => self.bk,
            2 => self.fc,
            _ => [0, 0, 0],
        };

        if cv == 2 {
            // Documented PS1 GTE hardware quirk for cv == 2 (FC):
            // Term 1 (fc*4096 + m[r][0]*v[0]) checks MAC44 & IR (lm=false) flags only,
            // then is discarded; final MAC/IR uses only m[r][1]*v[1] + m[r][2]*v[2].
            for r in 0..3 {
                let p = mul3_i16_to_i32(m[r], v);
                let t1 = self.check_mac44(r + 1, i64::from(t[r]) << 12);
                let t1 = self.check_mac44(r + 1, t1 + i64::from(p[0]));
                let t1_shifted = (t1 >> shift) as i32;
                if !(-0x8000..=0x7FFF).contains(&t1_shifted) {
                    self.flag |= 1u32 << (24 - r);
                }

                let t2 = self.check_mac44(r + 1, i64::from(p[1]));
                let t2 = self.check_mac44(r + 1, t2 + i64::from(p[2]));
                self.mac[r + 1] = (t2 >> shift) as i32;
                self.set_ir(r + 1, self.mac[r + 1], lm);
            }
        } else {
            for r in 0..3 {
                let s = self.mat_row_dot(r + 1, t[r], m[r], v);
                self.mac[r + 1] = (s >> shift) as i32;
                self.set_ir(r + 1, self.mac[r + 1], lm);
            }
        }
    }

    /// Execute one 25-bit GTE command word (`raw & 0x01FF_FFFF`) and return its
    /// documented hardware cycle duration.
    pub fn execute(&mut self, cmd: u32) -> u32 {
        let funct = (cmd & 0x3F) as u8;
        let shift = if (cmd & (1 << 19)) != 0 { 12 } else { 0 };
        let lm = (cmd & (1 << 10)) != 0;

        self.flag = 0;

        match funct {
            // RTPS: Perspective Transformation (single, V0)
            0x01 => {
                let v0 = self.v[0];
                self.rtp_vertex(v0, shift, lm, true);
            }

            // NCLIP: Normal Clipping
            0x06 => {
                let sx0 = i64::from(self.sxy[0][0]);
                let sy0 = i64::from(self.sxy[0][1]);
                let sx1 = i64::from(self.sxy[1][0]);
                let sy1 = i64::from(self.sxy[1][1]);
                let sx2 = i64::from(self.sxy[2][0]);
                let sy2 = i64::from(self.sxy[2][1]);
                let val = sx0 * sy1 + sx1 * sy2 + sx2 * sy0 - sx0 * sy2 - sx1 * sy0 - sx2 * sy1;
                self.mac[0] = self.check_mac0(val) as i32;
            }

            // OP: Outer Product of RT diagonal and IR1..3
            0x0C => {
                let d1 = i64::from(self.rt[0][0]);
                let d2 = i64::from(self.rt[1][1]);
                let d3 = i64::from(self.rt[2][2]);
                let ir1 = i64::from(self.ir[1]);
                let ir2 = i64::from(self.ir[2]);
                let ir3 = i64::from(self.ir[3]);

                let m1 = self.check_mac44(1, d2 * ir3 - d3 * ir2);
                let m2 = self.check_mac44(2, d3 * ir1 - d1 * ir3);
                let m3 = self.check_mac44(3, d1 * ir2 - d2 * ir1);
                self.mac[1] = (m1 >> shift) as i32;
                self.mac[2] = (m2 >> shift) as i32;
                self.mac[3] = (m3 >> shift) as i32;
                self.set_ir(1, self.mac[1], lm);
                self.set_ir(2, self.mac[2], lm);
                self.set_ir(3, self.mac[3], lm);
            }

            // DPCS: Depth Cueing (single, from RGBC)
            0x10 => {
                let c = [self.rgbc[0], self.rgbc[1], self.rgbc[2]];
                self.depth_cue_color(c, shift, lm);
            }

            // INTPL: Interpolation of vector IR1..3 and far color FC
            0x11 => {
                let ir12 = [
                    i64::from(self.ir[1]) << 12,
                    i64::from(self.ir[2]) << 12,
                    i64::from(self.ir[3]) << 12,
                ];
                for (r, &iv) in ir12.iter().enumerate() {
                    let diff = self.check_mac44(r + 1, (i64::from(self.fc[r]) << 12) - iv);
                    self.mac[r + 1] = (diff >> shift) as i32;
                    self.set_ir(r + 1, self.mac[r + 1], false);
                }
                for (r, &iv) in ir12.iter().enumerate() {
                    let interp = self.check_mac44(
                        r + 1,
                        iv + i64::from(self.ir[r + 1]) * i64::from(self.ir[0]),
                    );
                    self.mac[r + 1] = (interp >> shift) as i32;
                    self.set_ir(r + 1, self.mac[r + 1], lm);
                }
                self.push_rgb_from_mac();
            }

            // MVMVA: Multiply Vector by Matrix and Add Vector
            0x12 => {
                self.cmd_mvmva(cmd, shift, lm);
            }

            // NCDS: Normal Color Depth Cue (single, V0)
            0x13 => {
                let v0 = self.v[0];
                self.light_llm(v0, shift, lm);
                self.light_lcm_bk(shift, lm);
                self.modulate_rgbc_depth_cue(shift, lm);
                self.push_rgb_from_mac();
            }

            // CDP: Color Depth Queue
            0x14 => {
                self.light_lcm_bk(shift, lm);
                self.modulate_rgbc_depth_cue(shift, lm);
                self.push_rgb_from_mac();
            }

            // NCDT: Normal Color Depth Cue (triple, V0..V2)
            0x16 => {
                let verts = self.v;
                for v in verts {
                    self.light_llm(v, shift, lm);
                    self.light_lcm_bk(shift, lm);
                    self.modulate_rgbc_depth_cue(shift, lm);
                    self.push_rgb_from_mac();
                }
            }

            // DCPL: Depth Cue Color Light (0x1A is undocumented hardware mirror of 0x29)
            0x1A | 0x29 => {
                self.modulate_rgbc_depth_cue(shift, lm);
                self.push_rgb_from_mac();
            }

            // NCCS: Normal Color Color (single, V0)
            0x1B => {
                let v0 = self.v[0];
                self.light_llm(v0, shift, lm);
                self.light_lcm_bk(shift, lm);
                self.modulate_rgbc(shift, lm);
                self.push_rgb_from_mac();
            }

            // CC: Color Color
            0x1C => {
                self.light_lcm_bk(shift, lm);
                self.modulate_rgbc(shift, lm);
                self.push_rgb_from_mac();
            }

            // NCS: Normal Color (single, V0)
            0x1E => {
                let v0 = self.v[0];
                self.light_llm(v0, shift, lm);
                self.light_lcm_bk(shift, lm);
                self.push_rgb_from_mac();
            }

            // NCT: Normal Color (triple, V0..V2)
            0x20 => {
                let verts = self.v;
                for v in verts {
                    self.light_llm(v, shift, lm);
                    self.light_lcm_bk(shift, lm);
                    self.push_rgb_from_mac();
                }
            }

            // SQR: Square of vector IR1..3
            0x28 => {
                let ir_in = [self.ir[1], self.ir[2], self.ir[3]];
                let sq = mul3_i16_to_i32(ir_in, ir_in);
                for (r, &sval) in sq.iter().enumerate() {
                    let s = self.check_mac44(r + 1, i64::from(sval));
                    self.mac[r + 1] = (s >> shift) as i32;
                    self.set_ir(r + 1, self.mac[r + 1], lm);
                }
            }

            // DPCT: Depth Cueing (triple, consuming RGB0 each iteration)
            0x2A => {
                for _ in 0..3 {
                    let c = [
                        self.rgb_fifo[0][0],
                        self.rgb_fifo[0][1],
                        self.rgb_fifo[0][2],
                    ];
                    self.depth_cue_color(c, shift, lm);
                }
            }

            // AVSZ3: Average of 3 Z values (SZ1 + SZ2 + SZ3) * ZSF3
            0x2D => {
                let sum = i64::from(self.zsf3)
                    * (i64::from(self.sz[1]) + i64::from(self.sz[2]) + i64::from(self.sz[3]));
                self.mac[0] = self.check_mac0(sum) as i32;
                self.otz = self.clamp_sz_otz(sum >> 12);
            }

            // AVSZ4: Average of 4 Z values (SZ0 + SZ1 + SZ2 + SZ3) * ZSF4
            0x2E => {
                let sum = i64::from(self.zsf4)
                    * (i64::from(self.sz[0])
                        + i64::from(self.sz[1])
                        + i64::from(self.sz[2])
                        + i64::from(self.sz[3]));
                self.mac[0] = self.check_mac0(sum) as i32;
                self.otz = self.clamp_sz_otz(sum >> 12);
            }

            // RTPT: Perspective Transformation (triple, V0..V2; depth cue on V2 only)
            0x30 => {
                let verts = self.v;
                self.rtp_vertex(verts[0], shift, lm, false);
                self.rtp_vertex(verts[1], shift, lm, false);
                self.rtp_vertex(verts[2], shift, lm, true);
            }

            // GPF: General Purpose Interpolation
            0x3D => {
                let ir_in = [self.ir[1], self.ir[2], self.ir[3]];
                let ir0 = [self.ir[0]; 3];
                let prod = mul3_i16_to_i32(ir_in, ir0);
                for (r, &pv) in prod.iter().enumerate() {
                    let s = self.check_mac44(r + 1, i64::from(pv));
                    self.mac[r + 1] = (s >> shift) as i32;
                    self.set_ir(r + 1, self.mac[r + 1], lm);
                }
                self.push_rgb_from_mac();
            }

            // GPL: General Purpose Interpolation with base (MAC1..3 << shift)
            0x3E => {
                let ir_in = [self.ir[1], self.ir[2], self.ir[3]];
                let ir0 = [self.ir[0]; 3];
                let prod = mul3_i16_to_i32(ir_in, ir0);
                for (r, &pv) in prod.iter().enumerate() {
                    let base = i64::from(self.mac[r + 1]) << shift;
                    let s = self.check_mac44(r + 1, base + i64::from(pv));
                    self.mac[r + 1] = (s >> shift) as i32;
                    self.set_ir(r + 1, self.mac[r + 1], lm);
                }
                self.push_rgb_from_mac();
            }

            // NCCT: Normal Color Color (triple, V0..V2)
            0x3F => {
                let verts = self.v;
                for v in verts {
                    self.light_llm(v, shift, lm);
                    self.light_lcm_bk(shift, lm);
                    self.modulate_rgbc(shift, lm);
                    self.push_rgb_from_mac();
                }
            }

            _ => {}
        }

        // Update FLAG bit 31 checksum.
        if (self.flag & gte_flag::ERROR_SUMMARY_MASK) != 0 {
            self.flag |= gte_flag::ERROR;
        }

        gte_command_cycles(funct)
    }
}

#[inline(always)]
const fn pack_i16_pair(lo: i16, hi: i16) -> u32 {
    (lo as u16 as u32) | ((hi as u16 as u32) << 16)
}

#[inline(always)]
const fn clamp_i32(val: i32, min: i32, max: i32) -> i32 {
    if val < min {
        min
    } else if val > max {
        max
    } else {
        val
    }
}
