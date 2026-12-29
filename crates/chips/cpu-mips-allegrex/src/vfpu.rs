// SPDX-License-Identifier: MIT
//! PSP Allegrex COP2 Vector Floating-Point Unit (VFPU).
//!
//! Models the full 128-register VFPU organized as 8 matrices (`M0..M7`) of 4×4
//! single-precision IEEE 754 floats (`[[[u32; 4]; 4]; 8]` stored as raw `u32`
//! bit patterns for bit-exact register transfers and `serde` SaveStates):
//! - Complete 7-bit register addressing for `.s`/`.p`/`.t`/`.q` column/row slices
//!   and `M`/`E` (normal/transposed) 2×2, 3×3, 4×4 matrices.
//! - Source/destination prefix registers (`PFXS`, `PFXT`, `PFXD`) supporting
//!   swizzle, abs, negate, constant override, saturation, and write-masking with
//!   automatic post-instruction prefix clearing.
//! - Condition code register (`VFPU_CC`), `vcmp`, `vcmovt`/`vcmovf`, `bvf`/`bvt`,
//!   control registers (`VCR`), and deterministic PRNG (`vrnds`/`vrndi`/`vrndf1`/`vrndf2`).
//! - Safe `wasm32` `simd128` (`core::arch::wasm32` `f32x4`) acceleration for
//!   4-wide `.q` vector ops, `vdot`, `vtfm4`, and `vmmul`, with bit-exact scalar
//!   fallbacks on non-`wasm32` targets.

use crate::math::{
    asin_quadrant_f32, cos_quadrant_f32, cvt_f32_to_i32, exp2_f32, f16_to_f32, f32_to_f16,
    ldexp_f32, log2_f32, sin_quadrant_f32, sqrt_f32, RoundMode,
};

/// VFPU Control Register indices (`MFVC`/`MTVC` `imm & 0x7F`, i.e., `128..143`).
pub mod vcr {
    /// Source S prefix (`128`).
    pub const PFXS: usize = 0;
    /// Source T prefix (`129`).
    pub const PFXT: usize = 1;
    /// Destination D prefix (`130`).
    pub const PFXD: usize = 2;
    /// Condition codes (`131`): bits 0..3 = lanes x/y/z/w, bit 4 = any, bit 5 = all.
    pub const CC: usize = 3;
    /// Internal info register (`132`).
    pub const INF4: usize = 4;
    /// VFPU revision (`135`).
    pub const REV: usize = 7;
    /// PRNG state words `RCX0..RCX7` (`136..=143`).
    pub const RCX0: usize = 8;
}

/// Default identity source prefix (`swz = [0,1,2,3]`, no abs/const/neg).
pub const DEFAULT_PFX_SRC: u32 = 0x0000_00E4;

/// VFPU `vcst` constant lookup table (`0..=19`).
const VFPU_CONSTANTS: [f32; 20] = [
    0.0,
    f32::MAX,                          // 1: Huge / f32::MAX
    core::f32::consts::SQRT_2,         // 2: sqrt(2)
    core::f32::consts::FRAC_1_SQRT_2,  // 3: sqrt(0.5)
    core::f32::consts::FRAC_2_SQRT_PI, // 4: 2 / sqrt(pi)
    core::f32::consts::FRAC_2_PI,      // 5: 2 / pi
    core::f32::consts::FRAC_1_PI,      // 6: 1 / pi
    core::f32::consts::FRAC_PI_4,      // 7: pi / 4
    core::f32::consts::FRAC_PI_2,      // 8: pi / 2
    core::f32::consts::PI,             // 9: pi
    core::f32::consts::E,              // 10: e
    core::f32::consts::LOG2_E,         // 11: log2(e)
    core::f32::consts::LOG10_E,        // 12: log10(e)
    core::f32::consts::LN_2,           // 13: ln(2)
    core::f32::consts::LN_10,          // 14: ln(10)
    core::f32::consts::TAU,            // 15: 2 * pi
    core::f32::consts::FRAC_PI_6,      // 16: pi / 6
    core::f32::consts::LOG10_2,        // 17: log10(2)
    core::f32::consts::LOG2_10,        // 18: log2(10)
    0.866_025_4,                       // 19: sqrt(3) / 2
];

/// Source prefix constant override table (`abs << 2 | swizzle`).
const PFX_CONSTANTS: [f32; 8] = [0.0, 1.0, 2.0, 0.5, 3.0, 1.0 / 3.0, 0.25, 1.0 / 6.0];

/// Pure guest-only COP2 VFPU architectural state.
///
/// Layout: `regs[matrix][col][row]` (`8 × 4 × 4 = 128` 32-bit float registers).
/// Column vectors `C<m><c>0` are contiguous `[u32; 4]` arrays in memory.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct VfpuState {
    /// 8 matrices × 4 columns × 4 rows stored as raw IEEE 754 `u32` bits.
    pub regs: [[[u32; 4]; 4]; 8],
    /// 16 VFPU control registers (`vcr[0..16]` corresponding to indices `128..143`).
    pub vcr: [u32; 16],
    /// Whether `PFXS` is currently armed for the next VFPU instruction.
    pub pfxs_enabled: bool,
    /// Whether `PFXT` is currently armed for the next VFPU instruction.
    pub pfxt_enabled: bool,
    /// Whether `PFXD` is currently armed for the next VFPU instruction.
    pub pfxd_enabled: bool,
}

impl Default for VfpuState {
    fn default() -> Self {
        Self::new()
    }
}

impl VfpuState {
    /// Construct deterministic reset VFPU state.
    pub const fn new() -> Self {
        let mut vcr_arr = [0u32; 16];
        vcr_arr[vcr::PFXS] = DEFAULT_PFX_SRC;
        vcr_arr[vcr::PFXT] = DEFAULT_PFX_SRC;
        vcr_arr[vcr::PFXD] = 0;
        vcr_arr[vcr::CC] = 0;
        vcr_arr[vcr::REV] = 0x0000_0001;
        // Non-zero deterministic PRNG seed matching Allegrex RCX0 initial state.
        vcr_arr[vcr::RCX0] = 0x3F80_0001;
        Self {
            regs: [[[0; 4]; 4]; 8],
            vcr: vcr_arr,
            pfxs_enabled: false,
            pfxt_enabled: false,
            pfxd_enabled: false,
        }
    }

    /// Reset VFPU registers, control registers, and prefixes.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Read a VFPU control register (`idx` is `0..16` or `128..143`).
    #[inline]
    pub const fn read_vcr(&self, idx: u8) -> u32 {
        let i = (idx & 0x7F) as usize;
        if i < 16 {
            self.vcr[i]
        } else {
            0
        }
    }

    /// Write a VFPU control register (`idx` is `0..16` or `128..143`).
    #[inline]
    pub fn write_vcr(&mut self, idx: u8, val: u32) {
        let i = (idx & 0x7F) as usize;
        if i < 16 {
            match i {
                vcr::PFXS => {
                    self.vcr[vcr::PFXS] = val & 0x000F_FFFF;
                    self.pfxs_enabled = true;
                }
                vcr::PFXT => {
                    self.vcr[vcr::PFXT] = val & 0x000F_FFFF;
                    self.pfxt_enabled = true;
                }
                vcr::PFXD => {
                    self.vcr[vcr::PFXD] = val & 0x0000_0FFF;
                    self.pfxd_enabled = true;
                }
                vcr::CC => {
                    self.vcr[vcr::CC] = val & 0x3F;
                }
                vcr::REV => {}
                _ => {
                    self.vcr[i] = val;
                }
            }
        }
    }

    /// Condition code register (`VFPU_CC`, bits `0..=5`: `x, y, z, w, any, all`).
    #[inline(always)]
    pub const fn cc(&self) -> u32 {
        self.vcr[vcr::CC]
    }

    /// Test condition code bit `imm3` (`0..=5`, returns `false` for `>= 6`).
    #[inline(always)]
    pub const fn cc_bit(&self, imm3: u8) -> bool {
        if imm3 < 6 {
            ((self.vcr[vcr::CC] >> imm3) & 1) != 0
        } else {
            false
        }
    }

    /// Clear all active prefix registers after a VFPU instruction executes.
    #[inline(always)]
    pub fn clear_prefixes(&mut self) {
        self.pfxs_enabled = false;
        self.pfxt_enabled = false;
        self.pfxd_enabled = false;
        self.vcr[vcr::PFXS] = DEFAULT_PFX_SRC;
        self.vcr[vcr::PFXT] = DEFAULT_PFX_SRC;
        self.vcr[vcr::PFXD] = 0;
    }

    // ---- VFPU 7-bit Register Addressing ----

    /// Read a single scalar VFPU register (`S<mtx><col><row>`, raw `u32` bits).
    #[inline(always)]
    pub const fn read_s_bits(&self, reg: u8) -> u32 {
        let mtx = ((reg >> 2) & 7) as usize;
        let col = (reg & 3) as usize;
        let row = ((reg >> 5) & 3) as usize;
        self.regs[mtx][col][row]
    }

    /// Write a single scalar VFPU register (`S<mtx><col><row>`, raw `u32` bits).
    #[inline(always)]
    pub fn write_s_bits(&mut self, reg: u8, val: u32) {
        let mtx = ((reg >> 2) & 7) as usize;
        let col = (reg & 3) as usize;
        let row = ((reg >> 5) & 3) as usize;
        self.regs[mtx][col][row] = val;
    }

    /// Read a VFPU vector of `size` (`1..=4`) raw `u32` elements.
    ///
    /// For `.s` (1), reads the single scalar at `(mtx, col, row)`.
    /// For `.p` (2), `.t` (3), `.q` (4), reads the column (`bit 5 == 0`) or row
    /// (`bit 5 == 1`) slice starting at the encoded offset.
    #[inline]
    pub fn read_vec_bits(&self, reg: u8, size: usize) -> [u32; 4] {
        let mut out = [0u32; 4];
        if size == 1 {
            out[0] = self.read_s_bits(reg);
            return out;
        }
        let mtx = ((reg >> 2) & 7) as usize;
        let idx = (reg & 3) as usize;
        let transpose = (reg & 0x20) != 0;
        let offset = match size {
            2 => ((reg >> 5) & 2) as usize,
            3 => ((reg >> 6) & 1) as usize,
            _ => ((reg >> 5) & 2) as usize,
        };
        if !transpose {
            if size == 4 && offset == 0 {
                return self.regs[mtx][idx];
            }
            for (i, slot) in out.iter_mut().enumerate() {
                *slot = self.regs[mtx][idx][(offset + i) & 3];
            }
        } else {
            for (i, slot) in out.iter_mut().enumerate() {
                *slot = self.regs[mtx][(offset + i) & 3][idx];
            }
        }
        out
    }

    /// Write a VFPU vector of `size` (`1..=4`) raw `u32` elements (respecting an
    /// optional lane write mask where `mask[i] == true` skips writing lane `i`).
    #[inline]
    pub fn write_vec_bits(&mut self, reg: u8, size: usize, vals: [u32; 4], mask: [bool; 4]) {
        if size == 1 {
            if !mask[0] {
                self.write_s_bits(reg, vals[0]);
            }
            return;
        }
        let mtx = ((reg >> 2) & 7) as usize;
        let idx = (reg & 3) as usize;
        let transpose = (reg & 0x20) != 0;
        let offset = match size {
            2 => ((reg >> 5) & 2) as usize,
            3 => ((reg >> 6) & 1) as usize,
            _ => ((reg >> 5) & 2) as usize,
        };
        if !transpose {
            if size == 4 && offset == 0 && !mask[0] && !mask[1] && !mask[2] && !mask[3] {
                self.regs[mtx][idx] = vals;
                return;
            }
            for i in 0..size {
                if !mask[i] {
                    self.regs[mtx][idx][(offset + i) & 3] = vals[i];
                }
            }
        } else {
            for i in 0..size {
                if !mask[i] {
                    self.regs[mtx][(offset + i) & 3][idx] = vals[i];
                }
            }
        }
    }

    /// Read a VFPU `size × size` matrix (`size` in `2..=4`) into column-major
    /// `cols[col][row]` format (`M<m><c><r>` when `bit 5 == 0`, transposed
    /// `E<m><r><c>` when `bit 5 == 1`).
    #[inline]
    pub fn read_matrix_f32(&self, reg: u8, size: usize) -> [[f32; 4]; 4] {
        let mtx = ((reg >> 2) & 7) as usize;
        let idx = (reg & 3) as usize;
        let transpose = (reg & 0x20) != 0;
        let offset = match size {
            2 => ((reg >> 5) & 2) as usize,
            3 => ((reg >> 6) & 1) as usize,
            _ => ((reg >> 5) & 2) as usize,
        };
        let mut cols = [[0.0f32; 4]; 4];
        if !transpose {
            for (c, col) in cols.iter_mut().enumerate().take(size) {
                let pc = (idx + c) & 3;
                for (r, cell) in col.iter_mut().enumerate().take(size) {
                    let pr = (offset + r) & 3;
                    *cell = f32::from_bits(self.regs[mtx][pc][pr]);
                }
            }
        } else {
            // Transposed matrix `E`: column `c` of `E` is row `idx + c` of `M`.
            for (c, col) in cols.iter_mut().enumerate().take(size) {
                let pr = (idx + c) & 3;
                for (r, cell) in col.iter_mut().enumerate().take(size) {
                    let pc = (offset + r) & 3;
                    *cell = f32::from_bits(self.regs[mtx][pc][pr]);
                }
            }
        }
        cols
    }

    /// Write a `size × size` column-major matrix `cols[col][row]` to VFPU matrix `reg`.
    #[inline]
    pub fn write_matrix_f32(&mut self, reg: u8, size: usize, cols: [[f32; 4]; 4]) {
        let mtx = ((reg >> 2) & 7) as usize;
        let idx = (reg & 3) as usize;
        let transpose = (reg & 0x20) != 0;
        let offset = match size {
            2 => ((reg >> 5) & 2) as usize,
            3 => ((reg >> 6) & 1) as usize,
            _ => ((reg >> 5) & 2) as usize,
        };
        if !transpose {
            for (c, col) in cols.iter().enumerate().take(size) {
                let pc = (idx + c) & 3;
                for (r, &val) in col.iter().enumerate().take(size) {
                    let pr = (offset + r) & 3;
                    self.regs[mtx][pc][pr] = val.to_bits();
                }
            }
        } else {
            for (c, col) in cols.iter().enumerate().take(size) {
                let pr = (idx + c) & 3;
                for (r, &val) in col.iter().enumerate().take(size) {
                    let pc = (offset + r) & 3;
                    self.regs[mtx][pc][pr] = val.to_bits();
                }
            }
        }
    }

    // ---- Prefix Application ----

    /// Apply source prefix `pfx` (`PFXS` or `PFXT`) to a 4-lane raw `u32` vector.
    #[inline]
    fn apply_src_prefix_bits(raw: [u32; 4], size: usize, pfx: u32, enabled: bool) -> [u32; 4] {
        if !enabled {
            return raw;
        }
        let mut out = [0u32; 4];
        for (i, slot) in out.iter_mut().enumerate().take(size) {
            let swz = ((pfx >> (i * 2)) & 3) as usize;
            let abs = ((pfx >> (8 + i)) & 1) != 0;
            let cst = ((pfx >> (12 + i)) & 1) != 0;
            let neg = ((pfx >> (16 + i)) & 1) != 0;

            let mut bits = if cst {
                let c_idx = (usize::from(abs) << 2) | swz;
                PFX_CONSTANTS[c_idx].to_bits()
            } else {
                let mut v = raw[swz];
                if abs {
                    v &= 0x7FFF_FFFF;
                }
                v
            };
            if neg {
                bits ^= 0x8000_0000;
            }
            *slot = bits;
        }
        out
    }

    /// Read source vector `S` with `PFXS` applied (as `f32`).
    #[inline]
    fn read_vs_f32(&self, reg: u8, size: usize) -> [f32; 4] {
        let bits = Self::apply_src_prefix_bits(
            self.read_vec_bits(reg, size),
            size,
            self.vcr[vcr::PFXS],
            self.pfxs_enabled,
        );
        [
            f32::from_bits(bits[0]),
            f32::from_bits(bits[1]),
            f32::from_bits(bits[2]),
            f32::from_bits(bits[3]),
        ]
    }

    /// Read source vector `S` with `PFXS` applied (as raw `u32` bits).
    #[inline]
    fn read_vs_bits(&self, reg: u8, size: usize) -> [u32; 4] {
        Self::apply_src_prefix_bits(
            self.read_vec_bits(reg, size),
            size,
            self.vcr[vcr::PFXS],
            self.pfxs_enabled,
        )
    }

    /// Read source vector `T` with `PFXT` applied (as `f32`).
    #[inline]
    fn read_vt_f32(&self, reg: u8, size: usize) -> [f32; 4] {
        let bits = Self::apply_src_prefix_bits(
            self.read_vec_bits(reg, size),
            size,
            self.vcr[vcr::PFXT],
            self.pfxt_enabled,
        );
        [
            f32::from_bits(bits[0]),
            f32::from_bits(bits[1]),
            f32::from_bits(bits[2]),
            f32::from_bits(bits[3]),
        ]
    }

    /// Write destination float vector `D` with `PFXD` saturation and write-masking.
    #[inline]
    fn write_vd_f32(&mut self, reg: u8, size: usize, vals: [f32; 4]) {
        if !self.pfxd_enabled {
            let bits = [
                vals[0].to_bits(),
                vals[1].to_bits(),
                vals[2].to_bits(),
                vals[3].to_bits(),
            ];
            self.write_vec_bits(reg, size, bits, [false; 4]);
            return;
        }
        let pfxd = self.vcr[vcr::PFXD];
        let mut bits = [0u32; 4];
        let mut mask = [false; 4];
        for i in 0..size {
            mask[i] = ((pfxd >> (8 + i)) & 1) != 0;
            let sat = (pfxd >> (i * 2)) & 3;
            let v = match sat {
                1 => clamp_f32(vals[i], 0.0, 1.0),
                3 => clamp_f32(vals[i], -1.0, 1.0),
                _ => vals[i],
            };
            bits[i] = v.to_bits();
        }
        self.write_vec_bits(reg, size, bits, mask);
    }

    /// Write destination raw-bit vector `D` with `PFXD` write-masking (no float saturation
    /// when `apply_sat` is false, e.g., integer outputs `vf2i*` / `vrndi`).
    #[inline]
    fn write_vd_bits(&mut self, reg: u8, size: usize, vals: [u32; 4], apply_sat: bool) {
        if !self.pfxd_enabled {
            self.write_vec_bits(reg, size, vals, [false; 4]);
            return;
        }
        let pfxd = self.vcr[vcr::PFXD];
        let mut out = vals;
        let mut mask = [false; 4];
        for i in 0..size {
            mask[i] = ((pfxd >> (8 + i)) & 1) != 0;
            if apply_sat {
                let sat = (pfxd >> (i * 2)) & 3;
                match sat {
                    1 => out[i] = clamp_f32(f32::from_bits(vals[i]), 0.0, 1.0).to_bits(),
                    3 => out[i] = clamp_f32(f32::from_bits(vals[i]), -1.0, 1.0).to_bits(),
                    _ => {}
                }
            }
        }
        self.write_vec_bits(reg, size, out, mask);
    }

    // ---- Deterministic VFPU PRNG ----

    /// Seed PRNG state from a 32-bit word (`vrnds`).
    #[inline]
    fn rng_seed(&mut self, seed: u32) {
        // Initialize RCX0..RCX7 deterministically from `seed`.
        let mut s = if seed == 0 { 0x3F80_0001 } else { seed };
        for i in 0..8 {
            self.vcr[vcr::RCX0 + i] = s;
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        }
    }

    /// Step deterministic 32-bit VFPU PRNG (`vrndi` / `vrndf1` / `vrndf2`).
    #[inline]
    fn rng_next_u32(&mut self) -> u32 {
        // Xorshift + Weyl state stored in RCX0..RCX1 (fully serialized in `vcr`).
        let mut x = self.vcr[vcr::RCX0];
        if x == 0 {
            x = 0x3F80_0001;
        }
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        let w = self.vcr[vcr::RCX0 + 1].wrapping_add(0x9E37_79B9);
        self.vcr[vcr::RCX0] = x;
        self.vcr[vcr::RCX0 + 1] = w;
        x.wrapping_add(w)
    }

    // ---- Instruction Execution Dispatch ----

    /// Decode standard VFPU vector size (`1..=4`) from instruction bits 15 and 7.
    #[inline(always)]
    pub const fn decode_size(raw: u32) -> usize {
        (1 + ((raw >> 7) & 1) + (((raw >> 15) & 1) << 1)) as usize
    }

    /// Execute `VFPU0` (`opcode == 0x18`): `vadd`, `vsub`, `vsbn`, `vdiv`.
    pub fn exec_vfpu0(&mut self, raw: u32) -> bool {
        let sub = (raw >> 23) & 7;
        let size = Self::decode_size(raw);
        let vd = (raw & 0x7F) as u8;
        let vs = ((raw >> 8) & 0x7F) as u8;
        let vt = ((raw >> 16) & 0x7F) as u8;

        match sub {
            // vadd
            0 => {
                let s = self.read_vs_f32(vs, size);
                let t = self.read_vt_f32(vt, size);
                let d = if size == 4 {
                    simd::vec4_add(s, t)
                } else {
                    [s[0] + t[0], s[1] + t[1], s[2] + t[2], s[3] + t[3]]
                };
                self.write_vd_f32(vd, size, d);
            }
            // vsub
            1 => {
                let s = self.read_vs_f32(vs, size);
                let t = self.read_vt_f32(vt, size);
                let d = if size == 4 {
                    simd::vec4_sub(s, t)
                } else {
                    [s[0] - t[0], s[1] - t[1], s[2] - t[2], s[3] - t[3]]
                };
                self.write_vd_f32(vd, size, d);
            }
            // vsbn (scale by 2^vt_int)
            2 => {
                let s = self.read_vs_f32(vs, size);
                let t_bits = self.read_vec_bits(vt, size);
                let mut d = [0.0f32; 4];
                for i in 0..size {
                    d[i] = ldexp_f32(s[i], t_bits[i] as i32);
                }
                self.write_vd_f32(vd, size, d);
            }
            // vdiv
            7 => {
                let s = self.read_vs_f32(vs, size);
                let t = self.read_vt_f32(vt, size);
                let d = if size == 4 {
                    simd::vec4_div(s, t)
                } else {
                    [s[0] / t[0], s[1] / t[1], s[2] / t[2], s[3] / t[3]]
                };
                self.write_vd_f32(vd, size, d);
            }
            _ => return false,
        }
        self.clear_prefixes();
        true
    }

    /// Execute `VFPU1` (`opcode == 0x19`): `vmul`, `vdot`, `vscl`, `vhdp`, `vcrs`, `vdet`.
    pub fn exec_vfpu1(&mut self, raw: u32) -> bool {
        let sub = (raw >> 23) & 7;
        let size = Self::decode_size(raw);
        let vd = (raw & 0x7F) as u8;
        let vs = ((raw >> 8) & 0x7F) as u8;
        let vt = ((raw >> 16) & 0x7F) as u8;

        match sub {
            // vmul
            0 => {
                let s = self.read_vs_f32(vs, size);
                let t = self.read_vt_f32(vt, size);
                let d = if size == 4 {
                    simd::vec4_mul(s, t)
                } else {
                    [s[0] * t[0], s[1] * t[1], s[2] * t[2], s[3] * t[3]]
                };
                self.write_vd_f32(vd, size, d);
            }
            // vdot (vector dot product -> scalar vd)
            1 => {
                let s = self.read_vs_f32(vs, size);
                let t = self.read_vt_f32(vt, size);
                let sum = match size {
                    4 => simd::vec4_dot(s, t),
                    3 => (s[0] * t[0] + s[1] * t[1]) + s[2] * t[2],
                    2 => s[0] * t[0] + s[1] * t[1],
                    _ => s[0] * t[0],
                };
                self.write_vd_f32(vd, 1, [sum, 0.0, 0.0, 0.0]);
            }
            // vscl (scale vector vs by scalar vt)
            2 => {
                let s = self.read_vs_f32(vs, size);
                let scalar = self.read_vt_f32(vt, 1)[0];
                let d = if size == 4 {
                    simd::vec4_scale(s, scalar)
                } else {
                    [s[0] * scalar, s[1] * scalar, s[2] * scalar, s[3] * scalar]
                };
                self.write_vd_f32(vd, size, d);
            }
            // vhdp (homogeneous dot product -> scalar vd; last lane of vs defaults to 1.0)
            4 => {
                let mut s_raw = self.read_vec_bits(vs, size);
                if size >= 2 {
                    s_raw[size - 1] = 1.0f32.to_bits();
                }
                let s_bits = Self::apply_src_prefix_bits(
                    s_raw,
                    size,
                    self.vcr[vcr::PFXS],
                    self.pfxs_enabled,
                );
                let s = [
                    f32::from_bits(s_bits[0]),
                    f32::from_bits(s_bits[1]),
                    f32::from_bits(s_bits[2]),
                    f32::from_bits(s_bits[3]),
                ];
                let t = self.read_vt_f32(vt, size);
                let sum = match size {
                    4 => simd::vec4_dot(s, t),
                    3 => (s[0] * t[0] + s[1] * t[1]) + s[2] * t[2],
                    2 => s[0] * t[0] + s[1] * t[1],
                    _ => t[0],
                };
                self.write_vd_f32(vd, 1, [sum, 0.0, 0.0, 0.0]);
            }
            // vcrs.t (partial 3D cross multiply: (s1*t2, s2*t0, s0*t1))
            5 => {
                let s = self.read_vs_f32(vs, 3);
                let t = self.read_vt_f32(vt, 3);
                let d = [s[1] * t[2], s[2] * t[0], s[0] * t[1], 0.0];
                self.write_vd_f32(vd, 3, d);
            }
            // vdet.p (2D determinant -> scalar vd)
            6 => {
                let s = self.read_vs_f32(vs, 2);
                let t = self.read_vt_f32(vt, 2);
                let det = s[0] * t[1] - s[1] * t[0];
                self.write_vd_f32(vd, 1, [det, 0.0, 0.0, 0.0]);
            }
            _ => return false,
        }
        self.clear_prefixes();
        true
    }

    /// Execute `VFPU3` (`opcode == 0x1B`): `vcmp`, `vmin`, `vmax`, `vscmp`, `vsge`, `vslt`.
    pub fn exec_vfpu3(&mut self, raw: u32) -> bool {
        let sub = (raw >> 23) & 7;
        let size = Self::decode_size(raw);
        let vd = (raw & 0x7F) as u8;
        let vs = ((raw >> 8) & 0x7F) as u8;
        let vt = ((raw >> 16) & 0x7F) as u8;

        match sub {
            // vcmp
            0 => {
                let cond = raw & 0xF;
                let s = self.read_vs_f32(vs, size);
                let t = self.read_vt_f32(vt, size);
                let mut cc = self.vcr[vcr::CC] & !0x30;
                let mut any = false;
                let mut all = true;
                for i in 0..size {
                    let a = s[i];
                    let b = t[i];
                    let res = match cond {
                        0 => false,                            // FL
                        1 => a == b,                           // EQ
                        2 => a < b,                            // LT
                        3 => a <= b,                           // LE
                        4 => true,                             // TR
                        5 => a != b,                           // NE
                        6 => a >= b,                           // GE
                        7 => a > b,                            // GT
                        8 => a == 0.0,                         // EZ
                        9 => a.is_nan(),                       // EN
                        10 => a.is_infinite(),                 // EI
                        11 => a.is_nan() || a.is_infinite(),   // ES
                        12 => a != 0.0,                        // NZ
                        13 => !a.is_nan(),                     // NN
                        14 => !a.is_infinite(),                // NI
                        _ => !(a.is_nan() || a.is_infinite()), // NS
                    };
                    if res {
                        cc |= 1 << i;
                        any = true;
                    } else {
                        cc &= !(1 << i);
                        all = false;
                    }
                }
                if any {
                    cc |= 1 << 4;
                }
                if all {
                    cc |= 1 << 5;
                }
                self.vcr[vcr::CC] = cc & 0x3F;
            }
            // vmin
            2 => {
                let s = self.read_vs_f32(vs, size);
                let t = self.read_vt_f32(vt, size);
                let mut d = [0.0f32; 4];
                for i in 0..size {
                    d[i] = if s[i] < t[i] { s[i] } else { t[i] };
                }
                self.write_vd_f32(vd, size, d);
            }
            // vmax
            3 => {
                let s = self.read_vs_f32(vs, size);
                let t = self.read_vt_f32(vt, size);
                let mut d = [0.0f32; 4];
                for i in 0..size {
                    d[i] = if s[i] > t[i] { s[i] } else { t[i] };
                }
                self.write_vd_f32(vd, size, d);
            }
            // vscmp
            5 => {
                let s = self.read_vs_f32(vs, size);
                let t = self.read_vt_f32(vt, size);
                let mut d = [0.0f32; 4];
                for i in 0..size {
                    d[i] = if s[i] > t[i] {
                        1.0
                    } else if s[i] < t[i] {
                        -1.0
                    } else {
                        0.0
                    };
                }
                self.write_vd_f32(vd, size, d);
            }
            // vsge
            6 => {
                let s = self.read_vs_f32(vs, size);
                let t = self.read_vt_f32(vt, size);
                let mut d = [0.0f32; 4];
                for i in 0..size {
                    d[i] = if s[i] >= t[i] { 1.0 } else { 0.0 };
                }
                self.write_vd_f32(vd, size, d);
            }
            // vslt
            7 => {
                let s = self.read_vs_f32(vs, size);
                let t = self.read_vt_f32(vt, size);
                let mut d = [0.0f32; 4];
                for i in 0..size {
                    d[i] = if s[i] < t[i] { 1.0 } else { 0.0 };
                }
                self.write_vd_f32(vd, size, d);
            }
            _ => return false,
        }
        self.clear_prefixes();
        true
    }

    /// Execute `VFPU4` (`opcode == 0x34`): unary math, RNG, butterfly, sort,
    /// `vfad`/`vavg`/`vsgn`, `vcst`, `vf2i*`/`vi2f`, `vcmovt`/`vcmovf`, `vmfvc`/`vmtvc`,
    /// packed integer/half-float conversions.
    pub fn exec_vfpu4(&mut self, raw: u32) -> bool {
        let rs = (raw >> 21) & 0x1F;
        let rt = (raw >> 16) & 0x1F;
        let size = Self::decode_size(raw);
        let vd = (raw & 0x7F) as u8;
        let vs = ((raw >> 8) & 0x7F) as u8;

        match rs {
            // Unary / transcendental math (`0xD000..0xD01F`)
            0x00 => match rt {
                // vmov
                0x00 => {
                    let s = self.read_vs_bits(vs, size);
                    self.write_vd_bits(vd, size, s, true);
                }
                // vabs
                0x01 => {
                    let s = self.read_vs_f32(vs, size);
                    let d = if size == 4 {
                        simd::vec4_abs(s)
                    } else {
                        [
                            f32::from_bits(s[0].to_bits() & 0x7FFF_FFFF),
                            f32::from_bits(s[1].to_bits() & 0x7FFF_FFFF),
                            f32::from_bits(s[2].to_bits() & 0x7FFF_FFFF),
                            f32::from_bits(s[3].to_bits() & 0x7FFF_FFFF),
                        ]
                    };
                    self.write_vd_f32(vd, size, d);
                }
                // vneg
                0x02 => {
                    let s = self.read_vs_f32(vs, size);
                    let d = if size == 4 {
                        simd::vec4_neg(s)
                    } else {
                        [
                            f32::from_bits(s[0].to_bits() ^ 0x8000_0000),
                            f32::from_bits(s[1].to_bits() ^ 0x8000_0000),
                            f32::from_bits(s[2].to_bits() ^ 0x8000_0000),
                            f32::from_bits(s[3].to_bits() ^ 0x8000_0000),
                        ]
                    };
                    self.write_vd_f32(vd, size, d);
                }
                // vidt (identity vector)
                0x03 => {
                    let one_idx = (vd & 3) as usize;
                    let mut d = [0.0f32; 4];
                    for (i, slot) in d.iter_mut().enumerate().take(size) {
                        *slot = if i == (one_idx % size) { 1.0 } else { 0.0 };
                    }
                    self.write_vd_f32(vd, size, d);
                }
                // vsat0 (clamp [0, 1])
                0x04 => {
                    let s = self.read_vs_f32(vs, size);
                    let mut d = [0.0f32; 4];
                    for i in 0..size {
                        d[i] = clamp_f32(s[i], 0.0, 1.0);
                    }
                    self.write_vd_f32(vd, size, d);
                }
                // vsat1 (clamp [-1, 1])
                0x05 => {
                    let s = self.read_vs_f32(vs, size);
                    let mut d = [0.0f32; 4];
                    for i in 0..size {
                        d[i] = clamp_f32(s[i], -1.0, 1.0);
                    }
                    self.write_vd_f32(vd, size, d);
                }
                // vzero
                0x06 => {
                    self.write_vd_f32(vd, size, [0.0; 4]);
                }
                // vone
                0x07 => {
                    self.write_vd_f32(vd, size, [1.0; 4]);
                }
                // vrcp (1 / x)
                0x10 => {
                    let s = self.read_vs_f32(vs, size);
                    let mut d = [0.0f32; 4];
                    for i in 0..size {
                        d[i] = 1.0 / s[i];
                    }
                    self.write_vd_f32(vd, size, d);
                }
                // vrsq (1 / sqrt(x))
                0x11 => {
                    let s = self.read_vs_f32(vs, size);
                    let mut d = [0.0f32; 4];
                    for i in 0..size {
                        d[i] = 1.0 / sqrt_f32(s[i]);
                    }
                    self.write_vd_f32(vd, size, d);
                }
                // vsin (sin(x * pi / 2))
                0x12 => {
                    let s = self.read_vs_f32(vs, size);
                    let mut d = [0.0f32; 4];
                    for i in 0..size {
                        d[i] = sin_quadrant_f32(s[i]);
                    }
                    self.write_vd_f32(vd, size, d);
                }
                // vcos (cos(x * pi / 2))
                0x13 => {
                    let s = self.read_vs_f32(vs, size);
                    let mut d = [0.0f32; 4];
                    for i in 0..size {
                        d[i] = cos_quadrant_f32(s[i]);
                    }
                    self.write_vd_f32(vd, size, d);
                }
                // vexp2 (2^x)
                0x14 => {
                    let s = self.read_vs_f32(vs, size);
                    let mut d = [0.0f32; 4];
                    for i in 0..size {
                        d[i] = exp2_f32(s[i]);
                    }
                    self.write_vd_f32(vd, size, d);
                }
                // vlog2 (log2(x))
                0x15 => {
                    let s = self.read_vs_f32(vs, size);
                    let mut d = [0.0f32; 4];
                    for i in 0..size {
                        d[i] = log2_f32(s[i]);
                    }
                    self.write_vd_f32(vd, size, d);
                }
                // vsqrt (sqrt(x))
                0x16 => {
                    let s = self.read_vs_f32(vs, size);
                    let d = if size == 4 {
                        simd::vec4_sqrt(s)
                    } else {
                        let mut out = [0.0f32; 4];
                        for i in 0..size {
                            out[i] = sqrt_f32(s[i]);
                        }
                        out
                    };
                    self.write_vd_f32(vd, size, d);
                }
                // vasin (asin(x) * 2 / pi)
                0x17 => {
                    let s = self.read_vs_f32(vs, size);
                    let mut d = [0.0f32; 4];
                    for i in 0..size {
                        d[i] = asin_quadrant_f32(s[i]);
                    }
                    self.write_vd_f32(vd, size, d);
                }
                // vnrcp (-1 / x)
                0x18 => {
                    let s = self.read_vs_f32(vs, size);
                    let mut d = [0.0f32; 4];
                    for i in 0..size {
                        d[i] = -1.0 / s[i];
                    }
                    self.write_vd_f32(vd, size, d);
                }
                // vnsin (-sin(x * pi / 2))
                0x1A => {
                    let s = self.read_vs_f32(vs, size);
                    let mut d = [0.0f32; 4];
                    for i in 0..size {
                        d[i] = -sin_quadrant_f32(s[i]);
                    }
                    self.write_vd_f32(vd, size, d);
                }
                // vrexp2 (2^(-x) = 1 / 2^x)
                0x1C => {
                    let s = self.read_vs_f32(vs, size);
                    let mut d = [0.0f32; 4];
                    for i in 0..size {
                        d[i] = 1.0 / exp2_f32(s[i]);
                    }
                    self.write_vd_f32(vd, size, d);
                }
                _ => return false,
            },
            // RNG ops (`0xD020..0xD023`)
            0x01 => match rt {
                // vrnds.s
                0x00 => {
                    let seed = self.read_s_bits(vs);
                    self.rng_seed(seed);
                }
                // vrndi
                0x01 => {
                    let mut out = [0u32; 4];
                    for slot in out.iter_mut().take(size) {
                        *slot = self.rng_next_u32();
                    }
                    self.write_vd_bits(vd, size, out, false);
                }
                // vrndf1 ([1.0, 2.0))
                0x02 => {
                    let mut out = [0.0f32; 4];
                    for slot in out.iter_mut().take(size) {
                        let r = self.rng_next_u32();
                        *slot = f32::from_bits(0x3F80_0000 | (r & 0x007F_FFFF));
                    }
                    self.write_vd_f32(vd, size, out);
                }
                // vrndf2 ([2.0, 4.0))
                0x03 => {
                    let mut out = [0.0f32; 4];
                    for slot in out.iter_mut().take(size) {
                        let r = self.rng_next_u32();
                        *slot = f32::from_bits(0x4000_0000 | (r & 0x007F_FFFF));
                    }
                    self.write_vd_f32(vd, size, out);
                }
                _ => return false,
            },
            // Misc unary / butterfly / horizontal / sort / sign / vcr (`0xD040..0xD05F`)
            0x02 => match rt {
                // vbfy1
                0x02 => {
                    let s = self.read_vs_f32(vs, size);
                    let d = match size {
                        2 => [s[0] + s[1], s[0] - s[1], 0.0, 0.0],
                        4 => [s[0] + s[1], s[0] - s[1], s[2] + s[3], s[2] - s[3]],
                        _ => s,
                    };
                    self.write_vd_f32(vd, size, d);
                }
                // vbfy2
                0x03 => {
                    let s = self.read_vs_f32(vs, 4);
                    let d = [s[0] + s[2], s[1] + s[3], s[0] - s[2], s[1] - s[3]];
                    self.write_vd_f32(vd, 4, d);
                }
                // vocp (1 - x)
                0x04 => {
                    let s = self.read_vs_f32(vs, size);
                    let mut d = [0.0f32; 4];
                    for i in 0..size {
                        d[i] = 1.0 - s[i];
                    }
                    self.write_vd_f32(vd, size, d);
                }
                // vsocp (split 1 - x, x)
                0x05 => {
                    let s = self.read_vs_f32(vs, size);
                    match size {
                        1 => {
                            let d = [
                                clamp_f32(1.0 - s[0], 0.0, 1.0),
                                clamp_f32(s[0], 0.0, 1.0),
                                0.0,
                                0.0,
                            ];
                            self.write_vd_f32(vd, 2, d);
                        }
                        2 => {
                            let d = [
                                clamp_f32(1.0 - s[0], 0.0, 1.0),
                                clamp_f32(s[0], 0.0, 1.0),
                                clamp_f32(1.0 - s[1], 0.0, 1.0),
                                clamp_f32(s[1], 0.0, 1.0),
                            ];
                            self.write_vd_f32(vd, 4, d);
                        }
                        _ => return false,
                    }
                }
                // vfad (horizontal sum -> scalar vd)
                0x06 => {
                    let s = self.read_vs_f32(vs, size);
                    let mut sum = 0.0f32;
                    for item in s.iter().take(size) {
                        sum += *item;
                    }
                    self.write_vd_f32(vd, 1, [sum, 0.0, 0.0, 0.0]);
                }
                // vavg (horizontal average -> scalar vd)
                0x07 => {
                    let s = self.read_vs_f32(vs, size);
                    let mut sum = 0.0f32;
                    for item in s.iter().take(size) {
                        sum += *item;
                    }
                    self.write_vd_f32(vd, 1, [sum / (size as f32), 0.0, 0.0, 0.0]);
                }
                // vsrt1
                0x08 => {
                    let s = self.read_vs_f32(vs, 4);
                    let d = [
                        min_f32(s[0], s[1]),
                        max_f32(s[0], s[1]),
                        min_f32(s[2], s[3]),
                        max_f32(s[2], s[3]),
                    ];
                    self.write_vd_f32(vd, 4, d);
                }
                // vsrt2
                0x09 => {
                    let s = self.read_vs_f32(vs, 4);
                    let d = [
                        min_f32(s[0], s[3]),
                        min_f32(s[1], s[2]),
                        max_f32(s[1], s[2]),
                        max_f32(s[0], s[3]),
                    ];
                    self.write_vd_f32(vd, 4, d);
                }
                // vsrt3
                0x0A => {
                    let s = self.read_vs_f32(vs, 4);
                    let d = [
                        max_f32(s[0], s[1]),
                        min_f32(s[0], s[1]),
                        max_f32(s[2], s[3]),
                        min_f32(s[2], s[3]),
                    ];
                    self.write_vd_f32(vd, 4, d);
                }
                // vsrt4
                0x0B => {
                    let s = self.read_vs_f32(vs, 4);
                    let d = [
                        max_f32(s[0], s[3]),
                        max_f32(s[1], s[2]),
                        min_f32(s[1], s[2]),
                        min_f32(s[0], s[3]),
                    ];
                    self.write_vd_f32(vd, 4, d);
                }
                // vsgn
                0x0C => {
                    let s = self.read_vs_f32(vs, size);
                    let mut d = [0.0f32; 4];
                    for i in 0..size {
                        d[i] = if s[i] > 0.0 {
                            1.0
                        } else if s[i] < 0.0 {
                            -1.0
                        } else {
                            0.0
                        };
                    }
                    self.write_vd_f32(vd, size, d);
                }
                // vmfvc (move from VFPU control reg to scalar vd)
                0x10 => {
                    let vcr_idx = ((raw >> 8) & 0x7F) as u8;
                    let val = self.read_vcr(vcr_idx);
                    self.write_s_bits(vd, val);
                }
                // vmtvc (move from scalar vs to VFPU control reg)
                0x11 => {
                    let val = self.read_s_bits(vs);
                    let vcr_idx = (raw & 0x7F) as u8;
                    self.write_vcr(vcr_idx, val);
                    // Writing a prefix control register must NOT immediately clear it.
                    return true;
                }
                _ => return false,
            },
            // vcst (load VFPU mathematical constant `rt` into all lanes of `vd`)
            0x03 => {
                let c = VFPU_CONSTANTS.get(rt as usize).copied().unwrap_or(0.0);
                self.write_vd_f32(vd, size, [c; 4]);
            }
            // vf2in / vf2iz / vf2iu / vf2id (scaled float -> i32)
            0x10..=0x13 => {
                let scale = rt as i32;
                let mode = match rs {
                    0x10 => RoundMode::NearestEven,
                    0x11 => RoundMode::Trunc,
                    0x12 => RoundMode::Ceil,
                    _ => RoundMode::Floor,
                };
                let s = self.read_vs_f32(vs, size);
                let mut out = [0u32; 4];
                for i in 0..size {
                    let scaled = ldexp_f32(s[i], scale);
                    out[i] = cvt_f32_to_i32(scaled, mode) as u32;
                }
                self.write_vd_bits(vd, size, out, false);
            }
            // vi2f (scaled i32 -> float)
            0x14 => {
                let scale = -(rt as i32);
                let s_bits = self.read_vec_bits(vs, size);
                let mut out = [0.0f32; 4];
                for i in 0..size {
                    out[i] = ldexp_f32((s_bits[i] as i32) as f32, scale);
                }
                self.write_vd_f32(vd, size, out);
            }
            // vcmovt / vcmovf
            0x15 => {
                let imm3 = (raw >> 16) & 7;
                let tf = ((raw >> 19) & 1) != 0; // false = vcmovt, true = vcmovf
                let s = self.read_vs_bits(vs, size);
                let cc = self.vcr[vcr::CC];
                let pfxd = self.vcr[vcr::PFXD];
                let mut mask = [true; 4];
                let mut out = s;

                if imm3 < 6 {
                    let cond = ((cc >> imm3) & 1) != 0;
                    let take = if tf { !cond } else { cond };
                    if take {
                        for (i, slot) in mask.iter_mut().enumerate().take(size) {
                            let pfx_mask = self.pfxd_enabled && (((pfxd >> (8 + i)) & 1) != 0);
                            *slot = pfx_mask;
                        }
                    }
                } else if imm3 == 6 {
                    // Per-lane conditional move using CC[0..size].
                    for (i, slot) in mask.iter_mut().enumerate().take(size) {
                        let cond = ((cc >> i) & 1) != 0;
                        let take = if tf { !cond } else { cond };
                        let pfx_mask = self.pfxd_enabled && (((pfxd >> (8 + i)) & 1) != 0);
                        *slot = !take || pfx_mask;
                    }
                }

                if self.pfxd_enabled {
                    for i in 0..size {
                        if !mask[i] {
                            let sat = (pfxd >> (i * 2)) & 3;
                            match sat {
                                1 => out[i] = clamp_f32(f32::from_bits(out[i]), 0.0, 1.0).to_bits(),
                                3 => {
                                    out[i] = clamp_f32(f32::from_bits(out[i]), -1.0, 1.0).to_bits()
                                }
                                _ => {}
                            }
                        }
                    }
                }
                self.write_vec_bits(vd, size, out, mask);
            }
            // Half-float conversions (`vf2h` / `vh2f`)
            0x19 => {
                // vf2h (pack pair/quad f32 -> 1 or 2 words of f16)
                let s = self.read_vs_f32(vs, size);
                let mut out = [0u32; 4];
                let out_size = size / 2;
                for i in 0..out_size {
                    let lo = u32::from(f32_to_f16(s[i * 2]));
                    let hi = u32::from(f32_to_f16(s[i * 2 + 1]));
                    out[i] = lo | (hi << 16);
                }
                self.write_vd_bits(vd, out_size.max(1), out, false);
            }
            0x1A => {
                // vh2f (unpack 1 or 2 words of f16 -> pair/quad f32)
                let s = self.read_vec_bits(vs, size);
                let mut out = [0.0f32; 4];
                let out_size = (size * 2).min(4);
                for i in 0..size.min(2) {
                    out[i * 2] = f16_to_f32(s[i] as u16);
                    out[i * 2 + 1] = f16_to_f32((s[i] >> 16) as u16);
                }
                self.write_vd_f32(vd, out_size, out);
            }
            _ => return false,
        }
        self.clear_prefixes();
        true
    }

    /// Execute `VFPU5` (`opcode == 0x37`): `vpfxs`, `vpfxt`, `vpfxd`, `viim.s`, `vfim.s`.
    pub fn exec_vfpu5(&mut self, raw: u32) -> bool {
        let sub = (raw >> 24) & 3;
        match sub {
            // vpfxs
            0 => {
                self.vcr[vcr::PFXS] = raw & 0x000F_FFFF;
                self.pfxs_enabled = true;
            }
            // vpfxt
            1 => {
                self.vcr[vcr::PFXT] = raw & 0x000F_FFFF;
                self.pfxt_enabled = true;
            }
            // vpfxd
            2 => {
                self.vcr[vcr::PFXD] = raw & 0x0000_0FFF;
                self.pfxd_enabled = true;
            }
            // viim.s / vfim.s
            _ => {
                let vt = ((raw >> 16) & 0x7F) as u8;
                let imm16 = (raw & 0xFFFF) as u16;
                let val = if ((raw >> 23) & 1) == 0 {
                    // viim.s: signed 16-bit integer -> f32
                    f32::from(imm16 as i16)
                } else {
                    // vfim.s: IEEE 754 binary16 -> f32
                    f16_to_f32(imm16)
                };
                self.write_vd_f32(vt, 1, [val, 0.0, 0.0, 0.0]);
                self.clear_prefixes();
            }
        }
        true
    }

    /// Execute `VFPU6` (`opcode == 0x3C`): `vmmul`, `vtfm2/3/4`, `vhtfm2/3/4`,
    /// `vmscl`, `vqmul`, `vcrsp`, `vmmov`, `vmidt`, `vmzero`, `vmone`, `vrot`.
    pub fn exec_vfpu6(&mut self, raw: u32) -> bool {
        let sub = (raw >> 23) & 7;
        let size = Self::decode_size(raw);
        let vd = (raw & 0x7F) as u8;
        let vs = ((raw >> 8) & 0x7F) as u8;
        let vt = ((raw >> 16) & 0x7F) as u8;

        match sub {
            // vmmul (Allegrex hardware flips bit 5 transpose on `vs`!)
            0 => {
                // Hardware quirk: `psp-as` encodes `vmmul M2, M0, M1` with `vs = M0 ^ 0x20`.
                let vs_eff = vs ^ 0x20;
                let a = self.read_matrix_f32(vs_eff, size);
                let b = self.read_matrix_f32(vt, size);
                let out = if size == 4 {
                    simd::mat4_mul(a, b)
                } else {
                    let mut c = [[0.0f32; 4]; 4];
                    for col in 0..size {
                        for row in 0..size {
                            let mut sum = 0.0f32;
                            for k in 0..size {
                                sum += a[k][row] * b[col][k];
                            }
                            c[col][row] = sum;
                        }
                    }
                    c
                };
                self.write_matrix_f32(vd, size, out);
            }
            // vhtfm2 (size == 1) / vtfm2 (size == 2)
            1 => {
                let m = self.read_matrix_f32(vs, 2);
                let mut v = [0.0f32; 4];
                if size == 1 {
                    v[0] = f32::from_bits(self.read_s_bits(vt));
                    v[1] = 1.0;
                } else {
                    let vb = self.read_vec_bits(vt, 2);
                    v[0] = f32::from_bits(vb[0]);
                    v[1] = f32::from_bits(vb[1]);
                }
                let d = [
                    m[0][0] * v[0] + m[1][0] * v[1],
                    m[0][1] * v[0] + m[1][1] * v[1],
                    0.0,
                    0.0,
                ];
                self.write_vec_bits(vd, 2, [d[0].to_bits(), d[1].to_bits(), 0, 0], [false; 4]);
            }
            // vhtfm3 (size == 2) / vtfm3 (size == 3)
            2 => {
                let m = self.read_matrix_f32(vs, 3);
                let mut v = [0.0f32; 4];
                if size == 2 {
                    let vb = self.read_vec_bits(vt, 2);
                    v[0] = f32::from_bits(vb[0]);
                    v[1] = f32::from_bits(vb[1]);
                    v[2] = 1.0;
                } else {
                    let vb = self.read_vec_bits(vt, 3);
                    v[0] = f32::from_bits(vb[0]);
                    v[1] = f32::from_bits(vb[1]);
                    v[2] = f32::from_bits(vb[2]);
                }
                let d = [
                    (m[0][0] * v[0] + m[1][0] * v[1]) + m[2][0] * v[2],
                    (m[0][1] * v[0] + m[1][1] * v[1]) + m[2][1] * v[2],
                    (m[0][2] * v[0] + m[1][2] * v[1]) + m[2][2] * v[2],
                    0.0,
                ];
                self.write_vec_bits(
                    vd,
                    3,
                    [d[0].to_bits(), d[1].to_bits(), d[2].to_bits(), 0],
                    [false; 4],
                );
            }
            // vhtfm4 (size == 3) / vtfm4 (size == 4)
            3 => {
                let m = self.read_matrix_f32(vs, 4);
                let v = if size == 3 {
                    let vb = self.read_vec_bits(vt, 3);
                    [
                        f32::from_bits(vb[0]),
                        f32::from_bits(vb[1]),
                        f32::from_bits(vb[2]),
                        1.0,
                    ]
                } else {
                    let vb = self.read_vec_bits(vt, 4);
                    [
                        f32::from_bits(vb[0]),
                        f32::from_bits(vb[1]),
                        f32::from_bits(vb[2]),
                        f32::from_bits(vb[3]),
                    ]
                };
                let d = simd::mat4_mul_vec4(m, v);
                self.write_vec_bits(
                    vd,
                    4,
                    [
                        d[0].to_bits(),
                        d[1].to_bits(),
                        d[2].to_bits(),
                        d[3].to_bits(),
                    ],
                    [false; 4],
                );
            }
            // vmscl (scale matrix vs by scalar vt)
            4 => {
                let m = self.read_matrix_f32(vs, size);
                let scale = f32::from_bits(self.read_s_bits(vt));
                let mut out = [[0.0f32; 4]; 4];
                if size == 4 {
                    for c in 0..4 {
                        out[c] = simd::vec4_scale(m[c], scale);
                    }
                } else {
                    for c in 0..size {
                        for r in 0..size {
                            out[c][r] = m[c][r] * scale;
                        }
                    }
                }
                self.write_matrix_f32(vd, size, out);
            }
            // vcrsp.t (size == 3) / vqmul.q (size == 4)
            5 => {
                if size == 3 {
                    // Full 3D cross product.
                    let sb = self.read_vec_bits(vs, 3);
                    let tb = self.read_vec_bits(vt, 3);
                    let s = [
                        f32::from_bits(sb[0]),
                        f32::from_bits(sb[1]),
                        f32::from_bits(sb[2]),
                    ];
                    let t = [
                        f32::from_bits(tb[0]),
                        f32::from_bits(tb[1]),
                        f32::from_bits(tb[2]),
                    ];
                    let d = [
                        s[1] * t[2] - s[2] * t[1],
                        s[2] * t[0] - s[0] * t[2],
                        s[0] * t[1] - s[1] * t[0],
                    ];
                    self.write_vec_bits(
                        vd,
                        3,
                        [d[0].to_bits(), d[1].to_bits(), d[2].to_bits(), 0],
                        [false; 4],
                    );
                } else if size == 4 {
                    // Quaternion multiply (x, y, z, w).
                    let sb = self.read_vec_bits(vs, 4);
                    let tb = self.read_vec_bits(vt, 4);
                    let s = [
                        f32::from_bits(sb[0]),
                        f32::from_bits(sb[1]),
                        f32::from_bits(sb[2]),
                        f32::from_bits(sb[3]),
                    ];
                    let t = [
                        f32::from_bits(tb[0]),
                        f32::from_bits(tb[1]),
                        f32::from_bits(tb[2]),
                        f32::from_bits(tb[3]),
                    ];
                    let d = [
                        s[0] * t[3] + s[1] * t[2] - s[2] * t[1] + s[3] * t[0],
                        -s[0] * t[2] + s[1] * t[3] + s[2] * t[0] + s[3] * t[1],
                        s[0] * t[1] - s[1] * t[0] + s[2] * t[3] + s[3] * t[2],
                        -s[0] * t[0] - s[1] * t[1] - s[2] * t[2] + s[3] * t[3],
                    ];
                    self.write_vec_bits(
                        vd,
                        4,
                        [
                            d[0].to_bits(),
                            d[1].to_bits(),
                            d[2].to_bits(),
                            d[3].to_bits(),
                        ],
                        [false; 4],
                    );
                } else {
                    return false;
                }
            }
            // Matrix single/const & vrot (`0xF380_0000..`)
            7 => {
                let op_hi = (raw >> 21) & 3;
                if op_hi == 0 {
                    match vt & 0x1F {
                        // vmmov
                        0x00 => {
                            let m = self.read_matrix_f32(vs, size);
                            self.write_matrix_f32(vd, size, m);
                        }
                        // vmidt
                        0x03 => {
                            let mut m = [[0.0f32; 4]; 4];
                            for (i, col) in m.iter_mut().enumerate().take(size) {
                                col[i] = 1.0;
                            }
                            self.write_matrix_f32(vd, size, m);
                        }
                        // vmzero
                        0x06 => {
                            self.write_matrix_f32(vd, size, [[0.0; 4]; 4]);
                        }
                        // vmone
                        0x07 => {
                            self.write_matrix_f32(vd, size, [[1.0; 4]; 4]);
                        }
                        _ => return false,
                    }
                } else if op_hi == 1 {
                    // vrot: construct rotation vector from scalar angle `vs`
                    let imm5 = (raw >> 16) & 0x1F;
                    let cos_idx = (imm5 & 3) as usize;
                    let sin_idx = ((imm5 >> 2) & 3) as usize;
                    let neg_sin = ((imm5 >> 4) & 1) != 0;
                    let angle = f32::from_bits(self.read_s_bits(vs));
                    let c = cos_quadrant_f32(angle);
                    let mut s = sin_quadrant_f32(angle);
                    if neg_sin {
                        s = -s;
                    }
                    let mut d = if sin_idx == cos_idx { [s; 4] } else { [0.0; 4] };
                    if sin_idx < size {
                        d[sin_idx] = s;
                    }
                    if cos_idx < size {
                        d[cos_idx] = c;
                    }
                    self.write_vec_bits(
                        vd,
                        size,
                        [
                            d[0].to_bits(),
                            d[1].to_bits(),
                            d[2].to_bits(),
                            d[3].to_bits(),
                        ],
                        [false; 4],
                    );
                } else {
                    return false;
                }
            }
            _ => return false,
        }
        self.clear_prefixes();
        true
    }
}

#[inline(always)]
fn clamp_f32(x: f32, lo: f32, hi: f32) -> f32 {
    if x < lo {
        lo
    } else if x > hi {
        hi
    } else {
        x
    }
}

#[inline(always)]
fn min_f32(a: f32, b: f32) -> f32 {
    if a < b {
        a
    } else {
        b
    }
}

#[inline(always)]
fn max_f32(a: f32, b: f32) -> f32 {
    if a > b {
        a
    } else {
        b
    }
}

/// Safe `wasm32 simd128` (`f32x4`) acceleration kernels with 100% bit-exact
/// scalar fallbacks on non-`wasm32` targets.
///
/// Every SIMD operation performs the exact same IEEE 754 operations in the exact
/// same left-to-right summation order as the scalar fallback
/// (`((c0*v0 + c1*v1) + c2*v2) + c3*v3`), guaranteeing dual-determinism parity
/// between native CLI and WebAssembly.
pub mod simd {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    use core::arch::wasm32::{
        f32x4, f32x4_abs, f32x4_add, f32x4_div, f32x4_extract_lane, f32x4_mul, f32x4_neg,
        f32x4_splat, f32x4_sqrt, f32x4_sub, v128,
    };

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    #[inline(always)]
    fn load4(a: [f32; 4]) -> v128 {
        f32x4(a[0], a[1], a[2], a[3])
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    #[inline(always)]
    fn store4(v: v128) -> [f32; 4] {
        [
            f32x4_extract_lane::<0>(v),
            f32x4_extract_lane::<1>(v),
            f32x4_extract_lane::<2>(v),
            f32x4_extract_lane::<3>(v),
        ]
    }

    #[inline(always)]
    pub fn vec4_add(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            store4(f32x4_add(load4(a), load4(b)))
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
            [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]]
        }
    }

    #[inline(always)]
    pub fn vec4_sub(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            store4(f32x4_sub(load4(a), load4(b)))
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
            [a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]]
        }
    }

    #[inline(always)]
    pub fn vec4_mul(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            store4(f32x4_mul(load4(a), load4(b)))
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
            [a[0] * b[0], a[1] * b[1], a[2] * b[2], a[3] * b[3]]
        }
    }

    #[inline(always)]
    pub fn vec4_div(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            store4(f32x4_div(load4(a), load4(b)))
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
            [a[0] / b[0], a[1] / b[1], a[2] / b[2], a[3] / b[3]]
        }
    }

    #[inline(always)]
    pub fn vec4_scale(a: [f32; 4], s: f32) -> [f32; 4] {
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            store4(f32x4_mul(load4(a), f32x4_splat(s)))
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
            [a[0] * s, a[1] * s, a[2] * s, a[3] * s]
        }
    }

    #[inline(always)]
    pub fn vec4_abs(a: [f32; 4]) -> [f32; 4] {
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            store4(f32x4_abs(load4(a)))
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
            [
                f32::from_bits(a[0].to_bits() & 0x7FFF_FFFF),
                f32::from_bits(a[1].to_bits() & 0x7FFF_FFFF),
                f32::from_bits(a[2].to_bits() & 0x7FFF_FFFF),
                f32::from_bits(a[3].to_bits() & 0x7FFF_FFFF),
            ]
        }
    }

    #[inline(always)]
    pub fn vec4_neg(a: [f32; 4]) -> [f32; 4] {
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            store4(f32x4_neg(load4(a)))
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
            [
                f32::from_bits(a[0].to_bits() ^ 0x8000_0000),
                f32::from_bits(a[1].to_bits() ^ 0x8000_0000),
                f32::from_bits(a[2].to_bits() ^ 0x8000_0000),
                f32::from_bits(a[3].to_bits() ^ 0x8000_0000),
            ]
        }
    }

    #[inline(always)]
    pub fn vec4_sqrt(a: [f32; 4]) -> [f32; 4] {
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            store4(f32x4_sqrt(load4(a)))
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
            use crate::math::sqrt_f32;
            [
                sqrt_f32(a[0]),
                sqrt_f32(a[1]),
                sqrt_f32(a[2]),
                sqrt_f32(a[3]),
            ]
        }
    }

    #[inline(always)]
    pub fn vec4_dot(a: [f32; 4], b: [f32; 4]) -> f32 {
        let p = vec4_mul(a, b);
        ((p[0] + p[1]) + p[2]) + p[3]
    }

    /// Column-major 4×4 matrix × 4-vector product (`vtfm4`).
    #[inline(always)]
    pub fn mat4_mul_vec4(m: [[f32; 4]; 4], v: [f32; 4]) -> [f32; 4] {
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            let mut acc = f32x4_mul(load4(m[0]), f32x4_splat(v[0]));
            acc = f32x4_add(acc, f32x4_mul(load4(m[1]), f32x4_splat(v[1])));
            acc = f32x4_add(acc, f32x4_mul(load4(m[2]), f32x4_splat(v[2])));
            acc = f32x4_add(acc, f32x4_mul(load4(m[3]), f32x4_splat(v[3])));
            store4(acc)
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
            [
                ((m[0][0] * v[0] + m[1][0] * v[1]) + m[2][0] * v[2]) + m[3][0] * v[3],
                ((m[0][1] * v[0] + m[1][1] * v[1]) + m[2][1] * v[2]) + m[3][1] * v[3],
                ((m[0][2] * v[0] + m[1][2] * v[1]) + m[2][2] * v[2]) + m[3][2] * v[3],
                ((m[0][3] * v[0] + m[1][3] * v[1]) + m[2][3] * v[2]) + m[3][3] * v[3],
            ]
        }
    }

    /// Column-major 4×4 matrix × 4×4 matrix product (`vmmul.q`).
    #[inline(always)]
    pub fn mat4_mul(a: [[f32; 4]; 4], b: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            let c0 = load4(a[0]);
            let c1 = load4(a[1]);
            let c2 = load4(a[2]);
            let c3 = load4(a[3]);
            let mut out = [[0.0f32; 4]; 4];
            for col in 0..4 {
                let mut acc = f32x4_mul(c0, f32x4_splat(b[col][0]));
                acc = f32x4_add(acc, f32x4_mul(c1, f32x4_splat(b[col][1])));
                acc = f32x4_add(acc, f32x4_mul(c2, f32x4_splat(b[col][2])));
                acc = f32x4_add(acc, f32x4_mul(c3, f32x4_splat(b[col][3])));
                out[col] = store4(acc);
            }
            out
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
            [
                mat4_mul_vec4(a, b[0]),
                mat4_mul_vec4(a, b[1]),
                mat4_mul_vec4(a, b[2]),
                mat4_mul_vec4(a, b[3]),
            ]
        }
    }
}
