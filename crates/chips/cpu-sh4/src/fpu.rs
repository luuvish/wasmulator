// SPDX-License-Identifier: MIT
//! Dual-bank `32 × 32-bit` Hitachi SH-4 FPU (`FR0..FR15` + `XF0..XF15`),
//! `FPSCR`, `FPUL`, double-precision paired `DR`/`XD` views, `FSCA`, `FSRRA`,
//! and `wasm32 simd128`-accelerated `FTRV`/`FIPR`.

use crate::fp_math::{
    add_f32, add_f64, div_f32, div_f64, f32_to_f64, f32_to_i32_trunc, f64_to_f32,
    f64_to_i32_trunc, fcmp_eq_f32, fcmp_eq_f64, fcmp_gt_f32, fcmp_gt_f64, fipr_simd, fsca_sincos,
    fsrra_f32, ftrv_simd, i32_to_f32, i32_to_f64, mul_f32, mul_f64, sqrt_f32, sqrt_f64, sub_f32,
    sub_f64, FpFlags, Sh4RoundMode,
};

/// SH-4 `FPSCR` bit definitions.
pub mod fpscr_bit {
    /// Rounding Mode mask (`00` = RN, `01` = RZ).
    pub const RM_MASK: u32 = 0x0000_0003;
    /// Sticky IEEE-754 exception flags (`V, Z, O, U, I` in bits `6..=2`).
    pub const FLAG_SHIFT: u32 = 2;
    pub const FLAG_MASK: u32 = 0x0000_007C;
    /// IEEE-754 trap enables (`V, Z, O, U, I` in bits `11..=7`).
    pub const ENABLE_SHIFT: u32 = 7;
    pub const ENABLE_MASK: u32 = 0x0000_0F80;
    /// IEEE-754 last-instruction cause (`E, V, Z, O, U, I` in bits `17..=12`).
    pub const CAUSE_SHIFT: u32 = 12;
    pub const CAUSE_MASK: u32 = 0x0003_F000;
    /// Denormalization mode (`1` = flush denormals to zero).
    pub const DN: u32 = 1 << 18;
    /// Precision mode (`0` = single precision, `1` = double precision).
    pub const PR: u32 = 1 << 19;
    /// `FMOV` transfer size (`0` = 32-bit, `1` = 64-bit pair).
    pub const SZ: u32 = 1 << 20;
    /// Floating-point register bank select (`0` = Bank 0 active, `1` = Bank 1 active).
    pub const FR: u32 = 1 << 21;
    /// Writable/valid `FPSCR` bitmask (`bits 21..=0`).
    pub const VALID_MASK: u32 = 0x003F_FFFF;
    /// Architectural SH-4 power-on reset value (`DN = 1`, `RM = 01` RZ).
    pub const RESET: u32 = 0x0004_0001;
}

/// Outcome of executing an FPU arithmetic/conversion/comparison operation.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum FpuExecOutcome {
    /// Operation completed normally.
    Ok,
    /// Comparison completed with new `SR.T` bit.
    Compare(bool),
    /// Enabled FPU IEEE-754 exception triggered (`EXPEVT = 0x120`).
    Trap,
}

/// Pure guest-only Hitachi SH-4 dual-bank FPU state.
///
/// `fr[0..16]` always holds the currently active foreground bank (`FR0..FR15`)
/// and `xf[0..16]` always holds the background matrix bank (`XF0..XF15`).
/// Whenever `FPSCR.FR` toggles (via `FRCHG` or `LDS`/`LDS.L` to `FPSCR`),
/// `fr` and `xf` are swapped in place.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FpuState {
    /// Foreground single-precision registers `FR0..FR15` (raw IEEE-754 `u32` bits).
    pub fr: [u32; 16],
    /// Background single-precision registers `XF0..XF15` / `XMTRX` (raw IEEE-754 `u32` bits).
    pub xf: [u32; 16],
    /// Floating-Point Status and Control Register (`FPSCR`).
    pub fpscr: u32,
    /// Floating-Point Communication Register (`FPUL`).
    pub fpul: u32,
}

impl Default for FpuState {
    fn default() -> Self {
        Self::new()
    }
}

impl FpuState {
    /// Construct deterministic SH-4 power-on reset FPU state (`FPSCR = 0x0004_0001`).
    pub const fn new() -> Self {
        Self {
            fr: [0; 16],
            xf: [0; 16],
            fpscr: fpscr_bit::RESET,
            fpul: 0,
        }
    }

    /// Reset all FPU registers to deterministic reset state.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Active rounding mode (`FPSCR.RM`).
    #[inline(always)]
    pub const fn round_mode(&self) -> Sh4RoundMode {
        Sh4RoundMode::from_fpscr(self.fpscr)
    }

    /// True if `FPSCR.DN == 1` (flush subnormals to signed zero).
    #[inline(always)]
    pub const fn dn(&self) -> bool {
        (self.fpscr & fpscr_bit::DN) != 0
    }

    /// True if `FPSCR.PR == 1` (double-precision mode).
    #[inline(always)]
    pub const fn pr(&self) -> bool {
        (self.fpscr & fpscr_bit::PR) != 0
    }

    /// True if `FPSCR.SZ == 1` (64-bit `FMOV` pair transfer mode).
    #[inline(always)]
    pub const fn sz(&self) -> bool {
        (self.fpscr & fpscr_bit::SZ) != 0
    }

    /// True if `FPSCR.FR == 1` (register banks swapped).
    #[inline(always)]
    pub const fn fr_bank(&self) -> bool {
        (self.fpscr & fpscr_bit::FR) != 0
    }

    /// Write `FPSCR`, automatically swapping `fr <-> xf` if `FPSCR.FR` flips.
    #[inline]
    pub fn set_fpscr(&mut self, val: u32) {
        let masked = val & fpscr_bit::VALID_MASK;
        if ((self.fpscr ^ masked) & fpscr_bit::FR) != 0 {
            core::mem::swap(&mut self.fr, &mut self.xf);
        }
        self.fpscr = masked;
    }

    /// Execute `FRCHG`: toggle `FPSCR.FR` and swap `FR0..15 <-> XF0..15`.
    #[inline]
    pub fn frchg(&mut self) {
        self.fpscr ^= fpscr_bit::FR;
        core::mem::swap(&mut self.fr, &mut self.xf);
    }

    /// Execute `FSCHG`: toggle `FPSCR.SZ`.
    #[inline]
    pub fn fschg(&mut self) {
        self.fpscr ^= fpscr_bit::SZ;
    }

    /// Read foreground single-precision register `FR[n]` as `f32`.
    #[inline(always)]
    pub const fn fr_f32(&self, n: usize) -> f32 {
        f32::from_bits(self.fr[n & 15])
    }

    /// Write foreground single-precision register `FR[n]` from `f32`.
    #[inline(always)]
    pub fn set_fr_f32(&mut self, n: usize, val: f32) {
        self.fr[n & 15] = val.to_bits();
    }

    /// Read background single-precision register `XF[n]` as `f32`.
    #[inline(always)]
    pub const fn xf_f32(&self, n: usize) -> f32 {
        f32::from_bits(self.xf[n & 15])
    }

    /// Write background single-precision register `XF[n]` from `f32`.
    #[inline(always)]
    pub fn set_xf_f32(&mut self, n: usize, val: f32) {
        self.xf[n & 15] = val.to_bits();
    }

    /// Read double-precision register `DR(even_idx)` as raw IEEE-754 `u64` bits.
    ///
    /// On SH-4, `DR(2k)` is `{FR(2k) [bits 63:32] | FR(2k+1) [bits 31:0]}`.
    #[inline(always)]
    pub const fn read_dr_bits(&self, idx: usize) -> u64 {
        let base = idx & 0xE;
        ((self.fr[base] as u64) << 32) | (self.fr[base + 1] as u64)
    }

    /// Write double-precision register `DR(even_idx)` from raw IEEE-754 `u64` bits.
    #[inline(always)]
    pub fn write_dr_bits(&mut self, idx: usize, bits: u64) {
        let base = idx & 0xE;
        self.fr[base] = (bits >> 32) as u32;
        self.fr[base + 1] = bits as u32;
    }

    /// Read background double-precision register `XD(even_idx)` as raw `u64` bits.
    #[inline(always)]
    pub const fn read_xd_bits(&self, idx: usize) -> u64 {
        let base = idx & 0xE;
        ((self.xf[base] as u64) << 32) | (self.xf[base + 1] as u64)
    }

    /// Write background double-precision register `XD(even_idx)` from raw `u64` bits.
    #[inline(always)]
    pub fn write_xd_bits(&mut self, idx: usize, bits: u64) {
        let base = idx & 0xE;
        self.xf[base] = (bits >> 32) as u32;
        self.xf[base + 1] = bits as u32;
    }

    /// Read 64-bit `FMOV` operand selected by 4-bit field `r` when `FPSCR.SZ == 1`:
    /// even `r` selects `DR(r)`, odd `r` selects `XD(r & !1)`.
    #[inline(always)]
    pub const fn read_pair64(&self, r: usize) -> u64 {
        if (r & 1) == 0 {
            self.read_dr_bits(r)
        } else {
            self.read_xd_bits(r)
        }
    }

    /// Write 64-bit `FMOV` operand selected by 4-bit field `r` when `FPSCR.SZ == 1`:
    /// even `r` selects `DR(r)`, odd `r` selects `XD(r & !1)`.
    #[inline(always)]
    pub fn write_pair64(&mut self, r: usize, bits: u64) {
        if (r & 1) == 0 {
            self.write_dr_bits(r, bits);
        } else {
            self.write_xd_bits(r, bits);
        }
    }

    /// Read the two 32-bit registers `(even, odd)` for a Little-Endian 64-bit `FMOV`
    /// (`FPSCR.SZ == 1`) memory transfer:
    /// - even `r`: `(FR[r & 0xE], FR[(r & 0xE) + 1])` -> stored to `(vaddr + 0, vaddr + 4)`
    /// - odd `r`: `(XF[r & 0xE], XF[(r & 0xE) + 1])` -> stored to `(vaddr + 0, vaddr + 4)`
    #[inline(always)]
    pub const fn read_fmov_pair(&self, r: usize) -> (u32, u32) {
        let base = r & 0xE;
        if (r & 1) == 0 {
            (self.fr[base], self.fr[base + 1])
        } else {
            (self.xf[base], self.xf[base + 1])
        }
    }

    /// Write the two 32-bit registers `(even, odd)` for a Little-Endian 64-bit `FMOV`
    /// (`FPSCR.SZ == 1`) memory transfer:
    /// - even `r`: `FR[r & 0xE] = w0` (`vaddr + 0`), `FR[(r & 0xE) + 1] = w1` (`vaddr + 4`)
    /// - odd `r`: `XF[r & 0xE] = w0` (`vaddr + 0`), `XF[(r & 0xE) + 1] = w1` (`vaddr + 4`)
    #[inline(always)]
    pub fn write_fmov_pair(&mut self, r: usize, even_word: u32, odd_word: u32) {
        let base = r & 0xE;
        if (r & 1) == 0 {
            self.fr[base] = even_word;
            self.fr[base + 1] = odd_word;
        } else {
            self.xf[base] = even_word;
            self.xf[base + 1] = odd_word;
        }
    }

    /// Update `FPSCR.Cause` and sticky `FPSCR.Flag` from `flags`.
    /// Returns `true` if an enabled FPU exception trap should fire (`EXPEVT = 0x120`).
    #[inline]
    fn commit_flags(&mut self, flags: FpFlags) -> bool {
        let raw = u32::from(flags.0) & 0x3F;
        self.fpscr = (self.fpscr & !fpscr_bit::CAUSE_MASK) | (raw << fpscr_bit::CAUSE_SHIFT);
        let enabled = (self.fpscr & fpscr_bit::ENABLE_MASK) >> fpscr_bit::ENABLE_SHIFT;
        let trap = ((raw & 0x1F) & enabled) != 0 || flags.contains(FpFlags::FPU_ERROR);
        if !trap {
            self.fpscr |= (raw & 0x1F) << fpscr_bit::FLAG_SHIFT;
        }
        trap
    }

    // ---- Arithmetic & Conversion Instructions ----

    /// `FADD FRm, FRn` (`PR = 0`) / `FADD DRm, DRn` (`PR = 1`).
    pub fn fadd(&mut self, n: usize, m: usize) -> FpuExecOutcome {
        let mode = self.round_mode();
        let dn = self.dn();
        if !self.pr() {
            let (res, flags) = add_f32(self.fr[n & 15], self.fr[m & 15], mode, dn);
            if self.commit_flags(flags) {
                return FpuExecOutcome::Trap;
            }
            self.fr[n & 15] = res;
        } else {
            let (res, flags) = add_f64(self.read_dr_bits(n), self.read_dr_bits(m), mode, dn);
            if self.commit_flags(flags) {
                return FpuExecOutcome::Trap;
            }
            self.write_dr_bits(n, res);
        }
        FpuExecOutcome::Ok
    }

    /// `FSUB FRm, FRn` (`PR = 0`) / `FSUB DRm, DRn` (`PR = 1`).
    pub fn fsub(&mut self, n: usize, m: usize) -> FpuExecOutcome {
        let mode = self.round_mode();
        let dn = self.dn();
        if !self.pr() {
            let (res, flags) = sub_f32(self.fr[n & 15], self.fr[m & 15], mode, dn);
            if self.commit_flags(flags) {
                return FpuExecOutcome::Trap;
            }
            self.fr[n & 15] = res;
        } else {
            let (res, flags) = sub_f64(self.read_dr_bits(n), self.read_dr_bits(m), mode, dn);
            if self.commit_flags(flags) {
                return FpuExecOutcome::Trap;
            }
            self.write_dr_bits(n, res);
        }
        FpuExecOutcome::Ok
    }

    /// `FMUL FRm, FRn` (`PR = 0`) / `FMUL DRm, DRn` (`PR = 1`).
    pub fn fmul(&mut self, n: usize, m: usize) -> FpuExecOutcome {
        let mode = self.round_mode();
        let dn = self.dn();
        if !self.pr() {
            let (res, flags) = mul_f32(self.fr[n & 15], self.fr[m & 15], mode, dn);
            if self.commit_flags(flags) {
                return FpuExecOutcome::Trap;
            }
            self.fr[n & 15] = res;
        } else {
            let (res, flags) = mul_f64(self.read_dr_bits(n), self.read_dr_bits(m), mode, dn);
            if self.commit_flags(flags) {
                return FpuExecOutcome::Trap;
            }
            self.write_dr_bits(n, res);
        }
        FpuExecOutcome::Ok
    }

    /// `FDIV FRm, FRn` (`PR = 0`) / `FDIV DRm, DRn` (`PR = 1`).
    pub fn fdiv(&mut self, n: usize, m: usize) -> FpuExecOutcome {
        let mode = self.round_mode();
        let dn = self.dn();
        if !self.pr() {
            let (res, flags) = div_f32(self.fr[n & 15], self.fr[m & 15], mode, dn);
            if self.commit_flags(flags) {
                return FpuExecOutcome::Trap;
            }
            self.fr[n & 15] = res;
        } else {
            let (res, flags) = div_f64(self.read_dr_bits(n), self.read_dr_bits(m), mode, dn);
            if self.commit_flags(flags) {
                return FpuExecOutcome::Trap;
            }
            self.write_dr_bits(n, res);
        }
        FpuExecOutcome::Ok
    }

    /// `FMAC FR0, FRm, FRn`: `FRn = FR0 * FRm + FRn` (single precision).
    pub fn fmac(&mut self, n: usize, m: usize) -> FpuExecOutcome {
        let mode = self.round_mode();
        let dn = self.dn();
        let (prod, f1) = mul_f32(self.fr[0], self.fr[m & 15], mode, dn);
        let (res, f2) = add_f32(prod, self.fr[n & 15], mode, dn);
        let combined = FpFlags(f1.0 | f2.0);
        if self.commit_flags(combined) {
            return FpuExecOutcome::Trap;
        }
        self.fr[n & 15] = res;
        FpuExecOutcome::Ok
    }

    /// `FSQRT FRn` (`PR = 0`) / `FSQRT DRn` (`PR = 1`).
    pub fn fsqrt(&mut self, n: usize) -> FpuExecOutcome {
        let mode = self.round_mode();
        let dn = self.dn();
        if !self.pr() {
            let (res, flags) = sqrt_f32(self.fr[n & 15], mode, dn);
            if self.commit_flags(flags) {
                return FpuExecOutcome::Trap;
            }
            self.fr[n & 15] = res;
        } else {
            let (res, flags) = sqrt_f64(self.read_dr_bits(n), mode, dn);
            if self.commit_flags(flags) {
                return FpuExecOutcome::Trap;
            }
            self.write_dr_bits(n, res);
        }
        FpuExecOutcome::Ok
    }

    /// `FABS FRn` (`PR = 0`) / `FABS DRn` (`PR = 1`): pure sign bit clear, never traps.
    #[inline]
    pub fn fabs(&mut self, n: usize) {
        let idx = if self.pr() { n & 0xE } else { n & 15 };
        self.fr[idx] &= 0x7FFF_FFFF;
    }

    /// `FNEG FRn` (`PR = 0`) / `FNEG DRn` (`PR = 1`): pure sign bit flip, never traps.
    #[inline]
    pub fn fneg(&mut self, n: usize) {
        let idx = if self.pr() { n & 0xE } else { n & 15 };
        self.fr[idx] ^= 0x8000_0000;
    }

    /// `FCMP/EQ FRm, FRn` (`PR = 0`) / `FCMP/EQ DRm, DRn` (`PR = 1`).
    pub fn fcmp_eq(&mut self, n: usize, m: usize) -> FpuExecOutcome {
        let dn = self.dn();
        let (t, flags) = if !self.pr() {
            fcmp_eq_f32(self.fr[n & 15], self.fr[m & 15], dn)
        } else {
            fcmp_eq_f64(self.read_dr_bits(n), self.read_dr_bits(m), dn)
        };
        if self.commit_flags(flags) {
            return FpuExecOutcome::Trap;
        }
        FpuExecOutcome::Compare(t)
    }

    /// `FCMP/GT FRm, FRn` (`PR = 0`) / `FCMP/GT DRm, DRn` (`PR = 1`): `FRn > FRm`.
    pub fn fcmp_gt(&mut self, n: usize, m: usize) -> FpuExecOutcome {
        let dn = self.dn();
        let (t, flags) = if !self.pr() {
            fcmp_gt_f32(self.fr[n & 15], self.fr[m & 15], dn)
        } else {
            fcmp_gt_f64(self.read_dr_bits(n), self.read_dr_bits(m), dn)
        };
        if self.commit_flags(flags) {
            return FpuExecOutcome::Trap;
        }
        FpuExecOutcome::Compare(t)
    }

    /// `FCNVDS DRm, FPUL`: convert `f64` in `DRm` -> `f32` in `FPUL`.
    pub fn fcnvds(&mut self, m: usize) -> FpuExecOutcome {
        let mode = self.round_mode();
        let dn = self.dn();
        let (res, flags) = f64_to_f32(self.read_dr_bits(m), mode, dn);
        if self.commit_flags(flags) {
            return FpuExecOutcome::Trap;
        }
        self.fpul = res;
        FpuExecOutcome::Ok
    }

    /// `FCNVSD FPUL, DRn`: convert `f32` in `FPUL` -> `f64` in `DRn`.
    pub fn fcnvsd(&mut self, n: usize) -> FpuExecOutcome {
        let dn = self.dn();
        let (res, flags) = f32_to_f64(self.fpul, dn);
        if self.commit_flags(flags) {
            return FpuExecOutcome::Trap;
        }
        self.write_dr_bits(n, res);
        FpuExecOutcome::Ok
    }

    /// `FLOAT FPUL, FRn` (`PR = 0`) / `FLOAT FPUL, DRn` (`PR = 1`).
    pub fn float_op(&mut self, n: usize) -> FpuExecOutcome {
        let val = self.fpul as i32;
        if !self.pr() {
            let (res, flags) = i32_to_f32(val, self.round_mode());
            if self.commit_flags(flags) {
                return FpuExecOutcome::Trap;
            }
            self.fr[n & 15] = res;
        } else {
            let (res, flags) = i32_to_f64(val);
            if self.commit_flags(flags) {
                return FpuExecOutcome::Trap;
            }
            self.write_dr_bits(n, res);
        }
        FpuExecOutcome::Ok
    }

    /// `FTRC FRm, FPUL` (`PR = 0`) / `FTRC DRm, FPUL` (`PR = 1`).
    pub fn ftrc(&mut self, m: usize) -> FpuExecOutcome {
        let dn = self.dn();
        let (res, flags) = if !self.pr() {
            f32_to_i32_trunc(self.fr[m & 15], dn)
        } else {
            f64_to_i32_trunc(self.read_dr_bits(m), dn)
        };
        if self.commit_flags(flags) {
            return FpuExecOutcome::Trap;
        }
        self.fpul = res as u32;
        FpuExecOutcome::Ok
    }

    /// `FLDI0 FRn`: load `+0.0` (`0x0000_0000`) into `FR[n]`.
    #[inline]
    pub fn fldi0(&mut self, n: usize) {
        self.fr[n & 15] = 0x0000_0000;
    }

    /// `FLDI1 FRn`: load `+1.0` (`0x3F80_0000`) into `FR[n]`.
    #[inline]
    pub fn fldi1(&mut self, n: usize) {
        self.fr[n & 15] = 0x3F80_0000;
    }

    /// `FLDS FRm, FPUL`: bitwise 32-bit copy `FR[m] -> FPUL`.
    #[inline]
    pub fn flds(&mut self, m: usize) {
        self.fpul = self.fr[m & 15];
    }

    /// `FSTS FPUL, FRn`: bitwise 32-bit copy `FPUL -> FR[n]`.
    #[inline]
    pub fn fsts(&mut self, n: usize) {
        self.fr[n & 15] = self.fpul;
    }

    /// `FMOV FRm, FRn` (`SZ = 0`) / `FMOV DRm/XDm, DRn/XDn` (`SZ = 1`).
    #[inline]
    pub fn fmov_reg(&mut self, n: usize, m: usize) {
        if !self.sz() {
            self.fr[n & 15] = self.fr[m & 15];
        } else {
            let v = self.read_pair64(m);
            self.write_pair64(n, v);
        }
    }

    /// `FSCA FPUL, DRn`: `FR[n] = sin(angle)`, `FR[n+1] = cos(angle)`.
    #[inline]
    pub fn fsca(&mut self, even_n: usize) {
        let base = even_n & 0xE;
        let (s, c) = fsca_sincos(self.fpul);
        self.fr[base] = s;
        self.fr[base + 1] = c;
    }

    /// `FSRRA FRn`: `FR[n] = 1.0 / sqrt(FR[n])`.
    #[inline]
    pub fn fsrra(&mut self, n: usize) {
        let idx = n & 15;
        self.fr[idx] = fsrra_f32(self.fr[idx], self.dn());
    }

    /// `FIPR FVm, FVn`: 4D dot product stored into `FR[4*n + 3]` using `wasm32 simd128`
    /// when available and bit-identical portable scalar fallback otherwise.
    #[inline]
    pub fn fipr(&mut self, fv_n: usize, fv_m: usize) {
        let bn = (fv_n & 3) * 4;
        let bm = (fv_m & 3) * 4;
        let a = [self.fr[bm], self.fr[bm + 1], self.fr[bm + 2], self.fr[bm + 3]];
        let b = [self.fr[bn], self.fr[bn + 1], self.fr[bn + 2], self.fr[bn + 3]];
        self.fr[bn + 3] = fipr_simd(a, b, self.dn());
    }

    /// `FTRV XMTRX, FVn`: column-major `4×4` matrix (`XF0..XF15`) × `FVn` (`FR[4n..4n+4]`)
    /// using `wasm32 simd128` when available and bit-identical scalar fallback otherwise.
    #[inline]
    pub fn ftrv(&mut self, fv_n: usize) {
        let bn = (fv_n & 3) * 4;
        let v = [self.fr[bn], self.fr[bn + 1], self.fr[bn + 2], self.fr[bn + 3]];
        let out = ftrv_simd(&self.xf, v, self.dn());
        self.fr[bn] = out[0];
        self.fr[bn + 1] = out[1];
        self.fr[bn + 2] = out[2];
        self.fr[bn + 3] = out[3];
    }
}
