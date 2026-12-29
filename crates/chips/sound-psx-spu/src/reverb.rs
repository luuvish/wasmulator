// SPDX-License-Identifier: MIT
//! Clean-room PS1 / PSX SPU Hardware Reverb Engine (`0x1F80_1DC0..=0x1F80_1DFE`).
//!
//! Implements the full 22,050 Hz PlayStation 1 SPU reverb processor:
//! - All 32 hardware reverb registers (`dAPF1..=vRIN`)
//! - 39-tap symmetric half-band FIR downsampling (`44.1 kHz -> 22.05 kHz`) and upsampling
//!   (`22.05 kHz -> 44.1 kHz`)
//! - `mBASE..0x7FFFF` Sound RAM ring-buffer addressing with exact wraparound and `SPUCNT.bit7`
//!   Reverb Master Write Enable gating
//! - Same-side reflection, different-side reflection, 4-tap early-echo comb filters, and 2-stage
//!   all-pass late-reverb filters with `IRQ9` address checks on every RAM access.

use alloc::vec;
use alloc::vec::Vec;

use crate::SPU_RAM_BYTES;

/// Half-band 39-tap symmetric PS1 SPU reverb FIR filter odd-offset coefficients (center tap = `0x4000`).
///
/// Ordered from distance `d = 1` (nearest center) to `d = 19` (outermost).
/// Total DC gain: `2 * sum(REVERB_FIR_ODD) + 0x4000 = 0x7FFE` (`~1.000`).
pub const REVERB_FIR_ODD: [i32; 10] = [
    0x2806, -0x0B90, 0x0534, -0x0268, 0x010A, -0x0067, 0x0023, -0x000A, 0x0002, -0x0001,
];

/// Power-of-2 ring size for the 39-sample 44.1 kHz FIR input history (`>= 39`).
const IN_HIST_LEN: usize = 64;
const IN_HIST_MASK: usize = IN_HIST_LEN - 1;

/// Power-of-2 ring size for the 20-sample 22.05 kHz FIR output history (`>= 20`).
const OUT_HIST_LEN: usize = 32;
const OUT_HIST_MASK: usize = OUT_HIST_LEN - 1;

/// All 32 16-bit PSX SPU hardware reverb registers (`0x1F80_1DC0..=0x1F80_1DFE`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ReverbRegs {
    /// `0x1F80_1DC0`: Reverb APF Offset 1 (×8 bytes).
    pub d_apf1: u16,
    /// `0x1F80_1DC2`: Reverb APF Offset 2 (×8 bytes).
    pub d_apf2: u16,
    /// `0x1F80_1DC4`: Reverb Reflection Volume 1 (`vIIR`).
    pub v_iir: i16,
    /// `0x1F80_1DC6`: Reverb Comb Volume 1 (`vCOMB1`).
    pub v_comb1: i16,
    /// `0x1F80_1DC8`: Reverb Comb Volume 2 (`vCOMB2`).
    pub v_comb2: i16,
    /// `0x1F80_1DCA`: Reverb Comb Volume 3 (`vCOMB3`).
    pub v_comb3: i16,
    /// `0x1F80_1DCC`: Reverb Comb Volume 4 (`vCOMB4`).
    pub v_comb4: i16,
    /// `0x1F80_1DCE`: Reverb Reflection Volume 2 (`vWALL`).
    pub v_wall: i16,
    /// `0x1F80_1DD0`: Reverb APF Volume 1 (`vAPF1`).
    pub v_apf1: i16,
    /// `0x1F80_1DD2`: Reverb APF Volume 2 (`vAPF2`).
    pub v_apf2: i16,
    /// `0x1F80_1DD4`: Reverb Same Side Reflection Address 1 Left (×8 bytes).
    pub m_lsame: u16,
    /// `0x1F80_1DD6`: Reverb Same Side Reflection Address 1 Right (×8 bytes).
    pub m_rsame: u16,
    /// `0x1F80_1DD8`: Reverb Comb Address 1 Left (×8 bytes).
    pub m_lcomb1: u16,
    /// `0x1F80_1DDA`: Reverb Comb Address 1 Right (×8 bytes).
    pub m_rcomb1: u16,
    /// `0x1F80_1DDC`: Reverb Comb Address 2 Left (×8 bytes).
    pub m_lcomb2: u16,
    /// `0x1F80_1DDE`: Reverb Comb Address 2 Right (×8 bytes).
    pub m_rcomb2: u16,
    /// `0x1F80_1DE0`: Reverb Same Side Reflection Address 2 Left (×8 bytes).
    pub d_lsame: u16,
    /// `0x1F80_1DE2`: Reverb Same Side Reflection Address 2 Right (×8 bytes).
    pub d_rsame: u16,
    /// `0x1F80_1DE4`: Reverb Different Side Reflection Address 1 Left (×8 bytes).
    pub m_ldiff: u16,
    /// `0x1F80_1DE6`: Reverb Different Side Reflection Address 1 Right (×8 bytes).
    pub m_rdiff: u16,
    /// `0x1F80_1DE8`: Reverb Comb Address 3 Left (×8 bytes).
    pub m_lcomb3: u16,
    /// `0x1F80_1DEA`: Reverb Comb Address 3 Right (×8 bytes).
    pub m_rcomb3: u16,
    /// `0x1F80_1DEC`: Reverb Comb Address 4 Left (×8 bytes).
    pub m_lcomb4: u16,
    /// `0x1F80_1DEE`: Reverb Comb Address 4 Right (×8 bytes).
    pub m_rcomb4: u16,
    /// `0x1F80_1DF0`: Reverb Different Side Reflection Address 2 Left (×8 bytes).
    pub d_ldiff: u16,
    /// `0x1F80_1DF2`: Reverb Different Side Reflection Address 2 Right (×8 bytes).
    pub d_rdiff: u16,
    /// `0x1F80_1DF4`: Reverb APF Address 1 Left (×8 bytes).
    pub m_lapf1: u16,
    /// `0x1F80_1DF6`: Reverb APF Address 1 Right (×8 bytes).
    pub m_rapf1: u16,
    /// `0x1F80_1DF8`: Reverb APF Address 2 Left (×8 bytes).
    pub m_lapf2: u16,
    /// `0x1F80_1DFA`: Reverb APF Address 2 Right (×8 bytes).
    pub m_rapf2: u16,
    /// `0x1F80_1DFC`: Reverb Input Volume Left (`vLIN`).
    pub v_lin: i16,
    /// `0x1F80_1DFE`: Reverb Input Volume Right (`vRIN`).
    pub v_rin: i16,
}

impl ReverbRegs {
    /// Reads one of the 32 reverb registers by index `0..32` (`(offset - 0x1C0) >> 1`).
    pub fn read_index(&self, idx: usize) -> u16 {
        match idx {
            0 => self.d_apf1,
            1 => self.d_apf2,
            2 => self.v_iir as u16,
            3 => self.v_comb1 as u16,
            4 => self.v_comb2 as u16,
            5 => self.v_comb3 as u16,
            6 => self.v_comb4 as u16,
            7 => self.v_wall as u16,
            8 => self.v_apf1 as u16,
            9 => self.v_apf2 as u16,
            10 => self.m_lsame,
            11 => self.m_rsame,
            12 => self.m_lcomb1,
            13 => self.m_rcomb1,
            14 => self.m_lcomb2,
            15 => self.m_rcomb2,
            16 => self.d_lsame,
            17 => self.d_rsame,
            18 => self.m_ldiff,
            19 => self.m_rdiff,
            20 => self.m_lcomb3,
            21 => self.m_rcomb3,
            22 => self.m_lcomb4,
            23 => self.m_rcomb4,
            24 => self.d_ldiff,
            25 => self.d_rdiff,
            26 => self.m_lapf1,
            27 => self.m_rapf1,
            28 => self.m_lapf2,
            29 => self.m_rapf2,
            30 => self.v_lin as u16,
            31 => self.v_rin as u16,
            _ => 0,
        }
    }

    /// Writes one of the 32 reverb registers by index `0..32` (`(offset - 0x1C0) >> 1`).
    pub fn write_index(&mut self, idx: usize, val: u16) {
        match idx {
            0 => self.d_apf1 = val,
            1 => self.d_apf2 = val,
            2 => self.v_iir = val as i16,
            3 => self.v_comb1 = val as i16,
            4 => self.v_comb2 = val as i16,
            5 => self.v_comb3 = val as i16,
            6 => self.v_comb4 = val as i16,
            7 => self.v_wall = val as i16,
            8 => self.v_apf1 = val as i16,
            9 => self.v_apf2 = val as i16,
            10 => self.m_lsame = val,
            11 => self.m_rsame = val,
            12 => self.m_lcomb1 = val,
            13 => self.m_rcomb1 = val,
            14 => self.m_lcomb2 = val,
            15 => self.m_rcomb2 = val,
            16 => self.d_lsame = val,
            17 => self.d_rsame = val,
            18 => self.m_ldiff = val,
            19 => self.m_rdiff = val,
            20 => self.m_lcomb3 = val,
            21 => self.m_rcomb3 = val,
            22 => self.m_lcomb4 = val,
            23 => self.m_rcomb4 = val,
            24 => self.d_ldiff = val,
            25 => self.d_rdiff = val,
            26 => self.m_lapf1 = val,
            27 => self.m_rapf1 = val,
            28 => self.m_lapf2 = val,
            29 => self.m_rapf2 = val,
            30 => self.v_lin = val as i16,
            31 => self.v_rin = val as i16,
            _ => {}
        }
    }
}

/// Complete stateful PS1 SPU hardware reverb processor.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ReverbEngine {
    pub regs: ReverbRegs,
    /// `0x1F80_1DA2`: Reverb work area base register (in 8-byte units).
    pub mbase_reg: u16,
    /// Current ring-buffer byte cursor inside `[mbase_bytes, SPU_RAM_BYTES)`.
    pub cur_addr: u32,
    /// Alternating 44.1 kHz half-rate phase (`false` = even / compute 22.05 kHz cycle, `true` = odd / interpolate).
    pub half_rate_phase: bool,
    /// 44.1 kHz input FIR ring buffer (Left, length 64).
    in_hist_l: Vec<i16>,
    /// 44.1 kHz input FIR ring buffer (Right, length 64).
    in_hist_r: Vec<i16>,
    in_pos: usize,
    /// 22.05 kHz output FIR ring buffer (Left, length 32).
    out_hist_l: Vec<i16>,
    /// 22.05 kHz output FIR ring buffer (Right, length 32).
    out_hist_r: Vec<i16>,
    out_pos: usize,
}

impl Default for ReverbEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl ReverbEngine {
    /// Creates a cleared reverb engine with zeroed registers and FIR delay lines.
    pub fn new() -> Self {
        Self {
            regs: ReverbRegs::default(),
            mbase_reg: 0,
            cur_addr: 0,
            half_rate_phase: false,
            in_hist_l: vec![0i16; IN_HIST_LEN],
            in_hist_r: vec![0i16; IN_HIST_LEN],
            in_pos: 0,
            out_hist_l: vec![0i16; OUT_HIST_LEN],
            out_hist_r: vec![0i16; OUT_HIST_LEN],
            out_pos: 0,
        }
    }

    /// Resets reverb state to power-on defaults.
    pub fn reset(&mut self) {
        self.regs = ReverbRegs::default();
        self.mbase_reg = 0;
        self.cur_addr = 0;
        self.half_rate_phase = false;
        self.in_hist_l.fill(0);
        self.in_hist_r.fill(0);
        self.in_pos = 0;
        self.out_hist_l.fill(0);
        self.out_hist_r.fill(0);
        self.out_pos = 0;
    }

    /// Writes `mBASE` (`0x1F80_1DA2`) and reloads the active buffer pointer to `mbase_bytes`.
    #[inline]
    pub fn set_mbase(&mut self, val: u16) {
        self.mbase_reg = val;
        self.cur_addr = self.mbase_bytes();
    }

    /// Returns the reverb work area start byte address (`(mbase_reg << 3) & 0x7FFFF`).
    #[inline]
    pub const fn mbase_bytes(&self) -> u32 {
        ((self.mbase_reg as u32) << 3) & ((SPU_RAM_BYTES as u32) - 1)
    }

    /// Resolves a signed byte offset relative to `self.cur_addr` wrapped cleanly inside
    /// `[mbase_bytes, SPU_RAM_BYTES)`.
    #[inline]
    pub fn wrap_addr(&self, offset_bytes: i32) -> u32 {
        let base = self.mbase_bytes();
        let area = (SPU_RAM_BYTES as u32) - base;
        let cur_rel = self.cur_addr.saturating_sub(base) % area;
        let rel = i64::from(cur_rel) + i64::from(offset_bytes);
        let wrapped = rel.rem_euclid(i64::from(area)) as u32;
        (base + wrapped) & ((SPU_RAM_BYTES as u32) - 2)
    }

    /// Validates internal ring buffer lengths after deserializing a SaveState.
    pub fn is_valid(&self) -> bool {
        self.in_hist_l.len() == IN_HIST_LEN
            && self.in_hist_r.len() == IN_HIST_LEN
            && self.out_hist_l.len() == OUT_HIST_LEN
            && self.out_hist_r.len() == OUT_HIST_LEN
            && self.in_pos < IN_HIST_LEN
            && self.out_pos < OUT_HIST_LEN
            && (self.cur_addr as usize) < SPU_RAM_BYTES
    }

    #[inline]
    fn mul_q15(a: i32, b: i16) -> i32 {
        (a * i32::from(b)) >> 15
    }

    #[inline]
    fn clamp_i16(x: i32) -> i16 {
        x.clamp(i16::MIN as i32, i16::MAX as i32) as i16
    }

    #[inline]
    fn downsample_fir(hist: &[i16], latest_pos: usize) -> i16 {
        // Center sample is 19 samples behind latest_pos.
        let center = latest_pos.wrapping_sub(19) & IN_HIST_MASK;
        let mut acc = i32::from(hist[center]) * 0x4000;
        for (k, &coeff) in REVERB_FIR_ODD.iter().enumerate() {
            let d = 2 * k + 1; // 1, 3, 5, ..., 19
            let p_plus = center.wrapping_add(d) & IN_HIST_MASK;
            let p_minus = center.wrapping_sub(d) & IN_HIST_MASK;
            acc += coeff * (i32::from(hist[p_plus]) + i32::from(hist[p_minus]));
        }
        Self::clamp_i16(acc >> 15)
    }

    #[inline]
    fn upsample_fir_even(hist: &[i16], latest_pos: usize) -> i16 {
        // Half-band FIR even phase: only center tap (2 * 0x4000 / 0x8000 = 1.0) is non-zero!
        let center = latest_pos.wrapping_sub(10) & OUT_HIST_MASK;
        hist[center]
    }

    #[inline]
    fn upsample_fir_odd(hist: &[i16], latest_pos: usize) -> i16 {
        // Half-band FIR odd phase: 10 symmetric pairs at half-sample offsets (+/-0.5 .. +/-9.5).
        let right0 = latest_pos.wrapping_sub(9) & OUT_HIST_MASK;
        let left0 = latest_pos.wrapping_sub(10) & OUT_HIST_MASK;
        let mut acc = 0i32;
        for (k, &coeff) in REVERB_FIR_ODD.iter().enumerate() {
            let p_right = right0.wrapping_add(k) & OUT_HIST_MASK;
            let p_left = left0.wrapping_sub(k) & OUT_HIST_MASK;
            acc += coeff * (i32::from(hist[p_right]) + i32::from(hist[p_left]));
        }
        // Zero-stuffed 2x gain turns >> 15 into >> 14.
        Self::clamp_i16(acc >> 14)
    }

    /// Bit-exact fast path for [`ReverbEngine::tick`] when all 32 reverb registers are zero,
    /// `master_write_enable == false`, and `IRQ9` is disabled.
    #[inline]
    pub(crate) fn tick_zero_regs(&mut self, in_l: i16, in_r: i16, ram: &[u8]) -> (i16, i16) {
        self.in_pos = (self.in_pos + 1) & IN_HIST_MASK;
        self.in_hist_l[self.in_pos] = in_l;
        self.in_hist_r[self.in_pos] = in_r;

        if !self.half_rate_phase {
            self.half_rate_phase = true;
            let base = self.mbase_bytes();
            let area = (SPU_RAM_BYTES as u32) - base;
            let cur_rel = if base == 0 {
                self.cur_addr & ((SPU_RAM_BYTES as u32) - 1)
            } else {
                self.cur_addr.saturating_sub(base) % area
            };
            let addr = ((base + cur_rel) & ((SPU_RAM_BYTES as u32) - 2)) as usize;
            let val = i16::from_le_bytes([ram[addr], ram[addr + 1]]);

            let next_addr = self.cur_addr + 2;
            self.cur_addr = if (next_addr as usize) >= SPU_RAM_BYTES {
                base
            } else {
                next_addr
            };

            self.out_pos = (self.out_pos + 1) & OUT_HIST_MASK;
            self.out_hist_l[self.out_pos] = val;
            self.out_hist_r[self.out_pos] = val;

            (
                Self::upsample_fir_even(&self.out_hist_l, self.out_pos),
                Self::upsample_fir_even(&self.out_hist_r, self.out_pos),
            )
        } else {
            self.half_rate_phase = false;
            (
                Self::upsample_fir_odd(&self.out_hist_l, self.out_pos),
                Self::upsample_fir_odd(&self.out_hist_r, self.out_pos),
            )
        }
    }

    /// Processes one 44.1 kHz stereo tick through the PSX hardware reverb engine.
    ///
    /// Accesses `ram` directly in-place and invokes static-dispatch `on_ram_access(addr)` on every
    /// Sound RAM read/write so `PsxSpu` can trigger `IRQ9` with zero `dyn` overhead and zero heap
    /// allocations.
    #[inline]
    pub fn tick<F>(
        &mut self,
        in_l: i16,
        in_r: i16,
        master_write_enable: bool,
        ram: &mut [u8],
        mut on_ram_access: F,
    ) -> (i16, i16)
    where
        F: FnMut(u32),
    {
        self.in_pos = (self.in_pos + 1) & IN_HIST_MASK;
        self.in_hist_l[self.in_pos] = in_l;
        self.in_hist_r[self.in_pos] = in_r;

        if !self.half_rate_phase {
            self.half_rate_phase = true;

            let lin_22k = Self::downsample_fir(&self.in_hist_l, self.in_pos);
            let rin_22k = Self::downsample_fir(&self.in_hist_r, self.in_pos);

            let lin = Self::mul_q15(i32::from(lin_22k), self.regs.v_lin);
            let rin = Self::mul_q15(i32::from(rin_22k), self.regs.v_rin);

            let base = self.mbase_bytes();
            let area = (SPU_RAM_BYTES as u32) - base;
            let cur_rel = if base == 0 {
                self.cur_addr & ((SPU_RAM_BYTES as u32) - 1)
            } else {
                self.cur_addr.saturating_sub(base) % area
            };
            let wrap = |offset_bytes: i32| -> u32 {
                if base == 0 {
                    cur_rel.wrapping_add(offset_bytes as u32) & ((SPU_RAM_BYTES as u32) - 2)
                } else {
                    let area_i = area as i32;
                    let mut rel = (cur_rel as i32) + offset_bytes;
                    if rel < 0 {
                        rel += area_i;
                        if rel < 0 {
                            rel = rel.rem_euclid(area_i);
                        }
                    } else if rel >= area_i {
                        rel -= area_i;
                        if rel >= area_i {
                            rel %= area_i;
                        }
                    }
                    (base + (rel as u32)) & ((SPU_RAM_BYTES as u32) - 2)
                }
            };

            let rev_read = |ram: &[u8], on_access: &mut F, offset_bytes: i32| -> i32 {
                let addr = wrap(offset_bytes);
                on_access(addr);
                let a = addr as usize;
                i32::from(i16::from_le_bytes([ram[a], ram[a + 1]]))
            };
            let rev_write = |ram: &mut [u8], on_access: &mut F, offset_bytes: i32, val: i16| {
                if master_write_enable {
                    let addr = wrap(offset_bytes);
                    on_access(addr);
                    let a = addr as usize;
                    let bytes = val.to_le_bytes();
                    ram[a] = bytes[0];
                    ram[a + 1] = bytes[1];
                }
            };

            // 1. Same-Side Reflection (Left -> Left, Right -> Right).
            let m_lsame = i32::from(self.regs.m_lsame) << 3;
            let d_lsame = i32::from(self.regs.d_lsame) << 3;
            let prev_lsame = rev_read(ram, &mut on_ram_access, m_lsame - 2);
            let lsame_val = Self::clamp_i16(
                Self::mul_q15(
                    lin + Self::mul_q15(
                        rev_read(ram, &mut on_ram_access, d_lsame),
                        self.regs.v_wall,
                    ) - prev_lsame,
                    self.regs.v_iir,
                ) + prev_lsame,
            );
            rev_write(ram, &mut on_ram_access, m_lsame, lsame_val);

            let m_rsame = i32::from(self.regs.m_rsame) << 3;
            let d_rsame = i32::from(self.regs.d_rsame) << 3;
            let prev_rsame = rev_read(ram, &mut on_ram_access, m_rsame - 2);
            let rsame_val = Self::clamp_i16(
                Self::mul_q15(
                    rin + Self::mul_q15(
                        rev_read(ram, &mut on_ram_access, d_rsame),
                        self.regs.v_wall,
                    ) - prev_rsame,
                    self.regs.v_iir,
                ) + prev_rsame,
            );
            rev_write(ram, &mut on_ram_access, m_rsame, rsame_val);

            // 2. Different-Side Reflection (Left reads dRDIFF, Right reads dLDIFF).
            let m_ldiff = i32::from(self.regs.m_ldiff) << 3;
            let d_rdiff = i32::from(self.regs.d_rdiff) << 3;
            let prev_ldiff = rev_read(ram, &mut on_ram_access, m_ldiff - 2);
            let ldiff_val = Self::clamp_i16(
                Self::mul_q15(
                    lin + Self::mul_q15(
                        rev_read(ram, &mut on_ram_access, d_rdiff),
                        self.regs.v_wall,
                    ) - prev_ldiff,
                    self.regs.v_iir,
                ) + prev_ldiff,
            );
            rev_write(ram, &mut on_ram_access, m_ldiff, ldiff_val);

            let m_rdiff = i32::from(self.regs.m_rdiff) << 3;
            let d_ldiff = i32::from(self.regs.d_ldiff) << 3;
            let prev_rdiff = rev_read(ram, &mut on_ram_access, m_rdiff - 2);
            let rdiff_val = Self::clamp_i16(
                Self::mul_q15(
                    rin + Self::mul_q15(
                        rev_read(ram, &mut on_ram_access, d_ldiff),
                        self.regs.v_wall,
                    ) - prev_rdiff,
                    self.regs.v_iir,
                ) + prev_rdiff,
            );
            rev_write(ram, &mut on_ram_access, m_rdiff, rdiff_val);

            // 3. Early Echo (4-tap Comb Filters).
            let mut lout = Self::mul_q15(
                rev_read(ram, &mut on_ram_access, i32::from(self.regs.m_lcomb1) << 3),
                self.regs.v_comb1,
            ) + Self::mul_q15(
                rev_read(ram, &mut on_ram_access, i32::from(self.regs.m_lcomb2) << 3),
                self.regs.v_comb2,
            ) + Self::mul_q15(
                rev_read(ram, &mut on_ram_access, i32::from(self.regs.m_lcomb3) << 3),
                self.regs.v_comb3,
            ) + Self::mul_q15(
                rev_read(ram, &mut on_ram_access, i32::from(self.regs.m_lcomb4) << 3),
                self.regs.v_comb4,
            );
            let mut rout = Self::mul_q15(
                rev_read(ram, &mut on_ram_access, i32::from(self.regs.m_rcomb1) << 3),
                self.regs.v_comb1,
            ) + Self::mul_q15(
                rev_read(ram, &mut on_ram_access, i32::from(self.regs.m_rcomb2) << 3),
                self.regs.v_comb2,
            ) + Self::mul_q15(
                rev_read(ram, &mut on_ram_access, i32::from(self.regs.m_rcomb3) << 3),
                self.regs.v_comb3,
            ) + Self::mul_q15(
                rev_read(ram, &mut on_ram_access, i32::from(self.regs.m_rcomb4) << 3),
                self.regs.v_comb4,
            );
            lout = i32::from(Self::clamp_i16(lout));
            rout = i32::from(Self::clamp_i16(rout));

            // 4. Late Reverb All-Pass Filter 1 (APF1).
            let d_apf1 = i32::from(self.regs.d_apf1) << 3;
            let m_lapf1 = i32::from(self.regs.m_lapf1) << 3;
            let apf1_l = rev_read(ram, &mut on_ram_access, m_lapf1 - d_apf1);
            lout = i32::from(Self::clamp_i16(
                lout - Self::mul_q15(apf1_l, self.regs.v_apf1),
            ));
            rev_write(ram, &mut on_ram_access, m_lapf1, lout as i16);
            lout = i32::from(Self::clamp_i16(
                Self::mul_q15(lout, self.regs.v_apf1) + apf1_l,
            ));

            let m_rapf1 = i32::from(self.regs.m_rapf1) << 3;
            let apf1_r = rev_read(ram, &mut on_ram_access, m_rapf1 - d_apf1);
            rout = i32::from(Self::clamp_i16(
                rout - Self::mul_q15(apf1_r, self.regs.v_apf1),
            ));
            rev_write(ram, &mut on_ram_access, m_rapf1, rout as i16);
            rout = i32::from(Self::clamp_i16(
                Self::mul_q15(rout, self.regs.v_apf1) + apf1_r,
            ));

            // 5. Late Reverb All-Pass Filter 2 (APF2).
            let d_apf2 = i32::from(self.regs.d_apf2) << 3;
            let m_lapf2 = i32::from(self.regs.m_lapf2) << 3;
            let apf2_l = rev_read(ram, &mut on_ram_access, m_lapf2 - d_apf2);
            lout = i32::from(Self::clamp_i16(
                lout - Self::mul_q15(apf2_l, self.regs.v_apf2),
            ));
            rev_write(ram, &mut on_ram_access, m_lapf2, lout as i16);
            lout = i32::from(Self::clamp_i16(
                Self::mul_q15(lout, self.regs.v_apf2) + apf2_l,
            ));

            let m_rapf2 = i32::from(self.regs.m_rapf2) << 3;
            let apf2_r = rev_read(ram, &mut on_ram_access, m_rapf2 - d_apf2);
            rout = i32::from(Self::clamp_i16(
                rout - Self::mul_q15(apf2_r, self.regs.v_apf2),
            ));
            rev_write(ram, &mut on_ram_access, m_rapf2, rout as i16);
            rout = i32::from(Self::clamp_i16(
                Self::mul_q15(rout, self.regs.v_apf2) + apf2_r,
            ));

            // 6. Advance work-area ring cursor by 2 bytes (1 halfword), wrapping at SPU_RAM_BYTES.
            let next_addr = self.cur_addr + 2;
            self.cur_addr = if (next_addr as usize) >= SPU_RAM_BYTES {
                base
            } else {
                next_addr
            };

            self.out_pos = (self.out_pos + 1) & OUT_HIST_MASK;
            self.out_hist_l[self.out_pos] = lout as i16;
            self.out_hist_r[self.out_pos] = rout as i16;

            (
                Self::upsample_fir_even(&self.out_hist_l, self.out_pos),
                Self::upsample_fir_even(&self.out_hist_r, self.out_pos),
            )
        } else {
            self.half_rate_phase = false;
            (
                Self::upsample_fir_odd(&self.out_hist_l, self.out_pos),
                Self::upsample_fir_odd(&self.out_hist_r, self.out_pos),
            )
        }
    }
}
