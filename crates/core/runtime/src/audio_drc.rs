// SPDX-License-Identifier: MIT
//! High-order 16-tap polyphase windowed-Sinc Dynamic Rate Control (DRC) audio resampler.
//!
//! - Targets canonical 48 kHz stereo `f32` interleaved output (or host-adapted sample rate).
//! - Uses a doubled 32-element ring buffer for branchless contiguous 16-tap reads.
//! - Uses `core::arch::wasm32` `f32x4` SIMD when compiled for `wasm32 + simd128`, with a scalar
//!   fallback structured in the **exact same IEEE-754 reduction tree** for bit-exact cross-target
//!   audio determinism across native CLI and WASM.
//! - Performs **zero heap allocations** inside `push_stereo`, `push_mono`, and `push_slice`.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{AudioSink, CANONICAL_SAMPLE_RATE_HZ};

/// Number of windowed-Sinc filter taps (multiple of 4 for `f32x4` SIMD lanes).
pub const SINC_TAPS: usize = 16;
/// Number of fractional polyphase sub-filters (`256 × 16 × 4 = 16 KiB`, L1-resident).
pub const SINC_PHASES: usize = 256;
/// Stack output batch buffer capacity in interleaved `f32` samples (128 stereo frames).
const OUTPUT_BATCH_SAMPLES: usize = 256;

/// Configuration for [`DrcResampler`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct DrcConfig {
    /// Emulated hardware input sample rate in Hz (e.g. `44_100.0`, `48_000.0`, `96_000.0`).
    pub input_rate_hz: f64,
    /// Host output sample rate in Hz (canonical `48_000.0`).
    pub output_rate_hz: f64,
    /// Maximum fractional DRC rate adjustment (`0.005` = `±0.5%`).
    pub max_drc_skew: f64,
    /// Enable/disable Dynamic Rate Control (set `false` or keep `fill_ratio == 0.5` for exact
    /// headless determinism).
    pub drc_enabled: bool,
    /// Low-pass cutoff fraction relative to Nyquist (default `0.90`).
    pub cutoff_ratio: f64,
}

impl DrcConfig {
    pub fn new(input_rate_hz: f64, output_rate_hz: f64) -> Self {
        Self {
            input_rate_hz,
            output_rate_hz,
            max_drc_skew: 0.005,
            drc_enabled: true,
            cutoff_ratio: 0.90,
        }
    }
}

impl Default for DrcConfig {
    fn default() -> Self {
        Self::new(
            CANONICAL_SAMPLE_RATE_HZ as f64,
            CANONICAL_SAMPLE_RATE_HZ as f64,
        )
    }
}

/// Deterministic, fixed-size serializable snapshot of [`DrcResampler`] filter state.
///
/// Embed this in a system core's `APU` SaveState section (after calling [`DrcResampler::flush`]
/// at frame boundary) to guarantee bit-exact 48 kHz audio across SaveState split-runs and Rewind.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DrcResamplerSnapshot {
    /// Chronological 16-sample left-channel FIR history (oldest -> newest).
    pub hist_l: [f32; SINC_TAPS],
    /// Chronological 16-sample right-channel FIR history (oldest -> newest).
    pub hist_r: [f32; SINC_TAPS],
    /// Exact fractional phase accumulator in input sample units.
    pub phase: f64,
}

impl Default for DrcResamplerSnapshot {
    fn default() -> Self {
        Self {
            hist_l: [0.0; SINC_TAPS],
            hist_r: [0.0; SINC_TAPS],
            phase: 0.0,
        }
    }
}

/// High-order 16-tap polyphase Blackman-Harris windowed-Sinc resampler with Dynamic Rate Control.
#[derive(Clone, Debug)]
pub struct DrcResampler {
    /// Polyphase coefficient table `[SINC_PHASES][SINC_TAPS]` (allocated once at init).
    coeffs: Box<[[f32; SINC_TAPS]; SINC_PHASES]>,
    /// Doubled ring history for branchless contiguous 16-tap slices (`hist[pos..pos+16]`).
    hist_l: [f32; SINC_TAPS * 2],
    hist_r: [f32; SINC_TAPS * 2],
    hist_pos: usize,
    /// Fractional phase accumulator in input sample units (`[0.0, 1.0)`).
    phase: f64,
    /// Nominal input samples consumed per output frame (`input_rate / output_rate`).
    base_step: f64,
    /// Current DRC-adjusted step (`base_step * (1.0 - skew)`).
    current_step: f64,
    max_drc_skew: f64,
    drc_enabled: bool,
    input_rate_hz: f64,
    output_rate_hz: f64,
    cutoff_ratio: f64,
    /// Reusable stack output batch flushed directly to `AudioSink` (zero heap alloc).
    out_batch: [f32; OUTPUT_BATCH_SAMPLES],
    out_len: usize,
}

impl DrcResampler {
    /// Constructs a new 16-tap polyphase windowed-Sinc resampler.
    pub fn new(config: DrcConfig) -> Self {
        let input_rate = config.input_rate_hz.max(1.0);
        let output_rate = config.output_rate_hz.max(1.0);
        let base_step = input_rate / output_rate;
        let cutoff = config.cutoff_ratio.clamp(0.1, 0.99);
        let coeffs = build_polyphase_table(base_step, cutoff);
        Self {
            coeffs,
            hist_l: [0.0; SINC_TAPS * 2],
            hist_r: [0.0; SINC_TAPS * 2],
            hist_pos: 0,
            phase: 0.0,
            base_step,
            current_step: base_step,
            max_drc_skew: config.max_drc_skew.clamp(0.0, 0.05),
            drc_enabled: config.drc_enabled,
            input_rate_hz: input_rate,
            output_rate_hz: output_rate,
            cutoff_ratio: cutoff,
            out_batch: [0.0; OUTPUT_BATCH_SAMPLES],
            out_len: 0,
        }
    }

    /// Resets filter history and fractional phase to zero (e.g. on machine reset or SaveState load).
    pub fn reset(&mut self) {
        self.hist_l.fill(0.0);
        self.hist_r.fill(0.0);
        self.hist_pos = 0;
        self.phase = 0.0;
        self.current_step = self.base_step;
        self.out_len = 0;
    }

    /// Captures exact FIR filter history and fractional phase for deterministic SaveStates/Rewind.
    pub fn snapshot(&self) -> DrcResamplerSnapshot {
        let mut hist_l = [0.0f32; SINC_TAPS];
        let mut hist_r = [0.0f32; SINC_TAPS];
        hist_l.copy_from_slice(&self.hist_l[self.hist_pos..self.hist_pos + SINC_TAPS]);
        hist_r.copy_from_slice(&self.hist_r[self.hist_pos..self.hist_pos + SINC_TAPS]);
        DrcResamplerSnapshot {
            hist_l,
            hist_r,
            phase: self.phase,
        }
    }

    /// Restores exact FIR filter history and fractional phase from a [`DrcResamplerSnapshot`].
    pub fn restore(&mut self, snap: &DrcResamplerSnapshot) {
        self.hist_l[..SINC_TAPS].copy_from_slice(&snap.hist_l);
        self.hist_l[SINC_TAPS..].copy_from_slice(&snap.hist_l);
        self.hist_r[..SINC_TAPS].copy_from_slice(&snap.hist_r);
        self.hist_r[SINC_TAPS..].copy_from_slice(&snap.hist_r);
        self.hist_pos = 0;
        self.phase = if snap.phase.is_finite() && snap.phase >= 0.0 {
            snap.phase
        } else {
            0.0
        };
        self.out_len = 0;
    }

    /// Updates sample rates and rebuilds coefficients only if the ratio changed materially.
    pub fn set_rates(&mut self, input_rate_hz: f64, output_rate_hz: f64) {
        let in_r = input_rate_hz.max(1.0);
        let out_r = output_rate_hz.max(1.0);
        if (in_r - self.input_rate_hz).abs() < 1e-6 && (out_r - self.output_rate_hz).abs() < 1e-6 {
            return;
        }
        self.input_rate_hz = in_r;
        self.output_rate_hz = out_r;
        self.base_step = in_r / out_r;
        self.current_step = self.base_step;
        self.coeffs = build_polyphase_table(self.base_step, self.cutoff_ratio);
    }

    /// Updates Dynamic Rate Control skew from the host ring buffer fill ratio in `[0.0, 1.0]`.
    ///
    /// - `fill_ratio == 0.5` yields exact zero skew (`current_step == base_step`).
    /// - `fill_ratio < 0.5` (buffer draining) decreases `current_step` to emit slightly more frames.
    /// - `fill_ratio > 0.5` (buffer filling) increases `current_step` to emit slightly fewer frames.
    #[inline]
    pub fn update_drc(&mut self, buffer_fill_ratio: f32) {
        if !self.drc_enabled || self.max_drc_skew == 0.0 {
            self.current_step = self.base_step;
            return;
        }
        let clamped = (buffer_fill_ratio as f64).clamp(0.0, 1.0);
        let error = (0.5 - clamped) * 2.0; // [-1.0, +1.0], exact 0.0 at 0.5
        let skew = (error * self.max_drc_skew).clamp(-self.max_drc_skew, self.max_drc_skew);
        self.current_step = self.base_step * (1.0 - skew);
    }

    #[inline]
    pub const fn current_step(&self) -> f64 {
        self.current_step
    }

    #[inline]
    pub const fn base_step(&self) -> f64 {
        self.base_step
    }

    /// Pushes one stereo input sample pair `(left, right)`, emitting resampled output frames into
    /// `sink` with zero heap allocations.
    #[inline]
    pub fn push_stereo(&mut self, left: f32, right: f32, sink: &mut dyn AudioSink) {
        let idx = self.hist_pos;
        self.hist_l[idx] = left;
        self.hist_l[idx + SINC_TAPS] = left;
        self.hist_r[idx] = right;
        self.hist_r[idx + SINC_TAPS] = right;
        self.hist_pos = (idx + 1) & (SINC_TAPS - 1);

        while self.phase < 1.0 {
            let phase_idx = ((self.phase * SINC_PHASES as f64) as usize).min(SINC_PHASES - 1);
            let coeffs = &self.coeffs[phase_idx];
            // Chronological 16 samples starting at `self.hist_pos`.
            let l_win: &[f32; SINC_TAPS] = self.hist_l[self.hist_pos..self.hist_pos + SINC_TAPS]
                .try_into()
                .unwrap();
            let r_win: &[f32; SINC_TAPS] = self.hist_r[self.hist_pos..self.hist_pos + SINC_TAPS]
                .try_into()
                .unwrap();

            let out_l = dot16(l_win, coeffs);
            let out_r = dot16(r_win, coeffs);
            self.out_batch[self.out_len] = out_l;
            self.out_batch[self.out_len + 1] = out_r;
            self.out_len += 2;

            if self.out_len == OUTPUT_BATCH_SAMPLES {
                sink.push_stereo_f32(&self.out_batch);
                self.out_len = 0;
            }
            self.phase += self.current_step;
        }
        self.phase -= 1.0;
    }

    /// Pushes one mono input sample duplicated to both stereo channels (zero heap allocations).
    #[inline]
    pub fn push_mono(&mut self, sample: f32, sink: &mut dyn AudioSink) {
        self.push_stereo(sample, sample, sink);
    }

    /// Pushes a slice of interleaved stereo input samples `[L0, R0, ...]` and flushes the batch.
    pub fn push_stereo_slice(&mut self, interleaved: &[f32], sink: &mut dyn AudioSink) {
        for pair in interleaved.chunks_exact(2) {
            self.push_stereo(pair[0], pair[1], sink);
        }
        self.flush(sink);
    }

    /// Flushes any buffered resampled output samples to `sink`.
    #[inline]
    pub fn flush(&mut self, sink: &mut dyn AudioSink) {
        if self.out_len > 0 {
            sink.push_stereo_f32(&self.out_batch[..self.out_len]);
            self.out_len = 0;
        }
    }
}

/// Builds the 256-phase × 16-tap Blackman-Harris windowed-Sinc polyphase filter bank.
///
/// Each phase row is normalized to exact unit DC gain (`sum == 1.0`).
fn build_polyphase_table(
    base_step: f64,
    cutoff_ratio: f64,
) -> Box<[[f32; SINC_TAPS]; SINC_PHASES]> {
    let mut table = vec![[0.0f32; SINC_TAPS]; SINC_PHASES].into_boxed_slice();
    // Anti-aliasing low-pass cutoff: when downsampling (`base_step > 1`), scale cutoff by 1/step.
    let fc = (cutoff_ratio / base_step.max(1.0)).clamp(0.05, 0.99);
    let half = (SINC_TAPS as f64) * 0.5;
    let pi = core::f64::consts::PI;

    for (p, row) in table.iter_mut().enumerate() {
        // Fractional offset within [0, 1) between the center pair of taps.
        let frac = p as f64 / SINC_PHASES as f64;
        let mut raw = [0.0f64; SINC_TAPS];
        let mut sum = 0.0f64;

        for (t, slot) in raw.iter_mut().enumerate() {
            // Tap 0 is oldest sample, tap 15 is newest sample; interpolate at (half - 1 + frac).
            let x = (t as f64) - (half - 1.0) - frac;
            let sinc = if x.abs() < 1e-12 {
                1.0
            } else {
                let pix = pi * fc * x;
                pix.sin() / pix
            };

            // 4-term Blackman-Harris window centered over the 16-tap span (~92 dB sidelobe floor).
            let u = ((t as f64) - frac + 0.5) / (SINC_TAPS as f64);
            let win = if (0.0..=1.0).contains(&u) {
                0.35875 - 0.48829 * (2.0 * pi * u).cos() + 0.14128 * (4.0 * pi * u).cos()
                    - 0.01168 * (6.0 * pi * u).cos()
            } else {
                0.0
            };

            let w = sinc * win;
            *slot = w;
            sum += w;
        }

        let inv_sum = if sum.abs() > 1e-12 { 1.0 / sum } else { 1.0 };
        for (dst, &src) in row.iter_mut().zip(raw.iter()) {
            *dst = (src * inv_sum) as f32;
        }
    }

    table.try_into().unwrap_or_else(|_| unreachable!())
}

/// 16-tap SIMD dot product on `wasm32 + simd128` using `f32x4` lanes.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn dot16(samples: &[f32; SINC_TAPS], coeffs: &[f32; SINC_TAPS]) -> f32 {
    use core::arch::wasm32::*;
    // SAFETY: `samples` and `coeffs` are guaranteed 16-element slices (64 bytes), and `v128_load`
    // permits unaligned 16-byte loads in WebAssembly SIMD128.
    unsafe {
        let s_ptr = samples.as_ptr();
        let c_ptr = coeffs.as_ptr();
        let p0 = f32x4_mul(
            v128_load(s_ptr as *const v128),
            v128_load(c_ptr as *const v128),
        );
        let p1 = f32x4_mul(
            v128_load(s_ptr.add(4) as *const v128),
            v128_load(c_ptr.add(4) as *const v128),
        );
        let p2 = f32x4_mul(
            v128_load(s_ptr.add(8) as *const v128),
            v128_load(c_ptr.add(8) as *const v128),
        );
        let p3 = f32x4_mul(
            v128_load(s_ptr.add(12) as *const v128),
            v128_load(c_ptr.add(12) as *const v128),
        );
        let acc = f32x4_add(f32x4_add(p0, p1), f32x4_add(p2, p3));
        let lo = f32x4_extract_lane::<0>(acc) + f32x4_extract_lane::<1>(acc);
        let hi = f32x4_extract_lane::<2>(acc) + f32x4_extract_lane::<3>(acc);
        lo + hi
    }
}

/// Scalar fallback matching the exact 4-lane IEEE-754 reduction tree of the `wasm32 simd128` path
/// so native CLI and `wasm32 + simd128` emit bit-identical `f32` audio samples.
#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
#[inline(always)]
fn dot16(samples: &[f32; SINC_TAPS], coeffs: &[f32; SINC_TAPS]) -> f32 {
    let l0 = ((samples[0] * coeffs[0]) + (samples[4] * coeffs[4]))
        + ((samples[8] * coeffs[8]) + (samples[12] * coeffs[12]));
    let l1 = ((samples[1] * coeffs[1]) + (samples[5] * coeffs[5]))
        + ((samples[9] * coeffs[9]) + (samples[13] * coeffs[13]));
    let l2 = ((samples[2] * coeffs[2]) + (samples[6] * coeffs[6]))
        + ((samples[10] * coeffs[10]) + (samples[14] * coeffs[14]));
    let l3 = ((samples[3] * coeffs[3]) + (samples[7] * coeffs[7]))
        + ((samples[11] * coeffs[11]) + (samples[15] * coeffs[15]));
    (l0 + l1) + (l2 + l3)
}

#[cfg(test)]
mod tests {
    use super::*;
    use wasmulator_core_api::VecAudioSink;

    #[test]
    fn unity_dc_gain_and_ratio_accuracy() {
        // Resample 44.1 kHz DC signal to 48 kHz and verify unity gain + accurate frame count.
        let mut resampler = DrcResampler::new(DrcConfig::new(44_100.0, 48_000.0));
        let mut sink = VecAudioSink::with_capacity_frames(2048);

        for _ in 0..735 {
            resampler.push_stereo(0.75, -0.5, &mut sink);
        }
        resampler.flush(&mut sink);

        // 735 / 44100 * 48000 == 800 stereo frames exactly.
        assert!(
            (sink.frames() as isize - 800).abs() <= 2,
            "got {} frames",
            sink.frames()
        );
        // After the 16-tap filter settles, DC output must match input accurately.
        let settled = &sink.samples()[40 * 2..];
        for pair in settled.chunks_exact(2) {
            assert!((pair[0] - 0.75).abs() < 1e-4, "left DC drift: {}", pair[0]);
            assert!((pair[1] + 0.5).abs() < 1e-4, "right DC drift: {}", pair[1]);
        }
    }

    #[test]
    fn drc_skew_increases_or_decreases_output_frames() {
        let mut low = DrcResampler::new(DrcConfig::new(48_000.0, 48_000.0));
        let mut nominal = DrcResampler::new(DrcConfig::new(48_000.0, 48_000.0));
        let mut high = DrcResampler::new(DrcConfig::new(48_000.0, 48_000.0));

        low.update_drc(0.0); // buffer empty -> produce +0.5% more frames
        nominal.update_drc(0.5); // exact nominal
        high.update_drc(1.0); // buffer full -> produce -0.5% fewer frames

        let mut s_low = VecAudioSink::default();
        let mut s_nom = VecAudioSink::default();
        let mut s_high = VecAudioSink::default();

        for i in 0..4800 {
            let v = ((i as f32) * 0.05).sin();
            low.push_mono(v, &mut s_low);
            nominal.push_mono(v, &mut s_nom);
            high.push_mono(v, &mut s_high);
        }
        low.flush(&mut s_low);
        nominal.flush(&mut s_nom);
        high.flush(&mut s_high);

        assert!(s_low.frames() > s_nom.frames());
        assert!(s_nom.frames() > s_high.frames());
        assert_eq!(s_nom.frames(), 4800);
    }

    #[test]
    fn sine_wave_preserved_through_downsampling() {
        // 1 kHz sine at 96 kHz downsampled to 48 kHz should retain strong fundamental energy.
        let mut resampler = DrcResampler::new(DrcConfig::new(96_000.0, 48_000.0));
        let mut sink = VecAudioSink::with_capacity_frames(2048);
        let two_pi = core::f64::consts::TAU;
        for i in 0..2048 {
            let s = (two_pi * 1000.0 * (i as f64) / 96_000.0).sin() as f32;
            resampler.push_mono(s, &mut sink);
        }
        resampler.flush(&mut sink);

        // RMS of settled 1 kHz sine should be close to 1/sqrt(2).
        let settled: Vec<f32> = sink.samples()[64..].iter().step_by(2).copied().collect();
        let energy: f32 = settled.iter().map(|x| x * x).sum::<f32>() / settled.len() as f32;
        let rms = energy.sqrt();
        assert!(
            (rms - core::f32::consts::FRAC_1_SQRT_2).abs() < 0.03,
            "unexpected RMS {rms}"
        );
    }

    #[test]
    fn slice_push_is_bit_identical_to_sample_push_and_supports_rate_switch() {
        let mut r1 = DrcResampler::new(DrcConfig::new(32_000.0, 48_000.0));
        let mut r2 = DrcResampler::new(DrcConfig::new(32_000.0, 48_000.0));
        let mut s1 = VecAudioSink::with_capacity_frames(1024);
        let mut s2 = VecAudioSink::with_capacity_frames(1024);

        let mut input = Vec::with_capacity(512 * 2);
        for i in 0..512 {
            let l = ((i as f32) * 0.11).sin();
            let r = ((i as f32) * 0.07).cos();
            input.push(l);
            input.push(r);
            r1.push_stereo(l, r, &mut s1);
        }
        r1.flush(&mut s1);
        r2.push_stereo_slice(&input, &mut s2);

        assert_eq!(s1.samples().len(), s2.samples().len());
        for (a, b) in s1.samples().iter().zip(s2.samples().iter()) {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "bit-exact mismatch between push modes"
            );
        }

        // Dynamic host output rate adaptation (48 kHz -> 44.1 kHz).
        r1.set_rates(32_000.0, 44_100.0);
        assert!((r1.base_step() - (32_000.0 / 44_100.0)).abs() < 1e-9);
    }

    #[test]
    fn snapshot_restore_produces_bit_exact_split_run_audio() {
        use wasmulator_core_api::{SaveStateReader, SaveStateWriter, SystemId};

        let mut continuous = DrcResampler::new(DrcConfig::new(44_100.0, 48_000.0));
        let mut split = DrcResampler::new(DrcConfig::new(44_100.0, 48_000.0));
        let mut full_sink = VecAudioSink::with_capacity_frames(2048);
        let mut split_sink = VecAudioSink::with_capacity_frames(2048);

        let samples: Vec<(f32, f32)> = (0..600)
            .map(|i| (((i as f32) * 0.13).sin(), ((i as f32) * 0.09).cos()))
            .collect();

        // Continuous run across all 600 input pairs.
        for &(l, r) in &samples {
            continuous.push_stereo(l, r, &mut full_sink);
        }
        continuous.flush(&mut full_sink);

        // Split run: 273 pairs -> SaveState postcard round-trip -> fresh resampler -> remaining 327.
        for &(l, r) in &samples[..273] {
            split.push_stereo(l, r, &mut split_sink);
        }
        split.flush(&mut split_sink);

        let snap = split.snapshot();
        let mut writer = SaveStateWriter::new(SystemId::Nes, 1);
        writer.write_section_serde("APU_DRC", 1, &snap).unwrap();
        let reader =
            SaveStateReader::from_payload(SystemId::Nes, 1, writer.into_payload()).unwrap();
        let restored_snap: DrcResamplerSnapshot =
            reader.read_section_exact_version("APU_DRC", 1).unwrap();

        let mut resumed = DrcResampler::new(DrcConfig::new(44_100.0, 48_000.0));
        resumed.restore(&restored_snap);
        for &(l, r) in &samples[273..] {
            resumed.push_stereo(l, r, &mut split_sink);
        }
        resumed.flush(&mut split_sink);

        assert_eq!(full_sink.samples().len(), split_sink.samples().len());
        for (idx, (a, b)) in full_sink
            .samples()
            .iter()
            .zip(split_sink.samples().iter())
            .enumerate()
        {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "bit-exact mismatch at sample {idx}: {a} vs {b}"
            );
        }
    }
}
