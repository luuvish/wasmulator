// SPDX-License-Identifier: MIT
//! Tier 1 verification tests for `wasmulator-sound-opm` (Yamaha YM2151 OPM + OKI MSM6258 ADPCM).

use wasmulator_sound_opm::tables::{EXP_TABLE, LOGSIN_TABLE, OPM_PHASE_INC_OCT7};
use wasmulator_sound_opm::{
    decode_byte, decode_nibble, encode_nibble, encode_pair, mix_stereo_f32, mix_stereo_i16,
    AdpcmPan, EgState, LfoWaveform, Msm6258, Msm6258Clock, Msm6258Divider, Msm6258Mode, StateError,
    Ym2151, EG_SILENCE, MSM6258_CLOCK_4MHZ, MSM6258_CLOCK_8MHZ, MSM6258_CMD_PLAY,
    MSM6258_CMD_RECORD, MSM6258_CMD_STOP, MSM6258_FIFO_CAPACITY, MSM6258_STATE_BYTES,
    MSM6258_STATUS_IDLE, MSM6258_STATUS_READY, MSM6258_STEP_SIZES, OPM_CLOCKS_PER_SAMPLE,
    STATUS_BUSY, STATUS_TIMER_A, STATUS_TIMER_B, YM2151_ARCADE_CLOCK_HZ, YM2151_STATE_BYTES,
    YM2151_X68K_CLOCK_HZ, YM2151_X68K_SAMPLE_RATE_HZ,
};

/// Configure a rich 4-operator patch on YM2151 channel `ch` (`0..=7`) with distinct per-operator
/// `DT1`, `MUL`, and `TL` so every FM algorithm topology produces a distinct waveform.
fn setup_rich_4op_patch(opm: &mut Ym2151, ch: u8, alg: u8, fb: u8, rl_bits: u8) {
    // Operator register slot offsets: +0x00 = M1, +0x08 = M2, +0x10 = C1, +0x18 = C2.
    let dt_mul = [
        (0x00u8, (1 << 4) | 1), // M1: DT1=+1, MUL=1
        (0x10u8, (2 << 4) | 2), // C1: DT1=+2, MUL=2
        (0x08u8, (5 << 4) | 3), // M2: DT1=-1, MUL=3
        (0x18u8, 0x01),         // C2: DT1=0,  MUL=1
    ];
    let tls = [
        (0x00u8, 14u8), // M1
        (0x10u8, 18u8), // C1
        (0x08u8, 16u8), // M2
        (0x18u8, 4u8),  // C2
    ];
    for &(off, val) in &dt_mul {
        opm.write_reg(0x40 + off + ch, val);
    }
    for &(off, val) in &tls {
        opm.write_reg(0x60 + off + ch, val);
    }
    for &off in &[0x00u8, 0x08, 0x10, 0x18] {
        opm.write_reg(0x80 + off + ch, 0x1F); // KS=0, AR=31 (instant)
        opm.write_reg(0xA0 + off + ch, 0x04); // AMS-EN=0, D1R=4
        opm.write_reg(0xC0 + off + ch, 0x01); // DT2=0, D2R=1
        opm.write_reg(0xE0 + off + ch, 0x2F); // D1L=2, RR=15
    }
    opm.write_reg(0x20 + ch, (rl_bits & 0xC0) | ((fb & 7) << 3) | (alg & 7));
    opm.write_reg(0x28 + ch, 0x4A); // Octave 4, Note A
    opm.write_reg(0x30 + ch, 0x00); // KF = 0
    opm.write_reg(0x08, 0x78 | (ch & 0x07)); // Key-on M1, C1, M2, C2
}

/// Configure a pure single-operator sine wave on channel `ch` using `C2` (`ops[3]`, Alg 7, others TL=127).
fn setup_pure_c2_sine(opm: &mut Ym2151, ch: u8, kc: u8, kf: u8, mul: u8, dt1: u8, dt2: u8) {
    // Mute M1, M2, C1 so only C2 contributes.
    for &off in &[0x00u8, 0x08, 0x10] {
        opm.write_reg(0x60 + off + ch, 127);
    }
    opm.write_reg(0x40 + 0x18 + ch, ((dt1 & 7) << 4) | (mul & 0x0F));
    opm.write_reg(0x60 + 0x18 + ch, 0); // TL = 0 (max loudness)
    opm.write_reg(0x80 + 0x18 + ch, 0x1F); // KS = 0, AR = 31 (instant)
    opm.write_reg(0xA0 + 0x18 + ch, 0x00); // D1R = 0
    opm.write_reg(0xC0 + 0x18 + ch, (dt2 & 3) << 6); // DT2, D2R = 0 (infinite sustain)
    opm.write_reg(0xE0 + 0x18 + ch, 0x0F); // D1L = 0, RR = 15
    opm.write_reg(0x20 + ch, 0xC7); // R+L enabled, FL=0, Alg=7
    opm.write_reg(0x28 + ch, kc);
    opm.write_reg(0x30 + ch, (kf & 0x3F) << 2);
    opm.write_reg(0x08, 0x40 | (ch & 0x07)); // Key-on C2 only (bit 6)
}

/// Estimate frequency in Hz by counting rising zero-crossings over `sample_count` FM samples.
fn measure_frequency_hz(opm: &mut Ym2151, sample_count: usize) -> f64 {
    let mut prev = 0i16;
    let mut first_cross: Option<usize> = None;
    let mut last_cross = 0usize;
    let mut crossings = 0usize;

    for i in 0..sample_count {
        let (l, _) = opm.step_sample_i16();
        if prev <= 0 && l > 0 {
            if first_cross.is_none() {
                first_cross = Some(i);
            } else {
                crossings += 1;
                last_cross = i;
            }
        }
        prev = l;
    }

    let start = first_cross.expect("must observe rising zero-crossings");
    assert!(crossings >= 4, "need >= 4 cycles, got {crossings}");
    let period_samples = (last_cross - start) as f64 / crossings as f64;
    opm.sample_rate_hz() / period_samples
}

#[test]
fn clean_room_tables_match_math() {
    for (i, &val) in LOGSIN_TABLE.iter().enumerate() {
        let angle = (i as f64 + 0.5) * core::f64::consts::FRAC_PI_2 / 256.0;
        let expected = (-angle.sin().log2() * 256.0).round() as u16;
        assert_eq!(val, expected, "LOGSIN_TABLE mismatch at index {i}");
    }

    for (i, &val) in EXP_TABLE.iter().enumerate() {
        let x = (255.0 - i as f64) / 256.0;
        let expected = ((2.0_f64.powf(x) - 1.0) * 1024.0).round() as u16;
        assert_eq!(val, expected, "EXP_TABLE mismatch at index {i}");
    }

    let fs_ref = f64::from(YM2151_ARCADE_CLOCK_HZ) / f64::from(OPM_CLOCKS_PER_SAMPLE);
    let scale = 1_048_576.0 / fs_ref;
    for (i, &val) in OPM_PHASE_INC_OCT7.iter().enumerate() {
        let expected = (3520.0 * 2.0_f64.powf((i as f64 - 512.0) / 768.0) * scale).round() as u32;
        assert_eq!(val, expected, "OPM_PHASE_INC_OCT7 mismatch at index {i}");
    }

    assert_eq!(MSM6258_STEP_SIZES.len(), 49);
    assert_eq!(MSM6258_STEP_SIZES[0], 16);
    assert_eq!(MSM6258_STEP_SIZES[48], 1552);
    for (i, &val) in MSM6258_STEP_SIZES.iter().enumerate() {
        let expected = (16.0 * (11.0_f64 / 10.0).powi(i as i32)).floor() as i32;
        assert_eq!(val, expected, "MSM6258_STEP_SIZES mismatch at index {i}");
    }
}

#[test]
fn ym2151_register_space_decode_all_channels_and_slots() {
    let mut opm = Ym2151::new_x68k();
    assert_eq!(opm.clock_hz(), YM2151_X68K_CLOCK_HZ);
    assert_eq!(opm.sample_rate_hz(), f64::from(YM2151_X68K_SAMPLE_RATE_HZ));

    // Global registers
    opm.write_reg(0x01, 0x02); // LFO reset
    opm.write_reg(0x0F, 0x95); // NE=1, NFRQ=21
    opm.write_reg(0x18, 0xC7); // LFRQ
    opm.write_reg(0x19, 0x5A); // AMD = 0x5A (bit 7 = 0)
    opm.write_reg(0x19, 0xE3); // PMD = 0x63 (bit 7 = 1)
    opm.write_reg(0x1B, 0x82); // CT1=1, CT2=0, Waveform=Triangle (2)

    assert_eq!(
        opm.lfo_state(),
        (0xC7, 0x5A, 0x63, LfoWaveform::Triangle, 0, true)
    );
    assert_eq!(opm.noise_state(), (true, 21));
    assert_eq!(opm.ct1_ct2(), 0x02);
    assert!(opm.ct1());
    assert!(!opm.ct2());

    // All 8 channels + all 4 operator slots (+0x00=M1, +0x08=M2, +0x10=C1, +0x18=C2)
    for ch in 0..8u8 {
        opm.write_reg(0x20 + ch, 0xC0 | ((ch & 7) << 3) | ((7 - ch) & 7));
        opm.write_reg(0x28 + ch, 0x30 | (ch & 0x07));
        opm.write_reg(0x30 + ch, ((ch * 7) & 0x3F) << 2);
        opm.write_reg(0x38 + ch, ((ch & 7) << 4) | (ch & 3));

        // Write distinct values to M1 (+0x00), M2 (+0x08), C1 (+0x10), C2 (+0x18)
        let slot_map = [
            (0x00u8, 0usize), // M1
            (0x08u8, 2usize), // M2
            (0x10u8, 1usize), // C1
            (0x18u8, 3usize), // C2
        ];
        for &(slot_off, op_idx) in &slot_map {
            let tag = (op_idx as u8) + 1;
            opm.write_reg(0x40 + slot_off + ch, ((tag & 7) << 4) | ((ch + tag) & 0x0F));
            opm.write_reg(0x60 + slot_off + ch, (ch * 8 + tag) & 0x7F);
            opm.write_reg(0x80 + slot_off + ch, ((op_idx as u8) << 6) | (10 + tag));
            opm.write_reg(
                0xA0 + slot_off + ch,
                (if op_idx % 2 == 1 { 0x80 } else { 0 }) | (5 + tag),
            );
            opm.write_reg(
                0xC0 + slot_off + ch,
                (((op_idx as u8) & 3) << 6) | (2 + tag),
            );
            opm.write_reg(0xE0 + slot_off + ch, ((tag + 3) << 4) | ((tag + 5) & 0x0F));
        }

        let c = opm.channel(usize::from(ch));
        assert!(c.pan_left && c.pan_right);
        assert_eq!(c.feedback, ch & 7);
        assert_eq!(c.algorithm, (7 - ch) & 7);
        assert_eq!(c.kc, 0x30 | (ch & 0x07));
        assert_eq!(c.kf, (ch * 7) & 0x3F);
        assert_eq!(c.pms, ch & 7);
        assert_eq!(c.ams, ch & 3);

        for op_idx in 0..4usize {
            let tag = (op_idx as u8) + 1;
            let op = c.ops[op_idx];
            assert_eq!(op.dt1, tag & 7);
            assert_eq!(op.mul, (ch + tag) & 0x0F);
            assert_eq!(op.tl, (ch * 8 + tag) & 0x7F);
            assert_eq!(op.ks, op_idx as u8);
            assert_eq!(op.ar, 10 + tag);
            assert_eq!(op.ams_en, op_idx % 2 == 1);
            assert_eq!(op.d1r, 5 + tag);
            assert_eq!(op.dt2, (op_idx as u8) & 3);
            assert_eq!(op.d2r, 2 + tag);
            assert_eq!(op.d1l, tag + 3);
            assert_eq!(op.rr, (tag + 5) & 0x0F);
        }
    }
}

#[test]
fn ym2151_all_eight_fm_algorithms_feedback_and_stereo_pan() {
    let mut buffers: Vec<Vec<i16>> = Vec::with_capacity(8);

    for alg in 0..8u8 {
        let mut opm = Ym2151::new_x68k();
        setup_rich_4op_patch(&mut opm, 0, alg, 5, 0xC0);

        let mut samples = Vec::with_capacity(512);
        let mut max_abs = 0i32;
        for _ in 0..512 {
            let (l, r) = opm.step_sample_i16();
            assert_eq!(l, r, "RL=0xC0 must produce identical L and R");
            max_abs = max_abs.max(i32::from(l).abs());
            samples.push(l);
        }
        assert!(
            max_abs > 1500,
            "Algorithm {alg} produced near-silent output ({max_abs})"
        );
        buffers.push(samples);
    }

    // All 8 algorithms must be pairwise distinct.
    for i in 0..8 {
        for j in (i + 1)..8 {
            let diff_sum: i64 = buffers[i]
                .iter()
                .zip(&buffers[j])
                .map(|(&a, &b)| i64::from(a - b).abs())
                .sum();
            assert!(
                diff_sum > 20_000,
                "Algorithms {i} and {j} were not sufficiently distinct (diff_sum={diff_sum})"
            );
        }
    }

    // Feedback FL=0 vs FL=7 alters M1 waveform.
    let mut no_fb = Ym2151::new_x68k();
    let mut max_fb = Ym2151::new_x68k();
    setup_rich_4op_patch(&mut no_fb, 0, 7, 0, 0xC0);
    setup_rich_4op_patch(&mut max_fb, 0, 7, 7, 0xC0);
    let mut fb_diff = 0i64;
    for _ in 0..512 {
        let (a, _) = no_fb.step_sample_i16();
        let (b, _) = max_fb.step_sample_i16();
        fb_diff += i64::from(a - b).abs();
    }
    assert!(fb_diff > 50_000, "FL=0 vs FL=7 must reshape waveform");

    // Stereo pan RL bits ($20 bits 7=R, 6=L): 0x00=mute, 0x40=Left, 0x80=Right, 0xC0=Both.
    for &(rl, expect_l, expect_r) in &[
        (0x00u8, false, false),
        (0x40u8, true, false),
        (0x80u8, false, true),
        (0xC0u8, true, true),
    ] {
        let mut opm = Ym2151::new_x68k();
        setup_rich_4op_patch(&mut opm, 2, 4, 3, rl);
        let mut peak_l = 0i32;
        let mut peak_r = 0i32;
        for _ in 0..256 {
            let (l, r) = opm.step_sample_i16();
            peak_l = peak_l.max(i32::from(l).abs());
            peak_r = peak_r.max(i32::from(r).abs());
        }
        assert_eq!(peak_l > 0, expect_l, "RL=0x{rl:02X} left peak={peak_l}");
        assert_eq!(peak_r > 0, expect_r, "RL=0x{rl:02X} right peak={peak_r}");
    }
}

#[test]
fn ym2151_pitch_model_kc_kf_dt1_dt2_mul() {
    // 1. Concert Pitch A4 (KC=0x4A, KF=0, MUL=1) at 3.579545 MHz -> 440.0 Hz.
    let mut arcade = Ym2151::new(YM2151_ARCADE_CLOCK_HZ);
    setup_pure_c2_sine(&mut arcade, 0, 0x4A, 0, 1, 0, 0);
    let freq_arcade = measure_frequency_hz(&mut arcade, 8192);
    assert!(
        (freq_arcade - 440.0).abs() < 0.5,
        "A4 @ 3.579545 MHz expected ~440 Hz, got {freq_arcade:.2}"
    );

    // 2. X68000 4.000 MHz clock shifts A4 by exact clock ratio (4_000_000 / 3_579_545 ≈ 491.68 Hz).
    let mut x68k = Ym2151::new_x68k();
    setup_pure_c2_sine(&mut x68k, 0, 0x4A, 0, 1, 0, 0);
    let freq_x68k = measure_frequency_hz(&mut x68k, 8192);
    let expected_x68k =
        440.0 * (f64::from(YM2151_X68K_CLOCK_HZ) / f64::from(YM2151_ARCADE_CLOCK_HZ));
    assert!(
        (freq_x68k - expected_x68k).abs() < 0.6,
        "KC=0x4A @ 4 MHz expected ~{expected_x68k:.2} Hz, got {freq_x68k:.2}"
    );

    // 3. Octave doubling (Octave 3 -> 4 -> 5) and all 12 valid note codes monotonically ascending.
    let valid_notes = [0x0u8, 0x1, 0x2, 0x4, 0x5, 0x6, 0x8, 0x9, 0xA, 0xC, 0xD, 0xE];
    let mut prev_inc = 0u32;
    for oct in 0..8u8 {
        for &note in &valid_notes {
            let mut opm = Ym2151::new_x68k();
            setup_pure_c2_sine(&mut opm, 0, (oct << 4) | note, 0, 1, 0, 0);
            let ch = opm.channel(0);
            let inc = ch.ops[3].calc_phase_inc(ch.base_pitch_fine(), ch.ksc(), 0);
            assert!(
                inc > prev_inc,
                "KC=0x{:02X} phase_inc={inc} must exceed previous {prev_inc}",
                (oct << 4) | note
            );
            prev_inc = inc;
        }
    }

    // 4. Key Fraction KF (0..=63) strictly monotonic and bridges smoothly to next semitone.
    let mut prev_kf_inc = 0u32;
    for kf in 0..64u8 {
        let mut opm = Ym2151::new_x68k();
        setup_pure_c2_sine(&mut opm, 0, 0x5A, kf, 1, 0, 0);
        let ch = opm.channel(0);
        let inc = ch.ops[3].calc_phase_inc(ch.base_pitch_fine(), ch.ksc(), 0);
        assert!(inc > prev_kf_inc, "KF={kf} must increase pitch");
        prev_kf_inc = inc;
    }
    let mut next_semi = Ym2151::new_x68k();
    setup_pure_c2_sine(&mut next_semi, 0, 0x5C, 0, 1, 0, 0); // A#5
    let next_inc = next_semi.channel(0).ops[3].calc_phase_inc(
        next_semi.channel(0).base_pitch_fine(),
        next_semi.channel(0).ksc(),
        0,
    );
    assert!(next_inc > prev_kf_inc && next_inc - prev_kf_inc < 40);

    // 5. Fine Detune DT1 (-3 < 0 < +3).
    let mut incs_dt1 = [0u32; 3];
    for (idx, &dt1) in [7u8, 0u8, 3u8].iter().enumerate() {
        let mut opm = Ym2151::new_x68k();
        setup_pure_c2_sine(&mut opm, 0, 0x5A, 0, 1, dt1, 0);
        let ch = opm.channel(0);
        incs_dt1[idx] = ch.ops[3].calc_phase_inc(ch.base_pitch_fine(), ch.ksc(), 0);
    }
    assert!(incs_dt1[0] < incs_dt1[1] && incs_dt1[1] < incs_dt1[2]);

    // 6. Coarse Detune DT2 (0, 600, 781, 950 cents).
    let mut freqs_dt2 = [0.0f64; 4];
    for dt2 in 0..4u8 {
        let mut opm = Ym2151::new(YM2151_ARCADE_CLOCK_HZ);
        setup_pure_c2_sine(&mut opm, 0, 0x4A, 0, 1, 0, dt2);
        freqs_dt2[usize::from(dt2)] = measure_frequency_hz(&mut opm, 8192);
    }
    let expected_cents = [0.0f64, 600.0, 781.0, 950.0];
    for dt2 in 0..4usize {
        let measured_cents = 1200.0 * (freqs_dt2[dt2] / freqs_dt2[0]).log2();
        assert!(
            (measured_cents - expected_cents[dt2]).abs() < 2.0,
            "DT2={dt2} expected {} cents, measured {measured_cents:.2} cents",
            expected_cents[dt2]
        );
    }

    // 7. Multiplier MUL (0 -> 0.5x, 1 -> 1x, 2 -> 2x, 4 -> 4x, 15 -> 15x).
    let mut f_half = Ym2151::new(YM2151_ARCADE_CLOCK_HZ);
    let mut f_one = Ym2151::new(YM2151_ARCADE_CLOCK_HZ);
    let mut f_two = Ym2151::new(YM2151_ARCADE_CLOCK_HZ);
    let mut f_four = Ym2151::new(YM2151_ARCADE_CLOCK_HZ);
    let mut f_fifteen = Ym2151::new(YM2151_ARCADE_CLOCK_HZ);
    setup_pure_c2_sine(&mut f_half, 0, 0x4A, 0, 0, 0, 0);
    setup_pure_c2_sine(&mut f_one, 0, 0x4A, 0, 1, 0, 0);
    setup_pure_c2_sine(&mut f_two, 0, 0x4A, 0, 2, 0, 0);
    setup_pure_c2_sine(&mut f_four, 0, 0x4A, 0, 4, 0, 0);
    setup_pure_c2_sine(&mut f_fifteen, 0, 0x3A, 0, 15, 0, 0);

    let hz0 = measure_frequency_hz(&mut f_half, 8192);
    let hz1 = measure_frequency_hz(&mut f_one, 8192);
    let hz2 = measure_frequency_hz(&mut f_two, 8192);
    let hz4 = measure_frequency_hz(&mut f_four, 8192);
    let hz15 = measure_frequency_hz(&mut f_fifteen, 8192);

    assert!(
        (hz0 - 220.0).abs() < 0.6,
        "MUL=0 expected 220 Hz, got {hz0}"
    );
    assert!(
        (hz1 - 440.0).abs() < 0.6,
        "MUL=1 expected 440 Hz, got {hz1}"
    );
    assert!(
        (hz2 - 880.0).abs() < 1.0,
        "MUL=2 expected 880 Hz, got {hz2}"
    );
    assert!(
        (hz4 - 1760.0).abs() < 2.0,
        "MUL=4 expected 1760 Hz, got {hz4}"
    );
    assert!(
        (hz15 - 3300.0).abs() < 4.0,
        "MUL=15 on A3 expected 3300 Hz, got {hz15}"
    );
}

#[test]
fn ym2151_envelope_adsr_ks_tl_slot_mask_and_csm() {
    // 1. Full ADSR lifecycle: Attack -> Decay1 -> Decay2 -> Release -> Off.
    let mut opm = Ym2151::new_x68k();
    opm.write_reg(0x40 + 0x18, 0x01); // Ch0 C2: MUL=1
    opm.write_reg(0x60 + 0x18, 0x00); // TL=0
    opm.write_reg(0x80 + 0x18, 0x14); // KS=0, AR=20 (ramp)
    opm.write_reg(0xA0 + 0x18, 0x16); // D1R=22
    opm.write_reg(0xC0 + 0x18, 0x0C); // D2R=12
    opm.write_reg(0xE0 + 0x18, 0x48); // D1L=4 (target 128), RR=8
    opm.write_reg(0x20, 0xC7); // R+L, Alg=7
    opm.write_reg(0x28, 0x4A);
    opm.write_reg(0x08, 0x40); // Key-on C2 only

    assert_eq!(opm.channel(0).ops[3].eg_state, EgState::Attack);
    assert_eq!(opm.channel(0).ops[0].eg_state, EgState::Off);
    assert_eq!(opm.channel(0).ops[1].eg_state, EgState::Off);
    assert_eq!(opm.channel(0).ops[2].eg_state, EgState::Off);

    let mut saw_d1 = false;
    let mut saw_d2 = false;
    for _ in 0..6000 {
        opm.step_sample_i16();
        match opm.channel(0).ops[3].eg_state {
            EgState::Decay1 => saw_d1 = true,
            EgState::Decay2 => {
                saw_d2 = true;
                break;
            }
            _ => {}
        }
    }
    assert!(
        saw_d1 && saw_d2,
        "Envelope must pass through Decay1 -> Decay2"
    );

    // Key-off -> Release -> Off.
    opm.write_reg(0x08, 0x00);
    assert_eq!(opm.channel(0).ops[3].eg_state, EgState::Release);
    for _ in 0..35_000 {
        opm.step_sample_i16();
        if opm.channel(0).ops[3].eg_state == EgState::Off {
            break;
        }
    }
    assert_eq!(opm.channel(0).ops[3].eg_state, EgState::Off);
    assert_eq!(opm.channel(0).ops[3].eg_level, EG_SILENCE);

    // 2. D1L=15 target is 31<<5 = 992, and D2R=0 holds sustain level indefinitely.
    let mut hold = Ym2151::new_x68k();
    hold.write_reg(0x40 + 0x18, 0x01);
    hold.write_reg(0x80 + 0x18, 0x1F); // Instant attack
    hold.write_reg(0xA0 + 0x18, 0x1F); // Fast D1R
    hold.write_reg(0xC0 + 0x18, 0x00); // D2R = 0 (infinite hold)
    hold.write_reg(0xE0 + 0x18, 0xF8); // D1L = 15 (992), RR = 8
    hold.write_reg(0x20, 0xC7);
    hold.write_reg(0x28, 0x4A);
    hold.write_reg(0x08, 0x40);
    assert_eq!(hold.channel(0).ops[3].d1l_target(), 992);
    for _ in 0..2000 {
        hold.step_sample_i16();
    }
    assert_eq!(hold.channel(0).ops[3].eg_state, EgState::Decay2);
    let lvl_before = hold.channel(0).ops[3].eg_level;
    for _ in 0..2000 {
        hold.step_sample_i16();
    }
    assert_eq!(hold.channel(0).ops[3].eg_level, lvl_before);

    // 3. Key Scale (KS=3 decays faster than KS=0 at high KC).
    let run_ks = |ks: u8| -> u16 {
        let mut c = Ym2151::new_x68k();
        c.write_reg(0x40 + 0x18, 0x01);
        c.write_reg(0x80 + 0x18, (ks << 6) | 31);
        c.write_reg(0xA0 + 0x18, 12);
        c.write_reg(0xE0 + 0x18, 0xF0);
        c.write_reg(0x28, 0x6E); // High octave
        c.write_reg(0x08, 0x40);
        for _ in 0..300 {
            c.step_sample_i16();
        }
        c.channel(0).ops[3].eg_level
    };
    assert!(run_ks(3) > run_ks(0), "Higher KS must speed up decay");

    // 4. TL monotonicity and full silence at TL=127.
    let peak_tl = |tl: u8| -> i32 {
        let mut c = Ym2151::new_x68k();
        setup_pure_c2_sine(&mut c, 0, 0x4A, 0, 1, 0, 0);
        c.write_reg(0x60 + 0x18, tl);
        let mut peak = 0i32;
        for _ in 0..256 {
            peak = peak.max(i32::from(c.step_sample_i16().0).abs());
        }
        peak
    };
    assert!(peak_tl(0) > peak_tl(16));
    assert!(peak_tl(16) > peak_tl(40));
    assert_eq!(peak_tl(127), 0);

    // 5. Register $08 slot bits (bit 3=M1, bit 4=C1, bit 5=M2, bit 6=C2).
    for op_idx in 0..4usize {
        let mut c = Ym2151::new_x68k();
        for &off in &[0x00u8, 0x08, 0x10, 0x18] {
            c.write_reg(0x80 + off + 3, 0x1F);
        }
        c.write_reg(0x08, (1u8 << (3 + op_idx)) | 3);
        for check in 0..4usize {
            assert_eq!(c.channel(3).ops[check].key_on, check == op_idx);
        }
    }

    // 6. CSM Mode ($14 bit 7): Timer A overflow pulses Key-On across unheld channels, then releases,
    // without disturbing operators already held via $08.
    let mut csm = Ym2151::new_x68k();
    // Configure Ch0 C2 without keying on via $08.
    for &off in &[0x00u8, 0x08, 0x10] {
        csm.write_reg(0x60 + off, 127);
    }
    csm.write_reg(0x40 + 0x18, 0x01); // Ch0 C2: MUL=1
    csm.write_reg(0x60 + 0x18, 0x00); // TL=0
    csm.write_reg(0x80 + 0x18, 0x1F); // Instant attack
    csm.write_reg(0xA0 + 0x18, 0x00);
    csm.write_reg(0xC0 + 0x18, 0x00);
    csm.write_reg(0xE0 + 0x18, 0x04); // D1L=0, slow RR=4 so audio rings after CSM pulse
    csm.write_reg(0x20, 0xC7); // R+L, Alg=7
    csm.write_reg(0x28, 0x4A);
    // Also key on Ch1 C2 via $08 to verify CSM does NOT release held notes.
    setup_pure_c2_sine(&mut csm, 1, 0x4A, 0, 1, 0, 0);

    csm.write_reg(0x10, 0xFF); // CLKA = 1020 -> overflows in 4 FM samples
    csm.write_reg(0x11, 0x00);
    csm.write_reg(0x14, 0x85); // CSM=1, IRQ_EN_A=1, LOAD_A=1

    for _ in 0..3 {
        csm.step_sample_i16();
        assert_eq!(csm.channel(0).ops[3].eg_state, EgState::Off);
    }
    // 4th sample overflows Timer A -> triggers CSM key-on on Ch0!
    csm.step_sample_i16();
    assert!(csm.channel(0).ops[3].csm_key_on);
    assert_ne!(csm.channel(0).ops[3].eg_state, EgState::Off);
    assert!(!csm.channel(1).ops[3].csm_key_on);
    // 5th sample releases transient CSM key-on on Ch0 into Release while Ch1 stays held in Decay2!
    let (l, _) = csm.step_sample_i16();
    assert!(!csm.channel(0).ops[3].csm_key_on);
    assert_eq!(csm.channel(0).ops[3].eg_state, EgState::Release);
    assert_eq!(csm.channel(1).ops[3].eg_state, EgState::Decay2);
    assert!(l != 0 || csm.step_sample_i16().0 != 0);
}

#[test]
fn ym2151_lfo_am_pm_four_waveforms_and_reset() {
    // 1. LFO AM tremolo gated by AMS and per-operator AMS-EN.
    let measure_am_span = |ams: u8, ams_en: bool, wf: LfoWaveform| -> Vec<i32> {
        let mut opm = Ym2151::new_x68k();
        setup_pure_c2_sine(&mut opm, 0, 0x5A, 0, 2, 0, 0);
        opm.write_reg(0xA0 + 0x18, if ams_en { 0x80 } else { 0x00 }); // AMS-EN
        opm.write_reg(0x38, ams & 3); // PMS=0, AMS
        opm.write_reg(0x18, 0xFF); // Fast LFO (~59 Hz @ 4 MHz)
        opm.write_reg(0x19, 0x7F); // AMD = 127 (bit 7 = 0)
        opm.write_reg(0x1B, wf as u8);
        opm.write_reg(0x01, 0x02); // Reset LFO
        opm.write_reg(0x01, 0x00); // Release LFO

        // Measure peak envelope amplitude across 32 consecutive 64-sample windows (~33 ms).
        let mut peaks = Vec::with_capacity(32);
        for _ in 0..32 {
            let mut p = 0i32;
            for _ in 0..64 {
                p = p.max(i32::from(opm.step_sample_i16().0).abs());
            }
            peaks.push(p);
        }
        peaks
    };

    let no_ams = measure_am_span(0, true, LfoWaveform::Triangle);
    let no_en = measure_am_span(3, false, LfoWaveform::Triangle);
    let span = |v: &[i32]| v.iter().copied().max().unwrap() - v.iter().copied().min().unwrap();
    assert!(span(&no_ams) < 200, "AMS=0 must disable AM tremolo");
    assert!(span(&no_en) < 200, "AMS-EN=0 must disable AM tremolo");

    let mut wf_traces = Vec::new();
    for &wf in &[
        LfoWaveform::Sawtooth,
        LfoWaveform::Square,
        LfoWaveform::Triangle,
        LfoWaveform::Noise,
    ] {
        let trace = measure_am_span(3, true, wf);
        assert!(
            span(&trace) > 2000,
            "Waveform {wf:?} with AMS=3, AMD=127 must produce deep AM modulation"
        );
        wf_traces.push(trace);
    }

    // All 4 LFO waveforms must produce pairwise distinct AM modulation curves.
    for i in 0..4 {
        for j in (i + 1)..4 {
            let diff: i64 = wf_traces[i]
                .iter()
                .zip(&wf_traces[j])
                .map(|(&a, &b)| i64::from(a - b).abs())
                .sum();
            assert!(
                diff > 3000,
                "LFO waveforms {i} and {j} must be distinct (diff={diff})"
            );
        }
    }

    // 2. LFO Reset ($01 bit 1) holds phase at 0.
    let mut held = Ym2151::new_x68k();
    held.write_reg(0x18, 0xFF);
    held.write_reg(0x01, 0x02);
    for _ in 0..500 {
        held.step_sample_i16();
    }
    assert_eq!(held.lfo_state().4, 0, "LFO reset must pin phase to 0");
    held.write_reg(0x01, 0x00);
    for _ in 0..500 {
        held.step_sample_i16();
    }
    assert_ne!(held.lfo_state().4, 0, "Clearing LFO reset must resume LFO");

    // 3. LFO PM vibrato ($19 bit 7 = 1, PMS=7) shifts instantaneous pitch significantly.
    let mut pm_off = Ym2151::new_x68k();
    let mut pm_on = Ym2151::new_x68k();
    setup_pure_c2_sine(&mut pm_off, 0, 0x4A, 0, 1, 0, 0);
    setup_pure_c2_sine(&mut pm_on, 0, 0x4A, 0, 1, 0, 0);
    pm_on.write_reg(0x18, 0xF0);
    pm_on.write_reg(0x19, 0xFF); // PMD = 127 (bit 7 = 1)
    pm_on.write_reg(0x1B, LfoWaveform::Square as u8);
    pm_on.write_reg(0x38, 0x70); // PMS = 7, AMS = 0
    pm_on.write_reg(0x01, 0x02);
    pm_on.write_reg(0x01, 0x00);

    // Measure first half-period of square wave (+700 cents -> ~1.5x frequency!).
    let f_base = measure_frequency_hz(&mut pm_off, 1000);
    let f_mod = measure_frequency_hz(&mut pm_on, 1000);
    assert!(
        f_mod > f_base * 1.35,
        "Square LFO PM (+700c) must markedly raise pitch (base={f_base:.1}, mod={f_mod:.1})"
    );
}

#[test]
fn ym2151_channel7_noise_generator() {
    // Enable Channel 7 C2 with pure noise vs FM sine.
    let mut noise_fast = Ym2151::new_x68k();
    setup_pure_c2_sine(&mut noise_fast, 7, 0x4A, 0, 1, 0, 0);
    noise_fast.write_reg(0x0F, 0x9F); // NE=1, NFRQ=31 (fastest)

    let mut noise_slow = Ym2151::new_x68k();
    setup_pure_c2_sine(&mut noise_slow, 7, 0x4A, 0, 1, 0, 0);
    noise_slow.write_reg(0x0F, 0x80); // NE=1, NFRQ=0 (slowest)

    let count_sign_flips = |opm: &mut Ym2151, n: usize| -> (usize, i32) {
        let mut flips = 0usize;
        let mut peak = 0i32;
        let mut prev = 0i16;
        for _ in 0..n {
            let (l, _) = opm.step_sample_i16();
            peak = peak.max(i32::from(l).abs());
            if (prev < 0 && l > 0) || (prev > 0 && l < 0) {
                flips += 1;
            }
            prev = l;
        }
        (flips, peak)
    };

    let (fast_flips, fast_peak) = count_sign_flips(&mut noise_fast, 2048);
    let (slow_flips, slow_peak) = count_sign_flips(&mut noise_slow, 2048);
    assert!(fast_peak > 3000 && slow_peak > 3000);
    assert!(
        fast_flips > slow_flips * 5,
        "NFRQ=31 ({fast_flips} flips) must toggle far faster than NFRQ=0 ({slow_flips} flips)"
    );

    // Channel 7 C2 TL=127 silences noise completely.
    noise_fast.write_reg(0x60 + 0x18 + 7, 127);
    assert_eq!(noise_fast.step_sample_i16(), (0, 0));

    // Channels 0..6 are completely unaffected by NE=1.
    let mut ch0_clean = Ym2151::new_x68k();
    let mut ch0_with_ne = Ym2151::new_x68k();
    setup_pure_c2_sine(&mut ch0_clean, 0, 0x4A, 0, 1, 0, 0);
    setup_pure_c2_sine(&mut ch0_with_ne, 0, 0x4A, 0, 1, 0, 0);
    ch0_with_ne.write_reg(0x0F, 0x9F);
    for _ in 0..256 {
        assert_eq!(ch0_clean.step_sample_i16(), ch0_with_ne.step_sample_i16());
    }

    // Disabling NE restores pure sine on Channel 7.
    let mut ch7_sine = Ym2151::new(YM2151_ARCADE_CLOCK_HZ);
    setup_pure_c2_sine(&mut ch7_sine, 7, 0x4A, 0, 1, 0, 0);
    ch7_sine.write_reg(0x0F, 0x9F);
    ch7_sine.step_sample_i16();
    ch7_sine.write_reg(0x0F, 0x00); // NE=0
    let freq = measure_frequency_hz(&mut ch7_sine, 4096);
    assert!(
        (freq - 440.0).abs() < 1.0,
        "Ch7 with NE=0 must revert to FM"
    );
}

#[test]
fn ym2151_timers_irq_busy_and_ct_pins() {
    let mut opm = Ym2151::new_x68k();
    assert_eq!(opm.read_status(), 0x00);
    assert!(!opm.is_busy());
    assert!(!opm.irq_active());

    // Busy flag asserts on write_data and clears after 64 master clocks (1 FM sample).
    opm.write_reg(0x10, 0xFD); // CLKA[9:2] = 0xFD -> 1012
    assert!(opm.is_busy());
    assert_ne!(opm.read_status() & STATUS_BUSY, 0);
    opm.step_cycles_i16(32, |_, _| {});
    assert!(opm.is_busy(), "Still busy at 32 master clocks");
    opm.step_cycles_i16(32, |_, _| {});
    assert!(!opm.is_busy(), "Busy must clear at 64 master clocks");
    assert_eq!(opm.read_status() & STATUS_BUSY, 0);

    // Timer A: CLKA = 0xFD << 2 | 0x02 = 1014 -> period = 1024 - 1014 = 10 FM samples.
    opm.write_reg(0x11, 0x02);
    opm.write_reg(0x14, 0x05); // IRQ_EN_A | LOAD_A
    for _ in 0..9 {
        opm.step_sample_i16();
        assert!(!opm.irq_active());
        assert_eq!(opm.read_status() & STATUS_TIMER_A, 0);
    }
    opm.step_sample_i16(); // 10th sample -> Timer A overflow!
    assert!(opm.irq_active());
    assert_eq!(opm.read_status(), STATUS_TIMER_A);

    // Clear Timer A flag via F_RESET_A ($14 bit 4) and stop Timer A.
    opm.write_reg(0x14, 0x10);
    assert!(!opm.irq_active());
    assert_eq!(opm.read_status() & STATUS_TIMER_A, 0);

    // Timer B: CLKB = 253 -> period = 16 * (256 - 253) = 48 FM samples.
    opm.write_reg(0x12, 253);
    opm.write_reg(0x14, 0x0A); // IRQ_EN_B | LOAD_B
    for _ in 0..47 {
        opm.step_sample_i16();
        assert!(!opm.irq_active());
    }
    opm.step_sample_i16(); // 48th sample -> Timer B overflow!
    assert!(opm.irq_active());
    assert_eq!(opm.read_status(), STATUS_TIMER_B);

    // Clear Timer B flag via F_RESET_B ($14 bit 5).
    opm.write_reg(0x14, 0x20);
    assert!(!opm.irq_active());
    assert_eq!(opm.read_status() & STATUS_TIMER_B, 0);

    // CT1/CT2 output pins in $1B bits 7..6 across all 4 states without disturbing waveform.
    for pins in 0..4u8 {
        opm.write_reg(0x1B, (pins << 6) | 0x02);
        assert_eq!(opm.ct1_ct2(), pins);
        assert_eq!(opm.ct1(), (pins & 0x02) != 0);
        assert_eq!(opm.ct2(), (pins & 0x01) != 0);
        assert_eq!(opm.lfo_state().3, LfoWaveform::Triangle);
    }
}

#[test]
fn ym2151_step_cycles_matches_step_sample_bit_exact() {
    let mut a = Ym2151::new_x68k();
    let mut b = Ym2151::new_x68k();
    setup_rich_4op_patch(&mut a, 1, 3, 4, 0xC0);
    setup_rich_4op_patch(&mut b, 1, 3, 4, 0xC0);

    let mut out_a = Vec::new();
    for _ in 0..20 {
        out_a.push(a.step_sample_f32());
    }

    let mut out_b = Vec::new();
    // 20 * 64 = 1280 master clocks split unevenly: 300 + 517 + 463 = 1280.
    b.step_cycles(300, |l, r| out_b.push((l, r)));
    b.step_cycles(517, |l, r| out_b.push((l, r)));
    b.step_cycles(463, |l, r| out_b.push((l, r)));

    assert_eq!(out_a.len(), out_b.len());
    for (sa, sb) in out_a.iter().zip(&out_b) {
        assert_eq!(
            (sa.0.to_bits(), sa.1.to_bits()),
            (sb.0.to_bits(), sb.1.to_bits())
        );
    }
}

#[test]
fn msm6258_adpcm_codec_clamping_and_roundtrip() {
    // 1. Step index bounds (0..=48) and 12-bit signed accumulator clamping (-2048..=+2047).
    let mut sig = 0i32;
    let mut idx = 0u8;
    for _ in 0..64 {
        let s = decode_nibble(0x07, &mut sig, &mut idx); // Max positive delta (+8 step)
        assert!((-2048..=2047).contains(&s));
    }
    assert_eq!(sig, 2047);
    assert_eq!(idx, 48);

    for _ in 0..64 {
        let s = decode_nibble(0x0F, &mut sig, &mut idx); // Max negative delta
        assert!((-2048..=2047).contains(&s));
    }
    assert_eq!(sig, -2048);
    assert_eq!(idx, 48);

    for _ in 0..64 {
        let _ = decode_nibble(0x00, &mut sig, &mut idx); // Smallest delta (-1 step)
    }
    assert_eq!(idx, 0);

    // 2. LSB-nibble-first byte packing check.
    let mut enc_sig = 0i32;
    let mut enc_idx = 0u8;
    let byte = encode_pair(300, -200, &mut enc_sig, &mut enc_idx);
    let mut dec_sig = 0i32;
    let mut dec_idx = 0u8;
    let [d0, d1] = decode_byte(byte, &mut dec_sig, &mut dec_idx);
    assert!(d0 > 0, "First (low nibble) sample must be positive: {d0}");
    assert!(
        d1 < d0,
        "Second (high nibble) sample must move negative: {d1}"
    );
    assert_eq!(dec_sig, enc_sig);
    assert_eq!(dec_idx, enc_idx);

    // 3. Sine wave encode/decode round-trip accuracy.
    let mut orig = Vec::with_capacity(256);
    for i in 0..256 {
        let angle = (i as f64) * 2.0 * core::f64::consts::PI / 32.0;
        orig.push((angle.sin() * 1400.0).round() as i16);
    }

    let mut e_sig = 0i32;
    let mut e_idx = 0u8;
    let mut nibbles = Vec::with_capacity(orig.len());
    for &s in &orig {
        nibbles.push(encode_nibble(s, &mut e_sig, &mut e_idx));
    }

    let mut d_sig = 0i32;
    let mut d_idx = 0u8;
    let mut sq_err = 0.0f64;
    let mut sq_sig = 0.0f64;
    for (&o, &n) in orig.iter().zip(&nibbles) {
        let rec = decode_nibble(n, &mut d_sig, &mut d_idx);
        let err = f64::from(o - rec);
        sq_err += err * err;
        sq_sig += f64::from(o) * f64::from(o);
    }
    let snr_db = 10.0 * (sq_sig / sq_err).log10();
    assert!(
        snr_db > 18.0,
        "4-bit OKI ADPCM sine round-trip SNR should exceed 18 dB, got {snr_db:.2} dB"
    );
}

#[test]
fn msm6258_registers_clock_dividers_dma_pacing_record_and_pan() {
    let mut msm = Msm6258::new();
    assert!(msm.is_idle());
    assert_eq!(
        msm.read_status(),
        MSM6258_STATUS_IDLE | MSM6258_STATUS_READY
    );
    assert!(!msm.dma_request());

    // 1. Verify all 5/6 X68000 sample clock rates (3.9 / 5.2 / 7.8 / 10.4 / 15.6 kHz).
    let rates = [
        (Msm6258Clock::Clk4Mhz, Msm6258Divider::Div1024, 3_906.25),
        (
            Msm6258Clock::Clk4Mhz,
            Msm6258Divider::Div768,
            5_208.333_333_333_333,
        ),
        (Msm6258Clock::Clk4Mhz, Msm6258Divider::Div512, 7_812.5),
        (Msm6258Clock::Clk8Mhz, Msm6258Divider::Div1024, 7_812.5),
        (
            Msm6258Clock::Clk8Mhz,
            Msm6258Divider::Div768,
            10_416.666_666_666_666,
        ),
        (Msm6258Clock::Clk8Mhz, Msm6258Divider::Div512, 15_625.0),
    ];
    for &(clk, div, expected_hz) in &rates {
        msm.set_clock(clk);
        msm.set_divider(div);
        assert!((msm.sample_rate_hz() - expected_hz).abs() < 0.01);
    }

    // 2. Verify DMA pacing and FIFO behavior at 8 MHz / 512 = 15.625 kHz (4 OPM samples per ADPCM tick).
    msm.set_clock(Msm6258Clock::Clk8Mhz);
    msm.set_divider(Msm6258Divider::Div512);
    msm.write_command(MSM6258_CMD_PLAY);
    assert!(msm.is_playing());
    assert!(
        msm.dma_request(),
        "CMD_PLAY must immediately assert DMA request"
    );
    assert_eq!(msm.read_status(), MSM6258_STATUS_READY);

    // Fill FIFO completely (4 bytes) -> STATUS_READY clears and dma_request clears.
    for i in 0..MSM6258_FIFO_CAPACITY {
        assert!(msm.write_data(0x57 + i as u8));
    }
    assert!(!msm.write_data(0xFF), "Full FIFO must reject extra byte");
    assert!(msm.fifo_is_full());
    assert_eq!(msm.read_status(), 0x00);
    assert!(!msm.dma_request());

    // Step 1 byte (2 ADPCM ticks = 1024 master clocks @ 8 MHz) -> FIFO drops from 4 to 3.
    let ticks = msm.step_cycles(1024);
    assert_eq!(ticks, 2);
    assert_eq!(msm.fifo_len(), 3);
    assert_ne!(msm.current_sample_i16(), 0);

    // 3. Exact reset on CMD_PLAY and CMD_STOP.
    assert!(msm.signal() != 0 || msm.step_index() != 0);
    msm.write_command(MSM6258_CMD_STOP);
    assert!(msm.is_idle());
    assert_eq!(msm.signal(), 0);
    assert_eq!(msm.step_index(), 0);
    assert_eq!(msm.current_sample_i16(), 0);
    assert!(!msm.dma_request());

    // 4. DMA callback streaming (`step_cycles_with_dma`) vs manual FIFO pacing bit-exact parity.
    let stream: [u8; 16] = [
        0x77, 0x65, 0x43, 0x21, 0x89, 0xAB, 0xCD, 0xEF, 0x17, 0x26, 0x35, 0x44, 0x9F, 0xAE, 0xBD,
        0xCC,
    ];
    let mut dma_chip = Msm6258::with_clock_and_divider(MSM6258_CLOCK_8MHZ, Msm6258Divider::Div512);
    let mut poll_chip = Msm6258::with_clock_and_divider(MSM6258_CLOCK_8MHZ, Msm6258Divider::Div512);
    dma_chip.write_command(MSM6258_CMD_PLAY);
    poll_chip.write_command(MSM6258_CMD_PLAY);

    let mut dma_cursor = 0usize;
    let mut poll_cursor = 0usize;
    // 16 bytes = 32 nibbles; at 8 MHz / 512, 1 nibble = 4 OPM samples (128 * 4 = 512 cycles).
    for _ in 0..128 {
        if poll_chip.dma_request() && poll_cursor < stream.len() {
            poll_chip.write_data(stream[poll_cursor]);
            poll_cursor += 1;
        }
        let s_poll = poll_chip.step_opm_sample();
        let s_dma = dma_chip.step_opm_sample_with_dma(|| {
            if dma_cursor < stream.len() {
                let b = stream[dma_cursor];
                dma_cursor += 1;
                Some(b)
            } else {
                None
            }
        });
        assert_eq!(s_poll, s_dma);
    }
    assert_eq!(dma_cursor, stream.len());
    assert_eq!(poll_cursor, stream.len());

    // Re-issuing CMD_PLAY while playing resets accumulator & step_index to 0.
    assert!(dma_chip.signal() != 0 || dma_chip.step_index() != 0);
    dma_chip.write_command(MSM6258_CMD_PLAY);
    assert_eq!(dma_chip.signal(), 0);
    assert_eq!(dma_chip.step_index(), 0);

    // 5. Stereo pan hook and X68000 PPI Port C ($E9A005) active-low pan + divider decode.
    dma_chip.write_data(0x77);
    dma_chip.step_cycles(512);
    let mono = dma_chip.current_sample_i16();
    assert_ne!(mono, 0);

    dma_chip.set_pan(AdpcmPan::Both);
    assert_eq!(dma_chip.current_stereo_i16(), (mono, mono));
    dma_chip.set_pan(AdpcmPan::Left);
    assert_eq!(dma_chip.current_stereo_i16(), (mono, 0));
    dma_chip.set_pan(AdpcmPan::Right);
    assert_eq!(dma_chip.current_stereo_i16(), (0, mono));
    dma_chip.set_pan(AdpcmPan::Mute);
    assert_eq!(dma_chip.current_stereo_i16(), (0, 0));

    // X68000 PPI Port C: bits 3..2 = divider (01 -> /768), bits 1..0 = active-low mute (10 -> Left only).
    dma_chip.set_x68k_ppi_port_c(0b0110);
    assert_eq!(dma_chip.divider(), Msm6258Divider::Div768);
    assert_eq!(dma_chip.pan(), AdpcmPan::Left);
    assert_eq!(dma_chip.current_stereo_i16(), (mono, 0));

    // 6. Record mode encodes external ADC samples into LSB-first ADPCM bytes with DMA request.
    let mut rec = Msm6258::with_clock_and_divider(MSM6258_CLOCK_4MHZ, Msm6258Divider::Div512);
    rec.write_command(MSM6258_CMD_RECORD);
    assert_eq!(rec.mode(), Msm6258Mode::Record);
    assert!(rec.is_recording());
    assert!(!rec.dma_request());
    rec.set_adc_input(500);
    rec.step_cycles(512); // Low nibble
    assert!(!rec.dma_request());
    rec.set_adc_input(-400);
    rec.step_cycles(512); // High nibble -> byte ready
    assert!(rec.dma_request());
    assert_eq!(rec.read_status(), MSM6258_STATUS_READY);
    let recorded_byte = rec.read_data();
    assert!(!rec.dma_request());

    let mut verify_sig = 0i32;
    let mut verify_idx = 0u8;
    let expected_byte = encode_pair(500, -400, &mut verify_sig, &mut verify_idx);
    assert_eq!(recorded_byte, expected_byte);

    // 7. Mix helpers clamp cleanly.
    assert_eq!(
        mix_stereo_i16((20_000, -20_000), (20_000, -20_000), 256),
        (32_767, -32_768)
    );
    assert_eq!(mix_stereo_f32((0.8, -0.8), (0.5, -0.5), 1.0), (1.0, -1.0));
}

#[test]
fn savestate_binary_bit_exact_determinism_and_validation() {
    // 1. YM2151 split-run determinism with active FM + LFO + Noise + Timers + CSM.
    let mut opm_cont = Ym2151::new_x68k();
    let mut opm_split = Ym2151::new_x68k();

    for chip in [&mut opm_cont, &mut opm_split] {
        setup_rich_4op_patch(chip, 0, 2, 5, 0xC0);
        setup_rich_4op_patch(chip, 3, 5, 3, 0x40);
        setup_rich_4op_patch(chip, 7, 6, 4, 0x80);
        chip.write_reg(0x0F, 0x94); // Ch7 noise enabled
        chip.write_reg(0x18, 0xE2); // Fast LFO
        chip.write_reg(0x19, 0x60); // AMD
        chip.write_reg(0x19, 0xD0); // PMD
        chip.write_reg(0x1B, 0xC3); // CT1=1, CT2=1, Noise LFO
        chip.write_reg(0x38, 0x52); // Ch0 PMS=5, AMS=2
        chip.write_reg(0xA0 + 0x18, 0x84); // Ch0 C2 AMS-EN=1
        chip.write_reg(0x10, 0xFC); // Timer A
        chip.write_reg(0x11, 0x01);
        chip.write_reg(0x12, 0xF0); // Timer B
        chip.write_reg(0x14, 0x0F); // Enable & load both timers
    }

    // Advance 333 samples + 27 partial cycles before snapshotting.
    for _ in 0..333 {
        let _ = opm_cont.step_sample_i16();
        let _ = opm_split.step_sample_i16();
    }
    opm_cont.step_cycles_i16(27, |_, _| {});
    opm_split.step_cycles_i16(27, |_, _| {});

    let opm_bytes: [u8; YM2151_STATE_BYTES] = opm_split.to_bytes();
    let mut opm_restored = Ym2151::from_bytes(&opm_bytes).expect("valid OPM state bytes");
    assert_eq!(opm_restored.to_bytes(), opm_bytes);

    for _ in 0..512 {
        assert_eq!(opm_cont.step_sample_i16(), opm_restored.step_sample_i16());
        assert_eq!(opm_cont.read_status(), opm_restored.read_status());
    }
    assert_eq!(opm_cont.to_bytes(), opm_restored.to_bytes());

    // 2. MSM6258 split-run determinism mid-byte & mid-FIFO.
    let mut msm_cont = Msm6258::with_clock_and_divider(MSM6258_CLOCK_8MHZ, Msm6258Divider::Div768);
    let mut msm_split = Msm6258::with_clock_and_divider(MSM6258_CLOCK_8MHZ, Msm6258Divider::Div768);
    for chip in [&mut msm_cont, &mut msm_split] {
        chip.set_pan(AdpcmPan::Right);
        chip.write_command(MSM6258_CMD_PLAY);
        chip.write_data(0x73);
        chip.write_data(0xA5);
        chip.write_data(0x1E);
    }
    msm_cont.step_cycles(900); // 1 nibble decoded + partial remainder
    msm_split.step_cycles(900);

    let msm_bytes: [u8; MSM6258_STATE_BYTES] = msm_split.to_bytes();
    let mut msm_restored = Msm6258::from_bytes(&msm_bytes).expect("valid MSM6258 state bytes");
    assert_eq!(msm_restored.to_bytes(), msm_bytes);

    for _ in 0..32 {
        assert_eq!(msm_cont.step_opm_sample(), msm_restored.step_opm_sample());
        assert_eq!(msm_cont.dma_request(), msm_restored.dma_request());
    }
    assert_eq!(msm_cont.to_bytes(), msm_restored.to_bytes());

    // 3. Validation errors on corrupted binary snapshots.
    let mut bad_opm = opm_bytes;
    bad_opm[0] = b'X';
    assert_eq!(Ym2151::from_bytes(&bad_opm), Err(StateError::InvalidMagic));
    bad_opm = opm_bytes;
    bad_opm[4] = 99;
    assert_eq!(
        Ym2151::from_bytes(&bad_opm),
        Err(StateError::UnsupportedVersion(99))
    );
    assert_eq!(
        Ym2151::from_slice(&opm_bytes[..10]),
        Err(StateError::InvalidLength {
            expected: YM2151_STATE_BYTES,
            actual: 10
        })
    );

    let mut bad_msm = msm_bytes;
    bad_msm[0] = b'Z';
    assert_eq!(Msm6258::from_bytes(&bad_msm), Err(StateError::InvalidMagic));
    bad_msm = msm_bytes;
    bad_msm[16] = 99; // invalid step_index > 48
    assert_eq!(
        Msm6258::from_bytes(&bad_msm),
        Err(StateError::CorruptField("step_index"))
    );
    assert_eq!(
        Msm6258::from_slice(&msm_bytes[..5]),
        Err(StateError::InvalidLength {
            expected: MSM6258_STATE_BYTES,
            actual: 5
        })
    );
}

#[cfg(feature = "serde")]
#[test]
fn serde_postcard_and_json_savestate_roundtrip() {
    let mut opm = Ym2151::new_x68k();
    setup_rich_4op_patch(&mut opm, 2, 1, 6, 0xC0);
    opm.write_reg(0x0F, 0x8A);
    opm.write_reg(0x18, 0xD4);
    opm.write_reg(0x19, 0x44);
    opm.write_reg(0x19, 0xB2);
    opm.write_reg(0x1B, 0x42);
    for _ in 0..200 {
        let _ = opm.step_sample_i16();
    }

    let bin = postcard::to_allocvec(&opm).expect("postcard serialize Ym2151");
    let mut from_bin: Ym2151 = postcard::from_bytes(&bin).expect("postcard deserialize Ym2151");
    let json = serde_json::to_string(&opm).expect("json serialize Ym2151");
    let mut from_json: Ym2151 = serde_json::from_str(&json).expect("json deserialize Ym2151");
    assert_eq!(opm, from_bin);
    assert_eq!(opm, from_json);

    let mut opm_ref = opm.clone();
    for _ in 0..256 {
        let r = opm_ref.step_sample_i16();
        assert_eq!(r, from_bin.step_sample_i16());
        assert_eq!(r, from_json.step_sample_i16());
    }

    let mut msm = Msm6258::new();
    msm.write_command(MSM6258_CMD_PLAY);
    msm.write_data(0x4E);
    msm.write_data(0x92);
    msm.step_cycles(600);

    let m_bin = postcard::to_allocvec(&msm).expect("postcard serialize Msm6258");
    let mut m_from_bin: Msm6258 =
        postcard::from_bytes(&m_bin).expect("postcard deserialize Msm6258");
    let m_json = serde_json::to_string(&msm).expect("json serialize Msm6258");
    let mut m_from_json: Msm6258 = serde_json::from_str(&m_json).expect("json deserialize Msm6258");
    assert_eq!(msm, m_from_bin);
    assert_eq!(msm, m_from_json);

    let mut m_ref = msm.clone();
    for _ in 0..32 {
        let r = m_ref.step_opm_sample();
        assert_eq!(r, m_from_bin.step_opm_sample());
        assert_eq!(r, m_from_json.step_opm_sample());
    }
}

#[cfg(feature = "alloc")]
#[test]
fn alloc_helpers_and_snapshot_reset_roundtrip() {
    use wasmulator_sound_opm::{decode_adpcm_vec, encode_pcm12_vec};

    let pcm: Vec<i16> = (0..64)
        .map(|i| (((i as f64) * 0.25).sin() * 1200.0).round() as i16)
        .collect();
    let encoded = encode_pcm12_vec(&pcm);
    assert_eq!(encoded.len(), 32);
    let decoded = decode_adpcm_vec(&encoded);
    assert_eq!(decoded.len(), 64);

    let mut opm = Ym2151::new_x68k();
    setup_rich_4op_patch(&mut opm, 0, 4, 2, 0xC0);
    opm.step_sample_i16();
    let snap = opm.save_snapshot();
    let vec_bytes = opm.to_vec();
    assert_eq!(vec_bytes.len(), YM2151_STATE_BYTES);
    opm.reset();
    assert_eq!(opm.last_stereo_i16(), (0, 0));
    opm.load_snapshot(&snap);
    assert_eq!(opm.to_vec(), vec_bytes);

    let mut msm = Msm6258::new();
    msm.write_command(MSM6258_CMD_PLAY);
    msm.write_data(0x5A);
    msm.step_cycles(512);
    let m_snap = msm.save_snapshot();
    let m_vec = msm.to_vec();
    assert_eq!(m_vec.len(), MSM6258_STATE_BYTES);
    msm.reset();
    assert!(msm.is_idle());
    msm.load_snapshot(&m_snap);
    assert_eq!(msm.to_vec(), m_vec);
}

#[cfg(feature = "std")]
#[test]
fn std_error_trait_and_display() {
    let err: &dyn std::error::Error = &StateError::InvalidMagic;
    assert!(err.to_string().contains("magic"));
    let len_err = StateError::InvalidLength {
        expected: 36,
        actual: 12,
    };
    assert!(len_err.to_string().contains("36"));
}
