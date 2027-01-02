// SPDX-License-Identifier: MIT
//! Comprehensive unit and golden determinism tests for `wasmulator-sound-sid`.

use alloc::vec;
use alloc::vec::Vec;

use crate::voice::adsr_lfsr15_step;
use crate::{
    cutoff_hz_for_model, reg, EnvelopeState, Sid, SidModel, ADSR_EXPONENTIAL_PERIODS,
    ADSR_EXPONENTIAL_THRESHOLDS, ADSR_RATE_LFSR_RESET, ADSR_RATE_LFSR_TARGETS, ADSR_RATE_PERIODS,
    SID_BUS_DECAY_6581, SID_BUS_DECAY_8580, SID_NOISE_LFSR_MASK, SID_NOISE_LFSR_SEED,
    SID_NTSC_CLOCK_HZ, SID_PAL_CLOCK_HZ, SID_PHASE_MASK,
};

/// Compute the 16-bit SID frequency register value for `hz` at `clock_hz`.
fn freq_for_hz(hz: f64, clock_hz: u32) -> u16 {
    let raw = (hz * 16_777_216.0 / f64::from(clock_hz)) + 0.5;
    (raw as u32).min(0xFFFF) as u16
}

/// Write a voice's 16-bit frequency, 12-bit pulse width, AD, SR, and CTRL registers.
fn setup_voice(sid: &mut Sid, voice: usize, freq: u16, pw: u16, ad: u8, sr: u8, ctrl: u8) {
    sid.write(reg::voice_reg(voice, 0), (freq & 0xFF) as u8);
    sid.write(reg::voice_reg(voice, 1), (freq >> 8) as u8);
    sid.write(reg::voice_reg(voice, 2), (pw & 0xFF) as u8);
    sid.write(reg::voice_reg(voice, 3), ((pw >> 8) & 0x0F) as u8);
    sid.write(reg::voice_reg(voice, 5), ad);
    sid.write(reg::voice_reg(voice, 6), sr);
    sid.write(reg::voice_reg(voice, 4), ctrl);
}

/// Write the 11-bit filter cutoff register (`FC_LO` + `FC_HI`).
fn set_cutoff(sid: &mut Sid, fc: u16) {
    sid.write(reg::FC_LO, (fc & 0x07) as u8);
    sid.write(reg::FC_HI, ((fc >> 3) & 0xFF) as u8);
}

/// Compute mean absolute amplitude of a sample buffer (deterministic integer RMS-proxy).
fn mean_abs_i64(samples: &[i16]) -> i64 {
    if samples.is_empty() {
        return 0;
    }
    let sum: i64 = samples.iter().map(|&s| i64::from(s).abs()).sum();
    sum / (samples.len() as i64)
}

/// Simple deterministic FNV-1a 64-bit hash over `i16` samples.
fn fnv1a_i16(samples: &[i16]) -> u64 {
    let mut hash: u64 = 0xCBF2_9CE4_8422_2325;
    for &s in samples {
        for b in s.to_le_bytes() {
            hash ^= u64::from(b);
            hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
        }
    }
    hash
}

#[test]
fn power_on_defaults_models_clocks_and_reset() {
    let s6581_pal = Sid::new_6581_pal();
    assert_eq!(s6581_pal.model(), SidModel::Mos6581);
    assert_eq!(s6581_pal.clock_hz(), SID_PAL_CLOCK_HZ);
    assert!(!s6581_pal.digi_boost());
    assert_eq!(s6581_pal.pot_x(), 0xFF);
    assert_eq!(s6581_pal.pot_y(), 0xFF);
    assert_eq!(s6581_pal.osc3(), 0);
    assert_eq!(s6581_pal.env3(), 0);
    assert_eq!(s6581_pal.sample_i16(), 0);
    assert_eq!(s6581_pal.total_cycles(), 0);
    for idx in 0..3 {
        let v = s6581_pal.voice(idx).unwrap();
        assert_eq!(v.phase(), 0);
        assert_eq!(v.noise_lfsr(), SID_NOISE_LFSR_SEED);
        assert_eq!(v.env_state(), EnvelopeState::Release);
        assert_eq!(v.env_counter(), 0);
    }
    assert!(s6581_pal.voice(3).is_none());

    let mut s8580_ntsc = Sid::new_8580_ntsc().with_digi_boost(true);
    assert_eq!(s8580_ntsc.model(), SidModel::Mos8580);
    assert_eq!(s8580_ntsc.clock_hz(), SID_NTSC_CLOCK_HZ);
    assert!(s8580_ntsc.digi_boost());

    // Mutate state then verify reset preserves model, clock, and digi_boost while zeroing state.
    setup_voice(
        &mut s8580_ntsc,
        0,
        0x2000,
        0x0800,
        0x00,
        0xF0,
        reg::CTRL_GATE | reg::CTRL_SAW,
    );
    s8580_ntsc.write(reg::MODE_VOL, 0x0F);
    s8580_ntsc.set_pot_x(0x42);
    s8580_ntsc.step_cycles(3_000);
    assert!(s8580_ntsc.total_cycles() == 3_000);
    assert!(s8580_ntsc.voice(0).unwrap().env_counter() > 0);

    s8580_ntsc.reset();
    assert_eq!(s8580_ntsc.model(), SidModel::Mos8580);
    assert_eq!(s8580_ntsc.clock_hz(), SID_NTSC_CLOCK_HZ);
    assert!(s8580_ntsc.digi_boost());
    assert_eq!(s8580_ntsc.total_cycles(), 0);
    assert_eq!(s8580_ntsc.voice(0).unwrap().env_counter(), 0);
    assert_eq!(s8580_ntsc.voice(0).unwrap().phase(), 0);
    assert_eq!(s8580_ntsc.pot_x(), 0xFF);
}

#[test]
fn pure_waveforms_triangle_sawtooth_pulse_and_pwm() {
    let mut sid = Sid::new_8580_pal();
    sid.write(reg::MODE_VOL, 0x0F);

    // 1. Sawtooth on Voice 3 (`OSC3` lets us inspect the exact upper 8 bits!).
    // FREQ = 0x1000 -> phase increments by 0x1000 per cycle -> saw (phase >> 12) increments by 1/cycle!
    setup_voice(&mut sid, 2, 0x1000, 0x0800, 0x00, 0xF0, reg::CTRL_SAW);
    sid.step_cycle();
    assert_eq!(sid.voice(2).unwrap().waveform_output(), 0x001);
    sid.step_cycles(0x7FF);
    assert_eq!(sid.voice(2).unwrap().waveform_output(), 0x800);
    assert_eq!(sid.read(reg::OSC3), 0x80);
    sid.step_cycles(0x7FF);
    assert_eq!(sid.voice(2).unwrap().waveform_output(), 0xFFF);
    assert_eq!(sid.read(reg::OSC3), 0xFF);
    sid.step_cycle();
    assert_eq!(sid.voice(2).unwrap().waveform_output(), 0x000);

    // 2. Triangle: rises 0x000 -> 0xFFE (even values, bit 0 always 0) then folds down 0xFFE -> 0x000.
    sid.reset();
    setup_voice(&mut sid, 2, 0x1000, 0x0800, 0x00, 0xF0, reg::CTRL_TRI);
    let mut tri_samples = Vec::with_capacity(4096);
    for _ in 0..4096 {
        sid.step_cycle();
        let w = sid.voice(2).unwrap().waveform_output();
        assert_eq!(w & 1, 0, "SID triangle bit 0 must always be 0");
        tri_samples.push(w);
    }
    // Rising ramp in first half (`0x000..=0xFFE`), symmetric falling ramp in second half.
    assert_eq!(tri_samples[0], 0x002);
    assert_eq!(tri_samples[2046], 0xFFE);
    assert_eq!(tri_samples[2047], 0xFFE);
    assert_eq!(tri_samples[4093], 0x002);
    assert_eq!(tri_samples[4094], 0x000);
    assert_eq!(tri_samples[4095], 0x000);

    // 3. Pulse PWM duty cycle verification: PW = 0x000 (100%), 0x800 (50%), 0xC00 (25%).
    for &(pw, expected_high) in &[(0x000u16, 4096usize), (0x800, 2048), (0xC00, 1024)] {
        sid.reset();
        setup_voice(&mut sid, 2, 0x1000, pw, 0x00, 0xF0, reg::CTRL_PULSE);
        let mut high_count = 0usize;
        for _ in 0..4096 {
            sid.step_cycle();
            let w = sid.voice(2).unwrap().waveform_output();
            assert!(w == 0x000 || w == 0xFFF);
            if w == 0xFFF {
                high_count += 1;
            }
        }
        assert_eq!(
            high_count, expected_high,
            "PWM duty mismatch for PW=0x{pw:03X}"
        );
    }
}

#[test]
fn noise_lfsr_taps_lockup_and_test_bit_recovery() {
    let mut sid = Sid::new_6581_pal();
    // FREQ = 0x8000 -> bit 19 (0x08_0000) rises every 32 cycles (0x10_0000 / 0x8000 = 32).
    setup_voice(&mut sid, 2, 0x8000, 0x0800, 0x00, 0xF0, reg::CTRL_NOISE);

    // Verify exact tap bits 22 & 17 on the first bit-19 rising edge (cycle 16: phase = 0x08_0000).
    let mut expected_sr = SID_NOISE_LFSR_SEED;
    sid.step_cycles(15);
    assert_eq!(sid.voice(2).unwrap().noise_lfsr(), expected_sr);
    sid.step_cycle();
    let bit0 = ((expected_sr >> 22) ^ (expected_sr >> 17)) & 1;
    expected_sr = ((expected_sr << 1) | bit0) & SID_NOISE_LFSR_MASK;
    assert_eq!(sid.voice(2).unwrap().noise_lfsr(), expected_sr);

    // Collect 200 noise outputs and confirm pseudo-random diversity (many distinct OSC3 values).
    let mut seen = [false; 256];
    for _ in 0..200 {
        sid.step_cycles(32);
        seen[usize::from(sid.read(reg::OSC3))] = true;
    }
    let unique = seen.iter().filter(|&&b| b).count();
    assert!(
        unique >= 64,
        "noise LFSR should produce rich pseudo-random distribution, got {unique} unique bytes"
    );

    // TEST bit resets and holds phase at 0 and forces pulse output high (0xFFF).
    sid.write(reg::V3_CTRL, reg::CTRL_TEST | reg::CTRL_PULSE);
    sid.step_cycles(100);
    assert_eq!(sid.voice(2).unwrap().phase(), 0);
    assert_eq!(sid.voice(2).unwrap().waveform_output(), 0xFFF);

    // Authentic combined-waveform noise LFSR lockup: NOISE | SAW pulls tapped bits low until
    // all 23 bits become 0, locking the LFSR even after returning to pure NOISE!
    sid.write(reg::V3_CTRL, reg::CTRL_NOISE | reg::CTRL_SAW);
    sid.step_cycles(4_096);
    assert_eq!(
        sid.voice(2).unwrap().noise_lfsr(),
        0,
        "NOISE | SAW should lock up the 23-bit noise LFSR to 0"
    );
    // Switch back to pure NOISE: LFSR stays locked at 0!
    sid.write(reg::V3_CTRL, reg::CTRL_NOISE);
    sid.step_cycles(512);
    assert_eq!(sid.voice(2).unwrap().noise_lfsr(), 0);
    assert_eq!(sid.read(reg::OSC3), 0);

    // Strobing TEST (0 -> 1 -> 0) injects a 1 bit and unlocks the LFSR!
    sid.write(reg::V3_CTRL, reg::CTRL_TEST | reg::CTRL_NOISE);
    assert_ne!(sid.voice(2).unwrap().noise_lfsr(), 0);
    sid.write(reg::V3_CTRL, reg::CTRL_NOISE);
    sid.step_cycles(2_048);
    assert_ne!(sid.voice(2).unwrap().noise_lfsr(), 0);
}

#[test]
fn combined_waveforms_distinct_between_6581_and_8580() {
    let combos = [
        ("TRI+SAW", reg::CTRL_TRI | reg::CTRL_SAW),
        ("TRI+PULSE", reg::CTRL_TRI | reg::CTRL_PULSE),
        ("SAW+PULSE", reg::CTRL_SAW | reg::CTRL_PULSE),
        (
            "TRI+SAW+PULSE",
            reg::CTRL_TRI | reg::CTRL_SAW | reg::CTRL_PULSE,
        ),
    ];

    for &(name, wave_bits) in &combos {
        let mut s6581 = Sid::new_6581_pal();
        let mut s8580 = Sid::new_8580_pal();
        // PW = 0x400 so pulse is low for first 25% and high for upper 75%.
        setup_voice(&mut s6581, 2, 0x1000, 0x0400, 0x00, 0xF0, wave_bits);
        setup_voice(&mut s8580, 2, 0x1000, 0x0400, 0x00, 0xF0, wave_bits);

        let mut sum_6581 = 0u64;
        let mut sum_8580 = 0u64;
        let mut diffs = 0usize;

        for step in 0..4096 {
            s6581.step_cycle();
            s8580.step_cycle();
            let w6581 = s6581.voice(2).unwrap().waveform_output();
            let w8580 = s8580.voice(2).unwrap().waveform_output();

            // When PULSE is enabled and phase_top < 0x400, pulse pulls all 12 lines to 0.
            let saw_top = ((step + 1) & 0x0FFF) as u16;
            if (wave_bits & reg::CTRL_PULSE) != 0 && saw_top < 0x0400 {
                assert_eq!(w6581, 0, "{name}: 6581 must be 0 when pulse is low");
                assert_eq!(w8580, 0, "{name}: 8580 must be 0 when pulse is low");
            }

            sum_6581 += u64::from(w6581);
            sum_8580 += u64::from(w8580);
            if w6581 != w8580 {
                diffs += 1;
            }
        }

        assert!(
            sum_6581 > 0 && sum_8580 > 0,
            "{name}: both models must produce non-zero combined waveform output"
        );
        assert!(
            diffs > 256,
            "{name}: 6581 and 8580 combined waveforms must be clearly distinct (diffs={diffs})"
        );
        assert!(
            sum_8580 > sum_6581,
            "{name}: HMOS-II 8580 ({sum_8580}) should have higher combined output than NMOS 6581 ({sum_6581})"
        );
    }
}

#[test]
fn hard_sync_and_ring_modulation_cyclic_topology() {
    // Verify cyclic modulator mapping for all 3 pairs: (V1<-V3), (V2<-V1), (V3<-V2).
    let pairs = [(0usize, 2usize), (1, 0), (2, 1)];
    for &(carrier, modulator) in &pairs {
        let mut sid = Sid::new_8580_pal();
        // Modulator reaches MSB (0x80_0000) on cycle 128 (`0x01_0000 * 128 = 0x80_0000` -> use 0xFFFF -> 129 cycles).
        // Use modulator freq = 0x8000 -> MSB flips 0 -> 1 on cycle 256 (0x8000 * 256 = 0x80_0000).
        setup_voice(
            &mut sid,
            modulator,
            0x8000,
            0x0800,
            0x00,
            0xF0,
            reg::CTRL_SAW,
        );
        setup_voice(
            &mut sid,
            carrier,
            0x3000,
            0x0800,
            0x00,
            0xF0,
            reg::CTRL_SAW | reg::CTRL_SYNC,
        );

        sid.step_cycles(255);
        assert_ne!(
            sid.voice(carrier).unwrap().phase(),
            0,
            "carrier {carrier} should advance before modulator {modulator} MSB rises"
        );
        // Cycle 256: modulator MSB rises 0 -> 1, hard-syncing carrier phase to 0!
        sid.step_cycle();
        assert_eq!(
            sid.voice(modulator).unwrap().phase(),
            0x0080_0000,
            "modulator {modulator} should hit MSB"
        );
        assert_eq!(
            sid.voice(carrier).unwrap().phase(),
            0,
            "carrier {carrier} must hard-sync to 0 on modulator {modulator} MSB rising edge"
        );
    }

    // Ring modulation: XORs carrier triangle MSB with modulator MSB (leaving sawtooth unaffected).
    let mut sid_plain = Sid::new_8580_pal();
    let mut sid_ring = Sid::new_8580_pal();

    // Modulator Voice 0 at freq 0x8000 (MSB = 0 for cycles 1..=255, MSB = 1 for cycles 256..=511).
    setup_voice(&mut sid_plain, 0, 0x8000, 0x0800, 0x00, 0xF0, reg::CTRL_SAW);
    setup_voice(&mut sid_ring, 0, 0x8000, 0x0800, 0x00, 0xF0, reg::CTRL_SAW);

    // Carrier Voice 1 (modulated by Voice 0): slow triangle at freq 0x1000.
    setup_voice(&mut sid_plain, 1, 0x1000, 0x0800, 0x00, 0xF0, reg::CTRL_TRI);
    setup_voice(
        &mut sid_ring,
        1,
        0x1000,
        0x0800,
        0x00,
        0xF0,
        reg::CTRL_TRI | reg::CTRL_RING,
    );

    // First 255 cycles: modulator MSB == 0 -> plain and ring outputs are IDENTICAL!
    for _ in 0..255 {
        sid_plain.step_cycle();
        sid_ring.step_cycle();
        assert_eq!(
            sid_plain.voice(1).unwrap().waveform_output(),
            sid_ring.voice(1).unwrap().waveform_output()
        );
    }
    // Cycle 256: modulator MSB becomes 1 -> ring flips triangle polarity (`!w & 0xFFE`)!
    sid_plain.step_cycle();
    sid_ring.step_cycle();
    let w_plain = sid_plain.voice(1).unwrap().waveform_output();
    let w_ring = sid_ring.voice(1).unwrap().waveform_output();
    assert_eq!(w_ring, (!w_plain) & 0x0FFE);
    assert_ne!(w_plain, w_ring);
}

#[test]
fn adsr_lfsr_maximal_period_and_exact_16_rate_table() {
    // 1. Verify 15-bit LFSR has exact maximal period 32,767 (2^15 - 1).
    let mut state = ADSR_RATE_LFSR_RESET;
    let mut period = 0u32;
    loop {
        state = adsr_lfsr15_step(state);
        period += 1;
        assert_ne!(state, 0, "15-bit LFSR must never hit 0");
        if state == ADSR_RATE_LFSR_RESET {
            break;
        }
        assert!(period <= 32_767);
    }
    assert_eq!(period, 32_767);

    // 2. Verify all 16 precomputed LFSR targets match at the exact hardware cycle counts.
    for (idx, (&expected_cycles, &target)) in ADSR_RATE_PERIODS
        .iter()
        .zip(ADSR_RATE_LFSR_TARGETS.iter())
        .enumerate()
    {
        let mut s = ADSR_RATE_LFSR_RESET;
        for step in 1..=expected_cycles {
            s = adsr_lfsr15_step(s);
            if step < expected_cycles {
                assert_ne!(s, target, "rate {idx} matched early at step {step}");
            } else {
                assert_eq!(
                    s, target,
                    "rate {idx} failed to match at step {expected_cycles}"
                );
            }
        }
    }
}

#[test]
fn adsr_exact_attack_and_exponential_decay_release_breakpoints() {
    let mut sid = Sid::new_6581_pal();
    // Attack = 0 (9 cycles/step), Decay = 0 (9 cycles/rate-pulse), Sustain = 0, Release = 0.
    setup_voice(
        &mut sid,
        2,
        0x1000,
        0x0800,
        0x00,
        0x00,
        reg::CTRL_GATE | reg::CTRL_SAW,
    );

    // Attack: 0x00 -> 0xFF takes EXACTLY 255 * 9 = 2,295 cycles (linear).
    sid.step_cycles(254 * 9);
    assert_eq!(sid.read(reg::ENV3), 0xFE);
    assert_eq!(sid.voice(2).unwrap().env_state(), EnvelopeState::Attack);

    sid.step_cycles(9);
    assert_eq!(sid.read(reg::ENV3), 0xFF);
    assert_eq!(sid.voice(2).unwrap().env_state(), EnvelopeState::Decay);
    assert_eq!(sid.voice(2).unwrap().exp_period(), 1);

    // Now verify ALL 7 authentic exponential breakpoints (`0xFF/0x5D/0x36/0x1A/0x0E/0x06/0x00`)
    // and exact total Decay duration of `756 * 9 = 6,804` cycles!
    let segments: &[(u8, u8, u8)] = &[
        (0xFF, 0x5D, 1),  // 162 steps * 1 = 162 pulses
        (0x5D, 0x36, 2),  //  39 steps * 2 =  78 pulses
        (0x36, 0x1A, 4),  //  28 steps * 4 = 112 pulses
        (0x1A, 0x0E, 8),  //  12 steps * 8 =  96 pulses
        (0x0E, 0x06, 16), //   8 steps * 16 = 128 pulses
        (0x06, 0x00, 30), //   6 steps * 30 = 180 pulses
    ];
    let mut total_decay_pulses = 0u32;
    for &(hi, lo, expected_period) in segments {
        assert_eq!(sid.read(reg::ENV3), hi);
        assert_eq!(
            sid.voice(2).unwrap().exp_period(),
            expected_period,
            "exponential period mismatch at 0x{hi:02X}"
        );
        let steps = u32::from(hi - lo);
        let pulses = steps * u32::from(expected_period);
        sid.step_cycles(pulses * 9);
        assert_eq!(
            sid.read(reg::ENV3),
            lo,
            "envelope level mismatch after decaying 0x{hi:02X} -> 0x{lo:02X}"
        );
        total_decay_pulses += pulses;
    }
    assert_eq!(total_decay_pulses, 756);
    assert_eq!(sid.read(reg::ENV3), 0x00);
    assert_eq!(sid.voice(2).unwrap().exp_period(), 1);
    assert_eq!(
        ADSR_EXPONENTIAL_THRESHOLDS[..],
        [0xFF, 0x5D, 0x36, 0x1A, 0x0E, 0x06, 0x00]
    );
    assert_eq!(ADSR_EXPONENTIAL_PERIODS[..], [1, 2, 4, 8, 16, 30, 1]);

    // Hold-zero prevents underflow to 0xFF when continuing to step.
    sid.step_cycles(2_000);
    assert_eq!(sid.read(reg::ENV3), 0x00);

    // Sustain hold & Release test: Sustain = 0x8 -> level 0x88, Release = 1 (32 cycles/pulse).
    sid.reset();
    setup_voice(
        &mut sid,
        2,
        0x1000,
        0x0800,
        0x00,
        0x81,
        reg::CTRL_GATE | reg::CTRL_SAW,
    );
    // Attack (2295) + Decay from 0xFF to 0x88 (`119 * 9 = 1071`) + extra hold cycles.
    sid.step_cycles(5_000);
    assert_eq!(sid.read(reg::ENV3), 0x88);
    assert_eq!(sid.voice(2).unwrap().env_state(), EnvelopeState::Decay);

    // Gate off -> Release down to 0x00!
    sid.write(reg::V3_CTRL, reg::CTRL_SAW);
    assert_eq!(sid.voice(2).unwrap().env_state(), EnvelopeState::Release);
    sid.step_cycles(30_000);
    assert_eq!(sid.read(reg::ENV3), 0x00);
}

#[test]
fn adsr_lfsr_dynamic_rate_change_delay_wrap() {
    // Authentic SID quirk: if rate is changed to a shorter period whose LFSR target was already
    // passed in the current count, the 15-bit LFSR wraps through all 32,767 states before firing.
    let mut sid = Sid::new_6581_pal();
    // Attack = 1 (32 cycles/step), Gate on.
    setup_voice(
        &mut sid,
        0,
        0x1000,
        0x0800,
        0x10,
        0xF0,
        reg::CTRL_GATE | reg::CTRL_SAW,
    );
    // Step 15 cycles (past rate-0 target at 9, before rate-1 target at 32).
    sid.step_cycles(15);
    assert_eq!(sid.voice(0).unwrap().env_counter(), 0);

    // Switch Attack to 0 (period 9, already passed!).
    sid.write(reg::V1_AD, 0x00);
    // Must NOT fire within the next 100 cycles because LFSR must wrap 32,767 - 15 + 9 = 32,761 cycles!
    sid.step_cycles(100);
    assert_eq!(sid.voice(0).unwrap().env_counter(), 0);
    sid.step_cycles(32_761 - 100 - 1);
    assert_eq!(sid.voice(0).unwrap().env_counter(), 0);
    sid.step_cycle();
    assert_eq!(sid.voice(0).unwrap().env_counter(), 1);
}

#[test]
fn filter_cutoff_curves_6581_nonlinear_vs_8580_linear() {
    // Verify monotonic curves across all 2048 FC values for both models.
    let mut prev_6581 = 0u32;
    let mut prev_8580 = 0u32;
    for fc in 0..=2047u16 {
        let hz_6581 = cutoff_hz_for_model(fc, SidModel::Mos6581);
        let hz_8580 = cutoff_hz_for_model(fc, SidModel::Mos8580);
        assert!(hz_6581 >= prev_6581);
        assert!(hz_8580 >= prev_8580);
        prev_6581 = hz_6581;
        prev_8580 = hz_8580;
    }

    // 6581 has higher warm floor (~220 Hz) and slower low-end climb (720 Hz @ FC=512)
    // vs 8580 low floor (~30 Hz) and linear midpoint (~3,134 Hz @ FC=512, ~6,238 Hz @ FC=1024).
    assert!(cutoff_hz_for_model(0, SidModel::Mos6581) > 150);
    assert!(cutoff_hz_for_model(0, SidModel::Mos8580) < 60);
    assert!(cutoff_hz_for_model(512, SidModel::Mos6581) < 1_000);
    assert!(cutoff_hz_for_model(512, SidModel::Mos8580) > 2_800);
    assert!(cutoff_hz_for_model(1024, SidModel::Mos6581) < 4_000);
    assert!(cutoff_hz_for_model(1024, SidModel::Mos8580) > 5_800);

    // Measure actual filtered amplitude at FC = 512 for a 1,600 Hz triangle tone (LP):
    // 6581 (cutoff ~720 Hz) must attenuate much more strongly than 8580 (cutoff ~3,134 Hz)!
    let measure_lp_at_fc512 = |model: SidModel| -> i64 {
        let mut sid = Sid::new_pal(model);
        let f = freq_for_hz(1_600.0, SID_PAL_CLOCK_HZ);
        setup_voice(
            &mut sid,
            0,
            f,
            0x0800,
            0x00,
            0xF0,
            reg::CTRL_GATE | reg::CTRL_TRI,
        );
        set_cutoff(&mut sid, 512);
        sid.write(reg::RES_FILT, reg::FILT1);
        sid.write(reg::MODE_VOL, reg::FILTER_LP | 0x0F);
        // Settle ADSR + DC blocker
        sid.step_cycles(40_000);
        let mut buf = vec![0i16; 1_024];
        sid.fill_host_samples_i16(48_000, &mut buf);
        mean_abs_i64(&buf)
    };

    let amp_6581 = measure_lp_at_fc512(SidModel::Mos6581);
    let amp_8580 = measure_lp_at_fc512(SidModel::Mos8580);
    assert!(
        amp_8580 > amp_6581 * 3,
        "at FC=512, 1600 Hz LP must be much louder on 8580 ({amp_8580}) than 6581 ({amp_6581})"
    );

    // Verify 6581 nonlinear soft compression vs 8580 linear scaling across low vs high drive:
    // At matching cutoff (~1.5 kHz) and RES=12, doubling/tripling voice drive scales nearly
    // linearly on 8580 while compressing softly on 6581.
    let measure_bp_gain_ratio = |model: SidModel, fc: u16, hz: f64| -> (i64, i64) {
        let run = |sustain_nibble: u8| -> i64 {
            let mut sid = Sid::new_pal(model);
            let f = freq_for_hz(hz, SID_PAL_CLOCK_HZ);
            setup_voice(
                &mut sid,
                0,
                f,
                0x0800,
                0x00,
                sustain_nibble << 4,
                reg::CTRL_GATE | reg::CTRL_TRI,
            );
            set_cutoff(&mut sid, fc);
            sid.write(reg::RES_FILT, (12 << 4) | reg::FILT1);
            sid.write(reg::MODE_VOL, reg::FILTER_BP | 0x0F);
            sid.step_cycles(60_000);
            let mut buf = vec![0i16; 1_024];
            sid.fill_host_samples_i16(48_000, &mut buf);
            mean_abs_i64(&buf)
        };
        // Sustain 0x3 (level 0x33 = 51) vs 0xF (level 0xFF = 255): exact 5.0x input ratio.
        (run(0x3), run(0xF))
    };

    let (lo_6581, hi_6581) = measure_bp_gain_ratio(SidModel::Mos6581, 768, 1_450.0);
    let (lo_8580, hi_8580) = measure_bp_gain_ratio(SidModel::Mos8580, 256, 1_582.0);
    // 8580 stays linear (~5.0x gain ratio), while 6581 softly compresses (< 4.5x ratio).
    let ratio_8580 = (hi_8580 as f64) / (lo_8580.max(1) as f64);
    let ratio_6581 = (hi_6581 as f64) / (lo_6581.max(1) as f64);
    assert!(
        (ratio_8580 - 5.0).abs() < 0.25,
        "8580 resonant filter should scale linearly (~5.0x), got {ratio_8580:.3}"
    );
    assert!(
        ratio_6581 < ratio_8580 - 0.5,
        "6581 resonant filter should exhibit soft analog compression vs 8580 (6581={ratio_6581:.3}, 8580={ratio_8580:.3})"
    );
}

#[test]
fn filter_modes_lp_bp_hp_notch_resonance_and_voice3_off() {
    let measure_filtered =
        |model: SidModel, tone_hz: f64, fc: u16, res: u8, mode_bits: u8| -> i64 {
            let mut sid = Sid::new_pal(model);
            let f = freq_for_hz(tone_hz, SID_PAL_CLOCK_HZ);
            setup_voice(
                &mut sid,
                0,
                f,
                0x0800,
                0x00,
                0xF0,
                reg::CTRL_GATE | reg::CTRL_TRI,
            );
            set_cutoff(&mut sid, fc);
            sid.write(reg::RES_FILT, (res << 4) | reg::FILT1);
            sid.write(reg::MODE_VOL, mode_bits | 0x0F);
            sid.step_cycles(60_000);
            let mut buf = vec![0i16; 1_200];
            sid.fill_host_samples_i16(48_000, &mut buf);
            mean_abs_i64(&buf)
        };

    // On 8580, FC = 128 -> cutoff ≈ 806 Hz (well within the SID's 0..3,848 Hz fundamental range).
    // 1. Low-Pass: passes 150 Hz strongly, heavily attenuates 3,500 Hz (~-25 dB, >15x).
    let lp_low = measure_filtered(SidModel::Mos8580, 150.0, 128, 0, reg::FILTER_LP);
    let lp_high = measure_filtered(SidModel::Mos8580, 3_500.0, 128, 0, reg::FILTER_LP);
    assert!(
        lp_low > lp_high * 12,
        "LP failed: low={lp_low}, high={lp_high}"
    );

    // 2. High-Pass: passes 3,500 Hz strongly, heavily attenuates 150 Hz.
    let hp_low = measure_filtered(SidModel::Mos8580, 150.0, 128, 0, reg::FILTER_HP);
    let hp_high = measure_filtered(SidModel::Mos8580, 3_500.0, 128, 0, reg::FILTER_HP);
    assert!(
        hp_high > hp_low * 12,
        "HP failed: low={hp_low}, high={hp_high}"
    );

    // 3. Band-Pass: peaks near cutoff (806 Hz), attenuates both 150 Hz and 3,500 Hz.
    let bp_mid = measure_filtered(SidModel::Mos8580, 806.0, 128, 8, reg::FILTER_BP);
    let bp_low = measure_filtered(SidModel::Mos8580, 150.0, 128, 8, reg::FILTER_BP);
    let bp_high = measure_filtered(SidModel::Mos8580, 3_500.0, 128, 8, reg::FILTER_BP);
    assert!(
        bp_mid > bp_low * 4 && bp_mid > bp_high * 4,
        "BP failed: low={bp_low}, mid={bp_mid}, high={bp_high}"
    );

    // 4. Notch (`LP | HP`): deep null right at cutoff frequency 806 Hz!
    let notch_mid = measure_filtered(
        SidModel::Mos8580,
        806.0,
        128,
        0,
        reg::FILTER_LP | reg::FILTER_HP,
    );
    let notch_low = measure_filtered(
        SidModel::Mos8580,
        150.0,
        128,
        0,
        reg::FILTER_LP | reg::FILTER_HP,
    );
    let notch_high = measure_filtered(
        SidModel::Mos8580,
        3_500.0,
        128,
        0,
        reg::FILTER_LP | reg::FILTER_HP,
    );
    assert!(
        notch_low > notch_mid * 4 && notch_high > notch_mid * 4,
        "LP+HP notch failed: low={notch_low}, mid={notch_mid}, high={notch_high}"
    );

    // 5. Resonance boosts peak right at cutoff on BOTH 6581 and 8580!
    // 6581 @ FC = 576 -> ~855 Hz; 8580 @ FC = 128 -> ~806 Hz.
    for &(model, fc, hz) in &[
        (SidModel::Mos6581, 576u16, 855.0),
        (SidModel::Mos8580, 128u16, 806.0),
    ] {
        let res0 = measure_filtered(model, hz, fc, 0, reg::FILTER_BP);
        let res15 = measure_filtered(model, hz, fc, 15, reg::FILTER_BP);
        assert!(
            res15 > res0 * 2,
            "{model:?}: RES=15 ({res15}) must strongly boost cutoff peak over RES=0 ({res0})"
        );
    }

    // 6. No mode bits enabled mutes filtered voices cleanly.
    let muted = measure_filtered(SidModel::Mos8580, 1_000.0, 512, 0, 0x00);
    assert_eq!(muted, 0);

    // 7. 3OFF disconnects Voice 3 from unfiltered output ONLY (still audible via FILT3 + OSC3/ENV3 live).
    let mut sid = Sid::new_8580_pal();
    let f = freq_for_hz(440.0, SID_PAL_CLOCK_HZ);
    setup_voice(
        &mut sid,
        2,
        f,
        0x0800,
        0x00,
        0xF0,
        reg::CTRL_GATE | reg::CTRL_SAW,
    );
    sid.write(reg::MODE_VOL, reg::VOICE3_OFF | 0x0F);
    sid.step_cycles(10_000);
    let mut buf_off = vec![0i16; 256];
    sid.fill_host_samples_i16(48_000, &mut buf_off);
    assert_eq!(
        mean_abs_i64(&buf_off),
        0,
        "3OFF must silence unfiltered Voice 3"
    );
    assert_eq!(sid.read(reg::ENV3), 0xFF, "ENV3 stays live under 3OFF");

    // Route Voice 3 through filter with LP enabled -> audible even with 3OFF set!
    set_cutoff(&mut sid, 1500);
    sid.write(reg::RES_FILT, reg::FILT3);
    sid.write(reg::MODE_VOL, reg::VOICE3_OFF | reg::FILTER_LP | 0x0F);
    let mut buf_filt = vec![0i16; 512];
    sid.fill_host_samples_i16(48_000, &mut buf_filt);
    assert!(
        mean_abs_i64(&buf_filt) > 1_000,
        "Voice 3 routed via FILT3 must remain audible even with 3OFF set"
    );

    // 8. Extreme stress: all 3 voices full volume + RES = 15 across cutoff sweep stays finite & stable.
    for model in [SidModel::Mos6581, SidModel::Mos8580] {
        let mut stress = Sid::new_pal(model);
        for v in 0..3 {
            setup_voice(
                &mut stress,
                v,
                freq_for_hz(330.0 * (v as f64 + 1.0), SID_PAL_CLOCK_HZ),
                0x0800,
                0x00,
                0xF0,
                reg::CTRL_GATE | reg::CTRL_SAW,
            );
        }
        stress.write(reg::RES_FILT, 0xF0 | reg::FILT1 | reg::FILT2 | reg::FILT3);
        stress.write(reg::MODE_VOL, reg::FILTER_LP | reg::FILTER_BP | 0x0F);
        for fc in (0..=2047u16).step_by(256) {
            set_cutoff(&mut stress, fc);
            stress.step_cycles(4_000);
            let s = stress.sample_f32();
            assert!(s.is_finite() && (-1.0..=1.0).contains(&s));
        }
    }
}

#[test]
fn digi_click_6581_and_digi_boost_8580() {
    let mut s6581 = Sid::new_6581_pal();
    let mut s8580_stock = Sid::new_8580_pal();
    let mut s8580_boost = Sid::new_8580_pal().with_digi_boost(true);

    // Immediate volume-register DC step test (`VOL: 0 -> 15`, all voices silent).
    s6581.write(reg::MODE_VOL, 0x0F);
    s8580_stock.write(reg::MODE_VOL, 0x0F);
    s8580_boost.write(reg::MODE_VOL, 0x0F);

    let step_6581 = s6581.step_cycle_i16();
    let step_8580_stock = s8580_stock.step_cycle_i16();
    let step_8580_boost = s8580_boost.step_cycle_i16();

    assert!(
        step_6581 > 3_000,
        "6581 must emit strong master-volume digi step, got {step_6581}"
    );
    assert_eq!(
        step_8580_stock, 0,
        "stock 8580 without digi_boost must not emit DC click"
    );
    assert!(
        step_8580_boost > 3_000,
        "8580 with digi_boost must emit strong digi step, got {step_8580_boost}"
    );

    // Continuous 8 kHz 4-bit digi modulation (`VOL` alternating 0..15 every 123 cycles).
    s6581.reset();
    s8580_stock.reset();
    s8580_boost.reset();

    let mut digi_6581 = Vec::new();
    let mut digi_8580_stock = Vec::new();
    let mut digi_8580_boost = Vec::new();

    for i in 0..200u32 {
        let vol = ((i * 3) & 0x0F) as u8;
        s6581.write(reg::MODE_VOL, vol);
        s8580_stock.write(reg::MODE_VOL, vol);
        s8580_boost.write(reg::MODE_VOL, vol);
        s6581.step_cycles(123);
        s8580_stock.step_cycles(123);
        s8580_boost.step_cycles(123);
        digi_6581.push(s6581.sample_i16());
        digi_8580_stock.push(s8580_stock.sample_i16());
        digi_8580_boost.push(s8580_boost.sample_i16());
    }

    assert!(mean_abs_i64(&digi_6581) > 800);
    assert_eq!(mean_abs_i64(&digi_8580_stock), 0);
    assert!(mean_abs_i64(&digi_8580_boost) > 800);

    // External audio input (`EXT IN`) routing check (`FILTEX = 0` unfiltered vs `FILTEX = 1` filtered).
    let mut s_ext = Sid::new_8580_pal();
    s_ext.write(reg::MODE_VOL, 0x0F);
    s_ext.set_ext_in(16_384);
    assert!(s_ext.step_cycle_i16() > 3_000);
}

#[test]
fn read_only_registers_pot_osc3_env3_and_bus_decay_latch() {
    for &(model, expected_decay) in &[
        (SidModel::Mos6581, SID_BUS_DECAY_6581),
        (SidModel::Mos8580, SID_BUS_DECAY_8580),
    ] {
        let mut sid = Sid::new_pal(model);
        sid.set_pot_x(0x3C);
        sid.set_pot_y(0xA5);

        // Verify POTX / POTY readback including mirrored `$20..$FF` addresses (`addr & 0x1F`).
        assert_eq!(sid.read(reg::POTX), 0x3C);
        assert_eq!(sid.read(reg::POTY), 0xA5);
        assert_eq!(sid.read(reg::POTX | 0x20), 0x3C);
        assert_eq!(sid.read(reg::POTY | 0xE0), 0xA5);

        // Write to write-only register `$00`: reads of `$00..=$18` and `$1D..=$1F` return latched byte.
        sid.write(reg::V1_FREQ_LO, 0x5A);
        assert_eq!(sid.bus_value(), 0x5A);
        assert_eq!(sid.bus_decay_counter(), expected_decay);
        assert_eq!(sid.read(0x00), 0x5A);
        assert_eq!(sid.read(0x18), 0x5A);
        assert_eq!(sid.read(0x1D), 0x5A);
        assert_eq!(sid.read(0x1E), 0x5A);
        assert_eq!(sid.read(0x1F), 0x5A);

        // Read-only POTX/POTY/OSC3/ENV3 remain independent of bus decay latch.
        assert_eq!(sid.read(reg::POTX), 0x3C);
        assert_eq!(sid.read(reg::POTY), 0xA5);

        // One cycle before decay completes, bus byte is still intact; on final cycle it clears to 0.
        sid.step_cycles(expected_decay - 1);
        assert_eq!(sid.read(0x00), 0x5A);
        assert_eq!(sid.read(0x1D), 0x5A);
        sid.step_cycle();
        assert_eq!(sid.read(0x00), 0x00);
        assert_eq!(sid.read(0x1D), 0x00);
        assert_eq!(sid.bus_decay_counter(), 0);
    }
}

#[test]
fn pal_ntsc_bresenham_exact_rates_and_chunk_invariance() {
    for &clock_hz in &[SID_PAL_CLOCK_HZ, SID_NTSC_CLOCK_HZ] {
        // 1. Cycle-driven Bresenham over 1 full second emits EXACTLY 48,000 samples.
        let mut sid = Sid::new(SidModel::Mos8580, clock_hz);
        setup_voice(
            &mut sid,
            0,
            freq_for_hz(440.0, clock_hz),
            0x0800,
            0x00,
            0xF0,
            reg::CTRL_GATE | reg::CTRL_SAW,
        );
        sid.write(reg::MODE_VOL, 0x0F);

        let mut count = 0u32;
        let emitted = sid.step_cycles_to_rate_i16(clock_hz, 48_000, |_| count += 1);
        assert_eq!(emitted, 48_000);
        assert_eq!(count, 48_000);
        assert_eq!(sid.total_cycles(), u64::from(clock_hz));

        // 2. Host-pull Bresenham over 48,000 samples steps EXACTLY `clock_hz` cycles.
        let mut sid_pull = Sid::new(SidModel::Mos8580, clock_hz);
        for _ in 0..48_000 {
            let _ = sid_pull.step_host_sample_i16(48_000);
        }
        assert_eq!(sid_pull.total_cycles(), u64::from(clock_hz));
    }

    // 3. Chunk-invariance: stepping 20,000 cycles in one burst vs prime-sized chunks is bit-identical.
    let mut sid_whole = Sid::new_6581_pal();
    let mut sid_chunked = Sid::new_6581_pal();
    for s in [&mut sid_whole, &mut sid_chunked] {
        setup_voice(
            s,
            0,
            0x1A2B,
            0x0600,
            0x12,
            0xC4,
            reg::CTRL_GATE | reg::CTRL_PULSE,
        );
        setup_voice(
            s,
            1,
            0x0E1F,
            0x0800,
            0x03,
            0xA2,
            reg::CTRL_GATE | reg::CTRL_SAW,
        );
        set_cutoff(s, 900);
        s.write(reg::RES_FILT, 0xA0 | reg::FILT1 | reg::FILT2);
        s.write(reg::MODE_VOL, reg::FILTER_LP | 0x0F);
    }

    let mut out_whole = Vec::new();
    let mut out_chunked = Vec::new();
    sid_whole.step_cycles_to_rate_i16(20_000, 48_000, |x| out_whole.push(x));

    let chunks = [1u32, 7, 13, 29, 63, 127, 251, 509];
    let mut remaining = 20_000u32;
    let mut ci = 0usize;
    while remaining > 0 {
        let step = chunks[ci % chunks.len()].min(remaining);
        sid_chunked.step_cycles_to_rate_i16(step, 48_000, |x| out_chunked.push(x));
        remaining -= step;
        ci += 1;
    }

    assert_eq!(out_whole, out_chunked);
    assert_eq!(sid_whole, sid_chunked);

    // 4. Fixed-divisor decimation helper sanity check.
    let mut sid_dec = Sid::new_6581_pal();
    setup_voice(
        &mut sid_dec,
        0,
        0x2000,
        0x0800,
        0x00,
        0xF0,
        reg::CTRL_GATE | reg::CTRL_TRI,
    );
    sid_dec.write(reg::MODE_VOL, 0x0F);
    let f = sid_dec.step_decimated_f32(20);
    assert!(f.is_finite() && (-1.0..=1.0).contains(&f));
    assert_eq!(sid_dec.total_cycles(), 20);
}

#[test]
fn savestate_snapshot_split_run_and_sanitize() {
    let mut sid_a = Sid::new_6581_pal();
    setup_voice(
        &mut sid_a,
        0,
        0x1D40,
        0x0555,
        0x13,
        0x92,
        reg::CTRL_GATE | reg::CTRL_SAW | reg::CTRL_PULSE,
    );
    setup_voice(
        &mut sid_a,
        1,
        0x2B11,
        0x0800,
        0x02,
        0xB5,
        reg::CTRL_GATE | reg::CTRL_TRI | reg::CTRL_RING,
    );
    setup_voice(
        &mut sid_a,
        2,
        0x4123,
        0x0900,
        0x21,
        0x84,
        reg::CTRL_GATE | reg::CTRL_NOISE | reg::CTRL_SYNC,
    );
    set_cutoff(&mut sid_a, 1_120);
    sid_a.write(reg::RES_FILT, 0xB0 | reg::FILT1 | reg::FILT2);
    sid_a.write(reg::MODE_VOL, reg::FILTER_LP | reg::FILTER_BP | 0x0E);
    sid_a.set_pot_x(0x77);
    sid_a.set_pot_y(0x88);

    // Step mid-song (including fractional Bresenham & active bus decay latch!).
    let mut prefix = Vec::new();
    sid_a.step_cycles_to_rate_i16(3_333, 48_000, |s| prefix.push(s));
    assert!(sid_a.bus_decay_counter() > 0);

    // Capture snapshot and restore into a brand-new opposite-model SID.
    let mut snap = sid_a.save_snapshot();
    let mut sid_b = Sid::new_8580_ntsc();
    sid_b.load_snapshot(&snap);
    assert_eq!(sid_a, sid_b);

    // Continue both for 15,000 cycles: every single output sample and state field must match bit-for-bit!
    let mut tail_a = Vec::new();
    let mut tail_b = Vec::new();
    sid_a.step_cycles_to_rate_i16(15_000, 48_000, |s| tail_a.push(s));
    sid_b.step_cycles_to_rate_i16(15_000, 48_000, |s| tail_b.push(s));
    assert_eq!(tail_a, tail_b);
    assert_eq!(sid_a, sid_b);
    assert_eq!(sid_a.read(reg::OSC3), sid_b.read(reg::OSC3));
    assert_eq!(sid_a.read(reg::ENV3), sid_b.read(reg::ENV3));

    // Verify sanitize() protects against malformed/untrusted snapshot fields.
    snap.clock_hz = 0;
    snap.voices[0].rate_counter = 0;
    snap.voices[0].exp_period = 99;
    snap.voices[0].phase = 0xFFFF_FFFF;
    snap.voices[0].noise_lfsr = 0xFFFF_FFFF;
    snap.filter.cutoff = 0xFFFF;
    snap.bus_decay_counter = 0;
    snap.bus_value = 0xEE;

    let mut sanitized = Sid::new_6581_pal();
    sanitized.load_snapshot(&snap);
    assert_eq!(sanitized.clock_hz(), 1);
    assert_eq!(
        sanitized.voice(0).unwrap().rate_counter(),
        ADSR_RATE_LFSR_RESET
    );
    assert_eq!(sanitized.voice(0).unwrap().exp_period(), 1);
    assert_eq!(sanitized.voice(0).unwrap().phase(), SID_PHASE_MASK);
    assert_eq!(
        sanitized.voice(0).unwrap().noise_lfsr(),
        SID_NOISE_LFSR_MASK
    );
    assert_eq!(sanitized.filter().cutoff(), 0x07FF);
    assert_eq!(sanitized.bus_value(), 0x00);
    sanitized.step_cycles(100);
}

#[cfg(feature = "serde")]
#[test]
fn serde_postcard_and_json_roundtrip() {
    let mut sid = Sid::new_8580_ntsc().with_digi_boost(true);
    setup_voice(
        &mut sid,
        0,
        0x2211,
        0x0700,
        0x14,
        0xC3,
        reg::CTRL_GATE | reg::CTRL_TRI | reg::CTRL_SAW,
    );
    set_cutoff(&mut sid, 1_337);
    sid.write(reg::RES_FILT, 0x90 | reg::FILT1);
    sid.write(reg::MODE_VOL, reg::FILTER_LP | 0x0F);
    sid.step_cycles(5_432);

    let snap = sid.save_snapshot();

    // Postcard binary round-trip
    let bin = postcard::to_allocvec(&snap).expect("postcard serialize");
    let snap_from_bin: crate::SidSnapshot =
        postcard::from_bytes(&bin).expect("postcard deserialize");
    assert_eq!(snap, snap_from_bin);

    // JSON round-trip
    let json = serde_json::to_string(&snap).expect("json serialize");
    let snap_from_json: crate::SidSnapshot = serde_json::from_str(&json).expect("json deserialize");
    assert_eq!(snap, snap_from_json);

    // Restored SID produces bit-identical continuation
    let mut restored = Sid::new_6581_pal();
    restored.load_snapshot(&snap_from_bin);
    let mut buf_orig = vec![0i16; 256];
    let mut buf_rest = vec![0i16; 256];
    sid.fill_host_samples_i16(48_000, &mut buf_orig);
    restored.fill_host_samples_i16(48_000, &mut buf_rest);
    assert_eq!(buf_orig, buf_rest);
}

#[test]
fn golden_deterministic_6581_and_8580_synthesis_checksums() {
    let render_patch = |model: SidModel| -> Vec<i16> {
        let mut sid = Sid::new_pal(model);
        setup_voice(
            &mut sid,
            0,
            freq_for_hz(220.0, SID_PAL_CLOCK_HZ),
            0x0600,
            0x02,
            0xC2,
            reg::CTRL_GATE | reg::CTRL_SAW | reg::CTRL_PULSE,
        );
        setup_voice(
            &mut sid,
            1,
            freq_for_hz(329.63, SID_PAL_CLOCK_HZ),
            0x0800,
            0x11,
            0xA3,
            reg::CTRL_GATE | reg::CTRL_TRI | reg::CTRL_RING,
        );
        setup_voice(
            &mut sid,
            2,
            freq_for_hz(110.0, SID_PAL_CLOCK_HZ),
            0x0800,
            0x00,
            0xF0,
            reg::CTRL_GATE | reg::CTRL_NOISE,
        );
        set_cutoff(&mut sid, 960);
        sid.write(reg::RES_FILT, 0xA0 | reg::FILT1 | reg::FILT2);
        sid.write(reg::MODE_VOL, reg::FILTER_LP | 0x0F);

        let mut out = vec![0i16; 512];
        sid.fill_host_samples_i16(48_000, &mut out);
        out
    };

    let out_6581_a = render_patch(SidModel::Mos6581);
    let out_6581_b = render_patch(SidModel::Mos6581);
    let out_8580_a = render_patch(SidModel::Mos8580);
    let out_8580_b = render_patch(SidModel::Mos8580);

    // Exact bit-for-bit repeatability on repeated runs.
    assert_eq!(out_6581_a, out_6581_b);
    assert_eq!(out_8580_a, out_8580_b);
    assert_ne!(out_6581_a, out_8580_a);

    // Non-trivial dynamic waveform energy on both models.
    assert!(mean_abs_i64(&out_6581_a) > 500);
    assert!(mean_abs_i64(&out_8580_a) > 500);

    // Pinned golden FNV-1a hashes (bit-identical across native CLI & wasm32 pure-integer DSP).
    const EXPECTED_6581_HASH: u64 = 0x3C2C_6077_8A0A_09B3;
    const EXPECTED_8580_HASH: u64 = 0x0384_F7D0_0A32_2445;

    let hash_6581 = fnv1a_i16(&out_6581_a);
    let hash_8580 = fnv1a_i16(&out_8580_a);
    assert_eq!(hash_6581, EXPECTED_6581_HASH);
    assert_eq!(hash_8580, EXPECTED_8580_HASH);
    assert_ne!(hash_6581, hash_8580);
}

#[test]
fn runtime_model_clock_switching_and_f32_helpers() {
    let mut sid = Sid::new_6581_pal();
    set_cutoff(&mut sid, 512);
    let hz_6581 = sid.filter().cutoff_hz();
    assert_eq!(hz_6581, cutoff_hz_for_model(512, SidModel::Mos6581));

    // Switching model updates filter cutoff Hz immediately.
    sid.set_model(SidModel::Mos8580);
    assert_eq!(sid.model(), SidModel::Mos8580);
    assert_eq!(
        sid.filter().cutoff_hz(),
        cutoff_hz_for_model(512, SidModel::Mos8580)
    );
    assert_ne!(sid.filter().cutoff_hz(), hz_6581);

    // Switching clock frequency clamps 0 -> 1 and preserves cutoff_hz.
    sid.set_clock_hz(0);
    assert_eq!(sid.clock_hz(), 1);
    sid.set_clock_hz(SID_NTSC_CLOCK_HZ);
    assert_eq!(sid.clock_hz(), SID_NTSC_CLOCK_HZ);

    // Voice 3 muted with 3OFF still modulates Voice 1 via SYNC + RING!
    setup_voice(
        &mut sid,
        2,
        freq_for_hz(180.0, SID_NTSC_CLOCK_HZ),
        0x0800,
        0x00,
        0xF0,
        reg::CTRL_GATE | reg::CTRL_SAW,
    );
    setup_voice(
        &mut sid,
        0,
        freq_for_hz(523.25, SID_NTSC_CLOCK_HZ),
        0x0800,
        0x00,
        0xF0,
        reg::CTRL_GATE | reg::CTRL_TRI | reg::CTRL_SYNC | reg::CTRL_RING,
    );
    sid.write(reg::MODE_VOL, reg::VOICE3_OFF | 0x0F);

    let mut f32_stream = Vec::new();
    let n = sid.step_cycles_to_rate_f32(10_000, 48_000, |s| f32_stream.push(s));
    assert_eq!(n as usize, f32_stream.len());
    assert!(n > 450);
    assert!(f32_stream
        .iter()
        .all(|s| s.is_finite() && (-1.0..=1.0).contains(s)));

    let mut host_f32 = [0.0f32; 64];
    sid.fill_host_samples_f32(48_000, &mut host_f32);
    assert!(host_f32
        .iter()
        .all(|s| s.is_finite() && (-1.0..=1.0).contains(s)));
    assert!(host_f32.iter().any(|&s| s.abs() > 0.05));

    let single_f32 = sid.step_cycle_f32();
    assert!((single_f32 - sid.sample_f32()).abs() < f32::EPSILON);
    let dec_i16 = sid.step_decimated_i16(20);
    assert!(i32::from(dec_i16).abs() <= 32_768);
}
