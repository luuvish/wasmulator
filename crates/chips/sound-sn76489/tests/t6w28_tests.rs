// SPDX-License-Identifier: MIT
//! Comprehensive unit tests for the Toshiba **T6W28** dual-port stereo PSG (`sys-ngp`).

use wasmulator_sound_sn76489::{
    T6w28, T6w28Snapshot, CLOCK_DIVISOR, T6W28_LFSR_BITS, T6W28_LFSR_SEED, T6W28_LFSR_TAPS,
    T6W28_STATE_BYTES, VOLUME_LUT_F32, VOLUME_LUT_I16,
};

#[test]
fn power_on_defaults_are_silent_and_seeded() {
    let psg = T6w28::new();
    assert_eq!(psg, T6w28::default());
    assert_eq!(T6W28_LFSR_TAPS, 0x0003);
    assert_eq!(T6W28_LFSR_SEED, 0x4000);
    assert_eq!(T6W28_LFSR_BITS, 15);
    assert_eq!(T6W28_STATE_BYTES, 32);

    assert_eq!(psg.noise_lfsr(), T6W28_LFSR_SEED);
    assert_eq!(psg.noise_control(), 0);
    assert!(!psg.noise_is_white());
    assert_eq!(psg.noise_rate_select(), 0);
    assert!(!psg.noise_output());
    assert_eq!(psg.tone_outputs(), [true; 3]);
    assert_eq!(psg.volumes_left(), [0x0F; 4]);
    assert_eq!(psg.volumes_right(), [0x0F; 4]);
    assert_eq!(psg.latched_channel_left(), 0);
    assert!(!psg.latched_is_volume_left());
    assert_eq!(psg.latched_channel_right(), 0);
    assert!(!psg.latched_is_volume_right());
    assert_eq!(psg.prescaler(), 0);

    for ch in 0..4 {
        assert_eq!(psg.volume_left(ch), 0x0F);
        assert_eq!(psg.volume_right(ch), 0x0F);
    }
    // Out-of-range channel getters return safe defaults.
    assert_eq!(psg.tone_period(3), 0);
    assert_eq!(psg.volume_left(4), 0x0F);
    assert_eq!(psg.volume_right(4), 0x0F);

    assert_eq!(psg.channel_outputs_left_f32(), [0.0; 4]);
    assert_eq!(psg.channel_outputs_right_f32(), [0.0; 4]);
    assert_eq!(psg.channel_outputs_left_i16(), [0; 4]);
    assert_eq!(psg.channel_outputs_right_i16(), [0; 4]);
    assert_eq!(psg.sample_stereo_f32(), (0.0, 0.0));
    assert_eq!(psg.sample_stereo_i16(), (0, 0));
}

#[test]
fn independent_left_and_right_write_latches() {
    let mut psg = T6w28::new();

    // Latch Tone 0 frequency low nibble on LEFT ($4001): ch=0, vol=false, low=0xA
    psg.write_left(0b1000_1010);
    assert_eq!(psg.latched_channel_left(), 0);
    assert!(!psg.latched_is_volume_left());
    assert_eq!(psg.tone_period(0), 0x00A);

    // Interleave a RIGHT ($4000) latch for ch=2 volume = 4; must NOT disturb Left latch!
    psg.write_right(0b1101_0100);
    assert_eq!(psg.latched_channel_right(), 2);
    assert!(psg.latched_is_volume_right());
    assert_eq!(psg.volume_right(2), 4);
    assert_eq!(psg.volume_left(2), 0x0F);
    assert_eq!(psg.latched_channel_left(), 0);
    assert!(!psg.latched_is_volume_left());

    // Data-only byte on LEFT finishes Tone 0 upper 6 bits (0x15 -> 0x15A) without affecting Right!
    psg.write_left(0b0001_0101);
    assert_eq!(psg.tone_period(0), 0x15A);
    assert_eq!(psg.volume_right(2), 4);

    // Data-only byte on RIGHT updates Right ch=2 volume to low 4 bits = 9 without affecting Left!
    psg.write_right(0b0010_1001);
    assert_eq!(psg.volume_right(2), 9);
    assert_eq!(psg.volume_left(2), 0x0F);
    assert_eq!(psg.tone_period(0), 0x15A);

    // Repeated data-only byte on LEFT updates Tone 0 upper 6 bits again while preserving low 4 bits.
    psg.write_left(0b0011_1111);
    assert_eq!(psg.tone_period(0), 0x3FA);

    // Data-only volume updates on LEFT port affect volume_left only.
    psg.write_left(0b1011_0010); // Left ch=1 volume = 2
    assert_eq!(psg.latched_channel_left(), 1);
    assert!(psg.latched_is_volume_left());
    assert_eq!(psg.volume_left(1), 2);
    assert_eq!(psg.volume_right(1), 0x0F);
    psg.write_left(0b0000_0110); // data-only -> Left ch=1 volume = 6
    assert_eq!(psg.volume_left(1), 6);
    assert_eq!(psg.volume_right(1), 0x0F);

    // Port ownership isolation:
    // - Tone frequency writes on RIGHT ($4000) latch Right but MUST NOT overwrite Tone periods!
    psg.write_right(0b1000_0101); // ch=0 tone latch on Right
    psg.write_right(0b0000_1010); // data-only on Right
    assert_eq!(psg.latched_channel_right(), 0);
    assert!(!psg.latched_is_volume_right());
    assert_eq!(psg.tone_period(0), 0x3FA);

    // - Noise control writes on LEFT ($4001) latch Left but MUST NOT alter noise_control or LFSR!
    psg.write_right(0b1110_0101); // Right sets white noise, rate 1
    psg.step_cycles(4096);
    let lfsr_before = psg.noise_lfsr();
    assert_ne!(lfsr_before, T6W28_LFSR_SEED);
    psg.write_left(0b1110_0010); // noise latch on Left (ignored for noise engine)
    psg.write_left(0b0000_0000); // data-only on Left
    assert_eq!(psg.latched_channel_left(), 3);
    assert!(!psg.latched_is_volume_left());
    assert_eq!(psg.noise_control(), 0b101);
    assert_eq!(psg.noise_lfsr(), lfsr_before);

    // Data-only write to RIGHT while noise is latched updates noise_control and reloads LFSR.
    psg.write_right(0b1110_0100); // latch noise on Right (white, /512)
    psg.step_cycles(4096);
    assert_ne!(psg.noise_lfsr(), T6W28_LFSR_SEED);
    psg.write_right(0b0000_0010); // data-only -> periodic, /2048, resets LFSR
    assert!(!psg.noise_is_white());
    assert_eq!(psg.noise_rate_select(), 2);
    assert_eq!(psg.noise_lfsr(), T6W28_LFSR_SEED);
}

#[test]
fn tone_channels_from_left_port_frequency_and_edge_periods() {
    // Program all 3 tone channels via Left port ($4001) with distinct periods:
    // Ch0 = 10 -> 20 toggles in 3200 clocks
    // Ch1 = 20 -> 10 toggles in 3200 clocks
    // Ch2 = 40 ->  5 toggles in 3200 clocks
    let mut psg = T6w28::new();
    psg.write_left(0b1000_1010); // ch0 low = 10
    psg.write_left(0b0000_0000); // ch0 period = 10
    psg.write_left(0b1010_0100); // ch1 low = 4
    psg.write_left(0b0000_0001); // ch1 period = 20
    psg.write_left(0b1100_1000); // ch2 low = 8
    psg.write_left(0b0000_0010); // ch2 period = 40
    assert_eq!(psg.tone_period(0), 10);
    assert_eq!(psg.tone_period(1), 20);
    assert_eq!(psg.tone_period(2), 40);

    // Prime initial zero counters so all 3 reload cleanly.
    psg.step_cycles(u32::from(CLOCK_DIVISOR));
    let mut prev = psg.tone_outputs();
    let mut toggles = [0u32; 3];
    for _ in 0..3200 {
        psg.tick();
        let cur = psg.tone_outputs();
        for ch in 0..3 {
            if cur[ch] != prev[ch] {
                toggles[ch] += 1;
                prev[ch] = cur[ch];
            }
        }
    }
    assert_eq!(toggles, [20, 10, 5]);

    // Period 1 edge case: TI-style oscillation every 16 clocks (f_clock / 32).
    psg.reset();
    psg.write_left(0b1000_0001); // ch0 period = 1
    psg.write_left(0b0000_0000);
    psg.step_cycles(16);
    let first = psg.tone_outputs()[0];
    psg.step_cycles(16);
    assert_ne!(
        psg.tone_outputs()[0],
        first,
        "T6W28 period 1 must toggle every 16 input clocks"
    );

    // Period 0 edge case: Toshiba T6W28 reloads `1` (identical to period 1: toggles every 16
    // input clocks / 96 kHz ultrasonic rather than TI SN76489A's 1024 / 93.75 Hz buzz).
    psg.reset();
    psg.write_left(0b1000_0000); // ch0 period = 0 -> reload 1
    psg.write_left(0b0000_0000);
    psg.step_cycles(16);
    let before = psg.tone_outputs()[0];
    psg.step_cycles(16);
    assert_ne!(
        psg.tone_outputs()[0],
        before,
        "Toshiba T6W28 period 0 must reload 1 and toggle every 16 input clocks"
    );
}

#[test]
fn noise_15bit_lfsr_white_periodic_and_all_four_rates_including_ch2_tracking() {
    // 1. Verify exact 15-bit LFSR white-noise sequence (taps 0x0003, seed 0x4000).
    let mut psg = T6w28::new();
    psg.write_right(0b1110_0100); // white noise, rate 0 (/512)
    assert!(psg.noise_is_white());
    assert_eq!(psg.noise_rate_select(), 0);
    assert_eq!(psg.noise_lfsr(), 0x4000);

    let mut expected: u16 = 0x4000;
    let step_white = |lfsr: &mut u16| {
        let fb = (*lfsr & 1) ^ ((*lfsr >> 1) & 1);
        *lfsr = ((*lfsr >> 1) | (fb << 14)) & 0x7FFF;
    };

    // First shift happens at tick 1 (16 clocks) because noise_counter starts at 0.
    psg.step_cycles(16);
    step_white(&mut expected);
    assert_eq!(psg.noise_lfsr(), expected);

    let mut ones = 0u32;
    let mut zeros = 0u32;
    for _ in 0..512 {
        psg.step_cycles(512);
        step_white(&mut expected);
        assert_eq!(psg.noise_lfsr(), expected);
        assert_eq!(
            psg.noise_lfsr() & 0x8000,
            0,
            "T6W28 LFSR must remain 15-bit"
        );
        if psg.noise_output() {
            ones += 1;
        } else {
            zeros += 1;
        }
    }
    assert!(ones > 150 && zeros > 150, "white noise must be balanced");

    // 2. Verify exact 15-step periodic noise cycle (0x4000 -> ... -> 0x0001 -> 0x4000).
    let mut periodic = T6w28::new();
    periodic.write_right(0b1110_0000); // periodic, /512
    periodic.step_cycles(16); // 1st shift: 0x4000 -> 0x2000
    assert_eq!(periodic.noise_lfsr(), 0x2000);
    for bit_pos in (0..13).rev() {
        periodic.step_cycles(512);
        assert_eq!(periodic.noise_lfsr(), 1u16 << bit_pos);
    }
    assert!(periodic.noise_output());
    periodic.step_cycles(512);
    assert_eq!(periodic.noise_lfsr(), 0x4000);

    // 3. Verify fixed rates 0 (/512), 1 (/1024), 2 (/2048) over 8192 clocks after priming.
    for (rate_bits, expected_shifts) in [(0u8, 16u32), (1u8, 8u32), (2u8, 4u32)] {
        let mut p = T6w28::new();
        p.write_right(0b1110_0000 | rate_bits);
        p.step_cycles(16); // prime initial shift

        let mut shifts = 0u32;
        let mut last = p.noise_lfsr();
        for _ in 0..(8192 / 16) {
            p.step_cycles(16);
            let cur = p.noise_lfsr();
            if cur != last {
                shifts += 1;
                last = cur;
            }
        }
        assert_eq!(
            shifts, expected_shifts,
            "rate {rate_bits} expected {expected_shifts} shifts in 8192 clocks"
        );
    }

    // 4. Rate 3: clocked by Tone Channel 2 period written on the LEFT port ($4001).
    // Tone Ch 2 period = 20 -> shift every 32 * 20 = 640 clocks -> 10 shifts in 6400 clocks.
    let mut ch2 = T6w28::new();
    ch2.write_left(0b1100_0100); // ch2 low = 4
    ch2.write_left(0b0000_0001); // ch2 high = 1 -> period = 20
    ch2.write_right(0b1110_0011); // periodic noise, rate 3 = Tone Ch 2
    ch2.step_cycles(16); // prime initial shift

    let mut shifts = 0u32;
    let mut last = ch2.noise_lfsr();
    for _ in 0..(6400 / 16) {
        ch2.step_cycles(16);
        let cur = ch2.noise_lfsr();
        if cur != last {
            shifts += 1;
            last = cur;
        }
    }
    assert_eq!(
        shifts, 10,
        "rate 3 must track Left port Tone Ch 2 period=20"
    );

    // Dynamically change Tone Ch 2 period to 10 -> 20 shifts in 6400 clocks!
    ch2.write_left(0b1100_1010); // ch2 low = 10
    ch2.write_left(0b0000_0000); // ch2 high = 0 -> period = 10

    // Align past the currently active reload before measuring steady-state shifts.
    ch2.step_cycles(640);
    let mut fast_shifts = 0u32;
    let mut last = ch2.noise_lfsr();
    for _ in 0..(6400 / 16) {
        ch2.step_cycles(16);
        let cur = ch2.noise_lfsr();
        if cur != last {
            fast_shifts += 1;
            last = cur;
        }
    }
    assert_eq!(
        fast_shifts, 20,
        "rate 3 must dynamically follow Left port Tone Ch 2 period=10"
    );

    // Rate 3 with Tone Ch 2 period = 0 acts as 1 on Toshiba T6W28 (shift every 32 * 1 = 32 clocks).
    let mut ch2_zero = T6w28::new();
    ch2_zero.write_left(0b1100_0000); // ch2 period = 0 -> reload 1
    ch2_zero.write_left(0b0000_0000);
    ch2_zero.write_right(0b1110_0011); // periodic, rate 3
    ch2_zero.step_cycles(16); // prime initial shift (loads 1, noise_flip = true)
    let after_prime = ch2_zero.noise_lfsr();
    ch2_zero.step_cycles(16); // noise_flip -> false (no shift yet)
    assert_eq!(ch2_zero.noise_lfsr(), after_prime);
    ch2_zero.step_cycles(16); // rising edge -> shifts after 32 clocks
    assert_ne!(
        ch2_zero.noise_lfsr(),
        after_prime,
        "Toshiba T6W28 rate 3 with Tone Ch 2 period=0 must reload 1 and shift after 32 clocks"
    );
}

#[test]
fn independent_stereo_panning_separation_and_mixing() {
    let mut psg = T6w28::new();
    // All tone outputs start high (+1); noise output starts low (-1) because LFSR=0x4000 (bit 0 = 0).

    // 1. Hard Left on Tone 0 (vol_l = 0, vol_r = 15) -> only Left speaker receives signal.
    psg.write_left(0b1001_0000); // ch0 left vol = 0 (max)
    let (l, r) = psg.sample_stereo_f32();
    assert!((l - 0.25 * VOLUME_LUT_F32[0]).abs() < 1e-6);
    assert_eq!(r, 0.0);
    assert_eq!(psg.sample_stereo_i16(), (VOLUME_LUT_I16[0], 0));

    // 2. Add Hard Right on Tone 1 (vol_l = 15, vol_r = 2) -> independent L/R separation!
    psg.write_right(0b1011_0010); // ch1 right vol = 2 (-4 dB)
    let (l, r) = psg.sample_stereo_f32();
    assert!((l - 0.25 * VOLUME_LUT_F32[0]).abs() < 1e-6);
    assert!((r - 0.25 * VOLUME_LUT_F32[2]).abs() < 1e-6);
    assert_eq!(
        psg.sample_stereo_i16(),
        (VOLUME_LUT_I16[0], VOLUME_LUT_I16[2])
    );

    // 3. Soft stereo panning on Tone 2 (vol_l = 1, vol_r = 4) + Noise panned Right (vol_r = 0).
    psg.write_left(0b1101_0001); // ch2 left vol = 1
    psg.write_right(0b1101_0100); // ch2 right vol = 4
    psg.write_right(0b1111_0000); // ch3 (noise) right vol = 0 (output is -1 at seed 0x4000)

    let expected_l_f32 = 0.25 * (VOLUME_LUT_F32[0] + VOLUME_LUT_F32[1]);
    let expected_r_f32 = 0.25 * (VOLUME_LUT_F32[2] + VOLUME_LUT_F32[4] - VOLUME_LUT_F32[0]);
    let (l, r) = psg.sample_stereo_f32();
    assert!((l - expected_l_f32).abs() < 1e-6);
    assert!((r - expected_r_f32).abs() < 1e-6);

    let expected_l_i16 = VOLUME_LUT_I16[0] + VOLUME_LUT_I16[1];
    let expected_r_i16 = VOLUME_LUT_I16[2] + VOLUME_LUT_I16[4] - VOLUME_LUT_I16[0];
    assert_eq!(psg.sample_stereo_i16(), (expected_l_i16, expected_r_i16));

    // 4. All 4 channels max volume on BOTH speakers -> bounded strictly in [-1, 1] / [-32764, 32764].
    psg.reset();
    for ch in 0..4u8 {
        psg.write_left(0x90 | (ch << 5));
        psg.write_right(0x90 | (ch << 5));
    }
    // Advance periodic noise to bit 0 = 1 so all 4 channels align at +1 simultaneously.
    psg.write_left(0b1000_0000); // period 0 (stays +1 for 1024 ticks after initial toggle)
    psg.write_right(0b1110_0000); // periodic /512

    // Step 15 shifts so bit 0 is set, then check every polarity combination stays in bounds.
    for _ in 0..32 {
        let (lf, rf) = psg.tick_stereo_f32(512);
        assert!((-1.0..=1.0).contains(&lf));
        assert!((-1.0..=1.0).contains(&rf));
        assert_eq!(lf.to_bits(), rf.to_bits(), "equal L/R volumes must center");
        let (li, ri) = psg.sample_stereo_i16();
        assert!((-32764..=32764).contains(&li));
        assert_eq!(li, ri);
    }

    // 5. tick_stereo_f32 / tick_stereo_i16 with 0-tick (< 16 clocks) returns instantaneous sample.
    psg.reset();
    psg.write_left(0b1001_0000); // ch0 left max
    psg.write_right(0b1001_0011); // ch0 right -6 dB
    let (inst_lf, inst_rf) = psg.sample_stereo_f32();
    let (t0_lf, t0_rf) = psg.tick_stereo_f32(8);
    assert_eq!(t0_lf.to_bits(), inst_lf.to_bits());
    assert_eq!(t0_rf.to_bits(), inst_rf.to_bits());
    let (inst_li, inst_ri) = psg.sample_stereo_i16();
    let (t0_li, t0_ri) = psg.tick_stereo_i16(7); // prescaler now 15 -> still 0 ticks
    assert_eq!((t0_li, t0_ri), (inst_li, inst_ri));
}

#[test]
fn reset_and_deterministic_savestate_snapshot_roundtrip() {
    let mut psg = T6w28::new();
    // Program distinct periods, independent L/R volumes, noise rate 3, and unaligned prescaler.
    psg.write_left(0b1000_0110); // ch0 period low = 6
    psg.write_left(0b0000_1100); // ch0 period = 0x0C6
    psg.write_left(0b1001_0010); // ch0 left vol = 2
    psg.write_right(0b1001_0101); // ch0 right vol = 5

    psg.write_left(0b1010_1001); // ch1 period low = 9
    psg.write_left(0b0001_0011); // ch1 period = 0x139
    psg.write_left(0b1011_0110); // ch1 left vol = 6
    psg.write_right(0b1011_0001); // ch1 right vol = 1

    psg.write_left(0b1100_0011); // ch2 period low = 3
    psg.write_left(0b0000_0101); // ch2 period = 0x053
    psg.write_left(0b1101_0000); // ch2 left vol = 0
    psg.write_right(0b1101_0111); // ch2 right vol = 7

    psg.write_right(0b1110_0111); // white noise clocked by Tone Ch 2
    psg.write_left(0b1111_0011); // noise left vol = 3
    psg.write_right(0b1111_0000); // noise right vol = 0

    // Leave distinct latches active on Left (ch 1 tone) and Right (ch 3 volume).
    psg.write_left(0b1010_1010); // Left latched: ch=1, is_vol=false
    psg.write_right(0b1111_0010); // Right latched: ch=3, is_vol=true

    psg.step_cycles(12_347); // intentionally unaligned to /16 prescaler

    let snap = psg.save_snapshot();
    assert_eq!(snap, psg.snapshot());
    let bytes = psg.to_bytes();

    let mut from_snap = T6w28::new();
    from_snap.load_snapshot(&snap);
    assert_eq!(psg, from_snap);

    let mut from_alias = T6w28::new();
    from_alias.restore(&snap);
    assert_eq!(psg, from_alias);

    let mut from_bin = T6w28::from_bytes(&bytes);
    assert_eq!(psg, from_bin);

    // Send data-only writes to BOTH ports on all instances to verify latch restoration.
    for chip in [&mut psg, &mut from_snap, &mut from_bin] {
        chip.write_left(0b0001_0101); // updates ch1 tone upper 6 bits
        chip.write_right(0b0000_0100); // updates ch3 right volume to 4
    }
    assert_eq!(psg, from_snap);
    assert_eq!(psg, from_bin);

    // Advance identically and verify bit-exact stereo f32 and i16 streams.
    for _ in 0..200 {
        let a_f = psg.tick_stereo_f32(37);
        let b_f = from_snap.tick_stereo_f32(37);
        let c_f = from_bin.tick_stereo_f32(37);
        assert_eq!(a_f.0.to_bits(), b_f.0.to_bits());
        assert_eq!(a_f.1.to_bits(), b_f.1.to_bits());
        assert_eq!(a_f.0.to_bits(), c_f.0.to_bits());
        assert_eq!(a_f.1.to_bits(), c_f.1.to_bits());

        let a_i = psg.tick_stereo_i16(29);
        let b_i = from_snap.tick_stereo_i16(29);
        let c_i = from_bin.tick_stereo_i16(29);
        assert_eq!(a_i, b_i);
        assert_eq!(a_i, c_i);
    }
    assert_eq!(psg, from_snap);
    assert_eq!(psg, from_bin);

    // Verify load_snapshot sanitizes out-of-range fields cleanly.
    let dirty = T6w28Snapshot {
        tone_period: [0xFFFF; 3],
        tone_counter: [0xFFFF; 3],
        tone_output: [false, true, false],
        volume_left: [0xFF; 4],
        volume_right: [0xF2; 4],
        noise_control: 0xFF,
        noise_counter: 0xFFFF,
        noise_flip: true,
        noise_lfsr: 0xFFFF,
        latched_channel_left: 0xFF,
        latched_is_volume_left: true,
        latched_channel_right: 0xFE,
        latched_is_volume_right: false,
        prescaler: 35,
    };
    let mut sanitized = T6w28::new();
    sanitized.load_snapshot(&dirty);
    assert_eq!(sanitized.tone_period(0), 0x03FF);
    assert_eq!(sanitized.volume_left(0), 0x0F);
    assert_eq!(sanitized.volume_right(0), 0x02);
    assert_eq!(sanitized.noise_control(), 0x07);
    assert_eq!(sanitized.noise_lfsr(), 0x7FFF);
    assert_eq!(sanitized.latched_channel_left(), 3);
    assert_eq!(sanitized.latched_channel_right(), 2);
    assert_eq!(sanitized.prescaler(), 35 % CLOCK_DIVISOR);

    // Verify reset() restores exact power-on state.
    psg.reset();
    assert_eq!(psg, T6w28::new());
}

#[test]
fn tick_step_cycles_and_volume_lut_equivalence() {
    // Verify all 16 logarithmic attenuation levels on independent Left and Right ports.
    let mut psg = T6w28::new();
    for atten in 0..16u8 {
        let right_atten = 15 - atten;
        psg.write_left(0b1001_0000 | atten);
        psg.write_right(0b1001_0000 | right_atten);
        assert_eq!(psg.volume_left(0), atten);
        assert_eq!(psg.volume_right(0), right_atten);
        assert!(
            (psg.channel_outputs_left_f32()[0] - VOLUME_LUT_F32[usize::from(atten)]).abs() < 1e-6
        );
        assert!(
            (psg.channel_outputs_right_f32()[0] - VOLUME_LUT_F32[usize::from(right_atten)]).abs()
                < 1e-6
        );
        assert_eq!(
            psg.channel_outputs_left_i16()[0],
            VOLUME_LUT_I16[usize::from(atten)]
        );
        assert_eq!(
            psg.channel_outputs_right_i16()[0],
            VOLUME_LUT_I16[usize::from(right_atten)]
        );
    }

    // Verify tick() x N == step_cycles(N) == step_psg_tick() x (N / 16) + remainder.
    let mut by_tick = T6w28::new();
    let mut by_bulk = T6w28::new();
    let mut by_psg = T6w28::new();
    for chip in [&mut by_tick, &mut by_bulk, &mut by_psg] {
        chip.write_left(0b1000_0111); // ch0 period = 7
        chip.write_left(0b0000_0000);
        chip.write_left(0b1001_0001); // ch0 left vol = 1
        chip.write_right(0b1001_0011); // ch0 right vol = 3
        chip.write_right(0b1110_0100); // white noise /512
        chip.write_left(0b1111_0010); // noise left vol = 2
        chip.write_right(0b1111_0000); // noise right vol = 0
    }

    let total_cycles = 4096u32;
    for _ in 0..total_cycles {
        by_tick.tick();
    }
    by_bulk.step_cycles(total_cycles);
    for _ in 0..(total_cycles / u32::from(CLOCK_DIVISOR)) {
        by_psg.step_psg_tick();
    }

    assert_eq!(by_tick, by_bulk);
    assert_eq!(by_tick, by_psg);
    assert_eq!(by_tick.sample_stereo_i16(), by_bulk.sample_stereo_i16());
    assert_eq!(by_tick.sample_stereo_i16(), by_psg.sample_stereo_i16());
}

#[cfg(feature = "serde")]
#[test]
fn t6w28_serde_bounds_compile_cleanly() {
    use serde::{Deserialize, Serialize};

    fn assert_serde<T: Serialize + for<'de> Deserialize<'de>>() {}
    assert_serde::<T6w28>();
    assert_serde::<T6w28Snapshot>();
}
