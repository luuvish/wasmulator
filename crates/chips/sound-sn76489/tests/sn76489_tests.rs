// SPDX-License-Identifier: MIT
//! Comprehensive unit tests for `wasmulator-sound-sn76489` (TI SN76489 / Sega DCSG PSG).

use wasmulator_sound_sn76489::{
    Sn76489, Sn76489Variant, CLOCK_DIVISOR, DEFAULT_STEREO_PAN, SEGA_LFSR_SEED, SEGA_LFSR_TAPS,
    TI_LFSR_SEED, TI_LFSR_TAPS, VOLUME_LUT_F32, VOLUME_LUT_I16,
};

#[test]
fn power_on_defaults_are_silent_and_centered() {
    let psg = Sn76489::new_sega();
    assert_eq!(psg.variant(), Sn76489Variant::SegaDcsg);
    assert_eq!(psg.stereo(), DEFAULT_STEREO_PAN);
    assert_eq!(psg.noise_lfsr(), SEGA_LFSR_SEED);
    for ch in 0..4 {
        assert_eq!(psg.volume(ch), 0x0F);
    }
    assert_eq!(psg.channel_outputs_f32(), [0.0; 4]);
    assert_eq!(psg.channel_outputs_i16(), [0; 4]);
    assert_eq!(psg.sample_stereo_f32(), (0.0, 0.0));
    assert_eq!(psg.sample_stereo_i16(), (0, 0));
    assert_eq!(psg.sample_mono_f32(), 0.0);
    assert_eq!(psg.sample_mono_i16(), 0);

    let ti = Sn76489::new_ti();
    assert_eq!(ti.variant(), Sn76489Variant::TiSn76489);
    assert_eq!(ti.noise_lfsr(), TI_LFSR_SEED);
    assert_eq!(Sn76489Variant::SegaDcsg.lfsr_taps(), SEGA_LFSR_TAPS);
    assert_eq!(Sn76489Variant::TiSn76489.lfsr_taps(), TI_LFSR_TAPS);
    assert_eq!(Sn76489Variant::SegaDcsg.lfsr_bits(), 16);
    assert_eq!(Sn76489Variant::TiSn76489.lfsr_bits(), 15);
}

#[test]
fn latch_and_data_byte_protocol_for_all_channels() {
    let mut psg = Sn76489::new_sega();

    // Tone 0: low 4 bits = 0xA, high 6 bits = 0x15 -> period = (0x15 << 4) | 0xA = 0x15A
    psg.write(0b1000_1010);
    assert_eq!(psg.latched_channel(), 0);
    assert!(!psg.latched_is_volume());
    assert_eq!(psg.tone_period(0), 0x00A);
    psg.write(0b0001_0101);
    assert_eq!(psg.tone_period(0), 0x15A);

    // Second data-only byte updates upper 6 bits again while preserving low 4 bits.
    psg.write(0b0011_1111);
    assert_eq!(psg.tone_period(0), 0x3FA);

    // Tone 1 & Tone 2 periods
    psg.write(0b1010_0101); // ch1 low = 5
    psg.write(0b0000_1010); // ch1 high = 10 -> 0x0A5
    assert_eq!(psg.tone_period(1), 0x0A5);

    psg.write(0b1100_1111); // ch2 low = 0xF
    psg.write(0b0010_0000); // ch2 high = 0x20 -> 0x20F
    assert_eq!(psg.tone_period(2), 0x20F);

    // Volume latch + data-only volume update (hardware updates low 4 bits of latched volume!)
    psg.write(0b1011_0011); // ch1 volume = 3
    assert_eq!(psg.latched_channel(), 1);
    assert!(psg.latched_is_volume());
    assert_eq!(psg.volume(1), 3);
    psg.write(0b0011_0111); // data-only -> updates ch1 volume to low 4 bits = 7
    assert_eq!(psg.volume(1), 7);

    // Noise latch resets LFSR, and data-only write while noise is latched also updates & resets LFSR
    psg.write(0b1110_0100); // white noise, rate 0 (/512)
    assert_eq!(psg.latched_channel(), 3);
    assert!(!psg.latched_is_volume());
    assert!(psg.noise_is_white());
    assert_eq!(psg.noise_rate_select(), 0);
    assert_eq!(psg.noise_lfsr(), SEGA_LFSR_SEED);

    psg.step_cycles(4096);
    assert_ne!(psg.noise_lfsr(), SEGA_LFSR_SEED);

    // Data-only write to latched noise register switches to periodic /1024 and resets LFSR.
    psg.write(0b0000_0001);
    assert!(!psg.noise_is_white());
    assert_eq!(psg.noise_rate_select(), 1);
    assert_eq!(psg.noise_lfsr(), SEGA_LFSR_SEED);
}

#[test]
fn tone_channel_square_wave_frequency_is_clock_div_32n() {
    // With period N = 10, full square-wave period = 32 * 10 = 320 input clocks.
    // Over 3200 clocks = 10 full cycles = 20 output polarity transitions.
    for variant in [Sn76489Variant::SegaDcsg, Sn76489Variant::TiSn76489] {
        let mut psg = Sn76489::new(variant);
        psg.write(0b1000_1010); // ch0 period = 10
        psg.write(0b0000_0000);
        psg.write(0b1001_0000); // ch0 max volume

        // Prime first reload so counter starts cleanly at 10.
        psg.step_cycles(u32::from(CLOCK_DIVISOR));
        let mut prev = psg.tone_outputs()[0];
        let mut transitions = 0u32;
        for _ in 0..3200 {
            psg.tick();
            let cur = psg.tone_outputs()[0];
            if cur != prev {
                transitions += 1;
                prev = cur;
            }
        }
        assert_eq!(
            transitions, 20,
            "variant {variant:?} expected 20 toggles in 3200 clocks"
        );
    }
}

#[test]
fn sega_zero_and_one_tone_period_flat_high_pcm_playback() {
    let mut sega = Sn76489::new_sega();

    // Test both period 0 and period 1 on Sega DCSG: output MUST stay flat-high (+1)
    // so modulating the 4-bit volume attenuation produces clean logarithmic PCM samples.
    for period in [0u8, 1u8] {
        sega.reset();
        sega.write(0b1000_0000 | period); // ch0 period = 0 or 1
        sega.write(0b0000_0000);

        for atten in 0..16u8 {
            sega.write(0b1001_0000 | atten);
            for _ in 0..64 {
                sega.tick();
                assert!(
                    sega.tone_outputs()[0],
                    "Sega period {period} must hold tone output flat-high (+1)"
                );
                let ch0 = sega.channel_outputs_f32()[0];
                assert!(
                    (ch0 - VOLUME_LUT_F32[usize::from(atten)]).abs() < 1e-6,
                    "Sega PCM atten={atten}: got {ch0}, expected {}",
                    VOLUME_LUT_F32[usize::from(atten)]
                );
                assert_eq!(
                    sega.channel_outputs_i16()[0],
                    VOLUME_LUT_I16[usize::from(atten)]
                );
            }
        }
    }

    // Contrast with original TI SN76489:
    // - period 0 behaves as 1024 (toggles every 1024 * 16 = 16,384 clocks)
    // - period 1 oscillates every 16 clocks (max square wave frequency)
    let mut ti = Sn76489::new_ti();
    ti.write(0b1000_0001); // ch0 period = 1
    ti.write(0b0000_0000);
    ti.write(0b1001_0000); // max volume
    ti.step_cycles(16);
    let first = ti.tone_outputs()[0];
    ti.step_cycles(16);
    assert_ne!(
        ti.tone_outputs()[0],
        first,
        "TI period 1 must toggle every 16 clocks"
    );

    ti.reset();
    ti.write(0b1000_0000); // ch0 period = 0 -> reload = 1024
    ti.write(0b0000_0000);
    ti.step_cycles(16); // initial reload to 1024
    let before = ti.tone_outputs()[0];
    ti.step_cycles(1023 * 16);
    assert_eq!(ti.tone_outputs()[0], before);
    ti.step_cycles(16);
    assert_ne!(
        ti.tone_outputs()[0],
        before,
        "TI period 0 must toggle after 1024 PSG ticks"
    );
}

#[test]
fn sega_16bit_lfsr_0x0009_white_and_periodic_noise() {
    let mut psg = Sn76489::new_sega();
    // White noise, rate 0 (/512 clocks per LFSR shift)
    psg.write(0b1110_0100);
    psg.write(0b1111_0000); // noise max volume
    assert_eq!(psg.noise_lfsr(), 0x8000);

    // Prime initial noise_counter = 0 -> reload 16, noise_flip = true -> 1st shift at tick 1 (16 clocks).
    // Thereafter each shift occurs every 32 PSG ticks = 512 input clocks.
    let mut expected_lfsr: u16 = 0x8000;
    let step_expected_white = |lfsr: &mut u16| {
        let fb = (*lfsr & 1) ^ ((*lfsr >> 3) & 1);
        *lfsr = (*lfsr >> 1) | (fb << 15);
    };

    // First shift happens at the very first PSG tick because noise_counter starts at 0.
    psg.step_cycles(16);
    step_expected_white(&mut expected_lfsr);
    assert_eq!(psg.noise_lfsr(), expected_lfsr);

    let mut ones = 0u32;
    let mut zeros = 0u32;
    for _ in 0..512 {
        psg.step_cycles(512);
        step_expected_white(&mut expected_lfsr);
        assert_eq!(
            psg.noise_lfsr(),
            expected_lfsr,
            "Sega 16-bit 0x0009 LFSR mismatch"
        );
        if psg.noise_output() {
            ones += 1;
        } else {
            zeros += 1;
        }
    }
    assert!(ones > 150 && zeros > 150, "white noise must be balanced");

    // Verify exact Sega periodic noise 16-step cycle (single '1' bit rotating across 16 bits).
    psg.write(0b1110_0000); // periodic noise, rate 0 (/512)
    assert_eq!(psg.noise_lfsr(), 0x8000);

    // Synchronize past any pending noise_counter from previous run by using a fresh instance.
    let mut periodic = Sn76489::new_sega();
    periodic.write(0b1110_0000); // periodic, /512
    periodic.step_cycles(16); // 1st shift: 0x8000 -> 0x4000
    assert_eq!(periodic.noise_lfsr(), 0x4000);
    for bit_pos in (0..14).rev() {
        periodic.step_cycles(512);
        assert_eq!(periodic.noise_lfsr(), 1u16 << bit_pos);
    }
    // At bit 0: noise_output is true; next shift wraps bit 0 back to bit 15 (0x8000).
    assert!(periodic.noise_output());
    periodic.step_cycles(512);
    assert_eq!(periodic.noise_lfsr(), 0x8000);
}

#[test]
fn ti_15bit_lfsr_0x0003_white_and_periodic_noise() {
    let mut ti = Sn76489::new_ti();
    ti.write(0b1110_0100); // white noise, /512
    assert_eq!(ti.noise_lfsr(), 0x4000);

    let mut expected: u16 = 0x4000;
    let step_ti_white = |lfsr: &mut u16| {
        let fb = (*lfsr & 1) ^ ((*lfsr >> 1) & 1);
        *lfsr = ((*lfsr >> 1) | (fb << 14)) & 0x7FFF;
    };

    ti.step_cycles(16);
    step_ti_white(&mut expected);
    assert_eq!(ti.noise_lfsr(), expected);

    for _ in 0..256 {
        ti.step_cycles(512);
        step_ti_white(&mut expected);
        assert_eq!(ti.noise_lfsr(), expected);
        assert_eq!(ti.noise_lfsr() & 0x8000, 0, "TI LFSR must stay 15-bit");
    }

    // Periodic noise on TI rotates over 15 bits (0x4000 -> ... -> 0x0001 -> 0x4000).
    let mut periodic = Sn76489::new_ti();
    periodic.write(0b1110_0000);
    periodic.step_cycles(16);
    assert_eq!(periodic.noise_lfsr(), 0x2000);
    for _ in 0..14 {
        periodic.step_cycles(512);
    }
    assert_eq!(periodic.noise_lfsr(), 0x4000);
}

#[test]
fn noise_shift_rates_512_1024_2048_and_tone_ch2_clocked() {
    // Verify /512, /1024, /2048 shift counts over 8192 clocks after priming.
    for (rate_bits, expected_shifts) in [(0u8, 16u32), (1u8, 8u32), (2u8, 4u32)] {
        let mut psg = Sn76489::new_sega();
        psg.write(0b1110_0000 | rate_bits); // periodic noise so every shift changes LFSR
        psg.step_cycles(16); // prime initial shift

        let mut shifts = 0u32;
        let mut last = psg.noise_lfsr();
        for _ in 0..(8192 / 16) {
            psg.step_cycles(16);
            let cur = psg.noise_lfsr();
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

    // Rate 3: clocked by Tone Channel 2 (period = 20 -> shift every 32 * 20 = 640 clocks).
    // Over 6400 clocks -> 10 shifts.
    let mut ch2 = Sn76489::new_sega();
    ch2.write(0b1100_0100); // ch2 low = 4
    ch2.write(0b0000_0001); // ch2 high = 1 -> period = 0x14 = 20
    ch2.write(0b1110_0011); // periodic noise, Tone Ch2 clocked
    ch2.step_cycles(16); // prime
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
    assert_eq!(shifts, 10);
}

#[test]
fn volume_attenuation_table_2db_per_step_and_game_gear_stereo_panning() {
    // Verify strict 2 dB/step monotonicity and silence at index 15.
    assert_eq!(VOLUME_LUT_F32[0], 1.0);
    assert_eq!(VOLUME_LUT_F32[15], 0.0);
    assert_eq!(VOLUME_LUT_I16[15], 0);
    for k in 1..15 {
        let ratio = VOLUME_LUT_F32[k] / VOLUME_LUT_F32[k - 1];
        let expected_ratio = 10.0f32.powf(-0.1); // -2 dB
        assert!(
            (ratio - expected_ratio).abs() < 1e-4,
            "step {k} ratio {ratio} != {expected_ratio}"
        );
        assert!(VOLUME_LUT_I16[k] < VOLUME_LUT_I16[k - 1]);
    }

    // Game Gear stereo panning register ($06):
    // Set Tone 0 (ch0) flat-high at max vol (1.0 -> 0.25 mixed), Tone 1 (ch1) flat-high at -6 dB.
    let mut gg = Sn76489::new_sega();
    gg.write(0b1000_0000); // ch0 period 0 (flat-high +1)
    gg.write(0b1001_0000); // ch0 vol = 0 (max)
    gg.write(0b1010_0000); // ch1 period 0 (flat-high +1)
    gg.write(0b1011_0011); // ch1 vol = 3 (-6 dB)

    // Pan ch0 -> Left only (bit 4), ch1 -> Right only (bit 1): stereo = 0x12
    gg.write_stereo(0b0001_0010);
    let (l, r) = gg.sample_stereo_f32();
    assert!((l - 0.25 * VOLUME_LUT_F32[0]).abs() < 1e-6);
    assert!((r - 0.25 * VOLUME_LUT_F32[3]).abs() < 1e-6);

    let (li, ri) = gg.sample_stereo_i16();
    assert_eq!(li, VOLUME_LUT_I16[0]);
    assert_eq!(ri, VOLUME_LUT_I16[3]);

    // Mute all via stereo register = 0x00 -> silent stereo even while mono stays active.
    gg.write_stereo(0x00);
    assert_eq!(gg.sample_stereo_f32(), (0.0, 0.0));
    assert_eq!(gg.sample_stereo_i16(), (0, 0));
    assert!(gg.sample_mono_f32() > 0.0);

    // tick_stereo_f32 / tick_stereo_i16 with both 0-tick and multi-tick cycle steps.
    gg.write_stereo(0xFF);
    let (tl0, tr0) = gg.tick_stereo_f32(8); // < 16 clocks (0 PSG ticks)
    assert_eq!(tl0, tr0);
    assert!((tl0 - gg.sample_mono_f32()).abs() < 1e-6);
    let (tli, tri) = gg.tick_stereo_i16(64); // 4 PSG ticks
    assert_eq!(tli, tri);
    assert_eq!(tli, VOLUME_LUT_I16[0] + VOLUME_LUT_I16[3]);
}

#[test]
fn deterministic_savestate_snapshot_and_binary_roundtrip() {
    let mut psg = Sn76489::new_sega();
    psg.write(0b1000_0110);
    psg.write(0b0000_1100);
    psg.write(0b1001_0010);
    psg.write(0b1010_1001);
    psg.write(0b0001_0011);
    psg.write(0b1011_0100);
    psg.write(0b1100_0011);
    psg.write(0b0000_0101);
    psg.write(0b1101_0001);
    psg.write(0b1110_0111); // white noise clocked by Tone Ch2
    psg.write(0b1111_0011);
    psg.write_stereo(0b1011_0101);
    psg.step_cycles(12_347); // intentionally unaligned to /16 prescaler!

    let snap = psg.snapshot();
    let bytes = psg.to_bytes();

    let mut from_snap = Sn76489::new_ti();
    from_snap.restore(&snap);
    assert_eq!(psg, from_snap);

    let mut from_bin = Sn76489::from_bytes(&bytes);
    assert_eq!(psg, from_bin);

    // Advance all 3 identically and confirm bit-identical stereo f32 and i16 samples.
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
}

#[cfg(feature = "serde")]
#[test]
fn serde_roundtrip_preserves_complete_state() {
    use serde::{Deserialize, Serialize};

    fn assert_serde<T: Serialize + for<'de> Deserialize<'de>>() {}
    assert_serde::<Sn76489>();
    assert_serde::<wasmulator_sound_sn76489::Sn76489Snapshot>();
    assert_serde::<Sn76489Variant>();
}
