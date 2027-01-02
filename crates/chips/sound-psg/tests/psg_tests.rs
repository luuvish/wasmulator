// SPDX-License-Identifier: MIT
//! Comprehensive unit tests for `wasmulator-sound-psg` (AY-3-8910 / YM2149 / Sunsoft 5B).

use wasmulator_sound_psg::{Psg, PsgIoPorts, PsgVariant, VOLUME_LUT_16, VOLUME_LUT_32};

#[test]
fn tone_frequencies_ay_ym_and_sunsoft5b() {
    // AY-3-8910 / YM2149: full square-wave period = 16 * P input clocks.
    // With P = 10, one full cycle = 160 clocks -> 10 full cycles (20 transitions) in 1600 clocks.
    for variant in [PsgVariant::Ay38910, PsgVariant::Ym2149] {
        let mut psg = Psg::new(variant);
        psg.write_register(0, 10);
        psg.write_register(1, 0);
        psg.write_register(7, 0b0011_1110); // Tone A enabled only
        psg.write_register(8, 15); // Max volume

        let mut transitions = 0u32;
        let mut prev = psg.tone_outputs()[0];
        for _ in 0..1600 {
            psg.tick();
            let cur = psg.tone_outputs()[0];
            if cur != prev {
                transitions += 1;
                prev = cur;
            }
        }
        assert_eq!(transitions, 20, "variant {variant:?} tone transition count");
    }

    // Sunsoft 5B: internal /2 divider -> full square-wave period = 32 * P CPU clocks.
    // With P = 10, 10 full cycles (20 transitions) in 3200 clocks.
    let mut s5b = Psg::new(PsgVariant::Sunsoft5B);
    s5b.write_register(0, 10);
    s5b.write_register(7, 0b0011_1110);
    s5b.write_register(8, 15);
    let mut transitions = 0u32;
    let mut prev = s5b.tone_outputs()[0];
    for _ in 0..3200 {
        s5b.tick();
        let cur = s5b.tone_outputs()[0];
        if cur != prev {
            transitions += 1;
            prev = cur;
        }
    }
    assert_eq!(transitions, 20);
}

#[test]
fn noise_lfsr_17bit_progression_and_mixer() {
    let mut psg = Psg::new(PsgVariant::Ay38910);
    psg.write_register(6, 1); // Noise period = 1 (shifts every 16 clocks)
    psg.write_register(7, 0b0011_0111); // Noise A enabled, tones disabled
    psg.write_register(8, 15);

    let initial = psg.noise_lfsr();
    assert_eq!(initial, 1);

    let mut seen_high = 0u32;
    let mut seen_low = 0u32;
    let mut last_lfsr = initial;
    for _ in 0..512 {
        psg.step_cycles(16);
        let lfsr = psg.noise_lfsr();
        assert_ne!(lfsr, 0, "LFSR must never lock up at zero");
        assert_ne!(lfsr, last_lfsr, "LFSR must advance every noise period");
        last_lfsr = lfsr;
        if psg.channel_outputs()[0] > 0.0 {
            seen_high += 1;
        } else {
            seen_low += 1;
        }
    }
    assert!(seen_high > 100 && seen_low > 100);

    // DC mode: disabling BOTH tone and noise keeps gate high continuously.
    psg.write_register(7, 0b0011_1111);
    psg.write_register(8, 15);
    assert!((psg.channel_outputs()[0] - VOLUME_LUT_16[15]).abs() < 1e-6);
    psg.write_register(8, 0);
    assert_eq!(psg.channel_outputs()[0], 0.0);
}

#[test]
fn all_16_envelope_shapes_verified() {
    // Helper to record envelope levels across 3 full ramp phases on YM2149 (32 steps/ramp, EP=1 -> 8 clocks/step)
    let sample_shape = |shape: u8| -> (u8, u8, u8, u8) {
        let mut psg = Psg::new(PsgVariant::Ym2149);
        psg.write_register(11, 1); // EP = 1
        psg.write_register(12, 0);
        psg.write_register(13, shape);

        let start = psg.envelope_level();
        // After 31 steps: end of ramp 1
        psg.step_cycles(31 * 8);
        let end_ramp1 = psg.envelope_level();
        // Step 32 enters phase 2 start
        psg.step_cycles(8);
        let start_ramp2 = psg.envelope_level();
        // 31 more steps -> end of ramp 2
        psg.step_cycles(31 * 8);
        let end_ramp2 = psg.envelope_level();
        (start, end_ramp1, start_ramp2, end_ramp2)
    };

    // Shapes 0..=3 (00xx): \___ (31->0, hold 0)
    for s in 0..=3 {
        assert_eq!(sample_shape(s), (31, 0, 0, 0), "shape {s}");
    }
    // Shapes 4..=7 (01xx): /___ (0->31, drop to 0, hold 0)
    for s in 4..=7 {
        assert_eq!(sample_shape(s), (0, 31, 0, 0), "shape {s}");
    }
    // Shape 8 (1000): \\\\ (31->0, repeat 31->0)
    assert_eq!(sample_shape(8), (31, 0, 31, 0));
    // Shape 9 (1001): \___ (31->0, hold 0)
    assert_eq!(sample_shape(9), (31, 0, 0, 0));
    // Shape 10 (1010): \/\/ (31->0, then 0->31)
    assert_eq!(sample_shape(10), (31, 0, 0, 31));
    // Shape 11 (1011): \¯¯¯ (31->0, jump to 31, hold 31)
    assert_eq!(sample_shape(11), (31, 0, 31, 31));
    // Shape 12 (1100): //// (0->31, repeat 0->31)
    assert_eq!(sample_shape(12), (0, 31, 0, 31));
    // Shape 13 (1101): /¯¯¯ (0->31, hold 31)
    assert_eq!(sample_shape(13), (0, 31, 31, 31));
    // Shape 14 (1110): /\/\ (0->31, then 31->0)
    assert_eq!(sample_shape(14), (0, 31, 31, 0));
    // Shape 15 (1111): /___ (0->31, jump to 0, hold 0)
    assert_eq!(sample_shape(15), (0, 31, 0, 0));

    // Verify AY-3-8910 16-step envelope uses 0..=15 with same 256*EP ramp duration
    let mut ay = Psg::new(PsgVariant::Ay38910);
    ay.write_register(11, 1);
    ay.write_register(13, 0x0E); // /\/\
    assert_eq!(ay.envelope_level(), 0);
    ay.step_cycles(15 * 16);
    assert_eq!(ay.envelope_level(), 15);
    ay.step_cycles(16);
    assert_eq!(ay.envelope_level(), 15);
    ay.step_cycles(15 * 16);
    assert_eq!(ay.envelope_level(), 0);
}

#[test]
fn io_ports_and_volume_lut_monotonicity() {
    struct MockIo {
        in_a: u8,
        in_b: u8,
        out_a: u8,
        out_b: u8,
    }
    impl PsgIoPorts for MockIo {
        fn read_port_a(&mut self) -> u8 {
            self.in_a
        }
        fn read_port_b(&mut self) -> u8 {
            self.in_b
        }
        fn write_port_a(&mut self, val: u8) {
            self.out_a = val;
        }
        fn write_port_b(&mut self, val: u8) {
            self.out_b = val;
        }
    }

    let mut io = MockIo {
        in_a: 0x3A,
        in_b: 0xC5,
        out_a: 0,
        out_b: 0,
    };
    let mut psg = Psg::new(PsgVariant::Ay38910);
    // R7 bits 6=0 (Port A input), 7=1 (Port B output)
    psg.write_address(7);
    psg.write_data_with_io(0xBF, &mut io);

    psg.write_address(14);
    assert_eq!(psg.read_data_with_io(&mut io), 0x3A);

    psg.write_address(15);
    psg.write_data_with_io(0x5A, &mut io);
    assert_eq!(io.out_b, 0x5A);
    assert_eq!(psg.read_data_with_io(&mut io), 0x5A);

    // Check monotonic volume LUTs
    for i in 1..16 {
        assert!(VOLUME_LUT_16[i] > VOLUME_LUT_16[i - 1]);
    }
    for i in 1..32 {
        assert!(VOLUME_LUT_32[i] > VOLUME_LUT_32[i - 1]);
    }
}

#[test]
fn deterministic_state_roundtrip() {
    let mut psg = Psg::new(PsgVariant::Sunsoft5B);
    psg.write_register(0, 0x55);
    psg.write_register(1, 0x02);
    psg.write_register(6, 0x07);
    psg.write_register(7, 0b0010_1000);
    psg.write_register(8, 0x10);
    psg.write_register(9, 0x0C);
    psg.write_register(11, 0x20);
    psg.write_register(13, 0x0A);
    psg.step_cycles(12345);

    let snap = psg.to_bytes();
    let mut restored = Psg::from_bytes(&snap);
    assert_eq!(psg, restored);

    for _ in 0..500 {
        psg.step_cycles(37);
        restored.step_cycles(37);
        assert_eq!(psg.sample_i16(), restored.sample_i16());
        assert_eq!(psg, restored);
    }
}

#[test]
fn register_masking_and_envelope_driven_channel_output() {
    let mut psg = Psg::new(PsgVariant::Sunsoft5B);
    psg.write_register(1, 0xFF);
    assert_eq!(psg.read_data(), 0x0F);
    psg.write_register(6, 0xFF);
    assert_eq!(psg.read_data(), 0x1F);
    psg.write_register(13, 0xFF);
    assert_eq!(psg.read_data(), 0x0F);
    // Out-of-range address (>= 16) returns 0xFF and ignores writes.
    psg.write_address(0x20);
    psg.write_data(0x12);
    assert_eq!(psg.read_data(), 0xFF);

    // Channel A driven by ascending envelope (shape 13: /¯¯¯) in DC mode
    psg.write_register(7, 0x3F);
    psg.write_register(8, 0x10); // Envelope mode
    psg.write_register(11, 1);
    psg.write_register(12, 0);
    psg.write_register(13, 0x0D);
    assert_eq!(psg.channel_outputs()[0], 0.0);
    // Advance 31 envelope steps on Sunsoft5B (16 clocks per step)
    psg.step_cycles(31 * 16);
    assert!((psg.channel_outputs()[0] - VOLUME_LUT_32[31]).abs() < 1e-6);
}

#[test]
fn reset_clears_all_registers_including_r7_to_zero() {
    // COL-14: Real GI AY-3-8910 / YM2149 /RESET clears all 16 registers (R0..=R15) to 0x00,
    // including mixer register R7 (channels remain silent because R8..=R10 are 0x00).
    for variant in [
        PsgVariant::Ay38910,
        PsgVariant::Ym2149,
        PsgVariant::Sunsoft5B,
    ] {
        let mut psg = Psg::new(variant);

        // Power-on state: all R0..=R15 register latches are 0x00, R0..=R13 read back 0x00,
        // R14/R15 read 0xFF (input mode since R7 bits 6..7 == 0), and audio output is silent.
        for r in 0..16 {
            assert_eq!(
                psg.register(r),
                0x00,
                "variant {variant:?} power-on R{r} must be 0x00"
            );
        }
        for r in 0u8..=13 {
            psg.write_address(r);
            assert_eq!(
                psg.read_data(),
                0x00,
                "variant {variant:?} power-on readback R{r} must be 0x00"
            );
        }
        psg.write_address(14);
        assert_eq!(psg.read_data(), 0xFF);
        psg.write_address(15);
        assert_eq!(psg.read_data(), 0xFF);
        assert_eq!(psg.channel_outputs(), [0.0, 0.0, 0.0]);
        assert_eq!(psg.sample_i16(), 0);

        // Dirty all registers including R7 = 0xFF and max channel volumes, step, then reset.
        for r in 0u8..16 {
            psg.write_register(r, 0xFF);
        }
        psg.step_cycles(128);
        assert_eq!(psg.register(7), 0xFF);

        psg.reset();
        for r in 0..16 {
            assert_eq!(
                psg.register(r),
                0x00,
                "variant {variant:?} post-reset R{r} must be 0x00"
            );
        }
        for r in 0u8..=13 {
            psg.write_address(r);
            assert_eq!(
                psg.read_data(),
                0x00,
                "variant {variant:?} post-reset readback R{r} must be 0x00"
            );
        }
        assert_eq!(psg.channel_outputs(), [0.0, 0.0, 0.0]);
        assert_eq!(psg.sample_i16(), 0);
    }
}
