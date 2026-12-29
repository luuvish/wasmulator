// SPDX-License-Identifier: MIT
//! Tier 1 verification tests for `wasmulator-sound-opn` (`YM2203` / `YM2608` / `YM2612`).

use wasmulator_sound_opn::tables::{EXP_TABLE, LOGSIN_TABLE};
use wasmulator_sound_opn::{
    encode_sample, EgState, NoIoPorts, OpnChip, OpnSnapshot, OpnVariant, PsgIoPorts,
    ADPCM_RAM_SIZE, STATUS_BRDY, STATUS_EOS, STATUS_PCM_BUSY, STATUS_TIMER_A, STATUS_TIMER_B,
    STATUS_ZERO, YM2608_DEVICE_ID,
};

const PC88_YM2203_CLOCK: u32 = 3_993_600;
const PC88_YM2608_CLOCK: u32 = 7_987_200;
const MD_YM2612_CLOCK: u32 = 7_670_454;

/// Helper configuring a rich 4-operator patch on Port 0 channel `ch` (`0..3`).
fn setup_rich_4op_patch(chip: &mut OpnChip, ch: u8, alg: u8, fb: u8) {
    let mut io = NoIoPorts;
    // Register slot offsets: +0 = S1, +4 = S3, +8 = S2, +C = S4
    // Give each operator distinct MUL, DT, and TL so every algorithm topology sounds distinct.
    let dt_mul = [
        (0x00, (1 << 4) | 1), // S1: DT=+1, MUL=1
        (0x08, (2 << 4) | 2), // S2: DT=+2, MUL=2
        (0x04, (5 << 4) | 3), // S3: DT=-1, MUL=3
        (0x0C, 0x01),         // S4: DT=0,  MUL=1
    ];
    let tls = [
        (0x00, 14u8), // S1
        (0x08, 18u8), // S2
        (0x04, 16u8), // S3
        (0x0C, 4u8),  // S4
    ];
    for &(off, val) in &dt_mul {
        chip.write_reg_port0(0x30 + off + ch, val, &mut io);
    }
    for &(off, val) in &tls {
        chip.write_reg_port0(0x40 + off + ch, val, &mut io);
    }
    for &off in &[0x00u8, 0x04, 0x08, 0x0C] {
        chip.write_reg_port0(0x50 + off + ch, 0x1F, &mut io); // KS=0, AR=31 (instant)
        chip.write_reg_port0(0x60 + off + ch, 0x04, &mut io); // AM=0, D1R=4
        chip.write_reg_port0(0x70 + off + ch, 0x01, &mut io); // D2R=1
        chip.write_reg_port0(0x80 + off + ch, 0x2F, &mut io); // SL=2, RR=15
        chip.write_reg_port0(0x90 + off + ch, 0x00, &mut io); // SSG-EG off
    }
    chip.write_reg_port0(0xB0 + ch, ((fb & 7) << 3) | (alg & 7), &mut io);
    // Hardware write order: high byte ($A4+ch) first, then low byte ($A0+ch)
    chip.write_reg_port0(0xA4 + ch, (4 << 3) | 0x04, &mut io); // Block=4, Fnum hi=4
    chip.write_reg_port0(0xA0 + ch, 0x3B, &mut io); // Fnum = 0x43B (~440 Hz)
    chip.write_reg_port0(0x28, 0xF0 | ch, &mut io); // Key-on all 4 operators
}

#[test]
fn clean_room_logsin_and_exp_tables_match_math() {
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
}

#[test]
fn all_eight_fm_algorithms_produce_distinct_nonzero_output() {
    let mut io = NoIoPorts;
    let mut buffers: Vec<Vec<f32>> = Vec::with_capacity(8);

    for alg in 0..8u8 {
        let mut chip = OpnChip::new(OpnVariant::Ym2608, PC88_YM2608_CLOCK);
        setup_rich_4op_patch(&mut chip, 0, alg, 5);

        let mut samples = Vec::with_capacity(512);
        let mut max_abs = 0.0f32;
        for _ in 0..512 {
            let (l, r) = chip.step_sample(&mut io);
            assert!((-1.0..=1.0).contains(&l));
            assert!((-1.0..=1.0).contains(&r));
            assert_eq!(l, r, "Centered channel must be equal on L and R");
            max_abs = max_abs.max(l.abs());
            samples.push(l);
        }
        assert!(
            max_abs > 0.05,
            "Algorithm {alg} produced near-silent output ({max_abs})"
        );
        buffers.push(samples);
    }

    // Verify all 8 algorithms are pairwise distinct
    for i in 0..8 {
        for j in (i + 1)..8 {
            let diff_energy: f64 = buffers[i]
                .iter()
                .zip(&buffers[j])
                .map(|(&a, &b)| {
                    let d = f64::from(a - b);
                    d * d
                })
                .sum();
            assert!(
                diff_energy > 0.01,
                "Algorithms {i} and {j} were not sufficiently distinct (diff_energy={diff_energy})"
            );
        }
    }

    // Also verify Operator 1 feedback FB=0 vs FB=7 changes waveform shape
    let mut chip_no_fb = OpnChip::new(OpnVariant::Ym2203, PC88_YM2203_CLOCK);
    let mut chip_max_fb = OpnChip::new(OpnVariant::Ym2203, PC88_YM2203_CLOCK);
    setup_rich_4op_patch(&mut chip_no_fb, 0, 7, 0);
    setup_rich_4op_patch(&mut chip_max_fb, 0, 7, 7);
    let mut fb_diff = 0.0f64;
    for _ in 0..512 {
        let (a, _) = chip_no_fb.step_sample(&mut io);
        let (b, _) = chip_max_fb.step_sample(&mut io);
        fb_diff += f64::from((a - b).abs());
    }
    assert!(
        fb_diff > 1.0,
        "Feedback FB=0 vs FB=7 must produce distinct output"
    );
}

#[test]
fn envelope_adsr_ksr_and_all_ssg_eg_modes() {
    let mut io = NoIoPorts;

    // 1. Standard ADSR phases: Attack -> Decay1 -> Decay2 -> Release -> Off
    let mut chip = OpnChip::new(OpnVariant::Ym2203, PC88_YM2203_CLOCK);
    chip.write_reg_port0(0x3C, 0x01, &mut io); // Ch0 S4: DT=0, MUL=1
    chip.write_reg_port0(0x4C, 0x00, &mut io); // TL=0
    chip.write_reg_port0(0x5C, 0x14, &mut io); // KS=0, AR=20 (audible ramp, not instant)
    chip.write_reg_port0(0x6C, 0x16, &mut io); // D1R=22
    chip.write_reg_port0(0x7C, 0x0C, &mut io); // D2R=12
    chip.write_reg_port0(0x8C, 0x48, &mut io); // SL=4 (target 128), RR=8
    chip.write_reg_port0(0xB0, 0x07, &mut io); // Alg 7
    chip.write_reg_port0(0xA4, (4 << 3) | 0x04, &mut io);
    chip.write_reg_port0(0xA0, 0x00, &mut io);
    chip.write_reg_port0(0x28, 0x80, &mut io); // Key-on S4 only

    assert_eq!(chip.fm().channels[0].ops[3].eg_state, EgState::Attack);

    let mut saw_decay1 = false;
    let mut saw_decay2 = false;
    for _ in 0..4000 {
        chip.step_sample(&mut io);
        match chip.fm().channels[0].ops[3].eg_state {
            EgState::Decay1 => saw_decay1 = true,
            EgState::Decay2 => {
                saw_decay2 = true;
                break;
            }
            _ => {}
        }
    }
    assert!(saw_decay1, "Envelope must enter Decay1 after Attack");
    assert!(saw_decay2, "Envelope must enter Decay2 after reaching SL");

    // Key-off -> Release -> Off (RR=8, eff=36 decays ~895 EG units in ~21.5k samples ≈ 388 ms)
    chip.write_reg_port0(0x28, 0x00, &mut io);
    assert_eq!(chip.fm().channels[0].ops[3].eg_state, EgState::Release);
    for _ in 0..30_000 {
        chip.step_sample(&mut io);
        if chip.fm().channels[0].ops[3].eg_state == EgState::Off {
            break;
        }
    }
    assert_eq!(chip.fm().channels[0].ops[3].eg_state, EgState::Off);
    assert_eq!(chip.fm().channels[0].ops[3].eg_level, 0x3FF);

    // 2. Key Scale Rate: KS=3 decays faster than KS=0 at Block=6
    let mut run_ks = |ks: u8| -> u16 {
        let mut c = OpnChip::new(OpnVariant::Ym2203, PC88_YM2203_CLOCK);
        c.write_reg_port0(0x3C, 0x01, &mut io);
        c.write_reg_port0(0x4C, 0x00, &mut io);
        c.write_reg_port0(0x5C, (ks << 6) | 31, &mut io);
        c.write_reg_port0(0x6C, 12, &mut io);
        c.write_reg_port0(0x8C, 0xF0, &mut io);
        c.write_reg_port0(0xA4, (6 << 3) | 0x04, &mut io);
        c.write_reg_port0(0xA0, 0x00, &mut io);
        c.write_reg_port0(0x28, 0x80, &mut io);
        for _ in 0..300 {
            c.step_sample(&mut io);
        }
        c.fm().channels[0].ops[3].eg_level
    };
    assert!(
        run_ks(3) > run_ks(0),
        "Higher KSR must accelerate decay at high keycodes"
    );

    // 3. SSG-EG repeating modes ($08, $0A, $0C, $0E): verify repeated cycles!
    for &mode in &[0x08u8, 0x0A, 0x0C, 0x0E] {
        let mut c = OpnChip::new(OpnVariant::Ym2203, PC88_YM2203_CLOCK);
        c.write_reg_port0(0x3C, 0x01, &mut io);
        c.write_reg_port0(0x4C, 0x00, &mut io);
        c.write_reg_port0(0x5C, 0x1F, &mut io); // AR=31
        c.write_reg_port0(0x6C, 0x18, &mut io); // Fast D1R=24
        c.write_reg_port0(0x7C, 0x18, &mut io); // Fast D2R=24
        c.write_reg_port0(0x8C, 0x4F, &mut io); // SL=4, RR=15
        c.write_reg_port0(0x9C, mode, &mut io);
        c.write_reg_port0(0xB0, 0x07, &mut io);
        c.write_reg_port0(0xA4, (4 << 3) | 0x04, &mut io);
        c.write_reg_port0(0xA0, 0x00, &mut io);
        c.write_reg_port0(0x28, 0x80, &mut io);

        let mut crossed_low = 0u32;
        let mut crossed_high = 0u32;
        let mut was_loud = false;
        for _ in 0..4000 {
            c.step_sample(&mut io);
            let lvl = c.fm().channels[0].ops[3].effective_eg_level();
            let is_loud = lvl < 128;
            let is_quiet = lvl > 384;
            if is_loud && !was_loud {
                crossed_low += 1;
                was_loud = true;
            } else if is_quiet && was_loud {
                crossed_high += 1;
                was_loud = false;
            }
        }
        assert!(
            crossed_low >= 3 && crossed_high >= 3,
            "SSG-EG mode 0x{mode:02X} must loop repeatedly (low={crossed_low}, high={crossed_high})"
        );
    }

    // 4. SSG-EG hold modes: $09 & $0F hold silent (1023); $0B & $0D hold max volume (0) then release cleanly!
    for &(mode, expect_high) in &[(0x09u8, false), (0x0B, true), (0x0D, true), (0x0F, false)] {
        let mut c = OpnChip::new(OpnVariant::Ym2203, PC88_YM2203_CLOCK);
        c.write_reg_port0(0x3C, 0x01, &mut io);
        c.write_reg_port0(0x4C, 0x00, &mut io);
        c.write_reg_port0(0x5C, 0x1F, &mut io);
        c.write_reg_port0(0x6C, 0x1A, &mut io);
        c.write_reg_port0(0x7C, 0x1A, &mut io);
        c.write_reg_port0(0x8C, 0x4F, &mut io);
        c.write_reg_port0(0x9C, mode, &mut io);
        c.write_reg_port0(0xB0, 0x07, &mut io);
        c.write_reg_port0(0xA4, (4 << 3) | 0x04, &mut io);
        c.write_reg_port0(0xA0, 0x00, &mut io);
        c.write_reg_port0(0x28, 0x80, &mut io);

        for _ in 0..2000 {
            c.step_sample(&mut io);
        }
        let op = c.fm().channels[0].ops[3];
        assert!(op.ssg_holding, "SSG-EG 0x{mode:02X} must enter hold state");
        if expect_high {
            assert_eq!(
                op.effective_eg_level(),
                0,
                "SSG-EG 0x{mode:02X} must hold at max volume (0 attenuation)"
            );
        } else {
            assert_eq!(
                op.effective_eg_level(),
                0x3FF,
                "SSG-EG 0x{mode:02X} must hold at silence (1023 attenuation)"
            );
        }

        // Key-off releases cleanly to Off
        c.write_reg_port0(0x28, 0x00, &mut io);
        for _ in 0..2000 {
            c.step_sample(&mut io);
        }
        assert_eq!(c.fm().channels[0].ops[3].eg_state, EgState::Off);
    }
}

#[test]
fn ch3_extended_4op_frequencies_and_csm_mode() {
    let mut io = NoIoPorts;

    // 1. Channel 3 Extended Mode ($27 bits 7..6 = 01): 4 independent operator frequencies
    let mut chip_ext = OpnChip::new(OpnVariant::Ym2608, PC88_YM2608_CLOCK);
    let mut chip_norm = OpnChip::new(OpnVariant::Ym2608, PC88_YM2608_CLOCK);

    for (c, mode_byte) in [(&mut chip_ext, 0x40u8), (&mut chip_norm, 0x00u8)] {
        c.write_reg_port0(0x27, mode_byte, &mut io);
        for &off in &[0x00u8, 0x04, 0x08, 0x0C] {
            c.write_reg_port0(0x30 + off + 2, 0x01, &mut io); // MUL=1
            c.write_reg_port0(0x40 + off + 2, 0x10, &mut io); // TL=16
            c.write_reg_port0(0x50 + off + 2, 0x1F, &mut io); // AR=31
            c.write_reg_port0(0x80 + off + 2, 0x0F, &mut io); // SL=0, RR=15
        }
        c.write_reg_port0(0xB2, 0x07, &mut io); // Ch3 Alg 7 (4 additive carriers)

        // Program 4 distinct frequencies (high byte first, then low byte):
        // OP4: $A6/$A2 -> Block 3, Fnum 0x317
        c.write_reg_port0(0xA6, (3 << 3) | 0x03, &mut io);
        c.write_reg_port0(0xA2, 0x17, &mut io);
        // OP1: $AD/$A9 -> Block 4, Fnum 0x42D
        c.write_reg_port0(0xAD, (4 << 3) | 0x04, &mut io);
        c.write_reg_port0(0xA9, 0x2D, &mut io);
        // OP2: $AE/$AA -> Block 5, Fnum 0x553
        c.write_reg_port0(0xAE, (5 << 3) | 0x05, &mut io);
        c.write_reg_port0(0xAA, 0x53, &mut io);
        // OP3: $AC/$A8 -> Block 6, Fnum 0x67B
        c.write_reg_port0(0xAC, (6 << 3) | 0x06, &mut io);
        c.write_reg_port0(0xA8, 0x7B, &mut io);

        c.write_reg_port0(0x28, 0xF2, &mut io); // Key-on all 4 ops on Ch3
    }

    let mut diff = 0.0f64;
    for _ in 0..257 {
        let (a, _) = chip_ext.step_sample(&mut io);
        let (b, _) = chip_norm.step_sample(&mut io);
        diff += f64::from((a - b).abs());
    }
    assert!(diff > 1.0, "Ch3 extended mode must differ from normal mode");

    // Verify each operator in Extended mode advanced its phase at its own frequency!
    let p_ext: [u32; 4] = core::array::from_fn(|i| chip_ext.fm().channels[2].ops[i].phase);
    let p_norm: [u32; 4] = core::array::from_fn(|i| chip_norm.fm().channels[2].ops[i].phase);
    assert_eq!(p_norm[0], p_norm[1]);
    assert_eq!(p_norm[1], p_norm[2]);
    assert_eq!(p_norm[2], p_norm[3]);
    assert_eq!(
        p_ext[3], p_norm[3],
        "OP4 always uses Ch3 standard $A2/$A6 frequency"
    );
    assert_ne!(p_ext[0], p_ext[1]);
    assert_ne!(p_ext[1], p_ext[2]);
    assert_ne!(p_ext[2], p_ext[3]);

    // 2. CSM Mode ($27 bits 7..6 = 10): Timer A overflow triggers Ch3 speech pulse without $28 key-on!
    let mut csm = OpnChip::new(OpnVariant::Ym2203, PC88_YM2203_CLOCK);
    for &off in &[0x00u8, 0x04, 0x08, 0x0C] {
        csm.write_reg_port0(0x30 + off + 2, 0x01, &mut io);
        csm.write_reg_port0(0x40 + off + 2, 0x08, &mut io);
        csm.write_reg_port0(0x50 + off + 2, 0x1F, &mut io); // AR=31
        csm.write_reg_port0(0x80 + off + 2, 0x08, &mut io); // RR=8 (decays smoothly after CSM pulse)
    }
    csm.write_reg_port0(0xB2, 0x07, &mut io);
    csm.write_reg_port0(0xA6, (4 << 3) | 0x04, &mut io);
    csm.write_reg_port0(0xA2, 0x20, &mut io);
    csm.write_reg_port0(0xAD, (4 << 3) | 0x05, &mut io);
    csm.write_reg_port0(0xA9, 0x40, &mut io);
    csm.write_reg_port0(0xAE, (5 << 3) | 0x03, &mut io);
    csm.write_reg_port0(0xAA, 0x10, &mut io);
    csm.write_reg_port0(0xAC, (5 << 3) | 0x06, &mut io);
    csm.write_reg_port0(0xA8, 0x00, &mut io);

    // Timer A = 1014 -> overflows every 10 FM samples; CSM mode (0x80) | LOAD_A (0x01)
    csm.write_reg_port0(0x24, (1014 >> 2) as u8, &mut io);
    csm.write_reg_port0(0x25, (1014 & 3) as u8, &mut io);
    csm.write_reg_port0(0x27, 0x81, &mut io);

    // First 9 samples before Timer A overflow must be silent
    for _ in 0..9 {
        let (l, r) = csm.step_sample(&mut io);
        assert_eq!(l, 0.0);
        assert_eq!(r, 0.0);
    }

    // Samples 10..60 must contain non-zero CSM formant pulses triggered by Timer A!
    let mut peak = 0.0f32;
    for _ in 0..50 {
        let (l, _) = csm.step_sample(&mut io);
        peak = peak.max(l.abs());
    }
    assert!(
        peak > 0.1,
        "CSM mode must emit audible formant pulses on Timer A overflow (peak={peak})"
    );
}

#[test]
fn timers_exact_overflow_reload_reset_and_ym2608_irq_masks() {
    let mut io = NoIoPorts;
    let mut chip = OpnChip::new(OpnVariant::Ym2608, PC88_YM2608_CLOCK);

    // Timer A = 1000 -> period = 1024 - 1000 = 24 FM samples (~432.7 us @ 7.9872 MHz)
    chip.write_reg_port0(0x24, (1000 >> 2) as u8, &mut io);
    chip.write_reg_port0(0x25, (1000 & 3) as u8, &mut io);
    // Timer B = 250 -> period = 16 * (256 - 250) = 96 FM samples (~1.73 ms @ 7.9872 MHz)
    chip.write_reg_port0(0x26, 250, &mut io);
    // Enable & load both timers ($27 = 0x0F)
    chip.write_reg_port0(0x27, 0x0F, &mut io);

    // After 23 samples: neither timer has overflowed
    for _ in 0..23 {
        chip.step_sample(&mut io);
        assert_eq!(chip.read_status() & 0x03, 0);
        assert!(!chip.irq_pending());
    }

    // Sample 24: Timer A overflows!
    chip.step_sample(&mut io);
    assert_eq!(chip.read_status() & STATUS_TIMER_A, STATUS_TIMER_A);
    assert_eq!(chip.read_status() & STATUS_TIMER_B, 0);
    assert!(chip.irq_pending());

    // Mask Timer A IRQ via YM2608 $29 (SCH=1, IRQ_EN=0x02 TB only)
    chip.write_reg_port0(0x29, 0x82, &mut io);
    assert_eq!(chip.read_status() & STATUS_TIMER_A, STATUS_TIMER_A);
    assert!(
        !chip.irq_pending(),
        "Timer A IRQ must be masked when $29 bit 0 = 0"
    );

    // Re-enable Timer A + Timer B IRQs in $29 (0x83) and reset Timer A flag ($27 bit 4)
    chip.write_reg_port0(0x29, 0x83, &mut io);
    assert!(chip.irq_pending());
    chip.write_reg_port0(0x27, 0x1F, &mut io); // Reset A, keep both enabled & loaded
    assert_eq!(chip.read_status() & STATUS_TIMER_A, 0);
    assert!(!chip.irq_pending());

    // Step 23 more samples (total 47): still no overflow; sample 48: Timer A reloads and overflows again!
    for _ in 0..23 {
        chip.step_sample(&mut io);
        assert_eq!(chip.read_status() & STATUS_TIMER_A, 0);
    }
    chip.step_sample(&mut io);
    assert_eq!(chip.read_status() & STATUS_TIMER_A, STATUS_TIMER_A);
    chip.write_reg_port0(0x27, 0x1F, &mut io);

    // Step 47 more samples (total 95): Timer B must NOT have overflowed yet
    for _ in 0..47 {
        chip.step_sample(&mut io);
        assert_eq!(chip.read_status() & STATUS_TIMER_B, 0);
    }
    // Sample 96: Timer B overflows!
    chip.step_sample(&mut io);
    assert_eq!(chip.read_status() & STATUS_TIMER_B, STATUS_TIMER_B);
    assert!(chip.irq_pending());

    // Port 1 $10 Flag Control: masking TB suppresses it from status & IRQ; $10 = 0x80 clears all flags
    chip.write_reg_port1(0x10, 0x1E, &mut io); // Mask TB (bit 1), EOS, BRDY, ZERO; leave TA unmasked
    assert_eq!(chip.read_status() & STATUS_TIMER_B, 0);
    assert_eq!(chip.read_status_ext() & STATUS_TIMER_B, 0);

    // Clear all flags via Port 1 $10 bit 7 = 1 (must preserve mask!)
    chip.write_reg_port1(0x10, 0x80, &mut io);
    assert_eq!(chip.read_status(), 0);
    assert!(!chip.irq_pending());
}

#[derive(Default)]
struct MockJoypadIo {
    port_a_in: u8,
    port_b_in: u8,
    port_a_out: u8,
    port_b_out: u8,
}

impl PsgIoPorts for MockJoypadIo {
    fn read_port_a(&mut self) -> u8 {
        self.port_a_in
    }
    fn read_port_b(&mut self) -> u8 {
        self.port_b_in
    }
    fn write_port_a(&mut self, val: u8) {
        self.port_a_out = val;
    }
    fn write_port_b(&mut self, val: u8) {
        self.port_b_out = val;
    }
}

#[test]
fn ym2203_ssg_io_ports_and_prescalers() {
    let mut io = MockJoypadIo {
        port_a_in: 0xA5,
        port_b_in: 0x5A,
        port_a_out: 0,
        port_b_out: 0,
    };
    let mut chip = OpnChip::new(OpnVariant::Ym2203, PC88_YM2203_CLOCK);

    // YM2203 has zero ADPCM RAM
    assert!(chip.adpcm_ram().is_empty());
    assert!(chip.rhythm().is_none());
    assert!(chip.adpcm().is_none());

    // Verify prescaler select registers ($2D, $2E, $2F)
    assert!((chip.sample_rate_hz() - (3_993_600.0 / 72.0)).abs() < 1e-6);
    chip.write_reg_port0(0x2E, 0x00, &mut io);
    assert!((chip.sample_rate_hz() - (3_993_600.0 / 36.0)).abs() < 1e-6);
    chip.write_reg_port0(0x2F, 0x00, &mut io);
    assert!((chip.sample_rate_hz() - (3_993_600.0 / 24.0)).abs() < 1e-6);
    chip.write_reg_port0(0x2D, 0x00, &mut io);
    assert!((chip.sample_rate_hz() - (3_993_600.0 / 72.0)).abs() < 1e-6);

    // Verify PC-88 joypad I/O port reads ($0E = Port A input, $0F = Port B output)
    // Mixer $07: bit 6 = 0 (Port A input), bit 7 = 1 (Port B output), bit 0 = 0 (Ch A tone on)
    chip.write_reg_port0(0x07, 0x80 | 0x3E, &mut io);
    chip.write_addr_port0(0x0E);
    assert_eq!(chip.read_data(&mut io), 0xA5);

    chip.write_reg_port0(0x0F, 0xC3, &mut io);
    assert_eq!(io.port_b_out, 0xC3);
    chip.write_addr_port0(0x0F);
    assert_eq!(chip.read_data(&mut io), 0xC3);

    // Verify SSG tone channel A produces audible square wave
    chip.write_reg_port0(0x00, 100, &mut io); // Ch A period = 100
    chip.write_reg_port0(0x01, 0, &mut io);
    chip.write_reg_port0(0x08, 0x0F, &mut io); // Ch A max fixed volume

    let mut min_s = f32::MAX;
    let mut max_s = f32::MIN;
    for _ in 0..512 {
        let (l, r) = chip.step_sample(&mut io);
        assert_eq!(l, r);
        min_s = min_s.min(l);
        max_s = max_s.max(l);
    }
    assert!(
        max_s - min_s > 0.1,
        "SSG tone must toggle with clear amplitude (min={min_s}, max={max_s})"
    );
}

#[test]
fn ym2608_device_id_six_channels_pan_and_lfo() {
    let mut io = NoIoPorts;
    let mut chip = OpnChip::new(OpnVariant::Ym2608, PC88_YM2608_CLOCK);

    // YM2608 hardware ID on Port 0 $FF
    chip.write_addr_port0(0xFF);
    assert_eq!(chip.read_data(&mut io), YM2608_DEVICE_ID);

    // Configure Port 1 Channel 3 (Ch 4th overall) panned LEFT ONLY ($B4 = 0x80)
    chip.write_reg_port1(0x3C, 0x01, &mut io); // S4 MUL=1
    chip.write_reg_port1(0x4C, 0x00, &mut io); // S4 TL=0
    chip.write_reg_port1(0x5C, 0x1F, &mut io); // AR=31
    chip.write_reg_port1(0x8C, 0x0F, &mut io);
    chip.write_reg_port1(0xB0, 0x07, &mut io);
    chip.write_reg_port1(0xB4, 0x80, &mut io); // Left only
    chip.write_reg_port1(0xA4, (4 << 3) | 0x04, &mut io);
    chip.write_reg_port1(0xA0, 0x00, &mut io);

    // With SCH=0 (power-on default), key-on to ch 4 ($28 = 0x84) is ignored
    chip.write_reg_port0(0x28, 0x84, &mut io);
    for _ in 0..64 {
        let (l, r) = chip.step_sample(&mut io);
        assert_eq!(l, 0.0);
        assert_eq!(r, 0.0);
    }

    // Enable 6-channel OPNA mode via $29 = 0x83 and key on Ch 4 ($28 = 0x84)
    chip.write_reg_port0(0x29, 0x83, &mut io);
    chip.write_reg_port0(0x28, 0x84, &mut io);

    let mut peak_l = 0.0f32;
    let mut peak_r = 0.0f32;
    for _ in 0..256 {
        let (l, r) = chip.step_sample(&mut io);
        peak_l = peak_l.max(l.abs());
        peak_r = peak_r.max(r.abs());
    }
    assert!(peak_l > 0.1, "Left-panned Port 1 FM ch must sound on Left");
    assert_eq!(
        peak_r, 0.0,
        "Left-panned Port 1 FM ch must be silent on Right"
    );

    // Global LFO AM & PM test: enable fast LFO ($22 = 0x0F, rate 7) with AMS=3, PMS=7, AM-ON=1
    let mut lfo_off = OpnChip::new(OpnVariant::Ym2608, PC88_YM2608_CLOCK);
    let mut lfo_on = OpnChip::new(OpnVariant::Ym2608, PC88_YM2608_CLOCK);
    for (c, enable_lfo) in [(&mut lfo_off, false), (&mut lfo_on, true)] {
        if enable_lfo {
            c.write_reg_port0(0x22, 0x0F, &mut io); // LFO ON, fastest rate 7
        }
        c.write_reg_port0(0x3C, 0x01, &mut io);
        c.write_reg_port0(0x4C, 0x00, &mut io);
        c.write_reg_port0(0x5C, 0x1F, &mut io);
        c.write_reg_port0(0x6C, 0x80, &mut io); // AM-ON = 1, D1R = 0
        c.write_reg_port0(0x8C, 0x0F, &mut io);
        c.write_reg_port0(0xB0, 0x07, &mut io);
        c.write_reg_port0(0xB4, 0xF7, &mut io); // L+R, AMS=3 (11.8 dB), PMS=7 (±80 cents)
        c.write_reg_port0(0xA4, (4 << 3) | 0x04, &mut io);
        c.write_reg_port0(0xA0, 0x00, &mut io);
        c.write_reg_port0(0x28, 0x80, &mut io);
    }

    let mut lfo_diff = 0.0f64;
    for _ in 0..1024 {
        let (a, _) = lfo_off.step_sample(&mut io);
        let (b, _) = lfo_on.step_sample(&mut io);
        lfo_diff += f64::from((a - b).abs());
    }
    assert!(
        lfo_diff > 10.0,
        "Global LFO (AM + PM) must distinctly modulate FM output (diff={lfo_diff})"
    );
}

#[test]
fn ym2608_six_channel_procedural_rhythm_synth() {
    let mut io = NoIoPorts;
    let mut drum_waves: Vec<Vec<f32>> = Vec::with_capacity(6);

    for inst in 0..6u8 {
        let mut chip = OpnChip::new(OpnVariant::Ym2608, PC88_YM2608_CLOCK);
        chip.write_reg_port0(0x11, 63, &mut io); // RTL = max
                                                 // Alternate Left-only and Right-only pan to test per-drum stereo panning
        let pan = if inst.is_multiple_of(2) { 0x80 } else { 0x40 };
        chip.write_reg_port0(0x18 + inst, pan | 31, &mut io); // IL = max
        chip.write_reg_port0(0x10, 1 << inst, &mut io); // Key-on instrument `inst`

        let mut active_side = Vec::with_capacity(512);
        let mut peak_active = 0.0f32;
        let mut peak_silent = 0.0f32;
        for _ in 0..512 {
            let (l, r) = chip.step_sample(&mut io);
            let (a, s) = if inst.is_multiple_of(2) {
                (l, r)
            } else {
                (r, l)
            };
            peak_active = peak_active.max(a.abs());
            peak_silent = peak_silent.max(s.abs());
            active_side.push(a);
        }
        assert!(
            peak_active > 0.05,
            "Rhythm instrument {inst} must produce audible output (peak={peak_active})"
        );
        assert_eq!(
            peak_silent, 0.0,
            "Rhythm instrument {inst} must stay silent on unpanned channel"
        );

        // Dump bit 7 must silence the active voice immediately
        chip.write_reg_port0(0x10, 0x80 | (1 << inst), &mut io);
        let (l_after, r_after) = chip.step_sample(&mut io);
        assert_eq!(l_after, 0.0);
        assert_eq!(r_after, 0.0);

        drum_waves.push(active_side);
    }

    // All 6 procedural drums must be pairwise distinct
    for i in 0..6 {
        for j in (i + 1)..6 {
            let diff: f64 = drum_waves[i]
                .iter()
                .zip(&drum_waves[j])
                .map(|(&a, &b)| f64::from((a - b).abs()))
                .sum();
            assert!(
                diff > 1.0,
                "Rhythm instruments {i} and {j} must sound distinct (diff={diff})"
            );
        }
    }
}

#[test]
fn ym2608_adpcm_b_256kib_dram_rw_playback_and_flags() {
    let mut io = NoIoPorts;
    let mut chip = OpnChip::new(OpnVariant::Ym2608, PC88_YM2608_CLOCK);
    assert_eq!(chip.adpcm_ram().len(), ADPCM_RAM_SIZE);

    // Unmask all extended status flags (ZERO, BRDY, EOS, TB, TA) and clear latched flags
    chip.write_reg_port1(0x10, 0x80, &mut io);
    chip.write_reg_port1(0x10, 0x00, &mut io);

    // Encode a clean 64-byte (128-nibble) Delta-T ADPCM sine wave
    let mut enc_sig = 0i32;
    let mut enc_step = wasmulator_sound_opn::ADPCM_STEP_MIN;
    let mut encoded = [0u8; 64];
    for (i, slot) in encoded.iter_mut().enumerate() {
        let s0 = ((i as f64 * 2.0 * 0.25).sin() * 20_000.0) as i16;
        let s1 = (((i as f64 * 2.0 + 1.0) * 0.25).sin() * 20_000.0) as i16;
        let hi = encode_sample(s0, &mut enc_sig, &mut enc_step);
        let lo = encode_sample(s1, &mut enc_sig, &mut enc_step);
        *slot = (hi << 4) | (lo & 0x0F);
    }

    // 1. Write 64 bytes into high external DRAM using ×8-bit mode (RAM_TYPE=1 -> 32 bytes/unit)
    // Start unit = 0x1FFE (byte 262_080), Stop unit = 0x1FFF (byte 262_143 = end of 256 KiB!)
    chip.write_reg_port1(0x00, 0x01, &mut io); // RESET
    chip.write_reg_port1(0x01, 0xC1, &mut io); // L+R, RAM_TYPE=1 (32B/unit)
    chip.write_reg_port1(0x02, 0xFE, &mut io); // Start = 0x1FFE
    chip.write_reg_port1(0x03, 0x1F, &mut io);
    chip.write_reg_port1(0x04, 0xFF, &mut io); // Stop = 0x1FFF (64 bytes total)
    chip.write_reg_port1(0x05, 0x1F, &mut io);
    chip.write_reg_port1(0x0C, 0xFF, &mut io); // Limit = 0x1FFF -> triggers ZERO at byte 262_143
    chip.write_reg_port1(0x0D, 0x1F, &mut io);
    chip.write_reg_port1(0x00, 0x60, &mut io); // External DRAM write mode (MEM_DATA | REC)
    assert_ne!(chip.read_status_ext() & STATUS_BRDY, 0);

    for &b in &encoded {
        chip.write_reg_port1(0x08, b, &mut io);
    }
    let st_after_write = chip.read_status_ext();
    assert_ne!(st_after_write & STATUS_BRDY, 0, "BRDY must assert on write");
    assert_ne!(
        st_after_write & STATUS_EOS,
        0,
        "EOS must assert upon reaching Stop address"
    );
    assert_ne!(
        st_after_write & STATUS_ZERO,
        0,
        "ZERO must assert upon reaching Limit address"
    );

    // 2. Read back all 64 bytes via Port 1 $08 (with 2-byte hardware dummy prefetch!)
    chip.write_reg_port1(0x10, 0x80, &mut io); // Clear flags
    chip.write_reg_port1(0x00, 0x01, &mut io); // RESET
    chip.write_reg_port1(0x00, 0x20, &mut io); // External DRAM read mode (MEM_DATA)
    chip.write_addr_port1(0x08);
    let _dummy1 = chip.read_data(&mut io);
    let _dummy2 = chip.read_data(&mut io);
    let mut readback = [0u8; 64];
    for slot in &mut readback {
        *slot = chip.read_data(&mut io);
    }
    assert_eq!(
        readback, encoded,
        "256 KiB DRAM write/readback via $08 must match byte-for-byte"
    );
    assert_ne!(chip.read_status_ext() & STATUS_EOS, 0);

    // 3. Play back the 64-byte sample from DRAM (Right-only pan) and verify EOS + PCM_BSY!
    chip.write_reg_port1(0x10, 0x80, &mut io); // Clear flags
    chip.write_reg_port1(0x00, 0x01, &mut io); // RESET
    chip.write_reg_port1(0x01, 0x41, &mut io); // Right-only pan, RAM_TYPE=1
    chip.write_reg_port1(0x09, 0x00, &mut io); // Delta-N = 0x8000 (0.5 sample/FM tick)
    chip.write_reg_port1(0x0A, 0x80, &mut io);
    chip.write_reg_port1(0x0B, 0xFF, &mut io); // Max level
    chip.write_reg_port1(0x00, 0xA0, &mut io); // START | MEM_DATA (one-shot)

    assert_ne!(chip.read_status_ext() & STATUS_PCM_BUSY, 0);
    assert_eq!(chip.read_status_ext() & STATUS_EOS, 0);

    let mut peak_l = 0.0f32;
    let mut peak_r = 0.0f32;
    let mut eos_sample = None;
    for step in 0..400 {
        let (l, r) = chip.step_sample(&mut io);
        peak_l = peak_l.max(l.abs());
        peak_r = peak_r.max(r.abs());
        if (chip.read_status_ext() & STATUS_EOS) != 0 && eos_sample.is_none() {
            eos_sample = Some(step);
            break;
        }
    }
    assert_eq!(peak_l, 0.0, "Right-panned ADPCM-B must be silent on Left");
    assert!(
        peak_r > 0.1,
        "ADPCM-B playback must produce audible audio on Right (peak_r={peak_r})"
    );
    assert!(
        eos_sample.is_some(),
        "One-shot ADPCM-B playback must assert EOS at stop address"
    );
    assert_eq!(
        chip.read_status_ext() & STATUS_PCM_BUSY,
        0,
        "PCM_BSY must clear once one-shot playback completes"
    );

    // 4. Repeat mode ($00 = 0xB0): stays busy past EOS and keeps producing audio
    chip.write_reg_port1(0x10, 0x80, &mut io);
    chip.write_reg_port1(0x00, 0x01, &mut io);
    chip.write_reg_port1(0x01, 0xC1, &mut io);
    chip.write_reg_port1(0x00, 0xB0, &mut io); // START | MEM_DATA | REPEAT
    for _ in 0..400 {
        chip.step_sample(&mut io);
    }
    assert_ne!(chip.read_status_ext() & STATUS_EOS, 0);
    assert_ne!(
        chip.read_status_ext() & STATUS_PCM_BUSY,
        0,
        "REPEAT mode must keep PCM_BSY asserted across loop wrap"
    );
}

#[test]
fn ym2612_ch6_dac_panning_and_optional_ladder_effect() {
    let mut io = NoIoPorts;
    let mut chip = OpnChip::new(OpnVariant::Ym2612, MD_YM2612_CLOCK);

    assert!(chip.psg().is_none());
    assert!(chip.rhythm().is_none());
    assert!(chip.adpcm().is_none());
    assert!(chip.adpcm_ram().is_empty());
    assert!((chip.sample_rate_hz() - (7_670_454.0 / 144.0)).abs() < 1e-6);

    // Enable Channel 6 PCM DAC ($2B = 0x80) and pan Center ($B6 = 0xC0)
    chip.write_reg_port0(0x2B, 0x80, &mut io);
    chip.write_reg_port1(0xB6, 0xC0, &mut io);

    // Center value 0x80 -> exact 0.0 when ladder is off
    chip.write_reg_port0(0x2A, 0x80, &mut io);
    let (l0, r0) = chip.step_sample(&mut io);
    assert_eq!(l0, 0.0);
    assert_eq!(r0, 0.0);

    // Positive peak 0xFF -> positive stereo output
    chip.write_reg_port0(0x2A, 0xFF, &mut io);
    let (lp, rp) = chip.step_sample(&mut io);
    assert!(lp > 0.15 && rp > 0.15 && lp == rp);

    // Negative peak 0x00 -> negative stereo output, panned Left-only ($B6 = 0x80)
    chip.write_reg_port1(0xB6, 0x80, &mut io);
    chip.write_reg_port0(0x2A, 0x00, &mut io);
    let (ln, rn) = chip.step_sample(&mut io);
    assert!(ln < -0.15);
    assert_eq!(rn, 0.0);

    // Enable optional YM2612 discrete DAC ladder effect -> produces crossover bias at 0x80
    chip.set_ladder_effect(true);
    chip.write_reg_port1(0xB6, 0xC0, &mut io);
    chip.write_reg_port0(0x2A, 0x80, &mut io);
    let (ll, rl) = chip.step_sample(&mut io);
    assert!(ll > 0.0 && ll == rl);
    assert_ne!(ll, l0);
}

#[test]
fn savestate_roundtrip_is_bit_exact_across_all_variants() {
    let mut io = NoIoPorts;

    for &(variant, clock) in &[
        (OpnVariant::Ym2203, PC88_YM2203_CLOCK),
        (OpnVariant::Ym2608, PC88_YM2608_CLOCK),
        (OpnVariant::Ym2612, MD_YM2612_CLOCK),
    ] {
        let mut chip = OpnChip::new(variant, clock);

        // Configure rich active state: FM + SSG-EG + Timers + variant extras
        setup_rich_4op_patch(&mut chip, 0, 3, 6);
        chip.write_reg_port0(0x9C, 0x0A, &mut io); // SSG-EG alternating on Ch0 S4
        chip.write_reg_port0(0x24, 0xF0, &mut io);
        chip.write_reg_port0(0x25, 0x02, &mut io);
        chip.write_reg_port0(0x26, 0xFA, &mut io);
        chip.write_reg_port0(0x27, 0x0F, &mut io);

        match variant {
            OpnVariant::Ym2203 => {
                chip.write_reg_port0(0x00, 142, &mut io);
                chip.write_reg_port0(0x07, 0x3E, &mut io);
                chip.write_reg_port0(0x08, 0x0E, &mut io);
            }
            OpnVariant::Ym2608 => {
                chip.write_reg_port0(0x29, 0x83, &mut io);
                chip.write_reg_port0(0x22, 0x0D, &mut io); // LFO active
                chip.write_reg_port0(0x11, 55, &mut io);
                chip.write_reg_port0(0x18, 0xDF, &mut io); // BD L+R
                chip.write_reg_port0(0x19, 0x9E, &mut io); // SD L
                chip.write_reg_port0(0x10, 0x03, &mut io); // Trigger BD+SD
                chip.write_reg_port1(0x10, 0x00, &mut io);
                chip.write_reg_port1(0x01, 0xC1, &mut io);
                if let Some(ram) = chip.adpcm_ram_mut() {
                    for (i, b) in ram.iter_mut().take(128).enumerate() {
                        *b = ((i as u8).wrapping_mul(37)) ^ 0x5A;
                    }
                    ram[ADPCM_RAM_SIZE - 1] = 0xEE;
                }
                chip.write_reg_port1(0x02, 0x00, &mut io);
                chip.write_reg_port1(0x03, 0x00, &mut io);
                chip.write_reg_port1(0x04, 0x03, &mut io);
                chip.write_reg_port1(0x05, 0x00, &mut io);
                chip.write_reg_port1(0x09, 0x00, &mut io);
                chip.write_reg_port1(0x0A, 0x60, &mut io);
                chip.write_reg_port1(0x0B, 0xE0, &mut io);
                chip.write_reg_port1(0x00, 0xB0, &mut io); // Active repeating ADPCM
            }
            OpnVariant::Ym2612 => {
                chip.set_ladder_effect(true);
                chip.write_reg_port0(0x22, 0x0E, &mut io);
                chip.write_reg_port0(0x2B, 0x80, &mut io);
                chip.write_reg_port0(0x2A, 0xC4, &mut io);
            }
        }

        // Advance partway through playback before taking snapshot
        for _ in 0..333 {
            chip.step_sample(&mut io);
        }

        let snap = chip.save_snapshot();
        if matches!(variant, OpnVariant::Ym2608) {
            assert_eq!(snap.adpcm.as_ref().unwrap().ram.len(), ADPCM_RAM_SIZE);
            assert_eq!(snap.adpcm.as_ref().unwrap().ram[ADPCM_RAM_SIZE - 1], 0xEE);
        } else {
            assert!(
                snap.adpcm.is_none(),
                "Non-YM2608 snapshots must not include ADPCM RAM"
            );
        }

        // Round-trip via postcard binary serialization
        let bytes = postcard::to_allocvec(&snap).expect("postcard serialize");
        let decoded: OpnSnapshot = postcard::from_bytes(&bytes).expect("postcard deserialize");
        assert_eq!(snap, decoded);

        let mut restored = OpnChip::new(variant, clock);
        restored.load_snapshot(&decoded);
        assert_eq!(chip, restored);

        // Run both original and restored chips for 2000 samples: must be BIT-EXACT!
        for sample_idx in 0..2000 {
            let (l1, r1) = chip.step_sample(&mut io);
            let (l2, r2) = restored.step_sample(&mut io);
            assert_eq!(
                (l1.to_bits(), r1.to_bits()),
                (l2.to_bits(), r2.to_bits()),
                "Bit-exact divergence on {variant:?} at sample {sample_idx}"
            );
            assert_eq!(chip.read_status_ext(), restored.read_status_ext());
            assert_eq!(chip.irq_pending(), restored.irq_pending());
        }
    }

    // Also verify JSON serialization round-trip for YM2203 & YM2612 snapshots
    for &(variant, clock) in &[
        (OpnVariant::Ym2203, PC88_YM2203_CLOCK),
        (OpnVariant::Ym2612, MD_YM2612_CLOCK),
    ] {
        let mut chip = OpnChip::new(variant, clock);
        setup_rich_4op_patch(&mut chip, 1, 5, 3);
        for _ in 0..100 {
            chip.step_sample(&mut io);
        }
        let snap = chip.save_snapshot();
        let json = serde_json::to_string(&snap).expect("json serialize");
        let back: OpnSnapshot = serde_json::from_str(&json).expect("json deserialize");
        assert_eq!(snap, back);
    }
}

#[test]
fn fm_multiple_detune_pitch_ratios_and_step_cycles() {
    let mut io = NoIoPorts;

    let mut measure_zero_crossings = |mul: u8, dt: u8| -> u32 {
        let mut chip = OpnChip::new(OpnVariant::Ym2203, PC88_YM2203_CLOCK);
        chip.write_reg_port0(0x3C, (dt << 4) | (mul & 0x0F), &mut io); // S4 DT/MUL
        chip.write_reg_port0(0x4C, 0x00, &mut io); // TL=0
        chip.write_reg_port0(0x5C, 0x1F, &mut io); // AR=31
        chip.write_reg_port0(0x8C, 0x0F, &mut io);
        chip.write_reg_port0(0xB0, 0x07, &mut io); // Alg 7 (S4 pure sine)
        chip.write_reg_port0(0xA4, (4 << 3) | 0x04, &mut io);
        chip.write_reg_port0(0xA0, 0x3B, &mut io); // ~440 Hz at MUL=1
        chip.write_reg_port0(0x28, 0x80, &mut io);

        let mut prev = 0.0f32;
        let mut crossings = 0u32;
        for _ in 0..4096 {
            let (s, _) = chip.step_sample(&mut io);
            if prev <= 0.0 && s > 0.0 {
                crossings += 1;
            }
            prev = s;
        }
        crossings
    };

    let c_half = measure_zero_crossings(0, 0); // 0.5x (~220 Hz)
    let c_one = measure_zero_crossings(1, 0); // 1x (~440 Hz)
    let c_two = measure_zero_crossings(2, 0); // 2x (~880 Hz)
    let c_four = measure_zero_crossings(4, 0); // 4x (~1760 Hz)

    assert!((14..=18).contains(&c_half), "0.5x crossings={c_half}");
    assert!((c_one as i32 - (c_half as i32) * 2).abs() <= 2);
    assert!((c_two as i32 - (c_one as i32) * 2).abs() <= 2);
    assert!((c_four as i32 - (c_two as i32) * 2).abs() <= 2);

    // Detune +3 vs -3 must slightly shift phase accumulator in opposite directions
    let mut c_pos = OpnChip::new(OpnVariant::Ym2203, PC88_YM2203_CLOCK);
    let mut c_zero = OpnChip::new(OpnVariant::Ym2203, PC88_YM2203_CLOCK);
    let mut c_neg = OpnChip::new(OpnVariant::Ym2203, PC88_YM2203_CLOCK);
    for (c, dt) in [(&mut c_pos, 3u8), (&mut c_zero, 0u8), (&mut c_neg, 7u8)] {
        c.write_reg_port0(0x3C, (dt << 4) | 1, &mut io);
        c.write_reg_port0(0x5C, 0x1F, &mut io);
        c.write_reg_port0(0xA4, (5 << 3) | 0x04, &mut io);
        c.write_reg_port0(0xA0, 0x00, &mut io);
        c.write_reg_port0(0x28, 0x80, &mut io);
        c.step_sample(&mut io);
    }
    let p_neg = c_neg.fm().channels[0].ops[3].phase;
    let p_zero = c_zero.fm().channels[0].ops[3].phase;
    let p_pos = c_pos.fm().channels[0].ops[3].phase;
    assert!(p_neg < p_zero && p_zero < p_pos);

    // step_cycles matches step_sample bit-for-bit across arbitrary cycle chunks
    let mut a = OpnChip::new(OpnVariant::Ym2608, PC88_YM2608_CLOCK);
    let mut b = OpnChip::new(OpnVariant::Ym2608, PC88_YM2608_CLOCK);
    setup_rich_4op_patch(&mut a, 0, 2, 4);
    setup_rich_4op_patch(&mut b, 0, 2, 4);
    let mut out_a = Vec::new();
    for _ in 0..10 {
        out_a.push(a.step_sample(&mut io));
    }
    let mut out_b = Vec::new();
    // 10 * 144 = 1440 master clocks split into uneven chunks (1000 + 440)
    b.step_cycles(1000, &mut io, |l, r| out_b.push((l, r)));
    b.step_cycles(440, &mut io, |l, r| out_b.push((l, r)));
    assert_eq!(out_a.len(), out_b.len());
    for (sa, sb) in out_a.iter().zip(&out_b) {
        assert_eq!(
            (sa.0.to_bits(), sa.1.to_bits()),
            (sb.0.to_bits(), sb.1.to_bits())
        );
    }
}

#[test]
fn ym2608_rhythm_levels_and_adpcm_x1_dram_and_cpu_mode() {
    let mut io = NoIoPorts;
    let mut chip = OpnChip::new(OpnVariant::Ym2608, PC88_YM2608_CLOCK);

    // Rhythm RTL=0 mutes output even when active
    chip.write_reg_port0(0x11, 0, &mut io);
    chip.write_reg_port0(0x18, 0xDF, &mut io);
    chip.write_reg_port0(0x10, 0x01, &mut io);
    for _ in 0..64 {
        let (l, r) = chip.step_sample(&mut io);
        assert_eq!(l, 0.0);
        assert_eq!(r, 0.0);
    }

    // Rhythm IL=31 is strictly louder than IL=15
    let mut peak_for_il = |il: u8| -> f32 {
        let mut c = OpnChip::new(OpnVariant::Ym2608, PC88_YM2608_CLOCK);
        c.write_reg_port0(0x11, 63, &mut io);
        c.write_reg_port0(0x18, 0xC0 | (il & 0x1F), &mut io);
        c.write_reg_port0(0x10, 0x01, &mut io);
        let mut p = 0.0f32;
        for _ in 0..256 {
            p = p.max(c.step_sample(&mut io).0.abs());
        }
        p
    };
    let p31 = peak_for_il(31);
    let p15 = peak_for_il(15);
    assert!(p31 > p15 * 2.0);

    // ADPCM-B ×1-bit addressing mode (RAM_TYPE=0 -> 4 bytes/unit) write & readback
    chip.write_reg_port1(0x10, 0x80, &mut io);
    chip.write_reg_port1(0x10, 0x00, &mut io);
    chip.write_reg_port1(0x00, 0x01, &mut io);
    chip.write_reg_port1(0x01, 0xC0, &mut io); // RAM_TYPE=0 (4B/unit)
    chip.write_reg_port1(0x02, 0x10, &mut io); // Start unit 0x10 -> byte 64
    chip.write_reg_port1(0x03, 0x00, &mut io);
    chip.write_reg_port1(0x04, 0x11, &mut io); // Stop unit 0x11 -> byte 71 (8 bytes)
    chip.write_reg_port1(0x05, 0x00, &mut io);
    chip.write_reg_port1(0x00, 0x60, &mut io);
    let pattern = [0x12u8, 0x34, 0x56, 0x78, 0x9A, 0xBC, 0xDE, 0xF0];
    for &b in &pattern {
        chip.write_reg_port1(0x08, b, &mut io);
    }
    assert_eq!(&chip.adpcm_ram()[64..72], &pattern);

    // CPU-driven ADPCM-B playback ($00 = 0x80: START=1, MEM_DATA=0, REC=0)
    chip.write_reg_port1(0x10, 0x80, &mut io);
    chip.write_reg_port1(0x00, 0x01, &mut io);
    chip.write_reg_port1(0x01, 0xC0, &mut io);
    chip.write_reg_port1(0x09, 0xFF, &mut io);
    chip.write_reg_port1(0x0A, 0xFF, &mut io); // Max Delta-N
    chip.write_reg_port1(0x0B, 0xFF, &mut io);
    chip.write_reg_port1(0x00, 0x80, &mut io);
    assert_ne!(chip.read_status_ext() & STATUS_BRDY, 0);

    let mut cpu_peak = 0.0f32;
    for _ in 0..32 {
        chip.write_reg_port1(0x08, 0x77, &mut io); // Positive high/low nibbles
        for _ in 0..4 {
            let (l, _) = chip.step_sample(&mut io);
            cpu_peak = cpu_peak.max(l.abs());
        }
    }
    assert!(cpu_peak > 0.05, "CPU-driven ADPCM playback must emit audio");
}
