// SPDX-License-Identifier: MIT
//! Comprehensive unit tests for `wasmulator-sound-y8950` (Yamaha Y8950 / MSX-AUDIO).

use wasmulator_sound_y8950::{
    decode_nibble, encode_sample, AdpcmEngine, Y8950EgState, Y8950IoPorts, ADPCM_STEP_MAX,
    ADPCM_STEP_MIN, CLOCKS_PER_SAMPLE, STATUS_ADPCM_BUSY, STATUS_BRDY, STATUS_EOS, STATUS_IRQ,
    STATUS_TIMER1, STATUS_TIMER2, TIMER1_SAMPLES_PER_TICK, TIMER2_SAMPLES_PER_TICK, Y8950,
    Y8950_EG_SILENCE,
};

/// Helper to configure channel 0 with a simple, audible 2-op patch.
fn setup_ch0_patch(chip: &mut Y8950, additive: bool, fb: u8, egt: bool) {
    let flags = if egt { 0x21 } else { 0x01 }; // MULT=1, optional EGT
    chip.write_register(0x20, flags); // Modulator (slot 0)
    chip.write_register(0x23, flags); // Carrier (slot 3)
    chip.write_register(0x40, 0x10); // Modulator TL = 16
    chip.write_register(0x43, 0x00); // Carrier TL = 0 (max)
    chip.write_register(0x60, 0xF4); // Modulator AR=15, DR=4
    chip.write_register(0x63, 0xE8); // Carrier AR=14, DR=8
    chip.write_register(0x80, 0x48); // Modulator SL=4, RR=8
    chip.write_register(0x83, 0x48); // Carrier SL=4, RR=8
    chip.write_register(0xC0, ((fb & 7) << 1) | u8::from(additive));
    chip.write_register(0xA0, 0x44); // F-num = 0x244 (580 -> ~440 Hz at block 4)
}

#[test]
fn fm_adsr_fm_vs_additive_feedback_and_ksl_ksr() {
    let mut chip = Y8950::new();
    setup_ch0_patch(&mut chip, false, 4, true);
    chip.write_register(0xB0, 0x32); // Key-On, block=4, fnum_hi=2 -> fnum=0x244

    assert_eq!(chip.operator(3).eg_state, Y8950EgState::Attack);

    let mut saw_decay = false;
    let mut saw_sustain = false;
    let mut peak_pos = 0i16;
    let mut peak_neg = 0i16;
    for _ in 0..8000 {
        let s = chip.clock_sample();
        peak_pos = peak_pos.max(s);
        peak_neg = peak_neg.min(s);
        match chip.operator(3).eg_state {
            Y8950EgState::Decay => saw_decay = true,
            Y8950EgState::Sustain => saw_sustain = true,
            _ => {}
        }
    }
    assert!(saw_decay, "carrier must transition through Decay");
    assert!(saw_sustain, "sustained carrier must reach Sustain");
    assert!(
        peak_pos > 1000,
        "expected strong positive FM peak, got {peak_pos}"
    );
    assert!(
        peak_neg < -1000,
        "expected strong negative FM peak, got {peak_neg}"
    );

    // Key-Off -> Release -> Off (exact zero silence)
    chip.write_register(0xB0, 0x12);
    assert_eq!(chip.operator(3).eg_state, Y8950EgState::Release);
    for _ in 0..20_000 {
        chip.clock_sample();
    }
    assert_eq!(chip.operator(3).eg_state, Y8950EgState::Off);
    assert_eq!(chip.operator(3).eg_level, Y8950_EG_SILENCE);
    assert_eq!(chip.clock_sample(), 0);

    // Compare FM (CNT=0) vs Additive (CNT=1) and FB=0 vs FB=7
    let mut fm_chip = Y8950::new();
    let mut add_chip = Y8950::new();
    let mut fb_chip = Y8950::new();
    setup_ch0_patch(&mut fm_chip, false, 0, true);
    setup_ch0_patch(&mut add_chip, true, 0, true);
    setup_ch0_patch(&mut fb_chip, false, 7, true);
    for c in [&mut fm_chip, &mut add_chip, &mut fb_chip] {
        c.write_register(0x63, 0xF0);
        c.write_register(0x60, 0xF0);
        c.write_register(0xB0, 0x32);
    }
    let mut fm_vs_add_diffs = 0usize;
    let mut fm_vs_fb_diffs = 0usize;
    for _ in 0..512 {
        let s_fm = fm_chip.clock_sample();
        let s_add = add_chip.clock_sample();
        let s_fb = fb_chip.clock_sample();
        if s_fm != s_add {
            fm_vs_add_diffs += 1;
        }
        if s_fm != s_fb {
            fm_vs_fb_diffs += 1;
        }
    }
    assert!(
        fm_vs_add_diffs > 200,
        "CNT=0 (FM) and CNT=1 (Additive) must differ"
    );
    assert!(
        fm_vs_fb_diffs > 200,
        "FB=7 must visibly modulate output vs FB=0"
    );

    // Verify KSL reduces amplitude at high octaves.
    let mut no_ksl = Y8950::new();
    let mut high_ksl = Y8950::new();
    for (c, ksl_bits) in [(&mut no_ksl, 0x00u8), (&mut high_ksl, 0xC0u8)] {
        c.write_register(0x23, 0x21);
        c.write_register(0x40, 0x3F); // Mute modulator
        c.write_register(0x43, ksl_bits); // KSL = 0 vs 6.0 dB/oct
        c.write_register(0x63, 0xF0);
        c.write_register(0x83, 0x0F);
        c.write_register(0xA0, 0xFF);
        c.write_register(0xB0, 0x3F); // Block 7, fnum=0x3FF, Key-On
    }
    let mut peak_no_ksl = 0i32;
    let mut peak_high_ksl = 0i32;
    for _ in 0..256 {
        peak_no_ksl = peak_no_ksl.max(i32::from(no_ksl.clock_sample()).abs());
        peak_high_ksl = peak_high_ksl.max(i32::from(high_ksl.clock_sample()).abs());
    }
    assert!(
        peak_no_ksl > peak_high_ksl * 4,
        "6 dB/oct KSL at block 7 must strongly attenuate carrier ({peak_no_ksl} vs {peak_high_ksl})"
    );
}

#[test]
fn fm_all_9_channels_and_rhythm_percussion_mode() {
    // Verify all 9 melody channels map to the right operator slots and emit non-zero output.
    let mod_offsets = [0x00, 0x01, 0x02, 0x08, 0x09, 0x0A, 0x10, 0x11, 0x12];
    let car_offsets = [0x03, 0x04, 0x05, 0x0B, 0x0C, 0x0D, 0x13, 0x14, 0x15];
    for ch in 0..9 {
        let mut chip = Y8950::new();
        chip.write_register(0x20 + mod_offsets[ch], 0x21);
        chip.write_register(0x20 + car_offsets[ch], 0x21);
        chip.write_register(0x40 + mod_offsets[ch], 0x3F);
        chip.write_register(0x40 + car_offsets[ch], 0x00);
        chip.write_register(0x60 + car_offsets[ch], 0xF0);
        chip.write_register(0x80 + car_offsets[ch], 0x0F);
        chip.write_register(0xA0 + ch as u8, 0x80);
        chip.write_register(0xB0 + ch as u8, 0x31); // Key-On, block 4
        let mut peak = 0i32;
        for _ in 0..256 {
            peak = peak.max(i32::from(chip.clock_sample()).abs());
        }
        assert!(
            peak > 1000,
            "FM channel {ch} failed to produce output (peak={peak})"
        );
    }

    // Verify 6+5 rhythm mode triggers BD, SD, TOM, TC, HH independently.
    let instruments: [(u8, usize, &str); 5] = [
        (0x10, 6, "BD"),
        (0x08, 7, "SD"),
        (0x01, 7, "HH"),
        (0x04, 8, "TOM"),
        (0x02, 8, "TC"),
    ];
    for (bit, ch_idx, name) in instruments {
        let mut chip = Y8950::new();
        // Configure slots 12..17 (offsets 0x10..=0x15) with fast attack and full volume.
        for off in 0x10u8..=0x15 {
            chip.write_register(0x20 + off, 0x01);
            chip.write_register(0x40 + off, 0x00);
            chip.write_register(0x60 + off, 0xF8);
            chip.write_register(0x80 + off, 0x48);
        }
        chip.write_register(0xA6, 0x40);
        chip.write_register(0xB6, 0x08);
        chip.write_register(0xA7, 0x80);
        chip.write_register(0xB7, 0x0C);
        chip.write_register(0xA8, 0xC0);
        chip.write_register(0xB8, 0x04);
        chip.write_register(0xBD, 0x20 | bit); // Rhythm enable + single instrument
        assert!(chip.is_rhythm_mode());

        let mut peak = 0i32;
        for _ in 0..512 {
            chip.clock_sample();
            peak = peak.max(i32::from(chip.channel(ch_idx).last_output).abs());
        }
        assert!(
            peak > 500,
            "rhythm instrument {name} produced silent output ({peak})"
        );
    }
}

#[test]
fn fm_am_vib_lfo_and_csm_mode() {
    // 1. AM & VIB LFO modulation with high depth (DAM=1, DVB=1).
    let mut with_lfo = Y8950::new();
    let mut without_lfo = Y8950::new();
    for (c, lfo) in [(&mut with_lfo, true), (&mut without_lfo, false)] {
        c.write_register(0x23, if lfo { 0xE1 } else { 0x21 });
        c.write_register(0x40, 0x3F);
        c.write_register(0x43, 0x00);
        c.write_register(0x63, 0xF0);
        c.write_register(0x83, 0x0F);
        c.write_register(0xBD, if lfo { 0xC0 } else { 0x00 }); // DAM=1, DVB=1
        c.write_register(0xA0, 0xC0);
        c.write_register(0xB0, 0x32);
    }
    let mut diffs = 0usize;
    for _ in 0..5000 {
        if with_lfo.clock_sample() != without_lfo.clock_sample() {
            diffs += 1;
        }
    }
    assert!(
        diffs > 1000,
        "AM/VIB LFO should strongly modulate output (diffs={diffs})"
    );

    // 2. CSM mode triggers FM key-on pulse on Timer 1 overflow even without KON set.
    let mut csm = Y8950::new();
    csm.write_register(0x23, 0x21);
    csm.write_register(0x40, 0x3F);
    csm.write_register(0x43, 0x00);
    csm.write_register(0x63, 0xF0); // Instant attack
    csm.write_register(0x83, 0x04); // Slow release so CSM pulse is audible
    csm.write_register(0xA0, 0x80);
    csm.write_register(0xB0, 0x11); // KON = 0!
    csm.write_register(0x08, 0x80); // CSM = 1
    csm.write_register(0x02, 0xFE); // Timer 1 overflows after 2 ticks (8 FM samples)
    csm.write_register(0x04, 0x01); // Start Timer 1

    let mut peak = 0i32;
    for _ in 0..64 {
        peak = peak.max(i32::from(csm.clock_sample()).abs());
    }
    assert!(
        peak > 500,
        "CSM Timer 1 overflow must trigger audible FM pulse (peak={peak})"
    );
}

#[test]
fn timers_80us_320us_irq_mask_and_reset() {
    let mut chip = Y8950::new();
    // Timer 1 = 0xFF -> overflows on the very first 80 us tick (4 FM samples).
    // Timer 2 = 0xFF -> overflows on the very first 320 us tick (16 FM samples).
    chip.write_register(0x02, 0xFF);
    chip.write_register(0x03, 0xFF);
    chip.write_register(0x04, 0x03); // Start T1 & T2, nothing masked

    // After 3 samples: neither timer has ticked yet.
    for _ in 0..3 {
        chip.clock_sample();
    }
    assert_eq!(
        chip.read_status() & (STATUS_IRQ | STATUS_TIMER1 | STATUS_TIMER2),
        0
    );
    assert!(!chip.irq_pending());

    // 4th sample (TIMER1_SAMPLES_PER_TICK): Timer 1 overflows -> IRQ + FT1.
    chip.clock_sample();
    assert_eq!(TIMER1_SAMPLES_PER_TICK, 4);
    assert_eq!(
        chip.read_status() & (STATUS_IRQ | STATUS_TIMER1 | STATUS_TIMER2),
        STATUS_IRQ | STATUS_TIMER1
    );
    assert!(chip.irq_pending());

    // IRQ reset ($04 = 0x80) clears flags while keeping timers running.
    chip.write_register(0x04, 0x80);
    assert!(!chip.irq_pending());
    assert_eq!(
        chip.read_status() & (STATUS_IRQ | STATUS_TIMER1 | STATUS_TIMER2),
        0
    );

    // Mask Timer 1 ($04 bit 6 = 0x40), keep both timers running -> advance to sample 16 (Timer 2).
    chip.write_register(0x04, 0x43);
    for _ in 4..TIMER2_SAMPLES_PER_TICK {
        chip.clock_sample();
    }
    assert_eq!(
        chip.read_status() & (STATUS_IRQ | STATUS_TIMER1 | STATUS_TIMER2),
        STATUS_IRQ | STATUS_TIMER2
    );

    // Masking Timer 2 clears FT2 and deasserts IRQ immediately.
    chip.write_register(0x04, 0x63);
    assert!(!chip.irq_pending());
    assert_eq!(chip.read_status() & 0xF8, 0);
}

#[test]
fn adpcm_codec_encode_decode_roundtrip() {
    // Encode a clean synthetic triangle/sine-like wave into 4-bit Delta-T nibbles and decode back.
    let mut enc_sig = 0i32;
    let mut enc_step = ADPCM_STEP_MIN;
    let mut dec_sig = 0i32;
    let mut dec_step = ADPCM_STEP_MIN;

    let mut abs_err_sum: i64 = 0;
    let mut peak_decoded = 0i32;
    let count = 256usize;
    for i in 0..count {
        // Pure integer periodic triangle wave in -20000..=+20000 (period 64 samples).
        let phase = (i % 64) as i32;
        let target = if phase < 16 {
            phase * 1250
        } else if phase < 48 {
            20_000 - (phase - 16) * 1250
        } else {
            -20_000 + (phase - 48) * 1250
        } as i16;

        let nibble = encode_sample(target, &mut enc_sig, &mut enc_step);
        assert!(nibble <= 0x0F);
        assert!((ADPCM_STEP_MIN..=ADPCM_STEP_MAX).contains(&enc_step));

        let decoded = decode_nibble(nibble, &mut dec_sig, &mut dec_step);
        assert_eq!(
            enc_sig, dec_sig,
            "encoder and decoder predictors must stay bit-exact"
        );
        assert_eq!(
            enc_step, dec_step,
            "encoder and decoder steps must stay bit-exact"
        );
        peak_decoded = peak_decoded.max(i32::from(decoded).abs());
        abs_err_sum += i64::from((i32::from(target) - i32::from(decoded)).abs());
    }

    let mean_abs_err = abs_err_sum / (count as i64);
    assert!(
        peak_decoded > 15_000,
        "decoded amplitude too small: {peak_decoded}"
    );
    assert!(
        mean_abs_err < 1200,
        "ADPCM roundtrip mean error too large: {mean_abs_err}"
    );
}

#[test]
fn adpcm_ram_register_read_write_and_playback_modes() {
    let mut chip = Y8950::new();
    assert_eq!(chip.adpcm_ram().len(), 256 * 1024);

    // 1. Write 8 bytes to ADPCM RAM via $0F register interface in 256K mode (start=1 -> byte 4, stop=2 -> byte 11).
    let payload: [u8; 8] = [0x37, 0x5A, 0x77, 0x77, 0xF7, 0xF5, 0xC3, 0x10];
    chip.write_register(0x07, 0x01); // Reset ADPCM
    chip.write_register(0x08, 0x00); // 256K RAM mode (4 bytes/unit)
    chip.write_register(0x09, 0x01); // Start = 0x0001 -> byte 4
    chip.write_register(0x0A, 0x00);
    chip.write_register(0x0B, 0x02); // Stop  = 0x0002 -> inclusive byte 11 (8 bytes total)
    chip.write_register(0x0C, 0x00);
    chip.write_register(0x07, 0x60); // REC | MEM_DATA (RAM write mode)
    chip.write_register(0x04, 0x80); // Clear flags

    for (i, &b) in payload.iter().enumerate() {
        chip.write_register(0x0F, b);
        let st = chip.read_status();
        assert_ne!(
            st & STATUS_BRDY,
            0,
            "BRDY must assert on RAM write byte {i}"
        );
        if i == payload.len() - 1 {
            assert_ne!(st & STATUS_EOS, 0, "EOS must assert on final stop byte");
        }
        chip.write_register(0x04, 0x80);
    }
    assert_eq!(&chip.adpcm_ram()[4..12], &payload);

    // 2. Read back the 8 bytes via $0F (verifying 2 dummy prefetch reads!).
    chip.write_register(0x07, 0x20); // MEM_DATA (RAM read mode)
    chip.write_register(0x04, 0x80);
    chip.write_address(0x0F);
    let _dummy1 = chip.read_data();
    assert_ne!(chip.read_status() & STATUS_BRDY, 0);
    let _dummy2 = chip.read_data();
    assert_ne!(chip.read_status() & STATUS_BRDY, 0);
    chip.write_register(0x04, 0x80);

    let mut readback = [0u8; 8];
    for (i, slot) in readback.iter_mut().enumerate() {
        chip.write_address(0x0F);
        *slot = chip.read_data();
        if i == 7 {
            assert_ne!(
                chip.read_status() & STATUS_EOS,
                0,
                "EOS expected on final RAM read"
            );
        }
    }
    assert_eq!(readback, payload);

    // 3. Play back the uploaded ADPCM clip at Delta-N = 0x8000 (half FM rate -> 2 samples/nibble).
    chip.write_register(0x04, 0x80);
    chip.write_register(0x10, 0x00);
    chip.write_register(0x11, 0x80); // Delta-N = 0x8000
    chip.write_register(0x12, 0xFF); // Max volume
    chip.write_register(0x07, 0xA0); // START | MEM_DATA (one-shot playback)
    assert_ne!(chip.read_status() & STATUS_ADPCM_BUSY, 0);

    let mut peak = 0i32;
    let mut saw_eos = false;
    for _ in 0..128 {
        let s = chip.clock_sample();
        peak = peak.max(i32::from(s).abs());
        if (chip.read_status() & STATUS_EOS) != 0 {
            saw_eos = true;
        }
    }
    assert!(
        peak > 200,
        "ADPCM playback must produce audible output (peak={peak})"
    );
    assert!(
        saw_eos,
        "one-shot ADPCM playback must raise EOS at stop address"
    );
    assert_eq!(
        chip.read_status() & STATUS_ADPCM_BUSY,
        0,
        "one-shot ADPCM must clear BUSY after EOS"
    );

    // 4. Verify REPEAT mode keeps playing past EOS, and SP_OFF mutes audio output.
    chip.write_register(0x04, 0x80);
    chip.write_register(0x07, 0xB8); // START | MEM_DATA | REPEAT | SP_OFF
    for _ in 0..128 {
        assert_eq!(chip.clock_sample(), 0, "SP_OFF must mute ADPCM audio");
    }
    assert_ne!(
        chip.read_status() & STATUS_EOS,
        0,
        "REPEAT mode still flags EOS on loop"
    );
    assert_ne!(
        chip.read_status() & STATUS_ADPCM_BUSY,
        0,
        "REPEAT mode remains busy"
    );

    // 5. Verify ADPCM recording mode encodes ADC input into RAM.
    let mut rec_chip = Y8950::with_ram_size(4096);
    rec_chip.write_register(0x08, 0x04); // 64K mode (1 byte/unit)
    rec_chip.write_register(0x09, 0x00);
    rec_chip.write_register(0x0A, 0x00);
    rec_chip.write_register(0x0B, 0x0F); // 16 bytes (32 nibbles)
    rec_chip.write_register(0x0C, 0x00);
    rec_chip.write_register(0x10, 0x00);
    rec_chip.write_register(0x11, 0x80); // Delta-N = 0x8000
    rec_chip.write_register(0x07, 0xE0); // START | REC | MEM_DATA
    for i in 0..128 {
        rec_chip.set_adc_input(if (i / 8) % 2 == 0 { 12_000 } else { -12_000 });
        rec_chip.clock_sample();
    }
    assert_ne!(rec_chip.read_status() & STATUS_EOS, 0);
    let nonzero_bytes = rec_chip.adpcm_ram()[..16]
        .iter()
        .filter(|&&b| b != 0)
        .count();
    assert!(
        nonzero_bytes >= 12,
        "ADPCM recording must populate RAM bytes ({nonzero_bytes})"
    );
    assert_eq!(AdpcmEngine::new(4096).ram.len(), 4096);
}

#[test]
fn io_ports_hooks_and_cpu_driven_adpcm() {
    struct MockIo {
        kb_in: u8,
        kb_out: u8,
        io_in: u8,
        io_out: u8,
    }
    impl Y8950IoPorts for MockIo {
        fn read_keyboard(&mut self) -> u8 {
            self.kb_in
        }
        fn write_keyboard(&mut self, val: u8) {
            self.kb_out = val;
        }
        fn read_io_port(&mut self) -> u8 {
            self.io_in
        }
        fn write_io_port(&mut self, val: u8) {
            self.io_out = val;
        }
    }

    let mut io = MockIo {
        kb_in: 0x5A,
        kb_out: 0,
        io_in: 0x0C, // bits 3..2 high
        io_out: 0,
    };
    let mut chip = Y8950::new();
    chip.write_address(0x06);
    chip.write_data_with_io(0xA5, &mut io);
    assert_eq!(io.kb_out, 0xA5);

    chip.write_address(0x05);
    assert_eq!(chip.read_data_with_io(&mut io), 0x5A);

    // $18 direction = 0b0011 (bits 1..0 output, bits 3..2 input)
    chip.write_address(0x18);
    chip.write_data_with_io(0x03, &mut io);
    chip.write_address(0x19);
    chip.write_data_with_io(0x0F, &mut io);
    assert_eq!(io.io_out, 0x03);
    // Reading $19 combines output latch (0b0011) with external inputs (0b1100) -> 0x0F.
    assert_eq!(chip.read_data_with_io(&mut io), 0x0F);

    // CPU-driven ADPCM playback (START=1, REC=0, MEM_DATA=0)
    chip.write_register(0x10, 0x00);
    chip.write_register(0x11, 0x80);
    chip.write_register(0x12, 0xFF);
    chip.write_register(0x07, 0x80); // CPU-driven playback
    assert_ne!(chip.read_status() & STATUS_BRDY, 0);
    chip.write_register(0x04, 0x80);
    chip.write_register(0x0F, 0x77); // Feed positive ADPCM nibbles
    let mut peak = 0i32;
    for _ in 0..8 {
        peak = peak.max(i32::from(chip.clock_sample()).abs());
    }
    assert!(peak > 0, "CPU-driven ADPCM must emit audio");
    assert_ne!(
        chip.read_status() & STATUS_BRDY,
        0,
        "BRDY must re-assert after both nibbles are consumed"
    );
}

#[test]
fn deterministic_stepping_and_savestate_roundtrip() {
    let mut chip_a = Y8950::with_ram_size(8192);
    setup_ch0_patch(&mut chip_a, false, 3, true);
    chip_a.write_register(0xB0, 0x32);
    chip_a.adpcm_ram_mut()[0..16].copy_from_slice(&[0x75; 16]);
    chip_a.write_register(0x09, 0x00);
    chip_a.write_register(0x0B, 0x03);
    chip_a.write_register(0x10, 0x00);
    chip_a.write_register(0x11, 0x40);
    chip_a.write_register(0x12, 0xC0);
    chip_a.write_register(0x07, 0xB0); // Repeat playback
    chip_a.write_register(0x02, 0xF0);
    chip_a.write_register(0x04, 0x01);

    chip_a.step_cycles(CLOCKS_PER_SAMPLE * 200 + 37);

    // Verify exact Clone determinism
    let mut chip_b = chip_a.clone();
    assert_eq!(chip_a, chip_b);
    for _ in 0..500 {
        chip_a.step_cycles(113);
        chip_b.step_cycles(113);
        assert_eq!(
            chip_a.current_sample_stereo_i16(),
            chip_b.current_sample_stereo_i16()
        );
        assert_eq!(chip_a.read_status(), chip_b.read_status());
    }
    assert_eq!(chip_a, chip_b);
}

#[cfg(feature = "serde")]
#[test]
fn serde_savestate_roundtrip_bit_exact() {
    let mut chip = Y8950::with_ram_size(4096);
    setup_ch0_patch(&mut chip, false, 5, true);
    chip.write_register(0xB0, 0x32);
    chip.adpcm_ram_mut()[0..8].copy_from_slice(&[0x37, 0x5A, 0x77, 0x22, 0xF1, 0xE2, 0x13, 0x44]);
    chip.write_register(0x0B, 0x01);
    chip.write_register(0x11, 0x60);
    chip.write_register(0x12, 0xE0);
    chip.write_register(0x07, 0xB0);
    chip.step_cycles(CLOCKS_PER_SAMPLE * 150 + 19);

    let bin = postcard::to_allocvec(&chip).expect("postcard serialize");
    let mut restored: Y8950 = postcard::from_bytes(&bin).expect("postcard deserialize");
    assert_eq!(chip, restored);

    let json = serde_json::to_string(&chip).expect("json serialize");
    let from_json: Y8950 = serde_json::from_str(&json).expect("json deserialize");
    assert_eq!(chip, from_json);

    for _ in 0..400 {
        assert_eq!(chip.clock_sample_stereo(), restored.clock_sample_stereo());
    }
    assert_eq!(chip, restored);
}

#[test]
fn fm_percussive_vs_sustained_ksr_and_adpcm_level_deltan_roundtrip() {
    // 1. Percussive (EGT=0) decays to Off even while Key-On stays held, unlike sustained (EGT=1).
    let mut perc = Y8950::new();
    let mut sust = Y8950::new();
    setup_ch0_patch(&mut perc, false, 0, false);
    setup_ch0_patch(&mut sust, false, 0, true);
    perc.write_register(0xB0, 0x32);
    sust.write_register(0xB0, 0x32);
    for _ in 0..25_000 {
        perc.clock_sample();
        sust.clock_sample();
    }
    assert_eq!(perc.operator(3).eg_state, Y8950EgState::Off);
    assert_eq!(sust.operator(3).eg_state, Y8950EgState::Sustain);

    // 2. KSR speeds up envelope decay at high octaves compared to KSR=0.
    let mut ksr_off = Y8950::new();
    let mut ksr_on = Y8950::new();
    for (c, ksr_bit) in [(&mut ksr_off, 0x00u8), (&mut ksr_on, 0x10u8)] {
        c.write_register(0x23, 0x01 | ksr_bit);
        c.write_register(0x40, 0x3F);
        c.write_register(0x43, 0x00);
        c.write_register(0x63, 0xF5); // Instant attack, moderate DR=5
        c.write_register(0x83, 0xF5);
        c.write_register(0xA0, 0x00);
        c.write_register(0xB0, 0x3E); // Block 7, fnum=0x200, Key-On
    }
    for _ in 0..1000 {
        ksr_off.clock_sample();
        ksr_on.clock_sample();
    }
    assert!(
        ksr_on.operator(3).eg_level > ksr_off.operator(3).eg_level,
        "KSR=1 at high octave must decay faster ({} vs {})",
        ksr_on.operator(3).eg_level,
        ksr_off.operator(3).eg_level
    );

    // 3. Record synthetic wave into ADPCM RAM, then play back at two levels & two Delta-N rates.
    let mut chip = Y8950::with_ram_size(4096);
    chip.write_register(0x08, 0x04); // 64K mode (1 byte/unit)
    chip.write_register(0x09, 0x00);
    chip.write_register(0x0B, 0x3F); // 64 bytes = 128 nibbles
    chip.write_register(0x10, 0x00);
    chip.write_register(0x11, 0x80); // Delta-N = 0x8000 (half rate)
    chip.write_register(0x07, 0xE0); // Record to RAM
    for i in 0..300 {
        let wave = if (i / 16) % 2 == 0 { 16_000 } else { -16_000 };
        chip.set_adc_input(wave);
        chip.clock_sample();
    }

    // Play back at low level ($12=0x40) vs high level ($12=0xFF)
    let measure_playback = |base: &Y8950, level: u8, delta_n_hi: u8| -> (i32, usize) {
        let mut c = base.clone();
        c.write_register(0x07, 0x01); // Reset ADPCM state
        c.write_register(0x04, 0x80);
        c.write_register(0x10, 0x00);
        c.write_register(0x11, delta_n_hi);
        c.write_register(0x12, level);
        c.write_register(0x07, 0xA0); // One-shot playback
        let mut peak = 0i32;
        let mut eos_at = 0usize;
        for step in 1..=1000 {
            let s = c.clock_sample();
            peak = peak.max(i32::from(s).abs());
            if eos_at == 0 && (c.read_status() & STATUS_EOS) != 0 {
                eos_at = step;
                break;
            }
        }
        (peak, eos_at)
    };

    let (peak_quiet, eos_fast) = measure_playback(&chip, 0x40, 0x80);
    let (peak_loud, eos_slow) = measure_playback(&chip, 0xFF, 0x40);
    assert!(
        peak_loud > peak_quiet * 2,
        "higher ADPCM level must be louder ({peak_loud} vs {peak_quiet})"
    );
    assert!(
        eos_fast > 0 && eos_slow > eos_fast + 50,
        "halving Delta-N must double playback duration ({eos_fast} vs {eos_slow})"
    );
}

#[test]
fn adpcm_full_scale_interpolation_no_debug_overflow() {
    // 1. Direct worst-case full-scale swings (-32768 -> +32767 and +32767 -> -32768)
    //    across fractional phases up to 0xFFFF where |delta| * frac = 65535 * 65535 > i32::MAX.
    let mut engine = AdpcmEngine::new(1024);
    engine.busy = true;
    engine.ctrl1 = 0xA0; // START | MEM_DATA
    engine.level = 0xFF;
    engine.delta_n = 0;

    let swings: [(i32, i32); 2] = [(-32_768, 32_767), (32_767, -32_768)];
    let fracs: [u32; 7] = [0x0000, 0x0001, 0x7FFF, 0x8000, 0x8001, 0xFFFE, 0xFFFF];

    for (prev, curr) in swings {
        for frac in fracs {
            engine.prev_signal = prev;
            engine.signal = curr;
            engine.phase_accum = frac;

            let (sample, flags) = engine.clock_sample();
            assert_eq!(flags, 0);

            let expected_interp =
                i64::from(prev) + (((i64::from(curr) - i64::from(prev)) * i64::from(frac)) >> 16);
            let expected = ((expected_interp * 255) >> 9).clamp(-32_768, 32_767) as i16;
            assert_eq!(
                sample, expected,
                "interpolation mismatch for {prev} -> {curr} at frac={frac:#06X}"
            );
        }
    }

    // 2. Real register-driven Delta-T playback swinging between extreme positive/negative
    //    rails at max step (ADPCM_STEP_MAX = 24576 -> delta = +/-46080) with high fractional phase.
    let mut chip = Y8950::with_ram_size(4096);
    let ram = chip.adpcm_ram_mut();
    // Ramp step to max via positive rail nibbles (0x7), then alternate full negative (0xFF) /
    // full positive (0x77) pairs to hit both -32768 and +32767 rails at ADPCM_STEP_MAX.
    ram[0..8].fill(0x77);
    for (i, slot) in ram[8..64].iter_mut().enumerate() {
        *slot = if i % 2 == 0 { 0xFF } else { 0x77 };
    }
    chip.write_register(0x08, 0x04); // 64K mode (1 byte/unit)
    chip.write_register(0x09, 0x00);
    chip.write_register(0x0B, 0x3F); // 64 bytes
    chip.write_register(0x10, 0xFF);
    chip.write_register(0x11, 0xFF); // Delta-N = 0xFFFF (hits frac = 0xFFFE, 0xFFFD, ...)
    chip.write_register(0x12, 0xFF); // Max volume
    chip.write_register(0x07, 0xB0); // START | MEM_DATA | REPEAT

    let mut min_out = i16::MAX;
    let mut max_out = i16::MIN;
    let mut saw_large_swing = false;
    for _ in 0..512 {
        let s = chip.clock_sample();
        min_out = min_out.min(s);
        max_out = max_out.max(s);
        if (chip.adpcm().signal - chip.adpcm().prev_signal).abs() > 32_768
            && (chip.adpcm().phase_accum & 0xFFFF) > 0x8000
        {
            saw_large_swing = true;
        }
    }
    assert!(
        saw_large_swing,
        "playback test must exercise |delta| > 32768 with high frac (> 0x8000)"
    );
    assert!(
        max_out > 10_000 && min_out < -10_000,
        "expected strong bidirectional full-scale ADPCM output (min={min_out}, max={max_out})"
    );
}
