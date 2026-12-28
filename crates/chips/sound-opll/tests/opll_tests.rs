// SPDX-License-Identifier: MIT
//! Comprehensive unit tests for `wasmulator-sound-opll` (YM2413 OPLL & Konami VRC7).

use wasmulator_sound_opll::{EgState, Opll, OpllVariant, CLOCKS_PER_SAMPLE, EG_SILENCE};

#[test]
fn register_writes_and_vrc7_channel_limits() {
    let mut vrc7 = Opll::new(OpllVariant::Vrc7);
    assert_eq!(vrc7.active_channel_count(), 6);

    // Custom patch 0 registers ($00..=$07)
    let custom = [0x21, 0x21, 0x10, 0x05, 0xF2, 0xF2, 0x44, 0x44];
    for (i, &val) in custom.iter().enumerate() {
        vrc7.write_address(i as u8);
        vrc7.write_data(val);
    }
    assert_eq!(vrc7.custom_patch(), custom);

    // Channel 0 responds; channel 6..8 and rhythm mode are ignored on VRC7.
    vrc7.write_register(0x10, 0xAC);
    vrc7.write_register(0x20, 0x19); // Key-On, block 4, fnum bit 8 = 1 -> fnum = 0x1AC
    vrc7.write_register(0x30, 0x02); // Custom patch 0, volume 2
    assert_eq!(vrc7.channel(0).fnum, 0x1AC);
    assert_eq!(vrc7.channel(0).block, 4);
    assert!(vrc7.channel(0).key_on);
    assert_eq!(vrc7.channel(0).instrument, 0);
    assert_eq!(vrc7.channel(0).volume, 2);

    vrc7.write_register(0x0E, 0x3F);
    assert!(!vrc7.is_rhythm_mode());
    vrc7.write_register(0x16, 0xAA);
    vrc7.write_register(0x26, 0x18);
    assert!(!vrc7.channel(6).key_on);
    assert_eq!(vrc7.channel(6).fnum, 0);
}

#[test]
fn key_on_adsr_progression_and_nonzero_fm_output() {
    let mut opll = Opll::new(OpllVariant::Ym2413);
    // Custom patch 0: fast attack (AR=14), moderate decay (DR=10), SL=4 (atten=32), sustained, RR=10
    opll.write_register(0x00, 0x21); // Mod: sustained, MULT=1
    opll.write_register(0x01, 0x21); // Car: sustained, MULT=1
    opll.write_register(0x02, 0x18); // Mod: TL=24
    opll.write_register(0x03, 0x04); // FB=4
    opll.write_register(0x04, 0xEA); // Mod: AR=14, DR=10
    opll.write_register(0x05, 0xEA); // Car: AR=14, DR=10
    opll.write_register(0x06, 0x4A); // Mod: SL=4, RR=10
    opll.write_register(0x07, 0x4A); // Car: SL=4, RR=10

    opll.write_register(0x30, 0x00); // Patch 0, max volume (0 dB)
    opll.write_register(0x10, 0x20); // F-num = 0x120
    opll.write_register(0x20, 0x19); // Key-On, block 4, fnum bit 8 = 1

    assert_eq!(opll.channel(0).carrier.eg_state, EgState::Attack);

    let mut saw_decay = false;
    let mut saw_sustain = false;
    let mut peak_pos = 0i16;
    let mut peak_neg = 0i16;
    for _ in 0..8000 {
        let s = opll.clock_sample();
        peak_pos = peak_pos.max(s);
        peak_neg = peak_neg.min(s);
        match opll.channel(0).carrier.eg_state {
            EgState::Decay => saw_decay = true,
            EgState::Sustain => saw_sustain = true,
            _ => {}
        }
    }
    assert!(saw_decay, "envelope should transition through Decay");
    assert!(saw_sustain, "sustained patch should reach Sustain");
    assert!(
        peak_pos > 500,
        "expected positive FM output, got {peak_pos}"
    );
    assert!(
        peak_neg < -500,
        "expected negative FM output, got {peak_neg}"
    );

    // Key-Off -> Release -> Off (complete silence)
    opll.write_register(0x20, 0x09);
    assert_eq!(opll.channel(0).carrier.eg_state, EgState::Release);
    for _ in 0..10_000 {
        opll.clock_sample();
    }
    assert_eq!(opll.channel(0).carrier.eg_state, EgState::Off);
    assert_eq!(opll.channel(0).carrier.eg_level, EG_SILENCE);
    assert_eq!(opll.clock_sample(), 0);
}

#[test]
fn preset_patches_and_ym2413_rhythm_mode() {
    // Verify all 15 preset patches on both YM2413 and VRC7 produce non-zero audio.
    for variant in [OpllVariant::Ym2413, OpllVariant::Vrc7] {
        for inst in 1u8..=15 {
            let mut chip = Opll::new(variant);
            chip.write_register(0x30, inst << 4);
            chip.write_register(0x10, 0x40);
            chip.write_register(0x20, 0x18); // Key-On, block 4
            let mut max_abs = 0i32;
            for _ in 0..1024 {
                max_abs = max_abs.max(i32::from(chip.clock_sample()).abs());
            }
            assert!(
                max_abs > 50,
                "variant {variant:?} preset patch {inst} produced near-silent output ({max_abs})"
            );
        }
    }

    // Verify YM2413 6+5 rhythm mode produces output on BD, HH/SD, TOM/TC channels (6..=8).
    let mut ym = Opll::new(OpllVariant::Ym2413);
    ym.write_register(0x16, 0x20);
    ym.write_register(0x26, 0x05);
    ym.write_register(0x17, 0x50);
    ym.write_register(0x27, 0x05);
    ym.write_register(0x18, 0xC0);
    ym.write_register(0x28, 0x01);
    ym.write_register(0x36, 0x00);
    ym.write_register(0x37, 0x00);
    ym.write_register(0x38, 0x00);
    ym.write_register(0x0E, 0x3F); // Enable rhythm mode + trigger BD, SD, TOM, TC, HH
    assert!(ym.is_rhythm_mode());

    let mut ch_peaks = [0i32; 3];
    for _ in 0..2048 {
        ym.clock_sample();
        let outs = ym.channel_outputs();
        for i in 0..3 {
            ch_peaks[i] = ch_peaks[i].max(i32::from(outs[6 + i]).abs());
        }
    }
    assert!(ch_peaks[0] > 50, "BD rhythm channel silent");
    assert!(ch_peaks[1] > 50, "HH/SD rhythm channel silent");
    assert!(ch_peaks[2] > 50, "TOM/TC rhythm channel silent");
}

#[test]
fn deterministic_state_roundtrip_and_cycle_stepping() {
    let mut chip = Opll::new(OpllVariant::Vrc7);
    chip.write_register(0x30, 0x30); // Piano
    chip.write_register(0x10, 0x80);
    chip.write_register(0x20, 0x39); // Key-On + Sustain, block 4
    chip.write_register(0x31, 0x71); // Trumpet, vol 1
    chip.write_register(0x11, 0xC0);
    chip.write_register(0x21, 0x18); // Key-On, block 4

    chip.step_cycles(CLOCKS_PER_SAMPLE * 300 + 37);

    let snap = chip.to_bytes();
    let mut restored = Opll::from_bytes(&snap);
    assert_eq!(chip, restored);

    for _ in 0..500 {
        chip.step_cycles(113);
        restored.step_cycles(113);
        assert_eq!(chip.current_sample_i16(), restored.current_sample_i16());
        assert_eq!(chip, restored);
    }
}

#[test]
fn sustain_flag_rekey_dump_and_am_vibrato_lfo() {
    // 1. Verify SUS flag (register $20 bit 5) slows release compared to fast RR=15.
    let mut fast_rel = Opll::new(OpllVariant::Ym2413);
    let mut slow_rel = Opll::new(OpllVariant::Ym2413);
    for chip in [&mut fast_rel, &mut slow_rel] {
        chip.write_register(0x00, 0x21);
        chip.write_register(0x01, 0x21);
        chip.write_register(0x02, 0x3F); // Mute modulator for pure carrier envelope check
        chip.write_register(0x04, 0xF0);
        chip.write_register(0x05, 0xF0); // Instant attack, zero decay
        chip.write_register(0x06, 0x0F);
        chip.write_register(0x07, 0x0F); // Fast RR = 15
        chip.write_register(0x30, 0x00);
        chip.write_register(0x10, 0x80);
    }
    fast_rel.write_register(0x20, 0x18); // Key-On, SUS=0
    slow_rel.write_register(0x20, 0x38); // Key-On, SUS=1
    for _ in 0..32 {
        fast_rel.clock_sample();
        slow_rel.clock_sample();
    }
    // Key-Off both
    fast_rel.write_register(0x20, 0x08);
    slow_rel.write_register(0x20, 0x28);
    for _ in 0..256 {
        fast_rel.clock_sample();
        slow_rel.clock_sample();
    }
    assert_eq!(fast_rel.channel(0).carrier.eg_state, EgState::Off);
    assert_eq!(slow_rel.channel(0).carrier.eg_state, EgState::Release);
    assert!(slow_rel.channel(0).carrier.eg_level < EG_SILENCE);

    // 2. Re-key-on while still releasing enters Dump -> Attack cleanly.
    slow_rel.write_register(0x20, 0x38);
    assert_eq!(slow_rel.channel(0).carrier.eg_state, EgState::Dump);
    let mut saw_attack_or_decay = false;
    for _ in 0..1024 {
        slow_rel.clock_sample();
        if matches!(
            slow_rel.channel(0).carrier.eg_state,
            EgState::Attack | EgState::Decay | EgState::Sustain
        ) {
            saw_attack_or_decay = true;
            break;
        }
    }
    assert!(saw_attack_or_decay);

    // 3. AM + VIB LFO modulates carrier phase/amplitude vs disabled LFO.
    let mut with_lfo = Opll::new(OpllVariant::Ym2413);
    let mut without_lfo = Opll::new(OpllVariant::Ym2413);
    with_lfo.write_register(0x01, 0xE1); // AM=1, VIB=1, sustained, MULT=1
    without_lfo.write_register(0x01, 0x21); // AM=0, VIB=0, sustained, MULT=1
    for chip in [&mut with_lfo, &mut without_lfo] {
        chip.write_register(0x02, 0x3F);
        chip.write_register(0x05, 0xF0);
        chip.write_register(0x07, 0x07);
        chip.write_register(0x30, 0x00);
        chip.write_register(0x10, 0xC0);
        chip.write_register(0x20, 0x19);
    }
    let mut diffs = 0usize;
    for _ in 0..4000 {
        if with_lfo.clock_sample() != without_lfo.clock_sample() {
            diffs += 1;
        }
    }
    assert!(diffs > 500, "AM/VIB LFO should visibly modulate output");
}
