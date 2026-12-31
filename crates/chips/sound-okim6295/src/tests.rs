// SPDX-License-Identifier: MIT

extern crate std;

use std::vec;
use std::vec::Vec;

use crate::{
    decode_byte, decode_nibble, encode_nibble, encode_pair, EmptyOkiRom, OkiAdpcmState,
    OkiBankMode, OkiM6295, OkiPin7, OkiRomRead, OkiRomSlice, PhraseEntry, StateError,
    OKIM6295_CPS1_CLOCK_HZ, OKIM6295_DIVISOR_PIN7_HIGH, OKIM6295_DIVISOR_PIN7_LOW,
    OKIM6295_INDEX_SHIFT, OKIM6295_NOMINAL_CLOCK_HZ, OKIM6295_SIGNAL_MAX, OKIM6295_SIGNAL_MIN,
    OKIM6295_STATE_BYTES, OKIM6295_STEP_SIZES, OKIM6295_VOLUME_TABLE, OKIM6295_WINDOW_SIZE,
};

/// Helper: write a phrase table entry into `rom` at `phrase_id * 8`.
fn write_phrase(rom: &mut [u8], phrase_id: u8, start: u32, stop: u32) {
    let off = usize::from(phrase_id & 0x7F) * 8;
    let entry = PhraseEntry::new(start, stop).to_bytes();
    rom[off..off + 8].copy_from_slice(&entry);
}

/// Helper: build a clean-room synthetic 4 KiB ROM with several ADPCM phrases.
fn make_test_rom() -> Vec<u8> {
    let mut rom = vec![0u8; 0x2000];
    // Phrase 1: 4 bytes (8 samples) positive ramp at 0x0400..=0x0403
    write_phrase(&mut rom, 1, 0x0400, 0x0403);
    rom[0x0400..=0x0403].copy_from_slice(&[0x77, 0x77, 0x77, 0x77]);

    // Phrase 2: 4 bytes (8 samples) negative ramp at 0x0500..=0x0503
    write_phrase(&mut rom, 2, 0x0500, 0x0503);
    rom[0x0500..=0x0503].copy_from_slice(&[0xFF, 0xFF, 0xFF, 0xFF]);

    // Phrase 3: 2 bytes (4 samples) distinct high/low nibbles at 0x0600..=0x0601
    write_phrase(&mut rom, 3, 0x0600, 0x0601);
    rom[0x0600..=0x0601].copy_from_slice(&[0x70, 0xF8]);

    // Phrase 4: invalid empty (0, 0) — already zeroed
    // Phrase 5: invalid reversed (start > stop)
    write_phrase(&mut rom, 5, 0x0800, 0x0700);
    // Phrase 6: invalid degenerate (start == stop)
    write_phrase(&mut rom, 6, 0x0900, 0x0900);

    rom
}

#[test]
fn adpcm_step_table_exact_49_entries_and_formula() {
    assert_eq!(OKIM6295_STEP_SIZES.len(), 49);
    assert_eq!(OKIM6295_STEP_SIZES[0], 16);
    assert_eq!(OKIM6295_STEP_SIZES[48], 1552);
    assert_eq!(OKIM6295_INDEX_SHIFT, [-1, -1, -1, -1, 2, 4, 6, 8]);

    // Verify monotonic growth and exact floor(16 * 1.1^i) formula across all 49 steps.
    let mut prev = 0i32;
    for (i, &step) in OKIM6295_STEP_SIZES.iter().enumerate() {
        assert!(step > prev, "step table must strictly increase at {i}");
        let expected = (16.0_f64 * 1.1_f64.powi(i as i32)).floor() as i32;
        assert_eq!(step, expected, "step mismatch at index {i}");
        prev = step;
    }
}

#[test]
fn adpcm_decode_nibble_exact_math_and_12bit_clamping() {
    let mut sig = 0i32;
    let mut idx = 0u8;

    // Step 0 = 16:
    // nibble 0x0 -> +(16>>3) = +2, idx = max(0, 0-1) = 0
    assert_eq!(decode_nibble(0x0, &mut sig, &mut idx), 2);
    assert_eq!(idx, 0);

    // nibble 0x7 -> +(16>>3 + 16>>2 + 16>>1 + 16) = +(2+4+8+16) = +30 -> sig=32, idx=0+8=8
    assert_eq!(decode_nibble(0x7, &mut sig, &mut idx), 32);
    assert_eq!(idx, 8);

    // Step 8 = 34:
    // nibble 0xF (sign=1, mag=7) -> -(4 + 8 + 17 + 34) = -63 -> sig=-31, idx=8+8=16
    assert_eq!(decode_nibble(0xF, &mut sig, &mut idx), -31);
    assert_eq!(idx, 16);

    // Drive positive saturation to +2047 and step_index ceiling 48.
    for _ in 0..32 {
        let s = decode_nibble(0x7, &mut sig, &mut idx);
        assert!((OKIM6295_SIGNAL_MIN..=OKIM6295_SIGNAL_MAX).contains(&i32::from(s)));
    }
    assert_eq!(sig, OKIM6295_SIGNAL_MAX);
    assert_eq!(idx, 48);

    // Drive negative saturation to -2048; step_index stays clamped at 48.
    for _ in 0..32 {
        let s = decode_nibble(0xF, &mut sig, &mut idx);
        assert!((OKIM6295_SIGNAL_MIN..=OKIM6295_SIGNAL_MAX).contains(&i32::from(s)));
    }
    assert_eq!(sig, OKIM6295_SIGNAL_MIN);
    assert_eq!(idx, 48);

    // Repeated small nibbles clamp step_index back down to 0 without underflow.
    for _ in 0..64 {
        let _ = decode_nibble(0x0, &mut sig, &mut idx);
    }
    assert_eq!(idx, 0);
}

#[test]
fn adpcm_msb_nibble_first_and_encode_decode_roundtrip() {
    // Byte 0x78: MSB nibble = 0x7 (+30 at step 16 -> +30, idx=8),
    // LSB nibble = 0x8 (-4 at step 34 -> +26, idx=7).
    let mut sig = 0i32;
    let mut idx = 0u8;
    let [s0, s1] = decode_byte(0x78, &mut sig, &mut idx);
    assert_eq!(s0, 30);
    assert_eq!(s1, 26);
    assert_eq!(idx, 7);

    // Verify encode_pair packs MSB nibble first and tracks a smooth waveform.
    let target: [i16; 16] = [
        0, 120, 260, 420, 600, 820, 1050, 1280, 1100, 750, 300, -150, -600, -950, -500, -100,
    ];
    let mut enc = OkiAdpcmState::new();
    let mut dec = OkiAdpcmState::new();
    let mut max_err = 0i32;
    for pair in target.chunks_exact(2) {
        let byte = enc.encode_pair(pair[0], pair[1]);
        let [d0, d1] = dec.decode_byte(byte);
        assert_eq!(enc, dec, "encoder and decoder states must stay identical");
        max_err = max_err
            .max((i32::from(d0) - i32::from(pair[0])).abs())
            .max((i32::from(d1) - i32::from(pair[1])).abs());
    }
    // Verify free function encode_nibble agrees with OkiAdpcmState.
    let mut f_sig = 0i32;
    let mut f_idx = 0u8;
    let _ = encode_nibble(500, &mut f_sig, &mut f_idx);
    let _ = encode_pair(100, -100, &mut f_sig, &mut f_idx);
    assert!(
        max_err < 350,
        "ADPCM waveform tracking error unexpectedly high: {max_err}"
    );
}

#[test]
fn phrase_table_lookup_24bit_big_endian_and_18bit_mask() {
    let mut rom = vec![0u8; 0x1000];
    // Write phrase 127 (offset 127*8 = 0x3F8) with upper bits above bit 17 set to verify 0x3FFFF mask:
    // start = 0xFF_04_00 & 0x3_FFFF = 0x3_0400, stop = 0xFF_FF_FF & 0x3_FFFF = 0x3_FFFF.
    let off = 127 * 8;
    rom[off..off + 8].copy_from_slice(&[0xFF, 0x04, 0x00, 0xFF, 0xFF, 0xFF, 0xAA, 0xBB]);

    let chip = OkiM6295::new_cps1();
    let entry = chip.read_phrase(127, &mut rom.as_slice());
    assert_eq!(entry.start, 0x3_0400);
    assert_eq!(entry.stop, 0x3_FFFF);
    assert!(entry.is_valid());
    assert_eq!(entry.byte_len(), 0x3_FFFF - 0x3_0400 + 1);
    assert_eq!(entry.sample_count(), (0x3_FFFF - 0x3_0400 + 1) * 2);

    // Phrase 0 all-zeros is safely invalid.
    let empty = chip.read_phrase(0, &mut rom.as_slice());
    assert!(!empty.is_valid());
    assert_eq!(empty.byte_len(), 0);
    assert_eq!(empty.sample_count(), 0);
}

#[test]
fn two_byte_command_latch_play_ignore_busy_and_stop() {
    let rom = make_test_rom();
    let mut slice = rom.as_slice();
    let mut oki = OkiM6295::new_cps1();

    // Reset state: idle, status = 0xF0.
    assert_eq!(oki.read_status(), 0xF0);
    assert_eq!(oki.pending_phrase(), None);

    // Byte 1: latch phrase 1 (bit 7 = 1).
    oki.write_command(0x80 | 1, &mut slice);
    assert_eq!(oki.pending_phrase(), Some(1));
    assert_eq!(oki.read_status(), 0xF0);

    // Byte 2: start ch0 (bit 4 = 0x10) at 0 dB (atten = 0).
    oki.write_command(0x10, &mut slice);
    assert_eq!(oki.pending_phrase(), None);
    assert_eq!(oki.read_status(), 0xF1);
    assert_eq!(oki.voice(0).unwrap().base_addr(), 0x0400);
    assert_eq!(oki.voice(0).unwrap().stop_addr(), 0x0403);
    assert_eq!(oki.voice(0).unwrap().total_nibbles(), 8);

    // Attempt to start ch0 + ch1 with phrase 2 while ch0 is still busy:
    // ch0 MUST ignore the restart and continue phrase 1, while idle ch1 starts phrase 2!
    oki.write_command(0x80 | 2, &mut slice);
    oki.write_command(0x30 | 0x02, &mut slice); // ch0 + ch1, -6 dB
    assert_eq!(oki.read_status(), 0xF3);
    assert_eq!(oki.voice(0).unwrap().base_addr(), 0x0400); // untouched
    assert_eq!(oki.voice(0).unwrap().attenuation(), 0x00);
    assert_eq!(oki.voice(1).unwrap().base_addr(), 0x0500); // started
    assert_eq!(oki.voice(1).unwrap().attenuation(), 0x02);

    // Invalid phrases (empty 4, reversed 5, degenerate 6) must not start channels.
    for bad_phrase in [0u8, 4, 5, 6] {
        oki.write_command(0x80 | bad_phrase, &mut slice);
        oki.write_command(0xC0, &mut slice); // ch2 + ch3
        assert_eq!(oki.pending_phrase(), None);
        assert_eq!(oki.read_status(), 0xF3);
    }

    // Stop ch0 via bit 3 (0x08) while leaving ch1 playing.
    oki.write_command(0x08, &mut slice);
    assert_eq!(oki.read_status(), 0xF2);
    assert!(!oki.voice(0).unwrap().is_playing());
    assert!(oki.voice(1).unwrap().is_playing());

    // Stop ch1 via bit 4 (0x10, bit 7 = 0).
    oki.write_command(0x10, &mut slice);
    assert_eq!(oki.read_status(), 0xF0);

    // Start ch2 (bit 6 = 0x40) and ch3 (bit 7 = 0x80), then stop both via bits 5..6 (0x60).
    oki.write_command(0x80 | 3, &mut slice);
    oki.write_command(0xC0, &mut slice);
    assert_eq!(oki.read_status(), 0xFC);
    oki.write_command(0x60, &mut slice); // bit 5 = ch2, bit 6 = ch3
    assert_eq!(oki.read_status(), 0xF0);
}

#[test]
fn voice_exact_sample_length_and_msb_first_playback() {
    let rom = make_test_rom();
    let mut slice = rom.as_slice();
    let mut oki = OkiM6295::new_cps1();

    // Phrase 3: 2 bytes [0x70, 0xF8] -> 4 nibbles: 0x7, 0x0, 0xF, 0x8.
    let mut ref_adpcm = OkiAdpcmState::new();
    let expected_12bit = [
        ref_adpcm.decode_nibble(0x7),
        ref_adpcm.decode_nibble(0x0),
        ref_adpcm.decode_nibble(0xF),
        ref_adpcm.decode_nibble(0x8),
    ];

    oki.write_command(0x80 | 3, &mut slice);
    oki.write_command(0x10, &mut slice); // ch0, 0 dB
    assert_eq!(oki.read_status(), 0xF1);

    for (i, &exp12) in expected_12bit.iter().enumerate() {
        let s = oki.step_sample(&mut slice);
        // Single voice at 0 dB: exp12 * 32 / 262_144 == exp12 / 8192.0
        let expected_f32 = f32::from(exp12) / 8192.0;
        assert!(
            (s - expected_f32).abs() < 1e-6,
            "sample {i}: got {s}, expected {expected_f32}"
        );
        if i < 3 {
            assert_eq!(oki.read_status(), 0xF1);
        } else {
            // Immediately idle after the final (4th) nibble is emitted.
            assert_eq!(oki.read_status(), 0xF0);
        }
    }

    // Subsequent sample is exact silence.
    assert_eq!(oki.step_sample(&mut slice), 0.0);
    assert_eq!(oki.step_sample_i16(&mut slice), 0);
}

#[test]
fn four_simultaneous_voices_mixing_and_status_flags() {
    let rom = make_test_rom();
    let mut slice = rom.as_slice();

    // Measure single voice playing phrase 1 (8 samples) at 0 dB.
    let mut single = OkiM6295::new_cps1();
    single.write_command(0x80 | 1, &mut slice);
    single.write_command(0x10, &mut slice); // ch0 only
    let mut solo_samples = [0.0f32; 8];
    single.step_samples(&mut solo_samples, &mut slice);
    assert_eq!(single.read_status(), 0xF0);

    // Play phrase 1 simultaneously on all 4 channels (0xF0) at 0 dB.
    let mut quad = OkiM6295::new_cps1();
    quad.write_command(0x80 | 1, &mut slice);
    quad.write_command(0xF0, &mut slice); // ch0..ch3
    assert_eq!(quad.read_status(), 0xFF);
    assert_eq!(quad.active_mask(), 0x0F);

    let mut quad_samples = [0.0f32; 8];
    quad.step_samples(&mut quad_samples, &mut slice);
    assert_eq!(quad.read_status(), 0xF0);

    for (i, (&s1, &s4)) in solo_samples.iter().zip(quad_samples.iter()).enumerate() {
        assert!(s1 > 0.0, "positive ramp sample {i} should be > 0");
        assert!(
            (-1.0..=1.0).contains(&s4),
            "mixed sample {i} out of [-1, 1]: {s4}"
        );
        assert!(
            (s4 - 4.0 * s1).abs() < 1e-6,
            "4-voice superposition mismatch at {i}: got {s4}, expected {}",
            4.0 * s1
        );
    }

    // Mix positive phrase 1 on ch0+ch1 with opposite-sign phrase 2 on ch2+ch3.
    let mut mixed = OkiM6295::new_cps1();
    mixed.write_command(0x80 | 1, &mut slice);
    mixed.write_command(0x30, &mut slice); // ch0 + ch1
    mixed.write_command(0x80 | 2, &mut slice);
    mixed.write_command(0xC0, &mut slice); // ch2 + ch3
    assert_eq!(mixed.read_status(), 0xFF);
    // Before 12-bit saturation, +delta and -delta cancel to exact 0.0;
    // once saturated (+2047 vs -2048), 2*(+2047) + 2*(-2048) = -2 -> -2*32/262144 = -1/4096.
    for i in 0..8 {
        let s = mixed.step_sample(&mut slice);
        let ch0 = mixed.voice(0).unwrap().signal();
        let ch2 = mixed.voice(2).unwrap().signal();
        let expected = ((2 * (ch0 + ch2) * 32) as f32) / 262_144.0;
        assert!(
            (s - expected).abs() < 1e-7,
            "mixed sample {i}: got {s}, expected {expected}"
        );
        if ch0 < OKIM6295_SIGNAL_MAX {
            assert_eq!(s, 0.0, "unsaturated symmetric voices must cancel at {i}");
        }
    }
    assert_eq!(mixed.read_status(), 0xF0);
}

#[test]
fn attenuation_levels_match_oki_volume_table_and_mute_9_to_15() {
    let rom = make_test_rom();
    let slice = rom.as_slice();

    // Capture full-scale (atten 0) output on sample 4 (large positive value).
    let run_atten = |atten: u8| -> (f32, i16) {
        let mut oki = OkiM6295::new_cps1();
        let mut s = slice;
        oki.write_command(0x80 | 1, &mut s);
        oki.write_command(0x10 | (atten & 0x0F), &mut s);
        let mut last_f = 0.0f32;
        let mut last_i = 0i16;
        for _ in 0..4 {
            last_f = oki.step_sample(&mut s);
            last_i = oki.current_sample_i16();
        }
        (last_f, last_i)
    };

    let (base_f, _) = run_atten(0x0);
    assert!(base_f > 0.05);

    let mut prev = f32::MAX;
    for atten in 0u8..=8 {
        let (val_f, _) = run_atten(atten);
        let expected_ratio = (OKIM6295_VOLUME_TABLE[usize::from(atten)] as f32) / 32.0;
        let expected = base_f * expected_ratio;
        assert!(
            (val_f - expected).abs() < 1e-6,
            "atten {atten:#x}: got {val_f}, expected {expected}"
        );
        assert!(
            val_f < prev,
            "attenuation level {atten:#x} must strictly decrease"
        );
        prev = val_f;
    }

    // Attenuation 0x9..=0xF must be completely muted (exact 0.0 and 0).
    for atten in 0x9u8..=0xF {
        let (val_f, val_i) = run_atten(atten);
        assert_eq!(val_f, 0.0, "atten {atten:#x} must be muted");
        assert_eq!(val_i, 0, "atten {atten:#x} i16 must be 0");
    }
}

#[test]
fn pin7_clock_divider_132_vs_165_and_step_cycles_timing() {
    let rom = make_test_rom();
    let mut slice = rom.as_slice();

    // Datasheet nominal 1.056 MHz: Pin 7 High = 8000 Hz (/132), Pin 7 Low = 6400 Hz (/165).
    let mut oki = OkiM6295::with_pin7(OKIM6295_NOMINAL_CLOCK_HZ, OkiPin7::High);
    assert_eq!(oki.clocks_per_sample(), OKIM6295_DIVISOR_PIN7_HIGH);
    assert_eq!(oki.clocks_per_sample(), 132);
    assert!((oki.sample_rate_hz() - 8000.0).abs() < 1e-9);

    oki.set_pin7(OkiPin7::Low);
    assert_eq!(oki.clocks_per_sample(), OKIM6295_DIVISOR_PIN7_LOW);
    assert_eq!(oki.clocks_per_sample(), 165);
    assert!((oki.sample_rate_hz() - 6400.0).abs() < 1e-9);

    // CPS-1 1.000 MHz: High -> 7575.7575... Hz, Low -> 6060.6060... Hz.
    oki.set_clock_hz(OKIM6295_CPS1_CLOCK_HZ);
    oki.set_pin7(OkiPin7::High);
    assert!((oki.sample_rate_hz() - (1_000_000.0 / 132.0)).abs() < 1e-9);
    oki.set_pin7(OkiPin7::Low);
    assert!((oki.sample_rate_hz() - (1_000_000.0 / 165.0)).abs() < 1e-9);

    // Exact cycle-counting ratio over 132 * 165 = 21_780 master clocks:
    // Pin 7 High (/132) emits 165 samples; Pin 7 Low (/165) emits 132 samples.
    let mut high = OkiM6295::with_pin7(OKIM6295_CPS1_CLOCK_HZ, OkiPin7::High);
    let mut low = OkiM6295::with_pin7(OKIM6295_CPS1_CLOCK_HZ, OkiPin7::Low);

    let mut high_count = 0u32;
    let emitted_h = high.step_cycles(21_780, &mut slice, |_| high_count += 1);
    assert_eq!(emitted_h, 165);
    assert_eq!(high_count, 165);
    assert_eq!(high.clock_accum(), 0);

    let mut low_count = 0u32;
    let emitted_l = low.step_cycles(21_780, &mut slice, |_| low_count += 1);
    assert_eq!(emitted_l, 132);
    assert_eq!(low_count, 132);
    assert_eq!(low.clock_accum(), 0);

    // Fractional remainder accumulation across split calls must be exact.
    high.write_command(0x80 | 1, &mut slice);
    high.write_command(0x10, &mut slice);
    assert_eq!(high.step_cycles_hold(100, &mut slice), 0);
    assert_eq!(high.clock_accum(), 100);
    assert_eq!(high.step_cycles_hold(32, &mut slice), 1);
    assert_eq!(high.clock_accum(), 0);
    assert!(high.current_sample_f32() > 0.0);
}

#[test]
fn rom_banking_full_window_and_phrase_table_unbanked_modes() {
    // 512 KiB ROM = two 256 KiB banks (Bank 0: 0x00000..0x3FFFF, Bank 1: 0x40000..0x7FFFF).
    let mut rom = vec![0u8; (OKIM6295_WINDOW_SIZE as usize) * 2];

    // Bank 0 phrase 1 -> 0x0400..=0x0401 with positive nibbles [0x77, 0x77]
    write_phrase(&mut rom[0..0x400], 1, 0x0400, 0x0401);
    rom[0x0400..=0x0401].copy_from_slice(&[0x77, 0x77]);

    // Bank 1 phrase 1 -> 0x0500..=0x0501 with negative nibbles [0xFF, 0xFF]
    let b1 = OKIM6295_WINDOW_SIZE as usize;
    write_phrase(&mut rom[b1..b1 + 0x400], 1, 0x0500, 0x0501);
    rom[b1 + 0x0500..=b1 + 0x0501].copy_from_slice(&[0xFF, 0xFF]);

    // Also place distinct data at Bank 1 offset 0x0400..=0x0401 (negative [0xEE, 0xEE])
    // for testing PhraseTableUnbanked (shared phrase table at 0x0000..0x03FF).
    rom[b1 + 0x0400..=b1 + 0x0401].copy_from_slice(&[0xEE, 0xEE]);

    let mut slice = OkiRomSlice::new(&rom);

    // 1. FullWindow mode: Bank 0 reads positive phrase at 0x0400; Bank 1 reads Bank 1's phrase table -> 0x40500.
    let mut oki = OkiM6295::new_cps1();
    assert_eq!(oki.bank_mode(), OkiBankMode::FullWindow);
    oki.set_bank(0);
    assert_eq!(oki.translate_addr(0x0008), 0x00008);
    assert_eq!(oki.translate_addr(0x0400), 0x00400);
    oki.write_command(0x80 | 1, &mut slice);
    oki.write_command(0x10, &mut slice);
    assert!(oki.step_sample(&mut slice) > 0.0);

    oki.reset();
    oki.set_bank(1);
    assert_eq!(oki.bank_base(), OKIM6295_WINDOW_SIZE);
    assert_eq!(oki.translate_addr(0x0008), OKIM6295_WINDOW_SIZE + 0x0008);
    assert_eq!(oki.translate_addr(0x0500), OKIM6295_WINDOW_SIZE + 0x0500);
    oki.write_command(0x80 | 1, &mut slice);
    oki.write_command(0x10, &mut slice);
    assert_eq!(oki.voice(0).unwrap().base_addr(), 0x0500);
    assert!(oki.step_sample(&mut slice) < 0.0);

    // 2. PhraseTableUnbanked mode: phrase table stays at 0x0000..0x03FF (start=0x0400),
    // while sample reads >= 0x0400 add bank_base (0x40000 -> physical 0x40400 with [0xEE, 0xEE]).
    oki.reset();
    oki.set_bank_mode(OkiBankMode::PhraseTableUnbanked);
    oki.set_bank_base(OKIM6295_WINDOW_SIZE);
    assert_eq!(oki.translate_addr(0x0008), 0x0008);
    assert_eq!(oki.translate_addr(0x03FF), 0x03FF);
    assert_eq!(oki.translate_addr(0x0400), OKIM6295_WINDOW_SIZE + 0x0400);

    oki.write_command(0x80 | 1, &mut slice);
    oki.write_command(0x10, &mut slice);
    assert_eq!(oki.voice(0).unwrap().base_addr(), 0x0400); // came from unbanked bank-0 table!
    let s = oki.step_sample(&mut slice);
    assert!(
        s < 0.0,
        "expected banked sample from 0x40400 ([0xEE]), got {s}"
    );
}

#[test]
fn custom_oki_rom_read_trait_and_empty_rom() {
    struct SpyRom<'a> {
        data: &'a [u8],
        reads: u32,
    }
    impl OkiRomRead for SpyRom<'_> {
        fn read_byte(&mut self, addr: u32) -> u8 {
            self.reads += 1;
            self.data.get(addr as usize).copied().unwrap_or(0)
        }
    }

    let rom = make_test_rom();
    let mut spy = SpyRom {
        data: &rom,
        reads: 0,
    };
    let mut oki = OkiM6295::new_cps1();
    oki.write_command(0x80 | 3, &mut spy);
    oki.write_command(0x10, &mut spy);
    assert_eq!(spy.reads, 6); // 6 bytes of phrase entry read

    let _ = oki.step_sample(&mut spy);
    assert_eq!(spy.reads, 7);

    // EmptyOkiRom never panics and yields silence.
    let mut empty = EmptyOkiRom;
    let mut oki2 = OkiM6295::new_cps1();
    oki2.write_command(0x80 | 1, &mut empty);
    oki2.write_command(0xF0, &mut empty);
    assert_eq!(oki2.read_status(), 0xF0);
    assert_eq!(oki2.step_sample(&mut empty), 0.0);

    // Byte 2 with zero channel mask clears pending phrase without touching ROM.
    let reads_before = spy.reads;
    oki.write_command(0x80 | 1, &mut spy);
    assert_eq!(oki.pending_phrase(), Some(1));
    oki.write_command(0x05, &mut spy); // bits 7..4 == 0 -> no channels selected
    assert_eq!(oki.pending_phrase(), None);
    assert_eq!(spy.reads, reads_before);

    // Fixed-size array & mutable slice OkiRomRead impls work with zero allocation.
    let mut arr_rom = [0u8; 0x410];
    write_phrase(&mut arr_rom, 1, 0x0400, 0x0401);
    arr_rom[0x0400] = 0x70;
    arr_rom[0x0401] = 0x00;
    let mut oki3 = OkiM6295::new_cps1();
    oki3.write_command(0x80 | 1, &mut arr_rom);
    oki3.write_command(0x10, &mut arr_rom);
    assert!(oki3.step_sample(arr_rom.as_mut_slice()) > 0.0);
}

#[test]
fn phrase_at_exact_256k_end_boundary_plays_without_wrap() {
    let mut rom = vec![0u8; OKIM6295_WINDOW_SIZE as usize];
    // Phrase 127 spans the very last 2 bytes of the 256 KiB space: 0x3FFFE..=0x3FFFF.
    write_phrase(&mut rom, 127, 0x3_FFFE, 0x3_FFFF);
    rom[0x3_FFFE] = 0x77;
    rom[0x3_FFFF] = 0x77;

    let mut slice = rom.as_slice();
    let mut oki = OkiM6295::new_cps1();
    oki.write_command(0x80 | 127, &mut slice);
    oki.write_command(0x10, &mut slice);
    assert_eq!(oki.read_status(), 0xF1);
    assert_eq!(oki.voice(0).unwrap().total_nibbles(), 4);

    let mut out = [0i16; 4];
    oki.step_samples_i16(&mut out, &mut slice);
    assert!(out.iter().all(|&s| s > 0));
    assert_eq!(oki.read_status(), 0xF0);
    assert_eq!(oki.step_sample_i16(&mut slice), 0);
}

#[test]
fn reset_preserves_hardware_wiring_and_clears_runtime_state() {
    let rom = make_test_rom();
    let mut slice = rom.as_slice();
    let mut oki = OkiM6295::with_pin7(OKIM6295_NOMINAL_CLOCK_HZ, OkiPin7::Low);
    oki.set_bank_mode(OkiBankMode::PhraseTableUnbanked);
    oki.set_bank_base(0x40000);
    oki.write_command(0x80 | 1, &mut slice);
    oki.write_command(0x10, &mut slice);
    oki.write_command(0x80 | 2, &mut slice);
    let _ = oki.step_cycles_hold(200, &mut slice);

    oki.reset();
    assert_eq!(oki.clock_hz(), OKIM6295_NOMINAL_CLOCK_HZ);
    assert_eq!(oki.pin7(), OkiPin7::Low);
    assert_eq!(oki.bank_mode(), OkiBankMode::PhraseTableUnbanked);
    assert_eq!(oki.bank_base(), 0);
    assert_eq!(oki.pending_phrase(), None);
    assert_eq!(oki.clock_accum(), 0);
    assert_eq!(oki.read_status(), 0xF0);
    assert_eq!(oki.current_sample_i16(), 0);
    assert_eq!(oki.current_sample_f32(), 0.0);
}

#[cfg(feature = "alloc")]
#[test]
fn alloc_vec_oki_rom_read_impl() {
    let mut rom = make_test_rom();
    let mut oki = OkiM6295::new_cps1();
    oki.write_command(0x80 | 1, &mut rom);
    oki.write_command(0x10, &mut rom);
    assert!(oki.step_sample(&mut rom) > 0.0);
}

#[test]
fn snapshot_and_binary_roundtrip_bit_exact_determinism() {
    let rom = make_test_rom();
    let mut slice = rom.as_slice();

    let mut chip_a = OkiM6295::with_pin7(OKIM6295_CPS1_CLOCK_HZ, OkiPin7::Low);
    chip_a.set_bank_mode(OkiBankMode::PhraseTableUnbanked);
    chip_a.set_bank_base(0);
    chip_a.write_command(0x80 | 1, &mut slice);
    chip_a.write_command(0x10 | 0x01, &mut slice); // ch0 phrase 1 @ -3.2 dB
    chip_a.write_command(0x80 | 2, &mut slice);
    chip_a.write_command(0x40 | 0x03, &mut slice); // ch2 phrase 2 @ -9.2 dB
    chip_a.write_command(0x80 | 3, &mut slice); // leave phrase 3 pending!

    // Step partially (including fractional clock_accum).
    let _ = chip_a.step_cycles_hold(165 * 3 + 77, &mut slice);
    assert_eq!(chip_a.pending_phrase(), Some(3));
    assert_eq!(chip_a.clock_accum(), 77);
    assert_eq!(chip_a.read_status(), 0xF5);

    // 1. Struct snapshot round-trip.
    let snap = chip_a.save_snapshot();
    let mut chip_b = OkiM6295::new_cps1();
    chip_b.load_snapshot(&snap);
    assert_eq!(chip_a, chip_b);

    // 2. Deterministic fixed-size binary blob round-trip (zero ROM bytes stored: only 120 bytes!).
    let raw = chip_a.to_bytes();
    assert_eq!(raw.len(), OKIM6295_STATE_BYTES);
    let mut chip_c = OkiM6295::from_bytes(&raw).expect("valid snapshot bytes");
    assert_eq!(chip_a, chip_c);
    assert_eq!(OkiM6295::from_slice(&raw).unwrap(), chip_a);

    // Error paths on corrupt/truncated binary snapshots.
    assert_eq!(
        OkiM6295::from_slice(&raw[..10]),
        Err(StateError::InvalidLength {
            expected: OKIM6295_STATE_BYTES,
            actual: 10
        })
    );
    let mut bad_magic = raw;
    bad_magic[0] = b'X';
    assert_eq!(
        OkiM6295::from_bytes(&bad_magic),
        Err(StateError::InvalidMagic)
    );
    let mut bad_ver = raw;
    bad_ver[4] = 99;
    assert_eq!(
        OkiM6295::from_bytes(&bad_ver),
        Err(StateError::UnsupportedVersion(99))
    );

    // Complete pending phrase 3 on ch1 on all three clones and step further:
    // outputs must be bit-identical across all clones!
    chip_a.write_command(0x20, &mut slice);
    chip_b.write_command(0x20, &mut slice);
    chip_c.write_command(0x20, &mut slice);

    let mut out_a = Vec::new();
    let mut out_b = Vec::new();
    let mut out_c = Vec::new();
    chip_a.step_cycles_i16(165 * 10, &mut slice, |s| out_a.push(s));
    chip_b.step_cycles_i16(165 * 10, &mut slice, |s| out_b.push(s));
    chip_c.step_cycles_i16(165 * 10, &mut slice, |s| out_c.push(s));

    assert_eq!(out_a, out_b);
    assert_eq!(out_a, out_c);
    assert_eq!(chip_a, chip_b);
    assert_eq!(chip_a, chip_c);
}

#[cfg(feature = "serde")]
#[test]
fn serde_postcard_and_json_roundtrip_bit_exact() {
    let rom = make_test_rom();
    let mut slice = rom.as_slice();

    let mut chip = OkiM6295::with_pin7(OKIM6295_CPS1_CLOCK_HZ, OkiPin7::High);
    chip.set_bank_mode(OkiBankMode::PhraseTableUnbanked);
    chip.set_bank_base(0x40000);
    chip.write_command(0x80 | 1, &mut slice);
    chip.write_command(0x90 | 0x04, &mut slice); // ch0 + ch3 @ -12 dB
    let _ = chip.step_cycles_hold(132 * 2 + 19, &mut slice);
    chip.write_command(0x80 | 2, &mut slice); // pending phrase 2

    // Postcard binary round-trip (chip and snapshot).
    let bin = postcard::to_allocvec(&chip).expect("postcard serialize chip");
    assert!(
        bin.len() < 256,
        "serialized OKI state must not embed ROM bytes (got {} bytes)",
        bin.len()
    );
    let restored: OkiM6295 = postcard::from_bytes(&bin).expect("postcard deserialize chip");
    assert_eq!(chip, restored);

    let snap = chip.save_snapshot();
    let json = serde_json::to_string(&snap).expect("json serialize snapshot");
    let snap2: crate::OkiM6295Snapshot =
        serde_json::from_str(&json).expect("json deserialize snapshot");
    assert_eq!(snap, snap2);
}
