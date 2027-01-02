// SPDX-License-Identifier: MIT
//! Comprehensive unit tests for `wasmulator-sound-opl4` (Yamaha YMF278B OPL4 / MoonSound).

use wasmulator_sound_opl4::tables::eval_opl3_waveform;
use wasmulator_sound_opl4::{
    Opl4, Opl4FmEgState, Opl4SampleFormat, Opl4WaveEgState, Opl4WaveHeader, WavebankStatus,
    CLOCKS_PER_SAMPLE, PC_OPL3_CLOCKS_PER_SAMPLE, PC_OPL3_MASTER_CLOCK_HZ, PC_OPL3_SAMPLE_RATE_HZ,
    SAMPLE_RATE_HZ, STATUS_IRQ, STATUS_TIMER1, STATUS_TIMER2, YMF278B_DEVICE_ID,
};

/// Build a synthetic clean-room OPL4 wavebank fixture (pure mathematical waveforms, zero external assets).
///
/// Populates 3 wave headers (`0`: 8-bit PCM, `1`: 12-bit PCM, `2`: 16-bit PCM)
/// at `0x000000` pointing to synthetic periodic waveforms stored inside the buffer.
fn build_synthetic_wavebank(total_size: usize) -> Vec<u8> {
    let mut rom = vec![0u8; total_size.max(4096)];

    // Wave 0: 8-bit linear PCM (64-sample periodic square/ramp wave at 0x0100)
    let w0_start: u32 = 0x0100;
    for i in 0..64usize {
        let v: i8 = if i < 32 { 100 } else { -100 };
        rom[w0_start as usize + i] = v as u8;
    }
    let h0 = Opl4WaveHeader {
        format: Opl4SampleFormat::Pcm8,
        start_addr: w0_start,
        loop_addr: 0,
        end_addr: 63,
        lfo_freq: 3,
        vib_depth: 0,
        ar: 15,
        d1r: 4,
        dl: 4,
        d2r: 0,
        rc: 15,
        rr: 10,
        am_depth: 0,
    };
    rom[0..12].copy_from_slice(&h0.encode());

    // Wave 1: 12-bit linear PCM (64 samples packed into 96 bytes at 0x0200)
    let w1_start: u32 = 0x0200;
    for pair in 0..32usize {
        // Signed 12-bit values in -2048..=+2047
        let s_even: i16 = if pair < 16 { 1500 } else { -1500 };
        let s_odd: i16 = if pair < 16 { 1200 } else { -1200 };
        let u_even = (s_even as u16) & 0x0FFF;
        let u_odd = (s_odd as u16) & 0x0FFF;
        let base = w1_start as usize + pair * 3;
        rom[base] = (u_even >> 4) as u8;
        rom[base + 1] = (((u_even & 0x0F) as u8) << 4) | ((u_odd & 0x0F) as u8);
        rom[base + 2] = (u_odd >> 4) as u8;
    }
    let h1 = Opl4WaveHeader {
        format: Opl4SampleFormat::Pcm12,
        start_addr: w1_start,
        loop_addr: 0,
        end_addr: 63,
        lfo_freq: 2,
        vib_depth: 0,
        ar: 15,
        d1r: 0,
        dl: 0,
        d2r: 0,
        rc: 15,
        rr: 12,
        am_depth: 0,
    };
    rom[12..24].copy_from_slice(&h1.encode());

    // Wave 2: 16-bit big-endian linear PCM (64-sample triangle wave at 0x0400)
    let w2_start: u32 = 0x0400;
    for i in 0..64usize {
        let s: i16 = if i < 16 {
            ((i as i32) * 1800) as i16
        } else if i < 48 {
            (28_800 - ((i as i32 - 16) * 1800)) as i16
        } else {
            (-28_800 + ((i as i32 - 48) * 1800)) as i16
        };
        let bytes = s.to_be_bytes();
        let off = w2_start as usize + i * 2;
        rom[off] = bytes[0];
        rom[off + 1] = bytes[1];
    }
    let h2 = Opl4WaveHeader {
        format: Opl4SampleFormat::Pcm16,
        start_addr: w2_start,
        loop_addr: 0,
        end_addr: 63,
        lfo_freq: 5,
        vib_depth: 0,
        ar: 15,
        d1r: 6,
        dl: 4,
        d2r: 2,
        rc: 15,
        rr: 10,
        am_depth: 0,
    };
    rom[24..36].copy_from_slice(&h2.encode());

    rom
}

fn setup_opl3_2op(chip: &mut Opl4, bank: u8, ch: u8, pan_mask: u8, wf: u8) {
    let mod_offs = [0x00, 0x01, 0x02, 0x08, 0x09, 0x0A, 0x10, 0x11, 0x12];
    let car_offs = [0x03, 0x04, 0x05, 0x0B, 0x0C, 0x0D, 0x13, 0x14, 0x15];
    let mo = mod_offs[ch as usize];
    let co = car_offs[ch as usize];
    chip.write_fm_register(bank, 0x20 + mo, 0x21);
    chip.write_fm_register(bank, 0x20 + co, 0x21);
    chip.write_fm_register(bank, 0x40 + mo, 0x3F); // Mute mod for clean carrier check
    chip.write_fm_register(bank, 0x40 + co, 0x00);
    chip.write_fm_register(bank, 0x60 + co, 0xF0);
    chip.write_fm_register(bank, 0x80 + co, 0x08);
    chip.write_fm_register(bank, 0xE0 + co, wf);
    chip.write_fm_register(bank, 0xC0 + ch, (pan_mask & 0x0F) << 4);
    chip.write_fm_register(bank, 0xA0 + ch, 0x44);
    chip.write_fm_register(bank, 0xB0 + ch, 0x32); // Key-On, block 4, fnum=0x244
}

#[test]
fn opl3_all_8_waveforms_and_opl2_compatibility_gating() {
    // Verify mathematical properties of all 8 OPL3 waveforms across full 10-bit phase.
    let mut sigs = [[0i32; 8]; 8];
    for wf in 0u8..8 {
        let mut min_v = i32::MAX;
        let mut max_v = i32::MIN;
        let mut second_half_nonzero = false;
        for p in 0u32..1024 {
            let v = eval_opl3_waveform(p, 0, wf);
            min_v = min_v.min(v);
            max_v = max_v.max(v);
            if p >= 512 && v != 0 {
                second_half_nonzero = true;
            }
        }
        assert!(max_v > 3000, "waveform {wf} peak too low ({max_v})");
        match wf {
            0 | 6 | 7 => assert!(
                min_v < -3000,
                "bipolar waveform {wf} missing negative swing"
            ),
            1 | 3 => assert_eq!(
                min_v, 0,
                "half/pulse waveform {wf} must hit 0 and stay >= 0"
            ),
            2 => assert!(
                min_v >= 0,
                "abs-sine waveform 2 must stay non-negative (min={min_v})"
            ),
            4 => {
                assert!(min_v < -3000);
                assert!(
                    !second_half_nonzero,
                    "waveform 4 must be zero in second half"
                );
            }
            5 => {
                assert_eq!(min_v, 0);
                assert!(
                    !second_half_nonzero,
                    "waveform 5 must be zero in second half"
                );
            }
            _ => unreachable!(),
        }
        // Sample 8 representative points to prove every waveform is distinct.
        for (i, slot) in sigs[wf as usize].iter_mut().enumerate() {
            *slot = eval_opl3_waveform((i as u32) * 128 + 32, 0, wf);
        }
    }
    for a in 0..8 {
        for b in (a + 1)..8 {
            assert_ne!(sigs[a], sigs[b], "waveforms {a} and {b} must be distinct");
        }
    }

    // OPL2 compatibility mode (NEW = 0): Bank 1 ignored, output forced to L+R regardless of pan bits.
    let mut chip = Opl4::new();
    assert!(!chip.is_opl3_mode());
    setup_opl3_2op(&mut chip, 0, 0, 0x01, 6); // Left-only pan, WF=6 requested
    setup_opl3_2op(&mut chip, 1, 0, 0x02, 6); // Bank 1 should be ignored while NEW=0
    assert_eq!(chip.fm_operator(1, 3).eg_state, Opl4FmEgState::Off);

    let mut saw_equal_lr = false;
    for _ in 0..128 {
        let (l, r) = chip.clock_sample();
        assert_eq!(l, r, "OPL2 compat mode must output equal L and R");
        if l != 0 {
            saw_equal_lr = true;
        }
    }
    assert!(saw_equal_lr);
}

#[test]
fn opl3_two_banks_stereo_panning_and_4op_algorithms() {
    // 1. Verify OPL3 stereo & 4-channel panning across both FM1 and FM2 banks.
    let mut chip = Opl4::new();
    chip.write_fm_register(1, 0x05, 0x01); // Enable NEW (OPL3)
    assert!(chip.is_opl3_mode());

    // Bank 0 ch 0 -> Left only (CHA = 0x1), Bank 1 ch 0 -> Right only (CHB = 0x2)
    setup_opl3_2op(&mut chip, 0, 0, 0x01, 0);
    let mut peak_l = 0i32;
    let mut peak_r = 0i32;
    for _ in 0..128 {
        let (l, r) = chip.clock_sample();
        peak_l = peak_l.max(i32::from(l).abs());
        peak_r = peak_r.max(i32::from(r).abs());
    }
    assert!(
        peak_l > 500 && peak_r == 0,
        "CHA-only must isolate Left ({peak_l}, {peak_r})"
    );

    // Silence Bank 0 ch 0, play Bank 1 ch 0 on Right only (CHB = 0x2)
    let mut chip2 = Opl4::new();
    chip2.write_fm_register(1, 0x05, 0x01);
    setup_opl3_2op(&mut chip2, 1, 0, 0x02, 6);
    let mut peak_l2 = 0i32;
    let mut peak_r2 = 0i32;
    for _ in 0..128 {
        let (l, r) = chip2.clock_sample();
        peak_l2 = peak_l2.max(i32::from(l).abs());
        peak_r2 = peak_r2.max(i32::from(r).abs());
    }
    assert!(
        peak_l2 == 0 && peak_r2 > 500,
        "Bank 1 CHB-only must isolate Right ({peak_l2}, {peak_r2})"
    );

    // 2. Verify all 4 OPL3 4-op algorithms (FM-FM, FM-AM, AM-FM, AM-AM) produce distinct outputs.
    let mut algo_traces: [[i16; 64]; 4] = [[0; 64]; 4];
    for (idx, (cnt0, cnt1)) in [(0u8, 0u8), (0, 1), (1, 0), (1, 1)].iter().enumerate() {
        let mut c = Opl4::new();
        c.write_fm_register(1, 0x05, 0x01); // NEW = 1
        c.write_fm_register(1, 0x04, 0x01); // Enable 4-op on Bank 0 (ch 0 + ch 3)
        assert!(c.fm().is_4op_primary(0, 0));
        assert!(c.fm().is_4op_secondary(0, 3));

        // 4 operators of pair (0, 3): offsets 0x00, 0x03, 0x08, 0x0B with distinct MULTs.
        for (off, mult, tl) in [(0x00u8, 1u8, 8u8), (0x03, 2, 6), (0x08, 3, 4), (0x0B, 1, 0)] {
            c.write_fm_register(0, 0x20 + off, 0x20 | mult);
            c.write_fm_register(0, 0x40 + off, tl);
            c.write_fm_register(0, 0x60 + off, 0xF0);
            c.write_fm_register(0, 0x80 + off, 0x08);
        }
        c.write_fm_register(0, 0xC0, 0x30 | (3 << 1) | cnt0); // L+R, FB=3, cnt0
        c.write_fm_register(0, 0xC3, 0x30 | cnt1); // cnt1
        c.write_fm_register(0, 0xA0, 0x44);
        c.write_fm_register(0, 0xB0, 0x32); // Primary Key-On triggers all 4 operators!

        assert_eq!(c.fm_operator(0, 0).eg_state, Opl4FmEgState::Attack);
        assert_eq!(c.fm_operator(0, 3).eg_state, Opl4FmEgState::Attack);
        assert_eq!(c.fm_operator(0, 6).eg_state, Opl4FmEgState::Attack);
        assert_eq!(c.fm_operator(0, 9).eg_state, Opl4FmEgState::Attack);

        let mut peak = 0i32;
        for slot in &mut algo_traces[idx] {
            let (l, _) = c.clock_sample();
            *slot = l;
            peak = peak.max(i32::from(l).abs());
        }
        assert!(
            peak > 400,
            "4-op algorithm {idx} produced near-silent output ({peak})"
        );
    }
    for a in 0..4 {
        for b in (a + 1)..4 {
            assert_ne!(
                algo_traces[a], algo_traces[b],
                "4-op algorithms {a} and {b} must produce distinct waveforms"
            );
        }
    }
}

#[test]
fn opl4_timers_irq_and_rhythm_mode() {
    let mut chip = Opl4::new();
    chip.write_fm_register(0, 0x02, 0xFE); // Timer 1: 2 ticks = 160 us (~8 samples)
    chip.write_fm_register(0, 0x03, 0xFF); // Timer 2: 1 tick = 320 us (~15 samples)
    chip.write_fm_register(0, 0x04, 0x03); // Start T1 & T2

    let mut t1_sample = None;
    let mut t2_sample = None;
    for i in 1..=30 {
        chip.clock_sample();
        let st = chip.read_status();
        if t1_sample.is_none() && (st & STATUS_TIMER1) != 0 {
            t1_sample = Some(i);
            assert_ne!(st & STATUS_IRQ, 0);
        }
        if t2_sample.is_none() && (st & STATUS_TIMER2) != 0 {
            t2_sample = Some(i);
        }
    }
    assert!(
        matches!(t1_sample, Some(6..=9)),
        "Timer 1 160us timing off: {t1_sample:?}"
    );
    assert!(
        matches!(t2_sample, Some(13..=16)),
        "Timer 2 320us timing off: {t2_sample:?}"
    );

    // Reset IRQ flags via $004 = 0x80
    chip.write_fm_register(0, 0x04, 0x80);
    assert!(!chip.irq_pending());
    assert_eq!(chip.read_status(), 0);

    // Verify FM rhythm mode produces audio on channels 6..8.
    let mut rchip = Opl4::new();
    for off in 0x10u8..=0x15 {
        rchip.write_fm_register(0, 0x20 + off, 0x01);
        rchip.write_fm_register(0, 0x40 + off, 0x00);
        rchip.write_fm_register(0, 0x60 + off, 0xF8);
        rchip.write_fm_register(0, 0x80 + off, 0x48);
    }
    rchip.write_fm_register(0, 0xA6, 0x40);
    rchip.write_fm_register(0, 0xB6, 0x08);
    rchip.write_fm_register(0, 0xA7, 0x80);
    rchip.write_fm_register(0, 0xB7, 0x0C);
    rchip.write_fm_register(0, 0xA8, 0xC0);
    rchip.write_fm_register(0, 0xB8, 0x04);
    rchip.write_fm_register(0, 0xBD, 0x3F);
    let mut peak = 0i32;
    for _ in 0..256 {
        let (l, r) = rchip.clock_sample();
        peak = peak.max(i32::from(l).abs()).max(i32::from(r).abs());
    }
    assert!(
        peak > 500,
        "OPL4 FM rhythm mode must emit output (peak={peak})"
    );
}

#[test]
fn wave_header_parsing_8_12_16bit_pcm_24ch_panning_and_mix() {
    // 1. Header encode/parse roundtrip
    let sample_hdr = Opl4WaveHeader {
        format: Opl4SampleFormat::Pcm12,
        start_addr: 0x12_3456,
        loop_addr: 128,
        end_addr: 4095,
        lfo_freq: 6,
        vib_depth: 5,
        ar: 14,
        d1r: 9,
        dl: 7,
        d2r: 3,
        rc: 12,
        rr: 11,
        am_depth: 4,
    };
    let encoded = sample_hdr.encode();
    let decoded = Opl4WaveHeader::parse(&encoded);
    assert_eq!(sample_hdr, decoded);

    // 2. Load synthetic wavebank and verify YMF278B device ID + 8/12/16-bit PCM synthesis.
    let rom = build_synthetic_wavebank(4096);
    let mut chip = Opl4::new();
    chip.load_wavebank(&rom);
    assert!(chip.wavebank_loaded());
    assert_eq!(
        chip.wavebank_status(),
        WavebankStatus::Loaded { byte_len: 4096 }
    );

    // Before NEW2=1, Wave register read returns 0xFF.
    assert_eq!(chip.read_wave_register(0x02), 0xFF);
    chip.write_fm_register(1, 0x05, 0x03); // Enable NEW + NEW2 (OPL4)
    assert!(chip.is_opl4_mode());
    assert_eq!(chip.read_wave_register(0x02) & 0xE0, YMF278B_DEVICE_ID);

    // Play Wave 0 (8-bit), Wave 1 (12-bit), Wave 2 (16-bit) on channels 0, 1, 2
    for ch in 0u8..3 {
        chip.write_wave_register(0x20 + ch, 0x00); // WN8=0, Fnum_lo=0
        chip.write_wave_register(0x38 + ch, 0x00); // Oct=0, Fnum_hi=0
        chip.write_wave_register(0x08 + ch, ch); // Load header 0, 1, or 2
        chip.write_wave_register(0x50 + ch, 0x01); // TL=0 (max), Level Direct=1
        chip.write_wave_register(0x68 + ch, 0x80); // Key-On, Pan=0 (Center)
        assert_eq!(chip.wave_eg_state(ch as usize), Opl4WaveEgState::Attack);
    }
    assert_eq!(chip.wave_sample_format(0), Opl4SampleFormat::Pcm8);
    assert_eq!(chip.wave_sample_format(1), Opl4SampleFormat::Pcm12);
    assert_eq!(chip.wave_sample_format(2), Opl4SampleFormat::Pcm16);

    let mut peaks = [0i32; 3];
    for _ in 0..256 {
        chip.clock_sample();
        for (ch, peak) in peaks.iter_mut().enumerate() {
            let (l, r) = chip.wave_channel(ch).last_stereo;
            assert_eq!(l, r, "center pan (0) must yield equal L and R");
            *peak = (*peak).max(i32::from(l).abs());
        }
    }
    for (ch, &p) in peaks.iter().enumerate() {
        assert!(
            p > 500,
            "PCM wave format ch {ch} produced weak/silent output ({p})"
        );
    }

    // 3. Verify all 24 PCM channels play simultaneously and panpot 7 (Hard Right), 8 (Mute), 9 (Hard Left).
    let mut pan_chip = Opl4::new();
    pan_chip.load_wavebank(&rom);
    pan_chip.write_fm_register(1, 0x05, 0x03);
    for ch in 0u8..24 {
        pan_chip.write_wave_register(0x08 + ch, 2); // 16-bit triangle wave
        pan_chip.write_wave_register(0x50 + ch, 0x01); // TL=0, LD=1
        let pan = match ch {
            0 => 9, // Hard Left
            1 => 7, // Hard Right
            2 => 8, // Mute
            _ => 0, // Center
        };
        pan_chip.write_wave_register(0x68 + ch, 0x80 | pan);
    }
    let mut ch0_l = 0i32;
    let mut ch0_r = 0i32;
    let mut ch1_l = 0i32;
    let mut ch1_r = 0i32;
    let mut ch2_any = 0i32;
    let mut ch23_any = 0i32;
    for _ in 0..128 {
        pan_chip.clock_sample();
        ch0_l = ch0_l.max(i32::from(pan_chip.wave_channel(0).last_stereo.0).abs());
        ch0_r = ch0_r.max(i32::from(pan_chip.wave_channel(0).last_stereo.1).abs());
        ch1_l = ch1_l.max(i32::from(pan_chip.wave_channel(1).last_stereo.0).abs());
        ch1_r = ch1_r.max(i32::from(pan_chip.wave_channel(1).last_stereo.1).abs());
        ch2_any = ch2_any
            .max(i32::from(pan_chip.wave_channel(2).last_stereo.0).abs())
            .max(i32::from(pan_chip.wave_channel(2).last_stereo.1).abs());
        ch23_any = ch23_any.max(i32::from(pan_chip.wave_channel(23).last_stereo.0).abs());
    }
    assert!(
        ch0_l > 500 && ch0_r == 0,
        "Pan 9 must be Hard Left ({ch0_l}, {ch0_r})"
    );
    assert!(
        ch1_l == 0 && ch1_r > 500,
        "Pan 7 must be Hard Right ({ch1_l}, {ch1_r})"
    );
    assert_eq!(ch2_any, 0, "Pan 8 must mute channel");
    assert!(ch23_any > 500, "Channel 23 (24th channel) must be active");

    // 4. Verify $F9 global PCM mix register can mute Left while keeping Right audible.
    pan_chip.write_wave_register(0xF9, 0x07); // PCM L = mute (7), PCM R = 0 dB (0)
    let mut mix_l = 0i32;
    let mut mix_r = 0i32;
    for _ in 0..64 {
        let (l, r) = pan_chip.clock_sample();
        mix_l = mix_l.max(i32::from(l).abs());
        mix_r = mix_r.max(i32::from(r).abs());
    }
    assert_eq!(mix_l, 0, "$F9 PCM_MIX_L=7 must mute Left PCM output");
    assert!(mix_r > 1000, "$F9 PCM_MIX_R=0 must keep Right PCM audible");

    // 5. Verify Damp ($68 bit 6) silences channel rapidly and Pseudo-Reverb slows release.
    pan_chip.write_wave_register(0x68 + 23, 0x40); // DAMP = 1
    assert_eq!(pan_chip.wave_eg_state(23), Opl4WaveEgState::Damp);
    for _ in 0..128 {
        pan_chip.clock_sample();
    }
    assert_eq!(pan_chip.wave_eg_state(23), Opl4WaveEgState::Off);
}

#[test]
fn writable_pcm_sram_memory_interface_and_wtb_custom_waves() {
    let mut chip = Opl4::with_sram_size(64 * 1024);
    chip.write_fm_register(1, 0x05, 0x03); // Enable OPL3 + OPL4

    // Configure WTB = 4 (custom headers 384..511 at 0x200000 = start of SRAM), MA = 1 (CPU access).
    chip.write_wave_register(0x02, (4 << 2) | 0x01);

    // Upload a custom 12-byte wave header for wave #384 at 0x200000 pointing to samples at 0x200100.
    let hdr = Opl4WaveHeader {
        format: Opl4SampleFormat::Pcm8,
        start_addr: 0x20_0100,
        loop_addr: 0,
        end_addr: 15,
        lfo_freq: 0,
        vib_depth: 0,
        ar: 15,
        d1r: 0,
        dl: 0,
        d2r: 0,
        rc: 15,
        rr: 10,
        am_depth: 0,
    };
    chip.write_wave_register(0x03, 0x20);
    chip.write_wave_register(0x04, 0x00);
    chip.write_wave_register(0x05, 0x00);
    for b in hdr.encode() {
        chip.write_wave_register(0x06, b);
    }

    // Upload 16-sample 8-bit square wave at 0x200100 via $03..$06 memory write.
    chip.write_wave_register(0x03, 0x20);
    chip.write_wave_register(0x04, 0x01);
    chip.write_wave_register(0x05, 0x00);
    for i in 0..16 {
        let s: i8 = if i < 8 { 110 } else { -110 };
        chip.write_wave_register(0x06, s as u8);
    }

    // Read back from SRAM via $03..$06 to verify auto-incrementing memory read.
    chip.write_wave_register(0x03, 0x20);
    chip.write_wave_register(0x04, 0x01);
    chip.write_wave_register(0x05, 0x00);
    assert_eq!(chip.read_wave_register(0x06), 110u8);
    assert_eq!(chip.read_wave_register(0x06), 110u8);

    // Disable MA, select wave #384 (WN8=1, WN7..0=0x80) on ch 0 and play directly from SRAM!
    chip.write_wave_register(0x02, 4 << 2);
    chip.write_wave_register(0x20, 0x01); // WN8 = 1
    chip.write_wave_register(0x08, 0x80); // 0x180 = 384
    chip.write_wave_register(0x50, 0x01); // TL = 0, LD = 1
    chip.write_wave_register(0x68, 0x80); // Key-On, Center

    let mut peak = 0i32;
    for _ in 0..64 {
        let (l, r) = chip.clock_sample();
        assert_eq!(l, r);
        peak = peak.max(i32::from(l).abs());
    }
    assert!(
        peak > 500,
        "custom wave in writable SRAM must play cleanly (peak={peak})"
    );
    assert!(
        !chip.missing_wavebank_notice(),
        "SRAM wave should not trigger missing ROM notice"
    );
}

#[test]
fn graceful_no_wavebank_silence_mode_and_notice() {
    let mut chip = Opl4::new();
    assert!(!chip.wavebank_loaded());
    assert_eq!(chip.wavebank_status(), WavebankStatus::Unloaded);
    assert!(!chip.missing_wavebank_notice());

    chip.write_fm_register(1, 0x05, 0x03); // Enable OPL3 + OPL4

    // 1. Trigger a ROM PCM wave (wave #0) with NO wavebank loaded -> safe silence + notice flag!
    chip.write_wave_register(0x08, 0x00);
    chip.write_wave_register(0x50, 0x01);
    chip.write_wave_register(0x68, 0x80); // Key-On
    assert!(
        chip.missing_wavebank_notice(),
        "keying on ROM PCM wave without wavebank must raise non-blocking notice"
    );
    for _ in 0..128 {
        assert_eq!(
            chip.clock_sample(),
            (0, 0),
            "missing wavebank must emit exact silence"
        );
        assert_eq!(chip.last_wave_stereo(), (0, 0));
    }

    // Host acknowledges notice.
    chip.clear_missing_wavebank_notice();
    assert!(!chip.missing_wavebank_notice());

    // 2. Simultaneously, OPL3 FM operates 100% normally with no wavebank loaded!
    setup_opl3_2op(&mut chip, 0, 0, 0x03, 0);
    let mut fm_peak = 0i32;
    for _ in 0..256 {
        let (l, r) = chip.clock_sample();
        assert_eq!(chip.last_wave_stereo(), (0, 0));
        fm_peak = fm_peak.max(i32::from(l).abs()).max(i32::from(r).abs());
    }
    assert!(
        fm_peak > 500,
        "OPL3 FM must operate normally without a wavebank (peak={fm_peak})"
    );

    // 3. Loading a wavebank clears the notice and unlocks PCM synthesis.
    let rom = build_synthetic_wavebank(4096);
    chip.load_wavebank(&rom);
    assert!(chip.wavebank_loaded());
    assert!(!chip.missing_wavebank_notice());
    chip.write_wave_register(0x68, 0x00); // Key-Off
    chip.write_wave_register(0x08, 0x02); // Reload wave #2 header from newly loaded wavebank
    chip.write_wave_register(0x68, 0x80); // Key-On
    let mut wv_peak = 0i32;
    for _ in 0..128 {
        chip.clock_sample();
        wv_peak = wv_peak.max(i32::from(chip.last_wave_stereo().0).abs());
    }
    assert!(
        wv_peak > 500,
        "loading wavebank must restore PCM output (peak={wv_peak})"
    );
}

#[test]
fn deterministic_savestate_excludes_wavebank_and_preserves_sram() {
    let rom = build_synthetic_wavebank(2 * 1024 * 1024); // Full 2 MiB wavebank
    let mut chip = Opl4::with_sram_size(8192);
    chip.load_wavebank(&rom);
    assert_eq!(chip.wavebank_size(), 2 * 1024 * 1024);

    chip.write_fm_register(1, 0x05, 0x03);
    setup_opl3_2op(&mut chip, 0, 0, 0x01, 2);
    setup_opl3_2op(&mut chip, 1, 1, 0x02, 5);
    chip.write_wave_register(0x08, 2);
    chip.write_wave_register(0x38, 0x12); // Oct=+1, Fnum_hi=2
    chip.write_wave_register(0x50, 0x09); // TL=4, LD=1
    chip.write_wave_register(0x68, 0x80); // Key-On
    chip.pcm_sram_mut()[0..4].copy_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);

    chip.step_cycles(CLOCKS_PER_SAMPLE * 120 + 211);
    chip.step_msx_cycles(10_000);

    let saved = chip.save_state();
    assert_eq!(&saved.wave.sram[0..4], &[0xDE, 0xAD, 0xBE, 0xEF]);

    let mut restored = Opl4::with_sram_size(8192);
    restored.load_wavebank(&rom);
    restored.load_state(&saved);
    assert_eq!(chip, restored);

    for _ in 0..400 {
        chip.step_msx_cycles(137);
        restored.step_msx_cycles(137);
        assert_eq!(
            chip.current_sample_stereo_i16(),
            restored.current_sample_stereo_i16()
        );
        assert_eq!(chip.last_fm_stereo(), restored.last_fm_stereo());
        assert_eq!(chip.last_wave_stereo(), restored.last_wave_stereo());
    }
    assert_eq!(chip, restored);
}

#[cfg(feature = "serde")]
#[test]
fn serde_savestate_excludes_2mib_wavebank_and_matches_bit_exact() {
    let rom = build_synthetic_wavebank(2 * 1024 * 1024);
    let mut chip = Opl4::with_sram_size(8192);
    chip.load_wavebank(&rom);

    chip.write_fm_register(1, 0x05, 0x03);
    setup_opl3_2op(&mut chip, 0, 0, 0x03, 7);
    chip.write_wave_register(0x08, 1); // 12-bit PCM wave
    chip.write_wave_register(0x50, 0x01);
    chip.write_wave_register(0x68, 0x80);
    chip.pcm_sram_mut()[16..20].copy_from_slice(&[0x11, 0x22, 0x33, 0x44]);
    chip.step_cycles(CLOCKS_PER_SAMPLE * 95 + 17);

    // Serialize Opl4 directly AND Opl4SaveState via postcard -> must exclude the 2 MiB ROM!
    let bytes_direct = postcard::to_allocvec(&chip).expect("serialize Opl4");
    let bytes_state = postcard::to_allocvec(&chip.save_state()).expect("serialize Opl4SaveState");
    assert!(
        bytes_direct.len() < 32 * 1024,
        "Opl4 SaveState unexpectedly included 2 MiB wavebank ({} bytes)",
        bytes_direct.len()
    );
    assert!(
        bytes_state.len() < 32 * 1024,
        "Opl4SaveState unexpectedly included 2 MiB wavebank ({} bytes)",
        bytes_state.len()
    );

    // Restore preserving wavebank ROM and verify bit-exact future audio.
    let deser_direct: Opl4 = postcard::from_bytes(&bytes_direct).expect("deserialize Opl4");
    assert!(
        !deser_direct.wavebank_loaded(),
        "deserialized Opl4 must not embed ROM"
    );
    let mut host_chip = Opl4::with_sram_size(8192);
    host_chip.load_wavebank(&rom);
    host_chip.restore_preserving_wavebank(deser_direct);
    assert_eq!(chip, host_chip);

    for _ in 0..300 {
        assert_eq!(chip.clock_sample(), host_chip.clock_sample());
    }
    assert_eq!(chip, host_chip);
}

#[test]
fn wave_pitch_octave_tl_ramp_pseudo_reverb_lfo_and_fm_quad_mix() {
    let rom = build_synthetic_wavebank(4096);

    // 1. Octave +1 doubles phase speed compared to Octave 0; Octave -1 halves it.
    let mut oct_lo = Opl4::new();
    let mut oct_hi = Opl4::new();
    for (c, oct_nibble) in [(&mut oct_lo, 0xF0u8), (&mut oct_hi, 0x10u8)] {
        c.load_wavebank(&rom);
        c.write_fm_register(1, 0x05, 0x03);
        c.write_wave_register(0x08, 2); // 16-bit triangle wave
        c.write_wave_register(0x38, oct_nibble); // -1 vs +1 octave
        c.write_wave_register(0x50, 0x01); // TL=0, LD=1
        c.write_wave_register(0x68, 0x80); // Key-On
    }
    // Step 8 samples (before wrap on 64-sample wave): oct_hi advances 4x faster than oct_lo.
    for _ in 0..8 {
        oct_lo.clock_sample();
        oct_hi.clock_sample();
    }
    assert_eq!(
        oct_hi.wave_channel(0).phase,
        oct_lo.wave_channel(0).phase * 4
    );

    // 2. Smooth TL ramp (level_direct=0) transitions gradually vs immediate jump (level_direct=1).
    let mut tl_chip = Opl4::new();
    tl_chip.load_wavebank(&rom);
    tl_chip.write_fm_register(1, 0x05, 0x03);
    tl_chip.write_wave_register(0x08, 0);
    tl_chip.write_wave_register(0x50, 0x81); // TL=64, LD=1 (immediate jump to 128 in 9-bit units)
    assert_eq!(tl_chip.wave_channel(0).current_tl, 128);
    tl_chip.write_wave_register(0x50, 0x00); // TL=0, LD=0 (smooth ramp!)
    assert_eq!(tl_chip.wave_channel(0).current_tl, 128);
    tl_chip.write_wave_register(0x68, 0x80);
    for _ in 0..20 {
        tl_chip.clock_sample();
    }
    assert!(
        tl_chip.wave_channel(0).current_tl < 128 && tl_chip.wave_channel(0).current_tl > 0,
        "smoothed TL must ramp gradually, got {}",
        tl_chip.wave_channel(0).current_tl
    );

    // 3. Pseudo-Reverb ($38 bit 3) slows release decay below -18 dB compared to normal fast RR=14.
    let mut normal_rel = Opl4::new();
    let mut reverb_rel = Opl4::new();
    for (c, rev_bit) in [(&mut normal_rel, 0x00u8), (&mut reverb_rel, 0x08u8)] {
        c.load_wavebank(&rom);
        c.write_fm_register(1, 0x05, 0x03);
        c.write_wave_register(0x08, 0);
        c.write_wave_register(0xC8, 0xFE); // RC=15 (off), RR=14 (very fast)
        c.write_wave_register(0x38, rev_bit);
        c.write_wave_register(0x50, 0x01);
        c.write_wave_register(0x68, 0x80); // Key-On
        for _ in 0..8 {
            c.clock_sample();
        }
        c.write_wave_register(0x68, 0x00); // Key-Off
        for _ in 0..1024 {
            c.clock_sample();
        }
    }
    assert_eq!(normal_rel.wave_eg_state(0), Opl4WaveEgState::Off);
    assert_eq!(reverb_rel.wave_eg_state(0), Opl4WaveEgState::Release);

    // 4. Wave per-channel LFO AM & VIB modulate output vs disabled LFO.
    let mut wv_lfo = Opl4::new();
    let mut wv_plain = Opl4::new();
    for (c, enable_lfo) in [(&mut wv_lfo, true), (&mut wv_plain, false)] {
        c.load_wavebank(&rom);
        c.write_fm_register(1, 0x05, 0x03);
        c.write_wave_register(0x08, 2);
        c.write_wave_register(0x80, if enable_lfo { (7 << 3) | 7 } else { 0 });
        c.write_wave_register(0xE0, if enable_lfo { 7 } else { 0 });
        c.write_wave_register(0x50, 0x01);
        c.write_wave_register(0x68, 0x80);
    }
    let mut diffs = 0usize;
    for _ in 0..4000 {
        if wv_lfo.clock_sample() != wv_plain.clock_sample() {
            diffs += 1;
        }
    }
    assert!(
        diffs > 1000,
        "Wave LFO AM/VIB must visibly modulate output (diffs={diffs})"
    );

    // 5. Verify 4-channel FM quad outputs (CHA..CHD) and $F8 FM mix L/R attenuation.
    let mut fm_quad = Opl4::new();
    fm_quad.write_fm_register(1, 0x05, 0x03);
    setup_opl3_2op(&mut fm_quad, 0, 0, 0x04, 0); // CHC only (bit 2 -> quad[2], mixed to Left)
    setup_opl3_2op(&mut fm_quad, 1, 0, 0x08, 6); // CHD only (bit 3 -> quad[3], mixed to Right)
    let mut q2_peak = 0i32;
    let mut q3_peak = 0i32;
    for _ in 0..128 {
        fm_quad.clock_sample();
        let q = fm_quad.last_fm_quad();
        assert_eq!(q[0], 0);
        assert_eq!(q[1], 0);
        q2_peak = q2_peak.max(i32::from(q[2]).abs());
        q3_peak = q3_peak.max(i32::from(q[3]).abs());
    }
    assert!(
        q2_peak > 400 && q3_peak > 400,
        "FM CHC/CHD quad outputs must be active"
    );

    // Mute FM Right via $F8 (FM_MIX_R = 7 -> 0x38, FM_MIX_L = 0)
    fm_quad.write_wave_register(0xF8, 0x38);
    let mut out_l = 0i32;
    let mut out_r = 0i32;
    for _ in 0..64 {
        let (l, r) = fm_quad.clock_sample();
        out_l = out_l.max(i32::from(l).abs());
        out_r = out_r.max(i32::from(r).abs());
    }
    assert!(
        out_l > 400 && out_r == 0,
        "$F8 FM_MIX_R=7 must mute Right FM while keeping Left"
    );

    // 6. Verify all 6 4-op pairs (Bank 0 pairs 0..3 + Bank 1 pairs 0..3).
    let mut all6 = Opl4::new();
    all6.write_fm_register(1, 0x05, 0x01);
    all6.write_fm_register(1, 0x04, 0x3F);
    for bank in 0..2 {
        for ch in 0..3 {
            assert!(all6.fm().is_4op_primary(bank, ch));
            assert!(all6.fm().is_4op_secondary(bank, ch + 3));
        }
        for ch in 6..9 {
            assert!(!all6.fm().is_4op_primary(bank, ch));
            assert!(!all6.fm().is_4op_secondary(bank, ch));
        }
    }
}

#[test]
fn pc_opl3_49716hz_pitch_and_timer_accuracy_while_keeping_msx_44100hz_default() {
    // 1. Default MSX OPL4 constructor stays strictly 44,100 Hz.
    let msx = Opl4::new();
    assert_eq!(msx.sample_rate_hz(), SAMPLE_RATE_HZ);
    assert_eq!(SAMPLE_RATE_HZ, 44_100);
    assert_eq!(PC_OPL3_MASTER_CLOCK_HZ, 14_318_180);
    assert_eq!(PC_OPL3_CLOCKS_PER_SAMPLE, 288);
    assert_eq!(PC_OPL3_SAMPLE_RATE_HZ, 49_716);

    // 2. IBM PC OPL2/OPL3 at 49,716 Hz: A4 = 440 Hz (fnum=580, block=4, mult=1).
    let mut pc = Opl4::new_pc_opl3();
    assert_eq!(pc.sample_rate_hz(), PC_OPL3_SAMPLE_RATE_HZ);
    // Pure carrier sine on Bank 0 Ch 0 (modulator muted TL=63, carrier TL=0, AR=15, DR=0, SL=0, EGT=1, MULT=1).
    pc.write_fm_register(0, 0x20, 0x21); // mod: EGT=1, MULT=1
    pc.write_fm_register(0, 0x40, 0x3F); // mod: TL=63 (silent modulator -> pure carrier sine)
    pc.write_fm_register(0, 0x60, 0xF0);
    pc.write_fm_register(0, 0x80, 0x00);
    pc.write_fm_register(0, 0x23, 0x21); // car: EGT=1, MULT=1
    pc.write_fm_register(0, 0x43, 0x00); // car: TL=0 (full amplitude)
    pc.write_fm_register(0, 0x63, 0xF0); // instant attack, no decay
    pc.write_fm_register(0, 0x83, 0x00);
    pc.write_fm_register(0, 0xC0, 0x30); // FM mode, L+R
                                         // fnum = 580 (0x244), block = 4 -> B0 = key_on (0x20) | (4 << 2) | (0x244 >> 8) = 0x32
    pc.write_fm_register(0, 0xA0, 0x44);
    pc.write_fm_register(0, 0xB0, 0x32);

    // Measure 1.000 second (49,716 samples) and count positive-going zero crossings.
    let mut prev = 0i16;
    let mut crossings = 0u32;
    for _ in 0..PC_OPL3_SAMPLE_RATE_HZ {
        let (l, r) = pc.clock_sample();
        assert_eq!(l, r);
        if prev <= 0 && l > 0 {
            crossings += 1;
        }
        prev = l;
    }
    assert!(
        (438..=442).contains(&crossings),
        "A4 (fnum=580, block=4, mult=1) at 49,716 Hz must yield 440 Hz +/- 2 Hz, got {crossings} Hz"
    );

    // 3. Timer 1 (80 us = 12,500 Hz) & Timer 2 (320 us = 3,125 Hz) accuracy at 49,716 Hz.
    let mut tchip = Opl4::new_pc_opl3();
    tchip.write_fm_register(0, 0x04, 0x80); // IRQ reset
    tchip.write_fm_register(0, 0x02, 0xFF); // Timer 1: 1 tick (80 us)
    tchip.write_fm_register(0, 0x03, 0xFF); // Timer 2: 1 tick (320 us)
    tchip.write_fm_register(0, 0x04, 0x03); // Start T1 + T2, both unmasked

    let mut t1_sample = None;
    let mut t2_sample = None;
    for s in 1..=32u32 {
        tchip.clock_sample();
        let st = tchip.read_status();
        if t1_sample.is_none() && (st & STATUS_TIMER1) != 0 {
            t1_sample = Some(s);
        }
        if t2_sample.is_none() && (st & STATUS_TIMER2) != 0 {
            t2_sample = Some(s);
        }
    }
    // 1 tick at 49,716 Hz: ceil(49,716 / 12,500) = 4 samples (80.46 us);
    //                      ceil(49,716 / 3,125)  = 16 samples (321.83 us).
    assert_eq!(
        t1_sample,
        Some(4),
        "Timer 1 (80 us) must fire at sample 4 @ 49,716 Hz"
    );
    assert_eq!(
        t2_sample,
        Some(16),
        "Timer 2 (320 us) must fire at sample 16 @ 49,716 Hz"
    );
    assert_eq!(
        tchip.read_status(),
        STATUS_IRQ | STATUS_TIMER1 | STATUS_TIMER2
    );

    // Verify long 256-tick Timer 1 (20.48 ms) & Timer 2 (81.92 ms) via clock_sample_at_pc_rate()
    // and step_pc_cycles() + SaveState preservation of sample_rate_hz.
    tchip.reset();
    assert_eq!(
        tchip.sample_rate_hz(),
        PC_OPL3_SAMPLE_RATE_HZ,
        "reset() must preserve configured PC sample rate"
    );
    tchip.write_fm_register(0, 0x02, 0x00); // 256 ticks = 20.48 ms
    tchip.write_fm_register(0, 0x04, 0x21); // mask T2, start T1
    let mut fired_at = None;
    for s in 1..=1100u32 {
        tchip.clock_sample_at_pc_rate();
        if (tchip.read_status() & STATUS_TIMER1) != 0 {
            fired_at = Some(s);
            break;
        }
    }
    // ceil(256 * 49,716 / 12,500) = 1019 samples -> 20.496 ms
    assert_eq!(fired_at, Some(1019));

    let snap = tchip.save_state();
    assert_eq!(snap.sample_rate_hz, PC_OPL3_SAMPLE_RATE_HZ);
    let mut restored = Opl4::new();
    restored.load_state(&snap);
    assert_eq!(restored.sample_rate_hz(), PC_OPL3_SAMPLE_RATE_HZ);

    // step_pc_cycles(14_318_180) advances 49,715 samples (remainder 260 clocks < 288).
    let mut cyc_chip = Opl4::new_pc_opl3();
    assert_eq!(cyc_chip.step_pc_cycles(PC_OPL3_MASTER_CLOCK_HZ), 49_715);
    cyc_chip.set_sample_rate_hz(SAMPLE_RATE_HZ);
    assert_eq!(cyc_chip.sample_rate_hz(), SAMPLE_RATE_HZ);
}
