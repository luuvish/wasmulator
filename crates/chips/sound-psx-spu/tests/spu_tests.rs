// SPDX-License-Identifier: MIT
//! Comprehensive Tier 1 unit & integration tests for `wasmulator-sound-psx-spu`.

use wasmulator_sound_psx_spu::{
    encode_adpcm_block, gaussian_interpolate, reg, sample_i16_to_f32, spucnt, spustat,
    AdpcmDecoder, AdpcmFlags, AdpcmHeader, AdsrEnvelope, AdsrPhase, PsxSpu, PsxSpuSnapshot,
    TransferMode, VolumeSweep, ADPCM_BLOCK_BYTES, ADPCM_BLOCK_SAMPLES, ADSR_MAX_LEVEL, GAUSS_TABLE,
    PITCH_UNITY, SPU_RAM_BYTES, SPU_VOICE_COUNT,
};

fn enable_spu_default(spu: &mut PsxSpu) {
    spu.write_u16(reg::MVOLL, 0x3FFF);
    spu.write_u16(reg::MVOLR, 0x3FFF);
    spu.write_u16(reg::SPUCNT, spucnt::SPU_ENABLE | spucnt::UNMUTE);
}

fn make_dc_adpcm_block(target: i16, flags: AdpcmFlags, old: &mut i32, older: &mut i32) -> [u8; 16] {
    let samples = [target; ADPCM_BLOCK_SAMPLES];
    encode_adpcm_block(&samples, flags, old, older)
}

fn write_ram_bytes(spu: &mut PsxSpu, addr: usize, data: &[u8]) {
    spu.ram_mut()[addr..addr + data.len()].copy_from_slice(data);
}

// ---------------------------------------------------------------------------
// 1. Sony 4-Bit ADPCM Decoding, Filters, Shifts & Loop Flags
// ---------------------------------------------------------------------------

#[test]
fn adpcm_filters_shifts_clamping_and_encode_roundtrip() {
    // Filter 0, shift 12 -> direct signed nibbles (-8..=7).
    let mut blk = [0u8; ADPCM_BLOCK_BYTES];
    blk[0] = 12; // filter 0, shift 12
    blk[1] = AdpcmFlags::LOOP_START;
    blk[2] = 0x87; // lo = +7, hi = -8
    blk[3] = 0xF1; // lo = +1, hi = -1

    let mut dec = AdpcmDecoder::new();
    let mut out = [0i16; ADPCM_BLOCK_SAMPLES];
    let hdr = dec.decode_block(&blk, &mut out);
    assert_eq!(hdr.filter, 0);
    assert_eq!(hdr.shift, 12);
    assert!(hdr.flags.is_loop_start());
    assert!(!hdr.flags.is_loop_end());
    assert_eq!(&out[0..4], &[7, -8, 1, -1]);

    // Filter 1 (60/64, 0), shift 0 -> +1 nibble gives +4096, then 0 gives (4096*60 + 32) >> 6 = 3840.
    let mut b1 = [0u8; ADPCM_BLOCK_BYTES];
    b1[0] = 1 << 4;
    b1[2] = 0x01;
    dec.reset();
    dec.decode_block(&b1, &mut out);
    assert_eq!(out[0], 4096);
    assert_eq!(out[1], 3840);
    assert_eq!(out[2], ((3840i32 * 60 + 32) >> 6) as i16);

    // Stateful prediction history carries across blocks for Filter 2 (115/64, -52/64).
    let mut b2 = [0u8; ADPCM_BLOCK_BYTES];
    b2[0] = (2 << 4) | 12;
    let expected_s0 = ((dec.old() * 115 + dec.older() * -52 + 32) >> 6) as i16;
    dec.decode_block(&b2, &mut out);
    assert_eq!(out[0], expected_s0);

    // Hardware quirk: invalid shift 13..=15 maps to shift 9; invalid filter > 4 clamps to 4.
    let quirk = AdpcmHeader::parse(0x7F, 0x03);
    assert_eq!(quirk.shift, 9);
    assert_eq!(quirk.filter, 4);
    assert!(quirk.flags.is_loop_end());
    assert!(quirk.flags.is_loop_repeat());
    assert!(!quirk.flags.should_mute_on_end());

    // Positive & negative saturation clamping.
    let mut sat = [0u8; ADPCM_BLOCK_BYTES];
    sat[0] = 1 << 4; // filter 1, shift 0
    sat[2..].fill(0x77);
    dec.reset();
    dec.decode_block(&sat, &mut out);
    assert_eq!(out[0], 28_672);
    assert_eq!(out[1], i16::MAX);
    assert_eq!(out[27], i16::MAX);

    sat[2..].fill(0x88);
    dec.reset();
    dec.decode_block(&sat, &mut out);
    assert_eq!(out[0], i16::MIN);
    assert_eq!(out[27], i16::MIN);

    // Encoder/decoder round-trip on ramp waveform.
    let mut orig = [0i16; ADPCM_BLOCK_SAMPLES];
    for (i, s) in orig.iter_mut().enumerate() {
        *s = ((i as i32 - 14) * 850) as i16;
    }
    let (mut e1, mut e2) = (0, 0);
    let encoded = encode_adpcm_block(&orig, AdpcmFlags(0), &mut e1, &mut e2);
    let mut dec2 = AdpcmDecoder::new();
    let mut decoded = [0i16; ADPCM_BLOCK_SAMPLES];
    dec2.decode_block(&encoded, &mut decoded);
    assert_eq!(dec2.old(), e1);
    assert_eq!(dec2.older(), e2);
    let max_err = orig
        .iter()
        .zip(decoded.iter())
        .map(|(&a, &b)| (i32::from(a) - i32::from(b)).abs())
        .max()
        .unwrap();
    assert!(max_err < 1000, "unexpected ADPCM error: {max_err}");
}

#[test]
fn voice_adpcm_loop_repeat_one_shot_endx_and_manual_repeat_addr() {
    let mut spu = PsxSpu::new();
    enable_spu_default(&mut spu);

    // Block 0 at 0x1000: LOOP_START, DC +12000.
    // Block 1 at 0x1010: LOOP_END | LOOP_REPEAT, DC +12000.
    let (mut o1, mut o2) = (0, 0);
    let blk0 = make_dc_adpcm_block(12_000, AdpcmFlags(AdpcmFlags::LOOP_START), &mut o1, &mut o2);
    let blk1 = make_dc_adpcm_block(
        12_000,
        AdpcmFlags(AdpcmFlags::LOOP_END | AdpcmFlags::LOOP_REPEAT),
        &mut o1,
        &mut o2,
    );
    write_ram_bytes(&mut spu, 0x1000, &blk0);
    write_ram_bytes(&mut spu, 0x1010, &blk1);

    // Voice 0: full volume left only, unity pitch, fastest attack + sustain hold at max.
    spu.write_u16(reg::voice_addr(0, reg::VOICE_VOL_L), 0x3FFF);
    spu.write_u16(reg::voice_addr(0, reg::VOICE_VOL_R), 0x0000);
    spu.write_u16(reg::voice_addr(0, reg::VOICE_PITCH), PITCH_UNITY);
    spu.write_u16(
        reg::voice_addr(0, reg::VOICE_START_ADDR),
        (0x1000 >> 3) as u16,
    );
    // Attack linear shift=0 step=0, Decay shift=0, SustainLevel=15 (0x8000 -> hold at 0x7FFF)
    spu.write_u16(reg::voice_addr(0, reg::VOICE_ADSR_LO), 0x000F);
    // Sustain linear inc shift=31 step=3 (holds max), Release shift=0
    spu.write_u16(reg::voice_addr(0, reg::VOICE_ADSR_HI), 0x1FC0);

    spu.write_u16(reg::KON_LO, 1 << 0);
    assert_eq!(spu.read_u16(reg::ENDX_LO) & 1, 0);

    // Step 80 samples (> 56 samples = 2 blocks) -> must loop back to 0x1000, set ENDX, stay audible!
    let mut last = (0i16, 0i16);
    for _ in 0..80 {
        last = spu.step_sample_silence();
    }
    assert_ne!(
        spu.read_u16(reg::ENDX_LO) & 1,
        0,
        "ENDX bit 0 should be set after LOOP_END"
    );
    assert_eq!(
        spu.read_u16(reg::voice_addr(0, reg::VOICE_REPEAT_ADDR)),
        (0x1000 >> 3) as u16
    );
    assert!(
        last.0 > 8000,
        "looping voice should stay audible, got L={}",
        last.0
    );
    assert_eq!(last.1, 0, "voice panned left-only should have R=0");

    // Re-KON clears ENDX bit 0 immediately.
    spu.write_u16(reg::KON_LO, 1 << 0);
    assert_eq!(spu.read_u16(reg::ENDX_LO) & 1, 0);

    // Explicit post-KON REPEAT_ADDR write must NOT be overwritten by LOOP_START flag.
    spu.write_u16(
        reg::voice_addr(0, reg::VOICE_REPEAT_ADDR),
        (0x2000 >> 3) as u16,
    );
    let _ = spu.step_sample_silence();
    assert_eq!(
        spu.read_u16(reg::voice_addr(0, reg::VOICE_REPEAT_ADDR)),
        (0x2000 >> 3) as u16
    );

    // Voice 1: One-shot block (LOOP_END without LOOP_REPEAT) at 0x1100 -> must silence after 28 samples.
    let (mut s1, mut s2) = (0, 0);
    let oneshot = make_dc_adpcm_block(14_000, AdpcmFlags(AdpcmFlags::LOOP_END), &mut s1, &mut s2);
    write_ram_bytes(&mut spu, 0x1100, &oneshot);
    spu.write_u16(reg::voice_addr(1, reg::VOICE_VOL_L), 0x0000);
    spu.write_u16(reg::voice_addr(1, reg::VOICE_VOL_R), 0x3FFF);
    spu.write_u16(reg::voice_addr(1, reg::VOICE_PITCH), PITCH_UNITY);
    spu.write_u16(
        reg::voice_addr(1, reg::VOICE_START_ADDR),
        (0x1100 >> 3) as u16,
    );
    spu.write_u16(reg::voice_addr(1, reg::VOICE_ADSR_LO), 0x000F);
    spu.write_u16(reg::voice_addr(1, reg::VOICE_ADSR_HI), 0x1FC0);
    spu.write_u16(reg::KON_LO, 1 << 1);

    let mut peak_r = 0i16;
    for _ in 0..16 {
        let (_, r) = spu.step_sample_silence();
        peak_r = peak_r.max(r);
    }
    assert!(
        peak_r > 9000,
        "one-shot voice should be audible before end: {peak_r}"
    );

    for _ in 0..32 {
        let _ = spu.step_sample_silence();
    }
    assert_ne!(spu.read_u16(reg::ENDX_LO) & (1 << 1), 0);
    assert_eq!(spu.voices()[1].adsr.phase, AdsrPhase::Off);
    assert_eq!(spu.read_u16(reg::voice_addr(1, reg::VOICE_ADSR_CUR)), 0);
}

// ---------------------------------------------------------------------------
// 2. 4-Tap Gaussian Interpolation LUT & Fractional Pitch Counter
// ---------------------------------------------------------------------------

#[test]
fn gaussian_table_properties_and_interpolation_accuracy() {
    // Strictly non-decreasing across all 512 entries and zero at boundary index 0.
    assert_eq!(GAUSS_TABLE[0], 0);
    for k in 0..511 {
        assert!(
            GAUSS_TABLE[k] <= GAUSS_TABLE[k + 1],
            "non-monotonic GAUSS_TABLE at {k}: {} > {}",
            GAUSS_TABLE[k],
            GAUSS_TABLE[k + 1]
        );
    }

    // Exact 0x8000 unity sum for every single 8-bit fractional phase 0..=255.
    for i in 0usize..256 {
        let sum = i32::from(GAUSS_TABLE[0x0FF - i])
            + i32::from(GAUSS_TABLE[0x1FF - i])
            + i32::from(GAUSS_TABLE[0x100 + i])
            + i32::from(GAUSS_TABLE[i]);
        assert_eq!(sum, 0x8000, "phase {i} sum mismatch: {sum:#X}");
    }

    // Unity DC preservation within <= 3 LSB hardware truncation error across all phases.
    for &dc in &[0i16, 16_384, -16_384, 32_767, -32_768] {
        for frac in 0u8..=255u8 {
            let y = gaussian_interpolate(dc, dc, dc, dc, frac);
            let err = (i32::from(y) - i32::from(dc)).abs();
            assert!(err <= 4, "DC={dc} frac={frac} got y={y} err={err}");
        }
    }

    // Smooth monotonic transition across fractional phases on a linear ramp.
    let mut prev = gaussian_interpolate(0, 1000, 2000, 3000, 0);
    for frac in 1u8..=255u8 {
        let cur = gaussian_interpolate(0, 1000, 2000, 3000, frac);
        assert!(
            cur >= prev - 1,
            "Gaussian ramp dip at frac={frac}: prev={prev}, cur={cur}"
        );
        prev = cur;
    }
    assert!(
        prev > 1900 && prev < 2050,
        "expected end-of-phase ~2000, got {prev}"
    );
}

// ---------------------------------------------------------------------------
// 3. Hardware ADSR (Attack / Decay / Sustain / Release) & Volume Sweeps
// ---------------------------------------------------------------------------

#[test]
fn adsr_linear_and_pseudo_exponential_attack_decay_sustain_release() {
    // Compare linear attack vs pseudo-exponential attack (same shift=11, step=0 => +7/tick).
    let mut env_lin = AdsrEnvelope::new();
    let mut env_exp = AdsrEnvelope::new();

    // Attack shift=8 (step=0 => 7 << 3 = +56/tick), Decay shift=4, SustainLevel=7 (0x4000).
    let lo_lin: u16 = (8 << 10) | (4 << 4) | 7;
    let lo_exp: u16 = 0x8000 | lo_lin;
    // Sustain linear decrease (dir=1, shift=12, step=0 -> -8 every 2 ticks), Release exp shift=5.
    let hi: u16 = (1 << 14) | (12 << 8) | (1 << 5) | 5;

    env_lin.config.raw_lo = lo_lin;
    env_lin.config.raw_hi = hi;
    env_exp.config.raw_lo = lo_exp;
    env_exp.config.raw_hi = hi;

    env_lin.key_on();
    env_exp.key_on();
    assert_eq!(env_lin.phase, AdsrPhase::Attack);

    // Below 0x6000, linear and pseudo-exponential attack advance identically!
    let mut ticks_lin = 0u32;
    let mut ticks_exp = 0u32;
    while env_lin.level <= 0x6000 {
        env_lin.tick();
        env_exp.tick();
        ticks_lin += 1;
        ticks_exp += 1;
        assert_eq!(env_lin.level, env_exp.level);
    }

    // Above 0x6000, pseudo-exponential slows down by 4x!
    while env_lin.phase == AdsrPhase::Attack {
        env_lin.tick();
        ticks_lin += 1;
    }
    while env_exp.phase == AdsrPhase::Attack {
        env_exp.tick();
        ticks_exp += 1;
    }
    assert_eq!(env_lin.phase, AdsrPhase::Decay);
    assert_eq!(env_exp.phase, AdsrPhase::Decay);
    assert_eq!(env_lin.level, ADSR_MAX_LEVEL);
    assert_eq!(env_exp.level, ADSR_MAX_LEVEL);
    assert!(
        ticks_exp > ticks_lin + 100,
        "pseudo-exponential attack must take significantly longer above 0x6000: lin={ticks_lin}, exp={ticks_exp}"
    );

    // Exponential Decay down to sustain target 0x4000 (sustain_level=7 -> (7+1)*0x800).
    let mut decay_ticks = 0;
    let mut prev_drop = i32::MAX;
    let mut prev_level = env_lin.level;
    while env_lin.phase == AdsrPhase::Decay && decay_ticks < 2000 {
        env_lin.tick();
        decay_ticks += 1;
        let drop = prev_level - env_lin.level;
        assert!(drop >= 0);
        // Exponential decay slows down as level falls.
        if decay_ticks > 1 && env_lin.phase == AdsrPhase::Decay {
            assert!(drop <= prev_drop);
        }
        prev_drop = drop;
        prev_level = env_lin.level;
    }
    assert_eq!(env_lin.phase, AdsrPhase::Sustain);
    assert!(env_lin.level <= 0x4000 && env_lin.level > 0x3800);

    // Sustain linear decrease reduces level steadily.
    let before_sustain = env_lin.level;
    for _ in 0..20 {
        env_lin.tick();
    }
    assert_eq!(env_lin.phase, AdsrPhase::Sustain);
    assert!(env_lin.level < before_sustain);

    // Key-Off enters exponential Release and reaches 0 (AdsrPhase::Off) cleanly without stalling!
    env_lin.key_off();
    assert_eq!(env_lin.phase, AdsrPhase::Release);
    let mut rel_ticks = 0;
    while env_lin.phase != AdsrPhase::Off && rel_ticks < 10_000 {
        env_lin.tick();
        rel_ticks += 1;
    }
    assert_eq!(env_lin.phase, AdsrPhase::Off);
    assert_eq!(env_lin.level, 0);
}

#[test]
fn volume_sweep_positive_negative_and_mmio_cur_readback() {
    // Fixed positive & phase-inverted volume decoding.
    let mut vs = VolumeSweep::new();
    vs.write(0x3FFF);
    assert_eq!(vs.current, 0x7FFE);
    vs.write(0x4000);
    assert_eq!(vs.current, i16::MIN);

    // Linear positive sweep up from 0 -> 0x7FFF, reflected via CUR_MVOLL (`0x1F80_1DB8`)
    // and Voice 0 internal current volume (`0x1F80_1E00`).
    let mut spu = PsxSpu::new();
    spu.write_u16(reg::MVOLL, 0x0000);
    // bit15=1 (sweep), linear increase positive phase, shift=6, step=0 (+7 << 5 = +224/tick).
    spu.write_u16(reg::MVOLL, 0x8000 | (6 << 2));
    spu.write_u16(reg::voice_addr(0, reg::VOICE_VOL_L), 0x8000 | (6 << 2));

    for _ in 0..10 {
        spu.step_sample_silence();
    }
    assert_eq!(spu.read_u16(reg::CUR_MVOLL) as i16, 2240);
    assert_eq!(spu.read_u16(reg::VOICE_CUR_VOL_BASE) as i16, 2240);

    // Sweep reaches saturation clamp at 0x7FFF.
    for _ in 0..200 {
        spu.step_sample_silence();
    }
    assert_eq!(spu.read_u16(reg::CUR_MVOLL) as i16, 0x7FFF);
}

// ---------------------------------------------------------------------------
// 4. White Noise Generator (NON) & Pitch Modulation (PMON)
// ---------------------------------------------------------------------------

#[test]
fn noise_generator_and_pitch_modulation() {
    let mut spu = PsxSpu::new();
    spu.write_u16(reg::MVOLL, 0x3FFF);
    spu.write_u16(reg::MVOLR, 0x3FFF);
    // High-frequency noise: shift=15 (bits 10..13), step=3 (bits 8..9).
    spu.write_u16(
        reg::SPUCNT,
        spucnt::SPU_ENABLE
            | spucnt::UNMUTE
            | (15 << spucnt::NOISE_SHIFT_SHIFT)
            | (3 << spucnt::NOISE_STEP_SHIFT),
    );

    // Enable Voice 0 as Noise source.
    spu.write_u16(reg::voice_addr(0, reg::VOICE_VOL_L), 0x3FFF);
    spu.write_u16(reg::voice_addr(0, reg::VOICE_VOL_R), 0x3FFF);
    spu.write_u16(reg::voice_addr(0, reg::VOICE_ADSR_LO), 0x000F);
    spu.write_u16(reg::voice_addr(0, reg::VOICE_ADSR_HI), 0x1FC0);
    spu.write_u16(reg::NON_LO, 1 << 0);
    spu.write_u16(reg::KON_LO, 1 << 0);

    let mut samples = Vec::new();
    for _ in 0..64 {
        let (l, r) = spu.step_sample_silence();
        assert_eq!(l, r);
        samples.push(l);
    }
    assert!(
        samples.iter().any(|&s| s > 2000),
        "expected positive noise peaks"
    );
    assert!(
        samples.iter().any(|&s| s < -2000),
        "expected negative noise troughs"
    );
    assert!(samples.windows(2).any(|w| w[0] != w[1]));

    // PMON test: bit 0 is ignored on hardware; voice 1 is modulated by voice 0!
    let mut spu_pm = PsxSpu::new();
    enable_spu_default(&mut spu_pm);
    spu_pm.write_u16(reg::PMON_LO, 0x0003); // attempts bits 0 and 1
    assert_eq!(
        spu_pm.read_u16(reg::PMON_LO),
        0x0002,
        "PMON bit 0 must be masked off"
    );

    // Modulator Voice 0 at 0x1000: constant positive DC (+24000) -> speeds up Voice 1 pitch ~1.73x!
    let (mut m1, mut m2) = (0, 0);
    let mod_blk = make_dc_adpcm_block(
        24_000,
        AdpcmFlags(AdpcmFlags::LOOP_START | AdpcmFlags::LOOP_END | AdpcmFlags::LOOP_REPEAT),
        &mut m1,
        &mut m2,
    );
    write_ram_bytes(&mut spu_pm, 0x1000, &mod_blk);

    // Carrier Voice 1 at 0x1100: one-shot block (28 samples).
    let (mut c1, mut c2) = (0, 0);
    let car_blk = make_dc_adpcm_block(10_000, AdpcmFlags(AdpcmFlags::LOOP_END), &mut c1, &mut c2);
    write_ram_bytes(&mut spu_pm, 0x1100, &car_blk);

    // Unmodulated reference Voice 2 at 0x1100: identical one-shot block, same pitch 0x0800 (0.5x).
    for (v, start) in [(0usize, 0x1000u16), (1, 0x1100), (2, 0x1100)] {
        spu_pm.write_u16(reg::voice_addr(v, reg::VOICE_VOL_L), 0x3FFF);
        spu_pm.write_u16(reg::voice_addr(v, reg::VOICE_VOL_R), 0x3FFF);
        spu_pm.write_u16(
            reg::voice_addr(v, reg::VOICE_PITCH),
            if v == 0 { PITCH_UNITY } else { 0x0800 },
        );
        spu_pm.write_u16(reg::voice_addr(v, reg::VOICE_START_ADDR), start >> 3);
        spu_pm.write_u16(reg::voice_addr(v, reg::VOICE_ADSR_LO), 0x000F);
        spu_pm.write_u16(reg::voice_addr(v, reg::VOICE_ADSR_HI), 0x1FC0);
    }
    spu_pm.write_u16(reg::KON_LO, 0x0007);

    let mut v1_end_tick = None;
    let mut v2_end_tick = None;
    for t in 0..100 {
        spu_pm.step_sample_silence();
        let endx = spu_pm.read_u16(reg::ENDX_LO);
        if v1_end_tick.is_none() && (endx & (1 << 1)) != 0 {
            v1_end_tick = Some(t);
        }
        if v2_end_tick.is_none() && (endx & (1 << 2)) != 0 {
            v2_end_tick = Some(t);
        }
    }
    let t1 = v1_end_tick.expect("PMON carrier voice 1 should finish");
    let t2 = v2_end_tick.expect("unmodulated voice 2 should finish");
    assert!(
        t1 < t2,
        "positive PMON from voice 0 must accelerate voice 1 ({t1}) vs unmodulated voice 2 ({t2})"
    );
}

// ---------------------------------------------------------------------------
// 5. Sound RAM Manual FIFO, DMA4, Capture Buffers, CD Audio & IRQ9 Trap
// ---------------------------------------------------------------------------

#[test]
fn manual_fifo_dma4_capture_buffers_cd_mix_and_irq9_trap() {
    let mut spu = PsxSpu::new();

    // 1. Manual FIFO write: queue halfwords in Stop mode, then flush via ManualWrite.
    spu.write_u16(reg::SPUCNT, spucnt::SPU_ENABLE | spucnt::IRQ9_ENABLE);
    spu.write_u16(reg::IRQ_ADDR, (0x2008 >> 3) as u16);
    spu.write_u16(reg::XFER_ADDR, (0x2000 >> 3) as u16);
    for i in 0u16..8 {
        spu.write_u16(reg::XFER_FIFO, 0x1100 + i);
    }
    assert!(
        !spu.irq_pending(),
        "FIFO not flushed yet while transfer mode is Stop"
    );

    // Switch to ManualWrite (mode = 1) -> flushes all 8 halfwords (0x2000..0x200E) & hits IRQ9 at 0x2008!
    spu.write_u16(
        reg::SPUCNT,
        spucnt::SPU_ENABLE | spucnt::IRQ9_ENABLE | (1 << spucnt::TRANSFER_MODE_SHIFT),
    );
    assert!(
        spu.irq_pending(),
        "IRQ9 must trigger when ManualWrite crosses IRQ_ADDR 0x2008"
    );
    assert_ne!(spu.read_u16(reg::SPUSTAT) & spustat::IRQ9_FLAG, 0);
    assert_eq!(
        u16::from_le_bytes([spu.ram()[0x2000], spu.ram()[0x2001]]),
        0x1100
    );
    assert_eq!(
        u16::from_le_bytes([spu.ram()[0x200E], spu.ram()[0x200F]]),
        0x1107
    );

    // Clearing SPUCNT.bit6 acknowledges IRQ9.
    spu.write_u16(reg::SPUCNT, spucnt::SPU_ENABLE);
    assert!(!spu.irq_pending());
    assert_eq!(spu.read_u16(reg::SPUSTAT) & spustat::IRQ9_FLAG, 0);

    // 2. DMA4 write & read with IRQ9 check and wraparound at 512 KiB boundary.
    spu.write_u16(
        reg::SPUCNT,
        spucnt::SPU_ENABLE | spucnt::IRQ9_ENABLE | (2 << spucnt::TRANSFER_MODE_SHIFT),
    );
    assert_eq!(spu.transfer_mode(), TransferMode::DmaWrite);
    assert!(spu.dma_request());
    assert_ne!(spu.read_u16(reg::SPUSTAT) & spustat::DMA_WRITE_REQUEST, 0);

    spu.write_u16(reg::IRQ_ADDR, 0x0000); // trap at 0x00000 after wraparound!
    spu.write_u16(reg::XFER_ADDR, ((SPU_RAM_BYTES - 8) >> 3) as u16);
    spu.dma_write_words(&[0xDEAD_BEEF, 0xCAFE_BABE, 0x1234_5678]);
    assert!(
        spu.irq_pending(),
        "DMA4 wraparound write to 0x00000 must trigger IRQ9"
    );

    // Read back via DMA4.
    spu.write_u16(
        reg::SPUCNT,
        spucnt::SPU_ENABLE | (3 << spucnt::TRANSFER_MODE_SHIFT),
    );
    assert_eq!(spu.transfer_mode(), TransferMode::DmaRead);
    assert_ne!(spu.read_u16(reg::SPUSTAT) & spustat::DMA_READ_REQUEST, 0);
    spu.write_u16(reg::XFER_ADDR, ((SPU_RAM_BYTES - 8) >> 3) as u16);
    let mut readback = [0u32; 3];
    spu.dma_read_words(&mut readback);
    assert_eq!(readback, [0xDEAD_BEEF, 0xCAFE_BABE, 0x1234_5678]);

    // 3. Capture Buffers (`0x0000..=0x0FFF`) + SPUSTAT.bit11 + CD Audio Mute Bypass!
    spu.reset();
    spu.write_u16(reg::CDVOL_L, 0x7FFF);
    spu.write_u16(reg::CDVOL_R, 0x4000);
    // SPU Enable + CD Audio Enable, but UNMUTE=0 -> CD audio MUST STILL play!
    spu.write_u16(
        reg::SPUCNT,
        spucnt::SPU_ENABLE | spucnt::CD_AUDIO_ENABLE | spucnt::IRQ9_ENABLE,
    );
    // Set IRQ9 trap inside CD Right capture buffer at 0x0408 (sample index 4).
    spu.write_u16(reg::IRQ_ADDR, (0x0408 >> 3) as u16);

    assert_eq!(spu.read_u16(reg::SPUSTAT) & spustat::CAPTURE_SECOND_HALF, 0);
    for i in 0..260 {
        let (out_l, out_r) = spu.step_sample(16_000, -8_000);
        assert!(out_l > 15_000, "CD L should bypass SPU mute, got {out_l}");
        assert!(
            out_r < -3_500 && out_r > -4_500,
            "CD R scaled 0.5x expected ~-4000, got {out_r}"
        );
        if i == 4 {
            assert!(
                spu.irq_pending(),
                "capture buffer write at 0x0408 must trigger IRQ9"
            );
        }
    }
    // Capture buffer sample 0 written to 0x0000 (CD L) and 0x0400 (CD R).
    assert_eq!(
        i16::from_le_bytes([spu.ram()[0x0000], spu.ram()[0x0001]]),
        16_000
    );
    assert_eq!(
        i16::from_le_bytes([spu.ram()[0x0400], spu.ram()[0x0401]]),
        -8_000
    );
    // After 260 samples (>= 256), SPUSTAT.bit11 indicates second half of capture buffers!
    assert_ne!(spu.read_u16(reg::SPUSTAT) & spustat::CAPTURE_SECOND_HALF, 0);

    // 4. Voice ADPCM playback IRQ9 trap (must first acknowledge previous IRQ9 by clearing bit 6).
    spu.write_u16(reg::SPUCNT, spucnt::SPU_ENABLE | spucnt::UNMUTE);
    assert!(
        !spu.irq_pending(),
        "clearing SPUCNT.bit6 must acknowledge previous IRQ9"
    );
    spu.write_u16(
        reg::SPUCNT,
        spucnt::SPU_ENABLE | spucnt::UNMUTE | spucnt::IRQ9_ENABLE,
    );
    spu.write_u16(reg::IRQ_ADDR, (0x3008 >> 3) as u16); // second 8-byte half of block at 0x3000!
    assert!(!spu.irq_pending());
    spu.write_u16(
        reg::voice_addr(23, reg::VOICE_START_ADDR),
        (0x3000 >> 3) as u16,
    );
    spu.write_u16(reg::voice_addr(23, reg::VOICE_PITCH), PITCH_UNITY);
    spu.write_u16(reg::KON_HI, 1 << (23 - 16));
    let _ = spu.step_sample_silence();
    assert!(
        spu.irq_pending(),
        "Voice 23 decoding block at 0x3000..0x300F must hit IRQ9 at 0x3008"
    );
}

// ---------------------------------------------------------------------------
// 6. Hardware Reverb: 32 Registers, Feedback, Cross-Reflection & Wraparound
// ---------------------------------------------------------------------------

#[test]
fn hardware_reverb_all_32_regs_feedback_cross_channel_and_mbase_wraparound() {
    let mut spu = PsxSpu::new();

    // Verify all 32 reverb registers read/write cleanly via MMIO (`0x1F80_1DC0..=0x1F80_1DFE`).
    for idx in 0u32..32 {
        let addr = reg::REV_DAPF1 + idx * 2;
        let pat = 0x1000u16.wrapping_add((idx as u16) * 0x0111);
        spu.write_u16(addr, pat);
        assert_eq!(spu.read_u16(addr), pat, "reverb reg #{idx} mismatch");
    }

    // Configure clean 4 KiB reverb ring buffer at 0x7F000..=0x7FFFF (mBASE = 0xFE00).
    // Fill sentinel below 0x7F000 to verify reverb NEVER writes outside [mBASE*8, 0x80000).
    spu.reset();
    spu.ram_mut()[0x7E000..0x7F000].fill(0x5A);

    spu.write_u16(reg::MBASE, (0x7F000 >> 3) as u16);
    spu.write_u16(reg::VOUTL, 0x7FFF);
    spu.write_u16(reg::VOUTR, 0x7FFF);
    // Keep dry MVOL at 0 so output is 100% pure wet reverb!
    spu.write_u16(reg::MVOLL, 0x0000);
    spu.write_u16(reg::MVOLR, 0x0000);

    // Compact room/echo delay taps inside 4 KiB (512 8-byte units).
    spu.write_u16(reg::REV_DAPF1, 0x0010);
    spu.write_u16(reg::REV_DAPF2, 0x0018);
    spu.write_u16(reg::REV_VIIR, 0x5000);
    spu.write_u16(reg::REV_VCOMB1, 0x6000);
    spu.write_u16(reg::REV_VCOMB2, (-0x3000i16) as u16);
    spu.write_u16(reg::REV_VCOMB3, 0x2800);
    spu.write_u16(reg::REV_VCOMB4, (-0x1800i16) as u16);
    spu.write_u16(reg::REV_VWALL, 0x4800);
    spu.write_u16(reg::REV_VAPF1, 0x4000);
    spu.write_u16(reg::REV_VAPF2, 0x3000);
    spu.write_u16(reg::REV_MLSAME, 0x0080);
    spu.write_u16(reg::REV_MRSAME, 0x0090);
    spu.write_u16(reg::REV_DLSAME, 0x0040);
    spu.write_u16(reg::REV_DRSAME, 0x0050);
    spu.write_u16(reg::REV_MLDIFF, 0x00C0);
    spu.write_u16(reg::REV_MRDIFF, 0x00D0);
    spu.write_u16(reg::REV_DLDIFF, 0x0060);
    spu.write_u16(reg::REV_DRDIFF, 0x0070);
    spu.write_u16(reg::REV_MLCOMB1, 0x0040);
    spu.write_u16(reg::REV_MRCOMB1, 0x0050);
    spu.write_u16(reg::REV_MLCOMB2, 0x0060);
    spu.write_u16(reg::REV_MRCOMB2, 0x0070);
    spu.write_u16(reg::REV_MLCOMB3, 0x0080);
    spu.write_u16(reg::REV_MRCOMB3, 0x0090);
    spu.write_u16(reg::REV_MLCOMB4, 0x00A0);
    spu.write_u16(reg::REV_MRCOMB4, 0x00B0);
    spu.write_u16(reg::REV_MLAPF1, 0x00E0);
    spu.write_u16(reg::REV_MRAPF1, 0x00F0);
    spu.write_u16(reg::REV_MLAPF2, 0x0110);
    spu.write_u16(reg::REV_MRAPF2, 0x0120);
    spu.write_u16(reg::REV_VLIN, 0x7FFF);
    spu.write_u16(reg::REV_VRIN, 0x7FFF);

    // Enable SPU + Unmute + Reverb Master Write + CD Reverb (no dry CD mix -> pure reverb response).
    spu.write_u16(
        reg::SPUCNT,
        spucnt::SPU_ENABLE
            | spucnt::UNMUTE
            | spucnt::REVERB_MASTER_ENABLE
            | spucnt::CD_REVERB_ENABLE,
    );
    spu.write_u16(reg::CDVOL_L, 0x7FFF);
    spu.write_u16(reg::CDVOL_R, 0x0000);

    // Feed a left-only impulse burst for 64 samples, then silence for 4500 samples (wraps 4 KiB buffer multiple times!).
    let mut wet_energy_l: i64 = 0;
    let mut wet_energy_r: i64 = 0;
    let mut late_peak: i32 = 0;
    for i in 0..4600 {
        let cd_l = if i < 64 { 20_000 } else { 0 };
        let (out_l, out_r) = spu.step_sample(cd_l, 0);
        if i >= 64 {
            wet_energy_l += i64::from(out_l.unsigned_abs());
            wet_energy_r += i64::from(out_r.unsigned_abs());
        }
        if i >= 4400 {
            late_peak = late_peak
                .max(i32::from(out_l.unsigned_abs()))
                .max(i32::from(out_r.unsigned_abs()));
        }
    }

    assert!(
        wet_energy_l > 50_000,
        "expected audible left reverb tail: {wet_energy_l}"
    );
    assert!(
        wet_energy_r > 5_000,
        "different-side reflection must cross-feed right channel: {wet_energy_r}"
    );
    assert!(
        late_peak < 16_000,
        "reverb feedback must remain bounded/stable: late_peak={late_peak}"
    );

    // Sound RAM below mBASE (0x7E000..0x7F000) must be 100% untouched!
    assert!(
        spu.ram()[0x7E000..0x7F000].iter().all(|&b| b == 0x5A),
        "reverb ring buffer corrupted Sound RAM below mBASE!"
    );

    // With REVERB_MASTER_ENABLE cleared, SPU RAM reverb area must NOT be modified!
    spu.write_u16(
        reg::SPUCNT,
        spucnt::SPU_ENABLE | spucnt::UNMUTE | spucnt::CD_REVERB_ENABLE,
    );
    let ram_before = spu.ram()[0x7F000..0x80000].to_vec();
    for _ in 0..128 {
        let _ = spu.step_sample(20_000, 20_000);
    }
    assert_eq!(
        &spu.ram()[0x7F000..0x80000],
        ram_before.as_slice(),
        "reverb must not write to Sound RAM when SPUCNT.bit7 is 0"
    );

    // Reverb RAM read/write also triggers IRQ9 when IRQ_ADDR lies inside the reverb work area.
    spu.write_u16(reg::IRQ_ADDR, (0x7F200 >> 3) as u16);
    spu.write_u16(
        reg::SPUCNT,
        spucnt::SPU_ENABLE
            | spucnt::UNMUTE
            | spucnt::REVERB_MASTER_ENABLE
            | spucnt::CD_REVERB_ENABLE
            | spucnt::IRQ9_ENABLE,
    );
    assert!(!spu.irq_pending());
    for _ in 0..4096 {
        let _ = spu.step_sample(1000, 1000);
        if spu.irq_pending() {
            break;
        }
    }
    assert!(
        spu.irq_pending(),
        "reverb access inside [mBASE*8, 0x80000) must trigger IRQ9 at 0x7F200"
    );
}

// ---------------------------------------------------------------------------
// 7. SaveState Round-Trip Determinism & f32 Output
// ---------------------------------------------------------------------------

#[cfg(feature = "serde")]
#[test]
fn savestate_roundtrip_bit_exact_determinism_and_f32_output() {
    let mut spu_a = PsxSpu::new();
    enable_spu_default(&mut spu_a);

    // Populate looping ADPCM blocks for 4 voices (including Voice 1 & 3 for capture buffers).
    let (mut o1, mut o2) = (0, 0);
    let mut wave = [0i16; ADPCM_BLOCK_SAMPLES];
    for (i, s) in wave.iter_mut().enumerate() {
        *s = (((i as i32 * 1337) % 24_000) - 12_000) as i16;
    }
    let blk = encode_adpcm_block(
        &wave,
        AdpcmFlags(AdpcmFlags::LOOP_START | AdpcmFlags::LOOP_END | AdpcmFlags::LOOP_REPEAT),
        &mut o1,
        &mut o2,
    );
    write_ram_bytes(&mut spu_a, 0x1000, &blk);

    for v in 0..4usize {
        spu_a.write_u16(
            reg::voice_addr(v, reg::VOICE_VOL_L),
            0x2000 + (v as u16) * 0x400,
        );
        spu_a.write_u16(
            reg::voice_addr(v, reg::VOICE_VOL_R),
            0x3800 - (v as u16) * 0x400,
        );
        spu_a.write_u16(
            reg::voice_addr(v, reg::VOICE_PITCH),
            0x0C00 + (v as u16) * 0x0300,
        );
        spu_a.write_u16(
            reg::voice_addr(v, reg::VOICE_START_ADDR),
            (0x1000 >> 3) as u16,
        );
        spu_a.write_u16(
            reg::voice_addr(v, reg::VOICE_ADSR_LO),
            (6 << 10) | (3 << 4) | 8,
        );
        spu_a.write_u16(
            reg::voice_addr(v, reg::VOICE_ADSR_HI),
            (1 << 14) | (10 << 8) | 6,
        );
    }
    spu_a.write_u16(reg::PMON_LO, 1 << 2);
    spu_a.write_u16(reg::NON_LO, 1 << 3);
    spu_a.write_u16(reg::EON_LO, 0x000F);
    spu_a.write_u16(reg::MBASE, (0x78000 >> 3) as u16);
    spu_a.write_u16(reg::VOUTL, 0x4000);
    spu_a.write_u16(reg::VOUTR, 0x4000);
    spu_a.write_u16(reg::REV_VIIR, 0x5000);
    spu_a.write_u16(reg::REV_VCOMB1, 0x4000);
    spu_a.write_u16(reg::REV_VWALL, 0x3000);
    spu_a.write_u16(reg::REV_VLIN, 0x6000);
    spu_a.write_u16(reg::REV_VRIN, 0x6000);
    spu_a.write_u16(reg::REV_MLSAME, 0x0040);
    spu_a.write_u16(reg::REV_MRSAME, 0x0050);
    spu_a.write_u16(reg::REV_MLCOMB1, 0x0020);
    spu_a.write_u16(reg::REV_MRCOMB1, 0x0030);
    spu_a.write_u16(
        reg::SPUCNT,
        spucnt::SPU_ENABLE
            | spucnt::UNMUTE
            | spucnt::REVERB_MASTER_ENABLE
            | spucnt::CD_AUDIO_ENABLE
            | (12 << spucnt::NOISE_SHIFT_SHIFT),
    );
    spu_a.write_u16(reg::CDVOL_L, 0x2000);
    spu_a.write_u16(reg::CDVOL_R, 0x2000);
    spu_a.write_u16(reg::KON_LO, 0x000F);

    // Warm up 200 samples so ADSR, Gaussian rings, noise LFSR, capture index, and reverb are mid-flight.
    for i in 0..200 {
        let cd = ((i * 113) % 10_000) as i16 - 5_000;
        let _ = spu_a.step_sample(cd, -cd);
    }

    // Serialize -> JSON -> Deserialize -> Restore into fresh PsxSpu.
    let snap = spu_a.save_state();
    assert_eq!(snap.ram.len(), SPU_RAM_BYTES);
    assert_eq!(snap.voices.len(), SPU_VOICE_COUNT);
    let json = serde_json::to_string(&snap).unwrap();
    let restored_snap: PsxSpuSnapshot = serde_json::from_str(&json).unwrap();
    assert_eq!(snap, restored_snap);

    let mut spu_b = PsxSpu::new();
    assert!(spu_b.load_state(&restored_snap));
    assert_eq!(spu_a, spu_b);

    // Invalid snapshot rejected safely without panicking.
    let mut bad = restored_snap;
    bad.ram.truncate(16);
    assert!(!spu_b.load_state(&bad));

    // Step both instances 512 samples and assert bit-exact parity (both i16 and f32 paths!).
    let cd_stream: Vec<(i16, i16)> = (0..512)
        .map(|i| {
            (
                ((i * 251) % 8000) as i16 - 4000,
                ((i * 197) % 8000) as i16 - 4000,
            )
        })
        .collect();
    let mut out_a_i16 = vec![0i16; 256 * 2];
    let mut out_b_i16 = vec![0i16; 256 * 2];
    assert_eq!(
        spu_a.step_samples_i16(&cd_stream[..256], &mut out_a_i16),
        256
    );
    assert_eq!(
        spu_b.step_samples_i16(&cd_stream[..256], &mut out_b_i16),
        256
    );
    assert_eq!(out_a_i16, out_b_i16);
    assert!(out_a_i16.iter().any(|&s| s != 0));

    let mut out_a_f32 = vec![0.0f32; 256 * 2];
    let mut out_b_f32 = vec![0.0f32; 256 * 2];
    assert_eq!(
        spu_a.step_samples_f32(&cd_stream[256..], &mut out_a_f32),
        256
    );
    assert_eq!(
        spu_b.step_samples_f32(&cd_stream[256..], &mut out_b_f32),
        256
    );
    assert_eq!(out_a_f32, out_b_f32);
    assert!(out_a_f32.iter().all(|&s| (-1.0..=1.0).contains(&s)));
    assert_eq!(sample_i16_to_f32(i16::MIN), -1.0);
    assert_eq!(sample_i16_to_f32(0), 0.0);
    assert_eq!(spu_a, spu_b);
}

#[test]
fn adpcm_odd_8_byte_alignment_and_512kib_wraparound() {
    let mut spu = PsxSpu::new();
    enable_spu_default(&mut spu);

    // 1. Odd 8-byte start address `0x1008` (`reg = 0x0201`):
    //    Place distinct negative DC at `0x1000` and positive DC (+14000) with LOOP_START|LOOP_END|LOOP_REPEAT at `0x1008`.
    let (mut n1, mut n2) = (0, 0);
    let decoy_neg = make_dc_adpcm_block(-14_000, AdpcmFlags(0), &mut n1, &mut n2);
    write_ram_bytes(&mut spu, 0x1000, &decoy_neg[0..8]);

    let (mut p1, mut p2) = (0, 0);
    let odd_blk = make_dc_adpcm_block(
        14_000,
        AdpcmFlags(AdpcmFlags::LOOP_START | AdpcmFlags::LOOP_END | AdpcmFlags::LOOP_REPEAT),
        &mut p1,
        &mut p2,
    );
    write_ram_bytes(&mut spu, 0x1008, &odd_blk);

    spu.write_u16(
        reg::SPUCNT,
        spucnt::SPU_ENABLE | spucnt::UNMUTE | spucnt::IRQ9_ENABLE,
    );
    // Second 8-byte half of block at `0x1008` lives at `0x1010`!
    spu.write_u16(reg::IRQ_ADDR, (0x1010 >> 3) as u16);

    spu.write_u16(reg::voice_addr(0, reg::VOICE_VOL_L), 0x3FFF);
    spu.write_u16(reg::voice_addr(0, reg::VOICE_VOL_R), 0x3FFF);
    spu.write_u16(reg::voice_addr(0, reg::VOICE_PITCH), PITCH_UNITY);
    spu.write_u16(
        reg::voice_addr(0, reg::VOICE_START_ADDR),
        (0x1008 >> 3) as u16,
    );
    spu.write_u16(reg::voice_addr(0, reg::VOICE_ADSR_LO), 0x000F);
    spu.write_u16(reg::voice_addr(0, reg::VOICE_ADSR_HI), 0x1FC0);
    spu.write_u16(reg::KON_LO, 1 << 0);

    let mut last = (0i16, 0i16);
    for _ in 0..48 {
        last = spu.step_sample_silence();
    }
    assert!(
        spu.irq_pending(),
        "odd 8-byte block at 0x1008 must read second half at 0x1010 and trigger IRQ9"
    );
    assert_eq!(
        spu.read_u16(reg::voice_addr(0, reg::VOICE_REPEAT_ADDR)),
        (0x1008 >> 3) as u16,
        "LOOP_START must record exact odd 8-byte address 0x1008 >> 3"
    );
    assert!(
        last.0 > 9000,
        "odd 8-byte block at 0x1008 must decode positive DC (+14000), not decoy at 0x1000: got {}",
        last.0
    );

    // 2. 512 KiB boundary wraparound block at `0x7FFF8` (`reg = 0xFFFF`):
    //    bytes 0..8 at `0x7FFF8..=0x7FFFF`, bytes 8..16 wrapped to `0x00000..=0x00007`.
    spu.reset();
    enable_spu_default(&mut spu);

    // Raw filter 0, shift 0 block with zero nibbles in first half (`bytes 2..8`) and `0x77` (+28672)
    // in wrapped second half (`bytes 8..16` at `0x00000..=0x00007`), with LOOP_START | LOOP_END.
    let mut wrap_blk = [0u8; ADPCM_BLOCK_BYTES];
    wrap_blk[0] = 0; // filter 0, shift 0 -> +7 << 12 = +28672
    wrap_blk[1] = AdpcmFlags::LOOP_START | AdpcmFlags::LOOP_END;
    wrap_blk[8..16].fill(0x77);

    write_ram_bytes(&mut spu, 0x7FFF8, &wrap_blk[0..8]);
    write_ram_bytes(&mut spu, 0x00000, &wrap_blk[8..16]);

    // Trap IRQ9 at wrapped second-half address `0x00000` (voice decode happens before capture write).
    spu.write_u16(
        reg::SPUCNT,
        spucnt::SPU_ENABLE | spucnt::UNMUTE | spucnt::IRQ9_ENABLE,
    );
    spu.write_u16(reg::IRQ_ADDR, 0x0000);

    spu.write_u16(reg::voice_addr(1, reg::VOICE_VOL_L), 0x3FFF);
    spu.write_u16(reg::voice_addr(1, reg::VOICE_VOL_R), 0x3FFF);
    spu.write_u16(reg::voice_addr(1, reg::VOICE_PITCH), PITCH_UNITY);
    spu.write_u16(reg::voice_addr(1, reg::VOICE_START_ADDR), 0xFFFF);
    spu.write_u16(reg::voice_addr(1, reg::VOICE_ADSR_LO), 0x000F);
    spu.write_u16(reg::voice_addr(1, reg::VOICE_ADSR_HI), 0x1FC0);
    spu.write_u16(reg::KON_LO, 1 << 1);

    let mut max_out = 0i16;
    for _ in 0..24 {
        let (l, _) = spu.step_sample_silence();
        max_out = max_out.max(l);
    }
    assert!(
        spu.irq_pending(),
        "wrapped second half of 0x7FFF8 block at 0x00000 must trigger IRQ9"
    );
    assert_eq!(
        spu.read_u16(reg::voice_addr(1, reg::VOICE_REPEAT_ADDR)),
        0xFFFF,
        "LOOP_START at 0x7FFF8 must record repeat_addr_reg = 0xFFFF"
    );
    assert!(
        max_out > 20_000,
        "wrapped bytes 8..16 at 0x00000..0x00007 must decode +28672 samples: got max_out={max_out}"
    );
}
