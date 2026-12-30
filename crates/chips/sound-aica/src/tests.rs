// SPDX-License-Identifier: MIT
//! Comprehensive clean-room unit tests for `wasmulator-sound-aica`:
//! - Deterministic `no_std` LUTs (dB-to-linear, send levels, pan gains)
//! - 64-channel PCM16, PCM8, Yamaha 4-bit ADPCM, streaming ADPCM, LFSR noise, looping & one-shot
//! - Global `KYONB` + `KYONEX` triggering, monitor readback (`MSLC`/`LP`/`SGC`/`EG`/`CA`)
//! - Pitch/octave (`OCT`/`FNS`) fixed-point phase accumulator with linear interpolation
//! - 5-stage ADSR EG (`AR`/`D1R`/`D2R`/`RR`/`DL`/`KRS`/`LPSLNK`/`TL`)
//! - Per-channel LFO (`LFORE`/`LFOF`/`PLFOWS`/`PLFOS`/`ALFOWS`/`ALFOS`)
//! - Resonant 2-pole low-pass filter (`Q`/`FLV0..FLV4`/`FAR`/`FD1R`/`FD2R`/`FRR`) & bit-clean bypass
//! - 128-step programmable DSP (`COEF`/`MADRS`/`MPRO`/`TEMP`/`MEMS`/`MIXS`/`EFREG`/`EXTS`,
//!   `PACK`/`UNPACK`, `NOFL`, passthrough/gain/echo)
//! - Reused `Arm7Tdmi` @ `2.8224 MHz`, `ARM_RESET`, Wave RAM mirroring, SH-4 page cache invalidation,
//!   and end-to-end ARM7 FIQ delivery via `SCIEB`/`SCIPD`/`SCIRE`/`SCILV0..2`/`INT_REQ`/`INT_CLR`
//! - 3 Timers (`TIMA`/`TIMB`/`TIMC`), SH-4 `MCIEB`/`MCIPD`/`MCIRE` (`sh4_irq_pending`)
//! - Dreamcast RTC (`0x0071_0000..=0x0071_000F`) write-enable, manual & 44.1 kHz auto-increment
//! - Guest-only `serde` SaveState round-trip (`postcard` & `serde_json`) + `post_load_restore`

use alloc::vec::Vec;

use crate::*;

// ---- ARMv4 Instruction Encoding Helpers for Clean-Room ARM7DI Tests ----

const fn arm_mov_imm(rd: u32, rot: u32, imm8: u32) -> u32 {
    0xE3A0_0000 | ((rd & 0xF) << 12) | ((rot & 0xF) << 8) | (imm8 & 0xFF)
}

const fn arm_orr_imm(rd: u32, rn: u32, rot: u32, imm8: u32) -> u32 {
    0xE380_0000 | ((rn & 0xF) << 16) | ((rd & 0xF) << 12) | ((rot & 0xF) << 8) | (imm8 & 0xFF)
}

const fn arm_add_imm(rd: u32, rn: u32, rot: u32, imm8: u32) -> u32 {
    0xE280_0000 | ((rn & 0xF) << 16) | ((rd & 0xF) << 12) | ((rot & 0xF) << 8) | (imm8 & 0xFF)
}

const fn arm_str_imm(rd: u32, rn: u32, off12: u32) -> u32 {
    0xE580_0000 | ((rn & 0xF) << 16) | ((rd & 0xF) << 12) | (off12 & 0xFFF)
}

const fn arm_ldr_imm(rd: u32, rn: u32, off12: u32) -> u32 {
    0xE590_0000 | ((rn & 0xF) << 16) | ((rd & 0xF) << 12) | (off12 & 0xFFF)
}

const fn arm_b(pc: u32, target: u32) -> u32 {
    let diff = target.wrapping_sub(pc.wrapping_add(8)) as i32;
    0xEA00_0000 | (((diff >> 2) as u32) & 0x00FF_FFFF)
}

const fn arm_msr_cpsr_c_imm(imm8: u32) -> u32 {
    0xE321_F000 | (imm8 & 0xFF)
}

const ARM_SUBS_PC_LR_4: u32 = 0xE25E_F004;

/// Helper to configure a basic PCM channel with flat/open filter and instant attack.
#[allow(clippy::too_many_arguments)]
fn setup_channel(
    aica: &mut Aica,
    ch: usize,
    sa: u32,
    lsa: u16,
    lea: u16,
    pcms: u8,
    looping: bool,
    disdl: u8,
    dipan: u8,
) {
    let ctrl = (1u32 << 14) // KYONB
        | ((looping as u32) << 9)
        | (u32::from(pcms & 3) << 7)
        | ((sa >> 16) & 0x7F);
    aica.sh4_write_reg_u32(reg::channel_reg(ch, reg::CH_PLAY_CTRL), ctrl);
    aica.sh4_write_reg_u32(reg::channel_reg(ch, reg::CH_SA_LO), sa & 0xFFFF);
    aica.sh4_write_reg_u32(reg::channel_reg(ch, reg::CH_LSA), u32::from(lsa));
    aica.sh4_write_reg_u32(reg::channel_reg(ch, reg::CH_LEA), u32::from(lea));
    // AR = 31 (instant attack), D1R = 0, D2R = 0
    aica.sh4_write_reg_u32(reg::channel_reg(ch, reg::CH_ADSR1), 31);
    // KRS = 15 (off), DL = 0, RR = 31
    aica.sh4_write_reg_u32(reg::channel_reg(ch, reg::CH_ADSR2), (15 << 10) | 31);
    // OCT = 0, FNS = 0 (1:1 44.1 kHz playback)
    aica.sh4_write_reg_u32(reg::channel_reg(ch, reg::CH_PITCH), 0);
    // Direct send & pan
    aica.sh4_write_reg_u32(
        reg::channel_reg(ch, reg::CH_VOL_PAN),
        (u32::from(disdl & 0xF) << 8) | u32::from(dipan & 0x1F),
    );
    // TL = 0, Q = 0
    aica.sh4_write_reg_u32(reg::channel_reg(ch, reg::CH_TL_Q), 0);
}

fn trigger_kyonex(aica: &mut Aica, ch: usize) {
    let cur = aica.sh4_read_reg_u32(reg::channel_reg(ch, reg::CH_PLAY_CTRL));
    aica.sh4_write_reg_u32(reg::channel_reg(ch, reg::CH_PLAY_CTRL), cur | (1 << 15));
}

#[test]
fn luts_and_pan_gains_are_exact_and_monotonic() {
    assert_eq!(DB_TO_LINEAR_LUT[0], 32768);
    assert_eq!(DB_TO_LINEAR_LUT[64], 16384);
    assert_eq!(DB_TO_LINEAR_LUT[128], 8192);
    assert_eq!(DB_TO_LINEAR_LUT[192], 4096);
    assert_eq!(DB_TO_LINEAR_LUT[1023], 0);
    for i in 1..DB_TO_LINEAR_LUT.len() {
        assert!(DB_TO_LINEAR_LUT[i] <= DB_TO_LINEAR_LUT[i - 1]);
    }

    assert_eq!(SEND_LEVEL_LUT[0], 0);
    assert_eq!(SEND_LEVEL_LUT[15], 32768);
    assert_eq!(SEND_LEVEL_LUT[13], 16384);

    assert_eq!(pan_gains(0x00), (32768, 32768));
    assert_eq!(pan_gains(0x10), (32768, 32768));
    assert_eq!(pan_gains(0x1F), (32768, 0)); // Hard Left
    assert_eq!(pan_gains(0x0F), (0, 32768)); // Hard Right
}

#[test]
fn pcm16_bit_clean_pan_mono_and_64_channel_kyonex() {
    let mut aica = Aica::new();
    // Enable full master volume (MVOL = 15)
    aica.sh4_write_reg_u32(reg::COMMON_CTRL, 0x000F);

    let samples: [i16; 6] = [1000, -2500, 12345, -16000, 32000, -32768];
    for (i, &s) in samples.iter().enumerate() {
        aica.sh4_write_ram_u16((i * 2) as u32, s as u16);
    }

    // Channel 0: PCM16 one-shot, center pan, full direct send, open filter
    setup_channel(&mut aica, 0, 0, 0, samples.len() as u16, 0, false, 15, 0x00);
    trigger_kyonex(&mut aica, 0);

    for &expected in &samples {
        let (l, r) = aica.step_sample_i16();
        assert_eq!((l, r), (expected, expected));
    }
    // After one-shot ends, channel is inactive and outputs silence.
    assert_eq!(aica.step_sample_i16(), (0, 0));

    // Monitor readback: LP flag must be set after reaching LEA and clear on read.
    aica.sh4_write_reg_u32(reg::MSLC, 0);
    let mon1 = aica.sh4_read_reg_u16(reg::MONITOR_EG);
    assert_ne!(mon1 & (1 << 15), 0, "LP flag expected set after end");
    let mon2 = aica.sh4_read_reg_u16(reg::MONITOR_EG);
    assert_eq!(mon2 & (1 << 15), 0, "LP flag must clear on read");

    // Test stereo panning + MONO downmix + 64th channel (index 63) + simultaneous KYONEX!
    aica.sh4_write_ram_u16(0x100, 8000u16);
    aica.sh4_write_ram_u16(0x102, 8000u16);
    aica.sh4_write_ram_u16(0x200, 4000u16);
    aica.sh4_write_ram_u16(0x202, 4000u16);

    // Ch 0 hard left (+8000 L, 0 R), Ch 63 hard right (0 L, +4000 R)
    setup_channel(&mut aica, 0, 0x100, 0, 2, 0, true, 15, 0x1F);
    setup_channel(&mut aica, 63, 0x200, 0, 2, 0, true, 15, 0x0F);
    // Single KYONEX on ch 63 starts BOTH ch 0 and ch 63!
    trigger_kyonex(&mut aica, 63);

    assert_eq!(aica.step_sample_i16(), (8000, 4000));

    // Enable MONO (bit 15 of 0x2800): (8000 + 4000) / 2 = 6000 on both L and R.
    aica.sh4_write_reg_u32(reg::COMMON_CTRL, (1 << 15) | 0x000F);
    assert_eq!(aica.step_sample_i16(), (6000, 6000));

    // Verify KYONEX while ch 0 has KYONB=1 does NOT reset ch 0's playback phase,
    // and clearing ch 63 KYONB=0 releases only ch 63.
    aica.sh4_write_reg_u32(reg::COMMON_CTRL, 0x000F);
    let ch63_ctrl = aica.sh4_read_reg_u32(reg::channel_reg(63, reg::CH_PLAY_CTRL)) & !(1 << 14);
    aica.sh4_write_reg_u32(
        reg::channel_reg(63, reg::CH_PLAY_CTRL),
        ch63_ctrl | (1 << 15),
    );
    for _ in 0..32 {
        let _ = aica.step_sample_i16();
    }
    let (l, r) = aica.step_sample_i16();
    assert_eq!(l, 8000);
    assert_eq!(r, 0);
}

#[test]
fn pcm8_looping_monitor_ca_and_noise_source() {
    let mut aica = Aica::new();
    aica.sh4_write_reg_u32(reg::COMMON_CTRL, 0x000F);

    let pcm8: [i8; 6] = [10, 20, 30, 40, -50, -60];
    for (i, &s) in pcm8.iter().enumerate() {
        aica.sh4_write_ram_u8(0x400 + i as u32, s as u8);
    }

    // Channel 5: PCM8, loop LSA=2, LEA=6 -> plays 0,1,2,3,4,5, 2,3,4,5, ...
    setup_channel(&mut aica, 5, 0x400, 2, 6, 1, true, 15, 0x00);
    trigger_kyonex(&mut aica, 5);

    let expected_seq: [i16; 10] = [
        10 << 8,
        20 << 8,
        30 << 8,
        40 << 8,
        -50 << 8,
        -60 << 8,
        30 << 8,
        40 << 8,
        -50 << 8,
        -60 << 8,
    ];
    for &exp in &expected_seq {
        let (l, r) = aica.step_sample_i16();
        assert_eq!((l, r), (exp, exp));
    }

    // Monitor channel 5: CA should be at index 2 (after 10 samples: 0..6 then 2..6 -> wrapped to 2)
    aica.sh4_write_reg_u32(reg::MSLC, 5 << 8);
    assert_eq!(aica.sh4_read_reg_u16(reg::MONITOR_CA), 2);
    assert_ne!(aica.sh4_read_reg_u16(reg::MONITOR_EG) & (1 << 15), 0);

    // Channel 6: SSCTL = 1 white noise source produces non-constant deterministic output.
    aica.reset();
    aica.sh4_write_reg_u32(reg::COMMON_CTRL, 0x000F);
    setup_channel(&mut aica, 6, 0, 0, 0, 0, false, 15, 0x00);
    let ctrl = aica.sh4_read_reg_u32(reg::channel_reg(6, reg::CH_PLAY_CTRL)) | (1 << 10);
    aica.sh4_write_reg_u32(reg::channel_reg(6, reg::CH_PLAY_CTRL), ctrl | (1 << 15));

    let mut noise = [0i16; 32];
    for slot in &mut noise {
        *slot = aica.step_sample_i16().0;
    }
    assert!(noise.iter().any(|&v| v > 1000));
    assert!(noise.iter().any(|&v| v < -1000));
    assert!(noise.windows(2).any(|w| w[0] != w[1]));
}

#[test]
fn pitch_octave_fns_and_linear_interpolation() {
    let mut aica = Aica::new();
    aica.sh4_write_reg_u32(reg::COMMON_CTRL, 0x000F);

    let wave: [i16; 8] = [0, 1000, 2000, 3000, 4000, 5000, 6000, 7000];
    for (i, &s) in wave.iter().enumerate() {
        aica.sh4_write_ram_u16((i * 2) as u32, s as u16);
    }

    // OCT = -1 (0xF in 4-bit two's complement), FNS = 0 -> exact 0.5x playback with linear interp.
    setup_channel(&mut aica, 1, 0, 0, 8, 0, false, 15, 0x00);
    aica.sh4_write_reg_u32(reg::channel_reg(1, reg::CH_PITCH), 0xF << 11);
    trigger_kyonex(&mut aica, 1);

    let mut half_speed = [0i16; 6];
    for slot in &mut half_speed {
        *slot = aica.step_sample_i16().0;
    }
    assert_eq!(half_speed, [0, 500, 1000, 1500, 2000, 2500]);

    // OCT = +1, FNS = 0 -> exact 2.0x speed (samples 0, 2, 4, 6).
    aica.reset();
    aica.sh4_write_reg_u32(reg::COMMON_CTRL, 0x000F);
    for (i, &s) in wave.iter().enumerate() {
        aica.sh4_write_ram_u16((i * 2) as u32, s as u16);
    }
    setup_channel(&mut aica, 2, 0, 0, 8, 0, false, 15, 0x00);
    aica.sh4_write_reg_u32(reg::channel_reg(2, reg::CH_PITCH), 1 << 11);
    trigger_kyonex(&mut aica, 2);

    assert_eq!(aica.step_sample_i16().0, 0);
    assert_eq!(aica.step_sample_i16().0, 2000);
    assert_eq!(aica.step_sample_i16().0, 4000);
    assert_eq!(aica.step_sample_i16().0, 6000);
    assert_eq!(aica.step_sample_i16().0, 0); // ended cleanly
}

#[test]
fn yamaha_adpcm_oneshot_looping_and_streaming() {
    // Build a smooth 64-sample triangle waveform starting at 0 (within ADPCM slew rate).
    let mut source = Vec::with_capacity(64);
    for i in 0..64i32 {
        let v = if i < 16 {
            i * 600
        } else if i < 48 {
            (32 - i) * 600
        } else {
            (i - 64) * 600
        };
        source.push(v as i16);
    }

    let encoded = encode_yamaha_adpcm(&source);
    let expected = decode_yamaha_adpcm(&encoded, source.len());

    // Confirm encoder tracks source waveform accurately.
    let max_err = source
        .iter()
        .zip(expected.iter())
        .map(|(&a, &b)| (i32::from(a) - i32::from(b)).abs())
        .max()
        .unwrap_or(0);
    assert!(
        max_err < 1200,
        "ADPCM reconstruction error too high: {max_err}"
    );

    // 1. One-shot PCMS = 2 must match decode_yamaha_adpcm bit-for-bit!
    let mut aica = Aica::new();
    aica.sh4_write_reg_u32(reg::COMMON_CTRL, 0x000F);
    aica.sh4_write_ram_slice(0x1000, &encoded);
    setup_channel(
        &mut aica,
        0,
        0x1000,
        0,
        source.len() as u16,
        2,
        false,
        15,
        0x00,
    );
    trigger_kyonex(&mut aica, 0);

    for (i, &exp) in expected.iter().enumerate() {
        let (l, _) = aica.step_sample_i16();
        assert_eq!(l, exp, "ADPCM mismatch at sample {i}");
    }
    assert_eq!(aica.step_sample_i16().0, 0);

    // 2. Looped PCMS = 2 (LSA = 4, LEA = 20): loop iteration 2 must equal loop iteration 1 bit-for-bit!
    aica.reset();
    aica.sh4_write_reg_u32(reg::COMMON_CTRL, 0x000F);
    aica.sh4_write_ram_slice(0x1000, &encoded);
    setup_channel(&mut aica, 0, 0x1000, 4, 20, 2, true, 15, 0x00);
    trigger_kyonex(&mut aica, 0);

    let mut out = Vec::with_capacity(36);
    for _ in 0..36 {
        out.push(aica.step_sample_i16().0);
    }
    assert_eq!(
        &out[4..20],
        &out[20..36],
        "PCMS=2 loop must restore LSA predictor state"
    );

    // 3. Streaming PCMS = 3 (LPCTL = 1, LSA = 0, LEA = 16): preserves running predictor across wrap.
    aica.reset();
    aica.sh4_write_reg_u32(reg::COMMON_CTRL, 0x000F);
    // All positive step nibbles (0x04) so step & sample keep climbing across ring wrap.
    let stream_bytes = [0x44u8; 8]; // 16 nibbles of +4
    aica.sh4_write_ram_slice(0x2000, &stream_bytes);
    setup_channel(&mut aica, 0, 0x2000, 0, 16, 3, true, 15, 0x00);
    trigger_kyonex(&mut aica, 0);

    let mut s_out = Vec::with_capacity(20);
    for _ in 0..20 {
        s_out.push(aica.step_sample_i16().0);
    }
    // Sample 16 (after wrap) must continue from sample 15's high predictor, NOT reset back near 0!
    assert!(
        s_out[16] >= s_out[15],
        "PCMS=3 streaming must preserve predictor across wrap"
    );
    assert!(s_out[16] > s_out[0] * 10);
}

#[test]
fn adsr_envelope_lpslnk_krs_and_tl() {
    let mut aica = Aica::new();
    aica.sh4_write_reg_u32(reg::COMMON_CTRL, 0x000F);

    // Constant +16000 DC PCM16 waveform (32 samples looped).
    for i in 0..32u32 {
        aica.sh4_write_ram_u16(i * 2, 16000u16);
    }

    // Channel 0: slow attack (AR=22), D1R=24, DL=16 (atten 512 -> ~1/256), D2R=0, RR=26, LPSLNK=1, LSA=12
    setup_channel(&mut aica, 0, 0, 12, 32, 0, true, 15, 0x00);
    aica.sh4_write_reg_u32(
        reg::channel_reg(0, reg::CH_ADSR1),
        (24 << 6) | 22, // D2R=0, D1R=24, AR=22
    );
    aica.sh4_write_reg_u32(
        reg::channel_reg(0, reg::CH_ADSR2),
        (1 << 14) | (15 << 10) | (8 << 5) | 26, // LPSLNK=1, KRS=15, DL=8 (atten=256), RR=26
    );
    trigger_kyonex(&mut aica, 0);

    // Check Attack phase rises monotonically.
    aica.sh4_write_reg_u32(reg::MSLC, 0);
    let mut prev = -1i16;
    let mut saw_attack = false;
    let mut saw_decay1 = false;
    let mut saw_decay2 = false;
    for _ in 0..4000 {
        let s = aica.step_sample_i16().0;
        let sgc = (aica.sh4_read_reg_u16(reg::MONITOR_EG) >> 13) & 3;
        if sgc == 0 {
            saw_attack = true;
            assert!(s >= prev, "Attack amplitude must be non-decreasing");
            prev = s;
        } else if sgc == 1 {
            saw_decay1 = true;
        } else if sgc == 2 {
            saw_decay2 = true;
            break;
        }
    }
    assert!(saw_attack && saw_decay1 && saw_decay2);
    let sustain_sample = aica.step_sample_i16().0;
    // DL = 8 -> attenuation = 8 << 5 = 256 -> 2^(-256/64) = 1/16 -> 16000 / 16 = 1000.
    assert!(
        (i32::from(sustain_sample) - 1000).abs() <= 80,
        "Expected sustain near 1000, got {sustain_sample}"
    );

    // Key-Off: enters Release (SGC=3) and decays cleanly to silence + inactive.
    let ctrl_off = aica.sh4_read_reg_u32(reg::channel_reg(0, reg::CH_PLAY_CTRL)) & !(1 << 14);
    aica.sh4_write_reg_u32(reg::channel_reg(0, reg::CH_PLAY_CTRL), ctrl_off | (1 << 15));
    assert_eq!((aica.sh4_read_reg_u16(reg::MONITOR_EG) >> 13) & 3, 3);
    for _ in 0..4000 {
        let _ = aica.step_sample_i16();
    }
    assert!(!aica.core.channels[0].active);
    assert_eq!(aica.step_sample_i16().0, 0);

    // Verify TL attenuation: TL = 16 -> 16 << 2 = 64 -> exact -6 dB (half of 16000 = 8000).
    setup_channel(&mut aica, 1, 0, 0, 32, 0, true, 15, 0x00);
    aica.sh4_write_reg_u32(reg::channel_reg(1, reg::CH_TL_Q), 16 << 8);
    trigger_kyonex(&mut aica, 1);
    assert_eq!(aica.step_sample_i16().0, 8000);

    // Verify LPSLNK holds Attack (SGC = 0) at full volume until LSA is reached.
    aica.reset();
    aica.sh4_write_reg_u32(reg::COMMON_CTRL, 0x000F);
    for i in 0..32u32 {
        aica.sh4_write_ram_u16(i * 2, 10000u16);
    }
    setup_channel(&mut aica, 0, 0, 10, 32, 0, true, 15, 0x00);
    aica.sh4_write_reg_u32(reg::channel_reg(0, reg::CH_ADSR1), (20 << 6) | 31); // AR=31, D1R=20
    aica.sh4_write_reg_u32(
        reg::channel_reg(0, reg::CH_ADSR2),
        (1 << 14) | (15 << 10) | (16 << 5) | 31, // LPSLNK=1
    );
    trigger_kyonex(&mut aica, 0);
    aica.sh4_write_reg_u32(reg::MSLC, 0);
    for _ in 0..5 {
        let _ = aica.step_sample_i16();
        assert_eq!((aica.sh4_read_reg_u16(reg::MONITOR_EG) >> 13) & 3, 0);
    }
    for _ in 0..10 {
        let _ = aica.step_sample_i16();
    }
    assert_eq!((aica.sh4_read_reg_u16(reg::MONITOR_EG) >> 13) & 3, 1);

    // Verify KRS scales decay speed with octave (higher OCT decays faster when KRS = 10).
    let run_krs = |oct_bits: u32| -> i16 {
        let mut a = Aica::new();
        a.sh4_write_reg_u32(reg::COMMON_CTRL, 0x000F);
        for i in 0..32u32 {
            a.sh4_write_ram_u16(i * 2, 16000u16);
        }
        setup_channel(&mut a, 0, 0, 0, 32, 0, true, 15, 0x00);
        a.sh4_write_reg_u32(reg::channel_reg(0, reg::CH_ADSR1), (18 << 6) | 31);
        a.sh4_write_reg_u32(
            reg::channel_reg(0, reg::CH_ADSR2),
            (10 << 10) | (31 << 5) | 31,
        );
        a.sh4_write_reg_u32(reg::channel_reg(0, reg::CH_PITCH), oct_bits << 11);
        trigger_kyonex(&mut a, 0);
        let mut last = 0;
        for _ in 0..500 {
            last = a.step_sample_i16().0;
        }
        last
    };
    let low_oct_level = run_krs(0xC); // OCT = -4
    let high_oct_level = run_krs(0x4); // OCT = +4
    assert!(
        high_oct_level < low_oct_level,
        "Higher octave with KRS must decay faster: high={high_oct_level} low={low_oct_level}"
    );
}

#[test]
fn lfo_amplitude_and_pitch_modulation_all_waveforms() {
    // 1. Amplitude LFO across all 4 waveforms (Saw, Square, Triangle, Noise) + LFORE reset
    for ws in 0..4u32 {
        let mut aica = Aica::new();
        aica.sh4_write_reg_u32(reg::COMMON_CTRL, 0x000F);
        for i in 0..16u32 {
            aica.sh4_write_ram_u16(i * 2, 16000u16);
        }
        setup_channel(&mut aica, 0, 0, 0, 16, 0, true, 15, 0x00);
        // LFORE=0, LFOF=31 (fast), ALFOWS=ws, ALFOS=6
        aica.sh4_write_reg_u32(reg::channel_reg(0, reg::CH_LFO), (31 << 10) | (ws << 3) | 6);
        trigger_kyonex(&mut aica, 0);

        let mut min_v = i16::MAX;
        let mut max_v = i16::MIN;
        for _ in 0..300 {
            let v = aica.step_sample_i16().0;
            min_v = min_v.min(v);
            max_v = max_v.max(v);
        }
        assert!(
            max_v - min_v > 4000,
            "ALFO waveform {ws} should strongly modulate amplitude (min={min_v}, max={max_v})"
        );
    }

    // LFORE = 1 freezes LFO so output remains flat 16000.
    let mut aica = Aica::new();
    aica.sh4_write_reg_u32(reg::COMMON_CTRL, 0x000F);
    for i in 0..16u32 {
        aica.sh4_write_ram_u16(i * 2, 16000u16);
    }
    setup_channel(&mut aica, 0, 0, 0, 16, 0, true, 15, 0x00);
    aica.sh4_write_reg_u32(
        reg::channel_reg(0, reg::CH_LFO),
        (1 << 15) | (31 << 10) | (1 << 3) | 7,
    );
    trigger_kyonex(&mut aica, 0);
    for _ in 0..64 {
        assert_eq!(aica.step_sample_i16().0, 16000);
    }

    // 2. Pitch LFO alters sample advancement rate vs unmodulated playback.
    let mut a_ref = Aica::new();
    let mut a_mod = Aica::new();
    a_ref.sh4_write_reg_u32(reg::COMMON_CTRL, 0x000F);
    a_mod.sh4_write_reg_u32(reg::COMMON_CTRL, 0x000F);
    setup_channel(&mut a_ref, 0, 0, 0, 2000, 0, false, 15, 0x00);
    setup_channel(&mut a_mod, 0, 0, 0, 2000, 0, false, 15, 0x00);
    // Square pitch LFO (+127 during first half of cycle -> faster playback!)
    a_mod.sh4_write_reg_u32(
        reg::channel_reg(0, reg::CH_LFO),
        (30 << 10) | (1 << 8) | (7 << 5),
    );
    trigger_kyonex(&mut a_ref, 0);
    trigger_kyonex(&mut a_mod, 0);
    for _ in 0..100 {
        let _ = a_ref.step_sample_i16();
        let _ = a_mod.step_sample_i16();
    }
    assert!(
        a_mod.core.channels[0].sample_pos > a_ref.core.channels[0].sample_pos + 15,
        "Positive square pitch LFO should accelerate sample position"
    );
}

#[test]
fn resonant_lpf_bypass_attenuation_resonance_and_envelope() {
    // 1. Bit-clean bypass on Nyquist alternating square wave when Q=0 and FLV=0x1FFF.
    let mut aica = Aica::new();
    aica.sh4_write_reg_u32(reg::COMMON_CTRL, 0x000F);
    for i in 0..16u32 {
        let s: i16 = if (i & 1) == 0 { 20000 } else { -20000 };
        aica.sh4_write_ram_u16(i * 2, s as u16);
    }
    setup_channel(&mut aica, 0, 0, 0, 16, 0, true, 15, 0x00);
    trigger_kyonex(&mut aica, 0);
    for i in 0..16 {
        let exp: i16 = if (i & 1) == 0 { 20000 } else { -20000 };
        assert_eq!(aica.step_sample_i16().0, exp);
    }

    // 2. Low cutoff (FLV0..4 = 0x0400, Q = 0) heavily attenuates Nyquist while passing DC cleanly.
    let mut a_nyq = Aica::new();
    a_nyq.sh4_write_reg_u32(reg::COMMON_CTRL, 0x000F);
    for i in 0..16u32 {
        let s: i16 = if (i & 1) == 0 { 20000 } else { -20000 };
        a_nyq.sh4_write_ram_u16(i * 2, s as u16);
    }
    setup_channel(&mut a_nyq, 0, 0, 0, 16, 0, true, 15, 0x00);
    for flv_reg in [
        reg::CH_FLV0,
        reg::CH_FLV1,
        reg::CH_FLV2,
        reg::CH_FLV3,
        reg::CH_FLV4,
    ] {
        a_nyq.sh4_write_reg_u32(reg::channel_reg(0, flv_reg), 0x0400);
    }
    trigger_kyonex(&mut a_nyq, 0);
    let mut peak_nyq = 0i32;
    for _ in 0..200 {
        peak_nyq = peak_nyq.max(i32::from(a_nyq.step_sample_i16().0).abs());
    }
    assert!(
        peak_nyq < 500,
        "Low-pass filter must attenuate Nyquist strongly, got {peak_nyq}"
    );

    // DC signal through same low cutoff converges smoothly near +20000.
    let mut a_dc = Aica::new();
    a_dc.sh4_write_reg_u32(reg::COMMON_CTRL, 0x000F);
    for i in 0..16u32 {
        a_dc.sh4_write_ram_u16(i * 2, 20000u16);
    }
    setup_channel(&mut a_dc, 0, 0, 0, 16, 0, true, 15, 0x00);
    for flv_reg in [
        reg::CH_FLV0,
        reg::CH_FLV1,
        reg::CH_FLV2,
        reg::CH_FLV3,
        reg::CH_FLV4,
    ] {
        a_dc.sh4_write_reg_u32(reg::channel_reg(0, flv_reg), 0x0400);
    }
    trigger_kyonex(&mut a_dc, 0);
    let mut dc_out = 0i16;
    for _ in 0..800 {
        dc_out = a_dc.step_sample_i16().0;
    }
    assert!(
        (i32::from(dc_out) - 20000).abs() < 400,
        "LPF DC unity gain check failed: {dc_out}"
    );

    // 3. Resonance Q = 28 produces measurable resonant overshoot on a step input vs Q = 0,
    //    and remains unconditionally stable even at extreme Q = 31, FLV = 0x1FF7.
    let measure_step_peak = |q_val: u32, flv_val: u32| -> i32 {
        let mut a = Aica::new();
        a.sh4_write_reg_u32(reg::COMMON_CTRL, 0x000F);
        for i in 0..16u32 {
            a.sh4_write_ram_u16(i * 2, 8000u16);
        }
        setup_channel(&mut a, 0, 0, 0, 16, 0, true, 15, 0x00);
        a.sh4_write_reg_u32(reg::channel_reg(0, reg::CH_TL_Q), q_val);
        for flv_reg in [
            reg::CH_FLV0,
            reg::CH_FLV1,
            reg::CH_FLV2,
            reg::CH_FLV3,
            reg::CH_FLV4,
        ] {
            a.sh4_write_reg_u32(reg::channel_reg(0, flv_reg), flv_val);
        }
        trigger_kyonex(&mut a, 0);
        let mut peak = 0i32;
        for _ in 0..300 {
            let v = i32::from(a.step_sample_i16().0);
            peak = peak.max(v);
        }
        peak
    };
    let peak_q0 = measure_step_peak(0, 0x1000);
    let peak_q28 = measure_step_peak(28, 0x1000);
    assert!(
        peak_q28 > peak_q0 + 2000,
        "High Q should produce resonant step overshoot (q0={peak_q0}, q28={peak_q28})"
    );
    let peak_extreme = measure_step_peak(31, 0x1FF7);
    assert!(peak_extreme > 0 && peak_extreme <= 32767);

    // 4. Filter envelope sweep (FLV0=0x0200 -> FLV1=0x1C00 with FAR=24) brightens output.
    let mut a_env = Aica::new();
    a_env.sh4_write_reg_u32(reg::COMMON_CTRL, 0x000F);
    for i in 0..16u32 {
        let s: i16 = if (i & 2) == 0 { 16000 } else { -16000 }; // ~11 kHz square wave
        a_env.sh4_write_ram_u16(i * 2, s as u16);
    }
    setup_channel(&mut a_env, 0, 0, 0, 16, 0, true, 15, 0x00);
    a_env.sh4_write_reg_u32(reg::channel_reg(0, reg::CH_FLV0), 0x0200);
    a_env.sh4_write_reg_u32(reg::channel_reg(0, reg::CH_FLV1), 0x1C00);
    a_env.sh4_write_reg_u32(reg::channel_reg(0, reg::CH_FLV2), 0x1C00);
    a_env.sh4_write_reg_u32(reg::channel_reg(0, reg::CH_FLV3), 0x1C00);
    a_env.sh4_write_reg_u32(reg::channel_reg(0, reg::CH_FAR_FD1R), 24 << 8);
    trigger_kyonex(&mut a_env, 0);

    let mut early_energy = 0i64;
    for _ in 0..64 {
        early_energy += i64::from(a_env.step_sample_i16().0).abs();
    }
    for _ in 0..600 {
        let _ = a_env.step_sample_i16();
    }
    let mut late_energy = 0i64;
    for _ in 0..64 {
        late_energy += i64::from(a_env.step_sample_i16().0).abs();
    }
    assert!(
        late_energy > early_energy * 4,
        "Upward filter envelope sweep must increase high-frequency energy"
    );
}

#[test]
fn dsp_encoding_float_pack_passthrough_gain_echo_and_cdda() {
    // 1. DspOp encode/decode bit-exact round-trip
    let op = DspOp {
        tra: 0x55,
        twt: true,
        twa: 0x2A,
        xsel: true,
        ysel: 2,
        ira: 0x27,
        iwt: true,
        iwa: 0x15,
        table: true,
        mwt: true,
        mrd: true,
        ewt: true,
        ewa: 0x0B,
        adrl: true,
        frcl: true,
        shift: 3,
        yrl: true,
        negb: true,
        zero: true,
        bsel: true,
        nofl: true,
        masa: 0x33,
        adreb: true,
        nxadr: true,
    };
    assert_eq!(DspOp::decode(op.encode()), op);

    // 2. 16-bit AICA float PACK / UNPACK round-trip accuracy
    assert_eq!(pack_aica_float(0), 0);
    assert_eq!(unpack_aica_float(0), 0);
    for &val in &[
        1, -1, 512, -512, 0x12_3400, -0x12_3400, 0x70_0000, -0x70_0000,
    ] {
        let packed = pack_aica_float(val);
        let unpacked = unpack_aica_float(packed);
        let tol = (val.abs() >> 10).max(2);
        assert!(
            (val - unpacked).abs() <= tol,
            "PACK/UNPACK mismatch for {val:#x}: got {unpacked:#x} (packed={packed:#06x})"
        );
    }

    // 3. DSP Passthrough & 0.5x Gain via MIXS[0] -> COEF -> EFREG[0] -> EFSDL[0]
    let mut aica = Aica::new();
    aica.sh4_write_reg_u32(reg::COMMON_CTRL, 0x000F);
    for i in 0..8u32 {
        aica.sh4_write_ram_u16(i * 2, 12000u16);
    }
    // Channel 0: dry muted (DISDL = 0), sends full signal to DSP MIXS[0] (ISEL = 0, IMXL = 15)
    setup_channel(&mut aica, 0, 0, 0, 8, 0, true, 0, 0x00);
    aica.sh4_write_reg_u32(reg::channel_reg(0, reg::CH_DSP_SEND), 15 << 4);
    // EFREG[0] output level = 15, pan = center
    aica.sh4_write_reg_u32(reg::EF_MIX_BASE, 15 << 8);

    // Program MPRO via MMIO:
    // Step 0: ACC = MIXS[0] * COEF[0] (COEF[0] = +2048 = 0.5)
    // Step 1: EFREG[0] = (ACC << 1) >> 8 -> exact 1.0x passthrough!
    aica.sh4_write_reg_u32(reg::DSP_COEF_BASE, u32::from(encode_dsp_coef(2048)));
    let step0 = DspOp {
        xsel: true,
        ysel: 1,
        ira: 0x20, // MIXS[0]
        zero: true,
        ..DspOp::default()
    }
    .encode();
    let step1 = DspOp {
        shift: 1, // clamp(ACC << 1)
        ewt: true,
        ewa: 0,
        ..DspOp::default()
    }
    .encode();
    for (w, &val) in step0.iter().enumerate() {
        aica.sh4_write_reg_u32(reg::DSP_MPRO_BASE + (w as u32) * 4, u32::from(val));
    }
    for (w, &val) in step1.iter().enumerate() {
        aica.sh4_write_reg_u32(reg::DSP_MPRO_BASE + 16 + (w as u32) * 4, u32::from(val));
    }

    trigger_kyonex(&mut aica, 0);
    assert_eq!(aica.step_sample_i16(), (12000, 12000));
    assert_eq!(aica.sh4_read_reg_u16(reg::DSP_EFREG_BASE) as i16, 12000);

    // Halve COEF[0] to +1024 (0.25 * 2x shift = 0.5x) -> output halves to 6000!
    aica.sh4_write_reg_u32(reg::DSP_COEF_BASE, u32::from(encode_dsp_coef(1024)));
    assert_eq!(aica.step_sample_i16(), (6000, 6000));

    // 4. Wave RAM Echo Delay DSP program (10-sample delay, testing both NOFL=1 and NOFL=0 float!)
    for nofl in [true, false] {
        let mut echo = Aica::new();
        echo.sh4_write_reg_u32(reg::COMMON_CTRL, 0x000F);
        // Impulse at sample 0 = +16000, followed by zeros.
        echo.sh4_write_ram_u16(0, 16000u16);
        setup_channel(&mut echo, 0, 0, 0, 32, 0, false, 0, 0x00);
        echo.sh4_write_reg_u32(reg::channel_reg(0, reg::CH_DSP_SEND), 15 << 4);
        echo.sh4_write_reg_u32(reg::EF_MIX_BASE, 15 << 8);

        // Ring buffer at RBP = 0x100 (0x80000 in Wave RAM), RBL = 0 (8K samples).
        echo.sh4_write_reg_u32(reg::DSP_RING, 0x0100);
        echo.sh4_write_reg_u32(reg::DSP_MADRS_BASE, 0); // write offset 0
        echo.sh4_write_reg_u32(reg::DSP_MADRS_BASE + 4, 10); // read offset +10 samples delayed
        echo.sh4_write_reg_u32(reg::DSP_COEF_BASE, u32::from(encode_dsp_coef(2048)));
        echo.sh4_write_reg_u32(reg::DSP_COEF_BASE + 12, u32::from(encode_dsp_coef(2048)));

        // Step 0: ACC = MIXS[0] * 0.5
        echo.core.dsp.set_op(
            0,
            DspOp {
                xsel: true,
                ysel: 1,
                ira: 0x20,
                zero: true,
                ..DspOp::default()
            },
        );
        // Step 1: Write ACC<<1 to Wave RAM (MASA=0), Read Wave RAM (MASA=1, 10 samples ago)
        echo.core.dsp.set_op(
            1,
            DspOp {
                shift: 1,
                mwt: true,
                masa: 0,
                nofl,
                ..DspOp::default()
            },
        );
        echo.core.dsp.set_op(
            2,
            DspOp {
                mrd: true,
                iwt: true,
                iwa: 0,
                masa: 1,
                nofl,
                ..DspOp::default()
            },
        );
        // Step 3: ACC = MEMS[0] * 0.5
        echo.core.dsp.set_op(
            3,
            DspOp {
                xsel: true,
                ysel: 1,
                ira: 0x00, // MEMS[0]
                zero: true,
                ..DspOp::default()
            },
        );
        // Step 4: EFREG[0] = (ACC << 1) >> 8
        echo.core.dsp.set_op(
            4,
            DspOp {
                shift: 1,
                ewt: true,
                ewa: 0,
                ..DspOp::default()
            },
        );

        trigger_kyonex(&mut echo, 0);

        let mut samples = [0i16; 15];
        for slot in &mut samples {
            *slot = echo.step_sample_i16().0;
        }
        // Samples 0..10 must be silent; sample 10 must output the delayed +16000 impulse!
        for (i, &s) in samples.iter().enumerate().take(10) {
            assert_eq!(s, 0, "nofl={nofl}: expected 0 before delay at sample {i}");
        }
        assert!(
            (i32::from(samples[10]) - 16000).abs() <= 16,
            "nofl={nofl}: expected delayed impulse near 16000 at sample 10, got {}",
            samples[10]
        );
        assert_eq!(samples[11], 0);
    }

    // 5. External CD-DA EXTS[0..2] mixing via EFSDL[16..18] / EFPAN[16..18]
    let mut cdda = Aica::new();
    cdda.sh4_write_reg_u32(reg::COMMON_CTRL, 0x000F);
    cdda.sh4_write_reg_u32(reg::EF_MIX_BASE + 16 * 4, (15 << 8) | 0x1F); // EXTS[0] hard left
    cdda.sh4_write_reg_u32(reg::EF_MIX_BASE + 17 * 4, (15 << 8) | 0x0F); // EXTS[1] hard right
    cdda.set_cdda_input(7000, -9000);
    assert_eq!(cdda.step_sample_i16(), (7000, -9000));
    assert_eq!(cdda.sh4_read_reg_u16(reg::DSP_EXTS_BASE) as i16, 7000);
    assert_eq!(cdda.sh4_read_reg_u16(reg::DSP_EXTS_BASE + 4) as i16, -9000);
}

#[test]
fn arm7_bus_reset_mirror_cache_invalidation_and_fiq_handler() {
    let mut aica = Aica::new();
    assert!(aica.arm_in_reset());

    // 1. Load ARM7 program via SH-4 Wave RAM window (`0x0080_0000`):
    //    0x00: MOV R0, #0x0080_0000
    //    0x04: ORR R0, R0, #0x2800        ; R0 = 0x0080_2800 (COMMON_CTRL)
    //    0x08: MOV R2, #0x0F              ; MVOL = 15
    //    0x0C: STR R2, [R0, #0]           ; write AICA COMMON_CTRL = 0x0F
    //    0x10: MOV R1, #0x1000            ; R1 = 0x1000 (Wave RAM scratch)
    //    0x14: MOV R3, #0x11              ; patched later by SH-4 to #0x22!
    //    0x18: STR R3, [R1, #0]           ; Wave RAM[0x1000] = R3
    //    0x1C: B 0x14                     ; tight loop (populates DecodedBlockCache!)
    let prog = [
        arm_mov_imm(0, 8, 0x80),
        arm_orr_imm(0, 0, 12, 0x28),
        arm_mov_imm(2, 0, 0x0F),
        arm_str_imm(2, 0, 0),
        arm_mov_imm(1, 12, 0x10),
        arm_mov_imm(3, 0, 0x11),
        arm_str_imm(3, 1, 0),
        arm_b(0x1C, 0x14),
    ];
    for (i, &insn) in prog.iter().enumerate() {
        aica.sh4_write_u32(reg::SH4_RAM_BASE + (i as u32) * 4, insn);
    }

    // While held in reset (`ARM_RESET = 1`), stepping samples must NOT execute ARM7.
    let _ = aica.step_sample_i16();
    assert_eq!(aica.sh4_read_ram_u32(0x1000), 0);
    assert_eq!(aica.sh4_read_reg_u32(reg::COMMON_CTRL), 0);

    // Release ARM_RESET (`1 -> 0`): resets ARM7 to PC = 0 and runs at 64 cycles/sample.
    aica.sh4_write_u32(reg::SH4_REG_BASE + reg::ARM_RESET, 0);
    assert!(!aica.arm_in_reset());
    assert_eq!(aica.arm().pc(), 0);

    for _ in 0..4 {
        let _ = aica.step_sample_i16();
    }
    assert_eq!(aica.sh4_read_reg_u32(reg::COMMON_CTRL), 0x000F);
    assert_eq!(aica.sh4_read_ram_u32(0x1000), 0x11);
    // Verify ARM7 Wave RAM 4x mirroring via BusArm peek32!
    assert_eq!(aica.core.peek32(0x0020_1000), 0x11);
    assert_eq!(aica.core.peek32(0x0060_1000), 0x11);

    // SH-4 overwrites cached instruction at 0x14 (`MOV R3, #0x11` -> `MOV R3, #0x22`):
    // automatic 4 KiB page invalidation ensures ARM7 executes the new opcode immediately!
    aica.sh4_write_ram_u32(0x14, arm_mov_imm(3, 0, 0x22));
    for _ in 0..2 {
        let _ = aica.step_sample_i16();
    }
    assert_eq!(
        aica.sh4_read_ram_u32(0x1000),
        0x22,
        "SH-4 Wave RAM write must invalidate ARM7 DecodedBlockCache page"
    );

    // 2. End-to-end ARM7 FIQ test via Timer A + SCIEB/SCIPD/SCIRE/SCILV0..2/INT_REQ/INT_CLR:
    aica.reset();
    // Vector table:
    //   0x00: B 0x40 (Reset -> main)
    //   0x1C: B 0x80 (FIQ   -> fiq_handler)
    aica.sh4_write_ram_u32(0x00, arm_b(0x00, 0x40));
    aica.sh4_write_ram_u32(0x1C, arm_b(0x1C, 0x80));

    // main @ 0x40:
    //   Enable FIQ (CPSR = SVC | I=1 | F=0 -> 0x93) and spin waiting for FIQ!
    let main_code = [arm_msr_cpsr_c_imm(0x93), arm_b(0x44, 0x44)];
    for (i, &insn) in main_code.iter().enumerate() {
        aica.sh4_write_ram_u32(0x40 + (i as u32) * 4, insn);
    }

    // fiq_handler @ 0x80 (uses banked FIQ registers R8..R12 cleanly!):
    //   R10 = 0x0080_2D00 (INT_REQ)
    //   R8  = [R10]                 ; read latched FIQ level (expect 5)
    //   R11 = 0x1000                ; Wave RAM output area
    //   [R11 + 4] = R8              ; record observed INT_REQ level
    //   R9  = [R11 + 8] + 1
    //   [R11 + 8] = R9              ; increment FIQ count
    //   R12 = 0x0080_2800
    //   R8  = 0x40 (1 << 6 = TIMA)
    //   [R12 + 0xA4] = R8           ; SCIRE = 1 << 6
    //   R8  = 1
    //   [R10 + 4] = R8              ; INT_CLR = 1 (clears FIQ before return!)
    //   SUBS PC, LR, #4             ; return from FIQ
    let fiq_code = [
        arm_mov_imm(10, 8, 0x80),      // R10 = 0x0080_0000
        arm_orr_imm(10, 10, 12, 0x2D), // R10 = 0x0080_2D00
        arm_ldr_imm(8, 10, 0),         // R8 = INT_REQ
        arm_mov_imm(11, 12, 0x10),     // R11 = 0x1000
        arm_str_imm(8, 11, 4),         // RAM[0x1004] = INT_REQ
        arm_ldr_imm(9, 11, 8),         // R9 = RAM[0x1008]
        arm_add_imm(9, 9, 0, 1),       // R9 += 1
        arm_str_imm(9, 11, 8),         // RAM[0x1008] = R9
        arm_mov_imm(12, 8, 0x80),      // R12 = 0x0080_0000
        arm_orr_imm(12, 12, 12, 0x28), // R12 = 0x0080_2800
        arm_mov_imm(8, 0, 1 << 6),     // R8 = 1 << 6 (TIMA)
        arm_str_imm(8, 12, 0xA4),      // SCIRE = 1 << 6
        arm_mov_imm(8, 0, 1),          // R8 = 1
        arm_str_imm(8, 10, 4),         // INT_CLR = 1
        ARM_SUBS_PC_LR_4,              // return from FIQ
    ];
    for (i, &insn) in fiq_code.iter().enumerate() {
        aica.sh4_write_ram_u32(0x80 + (i as u32) * 4, insn);
    }

    // Configure Timer A (bit 6) with SCILV priority level = 5 (bits 0 and 2 set -> 0b101 = 5),
    // TACTL = 0 (1 sample/tick), TIMA = 0xFE -> wraps on sample 2!
    aica.sh4_write_reg_u32(reg::SCILV0, 1 << irq_bit::TIMER_A);
    aica.sh4_write_reg_u32(reg::SCILV1, 0);
    aica.sh4_write_reg_u32(reg::SCILV2, 1 << irq_bit::TIMER_A);
    aica.sh4_write_reg_u32(reg::SCIEB, 1 << irq_bit::TIMER_A);
    aica.sh4_write_reg_u32(reg::TIMA, 0x00FE);
    aica.sh4_write_reg_u32(reg::ARM_RESET, 0);

    for _ in 0..4 {
        let _ = aica.step_sample_i16();
    }

    assert_eq!(
        aica.sh4_read_ram_u32(0x1004),
        5,
        "FIQ must observe SCILV priority level 5"
    );
    assert_eq!(
        aica.sh4_read_ram_u32(0x1008),
        1,
        "FIQ must fire exactly once (INT_CLR releases FIQ before SUBS PC, LR, #4)"
    );
    assert!(!aica.arm().fiq_line());
    assert_eq!(aica.sh4_read_reg_u32(reg::INT_REQ), 0);
}

#[test]
fn all_three_timers_and_sh4_intc() {
    let mut aica = Aica::new();

    // TIMA: TACTL=0 (1 sample/tick), init=0xFD -> overflows after 3 samples (bit 6).
    // TIMB: TBCTL=2 (4 samples/tick), init=0xFE -> overflows after 8 samples (bit 7).
    // TIMC: TCCTL=3 (8 samples/tick), init=0xFF -> overflows after 8 samples (bit 8).
    aica.sh4_write_reg_u32(reg::TIMA, 0x00FD);
    aica.sh4_write_reg_u32(reg::TIMB, (2 << 8) | 0xFE);
    aica.sh4_write_reg_u32(reg::TIMC, (3 << 8) | 0xFF);

    // Enable TIMA, TIMB, TIMC on SH-4 INTC (`MCIEB`).
    let timer_mask =
        (1u32 << irq_bit::TIMER_A) | (1u32 << irq_bit::TIMER_B) | (1u32 << irq_bit::TIMER_C);
    aica.sh4_write_reg_u32(reg::MCIEB, timer_mask);
    assert!(!aica.sh4_irq_pending());

    // After 2 samples: none overflowed yet.
    for _ in 0..2 {
        let _ = aica.step_sample_i16();
    }
    assert!(!aica.sh4_irq_pending());

    // Sample 3: TIMA wraps 0xFF -> 0x00 -> bit 6 pending!
    let _ = aica.step_sample_i16();
    assert!(aica.sh4_irq_pending());
    assert_ne!(
        aica.sh4_read_reg_u32(reg::MCIPD) & (1 << irq_bit::TIMER_A),
        0
    );
    assert_eq!(
        aica.sh4_read_reg_u32(reg::MCIPD) & (1 << irq_bit::TIMER_B),
        0
    );
    assert_eq!(
        aica.sh4_read_reg_u32(reg::MCIPD) & (1 << irq_bit::TIMER_C),
        0
    );

    // Clear TIMA via MCIRE (`0x28BC`).
    aica.sh4_write_reg_u32(reg::MCIRE, 1 << irq_bit::TIMER_A);
    assert!(!aica.sh4_irq_pending());

    // Samples 4..=7: TIMB & TIMC not yet wrapped.
    for _ in 0..4 {
        let _ = aica.step_sample_i16();
    }
    assert!(!aica.sh4_irq_pending());

    // Sample 8: BOTH TIMB (bit 7) and TIMC (bit 8) overflow!
    let _ = aica.step_sample_i16();
    assert!(aica.sh4_irq_pending());
    let mcipd = aica.sh4_read_reg_u32(reg::MCIPD);
    assert_ne!(mcipd & (1 << irq_bit::TIMER_B), 0);
    assert_ne!(mcipd & (1 << irq_bit::TIMER_C), 0);

    // Clear both + test CPU software interrupt (bit 5) via MCIPD write.
    aica.sh4_write_reg_u32(
        reg::MCIRE,
        (1 << irq_bit::TIMER_B) | (1 << irq_bit::TIMER_C),
    );
    assert!(!aica.sh4_irq_pending());
    aica.sh4_write_reg_u32(reg::MCIEB, 1 << irq_bit::CPU_SW);
    aica.sh4_write_reg_u32(reg::MCIPD, 1 << irq_bit::CPU_SW);
    assert!(aica.sh4_irq_pending());
    aica.sh4_write_reg_u32(reg::MCIRE, 1 << irq_bit::CPU_SW);
    assert!(!aica.sh4_irq_pending());
}

#[test]
fn rtc_write_enable_manual_and_sample_based_increment() {
    let mut aica = Aica::new();
    let def_hi = (DC_RTC_DEFAULT_SECONDS >> 16) & 0xFFFF;
    let def_lo = DC_RTC_DEFAULT_SECONDS & 0xFFFF;

    // Initialized to a valid post-1970 Dreamcast epoch (never underflows KOS rtc_unix_secs()!)
    const { assert!(DC_RTC_DEFAULT_SECONDS >= DC_RTC_UNIX_EPOCH_OFFSET) };
    assert_eq!(aica.sh4_read_u32(reg::RTC_HI), def_hi);
    assert_eq!(aica.sh4_read_u32(reg::RTC_LO), def_lo);
    let unix_secs = aica
        .core
        .rtc
        .seconds
        .checked_sub(DC_RTC_UNIX_EPOCH_OFFSET)
        .expect("default RTC must be >= 1970 Unix epoch");
    assert_eq!(unix_secs, 946_684_800); // 2000-01-01 00:00:00 UTC (year >= 2000)
    assert_eq!(
        DC_RTC_DEFAULT_SECONDS,
        DC_RTC_UNIX_EPOCH_OFFSET + 946_684_800
    );

    // Write-protected by default (`RTC_CTRL = 0`)
    assert_eq!(aica.sh4_read_u32(reg::RTC_CTRL), 0);
    aica.sh4_write_u32(reg::RTC_HI, 0x5E12);
    aica.sh4_write_u32(reg::RTC_LO, 0x3456);
    assert_eq!(aica.sh4_read_u32(reg::RTC_HI), def_hi);
    assert_eq!(aica.sh4_read_u32(reg::RTC_LO), def_lo);

    // Enable write-enable (`RTC_CTRL = 1`), write HI and LO, then re-lock.
    aica.sh4_write_u32(reg::RTC_CTRL, 1);
    assert_eq!(aica.sh4_read_u32(reg::RTC_CTRL), 1);
    aica.sh4_write_u32(reg::RTC_HI, 0x5E12);
    aica.sh4_write_u32(reg::RTC_LO, 0xFFFF);
    aica.sh4_write_u32(reg::RTC_CTRL, 0);
    assert_eq!(aica.sh4_read_u32(reg::RTC_HI), 0x5E12);
    assert_eq!(aica.sh4_read_u32(reg::RTC_LO), 0xFFFF);

    // Re-locked: writes must be ignored.
    aica.sh4_write_u32(reg::RTC_LO, 0x0001);
    assert_eq!(aica.sh4_read_u32(reg::RTC_LO), 0xFFFF);

    // Manual 1-second tick carries cleanly from LO `0xFFFF` into HI `0x5E13`.
    aica.tick_rtc_second();
    assert_eq!(aica.sh4_read_u32(reg::RTC_HI), 0x5E13);
    assert_eq!(aica.sh4_read_u32(reg::RTC_LO), 0x0000);

    // Automatic 44,100-sample second increment: 44,099 samples does NOT tick, 44,100th DOES!
    for _ in 0..(AICA_SAMPLE_RATE_HZ - 1) {
        let _ = aica.step_sample_i16();
    }
    assert_eq!(aica.sh4_read_u32(reg::RTC_LO), 0x0000);
    let _ = aica.step_sample_i16();
    assert_eq!(aica.sh4_read_u32(reg::RTC_LO), 0x0001);

    // Reset restores valid post-1970 default epoch (not 0 / 1950-01-01).
    aica.reset();
    assert_eq!(aica.core.rtc.seconds, DC_RTC_DEFAULT_SECONDS);
    assert_eq!(aica.sh4_read_u32(reg::RTC_HI), def_hi);
    assert_eq!(aica.sh4_read_u32(reg::RTC_LO), def_lo);
}

#[test]
fn channel_lpoff_bit5_bypasses_lpf_for_kos_arm7_driver() {
    // Reproduces the KOS ARM7 audio driver configuration:
    // FLV0..4 = 0 (minimum ~45 Hz cutoff) and reg +0x28 = 0x24 (LPOFF = 1 | Q = 4).
    let mut aica = Aica::new();
    aica.sh4_write_reg_u32(reg::COMMON_CTRL, 0x000F);

    // Alternating high-frequency square wave (+/- 16000) in Wave RAM
    for i in 0..32u32 {
        let s: i16 = if (i & 1) == 0 { 16000 } else { -16000 };
        aica.sh4_write_ram_u16(i * 2, s as u16);
    }

    setup_channel(&mut aica, 0, 0, 0, 32, 0, true, 15, 0x00);
    for flv_reg in [
        reg::CH_FLV0,
        reg::CH_FLV1,
        reg::CH_FLV2,
        reg::CH_FLV3,
        reg::CH_FLV4,
    ] {
        aica.sh4_write_reg_u32(reg::channel_reg(0, flv_reg), 0x0000);
    }
    // Write LPOFF (bit 5 = 0x20) | Q = 4 -> 0x0024
    aica.sh4_write_reg_u32(reg::channel_reg(0, reg::CH_TL_Q), 0x0024);
    assert_eq!(
        aica.sh4_read_reg_u16(reg::channel_reg(0, reg::CH_TL_Q)),
        0x0024,
        "LPOFF bit 5 must be preserved in +0x28 readback"
    );
    assert!(aica.core.channels[0].lpoff);
    assert_eq!(aica.core.channels[0].q, 4);

    // High-byte TL write must preserve LPOFF bit 5 & Q in low byte
    aica.sh4_write_reg_u8(reg::channel_reg(0, reg::CH_TL_Q) + 1, 0x00);
    assert_eq!(
        aica.sh4_read_reg_u16(reg::channel_reg(0, reg::CH_TL_Q)),
        0x0024
    );

    trigger_kyonex(&mut aica, 0);
    // With LPOFF = 1, audio bypasses the LPF bit-cleanly (0 dB attenuation instead of -52 dB!)
    for i in 0..32 {
        let exp: i16 = if (i & 1) == 0 { 16000 } else { -16000 };
        assert_eq!(
            aica.step_sample_i16().0,
            exp,
            "LPOFF=1 must bypass LPF bit-cleanly at sample {i}"
        );
    }

    // Clearing LPOFF (writing 0x0004: LPOFF = 0, Q = 4, FLV = 0) re-engages heavy LPF attenuation
    aica.sh4_write_reg_u32(reg::channel_reg(0, reg::CH_TL_Q), 0x0004);
    assert!(!aica.core.channels[0].lpoff);
    let mut peak_filtered = 0i32;
    for _ in 0..64 {
        peak_filtered = peak_filtered.max(i32::from(aica.step_sample_i16().0).abs());
    }
    assert!(
        peak_filtered < 1000,
        "LPOFF=0 with FLV=0 must engage low-pass filter, got peak={peak_filtered}"
    );
}

#[cfg(feature = "serde")]
#[test]
fn serde_savestate_roundtrip_postcard_and_json_with_bit_exact_continuation() {
    let mut aica = Aica::new();
    aica.sh4_write_reg_u32(reg::COMMON_CTRL, 0x000F);

    // Active ARM7 loop incrementing a counter in Wave RAM[0x1000].
    let prog = [
        arm_mov_imm(0, 12, 0x10), // R0 = 0x1000
        arm_ldr_imm(1, 0, 0),     // R1 = [0x1000]
        arm_add_imm(1, 1, 0, 1),  // R1 += 1
        arm_str_imm(1, 0, 0),     // [0x1000] = R1
        arm_b(0x10, 0x04),        // loop
    ];
    for (i, &insn) in prog.iter().enumerate() {
        aica.sh4_write_ram_u32((i as u32) * 4, insn);
    }
    aica.sh4_write_reg_u32(reg::ARM_RESET, 0);

    // Active ADPCM looped channel + active DSP passthrough + RTC + Timers.
    let pcm: [i16; 16] = [
        0, 3000, 6000, 9000, 12000, 9000, 6000, 3000, 0, -3000, -6000, -9000, -12000, -9000, -6000,
        -3000,
    ];
    let adpcm = encode_yamaha_adpcm(&pcm);
    aica.sh4_write_ram_slice(0x2000, &adpcm);
    setup_channel(&mut aica, 3, 0x2000, 0, 16, 2, true, 12, 0x14);
    aica.sh4_write_reg_u32(reg::channel_reg(3, reg::CH_DSP_SEND), 12 << 4);
    aica.sh4_write_reg_u32(reg::EF_MIX_BASE, 10 << 8);
    aica.sh4_write_reg_u32(reg::DSP_COEF_BASE, u32::from(encode_dsp_coef(2048)));
    aica.core.dsp.set_op(
        0,
        DspOp {
            xsel: true,
            ysel: 1,
            ira: 0x20,
            zero: true,
            ..DspOp::default()
        },
    );
    aica.core.dsp.set_op(
        1,
        DspOp {
            shift: 1,
            ewt: true,
            ewa: 0,
            ..DspOp::default()
        },
    );
    trigger_kyonex(&mut aica, 3);

    aica.sh4_write_reg_u32(reg::TIMA, (1 << 8) | 0xF0);
    aica.sh4_write_u32(reg::RTC_CTRL, 1);
    aica.sh4_write_u32(reg::RTC_HI, 0x1234);
    aica.sh4_write_u32(reg::RTC_LO, 0x5678);
    aica.sh4_write_u32(reg::RTC_CTRL, 0);

    // Warm up for 25 samples.
    for _ in 0..25 {
        let _ = aica.step_sample_i16();
    }
    assert!(aica.sh4_read_ram_u32(0x1000) > 10);

    // 1. postcard round-trip
    let bin = postcard::to_allocvec(&aica).expect("postcard serialize");
    let mut from_bin: Aica = postcard::from_bytes(&bin).expect("postcard deserialize");
    from_bin.post_load_restore();
    assert_eq!(from_bin, aica);
    assert_eq!(from_bin.wave_ram().len(), AICA_RAM_BYTES);

    // 2. serde_json round-trip
    let json = serde_json::to_string(&aica).expect("serde_json serialize");
    let mut from_json: Aica = serde_json::from_str(&json).expect("serde_json deserialize");
    from_json.post_load_restore();
    assert_eq!(from_json, aica);

    // 3. Bit-exact continuation across 128 samples for original, postcard, and JSON snapshots!
    let mut orig_out = alloc::vec![(0i16, 0i16); 128];
    let mut bin_out = alloc::vec![(0i16, 0i16); 128];
    let mut json_out = alloc::vec![(0i16, 0i16); 128];
    aica.step_samples_i16(&mut orig_out);
    from_bin.step_samples_i16(&mut bin_out);
    from_json.step_samples_i16(&mut json_out);

    assert_eq!(bin_out, orig_out);
    assert_eq!(json_out, orig_out);
    assert_eq!(from_bin, aica);
    assert_eq!(from_json, aica);

    // 4. Verify post_load_restore restores the 2 MiB Wave RAM invariant if truncated.
    from_bin.core.wave_ram.truncate(1024);
    from_bin.post_load_restore();
    assert_eq!(from_bin.wave_ram().len(), AICA_RAM_BYTES);
}
