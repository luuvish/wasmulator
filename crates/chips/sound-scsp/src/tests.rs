// SPDX-License-Identifier: MIT
//! Comprehensive clean-room unit tests for `wasmulator-sound-scsp` (Yamaha YMF292-F SCSP):
//! - Deterministic `no_std` LUTs (dB-to-linear, 3-bit & 4-bit send levels, pan gains)
//! - 512 KiB Sound RAM & SCSP registers 8/16/32-bit big-endian R/W + address mirroring
//! - 32-slot 16-bit BE & 8-bit signed PCM, `SBCTL`, LFSR noise, global `KYONEX`, monitor readback
//! - All 4 loop modes (`LPCTL`: Off / Normal / Reverse / Alternating) + reverse interpolation
//! - Pitch (`OCT`/`FNS`) with fixed-point linear interpolation
//! - Inter-slot FM Phase Modulation (`MDL`/`MDXSL`/`MDYSL`, 64-entry `SOUS` Sound Stack, `STWINH`,
//!   two-operator harmonic distortion & self-feedback)
//! - 4-stage ADSR EG (`AR`/`D1R`/`D2R`/`RR`/`DL`/`KRS`/`LPSLNK`/`EGHOLD`/`SDIR` bypass/`TL`)
//! - Pitch & Amplitude LFO (Saw / Square / Triangle / Noise + `LFORE`)
//! - CD-DA `EXTS` passthrough (idle DSP) + 128-step DSP echo/reverb microprogram (`NOFL` & float)
//! - 3 Timers (`TIMA`/`TIMB`/`TIMC`), M68k `SCILV0..2` IPL priority encoding, SH-2 SCU IRQ
//! - SCSP internal DMA (`DMEA`/`DRGA`/`DTLG`/`DEXE`/`DDIR`/`DGATE` + `DMA_END` IRQ)
//! - MIDI In/Out 4-byte FIFOs (`MIBUF`/`MOBUF`/`MOEMP`/`MOFUL`/`MIOVF`/`MIEMP`/`MIFUL`)
//! - `serde` SaveState round-trip (`postcard` & `serde_json`) + `post_load_restore`

use alloc::vec::Vec;

use crate::*;

/// Configure a basic PCM slot with instant attack (`AR = 31`) and no decay.
#[allow(clippy::too_many_arguments)]
fn setup_slot(
    scsp: &mut Scsp,
    slot: usize,
    sa: u32,
    lsa: u16,
    lea: u16,
    pcm8b: bool,
    lpctl: LoopMode,
    disdl: u8,
    dipan: u8,
) {
    let ctrl = (1u16 << 11) // KYONB
        | ((lpctl as u16) << 5)
        | ((pcm8b as u16) << 4)
        | (((sa >> 16) as u16) & 0x0F);
    scsp.write_reg_u16(reg::slot_reg(slot, reg::SLOT_CTRL), ctrl);
    scsp.write_reg_u16(reg::slot_reg(slot, reg::SLOT_SA_LO), (sa & 0xFFFF) as u16);
    scsp.write_reg_u16(reg::slot_reg(slot, reg::SLOT_LSA), lsa);
    scsp.write_reg_u16(reg::slot_reg(slot, reg::SLOT_LEA), lea);
    // AR = 31 (instant attack), EGHOLD = 0, D1R = 0, D2R = 0
    scsp.write_reg_u16(reg::slot_reg(slot, reg::SLOT_ADSR1), 31);
    // KRS = 15 (off), DL = 0, RR = 31
    scsp.write_reg_u16(reg::slot_reg(slot, reg::SLOT_ADSR2), (15 << 10) | 31);
    // STWINH = 0, SDIR = 0, TL = 0
    scsp.write_reg_u16(reg::slot_reg(slot, reg::SLOT_TL), 0);
    // MDL = 0
    scsp.write_reg_u16(reg::slot_reg(slot, reg::SLOT_FM), 0);
    // OCT = 0, FNS = 0 (1:1 44.1 kHz playback)
    scsp.write_reg_u16(reg::slot_reg(slot, reg::SLOT_PITCH), 0);
    // LFO off
    scsp.write_reg_u16(reg::slot_reg(slot, reg::SLOT_LFO), 0);
    // DSP send off
    scsp.write_reg_u16(reg::slot_reg(slot, reg::SLOT_DSP_SEND), 0);
    // Direct send & pan (preserve EFSDL/EFPAN = 0)
    scsp.write_reg_u16(
        reg::slot_reg(slot, reg::SLOT_VOL_PAN),
        (u16::from(disdl & 7) << 13) | (u16::from(dipan & 0x1F) << 8),
    );
}

fn trigger_kyonex(scsp: &mut Scsp, slot: usize) {
    let cur = scsp.read_reg_u16(reg::slot_reg(slot, reg::SLOT_CTRL));
    scsp.write_reg_u16(reg::slot_reg(slot, reg::SLOT_CTRL), cur | (1 << 12));
}

/// Deterministic integer approximation of a 256-sample full-scale sine wave (`i16`) using
/// a pure `no_std` Bhaskara I sine approximation (accurate to < 0.2%).
fn build_sine_table_256(amp: i32) -> [i16; 256] {
    let mut table = [0i16; 256];
    for (i, slot) in table.iter_mut().enumerate() {
        let half = i & 127;
        // Bhaskara I on [0, 128]: sin(pi * x / 128) ~= 4 * x * (128 - x) / (128^2 * 5/4 - x * (128 - x))
        let x = half as i64;
        let p = x * (128 - x);
        let num = 4 * p * i64::from(amp);
        let den = 20480 - p;
        let mag = (num / den) as i32;
        *slot = if i < 128 { mag as i16 } else { (-mag) as i16 };
    }
    table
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

    assert_eq!(SEND_LEVEL_3BIT_LUT[0], 0);
    assert_eq!(SEND_LEVEL_3BIT_LUT[6], 16384);
    assert_eq!(SEND_LEVEL_3BIT_LUT[7], 32768);

    assert_eq!(SEND_LEVEL_4BIT_LUT[0], 0);
    assert_eq!(SEND_LEVEL_4BIT_LUT[13], 16384);
    assert_eq!(SEND_LEVEL_4BIT_LUT[15], 32768);

    assert_eq!(pan_gains(0x00), (32768, 32768));
    assert_eq!(pan_gains(0x10), (32768, 32768));
    assert_eq!(pan_gains(0x1F), (32768, 0)); // Hard Left
    assert_eq!(pan_gains(0x0F), (0, 32768)); // Hard Right
}

#[test]
fn ram_and_reg_big_endian_8_16_32_and_mirroring() {
    let mut scsp = Scsp::new();
    assert_eq!(scsp.ram().len(), SCSP_RAM_BYTES);
    assert_eq!(SCSP_SAMPLE_RATE_HZ, 44_100);
    assert_eq!(SCSP_M68K_CLOCK_HZ, 11_289_600);

    // Big-endian 32-bit write to Sound RAM verified by 16-bit & 8-bit reads + 512 KiB mirror.
    scsp.write_u32(0x0001_2340, 0x1234_5678);
    assert_eq!(scsp.read_u8(0x0001_2340), 0x12);
    assert_eq!(scsp.read_u8(0x0001_2341), 0x34);
    assert_eq!(scsp.read_u8(0x0001_2342), 0x56);
    assert_eq!(scsp.read_u8(0x0001_2343), 0x78);
    assert_eq!(scsp.read_u16(0x0001_2340), 0x1234);
    assert_eq!(scsp.read_u16(0x0001_2342), 0x5678);
    // 512 KiB wrap mirror at +0x80000
    assert_eq!(scsp.read_u32(0x0009_2340), 0x1234_5678);

    // Slice write & read across end-of-RAM wrap boundary.
    scsp.write_ram_slice(0x0007_FFFE, &[0xAA, 0xBB, 0xCC, 0xDD]);
    let mut buf = [0u8; 4];
    scsp.read_ram_slice(0x0007_FFFE, &mut buf);
    assert_eq!(buf, [0xAA, 0xBB, 0xCC, 0xDD]);
    assert_eq!(scsp.read_ram_u16(0x0000_0000), 0xCCDD);

    // Big-endian 8/16/32-bit register writes via unified address space (0x100000..=0x100FFF).
    scsp.write_u16(reg::REG_BASE + reg::COMMON_CTRL, (1 << 9) | (1 << 8) | 0x0F);
    assert!(scsp.mem4mb);
    assert!(scsp.dac18b);
    assert_eq!(scsp.mvol, 0x0F);
    assert_eq!(scsp.read_u8(reg::REG_BASE + reg::COMMON_CTRL), 0x03); // high byte
    assert_eq!(scsp.read_u8(reg::REG_BASE + reg::COMMON_CTRL + 1), 0x0F); // low byte

    // 32-bit big-endian write spanning LSA (+0x04) and LEA (+0x06) on slot 3.
    scsp.write_u32(reg::REG_BASE + reg::slot_reg(3, reg::SLOT_LSA), 0x0010_0080);
    assert_eq!(scsp.slots[3].lsa, 0x0010);
    assert_eq!(scsp.slots[3].lea, 0x0080);
    assert_eq!(
        scsp.read_u32(reg::REG_BASE + reg::slot_reg(3, reg::SLOT_LSA)),
        0x0010_0080
    );

    // Byte write to high & low halves of a 16-bit register (slot 3 SA_LO).
    scsp.write_u8(reg::REG_BASE + reg::slot_reg(3, reg::SLOT_SA_LO), 0xAB);
    scsp.write_u8(reg::REG_BASE + reg::slot_reg(3, reg::SLOT_SA_LO) + 1, 0xCD);
    assert_eq!(scsp.slots[3].sa & 0xFFFF, 0xABCD);
}

#[test]
fn pcm16_be_pcm8_sbctl_noise_and_32_slot_kyonex() {
    let mut scsp = Scsp::new();
    scsp.write_reg_u16(reg::COMMON_CTRL, (1 << 9) | 0x000F); // MEM4MB + MVOL=15

    // 1. 16-bit big-endian signed PCM playback on slot 0 (bit-clean at 0 dB).
    let pcm16: [i16; 6] = [1000, -2500, 12345, -16000, 32000, -32768];
    for (i, &s) in pcm16.iter().enumerate() {
        scsp.write_ram_u16((i * 2) as u32, s as u16);
    }

    setup_slot(
        &mut scsp,
        0,
        0,
        0,
        pcm16.len() as u16,
        false,
        LoopMode::Off,
        7,
        0x00,
    );
    trigger_kyonex(&mut scsp, 0);

    for &exp in &pcm16 {
        assert_eq!(scsp.step_sample_i16(), (exp, exp));
    }
    assert_eq!(scsp.step_sample_i16(), (0, 0));
    assert!(!scsp.slots[0].active);

    // 2. 8-bit signed PCM playback on slot 31 (top slot) + SBCTL sign-invert check.
    let pcm8: [i8; 4] = [16, -32, 64, -128];
    for (i, &s) in pcm8.iter().enumerate() {
        scsp.write_ram_u8(0x200 + i as u32, s as u8);
    }
    setup_slot(&mut scsp, 31, 0x200, 0, 4, true, LoopMode::Off, 7, 0x0F); // hard right
    trigger_kyonex(&mut scsp, 31);
    for &s in &pcm8 {
        assert_eq!(scsp.step_sample_i16(), (0, i16::from(s) << 8));
    }

    // Unsigned 8-bit PCM (0x90 -> signed -112 -> with SBCTL=2 sign flip -> +16 << 8 = +4096).
    scsp.write_ram_u8(0x240, 0x90);
    setup_slot(&mut scsp, 4, 0x240, 0, 1, true, LoopMode::Off, 7, 0x00);
    let ctrl = scsp.read_reg_u16(reg::slot_reg(4, reg::SLOT_CTRL)) | (2 << 9); // SBCTL = 2
    scsp.write_reg_u16(reg::slot_reg(4, reg::SLOT_CTRL), ctrl | (1 << 12));
    assert_eq!(scsp.step_sample_i16(), (16 << 8, 16 << 8));

    // 3. Key-off slots 0 & 31 first (authentic 1->0->1 KYONB edge), then simultaneous KYONEX
    //    starting slot 0 (hard left) & slot 31 (hard right) + selective release.
    scsp.write_reg_u16(reg::slot_reg(0, reg::SLOT_CTRL), 0);
    scsp.write_reg_u16(reg::slot_reg(31, reg::SLOT_CTRL), 1 << 12); // global KYONEX -> latches 0

    scsp.write_ram_u16(0x300, 8000);
    scsp.write_ram_u16(0x302, 8000);
    scsp.write_ram_u16(0x400, 4000);
    scsp.write_ram_u16(0x402, 4000);

    setup_slot(&mut scsp, 0, 0x300, 0, 2, false, LoopMode::Normal, 7, 0x1F);
    setup_slot(&mut scsp, 31, 0x400, 0, 2, false, LoopMode::Normal, 7, 0x0F);
    // Single KYONEX on slot 31 starts BOTH slot 0 and slot 31!
    trigger_kyonex(&mut scsp, 31);
    assert_eq!(scsp.step_sample_i16(), (8000, 4000));

    // Release only slot 31 via KYONB=0 + KYONEX; slot 0 must keep playing uninterrupted!
    let s31_ctrl = scsp.read_reg_u16(reg::slot_reg(31, reg::SLOT_CTRL)) & !(1 << 11);
    scsp.write_reg_u16(reg::slot_reg(31, reg::SLOT_CTRL), s31_ctrl | (1 << 12));
    for _ in 0..16 {
        let _ = scsp.step_sample_i16();
    }
    assert_eq!(scsp.step_sample_i16(), (8000, 0));

    // 4. White Noise generator (SSCTL = 1) produces deterministic bipolar audio.
    scsp.reset();
    scsp.write_reg_u16(reg::COMMON_CTRL, 0x000F);
    setup_slot(&mut scsp, 2, 0, 0, 0, false, LoopMode::Off, 7, 0x00);
    let nctrl = scsp.read_reg_u16(reg::slot_reg(2, reg::SLOT_CTRL)) | (1 << 7); // SSCTL = 1
    scsp.write_reg_u16(reg::slot_reg(2, reg::SLOT_CTRL), nctrl | (1 << 12));
    let mut noise = [0i16; 32];
    for sample in &mut noise {
        *sample = scsp.step_sample_i16().0;
    }
    assert!(noise.iter().any(|&v| v > 1000));
    assert!(noise.iter().any(|&v| v < -1000));
    assert!(noise.windows(2).any(|w| w[0] != w[1]));
}

#[test]
fn loop_modes_off_normal_reverse_and_alternating() {
    let mut scsp = Scsp::new();
    scsp.write_reg_u16(reg::COMMON_CTRL, 0x000F);

    let wave: [i16; 6] = [100, 200, 300, 400, 500, 600];
    for (i, &s) in wave.iter().enumerate() {
        scsp.write_ram_u16((i * 2) as u32, s as u16);
    }

    // 1. Normal Forward Loop (LSA = 2, LEA = 6): 100, 200, 300, 400, 500, 600, 300, 400, 500, 600
    setup_slot(&mut scsp, 0, 0, 2, 6, false, LoopMode::Normal, 7, 0x00);
    trigger_kyonex(&mut scsp, 0);
    let normal_out: Vec<i16> = (0..10).map(|_| scsp.step_sample_i16().0).collect();
    assert_eq!(
        normal_out,
        [100, 200, 300, 400, 500, 600, 300, 400, 500, 600]
    );

    // 2. Reverse Loop with LSA = 0, LEA = 6: immediate reverse 600, 500, 400, 300, 200, 100, 600, 500
    scsp.slots[0].reset();
    setup_slot(&mut scsp, 0, 0, 0, 6, false, LoopMode::Reverse, 7, 0x00);
    trigger_kyonex(&mut scsp, 0);
    let rev_zero_out: Vec<i16> = (0..8).map(|_| scsp.step_sample_i16().0).collect();
    assert_eq!(rev_zero_out, [600, 500, 400, 300, 200, 100, 600, 500]);

    // 3. Reverse Loop with lead-in (LSA = 2, LEA = 6): forward 100, 200 -> reverse 600, 500, 400, 300, 600, 500
    scsp.slots[0].reset();
    setup_slot(&mut scsp, 0, 0, 2, 6, false, LoopMode::Reverse, 7, 0x00);
    trigger_kyonex(&mut scsp, 0);
    let rev_lead_out: Vec<i16> = (0..8).map(|_| scsp.step_sample_i16().0).collect();
    assert_eq!(rev_lead_out, [100, 200, 600, 500, 400, 300, 600, 500]);

    // 4. Alternating (Ping-Pong) Loop (LSA = 2, LEA = 6):
    //    lead-in 100, 200 | fwd 300, 400, 500, 600 | rev 600, 500, 400, 300 | fwd 300, 400
    scsp.slots[0].reset();
    setup_slot(&mut scsp, 0, 0, 2, 6, false, LoopMode::Alternating, 7, 0x00);
    trigger_kyonex(&mut scsp, 0);
    let alt_out: Vec<i16> = (0..12).map(|_| scsp.step_sample_i16().0).collect();
    assert_eq!(
        alt_out,
        [100, 200, 300, 400, 500, 600, 600, 500, 400, 300, 300, 400]
    );

    // 5. Reverse loop at 0.5x speed (OCT = -1) verifies exact backward linear interpolation!
    scsp.slots[0].reset();
    setup_slot(&mut scsp, 0, 0, 0, 4, false, LoopMode::Reverse, 7, 0x00);
    scsp.write_reg_u16(reg::slot_reg(0, reg::SLOT_PITCH), 0xF << 11); // OCT = -1
    trigger_kyonex(&mut scsp, 0);
    let rev_half: Vec<i16> = (0..8).map(|_| scsp.step_sample_i16().0).collect();
    assert_eq!(rev_half, [400, 350, 300, 250, 200, 150, 100, 250]);
}

#[test]
fn pitch_octave_fns_and_linear_interpolation() {
    let mut scsp = Scsp::new();
    scsp.write_reg_u16(reg::COMMON_CTRL, 0x000F);

    let wave: [i16; 8] = [0, 1000, 2000, 3000, 4000, 5000, 6000, 7000];
    for (i, &s) in wave.iter().enumerate() {
        scsp.write_ram_u16((i * 2) as u32, s as u16);
    }

    // OCT = -1 (0xF), FNS = 0 -> exact 0.5x speed with linear interpolation.
    setup_slot(&mut scsp, 1, 0, 0, 8, false, LoopMode::Off, 7, 0x00);
    scsp.write_reg_u16(reg::slot_reg(1, reg::SLOT_PITCH), 0xF << 11);
    trigger_kyonex(&mut scsp, 1);

    let half: Vec<i16> = (0..6).map(|_| scsp.step_sample_i16().0).collect();
    assert_eq!(half, [0, 500, 1000, 1500, 2000, 2500]);

    // OCT = +1, FNS = 0 -> exact 2.0x speed (samples 0, 2, 4, 6).
    scsp.slots[1].reset();
    setup_slot(&mut scsp, 2, 0, 0, 8, false, LoopMode::Off, 7, 0x00);
    scsp.write_reg_u16(reg::slot_reg(2, reg::SLOT_PITCH), 1 << 11);
    trigger_kyonex(&mut scsp, 2);

    assert_eq!(scsp.step_sample_i16().0, 0);
    assert_eq!(scsp.step_sample_i16().0, 2000);
    assert_eq!(scsp.step_sample_i16().0, 4000);
    assert_eq!(scsp.step_sample_i16().0, 6000);
    assert_eq!(scsp.step_sample_i16().0, 0);

    // OCT = 0, FNS = 512 -> 1.5x speed (0, 1500, 3000, 4500, 6000).
    scsp.slots[2].reset();
    setup_slot(&mut scsp, 3, 0, 0, 8, false, LoopMode::Off, 7, 0x00);
    scsp.write_reg_u16(reg::slot_reg(3, reg::SLOT_PITCH), 512);
    trigger_kyonex(&mut scsp, 3);
    let one_point_five: Vec<i16> = (0..5).map(|_| scsp.step_sample_i16().0).collect();
    assert_eq!(one_point_five, [0, 1500, 3000, 4500, 6000]);
}

#[test]
fn inter_slot_fm_phase_modulation_and_self_feedback() {
    let sine = build_sine_table_256(24_000);

    // Helper to render 256 samples of a carrier slot with given MDL (0 = pure carrier, >0 = FM).
    let render_fm = |mdl: u8, stwinh_mod: bool| -> Vec<i16> {
        let mut scsp = Scsp::new();
        scsp.write_reg_u16(reg::COMMON_CTRL, 0x000F);
        for (i, &s) in sine.iter().enumerate() {
            scsp.write_ram_u16((i * 2) as u32, s as u16);
        }

        // Slot 0: Modulator (2x frequency OCT=+1, silent in direct mix DISDL=0, writes to SOUS).
        setup_slot(&mut scsp, 0, 0, 0, 256, false, LoopMode::Normal, 0, 0x00);
        scsp.write_reg_u16(reg::slot_reg(0, reg::SLOT_PITCH), 1 << 11);
        if stwinh_mod {
            scsp.write_reg_u16(reg::slot_reg(0, reg::SLOT_TL), 1 << 9); // STWINH = 1
        }

        // Slot 1: Carrier (1x frequency OCT=0, full direct mix DISDL=7, modulated by Slot 0).
        setup_slot(&mut scsp, 1, 0, 0, 256, false, LoopMode::Normal, 7, 0x00);
        let md_idx = mdxsl_for_slot(1, 0, false);
        assert_eq!(md_idx, 0x3F);
        let fm_reg = (u16::from(mdl & 0x0F) << 12) | (u16::from(md_idx) << 6) | u16::from(md_idx);
        scsp.write_reg_u16(reg::slot_reg(1, reg::SLOT_FM), fm_reg);

        trigger_kyonex(&mut scsp, 1);
        (0..256).map(|_| scsp.step_sample_i16().0).collect()
    };

    let unmod = render_fm(0, false);
    let fm_mod = render_fm(8, false);
    let fm_inhibited = render_fm(8, true);

    // STWINH = 1 on modulator prevents SOUS write -> carrier stays identical to unmodulated!
    assert_eq!(fm_inhibited, unmod);

    // With MDL = 8 and STWINH = 0, FM phase modulation causes strong non-zero waveform & harmonic
    // change relative to the pure carrier sine wave!
    let max_diff = unmod
        .iter()
        .zip(fm_mod.iter())
        .map(|(&a, &b)| (i32::from(a) - i32::from(b)).abs())
        .max()
        .unwrap_or(0);
    assert!(
        max_diff > 10_000,
        "expected strong FM phase modulation deviation, got max_diff={max_diff}"
    );

    // Verify spectral harmonic enrichment: sum of squared 2nd-order differences (roughness/HF energy)
    // increases substantially under FM phase modulation compared to a pure sine wave.
    let hf_energy = |sig: &[i16]| -> i64 {
        sig.windows(3)
            .map(|w| {
                let d2 = i64::from(w[2]) - 2 * i64::from(w[1]) + i64::from(w[0]);
                d2 * d2
            })
            .sum()
    };
    assert!(
        hf_energy(&fm_mod) > hf_energy(&unmod) * 4,
        "expected FM sideband harmonic enrichment: fm={} vs unmod={}",
        hf_energy(&fm_mod),
        hf_energy(&unmod)
    );

    // Verify self-feedback FM (MDXSL = 0x20, MDYSL = 0x00) on Slot 5 + SOUS CPU readback!
    let mut scsp = Scsp::new();
    scsp.write_reg_u16(reg::COMMON_CTRL, 0x000F);
    for (i, &s) in sine.iter().enumerate() {
        scsp.write_ram_u16((i * 2) as u32, s as u16);
    }
    setup_slot(&mut scsp, 5, 0, 0, 256, false, LoopMode::Normal, 7, 0x00);
    let fb_x = mdxsl_for_slot(5, 5, false);
    let fb_y = mdxsl_for_slot(5, 5, true);
    assert_eq!((fb_x, fb_y), (0x20, 0x00));
    scsp.write_reg_u16(
        reg::slot_reg(5, reg::SLOT_FM),
        (7u16 << 12) | (u16::from(fb_x) << 6) | u16::from(fb_y),
    );
    trigger_kyonex(&mut scsp, 5);
    let fb_out: Vec<i16> = (0..128).map(|_| scsp.step_sample_i16().0).collect();
    let fb_diff = unmod[..128]
        .iter()
        .zip(fb_out.iter())
        .map(|(&a, &b)| (i32::from(a) - i32::from(b)).abs())
        .max()
        .unwrap_or(0);
    assert!(
        fb_diff > 4_000,
        "expected non-zero self-feedback FM deviation, got {fb_diff}"
    );
    // Verify SOUS Sound Stack is readable via CPU MMIO at 0x100600..=0x10067E.
    let sous_slot5_b0 = scsp.read_reg_u16(reg::SOUS_BASE + 5 * 2) as i16;
    let sous_slot5_b1 = scsp.read_reg_u16(reg::SOUS_BASE + (32 + 5) * 2) as i16;
    assert!(sous_slot5_b0 != 0 || sous_slot5_b1 != 0);
}

#[test]
fn adsr_envelope_stages_eghold_sdir_lpslnk_and_tl() {
    let mut scsp = Scsp::new();
    scsp.write_reg_u16(reg::COMMON_CTRL, 0x000F);
    // Constant positive DC sample (+16384) looping in Sound RAM.
    for i in 0..8u32 {
        scsp.write_ram_u16(i * 2, 16384);
    }

    // 1. Full 4-stage ADSR lifecycle: Attack -> Decay1 -> Decay2 (sustain) -> Release -> Off.
    setup_slot(&mut scsp, 0, 0, 0, 8, false, LoopMode::Normal, 7, 0x00);
    // AR=20, D1R=20, D2R=0 (flat sustain), DL=12 (~-36 dB -> level ~256..512), RR=24
    scsp.write_reg_u16(reg::slot_reg(0, reg::SLOT_ADSR1), (20 << 6) | 20);
    scsp.write_reg_u16(
        reg::slot_reg(0, reg::SLOT_ADSR2),
        (15 << 10) | (12 << 5) | 24,
    );
    trigger_kyonex(&mut scsp, 0);

    // Monitor slot 0 via 0x100408
    scsp.write_reg_u16(reg::MONITOR, 0);
    assert_eq!(scsp.slots[0].eg_state, EgState::Attack);
    let mon_atk = scsp.read_reg_u16(reg::MONITOR);
    assert_eq!((mon_atk >> 5) & 3, 0); // SGC = 0 (Attack)

    // Step through Attack until peak (Decay1 entered)
    let mut peak = 0i16;
    for _ in 0..4000 {
        let s = scsp.step_sample_i16().0;
        if s > peak {
            peak = s;
        }
        if scsp.slots[0].eg_state == EgState::Decay1 {
            break;
        }
    }
    assert_eq!(scsp.slots[0].eg_state, EgState::Decay1);
    assert!(peak > 15_000, "expected Attack peak near 16384, got {peak}");

    // Step through Decay1 until Decay2 (sustain)
    for _ in 0..4000 {
        let _ = scsp.step_sample_i16();
        if scsp.slots[0].eg_state == EgState::Decay2 {
            break;
        }
    }
    assert_eq!(scsp.slots[0].eg_state, EgState::Decay2);
    let mon_sus = scsp.read_reg_u16(reg::MONITOR);
    assert_eq!((mon_sus >> 5) & 3, 2); // SGC = 2 (Decay2)
    let sus_a = scsp.step_sample_i16().0;
    for _ in 0..200 {
        let _ = scsp.step_sample_i16();
    }
    let sus_b = scsp.step_sample_i16().0;
    assert_eq!(sus_a, sus_b, "D2R=0 must hold flat sustain level");
    assert!(sus_a > 0 && sus_a < peak / 2);

    // Key-off -> Release -> Off
    let ctrl = scsp.read_reg_u16(reg::slot_reg(0, reg::SLOT_CTRL)) & !(1 << 11);
    scsp.write_reg_u16(reg::slot_reg(0, reg::SLOT_CTRL), ctrl | (1 << 12));
    assert_eq!(scsp.slots[0].eg_state, EgState::Release);
    for _ in 0..4000 {
        let _ = scsp.step_sample_i16();
        if !scsp.slots[0].active {
            break;
        }
    }
    assert!(!scsp.slots[0].active);
    assert_eq!(scsp.slots[0].eg_state, EgState::Off);
    assert_eq!(scsp.step_sample_i16().0, 0);

    // 2. TL attenuation (TL = 16 -> 64 attenuation steps = -6 dB = exact half amplitude).
    scsp.slots[0].reset();
    setup_slot(&mut scsp, 0, 0, 0, 8, false, LoopMode::Normal, 7, 0x00);
    scsp.write_reg_u16(reg::slot_reg(0, reg::SLOT_TL), 16);
    trigger_kyonex(&mut scsp, 0);
    assert_eq!(scsp.step_sample_i16().0, 8192);

    // 3. SDIR (Sound Direct / EG+TL bypass): even with AR=0 and TL=255, outputs full 16384!
    scsp.slots[0].reset();
    setup_slot(&mut scsp, 0, 0, 0, 8, false, LoopMode::Normal, 7, 0x00);
    scsp.write_reg_u16(reg::slot_reg(0, reg::SLOT_ADSR1), 0); // AR=0
    scsp.write_reg_u16(reg::slot_reg(0, reg::SLOT_TL), (1 << 8) | 0xFF); // SDIR=1, TL=255
    trigger_kyonex(&mut scsp, 0);
    assert!(scsp.slots[0].is_eg_bypassed());
    assert_eq!(scsp.step_sample_i16().0, 16384);

    // 4. EGHOLD: with AR=0 and EGHOLD=1, holds at 0 dB immediately during Attack, and smoothly
    //    fades out during Release when keyed off (rather than snapping to silence).
    scsp.slots[0].reset();
    setup_slot(&mut scsp, 0, 0, 0, 8, false, LoopMode::Normal, 7, 0x00);
    scsp.write_reg_u16(reg::slot_reg(0, reg::SLOT_ADSR1), 1 << 5); // EGHOLD=1, AR=0
    scsp.write_reg_u16(reg::slot_reg(0, reg::SLOT_ADSR2), (15 << 10) | 18); // RR=18
    trigger_kyonex(&mut scsp, 0);
    assert_eq!(scsp.slots[0].eg_state, EgState::Attack);
    assert_eq!(scsp.step_sample_i16().0, 16384);
    let ctrl_off = scsp.read_reg_u16(reg::slot_reg(0, reg::SLOT_CTRL)) & !(1 << 11);
    scsp.write_reg_u16(reg::slot_reg(0, reg::SLOT_CTRL), ctrl_off | (1 << 12));
    assert_eq!(scsp.slots[0].eg_state, EgState::Release);
    let rel_first = scsp.step_sample_i16().0;
    assert!(
        rel_first > 12_000,
        "EGHOLD release must start smoothly from 0 dB, got {rel_first}"
    );

    // 5. LPSLNK: holds EG in Attack until sample_pos reaches LSA (even with AR=31 instant attack).
    scsp.slots[0].reset();
    setup_slot(&mut scsp, 0, 0, 4, 8, false, LoopMode::Normal, 7, 0x00);
    scsp.write_reg_u16(reg::slot_reg(0, reg::SLOT_ADSR1), (25 << 6) | 31); // AR=31, D1R=25
    scsp.write_reg_u16(
        reg::slot_reg(0, reg::SLOT_ADSR2),
        (1 << 14) | (15 << 10) | (20 << 5) | 31, // LPSLNK = 1
    );
    trigger_kyonex(&mut scsp, 0);
    assert_eq!(scsp.slots[0].eg_state, EgState::Attack);
    for _ in 0..3 {
        let _ = scsp.step_sample_i16();
        assert_eq!(scsp.slots[0].eg_state, EgState::Attack);
    }
    let _ = scsp.step_sample_i16(); // reaches LSA = 4 -> transitions to Decay1
    assert_eq!(scsp.slots[0].eg_state, EgState::Decay1);

    // 6. KRS (Key Rate Scaling): higher octave decays faster than lower octave when KRS < 15.
    let mut scsp_krs = Scsp::new();
    scsp_krs.write_reg_u16(reg::COMMON_CTRL, 0x000F);
    for i in 0..8u32 {
        scsp_krs.write_ram_u16(i * 2, 16384);
    }
    setup_slot(&mut scsp_krs, 0, 0, 0, 8, false, LoopMode::Normal, 0, 0x00);
    setup_slot(&mut scsp_krs, 1, 0, 0, 8, false, LoopMode::Normal, 0, 0x00);
    for s in [0usize, 1] {
        scsp_krs.write_reg_u16(reg::slot_reg(s, reg::SLOT_ADSR1), (16 << 6) | 31);
        scsp_krs.write_reg_u16(
            reg::slot_reg(s, reg::SLOT_ADSR2),
            (8 << 10) | (31 << 5) | 31, // KRS = 8
        );
    }
    scsp_krs.write_reg_u16(reg::slot_reg(0, reg::SLOT_PITCH), 0xC << 11); // OCT = -4
    scsp_krs.write_reg_u16(reg::slot_reg(1, reg::SLOT_PITCH), 0x4 << 11); // OCT = +4
    trigger_kyonex(&mut scsp_krs, 1);
    for _ in 0..200 {
        let _ = scsp_krs.step_sample_i16();
    }
    assert!(
        scsp_krs.slots[1].eg_val > scsp_krs.slots[0].eg_val,
        "higher octave with KRS must decay faster: hi={} vs lo={}",
        scsp_krs.slots[1].eg_val,
        scsp_krs.slots[0].eg_val
    );

    // 7. Monitor 0x408 MSLC/CA/SGC/EG readback on a non-zero slot with sample_pos >= 0x2000.
    scsp_krs.slots[7].sample_pos = 0x3456;
    scsp_krs.slots[7].eg_state = EgState::Decay1;
    scsp_krs.slots[7].eg_val = (10 << 5) << 16;
    scsp_krs.write_reg_u8(reg::MONITOR, 7 << 3); // byte write sets MSLC = 7
    let mon = scsp_krs.read_reg_u16(reg::MONITOR);
    assert_eq!((mon >> 7) & 0x0F, 3); // CA[15:12] = 0x3
    assert_eq!((mon >> 5) & 0x03, 1); // SGC = Decay1
    assert_eq!(mon & 0x1F, 10); // EG[9:5] = 10
}

#[test]
fn lfo_pitch_and_amplitude_all_four_waveforms_and_lfore() {
    let mut scsp = Scsp::new();
    scsp.write_reg_u16(reg::COMMON_CTRL, 0x000F);

    // Constant +16384 DC sample to observe ALFO modulation directly across all 4 waveforms.
    for i in 0..16u32 {
        scsp.write_ram_u16(i * 2, 16384);
    }

    for ws in 0..4u16 {
        scsp.slots[0].reset();
        setup_slot(&mut scsp, 0, 0, 0, 16, false, LoopMode::Normal, 7, 0x00);
        // LFOF=31 (fast), ALFOWS=ws, ALFOS=7 (max depth)
        scsp.write_reg_u16(reg::slot_reg(0, reg::SLOT_LFO), (31 << 10) | (ws << 3) | 7);
        trigger_kyonex(&mut scsp, 0);

        let samples: Vec<i16> = (0..256).map(|_| scsp.step_sample_i16().0).collect();
        let min_v = *samples.iter().min().unwrap();
        let max_v = *samples.iter().max().unwrap();
        assert!(
            max_v - min_v > 8_000,
            "ALFO waveform {ws} expected strong amplitude swing, got [{min_v}, {max_v}]"
        );
    }

    // LFORE = 1 freezes LFO at zero modulation (constant 16384).
    scsp.slots[0].reset();
    setup_slot(&mut scsp, 0, 0, 0, 16, false, LoopMode::Normal, 7, 0x00);
    scsp.write_reg_u16(reg::slot_reg(0, reg::SLOT_LFO), (1 << 15) | (31 << 10) | 7);
    trigger_kyonex(&mut scsp, 0);
    for _ in 0..64 {
        assert_eq!(scsp.step_sample_i16().0, 16384);
    }

    // Pitch LFO (PLFOS = 7, Square) visibly alters playback rate of a 256-sample ramp.
    let mut scsp_p = Scsp::new();
    scsp_p.write_reg_u16(reg::COMMON_CTRL, 0x000F);
    for i in 0..256u32 {
        scsp_p.write_ram_u16(i * 2, (i * 100) as u16);
    }
    setup_slot(&mut scsp_p, 0, 0, 0, 256, false, LoopMode::Normal, 7, 0x00);
    setup_slot(&mut scsp_p, 1, 0, 0, 256, false, LoopMode::Normal, 0, 0x00);
    // Slot 0 has Pitch LFO active (Square, LFOF=31, PLFOS=7); Slot 1 has LFO off.
    scsp_p.write_reg_u16(
        reg::slot_reg(0, reg::SLOT_LFO),
        (31 << 10) | (1 << 8) | (7 << 5),
    );
    trigger_kyonex(&mut scsp_p, 0);
    for _ in 0..64 {
        let _ = scsp_p.step_sample_i16();
    }
    assert_ne!(
        scsp_p.slots[0].sample_pos, scsp_p.slots[1].sample_pos,
        "Pitch LFO must shift sample phase relative to unmodulated reference slot"
    );
}

#[test]
fn cdda_exts_passthrough_and_128_step_dsp_echo_reverb() {
    // 1. Pack / Unpack 16-bit SCSP float precision & sign check.
    assert_eq!(pack_scsp_float(0), 0);
    assert_eq!(unpack_scsp_float(0), 0);
    for &v in &[
        1i32, -1, 1024, -1024, 65_536, -65_536, 4_000_000, -4_000_000,
    ] {
        let rt = unpack_scsp_float(pack_scsp_float(v));
        let tol = (v.abs() >> 10).max(2);
        assert!(
            (rt - v).abs() <= tol,
            "float pack/unpack error too large for {v}: got {rt}"
        );
    }

    // 2. CD-DA EXTS[0..1] passthrough when DSP program is default/empty!
    let mut scsp = Scsp::new();
    scsp.write_reg_u16(reg::COMMON_CTRL, 0x000F); // MVOL = 15
    assert!(!scsp.dsp.mpro_active);
    // Slot 16 -> EXTS[0] hard Left (EFSDL=7, EFPAN=0x1F)
    scsp.write_reg_u16(reg::slot_reg(16, reg::SLOT_VOL_PAN), (7 << 5) | 0x1F);
    // Slot 17 -> EXTS[1] hard Right (EFSDL=7, EFPAN=0x0F)
    scsp.write_reg_u16(reg::slot_reg(17, reg::SLOT_VOL_PAN), (7 << 5) | 0x0F);
    scsp.set_cdda_input(12_345, -23_456);
    assert_eq!(scsp.step_sample_i16(), (12_345, -23_456));

    // 2b. Direct step_dsp() processing EXTS[0..1] through COEF[0]=0.5 -> TEMP -> EFREG[2..3].
    scsp.write_reg_u16(reg::DSP_COEF_BASE, encode_dsp_coef(2048)); // 0.5
    scsp.dsp.set_op(
        0,
        DspOp {
            xsel: true,
            ira: 0x30, // EXTS[0]
            ysel: 1,
            coef: 0,
            zero: true,
            ..DspOp::default()
        },
    );
    scsp.dsp.set_op(
        1,
        DspOp {
            ewt: true,
            ewa: 2, // EFREG[2] = EXTS[0] * 0.5
            xsel: true,
            ira: 0x31, // EXTS[1]
            ysel: 1,
            coef: 0,
            zero: true,
            ..DspOp::default()
        },
    );
    scsp.dsp.set_op(
        2,
        DspOp {
            ewt: true,
            ewa: 3, // EFREG[3] = EXTS[1] * 0.5
            ..DspOp::default()
        },
    );
    scsp.set_cdda_input(10_000, -8_000);
    scsp.step_dsp();
    assert_eq!(scsp.dsp.efreg[2], 5_000);
    assert_eq!(scsp.dsp.efreg[3], -4_000);

    // 3. 128-step SCSP DSP feedback echo/reverb microprogram (ring buffer in Sound RAM).
    // Test BOTH raw linear (`nofl = true`) and 16-bit SCSP float (`nofl = false`)!
    for &nofl in &[true, false] {
        let mut scsp = Scsp::new();
        scsp.write_reg_u16(reg::COMMON_CTRL, 0x000F); // MVOL = 15
                                                      // Ring buffer at RBP = 4 (4 * 8 KiB = 0x8000 in Sound RAM), RBL = 0 (8K samples).
        scsp.write_reg_u16(reg::DSP_RING, 4);
        assert_eq!(scsp.read_reg_u16(reg::DSP_RING), 4);

        // COEF[1] = 2048 (0.5), COEF[2] = 1024 (0.25)
        scsp.write_reg_u16(reg::DSP_COEF_BASE + 2, encode_dsp_coef(2048));
        scsp.write_reg_u16(reg::DSP_COEF_BASE + 4, encode_dsp_coef(1024));

        // MADRS[0] = 0 (write at mdec_ct), MADRS[1] = 4 (read 4 samples delayed)
        scsp.write_reg_u16(reg::DSP_MADRS_BASE, 0);
        scsp.write_reg_u16(reg::DSP_MADRS_BASE + 2, 4);

        // Program 4-step feedback delay line via MPRO register writes:
        // Step 0: MRD from ring[mdec_ct + MADRS[1]]
        let op0 = DspOp {
            mrd: true,
            masa: 1,
            nofl,
            ..DspOp::default()
        };
        // Step 1: IWT -> MEMS[0]; acc = MIXS[0] * 0.5
        let op1 = DspOp {
            iwt: true,
            iwa: 0,
            xsel: true,
            ira: 0x20, // MIXS[0]
            ysel: 1,
            coef: 1, // 0.5
            zero: true,
            ..DspOp::default()
        };
        // Step 2: acc = acc + MEMS[0] * 0.25
        let op2 = DspOp {
            xsel: true,
            ira: 0x00, // MEMS[0]
            ysel: 1,
            coef: 2, // 0.25
            bsel: true,
            ..DspOp::default()
        };
        // Step 3: shifted = acc << 1 = dry + 0.5 * delayed -> MWT ring[mdec_ct + MADRS[0]] & EWT EFREG[0]
        let op3 = DspOp {
            shift: 1,
            mwt: true,
            masa: 0,
            ewt: true,
            ewa: 0,
            nofl,
            ..DspOp::default()
        };

        for (step, op) in [op0, op1, op2, op3].iter().enumerate() {
            let words = op.encode();
            assert_eq!(DspOp::decode(words), *op);
            for (w, &val) in words.iter().enumerate() {
                scsp.write_reg_u16(reg::DSP_MPRO_BASE + (step as u32) * 8 + (w as u32) * 2, val);
            }
        }
        assert!(scsp.dsp.mpro_active);

        // Route EFREG[0] to stereo center via Slot 0 (EFSDL=7, EFPAN=0x00), DISDL=0.
        // Slot 0 sends a single-sample +16000 impulse into MIXS[0] (ISEL=0, IMXL=7).
        scsp.write_ram_u16(0x0000, 16_000);
        setup_slot(&mut scsp, 0, 0, 0, 1, false, LoopMode::Off, 0, 0x00);
        scsp.write_reg_u16(reg::slot_reg(0, reg::SLOT_DSP_SEND), 7); // ISEL=0, IMXL=7
        scsp.write_reg_u16(reg::slot_reg(0, reg::SLOT_VOL_PAN), 7 << 5); // DISDL=0, EFSDL=7, EFPAN=0
        trigger_kyonex(&mut scsp, 0);

        let out: Vec<i16> = (0..13).map(|_| scsp.step_sample_i16().0).collect();
        // Expect dry impulse at t=0 (~16000), echo 1 at t=4 (~8000), echo 2 at t=8 (~4000), echo 3 at t=12 (~2000)!
        let tol = if nofl { 1 } else { 32 };
        assert!((i32::from(out[0]) - 16_000).abs() <= tol, "t=0: {:?}", out);
        assert_eq!((out[1], out[2], out[3]), (0, 0, 0));
        assert!((i32::from(out[4]) - 8_000).abs() <= tol, "t=4: {:?}", out);
        assert_eq!((out[5], out[6], out[7]), (0, 0, 0));
        assert!((i32::from(out[8]) - 4_000).abs() <= tol, "t=8: {:?}", out);
        assert!((i32::from(out[12]) - 2_000).abs() <= tol, "t=12: {:?}", out);
    }
}

#[test]
fn timers_abc_prescalers_m68k_ipl_and_sh2_scu_irq() {
    let mut scsp = Scsp::new();

    // Configure Timers:
    // - TIMA: counter=0xFE, TACTL=1 (period 2^1 = 2) -> overflows after 2 * 2 = 4 samples.
    // - TIMB: counter=0xFF, TBCTL=2 (period 2^2 = 4) -> overflows after 1 * 4 = 4 samples.
    // - TIMC: counter=0xFE, TCCTL=2 (period 2^2 = 4) -> overflows after 2 * 4 = 8 samples.
    scsp.write_reg_u16(reg::TIMA, (1 << 8) | 0xFE);
    scsp.write_reg_u16(reg::TIMB, (2 << 8) | 0xFF);
    scsp.write_reg_u16(reg::TIMC, (2 << 8) | 0xFE);

    // Enable TIMER_A (bit 6) and TIMER_C (bit 8) on M68k (SCIEB),
    // and enable TIMER_B (bit 7) on SH-2 SCU (MCIEB).
    scsp.write_reg_u16(
        reg::SCIEB,
        (1 << irq_bit::TIMER_A) | (1 << irq_bit::TIMER_C),
    );
    scsp.write_reg_u16(reg::MCIEB, 1 << irq_bit::TIMER_B);

    // Program M68k SCILV0..2 priority levels:
    // - TIMER_A (bit 6) -> IPL = 3 (binary 011: bit 6 set in SCILV0 & SCILV1)
    // - Sources 7..10 (hardware bit 7, covers TIMER_C bit 8) -> IPL = 6 (binary 110: bit 7 set in SCILV1 & SCILV2)
    scsp.write_reg_u16(reg::SCILV0, 1 << 6);
    scsp.write_reg_u16(reg::SCILV1, (1 << 6) | (1 << 7));
    scsp.write_reg_u16(reg::SCILV2, 1 << 7);

    assert_eq!(scsp.m68k_ipl(), 0);
    assert!(!scsp.sh2_irq_pending());

    // Samples 1..3: SAMPLE IRQ fires (pending in SCIPD/MCIPD) but masked, timers not overflowed yet.
    for _ in 0..3 {
        let _ = scsp.step_sample_i16();
        assert_eq!(scsp.m68k_ipl(), 0);
        assert!(!scsp.sh2_irq_pending());
        assert_ne!(scsp.read_reg_u16(reg::SCIPD) & (1 << irq_bit::SAMPLE), 0);
    }

    // Sample 4: TIMA & TIMB overflow! M68k IPL becomes 3 (TIMER_A), SH-2 SCU IRQ asserts (TIMER_B)!
    let _ = scsp.step_sample_i16();
    assert_eq!(scsp.m68k_ipl(), 3);
    assert!(scsp.sh2_irq_pending());
    assert!(scsp.scu_irq_pending());

    // Acknowledge SH-2 TIMER_B via MCIRE -> SH-2 IRQ drops cleanly while M68k stays at IPL 3.
    scsp.write_reg_u16(reg::MCIRE, 1 << irq_bit::TIMER_B);
    assert!(!scsp.sh2_irq_pending());
    assert_eq!(scsp.m68k_ipl(), 3);

    // Samples 5..8: TIMC overflows on sample 8 -> higher priority IPL 6 preempts IPL 3!
    for _ in 0..4 {
        let _ = scsp.step_sample_i16();
    }
    assert_eq!(scsp.m68k_ipl(), 6);

    // Clear TIMER_C via SCIRE -> M68k IPL falls back down to TIMER_A's IPL 3!
    scsp.write_reg_u16(reg::SCIRE, 1 << irq_bit::TIMER_C);
    assert_eq!(scsp.m68k_ipl(), 3);

    // Clear TIMER_A via SCIRE -> M68k IPL drops to 0.
    scsp.write_reg_u16(reg::SCIRE, 1 << irq_bit::TIMER_A);
    assert_eq!(scsp.m68k_ipl(), 0);

    // Verify CPU_SW (bit 5) software interrupt trigger on SCIPD & MCIPD.
    scsp.write_reg_u16(reg::SCIEB, 1 << irq_bit::CPU_SW);
    scsp.write_reg_u16(reg::SCILV0, 1 << 5);
    scsp.write_reg_u16(reg::SCILV1, 0);
    scsp.write_reg_u16(reg::SCILV2, 1 << 5); // IPL 5
    scsp.write_reg_u16(reg::SCIPD, 1 << irq_bit::CPU_SW);
    assert_eq!(scsp.m68k_ipl(), 5);
}

#[test]
fn scsp_internal_dma_ram_to_reg_reg_to_ram_and_dgate() {
    let mut scsp = Scsp::new();

    // Populate 4 DSP COEF words in Sound RAM at 0x10000 (big-endian).
    let src_words: [u16; 4] = [0x1238, 0x4568, 0x7898, 0xABC8];
    for (i, &w) in src_words.iter().enumerate() {
        scsp.write_ram_u16(0x10000 + (i as u32) * 2, w);
    }

    // 1. DMA Sound RAM (0x10000) -> SCSP DSP COEF (0x700), 8 bytes (4 words), DDIR=0, DGATE=0, DEXE=1.
    scsp.write_reg_u16(reg::DMEA_LO, 0x0000);
    scsp.write_reg_u16(reg::DMEA_HI_DRGA, (0x1 << 12) | (reg::DSP_COEF_BASE as u16));
    scsp.write_reg_u16(reg::DTLG_CTRL, (1 << 12) | 8); // DEXE = 1, DTLG = 8

    // DEXE auto-clears to 0 and DMA_END IRQ bit 4 fires in both SCIPD and MCIPD!
    assert_eq!(scsp.read_reg_u16(reg::DTLG_CTRL) & (1 << 12), 0);
    assert_ne!(scsp.read_reg_u16(reg::SCIPD) & (1 << irq_bit::DMA_END), 0);
    assert_ne!(scsp.read_reg_u16(reg::MCIPD) & (1 << irq_bit::DMA_END), 0);

    for (i, &expected) in src_words.iter().enumerate() {
        assert_eq!(
            scsp.read_reg_u16(reg::DSP_COEF_BASE + (i as u32) * 2),
            expected
        );
    }

    // 2. DMA SCSP DSP COEF (0x700) -> Sound RAM (0x20000), 8 bytes, DDIR=1, DGATE=0, DEXE=1.
    scsp.write_reg_u16(reg::SCIRE, 1 << irq_bit::DMA_END);
    scsp.write_reg_u16(reg::DMEA_LO, 0x0000);
    scsp.write_reg_u16(reg::DMEA_HI_DRGA, (0x2 << 12) | (reg::DSP_COEF_BASE as u16));
    scsp.write_reg_u16(reg::DTLG_CTRL, (1 << 13) | (1 << 12) | 8); // DDIR=1, DEXE=1

    assert_ne!(scsp.read_reg_u16(reg::SCIPD) & (1 << irq_bit::DMA_END), 0);
    for (i, &expected) in src_words.iter().enumerate() {
        assert_eq!(scsp.read_ram_u16(0x20000 + (i as u32) * 2), expected);
    }

    // 3. DMA DGATE=1 zero-fill on SCSP DSP COEF (0x700), 8 bytes (DDIR=0, DGATE=1, DEXE=1).
    scsp.write_reg_u16(reg::DTLG_CTRL, (1 << 14) | (1 << 12) | 8);
    for i in 0..4u32 {
        assert_eq!(scsp.read_reg_u16(reg::DSP_COEF_BASE + i * 2), 0);
    }
}

#[test]
fn midi_in_out_fifos_flags_and_irqs() {
    let mut scsp = Scsp::new();

    // Initially both FIFOs empty (MOEMP bit 12 | MIEMP bit 8).
    let init_status = scsp.read_reg_u8(reg::MIDI_IN);
    assert_eq!(init_status, 0x11); // bit 4 (MOEMP) + bit 0 (MIEMP)

    // Push 5 bytes into 4-byte MIDI-In FIFO -> MIFUL (bit 9) + MIOVF (bit 10) + MIDI_IN IRQ.
    for b in [0x90u8, 0x3C, 0x7F, 0x80, 0xFF] {
        scsp.push_midi_in(b);
    }
    assert_ne!(scsp.read_reg_u16(reg::SCIPD) & (1 << irq_bit::MIDI_IN), 0);

    // Byte read at even 0x404 inspects status WITHOUT popping MIBUF.
    let status_hi = scsp.read_reg_u8(reg::MIDI_IN);
    assert_ne!(status_hi & (1 << 2), 0, "MIOVF expected set");
    assert_ne!(status_hi & (1 << 1), 0, "MIFUL expected set");
    assert_eq!(status_hi & 1, 0, "MIEMP expected clear");

    // Odd byte reads at 0x405 pop queued bytes in FIFO order.
    assert_eq!(scsp.read_reg_u8(reg::MIDI_IN + 1), 0x90);
    assert_eq!(scsp.read_reg_u8(reg::MIDI_IN + 1), 0x3C);
    assert_eq!(scsp.read_reg_u8(reg::MIDI_IN + 1), 0x7F);
    assert_eq!(scsp.read_reg_u8(reg::MIDI_IN + 1), 0x80);
    assert_ne!(scsp.read_reg_u8(reg::MIDI_IN) & 1, 0, "MIEMP expected set");

    // Write 4 bytes to MIDI_OUT (0x406) -> MOFUL set, MOEMP clear; draining raises MIDI_OUT IRQ.
    for b in [0xB0u8, 0x07, 0x64, 0xF8] {
        scsp.write_reg_u16(reg::MIDI_OUT, u16::from(b));
    }
    let out_status = scsp.read_reg_u8(reg::MIDI_IN);
    assert_eq!(out_status & (1 << 4), 0, "MOEMP expected clear");
    assert_ne!(out_status & (1 << 3), 0, "MOFUL expected set");

    let mut popped = Vec::new();
    while let Some(b) = scsp.pop_midi_out() {
        popped.push(b);
    }
    assert_eq!(popped, [0xB0, 0x07, 0x64, 0xF8]);
    assert_ne!(scsp.read_reg_u16(reg::SCIPD) & (1 << irq_bit::MIDI_OUT), 0);
}

#[cfg(feature = "serde")]
#[test]
fn serde_savestate_roundtrip_postcard_and_json_and_f32_output() {
    let mut scsp = Scsp::new();
    scsp.write_reg_u16(reg::COMMON_CTRL, (1 << 9) | (1 << 8) | 0x000F);

    let sine = build_sine_table_256(20_000);
    for (i, &s) in sine.iter().enumerate() {
        scsp.write_ram_u16((i * 2) as u32, s as u16);
    }

    // Active FM pair (Slot 0 -> Slot 1), active CD-DA EXTS, active DSP passthrough op, timer, MIDI.
    setup_slot(&mut scsp, 0, 0, 0, 256, false, LoopMode::Normal, 0, 0x00);
    setup_slot(&mut scsp, 1, 0, 0, 256, false, LoopMode::Normal, 7, 0x10);
    let md = mdxsl_for_slot(1, 0, false);
    scsp.write_reg_u16(
        reg::slot_reg(1, reg::SLOT_FM),
        (8 << 12) | (u16::from(md) << 6) | u16::from(md),
    );
    scsp.write_reg_u16(reg::slot_reg(16, reg::SLOT_VOL_PAN), (6 << 5) | 0x1F);
    scsp.write_reg_u16(reg::TIMA, (1 << 8) | 0xFC);
    scsp.write_reg_u16(reg::SCIEB, 1 << irq_bit::TIMER_A);
    scsp.write_reg_u16(reg::SCILV0, 1 << 6);
    scsp.dsp.set_op(
        0,
        DspOp {
            xsel: true,
            ira: 0x30,
            ysel: 1,
            coef: 0,
            zero: true,
            ..DspOp::default()
        },
    );
    scsp.set_cdda_input(4096, -2048);
    scsp.push_midi_in(0x90);
    trigger_kyonex(&mut scsp, 1);

    // Advance 37 samples so internal phase, SOUS stack, timers, and DSP counter are mid-flight.
    for _ in 0..37 {
        let _ = scsp.step_sample_i16();
    }

    // 1. Compact binary postcard round-trip.
    let bin = postcard::to_allocvec(&scsp).expect("postcard serialize");
    let mut restored_bin: Scsp = postcard::from_bytes(&bin).expect("postcard deserialize");
    restored_bin.post_load_restore();
    assert_eq!(restored_bin, scsp);

    // 2. JSON round-trip.
    let json = serde_json::to_string(&scsp).expect("json serialize");
    let mut restored_json: Scsp = serde_json::from_str(&json).expect("json deserialize");
    restored_json.post_load_restore();
    assert_eq!(restored_json, scsp);

    // 3. Bit-identical continuation across original, postcard-restored, and JSON-restored instances!
    let mut orig_out = [(0i16, 0i16); 64];
    let mut bin_out = [(0i16, 0i16); 64];
    let mut json_out = [(0i16, 0i16); 64];
    scsp.step_samples_i16(&mut orig_out);
    restored_bin.step_samples_i16(&mut bin_out);
    restored_json.step_samples_i16(&mut json_out);
    assert_eq!(orig_out, bin_out);
    assert_eq!(orig_out, json_out);
    assert_eq!(scsp.m68k_ipl(), restored_bin.m68k_ipl());
    assert!(orig_out.iter().any(|&(l, _)| l != 0));

    // 4. Verify step_sample_f32 normalization bounds [-1.0, 1.0].
    let (fl, fr) = scsp.step_sample_f32();
    assert!((-1.0..=1.0).contains(&fl));
    assert!((-1.0..=1.0).contains(&fr));
}
