// SPDX-License-Identifier: MIT
//! Comprehensive unit and golden determinism tests for `wasmulator-sound-rf5c68`.

use alloc::vec;
use alloc::vec::Vec;

use crate::{
    decode_sign_magnitude, decode_wave_byte, encode_sign_magnitude, reg, Rf5c68, Rf5c68Variant,
    RF5C164_MCD_CLOCK_HZ, RF5C68_BANK_COUNT, RF5C68_BANK_SIZE, RF5C68_CHANNEL_COUNT,
    RF5C68_CLOCKS_PER_SAMPLE, RF5C68_FD_UNITY, RF5C68_FMTOWNS_CLOCK_10MHZ,
    RF5C68_FMTOWNS_CLOCK_8MHZ, RF5C68_LOOP_SENTINEL, RF5C68_WAVE_RAM_SIZE,
};

/// Configure channel `ch` registers cleanly via `CTRL` channel-select mode (`0xC0 | ch`).
#[allow(clippy::too_many_arguments)]
fn setup_channel(
    chip: &mut Rf5c68,
    ch: u8,
    env: u8,
    pan: u8,
    fd: u16,
    loop_start: u16,
    start_page: u8,
) {
    let prev_enable = if chip.sound_enabled() {
        reg::CTRL_ENABLE
    } else {
        0
    };
    chip.write_reg(
        reg::CTRL,
        prev_enable | reg::CTRL_CHANNEL_SELECT | (ch & 0x07),
    );
    chip.write_reg(reg::ENV, env);
    chip.write_reg(reg::PAN, pan);
    chip.write_reg(reg::FDL, (fd & 0xFF) as u8);
    chip.write_reg(reg::FDH, (fd >> 8) as u8);
    chip.write_reg(reg::LSL, (loop_start & 0xFF) as u8);
    chip.write_reg(reg::LSH, (loop_start >> 8) as u8);
    chip.write_reg(reg::ST, start_page);
}

#[test]
fn power_on_defaults_and_resets() {
    let fm8 = Rf5c68::new_fmtowns_8mhz();
    assert_eq!(fm8.variant(), Rf5c68Variant::Rf5c68);
    assert_eq!(fm8.clock_hz(), RF5C68_FMTOWNS_CLOCK_8MHZ);
    assert_eq!(fm8.clocks_per_sample(), RF5C68_CLOCKS_PER_SAMPLE);
    assert!((fm8.sample_rate_hz() - (8_000_000.0 / 384.0)).abs() < 1e-6);
    assert!(!fm8.sound_enabled());
    assert_eq!(fm8.channel_on_off_reg(), 0xFF);
    assert_eq!(fm8.active_channel_mask(), 0x00);
    assert_eq!(fm8.selected_channel(), 0);
    assert_eq!(fm8.current_wave_bank(), 0);
    assert!(fm8.wave_ram().iter().all(|&b| b == 0));

    let fm10 = Rf5c68::new_fmtowns_10mhz();
    assert_eq!(fm10.variant(), Rf5c68Variant::Rf5c68);
    assert_eq!(fm10.clock_hz(), RF5C68_FMTOWNS_CLOCK_10MHZ);
    assert!((fm10.sample_rate_hz() - (10_000_000.0 / 384.0)).abs() < 1e-6);

    let mut mcd = Rf5c68::new_mcd();
    assert_eq!(mcd.variant(), Rf5c68Variant::Rf5c164);
    assert_eq!(mcd.clock_hz(), RF5C164_MCD_CLOCK_HZ);
    assert!((mcd.sample_rate_hz() - (12_500_000.0 / 384.0)).abs() < 1e-6);

    // Write Wave RAM and enable sound, then verify soft_reset preserves RAM while reset clears it.
    mcd.write_wave_ram(0x1234, 0xFE);
    setup_channel(&mut mcd, 2, 0xFF, 0xFF, RF5C68_FD_UNITY, 0x1234, 0x12);
    mcd.write_reg(reg::CTRL, reg::CTRL_ENABLE | reg::CTRL_CHANNEL_SELECT | 2);
    mcd.write_reg(reg::ON_OFF, !(1 << 2));
    assert_eq!(mcd.active_channel_mask(), 1 << 2);

    mcd.soft_reset();
    assert!(!mcd.sound_enabled());
    assert_eq!(mcd.channel_on_off_reg(), 0xFF);
    assert_eq!(mcd.read_wave_ram(0x1234), 0xFE);

    mcd.reset();
    assert_eq!(mcd.read_wave_ram(0x1234), 0x00);
    assert_eq!(mcd.variant(), Rf5c68Variant::Rf5c164);
    assert_eq!(mcd.clock_hz(), RF5C164_MCD_CLOCK_HZ);
}

#[test]
fn sign_magnitude_decoding_and_encoding_edge_cases() {
    // Both -0 (0x00) and +0 (0x80) decode cleanly to 0.
    assert_eq!(decode_sign_magnitude(0x00), 0);
    assert_eq!(decode_sign_magnitude(0x80), 0);
    assert_eq!(decode_wave_byte(0x00), Some(0));
    assert_eq!(decode_wave_byte(0x80), Some(0));

    // Boundary magnitudes.
    assert_eq!(decode_sign_magnitude(0x01), -1);
    assert_eq!(decode_sign_magnitude(0x7F), -127);
    assert_eq!(decode_sign_magnitude(0x81), 1);
    assert_eq!(decode_sign_magnitude(0xFE), 126);
    assert_eq!(decode_wave_byte(0x7F), Some(-127));
    assert_eq!(decode_wave_byte(0xFE), Some(126));

    // 0xFF is the loop-stop sentinel.
    assert_eq!(decode_wave_byte(RF5C68_LOOP_SENTINEL), None);
    assert_eq!(decode_sign_magnitude(0xFF), 127);

    // Exhaustive check across all 256 byte values.
    for b in 0u8..=255 {
        let mag = (b & 0x7F) as i8;
        let expected = if (b & 0x80) != 0 { mag } else { -mag };
        assert_eq!(decode_sign_magnitude(b), expected);
        if b == 0xFF {
            assert_eq!(decode_wave_byte(b), None);
        } else {
            assert_eq!(decode_wave_byte(b), Some(expected));
        }
    }

    // Encoder never emits 0xFF and clamps extremes safely.
    assert_eq!(encode_sign_magnitude(127), 0xFE);
    assert_eq!(encode_sign_magnitude(126), 0xFE);
    assert_eq!(encode_sign_magnitude(1), 0x81);
    assert_eq!(encode_sign_magnitude(0), 0x80);
    assert_eq!(encode_sign_magnitude(-1), 0x01);
    assert_eq!(encode_sign_magnitude(-127), 0x7F);
    assert_eq!(encode_sign_magnitude(-128), 0x7F);

    for s in -127i8..=126i8 {
        let encoded = encode_sign_magnitude(s);
        assert_ne!(encoded, RF5C68_LOOP_SENTINEL);
        assert_eq!(decode_wave_byte(encoded), Some(s));
    }
}

#[test]
fn sign_magnitude_zero_dc_bias_symmetry() {
    let mut chip = Rf5c68::new_mcd();
    // Put paired +mag and -mag samples including tiny values that round to 0 under >> 5.
    let pairs: &[(u8, u8, u8, u8)] = &[
        (0x80, 0x00, 0xFF, 0xFF), // +0 vs -0
        (0x81, 0x01, 0x01, 0x11), // tiny product: (1 * 1 * 1) >> 5 == 0 (no -1 DC bias!)
        (0x81, 0x01, 0xFF, 0xFF), // (1 * 255 * 15) >> 5 == 119 vs -119
        (0xFE, 0x7E, 0xFF, 0xFF), // (126 * 255 * 15) >> 5 == 15060 vs -15060
        (0xC0, 0x40, 0x80, 0x7A), // asymmetric pan & env
    ];

    chip.write_reg(reg::CTRL, reg::CTRL_ENABLE | reg::CTRL_CHANNEL_SELECT);
    for &(pos_b, neg_b, env, pan) in pairs {
        chip.write_wave_ram(0x0000, pos_b);
        chip.write_wave_ram(0x0001, neg_b);
        chip.write_reg(reg::ON_OFF, 0xFF);
        setup_channel(&mut chip, 0, env, pan, RF5C68_FD_UNITY, 0x0000, 0x00);
        chip.write_reg(reg::ON_OFF, 0xFE);

        let (pl, pr) = chip.step_sample_i32();
        let (nl, nr) = chip.step_sample_i32();
        assert_eq!(
            pl, -nl,
            "left symmetry failed for 0x{pos_b:02X}/0x{neg_b:02X}"
        );
        assert_eq!(
            pr, -nr,
            "right symmetry failed for 0x{pos_b:02X}/0x{neg_b:02X}"
        );
    }
}

#[test]
fn stereo_panning_nibble_order_and_levels() {
    let mut chip = Rf5c68::new_fmtowns_8mhz();
    // Constant +64 sample at 0x0000 with FD = 0 so it repeats forever.
    chip.write_wave_ram(0x0000, 0x80 | 64);
    chip.write_reg(reg::CTRL, reg::CTRL_ENABLE | reg::CTRL_CHANNEL_SELECT);

    // Low nibble = Left (0x0F -> full Left, silent Right).
    setup_channel(&mut chip, 0, 0xFF, 0x0F, 0x0000, 0x0000, 0x00);
    chip.write_reg(reg::ON_OFF, 0xFE);
    let expected_full = (64 * 255 * 15) >> 5; // 7650
    assert_eq!(chip.step_sample_i32(), (expected_full, 0));

    // High nibble = Right (0xF0 -> silent Left, full Right).
    chip.write_reg(reg::PAN, 0xF0);
    assert_eq!(chip.step_sample_i32(), (0, expected_full));

    // Mute (0x00 -> silent both).
    chip.write_reg(reg::PAN, 0x00);
    assert_eq!(chip.step_sample_i32(), (0, 0));

    // Exhaustive nibble verification for asymmetric L/R panning.
    for r in 0u8..=15 {
        for l in 0u8..=15 {
            chip.write_reg(reg::PAN, (r << 4) | l);
            let exp_l = (64 * 255 * i32::from(l)) >> 5;
            let exp_r = (64 * 255 * i32::from(r)) >> 5;
            assert_eq!(chip.step_sample_i32(), (exp_l, exp_r));
            assert_eq!(chip.channel(0).unwrap().pan_left(), l);
            assert_eq!(chip.channel(0).unwrap().pan_right(), r);
        }
    }
}

#[test]
fn all_eight_channels_independent_active_low_and_mixing() {
    let mut chip = Rf5c68::new_mcd();
    chip.write_reg(reg::CTRL, reg::CTRL_ENABLE | reg::CTRL_CHANNEL_SELECT);

    // Put distinct positive samples in 8 distinct 256-byte pages (`0x0100..0x0800`).
    let samples = [10u8, 20, 30, 40, 50, 60, 70, 80];
    let envs = [0x40u8, 0x60, 0x80, 0xA0, 0xB0, 0xC0, 0xE0, 0xFF];
    let pans = [0x1Fu8, 0x2E, 0x3D, 0x4C, 0x5B, 0x6A, 0x79, 0xF8];

    for ch in 0..RF5C68_CHANNEL_COUNT {
        let page = (ch + 1) as u8;
        let base = u16::from(page) << 8;
        chip.write_wave_ram(base, 0x80 | samples[ch]);
        chip.write_wave_ram(base + 1, samples[ch]); // negative on 2nd tick
        setup_channel(
            &mut chip,
            ch as u8,
            envs[ch],
            pans[ch],
            RF5C68_FD_UNITY,
            base,
            page,
        );
    }

    // Verify each individual channel using active-low ON/OFF mask.
    let mut total_l = 0i32;
    let mut total_r = 0i32;
    for ch in 0..RF5C68_CHANNEL_COUNT {
        chip.write_reg(reg::ON_OFF, !(1u8 << ch));
        assert_eq!(chip.active_channel_mask(), 1u8 << ch);
        let (l, r) = chip.step_sample_i32();
        let exp_l =
            (i32::from(samples[ch]) * i32::from(envs[ch]) * i32::from(pans[ch] & 0x0F)) >> 5;
        let exp_r =
            (i32::from(samples[ch]) * i32::from(envs[ch]) * i32::from((pans[ch] >> 4) & 0x0F)) >> 5;
        assert_eq!((l, r), (exp_l, exp_r), "channel {ch} mismatch");
        total_l += exp_l;
        total_r += exp_r;
    }

    // Disable all, then enable all 8 simultaneously (`ON/OFF = 0x00`).
    chip.write_reg(reg::ON_OFF, 0xFF);
    chip.write_reg(reg::ON_OFF, 0x00);
    assert_eq!(chip.active_channel_mask(), 0xFF);

    let (mix_l, mix_r) = chip.step_sample_i32();
    assert_eq!((mix_l, mix_r), (total_l, total_r));

    // Re-writing ON/OFF with ch0 still enabled must NOT restart ch0's address pointer!
    let ch0_addr_before = chip.channel(0).unwrap().current_addr();
    assert_eq!(ch0_addr_before, 0x0101);
    chip.write_reg(reg::ON_OFF, 0xFE); // keep ch0 ON, turn ch1..7 OFF
    assert_eq!(chip.channel(0).unwrap().current_addr(), 0x0101);
    // Next tick reads negative byte at 0x0101!
    let (l2, _) = chip.step_sample_i32();
    let exp_ch0_neg =
        -((i32::from(samples[0]) * i32::from(envs[0]) * i32::from(pans[0] & 0x0F)) >> 5);
    assert_eq!(l2, exp_ch0_neg);
}

#[test]
fn eight_channel_saturation_and_optional_dac_10bit() {
    let mut chip = Rf5c68::new_fmtowns_8mhz();
    chip.write_reg(reg::CTRL, reg::CTRL_ENABLE | reg::CTRL_CHANNEL_SELECT);

    // All 8 channels playing max positive (+126) at max ENV (255) & max PAN (0xFF).
    chip.write_wave_ram(0x0000, 0xFE);
    chip.write_wave_ram(0x0100, 0x7F); // max negative (-127)
    for ch in 0..8u8 {
        setup_channel(&mut chip, ch, 0xFF, 0xFF, 0x0000, 0x0000, 0x00);
    }
    chip.write_reg(reg::ON_OFF, 0x00);

    let (l32, r32) = chip.step_sample_i32();
    assert_eq!((l32, r32), (8 * 15_060, 8 * 15_060)); // +120,480
    assert_eq!(chip.current_sample_i16(), (i16::MAX, i16::MAX));

    // Switch all 8 channels to max negative (-127).
    chip.write_reg(reg::ON_OFF, 0xFF);
    for ch in 0..8u8 {
        setup_channel(&mut chip, ch, 0xFF, 0xFF, 0x0000, 0x0100, 0x01);
    }
    chip.write_reg(reg::ON_OFF, 0x00);
    let (nl32, nr32) = chip.step_sample_i32();
    assert_eq!((nl32, nr32), (8 * -15_180, 8 * -15_180)); // -121,440
    assert_eq!(chip.current_sample_i16(), (i16::MIN, i16::MIN));

    // Verify optional 10-bit symmetric DAC quantization mode.
    chip.set_dac_10bit(true);
    assert!(chip.dac_10bit());
    assert_eq!(chip.current_sample_i16(), (-32_768, -32_768));

    chip.write_reg(reg::ON_OFF, 0xFF);
    chip.write_wave_ram(0x0200, 0x81); // +1 -> (1 * 255 * 15) >> 5 = 119 -> quantized to 64
    chip.write_wave_ram(0x0201, 0x01); // -1 -> -119 -> quantized to -64
    setup_channel(&mut chip, 0, 0xFF, 0xFF, RF5C68_FD_UNITY, 0x0200, 0x02);
    chip.write_reg(reg::ON_OFF, 0xFE);
    assert_eq!(chip.step_sample_i16(), (64, 64));
    assert_eq!(chip.step_sample_i16(), (-64, -64));
}

#[test]
fn loop_sentinel_normal_loop_and_one_shot_stop() {
    let mut chip = Rf5c68::new_mcd();
    chip.write_reg(reg::CTRL, reg::CTRL_ENABLE | reg::CTRL_CHANNEL_SELECT);

    // Waveform at 0x0100: [intro +100, loop +40, loop -40, loop -80, $FF]
    // Loop start = 0x0101.
    let wave = [0x80 | 100, 0x80 | 40, 40, 80, RF5C68_LOOP_SENTINEL];
    chip.write_wave_ram_slice(0x0100, &wave);
    setup_channel(&mut chip, 0, 0x20, 0x11, RF5C68_FD_UNITY, 0x0101, 0x01);
    // With env=32 (0x20) and pan=1, (mag * 32 * 1) >> 5 == mag exactly!
    chip.write_reg(reg::ON_OFF, 0xFE);

    let mut out = Vec::new();
    for _ in 0..10 {
        out.push(chip.step_sample_i32().0);
    }
    // Intro +100, then click-free loop [+40, -40, -80] repeating with exact period 3!
    assert_eq!(out, vec![100, 40, -40, -80, 40, -40, -80, 40, -40, -80]);

    // Fractional FD (0.5x = 0x0400) verifies fractional bits reset cleanly on $FF loop.
    chip.write_reg(reg::ON_OFF, 0xFF);
    setup_channel(&mut chip, 0, 0x20, 0x11, 0x0400, 0x0101, 0x01);
    chip.write_reg(reg::ON_OFF, 0xFE);
    let mut half_out = Vec::new();
    for _ in 0..12 {
        half_out.push(chip.step_sample_i32().0);
    }
    assert_eq!(
        half_out,
        vec![100, 100, 40, 40, -40, -40, -80, -80, 40, 40, -40, -40]
    );

    // One-shot mode: LS points to a $FF byte (0x0202).
    // Place non-zero garbage at 0x0203 to prove playback NEVER walks past the $FF stop sentinel.
    chip.write_wave_ram_slice(0x0200, &[0x80 | 50, 25, RF5C68_LOOP_SENTINEL, 0xFE, 0xFE]);
    chip.write_reg(reg::ON_OFF, 0xFF);
    setup_channel(&mut chip, 0, 0x20, 0x11, RF5C68_FD_UNITY, 0x0202, 0x02);
    chip.write_reg(reg::ON_OFF, 0xFE);

    assert_eq!(chip.step_sample_i32(), (50, 50));
    assert_eq!(chip.step_sample_i32(), (-25, -25));
    for _ in 0..8 {
        assert_eq!(chip.step_sample_i32(), (0, 0));
        assert_eq!(chip.channel(0).unwrap().current_addr(), 0x0202);
    }

    // Streaming recovery: overwriting wave_ram[0x0202] with valid PCM resumes cleanly.
    chip.write_wave_ram(0x0202, 0x80 | 77);
    chip.write_wave_ram(0x0203, RF5C68_LOOP_SENTINEL);
    assert_eq!(chip.step_sample_i32(), (77, 77));
}

#[test]
fn wave_ram_64k_wraparound_without_sentinel() {
    let mut chip = Rf5c68::new_mcd();
    chip.write_reg(reg::CTRL, reg::CTRL_ENABLE | reg::CTRL_CHANNEL_SELECT);
    chip.write_wave_ram(0xFFFE, 0x80 | 10);
    chip.write_wave_ram(0xFFFF, 0x80 | 20);
    chip.write_wave_ram(0x0000, 0x80 | 30);
    chip.write_wave_ram(0x0001, 0x80 | 40);

    // Start at page 0xFF -> 0xFF00, step with FD = 0x7F00? Easier: loop from 0xFF00 sentinel to 0xFFFE!
    chip.write_wave_ram(0xFF00, RF5C68_LOOP_SENTINEL);
    setup_channel(&mut chip, 0, 0x20, 0x11, RF5C68_FD_UNITY, 0xFFFE, 0xFF);
    chip.write_reg(reg::ON_OFF, 0xFE);

    assert_eq!(chip.step_sample_i32(), (10, 10));
    assert_eq!(chip.channel(0).unwrap().current_addr(), 0xFFFF);
    assert_eq!(chip.step_sample_i32(), (20, 20));
    assert_eq!(chip.channel(0).unwrap().current_addr(), 0x0000);
    assert_eq!(chip.step_sample_i32(), (30, 30));
    assert_eq!(chip.channel(0).unwrap().current_addr(), 0x0001);
    assert_eq!(chip.step_sample_i32(), (40, 40));
}

#[test]
fn four_kib_bank_switching_ctrl_latch_independence_and_dma_helpers() {
    let mut chip = Rf5c68::new_fmtowns_8mhz();

    // Selecting channel preserves wave_bank; selecting wave_bank preserves selected_channel.
    chip.write_reg(reg::CTRL, reg::CTRL_ENABLE | 0x0B); // bit 6 = 0 -> bank 11
    assert!(chip.sound_enabled());
    assert_eq!(chip.current_wave_bank(), 11);
    assert_eq!(chip.selected_channel(), 0);

    chip.write_reg(reg::CTRL, reg::CTRL_ENABLE | reg::CTRL_CHANNEL_SELECT | 5); // bit 6 = 1 -> ch 5
    assert_eq!(chip.selected_channel(), 5);
    assert_eq!(chip.current_wave_bank(), 11); // preserved!

    chip.write_reg(reg::CTRL, 0x04); // sound off, bit 6 = 0 -> bank 4
    assert!(!chip.sound_enabled());
    assert_eq!(chip.current_wave_bank(), 4);
    assert_eq!(chip.selected_channel(), 5); // preserved!

    // Write unique signatures across all 16 banks via unified 13-bit bus (0x1000..=0x1FFF).
    for bank in 0..RF5C68_BANK_COUNT as u8 {
        chip.write_bus(u16::from(reg::CTRL), bank);
        chip.write_bus(0x1000, bank.wrapping_mul(13).wrapping_add(1));
        chip.write_bus(0x1FFF, bank.wrapping_mul(17).wrapping_add(3));
    }

    // Verify via flat 64 KiB RAM, wave_bank_slice, and banked read_bus.
    for bank in 0..RF5C68_BANK_COUNT as u8 {
        let base = usize::from(bank) * RF5C68_BANK_SIZE;
        let first = bank.wrapping_mul(13).wrapping_add(1);
        let last = bank.wrapping_mul(17).wrapping_add(3);
        assert_eq!(chip.wave_ram()[base], first);
        assert_eq!(chip.wave_ram()[base + RF5C68_BANK_SIZE - 1], last);
        assert_eq!(chip.wave_bank_slice(bank)[0], first);
        assert_eq!(chip.wave_bank_slice(bank)[RF5C68_BANK_SIZE - 1], last);

        chip.write_reg(reg::CTRL, bank);
        assert_eq!(chip.read_bus(0x1000), first);
        assert_eq!(chip.read_bus(0x1FFF), last);
    }

    // Flat 64 KiB wrapping DMA helper (`0xFFFE -> 0x0001`).
    chip.write_wave_ram_slice(0xFFFE, &[0xAA, 0xBB, 0xCC, 0xDD]);
    let mut readback = [0u8; 4];
    chip.read_wave_ram_slice(0xFFFE, &mut readback);
    assert_eq!(readback, [0xAA, 0xBB, 0xCC, 0xDD]);
    assert_eq!(chip.read_wave_ram(0xFFFE), 0xAA);
    assert_eq!(chip.read_wave_ram(0xFFFF), 0xBB);
    assert_eq!(chip.read_wave_ram(0x0000), 0xCC);
    assert_eq!(chip.read_wave_ram(0x0001), 0xDD);

    // 4 KiB banked window wrapping DMA helper (Mega-CD CDC DMA into active bank 3).
    chip.set_wave_bank(3);
    chip.write_wave_window_slice(0x0FFE, &[0x11, 0x22, 0x33, 0x44]);
    assert_eq!(chip.read_wave_ram(0x3FFE), 0x11);
    assert_eq!(chip.read_wave_ram(0x3FFF), 0x22);
    assert_eq!(chip.read_wave_ram(0x3000), 0x33);
    assert_eq!(chip.read_wave_ram(0x3001), 0x44);
    assert_ne!(chip.read_wave_ram(0x4000), 0x33); // wrapped inside bank 3, did NOT spill to bank 4!
}

#[test]
fn channel_address_readback_registers_and_ctrl_halt() {
    let mut chip = Rf5c68::new_mcd();

    // Write-only registers ($00..=$0F) read back 0xFF.
    for r in 0x00..=0x0F {
        assert_eq!(chip.read_reg(r), 0xFF);
        assert_eq!(chip.read_bus(u16::from(r)), 0xFF);
    }

    // Program all 8 channels with distinct start pages and unity FD.
    for ch in 0..8usize {
        let page = (ch as u8 + 1) * 0x10;
        setup_channel(
            &mut chip,
            ch as u8,
            0x20,
            0x11,
            RF5C68_FD_UNITY,
            u16::from(page) << 8,
            page,
        );
        // While disabled, $10..$1F reflects ST << 8.
        assert_eq!(chip.read_reg(reg::ch_addr_lo(ch)), 0x00);
        assert_eq!(chip.read_reg(reg::ch_addr_hi(ch)), page);
    }

    // Enable channels in ON/OFF while global sound is still OFF (`CTRL` bit 7 == 0).
    chip.write_reg(reg::ON_OFF, 0x00);
    for _ in 0..5 {
        assert_eq!(chip.step_sample_i32(), (0, 0));
    }
    // Pointers MUST NOT advance while CTRL bit 7 is 0!
    assert_eq!(chip.read_reg(reg::ch_addr_lo(0)), 0x00);
    assert_eq!(chip.read_reg(reg::ch_addr_hi(0)), 0x10);

    // Enable global sound and advance 7 samples.
    chip.write_reg(reg::CTRL, reg::CTRL_ENABLE | reg::CTRL_CHANNEL_SELECT);
    for _ in 0..7 {
        let _ = chip.step_sample_i32();
    }
    for ch in 0..8usize {
        let page = (ch as u8 + 1) * 0x10;
        let lo = chip.read_bus(u16::from(reg::ch_addr_lo(ch)));
        let hi = chip.read_bus(u16::from(reg::ch_addr_hi(ch)));
        assert_eq!(u16::from_le_bytes([lo, hi]), (u16::from(page) << 8) + 7);
    }
}

#[test]
fn fmtowns_vs_mcd_clock_and_bresenham_stepping_zero_drift() {
    // 1. Direct chip-clock /384 stepping & split-cycle invariance.
    let mut a = Rf5c68::new_mcd();
    let mut b = Rf5c68::new_mcd();
    for chip in [&mut a, &mut b] {
        chip.write_wave_ram_slice(0x0000, &[0x80 | 10, 0x80 | 20, 0x80 | 30, 40, 0xFF]);
        chip.write_reg(reg::CTRL, reg::CTRL_ENABLE | reg::CTRL_CHANNEL_SELECT);
        setup_channel(chip, 0, 0x40, 0xFF, RF5C68_FD_UNITY, 0x0000, 0x00);
        chip.write_reg(reg::ON_OFF, 0xFE);
    }

    let mut out_a = Vec::new();
    let count_a = a.step_cycles_i16(384 * 5 + 123, |l, r| out_a.push((l, r)));
    assert_eq!(count_a, 5);
    assert_eq!(a.clock_accum(), 123);

    let mut out_b = Vec::new();
    let c1 = b.step_cycles_i16(100, |l, r| out_b.push((l, r)));
    let c2 = b.step_cycles_i16(384 * 3 + 50, |l, r| out_b.push((l, r)));
    let c3 = b.step_cycles_i16(384 * 2 - 27, |l, r| out_b.push((l, r)));
    assert_eq!(c1 + c2 + c3, 5);
    assert_eq!(b.clock_accum(), 123);
    assert_eq!(out_a, out_b);

    // 2. FM Towns 8 MHz stepped from 16 MHz 386DX clock over 3 seconds:
    //    exact 3 * 8_000_000 / 384 = 62,500 samples with 0 remainder!
    let mut fm8 = Rf5c68::new_fmtowns_8mhz();
    let mut fm8_samples = 0u32;
    for _ in 0..3 {
        fm8_samples += fm8.step_external_cycles_hold(16_000_000, 16_000_000);
    }
    assert_eq!(fm8_samples, 62_500);
    assert_eq!(fm8.bresenham_accum(), 0);

    // 3. FM Towns 10 MHz stepped from 20 MHz 386DX clock over 3 seconds:
    //    exact 3 * 10_000_000 / 384 = 78,125 samples with 0 remainder!
    let mut fm10 = Rf5c68::new_fmtowns_10mhz();
    let mut fm10_samples = 0u32;
    for _ in 0..3 {
        fm10_samples += fm10.step_external_cycles_hold(20_000_000, 20_000_000);
    }
    assert_eq!(fm10_samples, 78_125);
    assert_eq!(fm10.bresenham_accum(), 0);

    // 4. Mega-CD 12.5 MHz RF5C164 stepped from 12.5 MHz Sub-68k over 12 seconds:
    //    exact 12 * 12_500_000 / 384 = 390,625 samples with 0 remainder!
    let mut mcd = Rf5c68::new_mcd();
    let mut mcd_samples = 0u32;
    for _ in 0..12 {
        mcd_samples += mcd.step_external_cycles_hold(12_500_000, 12_500_000);
    }
    assert_eq!(mcd_samples, 390_625);
    assert_eq!(mcd.bresenham_accum(), 0);

    // 5. Host 48 kHz Bresenham stepping over exact rational periods.
    let mut fm8_host = Rf5c68::new_fmtowns_8mhz();
    for _ in 0..(48_000 * 3) {
        let _ = fm8_host.step_host_sample_i16(48_000);
    }
    assert_eq!(fm8_host.total_samples(), 62_500);
    assert_eq!(fm8_host.bresenham_accum(), 0);

    let mut mcd_host = Rf5c68::new_mcd();
    for _ in 0..(48_000 * 12) {
        let _ = mcd_host.step_host_sample_i16(48_000);
    }
    assert_eq!(mcd_host.total_samples(), 390_625);
    assert_eq!(mcd_host.bresenham_accum(), 0);

    // 6. Downsampling host rate (host_rate < native_rate) averages multiple internal samples cleanly.
    let mut down = Rf5c68::new_mcd();
    down.write_wave_ram_slice(0x0000, &[0x80 | 60, 0x80 | 60, 0x80 | 60, 0x80 | 60, 0xFF]);
    down.write_reg(reg::CTRL, reg::CTRL_ENABLE | reg::CTRL_CHANNEL_SELECT);
    setup_channel(&mut down, 0, 0x20, 0x11, RF5C68_FD_UNITY, 0x0000, 0x00);
    down.write_reg(reg::ON_OFF, 0xFE);
    let (dl, dr) = down.step_host_sample_i32(10_000); // 32552 / 10000 = 3 internal samples averaged
    assert_eq!((dl, dr), (60, 60));
    assert_eq!(down.total_samples(), 3);
}

#[test]
fn savestate_snapshot_and_serde_roundtrip_bit_exact() {
    let mut chip = Rf5c68::new_mcd();
    // Populate distinct bytes across all 16 Wave RAM banks (64 KiB).
    for bank in 0..RF5C68_BANK_COUNT {
        let base = bank * RF5C68_BANK_SIZE;
        for off in 0..64 {
            let val = ((bank * 31 + off * 7) & 0xFE) as u8;
            chip.wave_ram_mut()[base + off] = val;
        }
        chip.wave_ram_mut()[base + 64] = RF5C68_LOOP_SENTINEL;
    }

    chip.write_reg(reg::CTRL, reg::CTRL_ENABLE | 0x07); // bank 7
    for ch in 0..RF5C68_CHANNEL_COUNT as u8 {
        let page = ch * 0x10;
        let fd = 0x0400 + u16::from(ch) * 0x0180;
        let loop_start = (u16::from(page) << 8) + u16::from(ch) * 3;
        setup_channel(
            &mut chip,
            ch,
            0x30 + ch * 0x14,
            ((15 - ch) << 4) | (ch + 1),
            fd,
            loop_start,
            page,
        );
    }
    chip.write_reg(reg::ON_OFF, 0x00);

    // Advance into a mid-sample fractional state on both clock accumulators.
    let _ = chip.step_cycles_hold(384 * 37 + 199);
    let _ = chip.step_external_cycles_hold(123_456, 53_693_175);

    let snap = chip.save_snapshot();
    assert_eq!(snap.wave_ram.len(), RF5C68_WAVE_RAM_SIZE);

    // Snapshot restore parity.
    let mut restored = Rf5c68::new_fmtowns_8mhz();
    restored.load_snapshot(&snap);
    assert_eq!(chip, restored);

    let mut orig_out = [(0i16, 0i16); 256];
    let mut rest_out = [(0i16, 0i16); 256];
    chip.step_samples_i16(&mut orig_out);
    restored.step_samples_i16(&mut rest_out);
    assert_eq!(orig_out, rest_out);
    assert_eq!(chip, restored);

    // Sanitization handles truncated Wave RAM and out-of-range fields safely.
    let mut bad_snap = snap.clone();
    bad_snap.clock_hz = 0;
    bad_snap.selected_channel = 0xFF;
    bad_snap.wave_bank = 0xFF;
    bad_snap.clock_accum = 9999;
    bad_snap.wave_ram.truncate(128);
    let mut sanitized = Rf5c68::new_mcd();
    sanitized.load_snapshot(&bad_snap);
    assert_eq!(sanitized.clock_hz(), 1);
    assert_eq!(sanitized.selected_channel(), 7);
    assert_eq!(sanitized.current_wave_bank(), 15);
    assert!(sanitized.clock_accum() < RF5C68_CLOCKS_PER_SAMPLE);
    assert_eq!(sanitized.wave_ram().len(), RF5C68_WAVE_RAM_SIZE);
    assert_eq!(sanitized.read_wave_ram(128), 0);

    #[cfg(feature = "serde")]
    {
        // Compact binary postcard round-trip (both snapshot and direct Rf5c68).
        let snap_bin = postcard::to_allocvec(&snap).expect("postcard serialize snapshot");
        let snap_de: crate::Rf5c68Snapshot =
            postcard::from_bytes(&snap_bin).expect("postcard deserialize snapshot");
        assert_eq!(snap, snap_de);

        let chip_bin = postcard::to_allocvec(&chip).expect("postcard serialize chip");
        let mut chip_de: Rf5c68 =
            postcard::from_bytes(&chip_bin).expect("postcard deserialize chip");
        assert_eq!(chip, chip_de);

        // JSON round-trip (both snapshot and direct Rf5c68).
        let snap_json = serde_json::to_string(&snap).expect("json serialize snapshot");
        let snap_json_de: crate::Rf5c68Snapshot =
            serde_json::from_str(&snap_json).expect("json deserialize snapshot");
        assert_eq!(snap, snap_json_de);

        let chip_json = serde_json::to_string(&chip).expect("json serialize chip");
        let mut chip_json_de: Rf5c68 =
            serde_json::from_str(&chip_json).expect("json deserialize chip");
        assert_eq!(chip, chip_json_de);

        // Bit-exact continuation after postcard & JSON restore.
        let mut a_post = [(0i32, 0i32); 128];
        let mut b_post = [(0i32, 0i32); 128];
        let mut c_post = [(0i32, 0i32); 128];
        chip.step_samples_i32(&mut a_post);
        chip_de.step_samples_i32(&mut b_post);
        chip_json_de.step_samples_i32(&mut c_post);
        assert_eq!(a_post, b_post);
        assert_eq!(a_post, c_post);

        // Direct Rf5c68 deserialization rejects truncated Wave RAM payloads cleanly.
        let mut bad_json_val: serde_json::Value =
            serde_json::from_str(&chip_json).expect("parse chip json value");
        bad_json_val["wave_ram"] = serde_json::json!(vec![0u8; 32]);
        let bad_res: Result<Rf5c68, _> = serde_json::from_value(bad_json_val);
        assert!(bad_res.is_err(), "truncated wave_ram must be rejected");
    }
}

#[test]
fn live_st_write_and_external_clock_split_invariance() {
    // 1. Writing ST while channel is playing must NOT disturb the live pointer;
    //    new ST takes effect on the next OFF -> ON transition.
    let mut chip = Rf5c68::new_mcd();
    chip.write_wave_ram_slice(0x0100, &[0x80 | 10, 0x80 | 20, 0x80 | 30, 0xFF]);
    chip.write_wave_ram_slice(0x0500, &[0x80 | 90, 0x80 | 95, 0xFF]);
    chip.write_reg(reg::CTRL, reg::CTRL_ENABLE | reg::CTRL_CHANNEL_SELECT);
    setup_channel(&mut chip, 0, 0x20, 0x11, RF5C68_FD_UNITY, 0x0100, 0x01);
    chip.write_reg(reg::ON_OFF, 0xFE);

    assert_eq!(chip.step_sample_i32(), (10, 10));
    assert_eq!(chip.channel(0).unwrap().current_addr(), 0x0101);
    chip.write_reg(reg::ST, 0x05); // update ST while playing
    assert_eq!(chip.channel(0).unwrap().current_addr(), 0x0101);
    assert_eq!(chip.step_sample_i32(), (20, 20)); // uninterrupted!

    // Turn OFF then ON: loads new ST (0x05 -> 0x0500).
    chip.write_reg(reg::ON_OFF, 0xFF);
    assert_eq!(chip.channel(0).unwrap().current_addr(), 0x0500);
    chip.write_reg(reg::ON_OFF, 0xFE);
    assert_eq!(chip.step_sample_i32(), (90, 90));
    assert_eq!(chip.step_sample_i32(), (95, 95));

    // 2. External clock Bresenham stepping split-run invariance across i16/i32 & f32 callbacks.
    let mut bulk = Rf5c68::new_mcd();
    let mut split = Rf5c68::new_mcd();
    let mut cyc_i32 = Rf5c68::new_mcd();
    let mut cyc_f32 = Rf5c68::new_mcd();
    for c in [&mut bulk, &mut split, &mut cyc_i32, &mut cyc_f32] {
        c.write_wave_ram_slice(0x0000, &[0x80 | 30, 60, 0x80 | 90, 120, 0xFF]);
        c.write_reg(reg::CTRL, reg::CTRL_ENABLE | reg::CTRL_CHANNEL_SELECT);
        setup_channel(c, 0, 0x80, 0xF7, 0x0A00, 0x0000, 0x00);
        c.write_reg(reg::ON_OFF, 0xFE);
    }

    const NTSC_MD_MASTER_HZ: u32 = 53_693_175;
    let mut bulk_out = Vec::new();
    let n_bulk = bulk.step_external_cycles_i32(895_000, NTSC_MD_MASTER_HZ, |l, r| {
        bulk_out.push((l, r));
    });

    let mut split_out = Vec::new();
    let mut n_split = 0u32;
    for chunk in [123_456u32, 234_567, 345_678, 191_299] {
        n_split += split.step_external_cycles_i32(chunk, NTSC_MD_MASTER_HZ, |l, r| {
            split_out.push((l, r));
        });
    }
    assert_eq!(n_bulk, n_split);
    assert_eq!(bulk_out, split_out);
    assert_eq!(bulk.bresenham_accum(), split.bresenham_accum());

    // step_cycles_i32 and step_cycles_f32 consistency with current_sample_* accessors.
    let mut out32 = Vec::new();
    let mut outf = Vec::new();
    assert_eq!(
        cyc_i32.step_cycles_i32(384 * 6, |l, r| out32.push((l, r))),
        6
    );
    assert_eq!(
        cyc_f32.step_cycles_f32(384 * 6, |l, r| outf.push((l, r))),
        6
    );
    assert_eq!(cyc_i32.current_sample_i32(), *out32.last().unwrap());
    assert_eq!(cyc_f32.current_sample_f32(), *outf.last().unwrap());

    // Host sample f32 matches step_host_sample_i16 / 32768.0.
    let mut h_i16 = Rf5c68::new_fmtowns_8mhz();
    let mut h_f32 = Rf5c68::new_fmtowns_8mhz();
    for c in [&mut h_i16, &mut h_f32] {
        c.write_wave_ram_slice(0x0000, &[0x80 | 55, 55, 0xFF]);
        c.write_reg(reg::CTRL, reg::CTRL_ENABLE | reg::CTRL_CHANNEL_SELECT);
        setup_channel(c, 0, 0xFF, 0x8F, 0x0800, 0x0000, 0x00);
        c.write_reg(reg::ON_OFF, 0xFE);
    }
    for _ in 0..32 {
        let (li, ri) = h_i16.step_host_sample_i16(48_000);
        let (lf, rf) = h_f32.step_host_sample_f32(48_000);
        assert_eq!(lf, f32::from(li) * (1.0 / 32_768.0));
        assert_eq!(rf, f32::from(ri) * (1.0 / 32_768.0));
    }
}

#[test]
fn golden_polyphonic_deterministic_stream_and_interleaved_buffers() {
    let mut chip = Rf5c68::new_fmtowns_8mhz();

    // Build 4 deterministic harmonic sign-magnitude waveforms in Wave RAM.
    for ch in 0..4usize {
        let base = (ch + 1) * 256;
        let len = 16 + ch * 8;
        for i in 0..len {
            let phase = (i * 4) % len;
            let val: i8 = if phase < len / 2 {
                ((phase as i32 * 100) / (len as i32 / 2)) as i8
            } else {
                -(((phase - len / 2) as i32 * 100) / (len as i32 / 2)) as i8
            };
            chip.wave_ram_mut()[base + i] = encode_sign_magnitude(val);
        }
        chip.wave_ram_mut()[base + len] = RF5C68_LOOP_SENTINEL;
    }

    chip.write_reg(reg::CTRL, reg::CTRL_ENABLE | reg::CTRL_CHANNEL_SELECT);
    setup_channel(&mut chip, 0, 0xA0, 0x4F, 0x0800, 0x0100, 0x01);
    setup_channel(&mut chip, 1, 0x90, 0xF4, 0x0600, 0x0200, 0x02);
    setup_channel(&mut chip, 2, 0x80, 0xCC, 0x0A80, 0x0300, 0x03);
    setup_channel(&mut chip, 3, 0x70, 0x88, 0x0440, 0x0400, 0x04);
    chip.write_reg(reg::ON_OFF, 0xF0); // ch0..ch3 ON, ch4..ch7 OFF

    // Verify interleaved i16 and f32 output APIs match direct step_sample_i16 bit-for-bit.
    let mut clone_i16 = chip.clone();
    let mut clone_f32 = chip.clone();

    let mut pairs = [(0i16, 0i16); 128];
    chip.step_samples_i16(&mut pairs);

    let mut inter_i16 = [0i16; 256];
    clone_i16.step_samples_interleaved_i16(&mut inter_i16);

    let mut inter_f32 = [0.0f32; 256];
    clone_f32.step_samples_interleaved_f32(&mut inter_f32);

    let mut non_zero_l = 0usize;
    let mut non_zero_r = 0usize;
    let mut has_pos = false;
    let mut has_neg = false;
    let mut fnv: u64 = 0xcbf2_9ce4_8422_2325;

    for (idx, &(l, r)) in pairs.iter().enumerate() {
        assert_eq!(inter_i16[idx * 2], l);
        assert_eq!(inter_i16[idx * 2 + 1], r);
        assert_eq!(inter_f32[idx * 2], f32::from(l) * (1.0 / 32_768.0));
        assert_eq!(inter_f32[idx * 2 + 1], f32::from(r) * (1.0 / 32_768.0));
        if l != 0 {
            non_zero_l += 1;
        }
        if r != 0 {
            non_zero_r += 1;
        }
        if l > 0 {
            has_pos = true;
        }
        if l < 0 {
            has_neg = true;
        }
        for b in l.to_le_bytes().into_iter().chain(r.to_le_bytes()) {
            fnv ^= u64::from(b);
            fnv = fnv.wrapping_mul(0x0000_0100_0000_01B3);
        }
    }

    assert!(non_zero_l > 96, "expected active stereo left signal");
    assert!(non_zero_r > 96, "expected active stereo right signal");
    assert!(has_pos && has_neg, "expected bipolar AC waveform");

    // Re-running identical setup produces bit-identical FNV-1a digest.
    let mut replay = Rf5c68::new_fmtowns_8mhz();
    replay.wave_ram_mut().copy_from_slice(chip.wave_ram());
    replay.write_reg(reg::CTRL, reg::CTRL_ENABLE | reg::CTRL_CHANNEL_SELECT);
    setup_channel(&mut replay, 0, 0xA0, 0x4F, 0x0800, 0x0100, 0x01);
    setup_channel(&mut replay, 1, 0x90, 0xF4, 0x0600, 0x0200, 0x02);
    setup_channel(&mut replay, 2, 0x80, 0xCC, 0x0A80, 0x0300, 0x03);
    setup_channel(&mut replay, 3, 0x70, 0x88, 0x0440, 0x0400, 0x04);
    replay.write_reg(reg::ON_OFF, 0xF0);

    let mut replay_fnv: u64 = 0xcbf2_9ce4_8422_2325;
    for _ in 0..128 {
        let (l, r) = replay.step_sample();
        for b in l.to_le_bytes().into_iter().chain(r.to_le_bytes()) {
            replay_fnv ^= u64::from(b);
            replay_fnv = replay_fnv.wrapping_mul(0x0000_0100_0000_01B3);
        }
    }
    assert_eq!(fnv, replay_fnv);
}

#[test]
fn loop_event_mask_tracks_ff_sentinel_one_shot_park_bank_wrap_and_snapshot() {
    let mut chip = Rf5c68::new_fmtowns_8mhz();
    assert_eq!(chip.peek_loop_event_mask(), 0);
    assert_eq!(chip.take_loop_event_mask(), 0);

    chip.write_reg(reg::CTRL, reg::CTRL_ENABLE | reg::CTRL_CHANNEL_SELECT);

    // 1. Looping channel (ch 0): 3 samples at 0x0100..0x0102 + $FF at 0x0103, LS = 0x0100.
    chip.write_wave_ram_slice(
        0x0100,
        &[0x80 | 10, 0x80 | 20, 0x80 | 30, RF5C68_LOOP_SENTINEL],
    );
    setup_channel(&mut chip, 0, 0x20, 0x11, RF5C68_FD_UNITY, 0x0100, 0x01);

    // 2. One-shot channel (ch 2): 2 samples at 0x0200..0x0201 + $FF at 0x0202, LS = 0x0202 ($FF).
    chip.write_wave_ram_slice(0x0200, &[0x80 | 40, 0x80 | 50, RF5C68_LOOP_SENTINEL]);
    setup_channel(&mut chip, 2, 0x20, 0x11, RF5C68_FD_UNITY, 0x0202, 0x02);

    // 3. 4 KiB bank boundary crossing channel (ch 5): starts at 0x0FFE -> crosses 0x0FFF->0x1000!
    // Use $FF at 0x0F00 to jump into 0x0FFE cleanly, or start at page 0x0F with FD=0x8000 (16 B/step).
    // Even simpler: start at page 0x0F (0x0F00) with FD = 0x8000 (16 B/sample):
    // 16 samples reach 0x0F00 + 16*16 = 0x1000 -> crosses bank 0 -> bank 1 on sample 15!
    for addr in 0x0F00u16..=0x1020 {
        chip.write_wave_ram(addr, 0x80 | 5);
    }
    setup_channel(&mut chip, 5, 0x20, 0x11, 0x8000, 0x0F00, 0x0F);

    // Enable ch 0, ch 2, ch 5 (active-low).
    chip.write_reg(reg::ON_OFF, !((1 << 0) | (1 << 2) | (1 << 5)));

    // Sample 0 & 1: ch0 plays 0x0100..0x0101, ch2 plays 0x0200..0x0201, ch5 in bank 0 -> no events.
    chip.step_sample_i32();
    chip.step_sample_i32();
    assert_eq!(chip.take_loop_event_mask(), 0);

    // Sample 2: ch2 hits $FF at 0x0202 and parks -> bit 2 fires! ch0 plays 0x0102.
    chip.step_sample_i32();
    assert_eq!(chip.peek_loop_event_mask(), 1 << 2);
    assert_eq!(chip.take_loop_event_mask(), 1 << 2);
    assert_eq!(chip.take_loop_event_mask(), 0);

    // Sample 3: ch0 hits $FF at 0x0103 and loops -> bit 0 fires!
    // ch2 stays parked at $FF -> MUST NOT re-fire bit 2!
    chip.step_sample_i32();
    assert_eq!(chip.take_loop_event_mask(), 1 << 0);

    // Samples 4..15: ch0 loops again on sample 6, 9, 12, 15; ch5 crosses 0x0FF0->0x1000 on sample 15!
    let mut seen_ch5 = false;
    let mut ch0_loops = 0u32;
    for _ in 4..16 {
        chip.step_sample_i32();
        let ev = chip.take_loop_event_mask();
        assert_eq!(ev & (1 << 2), 0, "parked one-shot ch2 must not re-fire IRQ");
        if (ev & (1 << 0)) != 0 {
            ch0_loops += 1;
        }
        if (ev & (1 << 5)) != 0 {
            seen_ch5 = true;
        }
    }
    assert_eq!(ch0_loops, 4, "looping ch0 must fire on every $FF loop wrap");
    assert!(
        seen_ch5,
        "ch5 must fire on 4 KiB bank boundary crossing 0x0FFF->0x1000"
    );

    // Streaming refill on ch2: overwriting parked $FF at 0x0202 re-arms and fires again on 0x0203=$FF!
    chip.write_wave_ram(0x0202, 0x80 | 60);
    chip.write_wave_ram(0x0203, RF5C68_LOOP_SENTINEL);
    chip.step_sample_i32(); // plays 0x0202
    assert_eq!(chip.take_loop_event_mask() & (1 << 2), 0);
    chip.step_sample_i32(); // hits 0x0203=$FF -> re-fires bit 2!
    assert_ne!(chip.take_loop_event_mask() & (1 << 2), 0);

    // SaveState snapshot preserves pending loop_event_mask and parked state bit-exactly.
    chip.step_sample_i32();
    let snap = chip.save_snapshot();
    let mut restored = Rf5c68::new_fmtowns_8mhz();
    restored.load_snapshot(&snap);
    assert_eq!(chip, restored);
    assert_eq!(chip.take_loop_event_mask(), restored.take_loop_event_mask());
    for _ in 0..8 {
        assert_eq!(chip.step_sample_i32(), restored.step_sample_i32());
        assert_eq!(chip.take_loop_event_mask(), restored.take_loop_event_mask());
    }
}
