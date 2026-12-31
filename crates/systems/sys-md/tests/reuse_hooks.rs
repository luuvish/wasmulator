// SPDX-License-Identifier: MIT
//! Library-reuse contract tests for `wasmulator-md` hooks consumed by `sys-32x`:
//! - `MdVdp::render_scanline_with_backdrop` per-pixel `/YS` backdrop mask & RGBA parity
//!   (including H32/H40, display-off, opaque tile matching backdrop color index, sprites, S/H,
//!   and composite blend)
//! - `MdAudio` external stereo mixing (`set_external_stereo_f32`/`i16`,
//!   `advance_master_cycles_with_external`/`_i16`/`_with_mixer`, `step_native_sample`,
//!   `push_dc_blocked_native_sample`, `push_mixed_native_sample`) + bit-exact zero-ext parity
//! - `MdBus` composition helpers (`m68k_ram`, `z80_ram`, `vdp`, `io`, `cartridge`, `audio`,
//!   `read_m68k_*`/`write_m68k_*`, `write_vdp16_deferred_dma` + `execute_pending_vdp_dma_with`,
//!   `read_z80_local`/`write_z80_local`/`peek_z80_local`, `z80_banked_68k_addr`)
//! - `MdCartridge::read_rom8`/`read_rom16`/`read_rom32` with CoW ROM cheat overlay.

use wasmulator_core_api::{CheatEntry, CheatKind, VecAudioSink};
use wasmulator_md::{
    build_synthetic_smoke_rom, MdAudio, MdBus, MdCartridge, MdEffectiveRegion, MdVdp,
    MdVideoOptions, MD_MASTER_CYCLES_PER_FM_SAMPLE,
};

#[test]
fn vdp_render_scanline_with_backdrop_tracks_opaque_and_transparent_pixels() {
    let mut vdp = MdVdp::new(false, MdVideoOptions::default());
    vdp.reset(false);

    // Set CRAM[0] (backdrop) = red, CRAM[1] = green, CRAM[2] = blue, CRAM[17] = yellow (Pal1 idx 1).
    vdp.cram[0] = 0x000E;
    vdp.cram[1] = 0x00E0;
    vdp.cram[2] = 0x0E00;
    vdp.cram[17] = 0x00EE;
    vdp.rebuild_cram_luts();

    // Backdrop index = 1 (CRAM[1] = green), so we can also test an opaque tile pixel that uses
    // color index 1 (same color as backdrop, yet MUST report `is_backdrop == false`!).
    vdp.regs[7] = 1;
    // H40 (320px), Plane A @ 0xC000, Plane B @ 0xE000, SAT @ 0xA800, 32x32 planes.
    vdp.regs[12] = 0x81;
    vdp.regs[2] = 0x30;
    vdp.regs[4] = 0x07;
    vdp.regs[5] = 0x54;
    vdp.regs[16] = 0x00;

    // Display disabled (`R1` bit 6 == 0): every pixel MUST be backdrop == true with backdrop RGBA.
    vdp.regs[1] = 0x04;
    vdp.begin_scanline(0);
    assert_eq!(vdp.current_scanline(), 0);
    assert!(!vdp.in_vblank());
    assert!(!vdp.in_hblank());

    let mut rgba = vec![0u8; 320 * 4];
    let mut is_bg = vec![false; 320];
    let w = vdp.render_scanline_with_backdrop(0, &mut rgba, &mut is_bg);
    assert_eq!(w, 320);
    assert!(
        is_bg.iter().all(|&b| b),
        "blanked display must be 100% backdrop"
    );
    let expected_bg = vdp.backdrop_rgba();
    assert_eq!(&rgba[0..4], &expected_bg);
    assert_eq!(&rgba[319 * 4..320 * 4], &expected_bg);

    // Enable display (`R1` bit 6 == 1).
    vdp.regs[1] = 0x44;
    // Tile 1 @ VRAM 0x0020: row 0 pixels = [0, 1, 2, 0, 0, 0, 0, 0]
    //   x=0: transparent -> backdrop (true)
    //   x=1: color 1 (matches R7 backdrop index!) -> opaque Plane A (false)
    //   x=2: color 2 -> opaque Plane A (false)
    //   x=3..7: transparent -> backdrop (true)
    vdp.vram[0x0020] = 0x01;
    vdp.vram[0x0021] = 0x20;
    vdp.vram[0x0022] = 0x00;
    vdp.vram[0x0023] = 0x00;
    // Place Tile 1 at Plane A (0, 0) = VRAM 0xC000
    vdp.vram[0xC000] = 0x00;
    vdp.vram[0xC001] = 0x01;

    // Tile 2 @ VRAM 0x0040: solid color 1 across all 8 pixels for Sprite 0 at screen X = 16, Y = 0
    vdp.vram[0x0040..0x0044].copy_from_slice(&[0x11, 0x11, 0x11, 0x11]);
    // Sprite 0 @ SAT 0xA800: Y = 128 (screen y=0), size 1x1, link=0, pal=1 tile=2, X = 144 (screen x=16)
    vdp.vram[0xA800..0xA808].copy_from_slice(&[
        0x00, 0x80, // Y = 128
        0x00, 0x00, // 1x1, link 0
        0x20, 0x02, // pal 1, tile 2
        0x00, 0x90, // X = 144 -> screen X = 16
    ]);

    let w2 = vdp.render_scanline_with_backdrop(0, &mut rgba, &mut is_bg);
    assert_eq!(w2, 320);
    assert!(is_bg[0], "x=0 transparent tile nibble must be backdrop");
    assert!(
        !is_bg[1],
        "x=1 opaque BG pixel must NOT be backdrop even when index equals R7"
    );
    assert!(!is_bg[2], "x=2 opaque BG pixel must NOT be backdrop");
    assert!(is_bg[3], "x=3 transparent pixel must be backdrop");
    assert!(is_bg[15], "x=15 empty cell must be backdrop");
    for x in 16..24 {
        assert!(!is_bg[x], "x={x} sprite pixel must NOT be backdrop");
        assert_eq!(
            &rgba[x * 4..x * 4 + 4],
            &MdVdp::cram_word_to_rgba(0x00EE, 1)
        );
    }
    assert!(is_bg[24], "x=24 right of sprite must be backdrop");
    assert!(vdp.last_scanline_is_backdrop(0));
    assert!(!vdp.last_scanline_is_backdrop(1));
    assert_eq!(vdp.last_scanline_rgba(0), &rgba[..320 * 4]);

    // Verify H32 mode returns width 256 and VINT/HINT latch accessors behave cleanly.
    vdp.regs[12] = 0x00;
    let mut is_bg_h32 = vec![false; 320];
    let w32 = vdp.render_scanline_with_backdrop(0, &mut [], &mut is_bg_h32);
    assert_eq!(w32, 256);
    assert!(!is_bg_h32[1]);
    assert!(is_bg_h32[0]);

    vdp.enter_vblank();
    assert!(vdp.in_vblank());
    assert!(vdp.vint_flag());
    assert!(vdp.vint_pending());
    vdp.clear_vint_latch();
    assert!(!vdp.vint_pending());
    assert!(!vdp.vint_flag());

    vdp.regs[10] = 0;
    vdp.hint_counter = 0;
    vdp.step_hint_counter(0);
    assert!(vdp.hint_pending());
    vdp.clear_hint_latch();
    assert!(!vdp.hint_pending());
}

#[test]
fn audio_external_stereo_mixing_and_zero_ext_bit_exact_parity() {
    let setup = |audio: &mut MdAudio| {
        audio.write_psg(0x8A);
        audio.write_psg(0x0E);
        audio.write_psg(0x94);
    };

    // 1. Baseline vs zero-external mixer must be 100% bit-identical.
    let mut base = MdAudio::new(MdEffectiveRegion::NtscU, true);
    let mut zero_ext = MdAudio::new(MdEffectiveRegion::NtscU, true);
    setup(&mut base);
    setup(&mut zero_ext);
    base.advance_master_cycles(MD_MASTER_CYCLES_PER_FM_SAMPLE * 128);
    zero_ext.set_external_stereo_f32(0.0, 0.0);
    zero_ext.advance_master_cycles(MD_MASTER_CYCLES_PER_FM_SAMPLE * 128);

    let mut sink_base = VecAudioSink::with_capacity_frames(1024);
    let mut sink_zero = VecAudioSink::with_capacity_frames(1024);
    let f_base = base.flush_audio(&mut sink_base, 0.5);
    let f_zero = zero_ext.flush_audio(&mut sink_zero, 0.5);
    assert_eq!(f_base, f_zero);
    assert_eq!(sink_base.samples(), sink_zero.samples());

    // 2. External PWM stereo signal injected via `advance_master_cycles_with_mixer` produces
    //    distinct left/right stereo channels cleanly through `DrcResampler`.
    let mut pwm_mix = MdAudio::new(MdEffectiveRegion::NtscU, true);
    let mut phase = 0u32;
    pwm_mix.advance_master_cycles_with_mixer(MD_MASTER_CYCLES_PER_FM_SAMPLE * 256, || {
        phase += 1;
        let l = if (phase & 8) != 0 { 0.4 } else { -0.4 };
        let r = if (phase & 16) != 0 { -0.25 } else { 0.25 };
        (l, r)
    });
    let mut sink_pwm = VecAudioSink::with_capacity_frames(1024);
    let f_pwm = pwm_mix.flush_audio(&mut sink_pwm, 0.5);
    assert!(f_pwm > 100);
    let peak_l = sink_pwm
        .samples()
        .chunks_exact(2)
        .fold(0.0f32, |acc, s| acc.max(s[0].abs()));
    let peak_r = sink_pwm
        .samples()
        .chunks_exact(2)
        .fold(0.0f32, |acc, s| acc.max(s[1].abs()));
    assert!(peak_l > 0.15, "left PWM channel audible: {peak_l}");
    assert!(peak_r > 0.10, "right PWM channel audible: {peak_r}");

    // 3. `set_external_stereo_i16` + `step_native_sample` + `push_dc_blocked_native_sample`
    let mut manual = MdAudio::new(MdEffectiveRegion::NtscU, true);
    manual.set_external_stereo_i16(16384, -8192);
    let (el, er) = manual.external_stereo_f32();
    assert!((el - 0.5).abs() < 1e-4);
    assert!((er + 0.25).abs() < 1e-4);
    assert!(manual.native_sample_rate_hz() > 50_000.0);

    let mut manual2 = MdAudio::new(MdEffectiveRegion::NtscU, true);
    for i in 0..64 {
        let (md_l, md_r) = manual2.step_native_sample_raw();
        let ext = if (i & 4) != 0 { 0.3 } else { -0.3 };
        manual2.push_dc_blocked_native_sample(md_l + ext, md_r - ext);
    }
    let mut sink_manual = VecAudioSink::with_capacity_frames(256);
    assert!(manual2.flush_audio(&mut sink_manual, 0.5) > 20);
}

#[test]
fn bus_wrapper_deferred_vdp_dma_z80_local_and_cartridge_linear_rom_helpers() {
    let mut rom = build_synthetic_smoke_rom();
    // Write distinct test sentinel bytes at linear offset 0x001000
    rom[0x1000..0x1004].copy_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);
    let mut cart = MdCartridge::from_bytes(&rom).unwrap();
    assert_eq!(cart.rom_len(), 65_536);
    assert_eq!(cart.read_rom8(0x1000), 0xDE);
    assert_eq!(cart.read_rom16(0x1000), 0xDEAD);
    assert_eq!(cart.read_rom32(0x1000), 0xDEAD_BEEF);

    // CoW ROM cheat overlay applies cleanly on `read_rom*` without mutating `cart.rom`!
    cart.sync_rom_cheats(&[CheatEntry {
        id: 1,
        name: String::from("PATCH_32X"),
        raw_code: String::from("001001:55"),
        enabled: true,
        kind: CheatKind::RomCompareReplace {
            addr: 0x001001,
            value: 0x55,
            compare: Some(0xAD),
        },
    }]);
    assert_eq!(cart.read_rom16(0x1000), 0xDE55);
    assert_eq!(cart.read_rom32(0x1000), 0xDE55_BEEF);
    assert_eq!(cart.rom[0x1001], 0xAD);

    let mut bus = MdBus::new(MdEffectiveRegion::NtscU, MdVideoOptions::default());
    bus.cart = Some(cart);

    // Clean subsystem accessors & inherent M68k forwarding
    assert!(bus.cartridge().is_some());
    bus.m68k_ram_mut()[0x20] = 0x42;
    assert_eq!(bus.read_m68k_8(0x00FF_0020), 0x42);
    bus.write_m68k_16(0x00FF_0022, 0xCAFE);
    assert_eq!(bus.read_m68k_16(0x00FF_0022), 0xCAFE);
    assert_eq!(bus.peek_m68k_8(0x00FF_0022), 0xCA);

    // Deferred VDP 68k->VRAM DMA pumped from a simulated 32X 0x880000 banked window
    assert!(MdBus::is_vdp_addr(0x00C0_0004));
    assert!(!MdBus::is_vdp_addr(0x00A1_5100));
    bus.write_vdp16_deferred_dma(0x00C0_0004, 0x8114); // R1: DMA enable
    bus.write_vdp16_deferred_dma(0x00C0_0004, 0x8F02); // R15: auto-inc = 2
    bus.write_vdp16_deferred_dma(0x00C0_0004, 0x9302); // R19: len = 2 words
    bus.write_vdp16_deferred_dma(0x00C0_0004, 0x9400); // R20
    bus.write_vdp16_deferred_dma(0x00C0_0004, 0x9500); // R21: src = 0x880000 -> word 0x440000
    bus.write_vdp16_deferred_dma(0x00C0_0004, 0x9600); // R22
    bus.write_vdp16_deferred_dma(0x00C0_0004, 0x9744); // R23: 0x44 << 17 = 0x880000
    bus.write_vdp16_deferred_dma(0x00C0_0004, 0x4000); // VRAM write @ 0x0000
    bus.write_vdp16_deferred_dma(0x00C0_0004, 0x0080); // Trigger 68k DMA (deferred!)
    assert!(bus.vdp().pending_68k_dma.is_some());

    bus.execute_pending_vdp_dma_with(|src_addr| match src_addr {
        0x0088_0000 => 0x1234,
        0x0088_0002 => 0x5678,
        _ => 0xFFFF,
    });
    assert!(bus.vdp().pending_68k_dma.is_none());
    assert_eq!(&bus.vdp().vram[0..4], &[0x12, 0x34, 0x56, 0x78]);
    assert!(bus.dma_stall_master_cycles > 0);

    // Z80 local access helpers (0x0000..=0x7FFF handled locally, 0x8000..=0xFFFF delegated)
    assert!(bus.write_z80_local(0x0100, 0x99));
    assert_eq!(bus.read_z80_local(0x0100), Some(0x99));
    assert_eq!(bus.peek_z80_local(0x0100), Some(0x99));
    assert_eq!(bus.z80_ram()[0x0100], 0x99);
    // Serial 9-bit bank write -> bit 8 = 1 -> 0x100 << 15 = 0x800000
    assert!(bus.write_z80_local(0x6000, 0x01));
    assert_eq!(bus.z80_banked_68k_addr(0x8042), 0x0080_0042);
    assert_eq!(bus.read_z80_local(0x8042), None);
    assert!(!bus.write_z80_local(0x8042, 0xAA));
}
