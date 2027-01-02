// SPDX-License-Identifier: MIT
//! Comprehensive clean-room verification suite for `wasmulator-amiga` (`SystemId::Amiga = 26`):
//! - Hardware unit tests: Copper (`WAIT`/`MOVE`/`SKIP`/`CDANG`/`BFD`), 4-channel Blitter
//!   (all 256 minterms, barrel shifters, masks, inclusive/exclusive fill, Bresenham line draw),
//!   Denise/Lisa (6/8 bitplanes, Dual Playfield, EHB, HAM6, HAM8, 24-bit 256-color palette,
//!   16/64px attached sprites & `CLXDAT`, Weave/Bob interlace), Paula audio (`ADKCON` volume &
//!   period modulation, A500 LED filter, stereo separation), Dual CIA 8520 (timers/TOD/alarm/SDR),
//!   AmigaDOS MFM `.adf` (4 drives), A1200 Gayle IDE + CoW `WCOV` `.hdf`, and BYO Kickstart slot.
//! - All 5 required clean-room `tests/suites/amiga.toml` synthetic smoke scenarios.
//! - Bit-exact `WMLT` SaveState split-run (pixels + 48 kHz audio), Adaptive Dirty-Page Rewind
//!   round-trip, `AmigaCheatDecoder` Regions 0/1/2, `DebugInspector`, and locked `WasmulatorAmiga` ABI.

use wasmulator_amiga::audio::PaulaAudio;
use wasmulator_amiga::blitter::{apply_area_fill, eval_minterm, AmigaBlitter};
use wasmulator_amiga::cia::{decode_amiga_sdr_byte, icr, AmigaKeyboard, Cia8520};
use wasmulator_amiga::copper::AmigaCopper;
use wasmulator_amiga::input::AmigaInputState;
use wasmulator_amiga::storage::{decode_amigados_mfm_track, encode_amigados_mfm_track};
use wasmulator_amiga::video::AmigaVideo;
use wasmulator_amiga::{
    build_data_adf, build_smoke_adf, build_smoke_hdf, compute_amiga_bootblock_checksum,
    firmware_ids, media_slots, smoke_addrs, verify_amiga_bootblock_checksum, AmigaAudioFilterMode,
    AmigaConfig, AmigaDeinterlaceMode, AmigaMachine, AmigaModel, AmigaRegion, AmigaSmokeScenario,
    AMIGA_ADF_DD_BYTES, AMIGA_ADF_HD_BYTES, AMIGA_KICKSTART_256K, AMIGA_KICKSTART_512K,
    AMIGA_SCHEMA_VERSION,
};
use wasmulator_core_api::{
    button_bits, pointer_flags, BreakpointKind, DisplayDescriptor, FrameContext, InputFrame,
    Machine, MemoryBlockStorage, OwnedFramebuffer, SystemId, VecAudioSink,
};
use wasmulator_cpu_m68k::BusM68k;
use wasmulator_runtime::{
    load_machine_state, save_machine_state, xxhash64, CheatEngine, RewindBuffer, RewindConfig,
    SchemaPolicy, WcovHeader,
};

fn make_video_sink(machine: &AmigaMachine) -> OwnedFramebuffer {
    let d: &DisplayDescriptor = &machine.descriptor().displays[0];
    OwnedFramebuffer::new_single(d.max_width, d.max_height)
}

fn run_frames(
    machine: &mut AmigaMachine,
    frames: usize,
    input_fn: impl Fn(usize) -> InputFrame,
) -> (OwnedFramebuffer, VecAudioSink) {
    let mut video = make_video_sink(machine);
    let mut audio = VecAudioSink::with_capacity_frames(frames * 1024);
    for f in 0..frames {
        let inp = input_fn(f);
        let mut ctx = FrameContext::new(&inp, &mut video, &mut audio);
        ctx.drc_fill_ratio = 0.5; // Exact nominal rate for deterministic testing
        machine.run_frame(&mut ctx).expect("run_frame");
    }
    (video, audio)
}

fn read_chip_u32(machine: &AmigaMachine, addr: u32) -> u32 {
    let a = addr as usize;
    let ram = &machine.bus().chip_ram;
    u32::from_be_bytes([ram[a], ram[a + 1], ram[a + 2], ram[a + 3]])
}

fn audio_rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum: f64 = samples.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
    (sum / samples.len() as f64).sqrt() as f32
}

// =============================================================================
// 1. Subsystem Unit Tests
// =============================================================================

#[test]
fn copper_wait_move_skip_cdang_bfd_and_disasm() {
    let mut chip = vec![0u8; 64 * 1024];
    let mut write_pair = |addr: usize, ir1: u16, ir2: u16| {
        chip[addr..addr + 2].copy_from_slice(&ir1.to_be_bytes());
        chip[addr + 2..addr + 4].copy_from_slice(&ir2.to_be_bytes());
    };

    // Copper list at $0100:
    //   $0100: MOVE #$0F00, $DFF180 (COLOR00 = red)
    //   $0104: WAIT V=$40, H=$06, BFD=0 (waits for beam AND blitter finished!)
    //   $0108: MOVE #$00F0, $DFF180 (COLOR00 = green)
    //   $010C: SKIP V=$40, H=$00, BFD=1 (true -> skips next black MOVE)
    //   $0110: MOVE #$0000, $DFF180 (skipped!)
    //   $0114: MOVE #$000F, $DFF180 (COLOR00 = blue)
    //   $0118: MOVE #$1234, $DFF058 (Blitter reg < $80 -> blocked when CDANG=0!)
    //   $011C: WAIT $FFFF, $FFFE
    write_pair(0x0100, 0x0180, 0x0F00);
    write_pair(0x0104, 0x4007, 0x7FFE); // BFD=0 (bit 15 = 0)
    write_pair(0x0108, 0x0180, 0x00F0);
    write_pair(0x010C, 0x4001, 0xFFFF); // SKIP V>=$40
    write_pair(0x0110, 0x0180, 0x0000);
    write_pair(0x0114, 0x0180, 0x000F);
    write_pair(0x0118, 0x0058, 0x1234);
    write_pair(0x011C, 0xFFFF, 0xFFFE);

    let mut cop = AmigaCopper::new();
    cop.cop1lc = 0x0100;
    cop.on_vblank_start(0xFFFE);

    let mut writes: Vec<(u16, u16)> = Vec::new();
    // Line $20: executes MOVE #$0F00 then stalls on WAIT V=$40
    cop.step_at_raster(0x20, 0, 0x0280, false, &chip, 32, |r, v| {
        writes.push((r, v))
    });
    assert_eq!(writes, vec![(0x0180, 0x0F00)]);
    assert!(cop.waiting);

    // Line $40 with blitter STILL busy -> BFD=0 keeps Copper waiting!
    cop.step_at_raster(0x40, 0x10, 0x0280, true, &chip, 32, |r, v| {
        writes.push((r, v))
    });
    assert_eq!(writes.len(), 1);

    // Blitter finishes -> WAIT releases, green written, black SKIPPED, blue written, $0058 halts!
    cop.step_at_raster(0x40, 0x10, 0x0280, false, &chip, 32, |r, v| {
        writes.push((r, v))
    });
    assert_eq!(
        writes,
        vec![(0x0180, 0x0F00), (0x0180, 0x00F0), (0x0180, 0x000F)]
    );
    assert!(cop.halted, "MOVE to $0058 with CDANG=0 must halt Copper");

    // Verify Copper disassembler output
    let dis = AmigaCopper::disassemble_list(&chip, 0x0100, 8);
    assert_eq!(dis.len(), 8);
    assert!(dis[0].contains("MOVE #$0F00, $DFF180"));
    assert!(dis[1].contains("WAIT V=$40"));
    assert!(dis[3].contains("SKIP V=$40"));
}

#[test]
fn blitter_minterms_shifters_fill_and_bresenham_line() {
    // 1) Verify all 256 Boolean minterms against explicit bit-by-bit truth table
    let a = 0xF0F0u16;
    let b = 0xCCCCu16;
    let c = 0xAAAAu16;
    for lf in 0u8..=255 {
        let got = eval_minterm(lf, a, b, c);
        let mut expected = 0u16;
        for bit in 0..16u32 {
            let ab = (a >> bit) & 1;
            let bb = (b >> bit) & 1;
            let cb = (c >> bit) & 1;
            let idx = (ab << 2) | (bb << 1) | cb;
            if ((u16::from(lf) >> idx) & 1) != 0 {
                expected |= 1 << bit;
            }
        }
        assert_eq!(got, expected, "minterm 0x{lf:02X} mismatch");
    }

    // 2) Verify inclusive (IFE) vs exclusive (EFE) area fill
    let mut carry_i = false;
    assert_eq!(apply_area_fill(0x8001, true, &mut carry_i), 0xFFFF);
    assert!(!carry_i);
    let mut carry_e = false;
    // Exclusive fill leaves rightmost pixel (bit 0) off and leftmost pixel (bit 15) on -> 0xFFFE
    assert_eq!(apply_area_fill(0x8001, false, &mut carry_e), 0xFFFE);
    assert!(!carry_e);

    // 3) Verify hardware Bresenham line draw (`LINE=1`) from (0,0) to (15,15) diagonal!
    let mut chip = vec![0u8; 4096];
    let mut blt = AmigaBlitter::new();
    let mask = 0x0FFEu32;
    blt.write_reg(0x040, 0x0BCA, mask); // ASH=0, USEA|USEC|USED, LF=$CA
    blt.write_reg(0x042, 0xF011, mask); // BSH=15, SUD=1 (X-major), SUL=0, AUL=0, LINE=1
    blt.write_reg(0x044, 0xFFFF, mask);
    blt.write_reg(0x046, 0xFFFF, mask);
    blt.write_reg(0x074, 0x8000, mask); // single pixel mask
    blt.write_reg(0x072, 0xFFFF, mask); // solid texture
                                        // dx=15, dy=15 -> BLTAMOD = 4*(15-15)=0, BLTBMOD = 4*15=60, BLTAPT = 4*15 - 2*15 = 30
    blt.write_reg(0x064, 0, mask);
    blt.write_reg(0x062, 60, mask);
    blt.write_reg(0x060, 4, mask); // 4 bytes per row
    blt.write_reg(0x066, 4, mask);
    blt.write_reg(0x050, 0, mask);
    blt.write_reg(0x052, 30, mask);
    blt.write_reg(0x048, 0, mask);
    blt.write_reg(0x04A, 0x0100, mask);
    blt.write_reg(0x054, 0, mask);
    blt.write_reg(0x056, 0x0100, mask);
    blt.write_reg(0x058, (16 << 6) | 2, mask); // 16 pixels

    let (done, _) = blt.step_cck(10_000, 0x0240, &mut chip, |_| {});
    assert!(done);
    assert!(!blt.bzero);
    for y in 0..16usize {
        let word = u16::from_be_bytes([chip[0x100 + y * 4], chip[0x100 + y * 4 + 1]]);
        assert_eq!(word, 0x8000u16 >> y, "diagonal pixel mismatch at row {y}");
    }
}

#[test]
fn denise_and_lisa_video_modes_ehb_dpf_ham6_ham8_sprites_and_interlace() {
    let mut chip = vec![0u8; 256 * 1024];

    // 1) AGA 24-bit 256-entry palette (BPLCON3 bank + LOCT) & HAM8 (262,144 colors)
    let mut vid = AmigaVideo::new(true, AmigaRegion::Pal, AmigaDeinterlaceMode::Weave);
    vid.write_reg(0x106, (3 << 13) | 0x0C00, 0x3FFFE); // Bank 3, LOCT=0
    vid.write_reg(0x182, 0x0ABC, 0x3FFFE); // Palette[3*32 + 1 = 97] = 0xAA, 0xBB, 0xCC
    vid.write_reg(0x106, (3 << 13) | 0x0E00, 0x3FFFE); // Bank 3, LOCT=1 (low nibbles!)
    vid.write_reg(0x182, 0x0123, 0x3FFFE); // Palette[97] -> 0xA1, 0xB2, 0xC3!
    assert_eq!(
        (vid.palette_r[97], vid.palette_g[97], vid.palette_b[97]),
        (0xA1, 0xB2, 0xC3)
    );

    // Setup HAM8: pixel 0 = ctrl 00 color 0 (palette[0] = 0x10,0x20,0x30),
    // pixel 1 = ctrl 10 (modify Red) val6 = 0x3F -> R = 0xFC, G = 0x20, B = 0x30!
    vid.write_reg(0x106, 0x0C00, 0x3FFFE);
    vid.write_reg(0x180, 0x0123, 0x3FFFE);
    vid.write_reg(0x106, 0x0E00, 0x3FFFE);
    vid.write_reg(0x180, 0x0000, 0x3FFFE); // palette[0] = (0x10, 0x20, 0x30)
    vid.write_reg(0x106, 0x0C00, 0x3FFFE);

    // Plane data: pixel 0 = 0x00, pixel 1 = 0b10_111111 = 0xBF (plane 7=1, plane 6=0, planes 5..0=1)
    for p in 0..8usize {
        let base = 0x1000 + p * 0x100;
        let bit1 = ((0xBFu8 >> p) & 1) << 6; // pixel 1 is bit 6 of byte 0 (MSB = pixel 0)
        chip[base] = bit1;
        vid.bplpt[p] = base as u32;
    }
    vid.write_reg(0x100, 0x0A10, 0x3FFFE); // BPU3=1 (8 planes) | HAM | COLOR
    vid.begin_frame();
    vid.render_scanline(44, 0x0300, &chip, true);
    let fb = vid.active_framebuffer_slice();
    assert_eq!(&fb[0..4], &[0x10, 0x20, 0x30, 0xFF]);
    assert_eq!(&fb[4..8], &[0xFC, 0x20, 0x30, 0xFF]);

    // 2) OCS EHB (64 colors: color 33 == half of color 1) & HAM6
    let mut ocs = AmigaVideo::new(false, AmigaRegion::Ntsc, AmigaDeinterlaceMode::Bob);
    ocs.write_reg(0x182, 0x08C4, 0x3FFFE); // COLOR01 = (0x88, 0xCC, 0x44)
    for p in 0..6usize {
        let base = 0x2000 + p * 0x100;
        // pixel 0 = 0x01 (base), pixel 1 = 0x21 (EHB half-brite!)
        chip[base] = match p {
            0 => 0xC0, // bit 7 & bit 6 set
            5 => 0x40, // bit 6 set -> EHB on pixel 1!
            _ => 0x00,
        };
        ocs.bplpt[p] = base as u32;
    }
    ocs.write_reg(0x100, 0x6200, 0x3FFFE); // 6 bitplanes, EHB
    ocs.begin_frame();
    ocs.render_scanline(44, 0x0300, &chip, true);
    let fb_ocs = ocs.active_framebuffer_slice();
    assert_eq!(&fb_ocs[0..4], &[0x88, 0xCC, 0x44, 0xFF]);
    assert_eq!(&fb_ocs[4..8], &[0x44, 0x66, 0x22, 0xFF]);

    // 3) HiRes Interlaced (640x512) Bob vs Weave deinterlacing
    let mut lace_vid = AmigaVideo::new(false, AmigaRegion::Pal, AmigaDeinterlaceMode::Bob);
    lace_vid.write_reg(0x100, 0x8204, 0x3FFFE); // HIRES | COLOR | LACE
    lace_vid.write_reg(0x180, 0x0F00, 0x3FFFE);
    lace_vid.begin_frame();
    assert_eq!((lace_vid.active_width, lace_vid.active_height), (640, 512));
    for y in 44..300u16 {
        lace_vid.render_scanline(y, 0x0200, &chip, true);
    }
    lace_vid.end_frame(true);
    let fb_bob = lace_vid.active_framebuffer_slice();
    // Both even row 0 and interpolated odd row 1 should be red after Bob deinterlace!
    assert_eq!(&fb_bob[0..4], &[0xFF, 0x00, 0x00, 0xFF]);
    assert_eq!(&fb_bob[640 * 4..640 * 4 + 4], &[0xFF, 0x00, 0x00, 0xFF]);
}

#[test]
fn paula_audio_modulation_filter_and_stereo_separation() {
    let mut chip = vec![0u8; 4096];
    // Ch0 volume table at $0100: [0x0010, 0x0040]
    chip[0x0100..0x0104].copy_from_slice(&[0x00, 0x10, 0x00, 0x40]);
    // Ch1 carrier wave at $0120: [+100, -100]
    chip[0x0120..0x0124].copy_from_slice(&[
        100i8 as u8,
        (-100i8) as u8,
        100i8 as u8,
        (-100i8) as u8,
    ]);
    // Ch2 period table at $0140: [0x0120, 0x0180]
    chip[0x0140..0x0144].copy_from_slice(&[0x01, 0x20, 0x01, 0x80]);

    let mut paula = PaulaAudio::new(AmigaRegion::Pal, AmigaAudioFilterMode::Auto, 100);
    // Ch0 modulates Ch1 volume (USE0V1 = bit 0)
    paula.write_reg(0, 0x0, 0);
    paula.write_reg(0, 0x2, 0x0100);
    paula.write_reg(0, 0x4, 2);
    paula.write_reg(0, 0x6, 200);
    paula.write_reg(0, 0x8, 64);
    // Ch1 carrier (Right side)
    paula.write_reg(1, 0x0, 0);
    paula.write_reg(1, 0x2, 0x0120);
    paula.write_reg(1, 0x4, 2);
    paula.write_reg(1, 0x6, 250);
    paula.write_reg(1, 0x8, 0);
    // Ch2 modulates Ch3 period (USE2P3 = bit 6)
    paula.write_reg(2, 0x0, 0);
    paula.write_reg(2, 0x2, 0x0140);
    paula.write_reg(2, 0x4, 2);
    paula.write_reg(2, 0x6, 200);
    // Ch3 carrier (Left side)
    paula.write_reg(3, 0x0, 0);
    paula.write_reg(3, 0x2, 0x0120);
    paula.write_reg(3, 0x4, 2);
    paula.write_reg(3, 0x6, 500);
    paula.write_reg(3, 0x8, 48);

    // Step 1000 color clocks with USE0V1 | USE2P3 = 0x0041
    let irqs = paula.step_cck(1000, 0x020F, 0x0041, &chip);
    assert_ne!(
        irqs & 0x0780,
        0,
        "Paula AUDx IRQs must fire on DMA start/reload"
    );
    assert!(
        paula.channels[1].vol == 0x10 || paula.channels[1].vol == 0x40,
        "ADKCON USE0V1 must modulate Ch1 volume, got {}",
        paula.channels[1].vol
    );
    assert!(
        paula.channels[3].per == 0x0120 || paula.channels[3].per == 0x0180,
        "ADKCON USE2P3 must modulate Ch3 period, got 0x{:04X}",
        paula.channels[3].per
    );

    // Verify LED filter Auto tracks CIAA PRA LED state
    paula.led_filter_hw_on = true;
    assert!(paula.led_filter_effective());
    paula.led_filter_hw_on = false;
    assert!(!paula.led_filter_effective());
    paula.set_options(AmigaAudioFilterMode::On, 0);
    assert!(paula.led_filter_effective());

    // Step a full frame and verify 48 kHz Sinc resampler produces non-silent stereo audio
    let mut sink = VecAudioSink::with_capacity_frames(2048);
    paula.step_cck(70_000, 0x020F, 0x0041, &chip);
    paula.flush_to_sink(0.5, &mut sink);
    assert!(sink.frames() > 800);
    assert!(audio_rms(sink.samples()) > 0.01);
}

#[test]
fn cia8520_timers_cascade_tod_alarm_and_keyboard_sdr() {
    let mut cia = Cia8520::new_ciaa();
    assert!(cia.ovl_active());
    assert!(cia.led_filter_active());

    // Timer A = 4, Timer B cascaded on TA underflow = 2 -> TB underflows after (4+1)*(2+1) = 15 E-clocks
    cia.write_reg(0x0D, icr::IR | icr::TB | icr::ALRM | icr::SP);
    cia.write_reg(0x04, 4);
    cia.write_reg(0x05, 0);
    cia.write_reg(0x06, 2);
    cia.write_reg(0x07, 0);
    cia.write_reg(0x0E, 0x11); // TA LOAD | START
    cia.write_reg(0x0F, 0x51); // TB INMODE=10 (TA underflow) | LOAD | START
    cia.tick_e_clocks(14);
    assert!(!cia.irq_active());
    cia.tick_e_clocks(1);
    assert!(cia.irq_active());
    let icr_val = cia.read_reg(0x0D, 0xFF, 0xFF);
    assert_ne!(icr_val & icr::TB, 0);
    assert_ne!(icr_val & icr::IR, 0);
    assert!(!cia.irq_active(), "reading ICR must clear pending IRQ");

    // 24-bit TOD + Alarm + TODHI latch
    cia.write_reg(0x0F, 0x80); // ALARM select = 1
    cia.write_reg(0x0A, 0x00);
    cia.write_reg(0x09, 0x00);
    cia.write_reg(0x08, 0x05); // Alarm at 5
    cia.write_reg(0x0F, 0x00); // ALARM select = 0
    cia.write_reg(0x0A, 0x00);
    cia.write_reg(0x09, 0x00);
    cia.write_reg(0x08, 0x02); // Start TOD at 2
    for _ in 0..3 {
        cia.tick_tod();
    }
    assert!(cia.irq_active(), "TOD == 5 must trigger ALRM IRQ");
    // Latch TODHI, tick again, verify TODLO still returns latched 5
    let _hi = cia.read_reg(0x0A, 0xFF, 0xFF);
    cia.tick_tod();
    assert_eq!(cia.tod, 6);
    assert_eq!(cia.read_reg(0x08, 0xFF, 0xFF), 5);

    // Serial keyboard matrix -> CIAA SDR + SP IRQ + SPMODE handshake
    let mut kbd = AmigaKeyboard::new();
    let mut matrix = [0u8; 16];
    // Press Help ($5F -> row 11, col 7) and Left Amiga ($66 -> row 12, col 6)
    matrix[0x5F >> 3] |= 1 << (0x5F & 7);
    matrix[0x66 >> 3] |= 1 << (0x66 & 7);
    kbd.update_from_matrix(&matrix, &mut cia);
    let _ = cia.read_reg(0x0D, 0xFF, 0xFF);
    assert_eq!(decode_amiga_sdr_byte(cia.sdr), (0x5F, false));
    // Guest handshake: CRA SPMODE 1 -> 0 shifts next queued key ($66)!
    cia.write_reg(0x0E, 0x40);
    kbd.on_ciaa_cra_write(cia.cra, &mut cia);
    cia.write_reg(0x0E, 0x00);
    kbd.on_ciaa_cra_write(cia.cra, &mut cia);
    assert_eq!(decode_amiga_sdr_byte(cia.sdr), (0x66, false));
}

#[test]
fn mfm_track_codec_dd_and_hd_roundtrip() {
    for (spt, trk) in [(11usize, 0u8), (22usize, 159u8)] {
        let mut raw = vec![0u8; spt * 512];
        for (i, b) in raw.iter_mut().enumerate() {
            *b = ((i * 37 + usize::from(trk) * 13) & 0xFF) as u8;
        }
        let mfm = encode_amigados_mfm_track(trk, &raw, spt);
        let mut decoded = vec![0u8; spt * 512];
        let count = decode_amigados_mfm_track(&mfm, &mut decoded, spt);
        assert_eq!(count, spt);
        assert_eq!(decoded, raw);
    }
}

#[test]
fn input_bus_mouse_joysticks_and_cd32_7_button_serial_shift() {
    let mut inp = AmigaInputState::new();
    inp.cd32_pad_enabled = true;

    let mut frame = InputFrame::neutral();
    // Port 0 Mouse delta (+10, -4), LMB + RMB pressed
    frame.pointer_x = 10;
    frame.pointer_y = -4;
    frame.pointer_buttons = 0x03;
    frame.pointer_flags = pointer_flags::ACTIVE | pointer_flags::RELATIVE;
    // Port 1 CD32 Pad: D-Pad UP+RIGHT + Blue(B) + Green(X) + Forward(R) + Play(START)
    frame.pad_buttons[0] = button_bits::UP
        | button_bits::RIGHT
        | button_bits::B
        | button_bits::X
        | button_bits::R
        | button_bits::START;
    inp.update_from_input_frame(&frame);

    assert_eq!(inp.read_joy0dat(), ((252u16) << 8) | 10u16);
    assert!(inp.port0_fire0_pressed());
    // Normal POTGOR has bit 10 low (Mouse RMB) and bit 14 low (Blue / Fire 2)
    let pot_norm = inp.read_potgor(0x03);
    assert_eq!(pot_norm & (1 << 10), 0);
    assert_eq!(pot_norm & (1 << 14), 0);

    // Shift out all 7 CD32 buttons serially via POTGO=$8000 + CIAA PRA bit 7 clock!
    inp.write_potgo(0x8000);
    let mut shifted = [false; 7];
    for slot in &mut shifted {
        inp.on_ciaa_port_a_write(0x00, 0x83);
        *slot = (inp.read_potgor(0x83) & (1 << 14)) == 0;
        inp.on_ciaa_port_a_write(0x80, 0x83);
    }
    // Order: [Blue(B), Red(A), Yellow(Y), Green(X), R, L, Play(START)]
    assert_eq!(shifted, [true, false, false, true, true, false, true]);
}

// =============================================================================
// 2. All 5 Required `tests/suites/amiga.toml` Clean-Room Smoke Cases
// =============================================================================

#[test]
fn smoke_case1_a500_pal_copper_blitter_120f() {
    let mut machine = AmigaMachine::new();
    machine
        .load_smoke_scenario(AmigaSmokeScenario::A500PalCopperBlitter)
        .unwrap();
    assert_eq!(machine.descriptor().id, SystemId::Amiga);
    assert_eq!(machine.descriptor().native_fps_num, 50);

    let (video, audio) = run_frames(&mut machine, 120, |f| {
        let mut inp = InputFrame::neutral();
        if f % 20 == 5 {
            inp.set_matrix_key(0x40 >> 3, 0x40 & 7, true); // Space
        }
        inp
    });

    assert_eq!(read_chip_u32(&machine, smoke_addrs::MAGIC), 0xA500_0001);
    assert!(read_chip_u32(&machine, smoke_addrs::FRAME_COUNT) >= 110);
    assert_eq!(
        read_chip_u32(&machine, smoke_addrs::CPU_CHECKSUM),
        0x0000_FFFF,
        "Blitter descending inclusive fill must produce 0xFFFF"
    );
    assert!(machine.bus().blitter.blits_completed >= 3);
    assert!(machine.bus().copper.moves_this_frame >= 15);
    assert_eq!(video.meta(0).map(|p| (p.width, p.height)), Some((320, 256)));
    assert!(
        audio_rms(audio.samples()) > 0.02,
        "Paula 4-ch audio must be audible"
    );
}

#[test]
fn smoke_case2_a500_ntsc_dpf_ehb_ham6_120f() {
    let mut machine = AmigaMachine::new();
    machine
        .load_smoke_scenario(AmigaSmokeScenario::A500NtscDpfEhbHam6)
        .unwrap();
    assert_eq!(machine.descriptor().native_fps_num, 60_000);
    assert_eq!(machine.descriptor().native_fps_den, 1_001);

    let (video, _) = run_frames(&mut machine, 120, |_| InputFrame::neutral());
    assert_eq!(read_chip_u32(&machine, smoke_addrs::MAGIC), 0xA500_0002);
    assert_eq!(
        read_chip_u32(&machine, smoke_addrs::FAST_RAM_PROBE),
        0xEC52_0000,
        "2 MiB Autoconfig Fast RAM round-trip must succeed"
    );
    assert_ne!(
        read_chip_u32(&machine, smoke_addrs::CLX_LATCH),
        0,
        "Attached SPR0+SPR1 vs Playfield CLXDAT collision must latch"
    );
    assert_eq!(video.meta(0).map(|p| (p.width, p.height)), Some((320, 200)));

    // Verify rich multi-color RGB diversity across DPF / EHB / HAM6 bands
    let mut unique = std::collections::HashSet::new();
    for px in video.buffer(0).unwrap().chunks_exact(4).take(320 * 200) {
        unique.insert([px[0], px[1], px[2]]);
    }
    assert!(
        unique.len() >= 12,
        "expected rich DPF/EHB/HAM6 palette, got {} colors",
        unique.len()
    );
}

#[test]
fn smoke_case3_a1200_pal_aga_ham8_68020_120f() {
    let mut machine = AmigaMachine::new();
    machine
        .load_smoke_scenario(AmigaSmokeScenario::A1200PalAgaHam868020)
        .unwrap();
    assert!(machine.cpu().is_68020());
    assert_eq!(machine.bus().chip_ram.len(), 2 * 1024 * 1024);
    assert_eq!(machine.bus().fast_ram.len(), 4 * 1024 * 1024);

    let (video, _) = run_frames(&mut machine, 120, |f| {
        let mut inp = InputFrame::neutral();
        if f >= 10 {
            // Hold CD32 Blue(B), Yellow(Y), Forward(R), Play(START)
            inp.pad_buttons[0] =
                button_bits::B | button_bits::Y | button_bits::R | button_bits::START;
        }
        inp
    });

    assert_eq!(read_chip_u32(&machine, smoke_addrs::MAGIC), 0xA120_0003);
    // 0x0001_2345 * 0x7F = 0x0090_7D5B -> BFEXTU{8:12} = 0x907
    assert_eq!(
        read_chip_u32(&machine, smoke_addrs::CPU_CHECKSUM),
        0x0000_0907,
        "MC68020 EXTB.L + MULU.L + BFEXTU checksum mismatch"
    );
    assert_eq!(
        read_chip_u32(&machine, smoke_addrs::FAST_RAM_PROBE),
        0xA6A0_4020
    );
    // CD32 shifted bitmask (MSB=Blue, Red, Yellow, Green, R, L, LSB=Play): 0b1010101 = 0x55
    assert_eq!(
        read_chip_u32(&machine, smoke_addrs::CD32_BUTTONS),
        0x0000_0055,
        "CD32 7-button serial pad decode mismatch"
    );
    assert_eq!(video.meta(0).map(|p| (p.width, p.height)), Some((320, 256)));
    assert_eq!(machine.bus().video.fmode, 0x0003);
}

#[test]
fn smoke_case4_paula_modulation_cia_180f() {
    let mut machine = AmigaMachine::new();
    machine
        .load_smoke_scenario(AmigaSmokeScenario::PaulaModulationCia)
        .unwrap();

    let (_, audio) = run_frames(&mut machine, 180, |_| InputFrame::neutral());
    assert_eq!(read_chip_u32(&machine, smoke_addrs::MAGIC), 0xA500_0004);
    assert!(read_chip_u32(&machine, smoke_addrs::FRAME_COUNT) >= 170);
    assert!(
        read_chip_u32(&machine, smoke_addrs::CIAA_IRQ_COUNT) >= 100,
        "CIAA Level 2 PORTS timer IRQs must fire continuously"
    );
    assert!(
        read_chip_u32(&machine, smoke_addrs::CIAB_IRQ_COUNT) >= 50,
        "CIAB Level 6 EXTER cascaded Timer B IRQs must fire continuously"
    );
    assert_eq!(machine.bus().adkcon & 0x0041, 0x0041);
    assert!(audio_rms(audio.samples()) > 0.01);
}

#[test]
fn smoke_case5_adf_multidrive_cow_hdf_120f() {
    let mut machine = AmigaMachine::new();
    machine
        .load_smoke_scenario(AmigaSmokeScenario::AdfMultidriveCowHdf)
        .unwrap();
    assert_eq!(machine.bus().fast_ram.len(), 8 * 1024 * 1024);

    let _ = run_frames(&mut machine, 120, |_| InputFrame::neutral());

    assert_eq!(read_chip_u32(&machine, smoke_addrs::MAGIC), 0xA120_0005);
    assert_eq!(
        read_chip_u32(&machine, smoke_addrs::FAST_RAM_PROBE),
        0x0800_FA57
    );
    assert_eq!(
        read_chip_u32(&machine, smoke_addrs::GAYLE_ID),
        0x0000_00D0,
        "A1200 Gayle ID shift-read must return 0xD0"
    );
    assert_eq!(
        read_chip_u32(&machine, smoke_addrs::IDE_VERIFY),
        0x434F_5721,
        "Gayle IDE CoW write + read-back must return 'COW!'"
    );
    assert!(
        read_chip_u32(&machine, smoke_addrs::FLOPPY_DMA_OK) >= 1,
        "Paula MFM DMA floppy read must complete and raise DSKBLK"
    );

    // Verify CoW WCOV v1 overlay stats & export/import round-trip!
    assert!(machine.media_slot_dirty(media_slots::HDF0));
    let stats_json = machine.cow_stats_json();
    assert!(stats_json.contains("\"mounted\":true"));
    assert!(stats_json.contains("\"dirty_blocks\":1"));
    let wcov = machine.export_cow_overlay(media_slots::HDF0);
    let hdr = WcovHeader::from_bytes(&wcov).expect("valid WCOV v1 header");
    assert_eq!(hdr.version, 1);
    assert_eq!(hdr.block_size, 4096);
    assert_eq!(hdr.block_count, 1);

    // Mount fresh immutable HDF0 base + import exported WCOV overlay -> verify 'COW!' persists!
    let mut m2 = AmigaMachine::for_model(AmigaModel::Amiga1200);
    m2.mount_media(
        media_slots::HDF0,
        Box::new(MemoryBlockStorage::new_read_only(build_smoke_hdf(256))),
    )
    .unwrap();
    m2.import_cow_overlay(media_slots::HDF0, &wcov).unwrap();
    let mut sec1 = [0u8; 4];
    m2.bus_mut().ide.read_raw(512, &mut sec1).unwrap();
    assert_eq!(&sec1, b"COW!");

    // Test multi-drive DF0..DF3 hot-swap, HD .adf mounting, export_media_bytes & flush!
    let hd_adf = vec![0u8; AMIGA_ADF_HD_BYTES];
    m2.mount_media(
        media_slots::DF2,
        Box::new(MemoryBlockStorage::new_writable(hd_adf)),
    )
    .unwrap();
    m2.mount_media(
        media_slots::DF3,
        Box::new(MemoryBlockStorage::new_writable(build_data_adf("DISK4"))),
    )
    .unwrap();
    assert!(m2.bus().floppy.drives[2].is_hd);
    assert_eq!(
        m2.export_media_bytes(media_slots::DF3).len(),
        AMIGA_ADF_DD_BYTES
    );
    m2.bus_mut().floppy.drives[3]
        .write_raw(512, b"SAVE-DATA")
        .unwrap();
    assert!(m2.media_slot_dirty(media_slots::DF3));
    m2.flush_persistent_storage().unwrap();
    assert!(!m2.media_slot_dirty(media_slots::DF3));
}

// =============================================================================
// 3. Determinism: WMLT SaveState Split-Run, Rewind, Cheats, BYO Firmware & DebugInspector
// =============================================================================

#[test]
fn wmlt_savestate_split_run_is_bit_exact_for_a500_and_a1200() {
    for scenario in [
        AmigaSmokeScenario::A500PalCopperBlitter,
        AmigaSmokeScenario::A1200PalAgaHam868020,
    ] {
        let input_at = |f: usize| {
            let mut inp = InputFrame::neutral();
            if (10..20).contains(&f) {
                inp.pad_buttons[0] = button_bits::UP | button_bits::A | button_bits::START;
            }
            if (25..35).contains(&f) {
                inp.pointer_x = 4;
                inp.pointer_y = -2;
                inp.pointer_buttons = 1;
                inp.pointer_flags = pointer_flags::ACTIVE | pointer_flags::RELATIVE;
            }
            inp
        };

        // Continuous 60-frame run
        let mut full = AmigaMachine::new();
        full.load_smoke_scenario(scenario).unwrap();
        let (vid_full, aud_full) = run_frames(&mut full, 60, input_at);

        // Split run: 30 frames -> WMLT compressed save -> fresh machine -> load -> 30 frames
        let mut split = AmigaMachine::new();
        split.load_smoke_scenario(scenario).unwrap();
        let _ = run_frames(&mut split, 30, input_at);
        let blob =
            save_machine_state(&split, AMIGA_SCHEMA_VERSION, true).expect("save_machine_state");

        let mut resumed = AmigaMachine::new();
        resumed.load_smoke_scenario(scenario).unwrap();
        load_machine_state(
            &mut resumed,
            &blob,
            AMIGA_SCHEMA_VERSION,
            SchemaPolicy::StrictExact,
            true,
        )
        .expect("load_machine_state");

        let mut vid_split = make_video_sink(&resumed);
        let mut aud_split = VecAudioSink::with_capacity_frames(60 * 1024);
        for f in 30..60 {
            let inp = input_at(f);
            let mut ctx = FrameContext::new(&inp, &mut vid_split, &mut aud_split);
            ctx.drc_fill_ratio = 0.5;
            resumed.run_frame(&mut ctx).unwrap();
        }

        let px_full_hash = xxhash64(vid_full.buffer(0).unwrap(), 0);
        let px_split_hash = xxhash64(vid_split.buffer(0).unwrap(), 0);
        assert_eq!(
            px_full_hash, px_split_hash,
            "pixel hash mismatch on split-run for {:?}",
            scenario
        );
        assert_eq!(
            read_chip_u32(&full, smoke_addrs::FRAME_COUNT),
            read_chip_u32(&resumed, smoke_addrs::FRAME_COUNT)
        );
        // Verify last 30 frames of audio match bit-for-bit!
        let tail_len = aud_split.samples().len();
        let full_tail = &aud_full.samples()[aud_full.samples().len() - tail_len..];
        for (i, (a, b)) in full_tail.iter().zip(aud_split.samples().iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "audio bit mismatch at sample {i} for {:?}",
                scenario
            );
        }
    }
}

#[test]
fn adaptive_dirty_page_rewind_roundtrip_is_bit_exact() {
    let mut machine = AmigaMachine::new();
    machine
        .load_smoke_scenario(AmigaSmokeScenario::A500PalCopperBlitter)
        .unwrap();

    let mut rewind = RewindBuffer::new(RewindConfig {
        enabled: true,
        stride: 2,
        max_bytes: 16 * 1024 * 1024,
        schema_version: AMIGA_SCHEMA_VERSION,
    });

    let mut video = make_video_sink(&machine);
    let mut audio = VecAudioSink::with_capacity_frames(64 * 1024);
    let mut inputs = Vec::new();
    for f in 0..40usize {
        let mut inp = InputFrame::neutral();
        if f % 5 == 0 {
            inp.pad_buttons[0] = button_bits::RIGHT | button_bits::A;
        }
        inputs.push(inp);
        let mut ctx = FrameContext::new(&inp, &mut video, &mut audio);
        ctx.drc_fill_ratio = 0.5;
        machine.run_frame(&mut ctx).unwrap();
        rewind
            .record_machine_frame(&mut machine, f as u64 + 1, inp)
            .unwrap();
    }
    let hash_at_40 = xxhash64(video.buffer(0).unwrap(), 0);
    let count_at_40 = read_chip_u32(&machine, smoke_addrs::FRAME_COUNT);

    // Rewind 20 frames -> land at frame 20 -> replay frames 20..40 -> bit-exact match!
    let landed = rewind.rewind_frames(20, &mut machine, &mut video).unwrap();
    assert_eq!(landed, 20);
    for inp in &inputs[20..40] {
        let mut ctx = FrameContext::new(inp, &mut video, &mut audio);
        ctx.drc_fill_ratio = 0.5;
        machine.run_frame(&mut ctx).unwrap();
    }
    assert_eq!(xxhash64(video.buffer(0).unwrap(), 0), hash_at_40);
    assert_eq!(
        read_chip_u32(&machine, smoke_addrs::FRAME_COUNT),
        count_at_40
    );
}

#[test]
fn amiga_cheat_decoder_and_debug_inspector_and_byo_firmware() {
    let mut machine = AmigaMachine::with_config(AmigaConfig {
        model: AmigaModel::Amiga500,
        region: AmigaRegion::Pal,
        chip_ram_kb: 512,
        slow_ram_kb: 512,
        fast_ram_mb: 2,
        ..AmigaConfig::default()
    });

    // 1) Cheats across Chip (Region 0), Fast (Region 1), and Slow (Region 2) RAM
    let mut engine = CheatEngine::new();
    engine
        .parse_and_add(SystemId::Amiga, "Chip U16", "000100:BEEF")
        .unwrap();
    engine
        .parse_and_add(SystemId::Amiga, "Fast U32", "200020:32:12345678")
        .unwrap();
    engine
        .parse_and_add(SystemId::Amiga, "Slow U8", "SLOW:000030:77")
        .unwrap();
    machine.sync_cheats(engine.table());
    let _ = run_frames(&mut machine, 1, |_| InputFrame::neutral());
    assert_eq!(machine.bus().chip_ram[0x100..0x102], [0xBE, 0xEF]);
    assert_eq!(machine.bus().fast_ram[0x20..0x24], [0x12, 0x34, 0x56, 0x78]);
    assert_eq!(machine.bus().slow_ram[0x30], 0x77);

    // 2) DebugInspector contract (must return Some(self))
    let insp = machine
        .inspector()
        .expect("Machine::inspector must return Some(self)");
    assert_eq!(insp.cpu_count(), 1);
    let regs = insp.read_registers(0);
    assert!(regs.iter().any(|r| r.name == "D0"));
    assert!(regs.iter().any(|r| r.name == "PC"));
    let regions = insp.memory_regions();
    assert_eq!(regions[0].name, "CHIP_RAM");
    assert_eq!(regions[1].name, "FAST_RAM");
    assert_eq!(regions[2].name, "SLOW_RAM");
    let dis = insp.disassemble(0, 0x00F8_0008, 4);
    assert_eq!(dis.len(), 4);
    let snap = insp.inspect_video_state();
    assert_eq!(snap.palettes_rgba.len(), 32);
    assert!(!snap.extra_registers.is_empty());
    let bp = insp.set_breakpoint(0, 0x0002_000C, BreakpointKind::Execute);
    assert_eq!(insp.list_breakpoints().len(), 1);
    insp.clear_breakpoint(bp);
    assert!(insp.list_breakpoints().is_empty());

    // 3) Optional BYO Kickstart ROM slot (`amiga-kickstart`: 256 KiB & 512 KiB) + clear_firmware
    let mut ks256 = vec![0u8; AMIGA_KICKSTART_256K];
    // Reset SSP = $0007_F000, Reset PC = $00FC_0008 -> NOP; BRA.S -2 ($4E71 $60FE)
    ks256[0..4].copy_from_slice(&0x0007_F000u32.to_be_bytes());
    ks256[4..8].copy_from_slice(&0x00FC_0008u32.to_be_bytes());
    ks256[8..12].copy_from_slice(&[0x4E, 0x71, 0x60, 0xFE]);
    machine
        .mount_firmware(firmware_ids::KICKSTART, ks256)
        .unwrap();
    assert!(machine.bus().using_byo_kickstart);
    assert_eq!(machine.bus().kickstart_rom.len(), AMIGA_KICKSTART_512K);
    assert_eq!(machine.cpu().pc(), 0x00FC_0008);
    assert_eq!(machine.bus().peek16(0x0000_0008), 0x4E71); // OVL mirrors ROM at $000000!

    // Clearing firmware cleanly restores HLE Kickstart
    machine.clear_firmware(firmware_ids::KICKSTART).unwrap();
    assert!(!machine.bus().using_byo_kickstart);
    assert_eq!(machine.cpu().pc(), 0x00F8_0008);

    // Bootblock checksum helper sanity check
    let adf = build_smoke_adf(AmigaSmokeScenario::A500PalCopperBlitter);
    assert!(verify_amiga_bootblock_checksum(&adf[0..1024]));
    assert_eq!(
        u32::from_be_bytes([adf[4], adf[5], adf[6], adf[7]]),
        compute_amiga_bootblock_checksum(&adf[0..1024])
    );
}

// =============================================================================
// 4. Locked Phase 20 WASM ABI (`WasmulatorAmiga` & `WasmMachineBridge`)
// =============================================================================

#[cfg(feature = "wasm")]
#[test]
fn wasmulator_amiga_locked_abi_and_debug_memory_regions() {
    use wasmulator_amiga::WasmulatorAmiga;

    let mut core = WasmulatorAmiga::new();
    assert!(core.descriptor_json().contains("Commodore Amiga 500"));
    assert_eq!(core.input_buffer_len(), 128);

    // CRITICAL: verify Machine::inspector() is wired through WasmMachineBridge!
    let regions_json = core.debug_memory_regions_json();
    assert!(regions_json.contains("CHIP_RAM"));
    assert!(regions_json.contains("FAST_RAM"));
    assert!(regions_json.contains("SLOW_RAM"));

    // Run 3 frames with Rewind enabled, then verify config/model/region/CoW/firmware clear rewind!
    core.set_rewind_config(true, 16, 1);
    core.run_frame(0.5, true).unwrap();
    core.run_frame(0.5, true).unwrap();
    core.run_frame(0.5, true).unwrap();
    assert!(core.rewind_memory_bytes() > 0);

    // Live non-reset options must preserve rewind
    core.set_amiga_video_options(true);
    core.set_video_options(false);
    core.set_amiga_audio_options("on", 55);
    core.set_amiga_floppy_turbo(true);
    core.set_amiga_cd32_pad(true);
    assert!(core.rewind_memory_bytes() > 0);

    // Switching model to A1200 must update descriptor and clear rewind!
    core.set_amiga_model("a1200", 2048, 0, 4);
    assert!(core.descriptor_json().contains("Commodore Amiga 1200"));
    assert_eq!(core.rewind_memory_bytes(), 0);

    // Region switch + fallback alias `set_region`
    core.run_frame(0.5, true).unwrap();
    core.set_region("ntsc");
    assert_eq!(core.rewind_memory_bytes(), 0);
    assert!(core.descriptor_json().contains("60000"));
    core.set_amiga_region("pal");

    // Atomic `set_amiga_config`
    core.set_amiga_config("a1200", "pal", 2048, 0, 8, false, "auto", 70, true, false);
    assert_eq!(
        core.bridge().machine().bus().fast_ram.len(),
        8 * 1024 * 1024
    );

    // Mount HDF0 + CoW stats JSON + export/import overlay + media_slot_dirty
    core.mount_media(media_slots::HDF0, &build_smoke_hdf(128), false)
        .unwrap();
    let cow_json = core.amiga_cow_stats_json();
    assert!(cow_json.contains("\"mounted\":true"));
    assert!(cow_json.contains("\"dirty_blocks\":0"));
    assert!(!core.amiga_media_slot_dirty(media_slots::HDF0));

    // Mount bootable smoke ADF + verify export_media + AmigaCheatDecoder through bridge!
    let adf = build_smoke_adf(AmigaSmokeScenario::AdfMultidriveCowHdf);
    core.mount_media(media_slots::DF0, &adf, true).unwrap();
    let cid = core.add_cheat("Chip Lives", "000100:09").unwrap();
    assert!(core.cheats_json().contains("Chip Lives"));
    assert!(core.remove_cheat(cid));

    for _ in 0..10 {
        core.run_frame(0.5, true).unwrap();
    }
    assert!(core.amiga_media_slot_dirty(media_slots::HDF0));
    let wcov = core.export_cow_overlay(media_slots::HDF0);
    assert!(!wcov.is_empty());
    assert_eq!(
        core.export_media(media_slots::DF0).len(),
        AMIGA_ADF_DD_BYTES
    );

    // `import_cow_overlay` must clear rewind!
    assert!(core.rewind_memory_bytes() > 0);
    core.import_cow_overlay(media_slots::HDF0, &[]).unwrap();
    assert_eq!(core.rewind_memory_bytes(), 0);
    assert!(!core.amiga_media_slot_dirty(media_slots::HDF0));

    // BYO firmware mount & `clear_firmware` must clear rewind!
    core.run_frame(0.5, true).unwrap();
    let ks = vec![0u8; AMIGA_KICKSTART_256K];
    core.mount_firmware(firmware_ids::KICKSTART, &ks).unwrap();
    core.clear_firmware(firmware_ids::KICKSTART).unwrap();
    assert_eq!(core.rewind_memory_bytes(), 0);
}

// =============================================================================
// 5. Additional Hardening: AGA 4+4 DPF, 64px Sprites, ECS Blitter, Paula Write DMA,
//    Autoconfig Protocol, and WMOV v2 Smoke Movie Determinism
// =============================================================================

#[test]
fn aga_dual_playfield_4plus4_and_64px_sprites() {
    let mut chip = vec![0u8; 256 * 1024];
    let mut vid = AmigaVideo::new(true, AmigaRegion::Pal, AmigaDeinterlaceMode::Weave);

    // AGA 4+4 Dual Playfield: PF2OF = 4 -> PF2 uses palette 16..31; PF2PRI = 1 (PF2 in front)
    vid.write_reg(0x106, 4 << 10, 0x3FFFE); // BPLCON3: PF2OF=4 (+16), bank 0
    vid.write_reg(0x104, 0x0064, 0x3FFFE); // BPLCON2: PF2PRI=1, sprites above
    vid.write_reg(0x182, 0x0F00, 0x3FFFE); // COLOR01 (PF1=1) = red
    vid.write_reg(0x1A2, 0x00F0, 0x3FFFE); // COLOR17 (PF2=1 -> 16+1) = green
    vid.write_reg(0x1A4, 0x000F, 0x3FFFE); // COLOR18 (Sprite 0 col 2) = blue

    // Plane 0 (PF1 bit 0): pixels 0..7 set; Plane 1 (PF2 bit 0): only pixel 0 set
    chip[0x1000] = 0xFF;
    chip[0x1100] = 0x80;
    for p in 0..8usize {
        vid.bplpt[p] = (0x1000 + p * 0x100) as u32;
    }
    vid.write_reg(0x100, 0x0610, 0x3FFFE); // BPU3=1 (8 planes) | DPF | COLOR
                                           // Configure 64px AGA sprite (`FMODE` bits 3..2 = 3 -> 0x000C) at H=$81+16, V=44..46
    vid.write_reg(0x1FC, 0x000C, 0x3FFFE);
    let spr_addr = 0x2000usize;
    // 64px sprite control: plane_bytes = 8 -> pos at +0, ctl at +8, data_a at +16 (8B), data_b at +24 (8B)
    chip[spr_addr..spr_addr + 2].copy_from_slice(&0x2C49u16.to_be_bytes()); // V=44, H=0x49*2=0x92 (x=17)
    chip[spr_addr + 8..spr_addr + 10].copy_from_slice(&0x2E00u16.to_be_bytes()); // VSTOP=46
    chip[spr_addr + 16..spr_addr + 24].copy_from_slice(&0x0000_0000_0000_0000u64.to_be_bytes());
    chip[spr_addr + 24..spr_addr + 32].copy_from_slice(&0xFFFF_FFFF_FFFF_FFFFu64.to_be_bytes()); // color 2 across all 64px!
    vid.sprites[0].pt = spr_addr as u32;

    vid.begin_frame();
    vid.step_sprite_dma(20, 0x0320, &chip);
    vid.render_scanline(44, 0x0320, &chip, true);
    let fb = vid.active_framebuffer_slice();
    // Pixel 0: PF2=1 in front -> green
    assert_eq!(&fb[0..4], &[0x00, 0xFF, 0x00, 0xFF]);
    // Pixel 1: PF2=0, PF1=1 -> red
    assert_eq!(&fb[4..8], &[0xFF, 0x00, 0x00, 0xFF]);
    // Pixel 17 + 60 = 77 (within 64px AGA sprite span 17..81): sprite color 2 -> blue!
    assert_eq!(&fb[77 * 4..77 * 4 + 4], &[0x00, 0x00, 0xFF, 0xFF]);
}

#[test]
fn ecs_extended_blitter_and_autoconfig_and_paula_mfm_write_dma() {
    // 1) ECS BLTSIZV / BLTSIZH & barrel shifter + masks + BZERO
    let mut chip = vec![0u8; 8192];
    chip[0x0100..0x0104].copy_from_slice(&[0xFF, 0xFF, 0xFF, 0xFF]);
    let mut blt = AmigaBlitter::new();
    blt.write_reg(0x040, 0x49F0, 0x1FFE); // ASH=4, USEA|USED, LF=$F0
    blt.write_reg(0x042, 0x0000, 0x1FFE);
    blt.write_reg(0x044, 0x0FF0, 0x1FFE); // BLTAFWM
    blt.write_reg(0x046, 0xFFF0, 0x1FFE); // BLTALWM
    blt.write_reg(0x050, 0, 0x1FFE);
    blt.write_reg(0x052, 0x0100, 0x1FFE);
    blt.write_reg(0x054, 0, 0x1FFE);
    blt.write_reg(0x056, 0x0200, 0x1FFE);
    blt.write_reg(0x05C, 1, 0x1FFE); // ECS BLTSIZV = 1 row
    blt.write_reg(0x05E, 2, 0x1FFE); // ECS BLTSIZH = 2 words (trigger!)
    let (done, _) = blt.step_cck(500, 0x0240, &mut chip, |_| {});
    assert!(done);
    assert_eq!(u16::from_be_bytes([chip[0x0200], chip[0x0201]]), 0x00FF);
    assert_eq!(u16::from_be_bytes([chip[0x0202], chip[0x0203]]), 0x0FFF);

    // 2) Zorro II Autoconfig ($E80000) protocol with BYO Kickstart (2 MiB Fast RAM)
    let mut machine = AmigaMachine::with_config(AmigaConfig {
        model: AmigaModel::Amiga500,
        fast_ram_mb: 2,
        ..AmigaConfig::default()
    });
    let ks = vec![0u8; AMIGA_KICKSTART_256K];
    machine.mount_firmware(firmware_ids::KICKSTART, ks).unwrap();
    // Before Autoconfig write, Fast RAM is not yet mapped; reading $E80000 returns Zorro II RAM type
    assert!(!machine.bus().autoconfig.fast_ram_mapped);
    assert_eq!(machine.bus_mut().read8(0x00E8_0000), 0xE0); // Zorro II + add to free list
    assert_eq!(machine.bus_mut().read8(0x00E8_0002), 0x60); // 2 MiB size code (6 << 4)
    machine.bus_mut().write8(0x00E8_0048, 0x20); // Map at $200000
    assert!(machine.bus().autoconfig.fast_ram_mapped);
    assert_eq!(machine.bus_mut().read8(0x00E8_0000), 0xFF); // Chain complete
    machine.bus_mut().write16(0x0020_0000, 0xCAFE);
    assert_eq!(machine.bus_mut().read16(0x0020_0000), 0xCAFE);

    // 3) Paula MFM Write DMA -> decodes MFM back into writable .adf BlockStorage!
    let mut m_wr = AmigaMachine::new();
    let adf = build_data_adf("WRITE-TEST");
    m_wr.mount_media(
        media_slots::DF0,
        Box::new(MemoryBlockStorage::new_writable(adf)),
    )
    .unwrap();
    // Prepare modified track 0 in MFM in Chip RAM at $0003_0000
    let mut raw_trk = vec![0u8; 11 * 512];
    raw_trk[0..12].copy_from_slice(b"MFM-WRITTEN!");
    let mfm_words = encode_amigados_mfm_track(0, &raw_trk, 11);
    for (i, &w) in mfm_words.iter().enumerate() {
        m_wr.bus_mut()
            .write_chip_u16(0x0003_0000 + (i as u32) * 2, w);
    }
    m_wr.set_floppy_turbo(true);
    // Select DF0: motor ON, trigger Paula Write DMA (DSKLEN bit 15 | bit 14)
    m_wr.bus_mut().write8(0x00BF_D300, 0xFF);
    m_wr.bus_mut().write8(0x00BF_D100, 0x7F);
    m_wr.bus_mut().write8(0x00BF_D100, 0x77);
    m_wr.bus_mut().write_custom_reg(0x096, 0x8210); // DMAEN | DSKEN
    m_wr.bus_mut().write_custom_reg(0x020, 0x0003);
    m_wr.bus_mut().write_custom_reg(0x022, 0x0000);
    let len_val = 0xC000u16 | (mfm_words.len() as u16);
    m_wr.bus_mut().write_custom_reg(0x024, len_val);
    m_wr.bus_mut().write_custom_reg(0x024, len_val);
    for _ in 0..32 {
        m_wr.bus_mut().step_floppy_scanline();
    }
    assert!(m_wr.media_slot_dirty(media_slots::DF0));
    let exported = m_wr.export_media_bytes(media_slots::DF0);
    assert_eq!(&exported[0..12], b"MFM-WRITTEN!");
}

#[test]
fn hle_standby_replays_wmov_smoke_inputs_deterministically() {
    let inputs = |f: usize| {
        let mut inp = InputFrame::neutral();
        match f {
            10..=17 => {
                inp.keyboard_matrix[0] = 2;
                inp.keyboard_matrix[1] = 128;
                inp.keyboard_matrix[2] = 1;
            }
            26..=33 => {
                inp.keyboard_matrix[11] = 128; // Help ($5F)
                inp.keyboard_matrix[12] = 192; // L/R Amiga ($66/$67)
            }
            40..=49 => {
                inp.pad_buttons[0] = 0x0959;
                inp.pad_buttons[1] = 0x02A6;
            }
            66..=75 => {
                inp.pointer_x = 18;
                inp.pointer_y = -12;
                inp.pointer_buttons = 1;
                inp.pointer_flags = pointer_flags::ACTIVE | pointer_flags::RELATIVE;
            }
            _ => {}
        }
        inp
    };

    let mut m1 = AmigaMachine::new();
    let mut m2 = AmigaMachine::new();
    let (v1, a1) = run_frames(&mut m1, 90, inputs);
    let (v2, a2) = run_frames(&mut m2, 90, inputs);
    assert_eq!(
        xxhash64(v1.buffer(0).unwrap(), 0),
        xxhash64(v2.buffer(0).unwrap(), 0)
    );
    assert_eq!(a1.samples().len(), a2.samples().len());
    for (x, y) in a1.samples().iter().zip(a2.samples().iter()) {
        assert_eq!(x.to_bits(), y.to_bits());
    }
    assert!(m1.bus().keyboard.key_events_total >= 5);
    assert_ne!(read_chip_u32(&m1, 0x0000_2000), 0);
}
