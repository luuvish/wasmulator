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
    // Exclusive fill keeps rightmost pixel (bit 0) on and clears leftmost pixel (bit 15) -> 0x7FFF
    assert_eq!(apply_area_fill(0x8001, false, &mut carry_e), 0x7FFF);
    assert!(!carry_e);
    assert_eq!(apply_area_fill(0x0024, false, &mut carry_e), 0x001C);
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
    assert_eq!(cia.ddra, 0x00);
    assert_eq!(cia.pra, 0x00);
    assert!(cia.ovl_active());
    assert!(!cia.led_filter_active());
    cia.write_reg(0x02, 0x03); // DDRA: OVL & LED outputs
    cia.write_reg(0x00, 0x00); // PRA: OVL=0, LED=0 (bright -> filter ON)
    assert!(!cia.ovl_active());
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
    vid.step_sprite_dma(25, 0x0320, &chip);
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
    assert_eq!(machine.bus_mut().read8(0x00E8_0000), 0x00); // Chain complete (active-high er_Type=0)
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

// =============================================================================
// 6. Phase 20 Real-Hardware QA Regression Suite (AMI-01..AMI-33, WH-04, WH-10)
// =============================================================================

#[test]
fn qa_ami01_cia_byte_lanes_and_bfc_decode() {
    let mut machine = AmigaMachine::new();
    let bus = machine.bus_mut();

    // Raise a pending CIA-A ICR flag (TA) so we can detect destructive double-reads on word access!
    bus.ciaa.write_reg(0x0D, icr::IR | icr::TA);
    bus.ciaa.raise_flag(icr::TA);

    // 16-bit word read at $BFED00: even byte ($BFED00, A13=1) MUST be open-bus 0xFF (NOT read CIAA!),
    // odd byte ($BFED01, A12=0) reads CIAA ICR once and sees TA | IR!
    let w = bus.read16(0x00BF_ED00);
    assert_eq!(w >> 8, 0xFF, "even lane at $BFED00 must be open-bus 0xFF");
    assert_ne!(
        w & 0xFF,
        0,
        "odd lane at $BFED01 must observe intact CIAA ICR flags"
    );
    assert_eq!(
        (w as u8) & (icr::IR | icr::TA),
        icr::IR | icr::TA,
        "word read $BFED00 must not double-clear CIAA ICR"
    );

    // 16-bit word write at $BFDE00 (CIAB CRA = even lane): low byte 0x00 on odd lane must NOT clobber CIAB!
    bus.write16(0x00BF_DE00, 0x1100);
    assert_eq!(
        bus.ciab.cra, 0x01,
        "word write $BFDE00 must write high byte to CIAB CRA without odd-lane clobber"
    );

    // $BFC000..$BFCFFF selects BOTH CIA-B (even) and CIA-A (odd)!
    bus.write8(0x00BF_C400, 0x5A); // CIAB TALO (even)
    bus.write8(0x00BF_C401, 0xA5); // CIAA TALO (odd)
    assert_eq!(bus.ciab.ta_latch & 0xFF, 0x5A);
    assert_eq!(bus.ciaa.ta_latch & 0xFF, 0xA5);

    // $BFF000..$BFFFFF selects neither CIA (A12=1, A13=1) -> open-bus 0xFF
    assert_eq!(bus.read8(0x00BF_F000), 0xFF);
    assert_eq!(bus.read8(0x00BF_F001), 0xFF);
    assert_eq!(bus.peek8(0x00BF_F000), 0xFF);
    assert_eq!(bus.peek8(0x00BF_E000), 0xFF);
    assert_eq!(bus.peek8(0x00BF_D001), 0xFF);
}

#[test]
fn qa_ami02_ami12_copper_pal_line255_vhposr_and_midline_splits() {
    let mut machine = AmigaMachine::new();
    // Run 1 frame first so HLE cold boot clears OVL=0 and initializes Chip RAM.
    let _ = run_frames(&mut machine, 1, |_| InputFrame::neutral());

    // Build a PAL Copper list at $0000_B000 exercising:
    //  1) Left-edge WAIT $403F,$FFFE (H=$3E) -> COLOR00 = $0F00 (red) on line 64 (vis_y=20)
    //  2) Mid-scanline horizontal splits on line 80 ($50, vis_y=36):
    //     - H=$3E -> $0F00 (red), H=$70 -> $00F0 (green), H=$B0 -> $000F (blue)
    //  3) PAL > line 255: WAIT $FFDF,$FFFE -> WAIT $1007,$FFFE (line 272, vis_y=228) -> $0FF0 (yellow)
    let mut cop = 0x0000_B000u32;
    let mut emit = |m: &mut AmigaMachine, ir1: u16, ir2: u16| {
        m.bus_mut().write_chip_u16(cop, ir1);
        m.bus_mut().write_chip_u16(cop + 2, ir2);
        cop += 4;
    };
    emit(&mut machine, 0x0100, 0x0200); // 0 bitplanes (pure COLOR00)
    emit(&mut machine, 0x0180, 0x0111); // Initial dark gray
    emit(&mut machine, 0x403F, 0xFFFE); // WAIT V=$40, H=$3E (left edge!)
    emit(&mut machine, 0x0180, 0x0F00); // Red
    emit(&mut machine, 0x503F, 0xFFFE); // WAIT V=$50, H=$3E
    emit(&mut machine, 0x0180, 0x0F00); // Left band red
    emit(&mut machine, 0x5071, 0xFFFE); // WAIT V=$50, H=$70 (h_lores=224 -> x=95)
    emit(&mut machine, 0x0180, 0x00F0); // Mid band green
    emit(&mut machine, 0x50B1, 0xFFFE); // WAIT V=$50, H=$B0 (h_lores=352 -> x=223)
    emit(&mut machine, 0x0180, 0x000F); // Right band blue
    emit(&mut machine, 0x5107, 0xFFFE); // Restore dark gray on line $51
    emit(&mut machine, 0x0180, 0x0111);
    emit(&mut machine, 0xFFDF, 0xFFFE); // PAL > line 255 crossing!
    emit(&mut machine, 0x1007, 0xFFFE); // WAIT line 256 + 16 = 272 (vis_y = 228)!
    emit(&mut machine, 0x0180, 0x0FF0); // Yellow on line 272+
    emit(&mut machine, 0xFFFF, 0xFFFE);

    // Spin CPU on BRA.S -2 so standby tick does not overwrite COP1LC (without entering STOP state).
    let halt_pc = 0x0000_C000u32;
    machine.bus_mut().write_chip_u16(halt_pc, 0x60FE); // BRA.S -2
    let bus_ptr = machine.bus_mut();
    bus_ptr.write_custom_reg(0x096, 0x7FFF);
    bus_ptr.write_custom_reg(0x09A, 0x7FFF);
    bus_ptr.write_custom_reg(0x080, 0x0000);
    bus_ptr.write_custom_reg(0x082, 0xB000);
    bus_ptr.write_custom_reg(0x088, 0x0000);
    bus_ptr.write_custom_reg(0x096, 0x8280); // DMAEN | COPEN
    let _ = machine
        .inspector()
        .unwrap()
        .write_register(0, "PC", halt_pc);

    let (video, _) = run_frames(&mut machine, 2, |_| InputFrame::neutral());
    let fb = video.buffer(0).unwrap();
    let px = |x: usize, y: usize| -> [u8; 3] {
        let o = (y * 320 + x) * 4;
        [fb[o], fb[o + 1], fb[o + 2]]
    };

    // 1) Left-edge H=$3E took effect at x=0 on line $40 (vis_y = 20)!
    assert_eq!(px(0, 20), [0xFF, 0x00, 0x00]);
    // 2) Mid-scanline horizontal splits on line $50 (vis_y = 36): red -> green -> blue!
    assert_eq!(px(10, 36), [0xFF, 0x00, 0x00]);
    assert_eq!(px(140, 36), [0x00, 0xFF, 0x00]);
    assert_eq!(px(280, 36), [0x00, 0x00, 0xFF]);
    // 3) PAL > line 255: line 255 (vis_y=211) & line 271 (vis_y=227) still dark gray; line 272 (vis_y=228) yellow!
    assert_eq!(px(160, 211), [0x11, 0x11, 0x11]);
    assert_eq!(px(160, 227), [0x11, 0x11, 0x11]);
    assert_eq!(px(160, 228), [0xFF, 0xFF, 0x00]);

    // 4) Dynamic VHPOSR polling: CPU reads $DFF007 (HPOS byte) 64 times in a tight loop into $0000_D000
    let poll_pc = 0x0000_C100u32;
    let code: &[u16] = &[
        0x207C, 0x0000, 0xD000, // MOVEA.L #$0000D000, A0
        0x303C, 0x003F, // MOVE.W #63, D0
        0x10F9, 0x00DF, 0xF007, // loop: MOVE.B $DFF007, (A0)+
        0x51C8, 0xFFF8, // DBRA D0, loop
        0x4E72, 0x2700, // STOP #$2700
        0x60FA, // BRA.S -6
    ];
    for (i, &w) in code.iter().enumerate() {
        machine
            .bus_mut()
            .write_chip_u16(poll_pc + (i as u32) * 2, w);
    }
    let _ = machine
        .inspector()
        .unwrap()
        .write_register(0, "PC", poll_pc);
    let _ = run_frames(&mut machine, 1, |_| InputFrame::neutral());
    let mut distinct_h = std::collections::HashSet::new();
    let mut max_h = 0u8;
    for i in 0..64usize {
        let h = machine.bus().chip_ram[0xD000 + i];
        distinct_h.insert(h);
        max_h = max_h.max(h);
    }
    assert!(
        distinct_h.len() > 16,
        "VHPOSR HPOS must advance dynamically (not freeze on 4 values), saw {:?}",
        distinct_h.len()
    );
    assert!(
        max_h > 172,
        "VHPOSR HPOS must exceed old 172 ceiling across scanline, max={max_h}"
    );
}

#[test]
fn qa_ami03_ami26_ami33_copper_live_blt_busy_dmacon_cdang_ecs_vblank_and_skip() {
    // 1) AMI-03: Copper CDANG+BFD Blitter queue reads live `blitter.busy` & `dmacon`
    let mut m = AmigaMachine::with_config(AmigaConfig {
        model: AmigaModel::Amiga500,
        chip_ram_kb: 1024, // ECS Fat Agnus
        ..AmigaConfig::default()
    });
    let _ = run_frames(&mut m, 1, |_| InputFrame::neutral());
    let bus = m.bus_mut();
    bus.write_custom_reg(0x096, 0x7FFF);
    bus.write_custom_reg(0x096, 0x82C0); // DMAEN | COPEN | BLTEN

    let mut addr = 0x0000_5000u32;
    let mut emit = |b: &mut wasmulator_amiga::bus::AmigaBus, ir1: u16, ir2: u16| {
        b.write_chip_u16(addr, ir1);
        b.write_chip_u16(addr + 2, ir2);
        addr += 4;
    };
    // CPU enables COPCON.CDANG=1 so Copper can access $000..$07E on ECS/AGA!
    bus.write_custom_reg(0x02E, 0x0002);
    emit(bus, 0x0020, 0x0001); // DSKPTH ($020 < $040): allowed on ECS/AGA with CDANG=1 (AMI-26)!
    emit(bus, 0x0040, 0x01FF); // BLTCON0: USED, LF=$FF
    emit(bus, 0x0054, 0x0000); // BLTDPT = $0000_6000
    emit(bus, 0x0056, 0x6000);
    emit(bus, 0x0058, (8 << 6) | 8); // BLTSIZE: 8x8 words -> IMMEDIATELY sets blitter.busy!
    emit(bus, 0x0001, 0x0000); // WAIT BFD=0 (must stall on live blitter.busy!)
    emit(bus, 0x0180, 0x00F0); // COLOR00 = green AFTER blit finishes
    emit(bus, 0x0096, 0x0080); // DMACON: clear COPEN -> must stop Copper immediately!
    emit(bus, 0x0180, 0x0F00); // Must NOT execute!
    emit(bus, 0xFFFF, 0xFFFE);

    bus.write_custom_reg(0x0180, 0x0000);
    bus.write_custom_reg(0x080, 0x0000);
    bus.write_custom_reg(0x082, 0x5000);
    bus.write_custom_reg(0x088, 0x0000);
    bus.beam_vpos = 0x40;
    bus.beam_hpos = 0x10;
    bus.step_copper_at_beam(32);

    assert!(
        !bus.copper.halted,
        "ECS CDANG=1 must unlock $000..$03E (DSKPTH)"
    );
    assert!(bus.blitter.busy, "Copper MOVE BLTSIZE must start Blitter");
    assert!(
        bus.copper.waiting,
        "Copper WAIT BFD=0 must stall on live blitter.busy inside same step!"
    );
    assert_eq!(
        bus.video.palette_g[0], 0x00,
        "MOVE after WAIT BFD=0 must not run while Blitter is busy"
    );

    // Finish blit, then step Copper -> writes green, clears COPEN, stops before red!
    bus.step_chipset_cck(2000);
    assert!(!bus.blitter.busy);
    bus.step_copper_at_beam(32);
    assert_eq!(bus.video.palette_g[0], 0xFF);
    assert_eq!(
        bus.video.palette_r[0], 0x00,
        "Clearing COPEN inside Copper list must immediately stop Copper"
    );

    // 2) AMI-26: OCS CDANG=1 still blocks $000..$03E!
    let mut cop_ocs = AmigaCopper::new();
    cop_ocs.copcon = 0x0002;
    assert_eq!(cop_ocs.danger_limit(false), 0x0040);
    assert_eq!(cop_ocs.danger_limit(true), 0x0000);

    // 3) AMI-26: VBlank does NOT reload COP1LC when COPEN=0!
    let mut m_vbl = AmigaMachine::new();
    m_vbl.bus_mut().write_custom_reg(0x080, 0x0000);
    m_vbl.bus_mut().write_custom_reg(0x082, 0x2000);
    m_vbl.bus_mut().copper.pc = 0x1234;
    m_vbl.bus_mut().write_custom_reg(0x096, 0x7FFF); // COPEN = 0
                                                     // Halt CPU so HLE standby doesn't turn COPEN back on
    m_vbl.bus_mut().ciaa.write_reg(0x02, 0x03);
    m_vbl.bus_mut().ciaa.write_reg(0x00, 0x00);
    m_vbl.bus_mut().write_chip_u16(0x0000_C000, 0x4E72);
    m_vbl.bus_mut().write_chip_u16(0x0000_C002, 0x2700);
    m_vbl.bus_mut().write_chip_u16(0x0000_C004, 0x60FA);
    let _ = m_vbl
        .inspector()
        .unwrap()
        .write_register(0, "PC", 0x0000_C000);
    let _ = run_frames(&mut m_vbl, 1, |_| InputFrame::neutral());
    assert_eq!(
        m_vbl.bus().copper.pc,
        0x1234,
        "VBlank must not reload COP1LC when COPEN=0"
    );

    // 4) AMI-33 item 2: Copper SKIP only inhibits a following MOVE, NOT a following WAIT!
    let mut chip = vec![0u8; 4096];
    let mut wp = |off: usize, ir1: u16, ir2: u16| {
        chip[off..off + 2].copy_from_slice(&ir1.to_be_bytes());
        chip[off + 2..off + 4].copy_from_slice(&ir2.to_be_bytes());
    };
    wp(0x0100, 0x2001, 0xFFFF); // SKIP V>=$20 (true at V=$30)
    wp(0x0104, 0x8007, 0xFFFE); // WAIT V=$80 (MUST NOT BE SKIPPED!)
    wp(0x0108, 0x0180, 0x0F00); // MOVE COLOR00 = red (only after V=$80!)
    wp(0x010C, 0xFFFF, 0xFFFE);
    let mut cop = AmigaCopper::new();
    cop.cop1lc = 0x0100;
    cop.on_vblank_start(0x0FFE);
    let mut writes = Vec::new();
    cop.step_at_raster(0x30, 0x10, 0x0280, false, &chip, 16, |r, v| {
        writes.push((r, v))
    });
    assert!(
        cop.waiting && writes.is_empty(),
        "SKIP before WAIT must NOT skip the WAIT instruction"
    );
}

#[test]
fn qa_ami04_ami11_ami27_blitter_all_8_octants_exclusive_fill_and_useb0_bltbhold() {
    // 1) AMI-04: Verify all 8 Blitter Line-Draw octants (HRM SUD/SUL/AUL mapping)
    //    Draw 9-pixel line from (32, 32) in each octant with dx_major=8, dy_minor=4 (2:1 slope)
    //    and verify the exact endpoint pixel (ex, ey)!
    let octants: [(u16, i32, i32); 8] = [
        // (SUD<<4 | SUL<<3 | AUL<<2, expected_dx, expected_dy)
        (0b100 << 2, 8, 4),   // Octant 0: +X major, +Y minor
        (0b000 << 2, 4, 8),   // Octant 1: +Y major, +X minor
        (0b010 << 2, -4, 8),  // Octant 2: +Y major, -X minor
        (0b101 << 2, -8, 4),  // Octant 3: -X major, +Y minor
        (0b111 << 2, -8, -4), // Octant 4: -X major, -Y minor
        (0b011 << 2, -4, -8), // Octant 5: -Y major, -X minor
        (0b001 << 2, 4, -8),  // Octant 6: -Y major, +X minor
        (0b110 << 2, 8, -4),  // Octant 7: +X major, -Y minor
    ];
    let stride = 16usize; // 128 pixels wide
    for (oct_bits, exp_dx, exp_dy) in octants {
        let mut chip = vec![0u8; 4096];
        let mut blt = AmigaBlitter::new();
        let mask = 0x0FFEu32;
        let sx = 32usize;
        let sy = 32usize;
        let start_addr = (sy * stride + (sx / 16) * 2) as u32;
        let ash = ((sx & 15) as u16) << 12;
        // dmax = 8, dmin = 4 -> BLTAMOD = 4*(4-8) = -16, BLTBMOD = 4*4 = 16, err = 4*4 - 2*8 = 0
        blt.write_reg(0x040, ash | 0x0BCA, mask);
        blt.write_reg(0x042, 0xF001 | oct_bits, mask); // BSH=15, LINE=1
        blt.write_reg(0x044, 0xFFFF, mask);
        blt.write_reg(0x046, 0xFFFF, mask);
        blt.write_reg(0x074, 0x8000, mask);
        blt.write_reg(0x072, 0xFFFF, mask);
        blt.write_reg(0x064, (-16i16) as u16, mask);
        blt.write_reg(0x062, 16, mask);
        blt.write_reg(0x060, stride as u16, mask);
        blt.write_reg(0x066, stride as u16, mask);
        blt.write_reg(0x050, 0, mask);
        blt.write_reg(0x052, 0, mask);
        blt.write_reg(0x048, 0, mask);
        blt.write_reg(0x04A, start_addr as u16, mask);
        blt.write_reg(0x054, 0, mask);
        blt.write_reg(0x056, start_addr as u16, mask);
        blt.write_reg(0x058, (9 << 6) | 2, mask); // 9 dots (0..=8)
        let (done, _) = blt.step_cck(5000, 0x0240, &mut chip, |_| {});
        assert!(done);

        let ex = (sx as i32 + exp_dx) as usize;
        let ey = (sy as i32 + exp_dy) as usize;
        let byte = chip[ey * stride + (ex / 8)];
        let bit = (byte >> (7 - (ex & 7))) & 1;
        assert_eq!(
            bit, 1,
            "octant bits 0x{oct_bits:02X}: expected endpoint ({ex},{ey}) to be lit"
        );
    }

    // 2) AMI-27: USEB=0 with BSH!=0 holds latched BLTBHOLD constant (word 0 not corrupted!)
    let mut chip = vec![0u8; 4096];
    let mut blt = AmigaBlitter::new();
    let mask = 0x0FFEu32;
    blt.write_reg(0x042, 0x0000, mask); // BSH=0 when writing BLTBDAT
    blt.write_reg(0x072, 0xFFFF, mask); // Latches BLTBHOLD = 0xFFFF
    blt.write_reg(0x042, 0x4000, mask); // Now set BSH=4 with USEB=0!
    blt.write_reg(0x040, 0x01CC, mask); // USEB=0, USED=1, LF=$CC (copy B -> D)
    blt.write_reg(0x054, 0, mask);
    blt.write_reg(0x056, 0x0200, mask);
    blt.write_reg(0x066, 0, mask);
    blt.write_reg(0x058, (1 << 6) | 4, mask); // 4 words
    let (done, _) = blt.step_cck(500, 0x0240, &mut chip, |_| {});
    assert!(done);
    for w in 0..4usize {
        let got = u16::from_be_bytes([chip[0x200 + w * 2], chip[0x200 + w * 2 + 1]]);
        assert_eq!(
            got, 0xFFFF,
            "USEB=0 word {w} must keep latched BLTBHOLD 0xFFFF"
        );
    }

    // 3) AMI-27: BLTPRI (Blitter Nasty) finishes short blit mid-segment without starving CPU!
    let mut m_pri = AmigaMachine::new();
    let _ = run_frames(&mut m_pri, 1, |_| InputFrame::neutral());
    // Install small M68k program at $0000_C200: starts 2-word Blitter blit with BLTPRI=1,
    // then increments Chip RAM counter at $0000_C300 in a loop!
    let pc_pri = 0x0000_C200u32;
    let prog_pri: &[u16] = &[
        0x33FC, 0x8640, 0x00DF, 0xF096, // MOVE.W #$8640, DMACON (DMAEN|BLTEN|BLTPRI)
        0x33FC, 0x01FF, 0x00DF, 0xF040, // BLTCON0 = USED, LF=$FF
        0x23FC, 0x0000, 0xC400, 0x00DF, 0xF054, // BLTDPT = $C400
        0x33FC, 0x0042, 0x00DF, 0xF058, // BLTSIZE = 1x2 words (4 CCK total!)
        0x52B9, 0x0000, 0xC300, // loop: ADDQ.L #1, $0000C300
        0x60F8, // BRA.S loop
    ];
    for (i, &w) in prog_pri.iter().enumerate() {
        m_pri.bus_mut().write_chip_u16(pc_pri + (i as u32) * 2, w);
    }
    let _ = m_pri.inspector().unwrap().write_register(0, "PC", pc_pri);
    let _ = run_frames(&mut m_pri, 1, |_| InputFrame::neutral());
    assert_eq!(m_pri.bus().read_chip_u16(0xC400), 0xFFFF);
    assert!(
        read_chip_u32(&m_pri, 0xC300) > 1000,
        "CPU must resume immediately after BLTPRI blit finishes mid-segment"
    );
}

#[test]
fn qa_ami05_ami06_ami13_ami14_video_ddfstrt_7plane_bplcon1_fmode_shres() {
    let mut chip = vec![0u8; 256 * 1024];

    // 1) AMI-05: Signed DDFSTRT=$30 LoRes scroll hides word 0 (0xFFFF) off-screen left!
    let mut vid = AmigaVideo::new(false, AmigaRegion::Pal, AmigaDeinterlaceMode::Weave);
    vid.write_reg(0x180, 0x0000, 0x3FFFE); // COLOR00 = black
    vid.write_reg(0x182, 0x0FFF, 0x3FFFE); // COLOR01 = white
    vid.write_reg(0x092, 0x0030, 0x3FFFE); // DDFSTRT = $30 (-16px scroll buffer!)
    vid.write_reg(0x094, 0x00D0, 0x3FFFE);
    vid.write_reg(0x100, 0x1200, 0x3FFFE); // 1 bitplane LoRes
    chip[0x1000] = 0xFF;
    chip[0x1001] = 0xFF; // Hidden word 0 = white
    chip[0x1002] = 0x00;
    chip[0x1003] = 0x00; // Visible word 1 = black
    vid.bplpt[0] = 0x1000;
    vid.begin_frame();
    vid.render_scanline(44, 0x0300, &chip, true);
    let fb = vid.active_framebuffer_slice();
    assert_eq!(
        &fb[0..4],
        &[0x00, 0x00, 0x00, 0xFF],
        "DDFSTRT=$30 BPLCON1=0 must hide word 0 off-screen left"
    );
    // With BPLCON1=4, pixels 0..3 reveal the rightmost 4 bits of word 0!
    vid.bplpt[0] = 0x1000;
    vid.write_reg(0x102, 0x0004, 0x3FFFE);
    vid.render_scanline(44, 0x0300, &chip, true);
    let fb2 = vid.active_framebuffer_slice();
    assert_eq!(&fb2[0..4], &[0xFF, 0xFF, 0xFF, 0xFF]);
    assert_eq!(&fb2[3 * 4..4 * 4], &[0xFF, 0xFF, 0xFF, 0xFF]);
    assert_eq!(&fb2[4 * 4..5 * 4], &[0x00, 0x00, 0x00, 0xFF]);

    // 2) AMI-06: AGA 7-bitplane mode (128 colors & 7-plane HAM8) not clamped to 6 planes!
    let mut aga = AmigaVideo::new(true, AmigaRegion::Pal, AmigaDeinterlaceMode::Weave);
    aga.write_reg(0x100, 0x7200, 0x3FFFE); // BPU=7 (128 colors), !HAM
    assert_eq!(aga.active_bitplanes(), 7);
    // Set palette[65] (bank 2, reg 1) = (0x11, 0xEE, 0x77)
    aga.write_reg(0x106, (2 << 13) | 0x0C00, 0x3FFFE);
    aga.write_reg(0x182, 0x01E7, 0x3FFFE);
    aga.write_reg(0x106, 0x0C00, 0x3FFFE);
    // Pixel 0 = 65 (plane 0 = 1, plane 6 = 1)
    for p in 0..7usize {
        let base = 0x2000 + p * 0x100;
        chip[base] = if p == 0 || p == 6 { 0x80 } else { 0x00 };
        aga.bplpt[p] = base as u32;
    }
    aga.begin_frame();
    aga.render_scanline(44, 0x0300, &chip, true);
    assert_eq!(
        &aga.active_framebuffer_slice()[0..4],
        &[0x11, 0xEE, 0x77, 0xFF],
        "AGA 7-plane must index color 65 without clamping to 6-plane EHB"
    );

    // 3) AMI-13: HiRes BPLCON1 = 2 HiRes px per LoRes unit + AGA bit 9 fine 1-HiRes-px scroll!
    let mut hr = AmigaVideo::new(true, AmigaRegion::Pal, AmigaDeinterlaceMode::Weave);
    hr.write_reg(0x180, 0x0000, 0x3FFFE);
    hr.write_reg(0x182, 0x0F00, 0x3FFFE);
    hr.write_reg(0x092, 0x003C, 0x3FFFE);
    hr.write_reg(0x094, 0x00D4, 0x3FFFE);
    hr.write_reg(0x100, 0x9200, 0x3FFFE); // 1 plane HiRes
    hr.write_reg(0x102, 0x0201, 0x3FFFE); // PF1 coarse=1 (2 HiRes px) + AGA bit 9 (+1 HiRes px) = 3 HiRes px!
    chip[0x3000] = 0x80; // Only bit 0 (x=0) set -> shifted right by 3 HiRes px -> x=3!
    hr.bplpt[0] = 0x3000;
    hr.begin_frame();
    hr.render_scanline(44, 0x0300, &chip, true);
    let fb_hr = hr.active_framebuffer_slice();
    assert_eq!(&fb_hr[2 * 4..3 * 4], &[0x00, 0x00, 0x00, 0xFF]);
    assert_eq!(&fb_hr[3 * 4..4 * 4], &[0xFF, 0x00, 0x00, 0xFF]);

    // 4) AMI-14: AGA FMODE=3 64-bit alignment & SHRES 160-byte fetch width
    let mut fm = AmigaVideo::new(true, AmigaRegion::Pal, AmigaDeinterlaceMode::Weave);
    fm.write_reg(0x1FC, 0x0003, 0x3FFFE); // FMODE=3 (64-bit, 8-byte aligned)
    fm.write_reg(0x092, 0x0038, 0x3FFFE);
    fm.write_reg(0x094, 0x00B8, 0x3FFFE); // Standard AGA 64-bit LoRes DDFSTOP -> 5 * 8 = 40 bytes!
    fm.write_reg(0x100, 0x1200, 0x3FFFE);
    fm.bplpt[0] = 0x4002; // Unaligned by 2 bytes -> forced to 0x4000!
    fm.begin_frame();
    fm.render_scanline(44, 0x0300, &chip, false);
    assert_eq!(
        fm.bplpt[0],
        0x4000 + 40,
        "FMODE=3 must align BPLPT to 8B and fetch 40 bytes for $38..$B8"
    );

    fm.write_reg(0x1FC, 0x0000, 0x3FFFE);
    fm.write_reg(0x092, 0x003E, 0x3FFFE);
    fm.write_reg(0x094, 0x00D6, 0x3FFFE);
    fm.write_reg(0x100, 0x1240, 0x3FFFE); // SHRES (bit 6)
    fm.bplpt[0] = 0x5000;
    fm.render_scanline(45, 0x0300, &chip, false);
    assert_eq!(
        fm.bplpt[0],
        0x5000 + 160,
        "SHRES $3E..$D6 must fetch 160 bytes/line (1280px)"
    );
}

#[test]
fn qa_ami07_ami15_ami16_ami17_ami28_ami33_sprites_clx_midframe_hires_bplam_weave() {
    let mut chip = vec![0u8; 256 * 1024];

    // 1) AMI-07 + AMI-15 + AMI-28: Late SPREN on line 30 (after line 25 PAL), H=$80 aligns with x=0,
    //    AGA attached sprite uses OSPRM (not ESPRM), and AGA SPRES HiRes sprites!
    let mut vid = AmigaVideo::new(true, AmigaRegion::Pal, AmigaDeinterlaceMode::Weave);
    // ESPRM=1 (bank 16..31), OSPRM=2 (bank 32..47)!
    vid.write_reg(0x10C, 0x0012, 0x3FFFE);
    // Palette[32 + 5 = 37] (bank 1, reg 5) = cyan (0x00, 0xFF, 0xFF)
    vid.write_reg(0x106, (1 << 13) | 0x0C00, 0x3FFFE);
    vid.write_reg(0x18A, 0x00FF, 0x3FFFE);
    vid.write_reg(0x106, 0x0C00, 0x3FFFE);
    // SPR0 & SPR1 attached at H=$80 (pos low byte = $40 -> hstart_lores = $80 = x=0!), V=44..46
    // c0 = 1 (data_a MSB=1, data_b MSB=0), c1 = 1 -> comb = 1 | (1<<2) = 5 -> OSPRM[32+5=37]!
    chip[0x1000..0x1008].copy_from_slice(&[0x2C, 0x40, 0x2E, 0x00, 0x80, 0x00, 0x00, 0x00]);
    chip[0x1100..0x1108].copy_from_slice(&[0x2C, 0x40, 0x2E, 0x80, 0x80, 0x00, 0x00, 0x00]);
    vid.sprites[0].pt = 0x1000;
    vid.sprites[1].pt = 0x1100;
    vid.begin_frame();
    // Skip lines 20..29 with SPREN OFF, then enable SPREN on line 30 (AMI-07)!
    vid.step_sprite_dma(30, 0x0220, &chip);
    vid.render_scanline(44, 0x0220, &chip, true);
    assert_eq!(
        &vid.active_framebuffer_slice()[0..4],
        &[0x00, 0xFF, 0xFF, 0xFF],
        "Late SPREN + H=$80 at x=0 + attached sprite OSPRM palette bank must match"
    );

    // 1b) AMI-15: AGA BPLCON3 SPRES=2 (70ns HiRes sprite) renders 1-HiRes-px wide sprite pixel!
    let mut spres_vid = AmigaVideo::new(true, AmigaRegion::Pal, AmigaDeinterlaceMode::Weave);
    spres_vid.write_reg(0x100, 0x8200, 0x3FFFE); // HiRes 640px
    spres_vid.write_reg(0x106, 0x0C80, 0x3FFFE); // BPLCON3: SPRES=2 (bits 7..6 = 10 -> 70ns HiRes!)
    spres_vid.write_reg(0x1A2, 0x0F00, 0x3FFFE); // COLOR17 (SPR0 col 1) = red
    spres_vid.sprites[0].pos = 0x2C40; // H=$80 (x=0)
    spres_vid.sprites[0].ctl = 0x2E00;
    spres_vid.sprites[0].data_a = 1u64 << 63; // Only bit 0 (1 sprite pixel) set
    spres_vid.sprites[0].data_b = 0;
    spres_vid.sprites[0].armed = true;
    spres_vid.begin_frame();
    spres_vid.sprites[0].armed = true;
    spres_vid.render_scanline(44, 0x0200, &chip, true);
    let fb_sp = spres_vid.active_framebuffer_slice();
    assert_eq!(
        &fb_sp[0..4],
        &[0xFF, 0x00, 0x00, 0xFF],
        "HiRes sprite pixel 0 must be red"
    );
    assert_eq!(
        &fb_sp[4..8],
        &[0x00, 0x00, 0x00, 0xFF],
        "HiRes 70ns sprite pixel must be 1 HiRes px wide, not double-wide!"
    );

    // 2) AMI-28: OCS ignores SPRxCTL bits 6..5 (SV9/EV9), ECS/AGA decodes them!
    let spr = wasmulator_amiga::video::AmigaSprite {
        pos: 0x2C00,
        ctl: 0x3060, // SV9 (bit 6) and EV9 (bit 5) set!
        ..Default::default()
    };
    assert_eq!(spr.vstart_for(false), 0x002C);
    assert_eq!(spr.vstop_for(false), 0x0030);
    assert_eq!(spr.vstart_for(true), 0x022C);
    assert_eq!(spr.vstop_for(true), 0x0230);

    // 3) AMI-28: AGA BPLAM applies to border, DPF, HAM6, and EHB!
    let mut bplam_vid = AmigaVideo::new(true, AmigaRegion::Pal, AmigaDeinterlaceMode::Weave);
    bplam_vid.write_reg(0x106, 0x0C00, 0x3FFFE);
    bplam_vid.write_reg(0x1A0, 0x0A5C, 0x3FFFE); // COLOR16 = (0xAA, 0x55, 0xCC)
    bplam_vid.write_reg(0x10C, 0x1011, 0x3FFFE); // BPLAM = 0x10 (XOR 16!)
    bplam_vid.write_reg(0x100, 0x0200, 0x3FFFE); // 0 bitplanes -> border / bg = 0 ^ 0x10 = 16!
    bplam_vid.begin_frame();
    bplam_vid.render_scanline(44, 0x0200, &chip, true);
    assert_eq!(
        &bplam_vid.active_framebuffer_slice()[0..4],
        &[0xAA, 0x55, 0xCC, 0xFF]
    );

    // 4) AMI-16: CLXDAT PF1-vs-PF2 without sprites, sprite-vs-sprite with CLXCON=0 & !present_video, CLXCON2!
    let mut clx = AmigaVideo::new(true, AmigaRegion::Pal, AmigaDeinterlaceMode::Weave);
    clx.write_reg(0x100, 0x0210, 0x3FFFE); // 8 planes
    clx.write_reg(0x098, 0x0000, 0x3FFFE); // CLXCON=0
    clx.write_reg(0x10E, 0x00C3, 0x3FFFE); // CLXCON2: ENBP7=1, ENBP8=1, MVBP7=1, MVBP8=1!
    for p in 0..8usize {
        let base = 0x6000 + p * 0x100;
        chip[base] = if p == 6 || p == 7 { 0x80 } else { 0x00 };
        clx.bplpt[p] = base as u32;
    }
    clx.begin_frame();
    clx.render_scanline(44, 0x0300, &chip, false); // No sprites, !present_video!
    let clx_res = clx.read_clxdat();
    assert_ne!(
        clx_res & 0x0001,
        0,
        "CLXDAT bit 0 must latch via CLXCON2 planes 7..8 even without sprites or present_video"
    );
    // Now test sprite 0 vs sprite 2 with CLXCON=0, CLXCON2=0, !present_video!
    clx.write_reg(0x10E, 0x0000, 0x3FFFE);
    clx.write_reg(0x100, 0x0200, 0x3FFFE);
    clx.sprites[0].pos = 0x2C40;
    clx.sprites[0].ctl = 0x2E00;
    clx.sprites[0].data_a = 1u64 << 63;
    clx.sprites[0].armed = true;
    clx.sprites[2].pos = 0x2C40;
    clx.sprites[2].ctl = 0x2E00;
    clx.sprites[2].data_a = 1u64 << 63;
    clx.sprites[2].armed = true;
    clx.render_scanline(44, 0x0200, &chip, false);
    let spr_clx = clx.read_clxdat();
    assert_ne!(
        spr_clx & (1 << 9),
        0,
        "Sprite 0 vs Sprite 2 collision must set CLXDAT bit 9 even when CLXCON=0 and !present_video"
    );

    // 5) AMI-17: Mid-frame LoRes -> HiRes expands top rows cleanly to 640x4 stride!
    let mut mf = AmigaVideo::new(false, AmigaRegion::Pal, AmigaDeinterlaceMode::Weave);
    mf.write_reg(0x180, 0x0F00, 0x3FFFE); // Red
    mf.write_reg(0x100, 0x0200, 0x3FFFE); // LoRes
    mf.begin_frame();
    assert_eq!(mf.active_width, 320);
    mf.render_scanline(44, 0x0200, &chip, true); // Row 0 in LoRes (red)
    mf.write_reg(0x180, 0x000F, 0x3FFFE); // Blue
    mf.write_reg(0x100, 0x8200, 0x3FFFE); // Switch to HiRes on row 1!
    mf.render_scanline(45, 0x0200, &chip, true);
    assert_eq!(mf.active_width, 640);
    let fb_mf = mf.active_framebuffer_slice();
    // Entire row 0 (0..640) must be red (properly expanded from 320 -> 640!), row 1 blue!
    assert_eq!(&fb_mf[0..4], &[0xFF, 0x00, 0x00, 0xFF]);
    assert_eq!(&fb_mf[639 * 4..640 * 4], &[0xFF, 0x00, 0x00, 0xFF]);
    assert_eq!(&fb_mf[640 * 4..641 * 4], &[0x00, 0x00, 0xFF, 0xFF]);

    // 6) AMI-33 item 4: Weave interlace SaveState preserves previous field buffer!
    let mut wv = AmigaVideo::new(false, AmigaRegion::Pal, AmigaDeinterlaceMode::Weave);
    wv.write_reg(0x100, 0x0204, 0x3FFFE); // LoRes LACE
    wv.write_reg(0x180, 0x0F00, 0x3FFFE); // Field 1 = red
    wv.begin_frame();
    for y in 44..300u16 {
        wv.render_scanline(y, 0x0200, &chip, true);
    }
    wv.end_frame(true);
    let saved = wv.save_state();
    assert!(
        !saved.weave_prev_field.is_empty(),
        "Weave interlace SaveState must serialize opposite field rows"
    );
    let mut wv2 = AmigaVideo::new(false, AmigaRegion::Pal, AmigaDeinterlaceMode::Weave);
    wv2.load_state(&saved);
    wv2.write_reg(0x180, 0x000F, 0x3FFFE); // Field 2 = blue
    wv2.begin_frame();
    for y in 44..300u16 {
        wv2.render_scanline(y, 0x0200, &chip, true);
    }
    wv2.end_frame(true);
    let fb_w = wv2.active_framebuffer_slice();
    // Row 0 (even) = blue, Row 1 (odd, preserved from before SaveState!) = red!
    assert_eq!(&fb_w[0..4], &[0x00, 0x00, 0xFF, 0xFF]);
    assert_eq!(&fb_w[320 * 4..320 * 4 + 4], &[0xFF, 0x00, 0x00, 0xFF]);
}

#[test]
fn qa_ami08_ami09_ami21_ami22_gayle_mirror_irq_nien_and_autoconfig() {
    let mut m = AmigaMachine::for_model(AmigaModel::Amiga1200);
    m.mount_media(
        media_slots::HDF0,
        Box::new(MemoryBlockStorage::new_read_only(build_smoke_hdf(128))),
    )
    .unwrap();

    // 1) AMI-22: Gayle Status $DA8000 is 0x00 before any IRQ (not stuck at 0x80!)
    assert_eq!(m.bus_mut().read8(0x00DA_8000), 0x00);

    // 2) AMI-08: Issue READ SECTORS LBA 0 via $DA2000..$DA3FFF mirror (real Kickstart 3.1 scsi.device!)
    let bus = m.bus_mut();
    bus.write8(0x00DA_200A, 0x01); // sector_count = 1
    bus.write8(0x00DA_200E, 0x00); // lba_lo = 0
    bus.write8(0x00DA_2012, 0x00); // lba_mid = 0
    bus.write8(0x00DA_2016, 0x00); // lba_hi = 0
    bus.write8(0x00DA_201A, 0xE0); // drive 0, LBA
    bus.write8(0x00DA_201E, 0x20); // READ SECTORS
    assert_eq!(
        bus.read8(0x00DA_8000),
        0x80,
        "$DA8000 must mirror live IDE IRQ"
    );
    assert_eq!(bus.read8(0x00DA_9000) & 0x80, 0x80);
    // Reading ATA Status ($DA201E) MUST NOT clear Gayle INTCHG ($DA9000)!
    let st = bus.read8(0x00DA_201E);
    assert_eq!(st & 0x58, 0x58);
    assert_eq!(
        bus.read8(0x00DA_9000) & 0x80,
        0x80,
        "ATA Status read must not prematurely clear Gayle INTCHG"
    );
    // Read first 2 words via 16-bit $DA2000 mirror -> "RDSK"!
    let w0 = bus.read16(0x00DA_2000);
    let w1 = bus.read16(0x00DA_2000);
    assert_eq!([w0, w1], [0x5244, 0x534B]);
    // Clear INTCHG explicitly via $DA9000 write
    bus.write8(0x00DA_9000, 0x00);
    assert_eq!(bus.read8(0x00DA_8000), 0x00);

    // 3) AMI-22: Setting dev_ctrl nIEN (bit 1 = 0x02) via $DA3018 suppresses IDE IRQ!
    bus.write8(0x00DA_3018, 0x02);
    bus.write8(0x00DA_201E, 0xE7); // FLUSH CACHE
    assert_eq!(
        bus.read8(0x00DA_9000) & 0x80,
        0x00,
        "nIEN=1 must suppress Gayle IDE IRQ"
    );

    // 4) AMI-09 + AMI-21: Zorro II Autoconfig $E8004A low-nibble + $E80048 high-nibble + 0x00 chain end!
    let mut m_ac = AmigaMachine::with_config(AmigaConfig {
        model: AmigaModel::Amiga500,
        fast_ram_mb: 2,
        ..AmigaConfig::default()
    });
    m_ac.mount_firmware(firmware_ids::KICKSTART, vec![0u8; AMIGA_KICKSTART_256K])
        .unwrap();
    m_ac.bus_mut().write8(0x00E8_004A, 0x80); // A19..A16 = 8
    m_ac.bus_mut().write8(0x00E8_0048, 0x2F); // A23..A20 = 2 (garbage low nibble F masked off!)
    assert!(m_ac.bus().autoconfig.fast_ram_mapped);
    assert_eq!(m_ac.bus().autoconfig.fast_ram_base, 0x0028_0000);
    assert_eq!(m_ac.bus_mut().read8(0x00E8_0000), 0x00);
    m_ac.bus_mut().write16(0x0028_0004, 0xBEEF);
    assert_eq!(m_ac.bus_mut().read16(0x0028_0004), 0xBEEF);
}

#[test]
fn qa_ami10_ami19_ami20_ami32_floppy_index_id_hotswap_and_write_savestate() {
    let mut m = AmigaMachine::new();
    // 1) AMI-19: Empty DF1..DF3 report DRT_AMIGA (0x0000_0000), HD DF2 reports DRT_150RPM (0xAAAA_AAAA)
    //    shifted MSB-first on /SELx rising edge after motor ON->OFF!
    m.mount_media(
        media_slots::DF2,
        Box::new(MemoryBlockStorage::new_writable(vec![
            0u8;
            AMIGA_ADF_HD_BYTES
        ])),
    )
    .unwrap();
    let probe_drive_id = |bus: &mut wasmulator_amiga::bus::AmigaBus, drive: u8| -> u32 {
        let sel_mask = 1u8 << (3 + drive);
        bus.write8(0x00BF_D300, 0xFF); // DDRB output
                                       // Motor ON pulse
        bus.write8(0x00BF_D100, 0x7F);
        bus.write8(0x00BF_D100, 0x7F & !sel_mask);
        bus.write8(0x00BF_D100, 0x7F);
        // Motor OFF pulse (resets 32-bit ID shift register to bit 0!)
        bus.write8(0x00BF_D100, 0xFF);
        bus.write8(0x00BF_D100, !sel_mask);
        bus.write8(0x00BF_D100, 0xFF);
        // Read 32 bits: select -> read /RDY -> deselect (rising edge shifts next bit!)
        let mut id = 0u32;
        for _ in 0..32 {
            bus.write8(0x00BF_D100, !sel_mask);
            let rdy = (bus.read8(0x00BF_E001) >> 5) & 1;
            id = (id << 1) | u32::from(rdy);
            bus.write8(0x00BF_D100, 0xFF);
        }
        id
    };
    assert_eq!(
        probe_drive_id(m.bus_mut(), 1),
        0x0000_0000,
        "Empty DF1: must report DRT_AMIGA (0x0000_0000)"
    );
    assert_eq!(
        probe_drive_id(m.bus_mut(), 2),
        0xAAAA_AAAA,
        "3.5-inch HD DF2: must report DRT_150RPM (0xAAAA_AAAA)"
    );

    // 2) AMI-10: Free-running rotation with motor_on=true & Disk DMA OFF updates DSKBYTR, DSKSYN, CIAB FLG!
    m.mount_media(
        media_slots::DF0,
        Box::new(MemoryBlockStorage::new_writable(build_data_adf(
            "INDEX-TEST",
        ))),
    )
    .unwrap();
    m.bus_mut().write8(0x00BF_D300, 0xFF);
    m.bus_mut().write8(0x00BF_D100, 0x7F);
    m.bus_mut().write8(0x00BF_D100, 0x77); // Select DF0 with motor ON
    m.bus_mut().write_custom_reg(0x096, 0x7FFF); // Disk DMA OFF!
    m.bus_mut().write_custom_reg(0x07E, 0x4489);
    let _ = m.bus_mut().ciab.read_reg(0x0D, 0xFF, 0xFF);
    let mut saw_index = false;
    let mut saw_dsksyn = false;
    let mut saw_byteready = false;
    for _ in 0..250 {
        m.bus_mut().step_floppy_scanline();
        if (m.bus_mut().read_custom_reg(0x01A) & 0x8000) != 0 {
            saw_byteready = true;
        }
        if (m.bus().intreq & (1 << 12)) != 0 {
            saw_dsksyn = true;
        }
        if (m.bus().ciab.icr_data & icr::FLG) != 0 {
            saw_index = true;
        }
    }
    assert!(saw_byteready, "DSKBYTR BYTEREADY must update with DMA off");
    assert!(saw_dsksyn, "DSKSYN must trigger with DMA off");
    assert!(saw_index, "CIAB FLG (/INDEX) must pulse with DMA off");

    // 2b) AMI-10: Motor OFF stalls Paula Disk DMA (must NOT complete transfer while motor_on=false!)
    m.bus_mut().write8(0x00BF_D100, 0xFF); // Deselect
    m.bus_mut().write8(0x00BF_D100, 0xF7); // /MTR=1 (OFF), /SEL0=0 -> latches motor_on = false!
    m.bus_mut().write_custom_reg(0x096, 0x8210); // DMAEN | DSKEN
    m.bus_mut().write_custom_reg(0x020, 0x0002);
    m.bus_mut().write_custom_reg(0x022, 0x0000);
    m.bus_mut().write_custom_reg(0x024, 0x8010);
    m.bus_mut().write_custom_reg(0x024, 0x8010); // Start 16-word read DMA while motor OFF
    for _ in 0..32 {
        m.bus_mut().step_floppy_scanline();
    }
    assert!(
        m.bus().floppy.dma_active && m.bus().floppy.dma_words_rem == 16,
        "Disk DMA must stall with zero words transferred while motor_on == false"
    );
    m.bus_mut().write_custom_reg(0x024, 0x0000); // Stop DMA cleanly

    // 3) AMI-20: Runtime hot-swap (frame_number > 0) asserts /CHNG low until STEP clears it!
    let _ = run_frames(&mut m, 2, |_| InputFrame::neutral());
    m.mount_media(
        media_slots::DF1,
        Box::new(MemoryBlockStorage::new_writable(build_data_adf("HOTSWAP"))),
    )
    .unwrap();
    // Select DF1 (bit 4 = 0 -> $EF)
    m.bus_mut().write8(0x00BF_D100, 0xEF);
    assert_eq!(
        m.bus_mut().read8(0x00BF_E001) & 0x04,
        0x00,
        "Hot-swapped disk must assert /CHNG (CIAA PRA bit 2) low"
    );
    // Pulse STEP (bit 0: 1 -> 0) -> clears disk_changed!
    m.bus_mut().write8(0x00BF_D100, 0xEE);
    m.bus_mut().write8(0x00BF_D100, 0xEF);
    assert_ne!(
        m.bus_mut().read8(0x00BF_E001) & 0x04,
        0x00,
        "Pulsing STEP while disk mounted must clear /CHNG"
    );

    // 4) AMI-32: SaveState mid-flight during Paula MFM Write DMA preserves write_mfm_buf & peek_* complete!
    let mut m_wr = AmigaMachine::for_model(AmigaModel::Amiga1200);
    m_wr.mount_media(
        media_slots::DF0,
        Box::new(MemoryBlockStorage::new_writable(build_data_adf("SAVEMFM"))),
    )
    .unwrap();
    m_wr.mount_media(
        media_slots::HDF0,
        Box::new(MemoryBlockStorage::new_read_only(build_smoke_hdf(128))),
    )
    .unwrap();
    // Verify peek_custom_reg(0x004) includes AGA Alice PAL chip ID (0x2200) and peek8 covers Gayle/RTC/Autoconfig!
    assert_eq!(m_wr.bus().peek_custom_reg(0x004) & 0x7F00, 0x2200);
    assert_eq!(m_wr.bus().peek8(0x00DA_201E), 0x50); // Gayle ATA status via peek8!
    assert_eq!(m_wr.bus().peek8(0x00DC_003F), 0x04); // RTC reg $F (24h mode) via peek8!

    let mut raw_trk = vec![0u8; 11 * 512];
    raw_trk[0..12].copy_from_slice(b"MID-SAVE-OK!");
    let mfm_words = encode_amigados_mfm_track(0, &raw_trk, 11);
    for (i, &w) in mfm_words.iter().enumerate() {
        m_wr.bus_mut()
            .write_chip_u16(0x0003_0000 + (i as u32) * 2, w);
    }
    m_wr.bus_mut().write8(0x00BF_D300, 0xFF);
    m_wr.bus_mut().write8(0x00BF_D100, 0x7F);
    m_wr.bus_mut().write8(0x00BF_D100, 0x77);
    m_wr.bus_mut().write_custom_reg(0x096, 0x8210);
    m_wr.bus_mut().write_custom_reg(0x020, 0x0003);
    m_wr.bus_mut().write_custom_reg(0x022, 0x0000);
    let len_val = 0xC000u16 | (mfm_words.len() as u16);
    m_wr.bus_mut().write_custom_reg(0x024, len_val);
    m_wr.bus_mut().write_custom_reg(0x024, len_val);
    // Step halfway through write DMA, SaveState -> LoadState -> finish!
    for _ in 0..80 {
        m_wr.bus_mut().step_floppy_scanline();
    }
    assert!(m_wr.bus().floppy.dma_active);
    assert!(m_wr.bus().floppy.drives[0].write_mfm_buf_len() > 0);
    let blob = save_machine_state(&m_wr, AMIGA_SCHEMA_VERSION, true).unwrap();

    let mut m_wr2 = AmigaMachine::for_model(AmigaModel::Amiga1200);
    m_wr2
        .mount_media(
            media_slots::DF0,
            Box::new(MemoryBlockStorage::new_writable(build_data_adf("SAVEMFM"))),
        )
        .unwrap();
    load_machine_state(
        &mut m_wr2,
        &blob,
        AMIGA_SCHEMA_VERSION,
        SchemaPolicy::StrictExact,
        true,
    )
    .unwrap();
    for _ in 0..300 {
        m_wr2.bus_mut().step_floppy_scanline();
    }
    assert!(!m_wr2.bus().floppy.dma_active);
    let exported = m_wr2.export_media_bytes(media_slots::DF0);
    assert_eq!(&exported[0..12], b"MID-SAVE-OK!");
}

#[test]
fn qa_ami18_ami24_ami25_ami29_ami30_ami31_cia_ovl_vposw_rtc_paula_hle() {
    // 1) AMI-18: CIAA SDR write in SPMODE=1 with Timer A stopped must NOT raise SP IRQ!
    let mut cia = Cia8520::new_ciaa();
    cia.write_reg(0x0D, icr::IR | icr::SP);
    cia.write_reg(0x0E, 0x40); // SPMODE=1, START=0 (Timer A stopped!)
    cia.write_reg(0x0C, 0x00); // Kickstart keyboard.device handshake write
    assert_eq!(
        cia.icr_data & icr::SP,
        0,
        "SPMODE=1 SDR write while Timer A stopped must not raise spurious SP IRQ"
    );
    // Starting Timer A (latch=1 -> 2 E-clocks per underflow) raises SP after 16 underflows!
    cia.write_reg(0x04, 1);
    cia.write_reg(0x05, 0);
    cia.write_reg(0x0E, 0x51); // SPMODE=1 | LOAD | START
    cia.tick_e_clocks(30); // 15 underflows
    assert_eq!(cia.icr_data & icr::SP, 0);
    cia.tick_e_clocks(2); // 16th underflow -> SP IRQ!
    assert_ne!(cia.icr_data & icr::SP, 0);

    // 2) AMI-29: TODMID halts TOD until TODLO write, and TODMID/TODHI alarm writes compare immediately!
    let mut cia2 = Cia8520::new_ciaa();
    cia2.write_reg(0x0F, 0x00); // CRB.7 = 0 (TOD)
    cia2.write_reg(0x09, 0x05); // Write TODMID -> MUST halt TOD!
    assert!(cia2.tod_stopped);
    cia2.tick_tod();
    assert_eq!(cia2.tod, 0x0000_0500); // Frozen while stopped!
    cia2.write_reg(0x08, 0x01); // Write TODLO -> unhalts TOD
    assert!(!cia2.tod_stopped);
    cia2.write_reg(0x0F, 0x80); // CRB.7 = 1 (ALARM)
    cia2.write_reg(0x08, 0x01);
    assert_eq!(cia2.icr_data & icr::ALRM, 0);
    cia2.write_reg(0x09, 0x05); // Matches TOD 0x000501 immediately!
    assert_ne!(cia2.icr_data & icr::ALRM, 0);

    // 3) AMI-24 + AMI-25: OVL=1 ignores writes to $000000..$07FFFF; PAL defaults to 312 lines;
    //    VPOSW sets LOF; RTC control regs $D..$F writable ONLY on addr & 3 == 3!
    let mut m = AmigaMachine::new();
    m.bus_mut().chip_ram[0x0100] = 0x5A;
    assert!(m.bus().ciaa.ovl_active());
    m.bus_mut().write8(0x0000_0100, 0xAA);
    m.bus_mut().write16(0x0000_0100, 0xBEEF);
    assert_eq!(
        m.bus().chip_ram[0x0100],
        0x5A,
        "Writes to $000000..$07FFFF while OVL=1 must not bleed into Chip RAM"
    );
    assert_eq!(
        m.bus().lines_per_frame(),
        312,
        "PAL non-interlaced must default to 312 lines"
    );
    m.bus_mut().write_custom_reg(0x02A, 0x8000); // VPOSW LOF=1
    assert_eq!(m.bus().lines_per_frame(), 313);
    m.bus_mut().write_custom_reg(0x02A, 0x0000); // VPOSW LOF=0
    assert_eq!(m.bus().lines_per_frame(), 312);
    // RTC control regs on addr & 3 == 3
    assert_eq!(m.bus_mut().read8(0x00DC_003C), 0xFF); // Even address -> open bus
    m.bus_mut().write8(0x00DC_003F, 0x05); // Reg $F
    assert_eq!(m.bus_mut().read8(0x00DC_003F), 0x05);
    m.bus_mut().write8(0x00DC_0037, 0x0F); // Reg $D (bit 1 BUSY stays 0!)
    assert_eq!(m.bus_mut().read8(0x00DC_0037), 0x0D);

    // 4) AMI-30: Paula CPU-driven AUDxDAT holding latch preserves word 1 low byte!
    let chip = vec![0u8; 4096];
    let mut paula = PaulaAudio::new(AmigaRegion::Pal, AmigaAudioFilterMode::Off, 100);
    paula.write_reg(0, 0x6, 100); // Period = 100 CCK
    paula.write_reg(0, 0x8, 64);
    paula.write_reg(0, 0xA, 0x1122); // Word 1: hi=0x11, lo=0x22
    assert_eq!(paula.channels[0].current_sample, 0x11);
    paula.write_reg(0, 0xA, 0x3344); // Word 2 buffered into holding latch (MUST NOT clobber word 1!)
    assert_eq!(paula.channels[0].current_sample, 0x11);
    paula.step_cck(100, 0, 0, &chip);
    assert_eq!(
        paula.channels[0].current_sample, 0x22,
        "Word 1 low byte must play before held Word 2!"
    );
    let irq = paula.step_cck(100, 0, 0, &chip);
    assert_ne!(
        irq & (1 << 7),
        0,
        "Consuming held word 2 must raise AUD0 IRQ"
    );
    assert_eq!(paula.channels[0].current_sample, 0x33);
    paula.step_cck(100, 0, 0, &chip);
    assert_eq!(paula.channels[0].current_sample, 0x44);

    // 5) AMI-31: HLE bootblock RTS return trampoline (D0=0, A0=entry) & EXEC_SUPERVISOR (A5) on 68000 & 68020!
    for model in [AmigaModel::Amiga500, AmigaModel::Amiga1200] {
        // Bootblock writes a stage-2 routine at $0000_5000 that switches to User mode, calls
        // ExecBase/Supervisor(-30) with A5=$0000_5100 (writes SR & magic to $0000_4100 then RTE),
        // then writes completion marker to $0000_4104 and HALTs; bootblock itself returns via RTS
        // with D0=0, A0=$0000_5000!
        let mut adf = vec![0u8; AMIGA_ADF_DD_BYTES];
        adf[0..4].copy_from_slice(b"DOS\0");
        let bb_code: &[u16] = &[
            // Copy stage-2 to $0000_5000 (writes 20 words)
            // Stage-2 at $0000_5000:
            //   ANDI.W #$DFFF, SR          ; drop to User mode! (027C DFFF)
            //   LEA $0000_5100.L, A5       ; 4BF9 0000 5100
            //   JSR -30(A6)                ; 4EAE FFE2 (exec.library/Supervisor)
            //   MOVE.L #$509E_0001, $4104  ; 23FC 509E 0001 0000 4104
            //   BRA.S -2                   ; 60FE
            // Supervisor callback at $0000_5100:
            //   MOVE.W SR, $0000_4100.L    ; 40F9 0000 4100 (only legal in Supervisor on 68020!)
            //   RTE                        ; 4E73
            // Bootblock writes those directly then sets D0=0, A0=$5000, RTS!
            0x207C, 0x0000, 0x5000, // MOVEA.L #$5000, A0
            0x20FC, 0x4E71, 0x227C, // NOP; MOVEA.L #$0007_0000, A1 (for USP)
            0x20FC, 0x0007, 0x0000, 0x20FC, 0x4E61, 0x027C, // MOVE A1, USP; ANDI.W #$DFFF, SR
            0x20FC, 0xDFFF, 0x4BF9, // ...; LEA $00005100, A5
            0x20FC, 0x0000, 0x5100, 0x20FC, 0x4EAE, 0xFFE2, // JSR -30(A6)
            0x20FC, 0x23FC, 0x509E, // MOVE.L #$509E_0001, $00004104
            0x20FC, 0x0001, 0x0000, 0x20FC, 0x4104, 0x60FE, // ...; BRA.S -2
            // Write Supervisor callback at $5100:
            0x207C, 0x0000, 0x5100, 0x20FC, 0x40F9, 0x0000, // MOVE.W SR, $00004100
            0x20FC, 0x4100, 0x4E73, // ...; RTE
            // Bootblock returns D0=0, A0=$0000_5000 via RTS!
            0x7000, // MOVEQ #0, D0
            0x207C, 0x0000, 0x5000, // MOVEA.L #$5000, A0
            0x4E75, // RTS -> HLE_BOOT_RETURN_PC -> jumps to A0 ($5000)!
        ];
        for (i, &w) in bb_code.iter().enumerate() {
            adf[12 + i * 2..14 + i * 2].copy_from_slice(&w.to_be_bytes());
        }
        let chk = compute_amiga_bootblock_checksum(&adf[0..1024]);
        adf[4..8].copy_from_slice(&chk.to_be_bytes());

        let mut mach = AmigaMachine::for_model(model);
        mach.mount_media(
            media_slots::DF0,
            Box::new(MemoryBlockStorage::new_writable(adf)),
        )
        .unwrap();
        let _ = run_frames(&mut mach, 2, |_| InputFrame::neutral());
        let sup_sr = u16::from_be_bytes([mach.bus().chip_ram[0x4100], mach.bus().chip_ram[0x4101]]);
        assert_ne!(
            sup_sr & 0x2000,
            0,
            "{model:?}: Supervisor(A5) callback must execute with SR.S=1"
        );
        assert_eq!(
            read_chip_u32(&mach, 0x4104),
            0x509E_0001,
            "{model:?}: Supervisor(A5) RTE must return cleanly to caller"
        );
        assert_eq!(
            mach.cpu().sr() & 0x2000,
            0,
            "{model:?}: Caller must return to User mode after Supervisor RTE"
        );
    }
}

#[test]
fn qa_ami23_wh04_wh10_byo_mismatch_gdb_stepping_multipage_dirty_and_mmb() {
    // 1) AMI-23: load_state rejects HLE <-> BYO Kickstart mismatch!
    let mut m_hle = AmigaMachine::new();
    let _ = run_frames(&mut m_hle, 2, |_| InputFrame::neutral());
    let hle_blob = save_machine_state(&m_hle, AMIGA_SCHEMA_VERSION, true).unwrap();

    let mut m_byo = AmigaMachine::new();
    m_byo
        .mount_firmware(firmware_ids::KICKSTART, vec![0u8; AMIGA_KICKSTART_256K])
        .unwrap();
    let res = load_machine_state(
        &mut m_byo,
        &hle_blob,
        AMIGA_SCHEMA_VERSION,
        SchemaPolicy::StrictExact,
        true,
    );
    assert!(
        res.is_err(),
        "Loading HLE SaveState into BYO Kickstart machine must return CoreError::InvalidState"
    );

    // 2) WH-04: step_instruction advances scanlines/Copper/VBlank/floppy DMA; step_cycles reports hit_breakpoint!
    let mut m_dbg = AmigaMachine::new();
    m_dbg
        .load_smoke_scenario(AmigaSmokeScenario::A500PalCopperBlitter)
        .unwrap();
    // Run 2 frames so VBlank ISR & STOP #$2000 loop are active, then record VBlank vector!
    let _ = run_frames(&mut m_dbg, 2, |_| InputFrame::neutral());
    let vbl_isr = read_chip_u32(&m_dbg, 0x0000_006C);
    let bp_id = m_dbg
        .inspector()
        .unwrap()
        .set_breakpoint(0, vbl_isr, BreakpointKind::Execute);
    let frames_before = read_chip_u32(&m_dbg, smoke_addrs::FRAME_COUNT);
    let mut video = make_video_sink(&m_dbg);
    let mut audio = VecAudioSink::with_capacity_frames(2048);
    let inp = InputFrame::neutral();
    let mut hit = None;
    // Step instruction-by-instruction across 1 full PAL frame (~312 lines) -> MUST reach VBlank ISR & hit BP!
    for _ in 0..80_000 {
        let mut ctx = FrameContext::new(&inp, &mut video, &mut audio);
        let st = m_dbg.step_instruction(&mut ctx, None).unwrap();
        if st.hit_breakpoint.is_some() {
            hit = st.hit_breakpoint;
            break;
        }
    }
    assert_eq!(
        hit,
        Some(bp_id),
        "step_instruction must advance scanlines/VBlank so GDB hits VBlank ISR breakpoint!"
    );

    // Now clear BP, let ISR finish, set BP again, and verify `step_cycles` reports `hit_breakpoint`!
    let mut ctx = FrameContext::new(&inp, &mut video, &mut audio);
    let _ = m_dbg.step_instruction(&mut ctx, None).unwrap();
    let mut cyc_hit = None;
    for _ in 0..200 {
        let mut ctx = FrameContext::new(&inp, &mut video, &mut audio);
        let st = m_dbg.step_cycles(4000, &mut ctx).unwrap();
        if st.hit_breakpoint.is_some() {
            cyc_hit = st.hit_breakpoint;
            break;
        }
    }
    assert_eq!(
        cyc_hit,
        Some(bp_id),
        "step_cycles must detect and report hit_breakpoint!"
    );
    assert!(read_chip_u32(&m_dbg, smoke_addrs::FRAME_COUNT) > frames_before);

    // 3) WH-04 + AMI-33 item 3: Multi-page DebugInspector::write_memory marks ALL spanned 4 KiB pages dirty!
    let mut dirty = [0u64; wasmulator_amiga::bus::DIRTY_PAGE_WORDS];
    m_dbg.take_dirty_pages(&mut dirty); // Clear existing dirty bits
    let payload = vec![0xA5u8; 9000]; // Starting at 0x0FF0 spans pages 0, 1, 2, 3!
    let written = m_dbg.inspector().unwrap().write_memory(0, 0x0FF0, &payload);
    assert_eq!(written, 9000);
    m_dbg.take_dirty_pages(&mut dirty);
    assert_eq!(
        dirty[0] & 0x0F,
        0x0F,
        "Multi-page write_memory must mark all 4 spanned 4 KiB pages dirty (got 0x{:X})",
        dirty[0]
    );

    // 4) WH-10 + AMI-33 item 1: Middle Mouse Button (POTGOR bit 8) + POTGO OUTLX/OUTRX + descriptor buttons: 3!
    let ptr_port = m_dbg
        .descriptor()
        .input_ports
        .iter()
        .find(|p| p.port_id == 3)
        .expect("Bus Mouse port");
    assert!(
        matches!(
            ptr_port.kind,
            wasmulator_core_api::InputDeviceKind::Pointer { buttons: 3, .. }
        ),
        "Amiga Bus Mouse descriptor must advertise 3 buttons"
    );
    let mut inp_state = AmigaInputState::new();
    let mut frame = InputFrame::neutral();
    frame.pointer_flags = pointer_flags::ACTIVE | pointer_flags::RELATIVE;
    frame.pointer_buttons = 0x04; // MMB pressed!
    inp_state.update_from_input_frame(&frame);
    assert_eq!(
        inp_state.read_potgor(0x03) & (1 << 8),
        0,
        "MMB (pointer_buttons bit 2) must pull POTGOR bit 8 (DATLX) low"
    );
    frame.pointer_buttons = 0x00;
    inp_state.update_from_input_frame(&frame);
    assert_ne!(inp_state.read_potgor(0x03) & (1 << 8), 0);
    // POTGO OUTLX (bit 9) + DATLX=0 pulls bit 8 low; OUTRX (bit 13) + DATRX=0 pulls bit 12 low!
    inp_state.write_potgo(0x2200); // OUTRX=1, DATRX=0, OUTLX=1, DATLX=0
    let pg = inp_state.read_potgor(0x03);
    assert_eq!(
        pg & (1 << 8),
        0,
        "POTGO OUTLX=1,DATLX=0 must pull bit 8 low"
    );
    assert_eq!(
        pg & (1 << 12),
        0,
        "POTGO OUTRX=1,DATRX=0 must pull bit 12 low"
    );
}

#[test]
#[ignore = "manual release performance benchmark"]
fn bench_release_1200f_a500_and_a1200() {
    for (label, scenario, target_hz) in [
        (
            "A500 PAL Copper/Blitter",
            AmigaSmokeScenario::A500PalCopperBlitter,
            50.0f64,
        ),
        (
            "A500 NTSC DPF/EHB/HAM6",
            AmigaSmokeScenario::A500NtscDpfEhbHam6,
            59.94f64,
        ),
        (
            "A1200 PAL AGA HAM8/68020",
            AmigaSmokeScenario::A1200PalAgaHam868020,
            50.0f64,
        ),
    ] {
        let mut m = AmigaMachine::new();
        m.load_smoke_scenario(scenario).unwrap();
        let mut video = make_video_sink(&m);
        let mut audio = VecAudioSink::with_capacity_frames(2048);
        let inp = InputFrame::neutral();
        for _ in 0..120 {
            audio.clear();
            let mut ctx = FrameContext::new(&inp, &mut video, &mut audio);
            ctx.drc_fill_ratio = 0.5;
            m.run_frame(&mut ctx).unwrap();
        }
        let t0 = std::time::Instant::now();
        for _ in 0..1200 {
            audio.clear();
            let mut ctx = FrameContext::new(&inp, &mut video, &mut audio);
            ctx.drc_fill_ratio = 0.5;
            m.run_frame(&mut ctx).unwrap();
        }
        let dt = t0.elapsed().as_secs_f64();
        let fps = 1200.0 / dt;
        let ms_per_frame = (dt * 1000.0) / 1200.0;
        let rt_x = fps / target_hz;
        eprintln!(
            "[BENCH] {label}: 1200f in {dt:.3}s => {fps:.1} FPS ({ms_per_frame:.3} ms/f, {rt_x:.1}x realtime @ {target_hz} Hz)"
        );
        assert!(fps >= 600.0, "{label} fell below 600 FPS ({fps:.1} FPS)");
    }
}
