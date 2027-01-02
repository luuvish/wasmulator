// SPDX-License-Identifier: MIT
//! End-to-end integration tests for `wasmulator-c64` (`SystemId::C64 = 25`):
//! - All 5 required `tests/suites/c64.toml` synthetic smoke cases (120 frames each)
//! - `tests/movies/c64-smoke.wmov.jsonl` WMOV v2 replay (8×8 keyboard + RESTORE + 2P joy + 1351 mouse)
//! - Bit-exact `WMLT` SaveState split-run (pixels + 48 kHz audio)
//! - 1-frame Dirty-Page Rewind round-trip determinism
//! - MOS 6581 vs MOS 8580 + `digi_boost` audio divergence
//! - Writable `.d64` (`DISK8`) & writable EasyFlash `.crt` (`EASYFLASH`) persistence
//! - `.t64`, `.tap`, `.prg` (incl. `10 SYS`), Ocean/Magic Desk/Action Replay `.crt` mappers
//! - BYO firmware mount & `clear_firmware` revert
//! - `DebugInspector` & `WasmulatorC64` Hybrid WASM ABI verification

use wasmulator_c64::{
    append_chip_packet, build_synthetic_t64, build_synthetic_tap, firmware_ids, firmware_sizes,
    hw_type, media_slots, smoke_addrs, C64Config, C64Machine, C64Region, C64SmokeScenario,
    DiskImage, SidModel, C64_ACTIVE_HEIGHT, C64_ACTIVE_WIDTH, C64_PAL_BORDERS_HEIGHT,
    C64_PAL_BORDERS_WIDTH, C64_SCHEMA_VERSION, CART_BANK_BYTES, CRT_MAGIC,
};
use wasmulator_core_api::{
    button_bits, pointer_flags, BreakpointKind, FrameContext, InputFrame, Machine,
    MemoryBlockStorage, OwnedFramebuffer, SystemId, VecAudioSink,
};
use wasmulator_runtime::{
    import_jsonl, load_machine_state, save_machine_state, xxhash64, RewindBuffer, RewindConfig,
    SchemaPolicy, WmovPlayer,
};

fn run_frames(
    m: &mut C64Machine,
    frames: usize,
    mut input_fn: impl FnMut(usize) -> InputFrame,
) -> (OwnedFramebuffer, VecAudioSink) {
    let mut fb = OwnedFramebuffer::new_single(384, 272);
    let mut audio = VecAudioSink::with_capacity_frames(frames * 1024);
    for f in 0..frames {
        let inp = input_fn(f);
        let mut ctx = FrameContext::new(&inp, &mut fb, &mut audio);
        ctx.drc_fill_ratio = 0.5;
        m.run_frame(&mut ctx).expect("run_frame");
    }
    (fb, audio)
}

fn audio_rms(audio: &VecAudioSink) -> f32 {
    let samples = audio.samples();
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = samples.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
    (sum_sq / samples.len() as f64).sqrt() as f32
}

fn fb_hash(fb: &OwnedFramebuffer) -> u64 {
    xxhash64(fb.buffer(0).expect("display 0"), 0)
}

fn audio_hash(audio: &VecAudioSink) -> u64 {
    let mut raw = Vec::with_capacity(audio.samples().len() * 4);
    for &s in audio.samples() {
        raw.extend_from_slice(&s.to_bits().to_le_bytes());
    }
    xxhash64(&raw, 0)
}

#[test]
fn smoke_case_1_pal_6581_vic2_sprites_120f() {
    let cfg = C64Config {
        region: C64Region::Pal,
        sid_model: SidModel::Mos6581,
        digi_boost: false,
        show_borders: true,
        joy_swap: false,
        mouse_1351: false,
        true_drive_1541: false,
    };
    let mut m = C64Machine::with_smoke_scenario(cfg, C64SmokeScenario::Pal6581Vic2Sprites);
    assert_eq!(m.descriptor().id, SystemId::C64);
    assert_eq!(
        C64SmokeScenario::from_case_name("c64-smoke-pal-6581-vic2-sprites-120f"),
        Some(C64SmokeScenario::Pal6581Vic2Sprites)
    );

    let (fb, audio) = run_frames(&mut m, 120, |f| {
        let mut inp = InputFrame::neutral();
        if (20..40).contains(&f) {
            inp.set_button(0, button_bits::RIGHT | button_bits::A, true);
            inp.set_matrix_key(1, 2, true); // 'A'
        }
        inp
    });

    let meta = fb.meta(0).unwrap();
    assert_eq!(
        (meta.width, meta.height),
        (C64_PAL_BORDERS_WIDTH, C64_PAL_BORDERS_HEIGHT)
    );
    assert!(m.bus().ram[usize::from(smoke_addrs::FRAME_COUNT)] >= 100);
    assert!(m.bus().ram[usize::from(smoke_addrs::RASTER_IRQS)] >= 100);
    assert_ne!(
        m.bus().ram[usize::from(smoke_addrs::SPR_SPR_COL)],
        0,
        "sprites 0/1 must collide"
    );
    assert!(
        audio_rms(&audio) > 0.005,
        "6581 SID audio must be non-silent"
    );
    assert_ne!(fb_hash(&fb), 0);
}

#[test]
fn smoke_case_2_ntsc_8580_digiboost_120f() {
    let cfg = C64Config {
        region: C64Region::Ntsc,
        sid_model: SidModel::Mos8580,
        digi_boost: true,
        show_borders: false,
        joy_swap: true,
        mouse_1351: false,
        true_drive_1541: false,
    };
    let mut m = C64Machine::with_smoke_scenario(cfg, C64SmokeScenario::Ntsc8580DigiBoost);
    let (fb, audio) = run_frames(&mut m, 120, |f| {
        let mut inp = InputFrame::neutral();
        if f >= 10 {
            inp.set_button(0, button_bits::LEFT | button_bits::A, true);
        }
        inp
    });

    let meta = fb.meta(0).unwrap();
    assert_eq!(
        (meta.width, meta.height),
        (C64_ACTIVE_WIDTH, C64_ACTIVE_HEIGHT)
    );
    assert!(m.bus().ram[usize::from(smoke_addrs::FRAME_COUNT)] >= 100);
    // Swapped joystick: host P0 drives Port 1 (`$DC01`), so bit 2 (LEFT) & bit 4 (FIRE) are 0!
    let joy1 = m.bus().ram[usize::from(smoke_addrs::JOY1_STATE)];
    assert_eq!(
        joy1 & 0x14,
        0x00,
        "swapped P0 must drive CIA1 Port 1 ($DC01)"
    );
    assert!(
        audio_rms(&audio) > 0.005,
        "8580 + digi_boost audio must be non-silent"
    );

    // Verify 6581 vs 8580 + digi_boost produce distinctly different audio waveforms
    let mut cfg_6581 = cfg;
    cfg_6581.sid_model = SidModel::Mos6581;
    cfg_6581.digi_boost = false;
    let mut m6581 = C64Machine::with_smoke_scenario(cfg_6581, C64SmokeScenario::Ntsc8580DigiBoost);
    let (_, audio_6581) = run_frames(&mut m6581, 30, |_| InputFrame::neutral());
    let mut m8580 = C64Machine::with_smoke_scenario(cfg, C64SmokeScenario::Ntsc8580DigiBoost);
    let (_, audio_8580) = run_frames(&mut m8580, 30, |_| InputFrame::neutral());
    assert_ne!(
        audio_hash(&audio_6581),
        audio_hash(&audio_8580),
        "6581 and 8580+digi_boost must yield distinct SID audio hashes"
    );
}

#[test]
fn smoke_case_3_pal_border_open_fli_and_1351_mouse_120f() {
    let cfg = C64Config {
        region: C64Region::Pal,
        sid_model: SidModel::Mos6581,
        digi_boost: false,
        show_borders: true,
        joy_swap: false,
        mouse_1351: true,
        true_drive_1541: false,
    };
    let mut m = C64Machine::with_smoke_scenario(cfg, C64SmokeScenario::PalBorderOpenFli);
    let (fb, audio) = run_frames(&mut m, 120, |f| {
        let mut inp = InputFrame::neutral();
        if (10..40).contains(&f) {
            inp.pointer_x = 3;
            inp.pointer_y = -2;
            inp.pointer_buttons = 0x01;
            inp.pointer_flags = pointer_flags::ACTIVE | pointer_flags::RELATIVE;
        }
        inp
    });

    let meta = fb.meta(0).unwrap();
    assert_eq!(
        (meta.width, meta.height),
        (C64_PAL_BORDERS_WIDTH, C64_PAL_BORDERS_HEIGHT)
    );
    assert!(m.bus().ram[usize::from(smoke_addrs::FRAME_COUNT)] >= 100);
    // 1351 proportional mouse must have moved POTX/POTY inside [0x40..=0xBE]
    let potx = m.bus().ram[usize::from(smoke_addrs::MOUSE_POTX)];
    let poty = m.bus().ram[usize::from(smoke_addrs::MOUSE_POTY)];
    assert!(
        (0x40..=0xBE).contains(&potx),
        "unexpected 1351 POTX={potx:#X}"
    );
    assert!(
        (0x40..=0xBE).contains(&poty),
        "unexpected 1351 POTY={poty:#X}"
    );
    // Opened bottom border (fb row 245 = raster 260) must show ghostbyte/sprite pixels, not solid border!
    let row245 = &m.bus().vic.fb_indices[245 * 384 + 40..245 * 384 + 200];
    let border_col = m.bus().vic.regs[0x20] & 0x0F;
    assert!(
        row245.iter().any(|&c| c != border_col),
        "opened bottom border must render ghostbyte/sprite pixels"
    );
    assert!(audio_rms(&audio) > 0.002);
}

#[test]
fn smoke_case_4_crt_easyflash_prg_and_flash_persistence_120f() {
    let cfg = C64Config {
        region: C64Region::Pal,
        sid_model: SidModel::Mos8580,
        digi_boost: false,
        show_borders: true,
        joy_swap: false,
        mouse_1351: false,
        true_drive_1541: false,
    };
    let mut m = C64Machine::with_smoke_scenario(cfg, C64SmokeScenario::CrtEasyFlashPrg);
    let (_fb, audio) = run_frames(&mut m, 120, |_| InputFrame::neutral());

    assert_eq!(m.bus().ram[usize::from(smoke_addrs::EF_BANK1_SIG)], 0xE1);
    assert_eq!(m.bus().ram[usize::from(smoke_addrs::EF_FLASH_VERIFY)], 0x42);
    assert!(m.media_slot_dirty(media_slots::EASYFLASH));
    assert!(audio_rms(&audio) > 0.005);

    // Export flashed EasyFlash .crt and mount into a brand new C64Machine via slot 4 (EASYFLASH)
    let exported = m.export_media_bytes(media_slots::EASYFLASH);
    assert!(exported.len() > 64 && &exported[0..16] == CRT_MAGIC);
    let mut m2 = C64Machine::with_config(cfg);
    m2.mount_media(
        media_slots::EASYFLASH,
        Box::new(MemoryBlockStorage::new_writable(exported)),
    )
    .unwrap();
    // Bank 2 ROML offset $0010 must already hold persisted byte `0x42`!
    m2.bus_mut().cart.write_io1(0x00, 2);
    assert_eq!(m2.bus().cart.read_roml(0x0010), 0x42);
    m2.flush_persistent_storage().unwrap();
    assert!(!m2.media_slot_dirty(media_slots::EASYFLASH));
}

#[test]
fn smoke_case_5_d64_iec_cia_timers_and_1541_persistence_120f() {
    let cfg = C64Config {
        region: C64Region::Pal,
        sid_model: SidModel::Mos6581,
        digi_boost: false,
        show_borders: true,
        joy_swap: false,
        mouse_1351: false,
        true_drive_1541: true,
    };
    let mut m = C64Machine::with_smoke_scenario(cfg, C64SmokeScenario::D64IecCiaTimers);
    let (_fb, audio) = run_frames(&mut m, 120, |f| {
        let mut inp = InputFrame::neutral();
        if f == 30 {
            // Press RESTORE NMI key
            inp.set_matrix_key(8, 0, true);
            inp.system_flags |= 1;
        }
        inp
    });

    assert_eq!(m.bus().ram[usize::from(smoke_addrs::D64_LOAD_SIG)], 0x64);
    assert_eq!(m.bus().ram[usize::from(smoke_addrs::D64_SAVE_OK)], 0x01);
    assert!(m.bus().ram[usize::from(smoke_addrs::CIA1_TIMER_CNT)] > 10);
    assert!(m.bus().ram[usize::from(smoke_addrs::NMI_COUNT)] > 5);
    assert!(
        m.bus().drive1541.cpu.cycles > 100_000,
        "1541 CPU must run in lockstep"
    );
    assert!(
        m.bus().drive1541.ram[0x0200] > 0,
        "1541 CPU must observe ATN pulse on VIA1"
    );
    assert!(m.media_slot_dirty(media_slots::DISK8));
    assert!(audio_rms(&audio) > 0.002);

    // Export persisted .d64 bytes and verify saved "OUTFILE" exists!
    let d64_out = m.export_media_bytes(media_slots::DISK8);
    let reloaded = DiskImage::load(d64_out, None, false).unwrap();
    let saved_file = reloaded
        .load_file("OUTFILE")
        .expect("OUTFILE persisted in .d64");
    assert!(saved_file.len() >= 18);
    assert_eq!(saved_file[2], 0x64);
}

#[test]
fn wmov_v2_smoke_movie_savestate_split_run_and_rewind_determinism() {
    let movie_path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../../tests/movies/c64-smoke.wmov.jsonl"
    );
    let text = std::fs::read_to_string(movie_path).expect("read c64-smoke.wmov.jsonl");
    let movie = import_jsonl(&text).expect("parse WMOV v2 movie");
    assert_eq!(movie.header.system_id, SystemId::C64);
    assert_eq!(movie.header.total_frames, 120);

    // 1. Continuous 120-frame run
    let mut continuous = C64Machine::new();
    let mut player_full = WmovPlayer::new(movie.clone());
    let (fb_full, audio_full) = run_frames(&mut continuous, 120, |_| {
        player_full.next_frame().unwrap_or_default()
    });
    let full_fb_hash = fb_hash(&fb_full);
    let full_audio_hash = audio_hash(&audio_full);

    // 2. Split-run SaveState (`60f -> WMLT save -> fresh machine load -> 60f`)
    let mut first_half = C64Machine::new();
    let mut player_split = WmovPlayer::new(movie.clone());
    let mut fb_split = OwnedFramebuffer::new_single(384, 272);
    let mut audio_split = VecAudioSink::with_capacity_frames(120 * 1024);
    for _ in 0..60 {
        let inp = player_split.next_frame().unwrap_or_default();
        let mut ctx = FrameContext::new(&inp, &mut fb_split, &mut audio_split);
        ctx.drc_fill_ratio = 0.5;
        first_half.run_frame(&mut ctx).unwrap();
    }
    let wmlt = save_machine_state(&first_half, C64_SCHEMA_VERSION, true).expect("save WMLT");

    let mut second_half = C64Machine::new();
    load_machine_state(
        &mut second_half,
        &wmlt,
        C64_SCHEMA_VERSION,
        SchemaPolicy::StrictExact,
        false,
    )
    .expect("load WMLT");
    for _ in 60..120 {
        let inp = player_split.next_frame().unwrap_or_default();
        let mut ctx = FrameContext::new(&inp, &mut fb_split, &mut audio_split);
        ctx.drc_fill_ratio = 0.5;
        second_half.run_frame(&mut ctx).unwrap();
    }
    assert_eq!(
        fb_hash(&fb_split),
        full_fb_hash,
        "SaveState split-run video must be bit-exact"
    );
    assert_eq!(
        audio_hash(&audio_split),
        full_audio_hash,
        "SaveState split-run 48 kHz audio must be bit-exact"
    );

    // 3. Rewind round-trip (`run 120f`, `rewind 30f`, `replay 30f` == bit-exact!)
    let mut rw_machine = C64Machine::new();
    let mut rewind = RewindBuffer::new(RewindConfig {
        enabled: true,
        stride: 1,
        max_bytes: 16 * 1024 * 1024,
        schema_version: C64_SCHEMA_VERSION,
    });
    let mut inputs = Vec::with_capacity(120);
    let mut player_rw = WmovPlayer::new(movie);
    let mut fb_rw = OwnedFramebuffer::new_single(384, 272);
    let mut audio_rw = VecAudioSink::with_capacity_frames(120 * 1024);
    for _ in 0..120 {
        let inp = player_rw.next_frame().unwrap_or_default();
        inputs.push(inp);
        let mut ctx = FrameContext::new(&inp, &mut fb_rw, &mut audio_rw);
        ctx.drc_fill_ratio = 0.5;
        let stats = rw_machine.run_frame(&mut ctx).unwrap();
        rewind
            .record_machine_frame(&mut rw_machine, stats.frame_number, inp)
            .unwrap();
    }
    let landed = rewind
        .rewind_frames(30, &mut rw_machine, &mut fb_rw)
        .unwrap();
    assert_eq!(landed, 90);
    // Replay frames 90..120
    let mut audio_tail = VecAudioSink::with_capacity_frames(40 * 1024);
    for inp in &inputs[90..120] {
        let mut ctx = FrameContext::new(inp, &mut fb_rw, &mut audio_tail);
        ctx.drc_fill_ratio = 0.5;
        rw_machine.run_frame(&mut ctx).unwrap();
    }
    assert_eq!(
        fb_hash(&fb_rw),
        full_fb_hash,
        "Rewind round-trip framebuffer must be bit-exact"
    );
}

#[test]
fn tape_t64_tap_prg_basic_sys_cart_mappers_and_byo_firmware() {
    // 1. Instant `.prg` with BASIC `10 SYS 2064` stub setting `$0220 = $77`
    let mut prg = vec![
        0x01, 0x08, // $0801
        0x0C, 0x08, // next line
        0x0A, 0x00, // line 10
        0x9E, b' ', b'2', b'0', b'6', b'4', 0x00, 0x00, 0x00,
    ];
    // Pad up to `$0810` (offset 15 bytes after $0801 -> 15 bytes)
    while prg.len() < 2 + 15 {
        prg.push(0x00);
    }
    // `$0810`: LDA #$77; STA $0220; JMP $0810
    prg.extend_from_slice(&[0xA9, 0x77, 0x8D, 0x20, 0x02, 0x4C, 0x10, 0x08]);

    let mut m = C64Machine::new();
    m.mount_media(
        media_slots::PRG,
        Box::new(MemoryBlockStorage::new_read_only(prg.clone())),
    )
    .unwrap();
    run_frames(&mut m, 2, |_| InputFrame::neutral());
    assert_eq!(m.bus().ram[0x0220], 0x77);

    // 2. `.t64` instant tape container wrapping the same PRG
    let t64 = build_synthetic_t64("TESTPRG", &prg);
    let mut mt64 = C64Machine::new();
    mt64.mount_media(
        media_slots::TAPE,
        Box::new(MemoryBlockStorage::new_read_only(t64)),
    )
    .unwrap();
    run_frames(&mut mt64, 2, |_| InputFrame::neutral());
    assert_eq!(mt64.bus().ram[0x0220], 0x77);

    // 3. `.tap` pulse-accurate datasette pulls sense ($01 bit 4) low while playing and triggers
    //    CIA1 FLAG when motor is on (`$01 bit 5 == 0`)
    let tap = build_synthetic_tap(&[0x10, 0x10, 0x10, 0x10]);
    let mut mtap = C64Machine::new();
    mtap.mount_media(
        media_slots::TAPE,
        Box::new(MemoryBlockStorage::new_read_only(tap)),
    )
    .unwrap();
    // Run 1 frame to complete HLE reset, then turn datasette motor ON (`$01 bit 5 = 0`) and step 500 cycles
    assert_eq!(
        mtap.bus().effective_cpu_port() & 0x10,
        0,
        "datasette PLAY sense (bit 4) must be active-low while .tap is playing"
    );
    let mut fb_tap = OwnedFramebuffer::new_single(384, 272);
    let mut au_tap = VecAudioSink::default();
    let inp_tap = InputFrame::neutral();
    let mut ctx_tap = FrameContext::new(&inp_tap, &mut fb_tap, &mut au_tap);
    mtap.step_cycles(100, &mut ctx_tap).unwrap();
    mtap.bus_mut().cpu_port_ddr = 0x3F;
    mtap.bus_mut().cpu_port_data = 0x17; // motor ON (bit 5 = 0)
    mtap.step_cycles(600, &mut ctx_tap).unwrap();
    assert_ne!(
        mtap.bus().cia1.icr_data & wasmulator_c64::icr_bits::FLAG,
        0,
        ".tap pulses must trigger CIA1 FLAG"
    );
    assert!(
        !mtap.bus().tape.playing,
        "4 short pulses must complete cleanly within 600 cycles"
    );

    // 4. Ocean, Magic Desk, Action Replay, and Standard Ultimax `.crt` mappers
    let mut b0 = [0x11u8; CART_BANK_BYTES];
    let b1 = [0x22u8; CART_BANK_BYTES];
    b0[0] = 0x00;
    let make_crt = |hw: u16, exrom: u8, game: u8, banks: &[(u16, u16, &[u8; CART_BANK_BYTES])]| {
        let mut out = Vec::new();
        out.extend_from_slice(CRT_MAGIC);
        out.extend_from_slice(&64u32.to_be_bytes());
        out.extend_from_slice(&0x0100u16.to_be_bytes());
        out.extend_from_slice(&hw.to_be_bytes());
        out.extend_from_slice(&[exrom, game, 0, 0, 0, 0, 0, 0]);
        out.extend_from_slice(&[0u8; 32]);
        for &(bank, load_addr, data) in banks {
            append_chip_packet(&mut out, bank, load_addr, data);
        }
        out
    };

    let ocean_crt = make_crt(hw_type::OCEAN, 0, 1, &[(0, 0x8000, &b0), (1, 0x8000, &b1)]);
    let mut mocean = C64Machine::new();
    mocean
        .mount_media(
            media_slots::CARTRIDGE,
            Box::new(MemoryBlockStorage::new_read_only(ocean_crt)),
        )
        .unwrap();
    assert_eq!(mocean.bus().cart.read_roml(1), 0x11);
    mocean.bus_mut().cart.write_io1(0, 1);
    assert_eq!(mocean.bus().cart.read_roml(1), 0x22);

    // Magic Desk: bank switch + disable via bit 7
    let md_crt = make_crt(
        hw_type::MAGIC_DESK,
        0,
        1,
        &[(0, 0x8000, &b0), (1, 0x8000, &b1)],
    );
    let mut mmd = C64Machine::new();
    mmd.mount_media(
        media_slots::CARTRIDGE,
        Box::new(MemoryBlockStorage::new_read_only(md_crt)),
    )
    .unwrap();
    mmd.bus_mut().cart.write_io1(0, 1);
    assert_eq!(mmd.bus().cart.read_roml(1), 0x22);
    mmd.bus_mut().cart.write_io1(0, 0x80);
    assert!(mmd.bus().cart.exrom && mmd.bus().cart.game);

    // Action Replay: bank switch + 8 KiB Cart RAM enable (bit 5)
    let ar_crt = make_crt(
        hw_type::ACTION_REPLAY,
        0,
        1,
        &[(0, 0x8000, &b0), (1, 0x8000, &b1)],
    );
    let mut mar = C64Machine::new();
    mar.mount_media(
        media_slots::CARTRIDGE,
        Box::new(MemoryBlockStorage::new_read_only(ar_crt)),
    )
    .unwrap();
    mar.bus_mut().cart.write_io1(0, 0x20); // Enable Cart RAM at $8000/$DF00
    mar.bus_mut().cart.write_roml(0x0010, 0x9B);
    assert_eq!(mar.bus().cart.read_roml(0x0010), 0x9B);

    // Standard Ultimax (`EXROM=1, GAME=0`): ROMH mapped at `$E000..=$FFFF`
    let mut ult_romh = [0xEAu8; CART_BANK_BYTES];
    ult_romh[0x1FFC] = 0x00;
    ult_romh[0x1FFD] = 0xE0;
    ult_romh[0x0000] = 0xA9; // LDA #$55
    ult_romh[0x0001] = 0x55;
    ult_romh[0x0002] = 0x8D; // STA $0250
    ult_romh[0x0003] = 0x50;
    ult_romh[0x0004] = 0x02;
    ult_romh[0x0005] = 0x4C; // JMP $E005
    ult_romh[0x0006] = 0x05;
    ult_romh[0x0007] = 0xE0;
    let ult_crt = make_crt(hw_type::STANDARD, 1, 0, &[(0, 0xE000, &ult_romh)]);
    let mut mult = C64Machine::new();
    mult.mount_media(
        media_slots::CARTRIDGE,
        Box::new(MemoryBlockStorage::new_read_only(ult_crt)),
    )
    .unwrap();
    assert!(mult.bus().pla().ultimax);
    run_frames(&mut mult, 1, |_| InputFrame::neutral());
    assert_eq!(mult.bus().ram[0x0250], 0x55);

    // 5. Optional BYO firmware slots (`c64-kernal`, `c64-basic`, `c64-chargen`, `c64-1541`) + clear_firmware
    let mut mf = C64Machine::new();
    let custom_cg = vec![0xA5u8; firmware_sizes::CHARGEN];
    mf.mount_firmware(firmware_ids::CHARGEN, custom_cg).unwrap();
    assert!(mf.bus().has_byo_chargen);
    assert_eq!(mf.bus().chargen_rom[0], 0xA5);
    mf.clear_firmware(firmware_ids::CHARGEN).unwrap();
    assert!(!mf.bus().has_byo_chargen);
    assert_ne!(mf.bus().chargen_rom[0], 0xA5);

    let custom_1541 = vec![0xEAu8; firmware_sizes::DRIVE_1541];
    mf.mount_firmware(firmware_ids::DRIVE_1541, custom_1541)
        .unwrap();
    assert!(mf.bus().drive1541.has_byo_rom);
    mf.clear_firmware(firmware_ids::DRIVE_1541).unwrap();
    assert!(!mf.bus().drive1541.has_byo_rom);
}

#[test]
fn vic2_all_5_modes_and_6510_rdy_badline_stalling() {
    use wasmulator_c64::vic_reg;

    // Assemble a tiny tight loop (`$0810: INC $0230; JMP $0810`) and run 1 frame with DEN=1
    // (25 badlines × ~43 cycles stalled) vs DEN=0 (0 badlines) to prove MOS 6510 RDY stalling!
    let mut prg = vec![0x10, 0x08];
    prg.extend_from_slice(&[
        0x78, // SEI
        0xA9, 0x7F, 0x8D, 0x0D, 0xDC, // disable CIA1 IRQ
        0xAD, 0x0D, 0xDC, // Tight loop at $0819: 16-bit counter at $0230/$0231
        0xEE, 0x30, 0x02, // INC $0230
        0xD0, 0x03, // BNE +3
        0xEE, 0x31, 0x02, // INC $0231
        0x4C, 0x19, 0x08, // JMP $0819
    ]);

    let mut m_den_on = C64Machine::new();
    m_den_on
        .mount_media(
            media_slots::PRG,
            Box::new(MemoryBlockStorage::new_read_only(prg.clone())),
        )
        .unwrap();
    run_frames(&mut m_den_on, 2, |_| InputFrame::neutral());
    let cnt_den_on = u16::from_le_bytes([m_den_on.bus().ram[0x0230], m_den_on.bus().ram[0x0231]]);

    let mut m_den_off = C64Machine::new();
    m_den_off
        .mount_media(
            media_slots::PRG,
            Box::new(MemoryBlockStorage::new_read_only(prg)),
        )
        .unwrap();
    // Run 1 frame to finish boot, clear counter, turn DEN=0 (`$D011 = $0B`)
    run_frames(&mut m_den_off, 1, |_| InputFrame::neutral());
    m_den_off.bus_mut().vic.write(vic_reg::CTRL1, 0x0B); // DEN=0 -> zero badlines!
    m_den_off.bus_mut().ram[0x0230] = 0;
    m_den_off.bus_mut().ram[0x0231] = 0;
    run_frames(&mut m_den_off, 1, |_| InputFrame::neutral());
    let cnt_no_badline =
        u16::from_le_bytes([m_den_off.bus().ram[0x0230], m_den_off.bus().ram[0x0231]]);

    m_den_on.bus_mut().ram[0x0230] = 0;
    m_den_on.bus_mut().ram[0x0231] = 0;
    run_frames(&mut m_den_on, 1, |_| InputFrame::neutral());
    let cnt_with_badline =
        u16::from_le_bytes([m_den_on.bus().ram[0x0230], m_den_on.bus().ram[0x0231]]);

    assert!(cnt_den_on > 0);
    assert!(
        cnt_no_badline > cnt_with_badline + 50,
        "badline RDY stalls must steal CPU cycles (DEN=0 ran {cnt_no_badline} iters vs DEN=1 {cnt_with_badline})"
    );

    // Exercise all 5 VIC-II modes (Standard Text, Multicolor Text, ECM, Hires Bitmap, Multicolor Bitmap)
    let mut m_modes = C64Machine::new();
    for i in 0..1000usize {
        m_modes.bus_mut().ram[0x0400 + i] = ((i & 0xFF) as u8) | 0x41;
        m_modes.bus_mut().color_ram[i] = ((i & 0x07) as u8) | 0x08;
    }
    for i in 0..8000usize {
        m_modes.bus_mut().ram[0x2000 + i] = (i.wrapping_mul(37) & 0xFF) as u8;
    }
    let mode_configs: &[(u8, u8, u8)] = &[
        (0x1B, 0x08, 0x14), // Standard Text
        (0x1B, 0x18, 0x14), // Multicolor Text
        (0x5B, 0x08, 0x14), // ECM
        (0x3B, 0x08, 0x18), // Hires Bitmap 320x200
        (0x3B, 0x18, 0x18), // Multicolor Bitmap 160x200
    ];
    let mut hashes = Vec::new();
    for &(d011, d016, d018) in mode_configs {
        m_modes.bus_mut().vic.write(vic_reg::CTRL1, d011);
        m_modes.bus_mut().vic.write(vic_reg::CTRL2, d016);
        m_modes.bus_mut().vic.write(vic_reg::MEMPTR, d018);
        m_modes.bus_mut().vic.write(vic_reg::B0C, 0x06);
        m_modes.bus_mut().vic.write(vic_reg::B1C, 0x02);
        m_modes.bus_mut().vic.write(vic_reg::B2C, 0x05);
        m_modes.bus_mut().vic.write(vic_reg::B3C, 0x07);
        let (fb, _) = run_frames(&mut m_modes, 1, |_| InputFrame::neutral());
        hashes.push(fb_hash(&fb));
    }
    // All 5 graphics modes must render distinct non-zero framebuffers
    for i in 0..hashes.len() {
        for j in (i + 1)..hashes.len() {
            assert_ne!(
                hashes[i], hashes[j],
                "VIC-II mode {i} and mode {j} must render distinct pixels"
            );
        }
    }
}

#[test]
fn debug_inspector_and_breakpoints_work_for_6510_and_1541() {
    let cfg = C64Config {
        true_drive_1541: true,
        ..C64Config::default()
    };
    let mut m = C64Machine::with_config(cfg);

    let insp = m.inspector().expect("Machine::inspector must be Some");
    assert_eq!(insp.cpu_count(), 2);
    assert_eq!(insp.memory_regions()[0].name, "RAM");
    assert_eq!(insp.memory_regions()[0].size, 65_536);

    let regs0 = insp.read_registers(0);
    assert!(regs0.iter().any(|r| r.name == "PC"));
    assert!(regs0.iter().any(|r| r.name == "PLA"));
    let regs1 = insp.read_registers(1);
    assert!(regs1.iter().any(|r| r.name == "TRACK"));

    let dis0 = insp.disassemble(0, 0xFCE2, 4);
    assert_eq!(dis0.len(), 4);
    let dis1 = insp.disassemble(1, 0xE000, 4);
    assert_eq!(dis1.len(), 4);

    assert_eq!(insp.write_memory(0, 0xC123, &[0xDE, 0xAD]), 2);
    let mut buf = [0u8; 2];
    assert_eq!(insp.read_memory(0, 0xC123, &mut buf), 2);
    assert_eq!(buf, [0xDE, 0xAD]);

    let snap = insp.inspect_video_state();
    assert_eq!(snap.palettes_rgba.len(), 16);
    assert_eq!(snap.oam_summary.len(), 8);
    assert!(snap.extra_registers.iter().any(|r| r.name == "VIC_D011"));
    assert!(snap.extra_registers.iter().any(|r| r.name == "SID_OSC3"));

    let pc = m.cpu().pc;
    let bp = m
        .inspector()
        .unwrap()
        .set_breakpoint(0, u32::from(pc), BreakpointKind::Execute);
    let mut fb = OwnedFramebuffer::new_single(384, 272);
    let mut audio = VecAudioSink::default();
    let inp = InputFrame::neutral();
    let mut ctx = FrameContext::new(&inp, &mut fb, &mut audio);
    let stats = m.step_cycles(100, &mut ctx).unwrap();
    assert_eq!(stats.hit_breakpoint, Some(bp));
    m.inspector().unwrap().clear_breakpoint(bp);
}

#[cfg(feature = "wasm")]
#[test]
fn wasm_abi_bridge_and_wasmulator_c64_locked_contract() {
    use wasmulator_c64::{
        build_synthetic_d64, build_synthetic_easyflash_crt, WasmulatorC64, C64_NTSC_BORDERS_HEIGHT,
        C64_NTSC_BORDERS_WIDTH,
    };

    let mut core = WasmulatorC64::new();
    let desc = core.descriptor_json();
    assert!(desc.contains("Commodore 64"));
    let regions = core.debug_memory_regions_json();
    assert!(
        regions.contains("\"RAM\""),
        "debug_memory_regions_json must expose RAM region"
    );
    assert!(regions.contains("\"COLOR_RAM\""));
    assert!(regions.contains("\"DRIVE1541_RAM\""));

    // Run 3 frames & verify video dimensions (384x272 PAL w/ borders)
    core.run_frame(0.5, true).unwrap();
    assert_eq!(
        (core.video_width(0), core.video_height(0)),
        (C64_PAL_BORDERS_WIDTH, C64_PAL_BORDERS_HEIGHT)
    );
    assert!(core.rewind_memory_bytes() > 0);

    // Locked C64CheatDecoder formats (POKE, 6-hex Action Replay, RAM:)
    let c1 = core.add_cheat("Poke", "POKE 49152,234").unwrap();
    let c2 = core.add_cheat("AR", "C00142").unwrap();
    let c3 = core.add_cheat("Raw", "RAM:C002:99").unwrap();
    core.run_frame(0.5, true).unwrap();
    let ram = core.debug_read_memory(0, 0xC000, 3);
    assert_eq!(ram, vec![234, 0x42, 0x99]);
    assert!(core.remove_cheat(c1));
    assert!(core.remove_cheat(c2));
    assert!(core.remove_cheat(c3));

    // Config methods & rewind-clearing invariants
    core.set_c64_video_options(false);
    core.run_frame(0.5, true).unwrap();
    assert_eq!(
        (core.video_width(0), core.video_height(0)),
        (C64_ACTIVE_WIDTH, C64_ACTIVE_HEIGHT)
    );

    core.set_video_options(true);
    core.set_c64_region("ntsc");
    // Region change triggers hard reset & MUST clear rewind buffer!
    assert_eq!(core.rewind_memory_bytes(), 0);
    core.run_frame(0.5, true).unwrap();
    assert_eq!(
        (core.video_width(0), core.video_height(0)),
        (C64_NTSC_BORDERS_WIDTH, C64_NTSC_BORDERS_HEIGHT)
    );

    core.set_region("pal");
    core.set_c64_sid("8580", true);
    core.set_c64_joy_swap(true);
    core.set_c64_mouse_1351(true);
    core.set_c64_true_drive_1541(true);
    assert_eq!(core.rewind_memory_bytes(), 0);

    core.set_c64_config("pal", "6581", false, true, false, false, false);
    assert_eq!(core.rewind_memory_bytes(), 0);

    // Mount writable EasyFlash + .d64 & check dirty/export
    let ef = build_synthetic_easyflash_crt();
    core.mount_media(media_slots::EASYFLASH, &ef, true).unwrap();
    for _ in 0..5 {
        core.run_frame(0.5, false).unwrap();
    }
    assert!(core.c64_media_slot_dirty(media_slots::EASYFLASH));
    assert!(!core.export_media(media_slots::EASYFLASH).is_empty());

    let d64 = build_synthetic_d64();
    core.mount_media(media_slots::DISK8, &d64, true).unwrap();
    assert!(!core.c64_media_slot_dirty(media_slots::DISK8));
    assert_eq!(core.export_media(media_slots::DISK8).len(), d64.len());

    // Mount & clear optional BYO firmware -> clears rewind cleanly
    core.mount_firmware(firmware_ids::CHARGEN, &vec![0x55; firmware_sizes::CHARGEN])
        .unwrap();
    core.run_frame(0.5, false).unwrap();
    core.clear_firmware(firmware_ids::CHARGEN).unwrap();
    assert_eq!(core.rewind_memory_bytes(), 0);

    // WH-08: WasmulatorC64 Datasette cassette_* WASM exports match apps/web wasm-loader.ts contract
    assert!(core.cassette_status_json().contains("\"loaded\":false"));
    let tap = build_synthetic_tap(&[0x20; 64]);
    core.mount_media(media_slots::TAPE, &tap, false).unwrap();
    let st0 = core.cassette_status_json();
    assert!(st0.contains("\"loaded\":true"));
    assert!(st0.contains("\"byteLength\":64"));
    assert!(st0.contains("\"blockCount\":1"));
    core.cassette_fast_forward();
    let st_ff = core.cassette_status_json();
    assert!(st_ff.contains("\"byteOffset\":64"));
    core.cassette_seek(16);
    let st_seek = core.cassette_status_json();
    assert!(st_seek.contains("\"byteOffset\":16"));
    core.cassette_rewind();
    let st_rw = core.cassette_status_json();
    assert!(st_rw.contains("\"byteOffset\":0"));
}

#[test]
fn c64_04_restore_single_nmi_and_back_to_back_cia2_nmis() {
    // Program at $0810:
    // - Install NMI handler at $0900: PHA; INC $0240; LDA $DD0D; PLA; RTI
    // - Wait in tight loop so we can observe exact NMI counts from RESTORE & back-to-back CIA2 TA
    let mut prg = vec![0x10, 0x08];
    prg.extend_from_slice(&[
        0x78, // SEI
        0xA9, 0x7F, 0x8D, 0x0D, 0xDC, 0xAD, 0x0D, 0xDC, // disable CIA1 IRQs
        0xA9, 0x7F, 0x8D, 0x0D, 0xDD, 0xAD, 0x0D, 0xDD, // disable CIA2 NMIs
        0xA9, 0x00, 0x8D, 0x40, 0x02, // $0240 = 0 (NMI counter)
        0xA9, 0x00, 0x8D, 0x18, 0x03, // $0318 = $00
        0xA9, 0x09, 0x8D, 0x19, 0x03, // $0319 = $09 (NMINV -> $0900)
        0x4C, 0x30, 0x08, // $0830: JMP $0830 (idle loop)
    ]);
    // Pad to $0900 (offset 0xF0 from $0810 -> total 2 + 0xF0 = 242 bytes)
    while prg.len() < 2 + 0xF0 {
        prg.push(0xEA);
    }
    // $0900: PHA; INC $0240; LDA $DD0D; PLA; RTI
    prg.extend_from_slice(&[0x48, 0xEE, 0x40, 0x02, 0xAD, 0x0D, 0xDD, 0x68, 0x40]);

    let mut m = C64Machine::new();
    m.mount_media(
        media_slots::PRG,
        Box::new(MemoryBlockStorage::new_read_only(prg)),
    )
    .unwrap();
    // Frame 0: boot & reach idle loop
    run_frames(&mut m, 1, |_| InputFrame::neutral());
    assert_eq!(m.bus().ram[0x0240], 0);

    // Hold RESTORE for 3 consecutive frames: MUST fire EXACTLY ONE NMI (no phantom 2nd NMI!)
    run_frames(&mut m, 3, |_| {
        let mut inp = InputFrame::neutral();
        inp.set_matrix_key(8, 0, true);
        inp.system_flags |= 1;
        inp
    });
    assert_eq!(
        m.bus().ram[0x0240],
        1,
        "holding RESTORE must fire exactly 1 NMI, never a phantom second NMI"
    );

    // Release RESTORE for 1 frame, then press again -> counter must advance cleanly to 2
    run_frames(&mut m, 1, |_| InputFrame::neutral());
    run_frames(&mut m, 1, |_| {
        let mut inp = InputFrame::neutral();
        inp.set_matrix_key(8, 0, true);
        inp.system_flags |= 1;
        inp
    });
    assert_eq!(m.bus().ram[0x0240], 2);
    run_frames(&mut m, 1, |_| InputFrame::neutral());

    // Now start CIA2 Timer A with tight continuous period = 60 cycles (latch=59) for 1 frame:
    // Every NMI acks $DD0D and must catch EVERY back-to-back CIA2 rising edge!
    m.bus_mut().ram[0x0240] = 0;
    m.bus_mut().cia2.write(wasmulator_c64::cia_reg::TA_LO, 59);
    m.bus_mut().cia2.write(wasmulator_c64::cia_reg::TA_HI, 0);
    m.bus_mut().cia2.write(
        wasmulator_c64::cia_reg::ICR,
        0x80 | wasmulator_c64::icr_bits::TA,
    );
    m.bus_mut().cia2.write(wasmulator_c64::cia_reg::CRA, 0x11);
    let mut fb = OwnedFramebuffer::new_single(384, 272);
    let mut audio = VecAudioSink::default();
    let inp = InputFrame::neutral();
    let mut ctx = FrameContext::new(&inp, &mut fb, &mut audio);
    m.step_cycles(600, &mut ctx).unwrap();
    let count = m.bus().ram[0x0240];
    assert!(
        count >= 8,
        "back-to-back CIA2 NMIs must not drop rising edges (expected >= 8 in 600 cyc, got {count})"
    );
}

#[test]
fn c64_14_rewind_reverts_easyflash_and_d64_writes() {
    // 1. Rewind across `.d64` SAVE reverts the disk image back to pristine state
    let d64 = wasmulator_c64::build_synthetic_d64();
    let mut m = C64Machine::new();
    m.mount_media(
        media_slots::DISK8,
        Box::new(MemoryBlockStorage::new_writable(d64.clone())),
    )
    .unwrap();
    let snap_clean = save_machine_state(&m, C64_SCHEMA_VERSION, true).unwrap();
    m.bus_mut()
        .disk
        .save_file("LATER", &[0x01, 0x08, 0xDE, 0xAD])
        .unwrap();
    assert!(m.bus().disk.load_file("LATER").is_some());
    assert!(m.media_slot_dirty(media_slots::DISK8));

    // Loading pre-write SaveState MUST revert `.d64` back to pristine original bytes!
    load_machine_state(
        &mut m,
        &snap_clean,
        C64_SCHEMA_VERSION,
        SchemaPolicy::StrictExact,
        false,
    )
    .unwrap();
    assert!(
        m.bus().disk.load_file("LATER").is_none(),
        "rewinding across .d64 SAVE must remove post-snapshot file"
    );
    assert_eq!(m.export_media_bytes(media_slots::DISK8), d64);
    assert!(!m.media_slot_dirty(media_slots::DISK8));

    // 2. Rewind across EasyFlash write reverts mutated flash banks back to pristine bytes
    let ef = wasmulator_c64::build_synthetic_easyflash_crt();
    let mut mef = C64Machine::new();
    mef.mount_media(
        media_slots::EASYFLASH,
        Box::new(MemoryBlockStorage::new_writable(ef)),
    )
    .unwrap();
    let snap_ef_clean = save_machine_state(&mef, C64_SCHEMA_VERSION, true).unwrap();
    run_frames(&mut mef, 5, |_| InputFrame::neutral());
    assert!(mef.media_slot_dirty(media_slots::EASYFLASH));
    mef.bus_mut().cart.write_io1(0, 2);
    assert_eq!(mef.bus().cart.read_roml(0x0010), 0x42);

    load_machine_state(
        &mut mef,
        &snap_ef_clean,
        C64_SCHEMA_VERSION,
        SchemaPolicy::StrictExact,
        false,
    )
    .unwrap();
    mef.bus_mut().cart.write_io1(0, 2);
    assert_eq!(
        mef.bus().cart.read_roml(0x0010),
        0xFF,
        "rewinding across EasyFlash program must restore original erased byte 0xFF"
    );
    assert!(!mef.media_slot_dirty(media_slots::EASYFLASH));
}

#[test]
fn c64_17_18_19_tap_reset_byo_prg_t64_load_name_and_hle_brk() {
    // C64-17: Hard reset rewinds mounted `.tap` tape cleanly
    let tap = build_synthetic_tap(&[0x10, 0x10]);
    let mut mtap = C64Machine::new();
    mtap.mount_media(
        media_slots::TAPE,
        Box::new(MemoryBlockStorage::new_read_only(tap)),
    )
    .unwrap();
    mtap.bus_mut().cpu_port_ddr = 0x3F;
    mtap.bus_mut().cpu_port_data = 0x17; // Motor ON
    let mut fb = OwnedFramebuffer::new_single(384, 272);
    let mut au = VecAudioSink::default();
    let inp = InputFrame::neutral();
    let mut ctx = FrameContext::new(&inp, &mut fb, &mut au);
    mtap.step_cycles(400, &mut ctx).unwrap();
    assert!(!mtap.bus().tape.playing);
    mtap.reset(wasmulator_core_api::ResetKind::Hard);
    assert!(
        mtap.bus().tape.playing,
        "hard reset must rewind mounted .tap tape"
    );

    // C64-18a: BYO Kernal boots mounted `.prg` once Kernal/BASIC reaches READY loop ($A474/$A483)
    let mut byo_kernal = vec![0xEAu8; firmware_sizes::KERNAL];
    // $FCE2: SEI; CLD; LDX #$FF; TXS; JMP $A474 (enters HLE BASIC READY -> triggers BYO .prg inject!)
    let boot_code: &[u8] = &[0x78, 0xD8, 0xA2, 0xFF, 0x9A, 0x4C, 0x74, 0xA4];
    byo_kernal[0x1CE2..0x1CE2 + boot_code.len()].copy_from_slice(boot_code);
    byo_kernal[0x1FFC] = 0xE2;
    byo_kernal[0x1FFD] = 0xFC;
    // PRG at $0810: LDA #$B4; STA $0270; JMP $0810
    let prg = vec![0x10, 0x08, 0xA9, 0xB4, 0x8D, 0x70, 0x02, 0x4C, 0x10, 0x08];
    let mut mbyo = C64Machine::new();
    mbyo.mount_firmware(firmware_ids::KERNAL, byo_kernal)
        .unwrap();
    mbyo.mount_media(
        media_slots::PRG,
        Box::new(MemoryBlockStorage::new_read_only(prg)),
    )
    .unwrap();
    run_frames(&mut mbyo, 1, |_| InputFrame::neutral());
    assert_eq!(
        mbyo.bus().ram[0x0270],
        0xB4,
        "mounted .prg must auto-inject & execute when BYO c64-kernal is mounted"
    );

    // C64-18b: HLE `.t64` LOAD matches filename across multi-entry `.t64`
    let mut t64 = vec![0u8; 64 + 2 * 32];
    t64[0..19].copy_from_slice(b"C64 tape image file");
    t64[34] = 2; // max entries
    t64[36] = 2; // used entries
    let off0 = t64.len() as u32;
    t64.extend_from_slice(&[0x11, 0x22]);
    let off1 = t64.len() as u32;
    t64.extend_from_slice(&[0x77, 0x88]);
    // Entry 0: "FIRST" @ $C000..$C002
    t64[64] = 1;
    t64[65] = 0x82;
    t64[66..68].copy_from_slice(&0xC000u16.to_le_bytes());
    t64[68..70].copy_from_slice(&0xC002u16.to_le_bytes());
    t64[72..76].copy_from_slice(&off0.to_le_bytes());
    t64[80..96].fill(0x20);
    t64[80..85].copy_from_slice(b"FIRST");
    // Entry 1: "SECOND" @ $C100..$C102
    t64[96] = 1;
    t64[97] = 0x82;
    t64[98..100].copy_from_slice(&0xC100u16.to_le_bytes());
    t64[100..102].copy_from_slice(&0xC102u16.to_le_bytes());
    t64[104..108].copy_from_slice(&off1.to_le_bytes());
    t64[112..128].fill(0x20);
    t64[112..118].copy_from_slice(b"SECOND");

    let mut mt64 = C64Machine::new();
    mt64.mount_media(
        media_slots::TAPE,
        Box::new(MemoryBlockStorage::new_read_only(t64)),
    )
    .unwrap();
    // Test WH-08 C64Machine cassette transport controls on multi-entry .t64
    assert!(mt64.cassette_status_json().contains("\"blockCount\":2"));
    assert!(mt64.cassette_status_json().contains("\"name\":\"FIRST\""));
    mt64.cassette_fast_forward();
    assert!(mt64.cassette_status_json().contains("\"blockIndex\":1"));
    assert!(mt64.cassette_status_json().contains("\"name\":\"SECOND\""));
    mt64.cassette_rewind();
    assert!(mt64.cassette_status_json().contains("\"blockIndex\":0"));

    // Program calling HLE LOAD "SECOND",1,1 -> must load $77,$88 into $C100 (NOT entry 0!)
    let mut loader = vec![0x10, 0x08];
    loader.extend_from_slice(&[
        0x78, // SEI
        0xA9, 1, 0xA2, 1, 0xA0, 1, 0x20, 0xBA, 0xFF, // SETLFS(1,1,1)
        0xA9, 6, 0xA2, 0x30, 0xA0, 0x08, 0x20, 0xBD, 0xFF, // SETNAM("SECOND" @ $0830)
        0xA9, 0, 0x20, 0xD5, 0xFF, // LOAD
        0x4C, 0x28, 0x08, // JMP $0828
    ]);
    while loader.len() < 2 + 0x20 {
        loader.push(0x00);
    }
    loader.extend_from_slice(b"SECOND");
    let loader_prg = wasmulator_c64::PrgImage::parse(&loader).unwrap();
    let entry = mt64.bus_mut().inject_prg_into_ram(&loader_prg);
    mt64.bus_mut().pending_auto_boot_pc = Some(entry);
    // Step from loader entry directly
    mt64.inspector()
        .unwrap()
        .write_register(0, "PC", u32::from(entry));
    mt64.step_cycles(400, &mut ctx).unwrap();
    assert_eq!(mt64.bus().ram[0xC100], 0x77);
    assert_eq!(mt64.bus().ram[0xC101], 0x88);

    // C64-19: BRK under HLE Kernal must NOT hit NOP sled into $FF48 / overflow stack!
    let brk_prg = vec![
        0x10, 0x08, // load $0810
        0x78, // $0810: SEI
        0xA9, 0x7F, 0x8D, 0x0D, 0xDC, 0xAD, 0x0D, 0xDC, // $0811..$0818: disable CIA1 IRQ
        0x00, 0xEA, // $0819..$081A: BRK + signature byte
        0xA9, 0x99, // $081B..$081C: LDA #$99
        0x8D, 0x60, 0x02, // $081D..$081F: STA $0260
        0x4C, 0x20, 0x08, // $0820..$0822: JMP $0820
    ];
    let mut mbrk = C64Machine::new();
    mbrk.mount_media(
        media_slots::PRG,
        Box::new(MemoryBlockStorage::new_read_only(brk_prg)),
    )
    .unwrap();
    run_frames(&mut mbrk, 1, |_| InputFrame::neutral());
    assert_eq!(
        mbrk.bus().ram[0x0260],
        0x99,
        "BRK under HLE Kernal must return cleanly via $FE66 -> $EA81"
    );
    assert_eq!(
        mbrk.cpu().sp,
        0xFF,
        "BRK handler must restore SP cleanly to 0xFF (no stack leak)"
    );
}

#[test]
fn wh_04_and_c64_23_1541_breakpoints_drive1541_bus_region_and_live_cia_peek() {
    let cfg = C64Config {
        true_drive_1541: true,
        ..C64Config::default()
    };
    let mut m = C64Machine::with_config(cfg);

    // 1. Verify DRIVE1541_BUS is Region ID 9 (regions 0..=8 unchanged!)
    {
        let insp = m.inspector().unwrap();
        let regions = insp.memory_regions();
        assert_eq!(regions.len(), 10);
        assert_eq!(regions[8].id, 8);
        assert_eq!(regions[8].name, "DRIVE1541_RAM");
        assert_eq!(regions[9].id, 9);
        assert_eq!(regions[9].name, "DRIVE1541_BUS");
        assert_eq!(regions[9].base_addr, 0x0000);
        assert_eq!(regions[9].size, 0x1_0000);
        assert!(regions[9].writable);

        // Write & read 1541 RAM via Region 9, verify $8000 is open bus (0xFF) and $FFFC is ROM vector
        assert_eq!(insp.write_memory(9, 0x0123, &[0xAB, 0xCD]), 2);
        let mut buf = [0u8; 2];
        assert_eq!(insp.read_memory(9, 0x0123, &mut buf), 2);
        assert_eq!(buf, [0xAB, 0xCD]);
        assert_eq!(insp.read_memory(9, 0x8000, &mut buf), 2);
        assert_eq!(buf, [0xFF, 0xFF]);
        assert_eq!(insp.read_memory(9, 0xFFFC, &mut buf), 2);
        assert_eq!(buf, [0x00, 0xE0]); // Clean-room 1541 reset vector -> $E000
    }

    // 2. Verify CPU #1 (1541) execute breakpoint at $E028 (1541 polling loop) hits in step_cycles!
    let bp1 = m
        .inspector()
        .unwrap()
        .set_breakpoint(1, 0xE028, BreakpointKind::Execute);
    let mut fb = OwnedFramebuffer::new_single(384, 272);
    let mut audio = VecAudioSink::default();
    let inp = InputFrame::neutral();
    let mut ctx = FrameContext::new(&inp, &mut fb, &mut audio);
    let stats = m.step_cycles(2_000, &mut ctx).unwrap();
    assert_eq!(
        stats.hit_breakpoint,
        Some(bp1),
        "CPU #1 (1541) breakpoint at $E028 must hit during step_cycles"
    );
    assert_eq!(m.bus().drive1541.cpu.pc, 0xE028);
    m.inspector().unwrap().clear_breakpoint(bp1);

    // 3. C64-23 + C64-03: debug.rs::read_memory(5 = CIA1) routes through bus.peek_io and reflects
    //    live Joystick Port 2 pins even when DDRA=$FF!
    let mut joy_inp = InputFrame::neutral();
    joy_inp.set_button(0, button_bits::A, true); // Host P0 Fire -> Joystick Port 2 bit 4 low
    m.bus_mut().apply_input(&joy_inp);
    m.bus_mut().cia1.write(wasmulator_c64::cia_reg::DDRA, 0xFF);
    m.bus_mut().cia1.write(wasmulator_c64::cia_reg::PRA, 0xFF);
    let mut pra = [0u8; 1];
    assert_eq!(m.inspector().unwrap().read_memory(5, 0, &mut pra), 1);
    assert_eq!(
        pra[0] & 0x10,
        0,
        "CIA1 inspector region 5 must show live Joystick Port 2 Fire low via bus.peek_io"
    );
}

#[test]
#[ignore]
fn bench_release_1200f_c64_pal_and_ntsc() {
    use std::time::Instant;

    let run_bench = |label: &str, mut m: C64Machine, realtime_fps: f64| -> (f64, f64) {
        let mut fb = OwnedFramebuffer::new_single(384, 272);
        let mut audio = VecAudioSink::with_capacity_frames(2048);
        let inp = InputFrame::neutral();
        for _ in 0..120 {
            audio.clear();
            let mut ctx = FrameContext::new(&inp, &mut fb, &mut audio);
            m.run_frame(&mut ctx).unwrap();
        }
        let start = Instant::now();
        for _ in 0..1200 {
            audio.clear();
            let mut ctx = FrameContext::new(&inp, &mut fb, &mut audio);
            m.run_frame(&mut ctx).unwrap();
        }
        let secs = start.elapsed().as_secs_f64();
        let fps = 1200.0 / secs;
        let xrt = fps / realtime_fps;
        println!(
            "[bench] {label}: 1200f in {:.3}s => {:.1} FPS ({:.2}x realtime, {:.3} ms/frame)",
            secs,
            fps,
            xrt,
            (secs * 1000.0) / 1200.0
        );
        (fps, xrt)
    };

    // 1. Default C64 PAL 6581 sprites smoke scenario
    let m_pal =
        C64Machine::with_smoke_scenario(C64Config::default(), C64SmokeScenario::Pal6581Vic2Sprites);
    let (pal_fps, pal_xrt) = run_bench("c64-pal-sprites", m_pal, 50.125);

    // 2. Default C64 PAL (matches `wasmulator bench --system c64 --frames 1200 --warmup 120`)
    let m_idle = C64Machine::new();
    let (idle_fps, idle_xrt) = run_bench("c64-pal-default", m_idle, 50.125);

    // 3. NTSC 8580 DigiBoost
    let m_ntsc = C64Machine::with_smoke_scenario(
        C64Config {
            region: C64Region::Ntsc,
            sid_model: SidModel::Mos8580,
            digi_boost: true,
            ..C64Config::default()
        },
        C64SmokeScenario::Ntsc8580DigiBoost,
    );
    let (ntsc_fps, ntsc_xrt) = run_bench("c64-ntsc-8580", m_ntsc, 59.826);

    // 4. PAL + True-Drive 1541 enabled
    let m_1541 = C64Machine::with_smoke_scenario(
        C64Config {
            true_drive_1541: true,
            ..C64Config::default()
        },
        C64SmokeScenario::D64IecCiaTimers,
    );
    let (_d_fps, d_xrt) = run_bench("c64-pal-true1541", m_1541, 50.125);

    assert!(
        pal_xrt >= 20.0 && pal_fps >= 1200.0,
        "PAL sprites bench fell below budget: {pal_fps:.1} FPS ({pal_xrt:.2}x)"
    );
    assert!(
        idle_xrt >= 20.0 && idle_fps >= 1200.0,
        "PAL default bench fell below budget: {idle_fps:.1} FPS ({idle_xrt:.2}x)"
    );
    assert!(
        ntsc_xrt >= 20.0 && ntsc_fps >= 1200.0,
        "NTSC 8580 bench fell below budget: {ntsc_fps:.1} FPS ({ntsc_xrt:.2}x)"
    );
    assert!(
        d_xrt >= 10.0,
        "PAL true-1541 bench unexpectedly slow: {d_xrt:.2}x"
    );
}
