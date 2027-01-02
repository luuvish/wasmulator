// SPDX-License-Identifier: MIT
//! Comprehensive clean-room integration & hardware verification suite for `wasmulator-coleco`
//! (`SystemId::Coleco = 27`):
//! - All 5 required `tests/suites/coleco.toml` clean-room smoke scenarios
//! - `tests/movies/coleco-smoke.wmov.jsonl` WMOV v2 replay (all 20 controller bits on P1 & P2 + Roller)
//! - Bit-exact `WMLT` SaveState split-run (2D pixels + 48 kHz Sinc DRC audio)
//! - 1-frame Dirty-Page XOR+LZ4 Rewind round-trip determinism
//! - TMS9918A all 4 modes (Graphics I, Graphics II, Multicolor, Text), 32 sprites, 5th-sprite,
//!   collision latch, no-sprite-limit toggle, mid-line catch-up, and `288×216` overscan border
//! - TI SN76489AN + Super Game Module (32 KiB RAM `$53`/`$7F` + AY-3-8910 `$50..$52`)
//! - 1 MiB MegaCart (`$FFC0..=$FFFF`), I²C `24C08`/`24C256` EEPROM, Cartridge SRAM & SAVE flush
//! - Clean-Room HLE OS7 BIOS vs optional BYO `"coleco-bios"` override & `clear_firmware`
//! - `ColecoCheatDecoder` RAM / SGM / CoW ROM cheats, `DebugInspector`, breakpoints & `WasmulatorColeco`.

#[cfg(feature = "wasm")]
use wasmulator_core_api::pointer_flags;
use wasmulator_core_api::{
    BreakpointKind, CheatCodeDecoder, CheatEntry, CheatTable, DebugInspector, FrameContext,
    InputFrame, Machine, MemoryBlockStorage, NullAudioSink, OwnedFramebuffer, ResetKind, SystemId,
    VecAudioSink,
};
use wasmulator_cpu_z80::BusZ80;
use wasmulator_runtime::{
    import_jsonl, load_machine_state, save_machine_state, xxhash64, ColecoCheatDecoder,
    RewindBuffer, RewindConfig, SchemaPolicy, WmovPlayer,
};

#[cfg(feature = "wasm")]
use wasmulator_coleco::{COLECO_ACTIVE_HEIGHT, COLECO_ACTIVE_WIDTH};
use wasmulator_coleco::{
    build_hle_os7_rom, build_smoke_rom, coleco_buttons, decode_keypad_nibble, firmware_ids,
    inspect_coleco_header, media_slots, smoke_addrs, ColecoBiosMode, ColecoBus, ColecoCartridge,
    ColecoConfig, ColecoControllerMode, ColecoEepromKind, ColecoHeaderKind, ColecoI2cEeprom,
    ColecoMachine, ColecoMapperKind, ColecoRegion, ColecoSmokeScenario, Tms9918a, TmsMode,
    COLECO_BANK_BYTES, COLECO_BIOS_BYTES, COLECO_CART_SRAM_BYTES, COLECO_NTSC_CYCLES_PER_FRAME,
    COLECO_OVERSCAN_HEIGHT, COLECO_OVERSCAN_WIDTH, COLECO_PAL_CYCLES_PER_FRAME,
    COLECO_SCHEMA_VERSION, COLECO_STANDARD_ROM_BYTES, EEPROM_24C08_BYTES, EEPROM_24C256_BYTES,
    TMS9918A_PALETTE,
};

fn run_frames_collect(
    m: &mut ColecoMachine,
    frames: usize,
    input: &InputFrame,
) -> (OwnedFramebuffer, VecAudioSink) {
    let mut fb = OwnedFramebuffer::new_single(COLECO_OVERSCAN_WIDTH, COLECO_OVERSCAN_HEIGHT);
    let mut audio = VecAudioSink::with_capacity_frames(frames * 1024);
    for _ in 0..frames {
        let mut ctx = FrameContext::new(input, &mut fb, &mut audio);
        ctx.drc_fill_ratio = 0.5;
        let stats = m.run_frame(&mut ctx).expect("run_frame");
        assert!(stats.cycles_executed > 0);
        assert!(stats.audio_frames_produced > 0);
    }
    (fb, audio)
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

fn audio_rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = samples.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
    (sum_sq / (samples.len() as f64)).sqrt() as f32
}

fn load_smoke_movie_inputs() -> Vec<InputFrame> {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../../tests/movies/coleco-smoke.wmov.jsonl"
    );
    let text = std::fs::read_to_string(path).expect("read coleco-smoke.wmov.jsonl");
    let movie = import_jsonl(&text).expect("parse coleco-smoke.wmov.jsonl");
    assert_eq!(movie.header.system_id, SystemId::Coleco);
    assert_eq!(movie.header.total_frames, 120);
    let mut player = WmovPlayer::new(movie);
    let mut out = Vec::with_capacity(120);
    for _ in 0..120 {
        out.push(player.next_frame().unwrap_or_default());
    }
    out
}

#[test]
fn descriptor_and_config_metadata_locked() {
    let mut m = ColecoMachine::new();
    let desc = m.descriptor();
    assert_eq!(desc.id, SystemId::Coleco);
    assert_eq!(desc.id as u16, 27);
    assert_eq!(desc.id.as_str(), "coleco");
    assert_eq!(desc.displays[0].max_width, COLECO_OVERSCAN_WIDTH);
    assert_eq!(desc.displays[0].max_height, COLECO_OVERSCAN_HEIGHT);
    assert!((desc.native_fps() - 59.9227).abs() < 0.001);
    assert_eq!(desc.default_rewind_stride, 1);
    assert_eq!(desc.firmware_slots[0].id, firmware_ids::COLECO_BIOS);
    assert_eq!(
        desc.firmware_slots[0].expected_size,
        Some(COLECO_BIOS_BYTES as u32)
    );
    assert!(desc.firmware_slots[0].hle_available);

    assert!(m.set_region(ColecoRegion::Pal));
    assert!((m.descriptor().native_fps() - 49.7015).abs() < 0.001);
    assert!(m.set_sgm(true));
    assert!(m.descriptor().display_name.contains("SGM"));
    assert!(m.config_json().contains("\"region\":\"pal\""));
    assert!(m.config_json().contains("\"sgm\":true"));
}

#[test]
fn tms9918a_all_four_modes_sprites_5th_collision_and_midline_catchup() {
    let mut vdp = Tms9918a::new(ColecoRegion::Ntsc, true);
    vdp.write_register_direct(0, 0x00);
    vdp.write_register_direct(1, 0xC0);
    vdp.write_register_direct(2, 0x06);
    vdp.write_register_direct(3, 0x80);
    vdp.write_register_direct(4, 0x00);
    vdp.write_register_direct(5, 0x36);
    vdp.write_register_direct(6, 0x07);
    vdp.write_register_direct(7, 0x04);
    assert_eq!(vdp.mode(), TmsMode::Graphics1);

    for r in 0..8u16 {
        vdp.write_vram_byte(8 + r, 0xFF);
    }
    vdp.write_vram_byte(0x2000, 0xF0); // fg=white(15), bg=transparent(0 -> backdrop R7)
    vdp.write_vram_byte(0x1800, 1);

    // 5 sprites on scanline 10 (y_raw = 9), with sprites 0 and 1 overlapping (collision!)
    for r in 0..8u16 {
        vdp.write_vram_byte(0x3800 + r, 0xFF);
    }
    let sats: [(u8, u8, u8, u8); 5] = [
        (9, 16, 0, 8),
        (9, 20, 0, 7),
        (9, 48, 0, 11),
        (9, 80, 0, 3),
        (9, 112, 0, 5),
    ];
    for (i, &(y, x, p, c)) in sats.iter().enumerate() {
        let base = 0x1B00 + (i as u16) * 4;
        vdp.write_vram_byte(base, y);
        vdp.write_vram_byte(base + 1, x);
        vdp.write_vram_byte(base + 2, p);
        vdp.write_vram_byte(base + 3, c);
    }
    vdp.write_vram_byte(0x1B00 + 20, 0xD0);

    // Mid-line catch-up test on scanline 0: render left half with backdrop 4, switch R7 to 6 mid-line!
    vdp.scanline = 0;
    vdp.line_cycle = 110; // Mid-line (~120 px)
    vdp.write_register_direct(7, 0x06);
    vdp.end_scanline();
    assert_eq!(vdp.fb_active[20], 4);
    assert_eq!(vdp.fb_active[240], 6);

    // Advance through scanline 10 to test 5th sprite + collision + sprite limit
    for _ in 1..=10 {
        vdp.end_scanline();
    }
    let st = vdp.peek_status();
    assert_ne!(st & 0x40, 0, "5th-sprite flag must be set");
    assert_eq!(st & 0x1F, 4, "5th-sprite index must latch sprite #4");
    assert_ne!(st & 0x20, 0, "collision flag must be set");
    assert_eq!(vdp.fb_active[10 * 256 + 114], 6);

    // Disable sprite_limit -> 5th sprite renders visually while hardware 5S/C flags STILL latch!
    vdp.read_status();
    vdp.sprite_limit = false;
    vdp.scanline = 10;
    vdp.end_scanline();
    assert_eq!(vdp.fb_active[10 * 256 + 114], 5);
    assert_ne!(vdp.peek_status() & 0x40, 0);

    // Graphics II
    vdp.line_cycle = 0;
    vdp.rendered_x = 0;
    vdp.write_register_direct(0, 0x02);
    vdp.write_register_direct(1, 0xC0);
    vdp.write_register_direct(3, 0xFF);
    vdp.write_register_direct(4, 0x03);
    assert_eq!(vdp.mode(), TmsMode::Graphics2);
    vdp.write_vram_byte(0x2008, 0xA2);
    vdp.scanline = 0;
    vdp.end_scanline();
    assert_eq!(vdp.fb_active[0], 10);

    // Multicolor (64×48)
    vdp.write_register_direct(0, 0x00);
    vdp.write_register_direct(1, 0xC8);
    vdp.write_register_direct(4, 0x00);
    assert_eq!(vdp.mode(), TmsMode::Multicolor);
    vdp.write_vram_byte(0x0008, 0x39);
    vdp.scanline = 0;
    vdp.end_scanline();
    assert_eq!(vdp.fb_active[0], 3);
    assert_eq!(vdp.fb_active[4], 9);

    // Text mode (40×24)
    vdp.write_vram_byte(0x0008, 0xFF);
    vdp.write_register_direct(0, 0x00);
    vdp.write_register_direct(1, 0xD0);
    vdp.write_register_direct(7, 0xF4);
    assert_eq!(vdp.mode(), TmsMode::Text);
    vdp.scanline = 0;
    vdp.end_scanline();
    assert_eq!(vdp.fb_active[0], 4, "8px left text border uses backdrop");
    assert_eq!(vdp.fb_active[8], 15, "first text cell renders fg pixel");

    // 288×216 overscan border RGBA presentation
    let mut rgba_over = vec![
        0u8;
        usize::from(COLECO_OVERSCAN_WIDTH) * usize::from(COLECO_OVERSCAN_HEIGHT) * 4
    ];
    vdp.border_colors.fill(4);
    vdp.copy_rgba_to(true, &mut rgba_over, usize::from(COLECO_OVERSCAN_WIDTH) * 4);
    assert_eq!(&rgba_over[0..4], &TMS9918A_PALETTE[4]);
}

#[test]
fn all_five_required_smoke_scenarios_pass_end_to_end() {
    let movie_frames = load_smoke_movie_inputs();

    // 1. coleco-smoke-ntsc-tms9918a-modes-120f
    {
        let cfg = ColecoConfig {
            region: ColecoRegion::Ntsc,
            sgm: false,
            sprite_limit: true,
            overscan_border: false,
            bios_mode: ColecoBiosMode::Hle,
            controller: ColecoControllerMode::Standard,
        };
        assert_eq!(
            ColecoSmokeScenario::from_case_name("coleco-smoke-ntsc-tms9918a-modes-120f"),
            Some(ColecoSmokeScenario::NtscTms9918aModes)
        );
        let mut m = ColecoMachine::with_config(cfg);
        let mut fb = OwnedFramebuffer::new_single(COLECO_OVERSCAN_WIDTH, COLECO_OVERSCAN_HEIGHT);
        let mut audio = VecAudioSink::with_capacity_frames(120 * 1024);
        let mut seen_modes = [false; 4];
        for frame_in in &movie_frames {
            let mut ctx = FrameContext::new(frame_in, &mut fb, &mut audio);
            ctx.drc_fill_ratio = 0.5;
            let st = m.run_frame(&mut ctx).unwrap();
            assert!(st.cycles_executed >= u64::from(COLECO_NTSC_CYCLES_PER_FRAME - 32));
            let mode_idx = usize::from(m.bus().ram[usize::from(smoke_addrs::VIDEO_MODE_CUR)]);
            if mode_idx < 4 {
                seen_modes[mode_idx] = true;
            }
        }
        assert_eq!(
            seen_modes,
            [true, true, true, true],
            "all 4 TMS9918A modes exercised"
        );
        assert!(m.bus().ram[usize::from(smoke_addrs::NMI_COUNT)] >= 100);
        let status_or = m.bus().ram[usize::from(smoke_addrs::VDP_STATUS_OR)];
        assert_ne!(status_or & 0x80, 0, "VBlank flag observed");
        assert_ne!(status_or & 0x40, 0, "5th-sprite flag observed");
        assert_ne!(status_or & 0x20, 0, "sprite collision flag observed");
        assert_eq!(m.bus().ram[usize::from(smoke_addrs::REGION_FPS)], 60);
        assert!(audio_rms(audio.samples()) > 0.01, "SN76489 audio active");
    }

    // 2. coleco-smoke-pal-sn76489-overscan-120f
    {
        let cfg = ColecoConfig {
            region: ColecoRegion::Pal,
            sgm: false,
            sprite_limit: false,
            overscan_border: true,
            bios_mode: ColecoBiosMode::Hle,
            controller: ColecoControllerMode::Standard,
        };
        let mut m = ColecoMachine::with_config(cfg);
        let mut fb = OwnedFramebuffer::new_single(COLECO_OVERSCAN_WIDTH, COLECO_OVERSCAN_HEIGHT);
        let mut audio = VecAudioSink::with_capacity_frames(120 * 1024);
        for frame_in in &movie_frames {
            let mut ctx = FrameContext::new(frame_in, &mut fb, &mut audio);
            ctx.drc_fill_ratio = 0.5;
            let st = m.run_frame(&mut ctx).unwrap();
            assert!(st.cycles_executed >= u64::from(COLECO_PAL_CYCLES_PER_FRAME - 32));
        }
        assert_eq!(m.bus().ram[usize::from(smoke_addrs::REGION_FPS)], 50);
        assert!(m.bus().ram[usize::from(smoke_addrs::NMI_COUNT)] >= 100);
        let meta = fb.meta(0).expect("display 0 meta");
        assert_eq!(meta.width, COLECO_OVERSCAN_WIDTH);
        assert_eq!(meta.height, COLECO_OVERSCAN_HEIGHT);
        assert!(
            audio_rms(audio.samples()) > 0.02,
            "PAL SN76489 multi-channel audio active"
        );
    }

    // 3. coleco-smoke-sgm-32k-ay8910-120f
    {
        let cfg = ColecoConfig {
            region: ColecoRegion::Ntsc,
            sgm: true,
            sprite_limit: true,
            overscan_border: false,
            bios_mode: ColecoBiosMode::Hle,
            controller: ColecoControllerMode::Standard,
        };
        let mut m = ColecoMachine::with_config(cfg);
        let (_fb, audio) = run_frames_collect(&mut m, 120, &InputFrame::neutral());
        assert_eq!(
            m.bus().ram[usize::from(smoke_addrs::SGM_24K_PASS)],
            0x53,
            "SGM 24 KiB linear RAM test must pass"
        );
        assert_eq!(
            m.bus().ram[usize::from(smoke_addrs::SGM_8K_PASS)],
            0x7F,
            "SGM 8 KiB $0000 BIOS-overlay RAM test must pass"
        );
        assert_eq!(
            m.bus().ram[usize::from(smoke_addrs::SGM_AY_VERIFY)],
            0xA5,
            "SGM AY-3-8910 port $52 readback must match 0xA5"
        );
        assert!(m.bus().sgm_ram_24k_enabled);
        assert!(m.bus().sgm_bios_enabled);
        assert!(
            audio_rms(audio.samples()) > 0.02,
            "Dual SN76489 + AY-3-8910 mixed audio active"
        );
    }

    // 4. coleco-smoke-megacart-eeprom-120f
    {
        let cfg = ColecoConfig {
            region: ColecoRegion::Ntsc,
            sgm: true,
            sprite_limit: true,
            overscan_border: false,
            bios_mode: ColecoBiosMode::Hle,
            controller: ColecoControllerMode::SuperAction,
        };
        let mut m = ColecoMachine::with_config(cfg);
        let mut fb = OwnedFramebuffer::new_single(COLECO_OVERSCAN_WIDTH, COLECO_OVERSCAN_HEIGHT);
        let mut audio = VecAudioSink::with_capacity_frames(120 * 1024);
        for frame_in in &movie_frames {
            let mut ctx = FrameContext::new(frame_in, &mut fb, &mut audio);
            ctx.drc_fill_ratio = 0.5;
            let _ = m.run_frame(&mut ctx).unwrap();
        }
        let expected_xor: u8 = (0..7u8).fold(0u8, |acc, b| acc ^ (0x10 + b * 0x11));
        assert_eq!(
            m.bus().ram[usize::from(smoke_addrs::MEGACART_DIGEST)],
            expected_xor,
            "MegaCart $FFC0..=$FFC6 bankswitching digest must match"
        );
        assert_eq!(
            m.bus().ram[usize::from(smoke_addrs::EEPROM_VERIFY)],
            0xC7,
            "I2C 24C256 EEPROM write & readback must match 0xC7"
        );
        assert_eq!(
            m.bus().ram[usize::from(smoke_addrs::SRAM_VERIFY)],
            0x5A,
            "Cartridge 8 KiB SRAM write & readback must match 0x5A"
        );
        assert!(
        m.media_slot_dirty(media_slots::SAVE),
        "pc={:#06X} digest={:#04X} eep={:#04X} sram={:#04X} eep_active={} eep_dirty={} sram_dirty={}",
        m.cpu().pc,
        m.bus().ram[usize::from(smoke_addrs::MEGACART_DIGEST)],
        m.bus().ram[usize::from(smoke_addrs::EEPROM_VERIFY)],
        m.bus().ram[usize::from(smoke_addrs::SRAM_VERIFY)],
        m.bus().cart.as_ref().unwrap().eeprom_active,
        m.bus().cart.as_ref().unwrap().eeprom.dirty,
        m.bus().cart.as_ref().unwrap().sram_dirty,
    );
        let eep_export = m.export_media_bytes(media_slots::SAVE);
        assert_eq!(eep_export.len(), EEPROM_24C256_BYTES);
        assert_eq!(eep_export[0x0012], 0xC7);
    }

    // 5. coleco-smoke-keypad-roller-hle-os7-180f
    {
        let cfg = ColecoConfig {
            region: ColecoRegion::Ntsc,
            sgm: false,
            sprite_limit: true,
            overscan_border: false,
            bios_mode: ColecoBiosMode::Auto,
            controller: ColecoControllerMode::Roller,
        };
        let mut m = ColecoMachine::with_config(cfg);
        let mut fb = OwnedFramebuffer::new_single(COLECO_OVERSCAN_WIDTH, COLECO_OVERSCAN_HEIGHT);
        let mut audio = VecAudioSink::with_capacity_frames(180 * 1024);
        for i in 0..180 {
            let inp = &movie_frames[i % movie_frames.len()];
            let mut ctx = FrameContext::new(inp, &mut fb, &mut audio);
            ctx.drc_fill_ratio = 0.5;
            let _ = m.run_frame(&mut ctx).unwrap();
        }
        assert_eq!(
            m.bus().ram[usize::from(smoke_addrs::OS7_VRAM_VERIFY)],
            0xAA,
            "HLE OS7 WRITE_VRAM + REFLECT_HORIZONTAL + READ_VRAM must match 0xAA"
        );
        assert!(
            m.bus().ram[usize::from(smoke_addrs::OS7_TIMER_HITS)] >= 8,
            "HLE OS7 repeating timer must fire regularly"
        );
        assert_ne!(
            m.bus().ram[usize::from(smoke_addrs::OS7_RAND_LAST)],
            0,
            "HLE OS7 RAND_GEN must advance"
        );
        assert!(
            m.bus().ram[usize::from(smoke_addrs::SPINNER_IRQS)] > 0,
            "Roller / Spinner must trigger Z80 Mode 1 INTs"
        );
        assert_ne!(
            m.bus().ram[usize::from(smoke_addrs::P1_INPUT_DIGEST)],
            0,
            "P1 keypad/joystick must be decoded"
        );
        assert_ne!(
            m.bus().ram[usize::from(smoke_addrs::P2_INPUT_DIGEST)],
            0,
            "P2 keypad/joystick must be decoded"
        );
        assert!(
            audio_rms(audio.samples()) > 0.01,
            "OS7 sound table player audio active"
        );
    }
}

#[test]
fn savestate_split_run_and_dirty_page_rewind_bit_exact_determinism() {
    let inputs = load_smoke_movie_inputs();

    // 1. Continuous 120-frame run
    let mut full = ColecoMachine::new();
    let mut fb_full = OwnedFramebuffer::new_single(COLECO_OVERSCAN_WIDTH, COLECO_OVERSCAN_HEIGHT);
    let mut audio_full = VecAudioSink::with_capacity_frames(120 * 1024);
    for inp in &inputs {
        let mut ctx = FrameContext::new(inp, &mut fb_full, &mut audio_full);
        ctx.drc_fill_ratio = 0.5;
        full.run_frame(&mut ctx).unwrap();
    }
    let full_fb_hash = fb_hash(&fb_full);
    let full_audio_hash = audio_hash(&audio_full);

    // 2. SaveState split-run: run(60) -> save WMLT -> fresh machine load WMLT -> run(60)
    let mut split_a = ColecoMachine::new();
    let mut fb_split = OwnedFramebuffer::new_single(COLECO_OVERSCAN_WIDTH, COLECO_OVERSCAN_HEIGHT);
    let mut audio_split = VecAudioSink::with_capacity_frames(120 * 1024);
    for inp in &inputs[..60] {
        let mut ctx = FrameContext::new(inp, &mut fb_split, &mut audio_split);
        ctx.drc_fill_ratio = 0.5;
        split_a.run_frame(&mut ctx).unwrap();
    }
    let wmlt = save_machine_state(&split_a, COLECO_SCHEMA_VERSION, true).expect("save WMLT");

    let mut split_b = ColecoMachine::new();
    load_machine_state(
        &mut split_b,
        &wmlt,
        COLECO_SCHEMA_VERSION,
        SchemaPolicy::StrictExact,
        false,
    )
    .expect("load WMLT");
    for inp in &inputs[60..] {
        let mut ctx = FrameContext::new(inp, &mut fb_split, &mut audio_split);
        ctx.drc_fill_ratio = 0.5;
        split_b.run_frame(&mut ctx).unwrap();
    }
    assert_eq!(
        fb_hash(&fb_split),
        full_fb_hash,
        "SaveState split-run framebuffer must be bit-exact"
    );
    assert_eq!(
        audio_hash(&audio_split),
        full_audio_hash,
        "SaveState split-run 48 kHz audio must be bit-exact"
    );

    // 3. Dirty-Page XOR+LZ4 Rewind round-trip: run(120) -> rewind(30) -> replay(30) == bit-exact!
    let mut rw_machine = ColecoMachine::new();
    let mut rewind = RewindBuffer::new(RewindConfig {
        enabled: true,
        stride: 1,
        max_bytes: 16 * 1024 * 1024,
        schema_version: COLECO_SCHEMA_VERSION,
    });
    let mut fb_rw = OwnedFramebuffer::new_single(COLECO_OVERSCAN_WIDTH, COLECO_OVERSCAN_HEIGHT);
    let mut null_audio = NullAudioSink::new();
    for (i, inp) in inputs.iter().enumerate() {
        let mut ctx = FrameContext::new(inp, &mut fb_rw, &mut null_audio);
        ctx.drc_fill_ratio = 0.5;
        let st = rw_machine.run_frame(&mut ctx).unwrap();
        rewind
            .record_machine_frame(&mut rw_machine, st.frame_number, *inp)
            .unwrap();
        assert_eq!(st.frame_number, (i + 1) as u64);
    }
    let landed = rewind
        .rewind_frames(30, &mut rw_machine, &mut fb_rw)
        .unwrap();
    assert_eq!(landed, 90);
    for inp in &inputs[90..] {
        let mut ctx = FrameContext::new(inp, &mut fb_rw, &mut null_audio);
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
fn single_bank_16k_standard_cartridge_savestate_and_rewind_state_hash_determinism() {
    // Regression test for <= 16 KiB (num_16k_banks == 1) Standard cartridges:
    // ColecoCartridge::reset() must clamp upper_bank to 0 (matching load_state()'s modulo clamp)
    // so SaveState split-run and Rewind round-trip produce bit-exact WMLT state bytes & hashes.
    let rom_8k = build_smoke_rom(ColecoSmokeScenario::NtscTms9918aModes);
    assert!(
        rom_8k.len() <= COLECO_BANK_BYTES,
        "smoke ROM must be <= 16 KiB (single 16 KiB bank), got {} bytes",
        rom_8k.len()
    );

    // 1. Direct cartridge banking invariant checks across 8 KiB, 16 KiB, and 32 KiB Standard ROMs.
    let mut cart_8k = ColecoCartridge::from_bytes(&rom_8k).expect("load 8 KiB ROM");
    assert_eq!(cart_8k.mapper, ColecoMapperKind::Standard);
    assert_eq!(cart_8k.num_16k_banks, 1);
    assert_eq!(cart_8k.fixed_bank, 0);
    assert_eq!(
        cart_8k.upper_bank, 0,
        "single-bank Standard ROM must initialize upper_bank to 0"
    );
    let saved_8k = cart_8k.save_state();
    cart_8k.load_state(&saved_8k);
    assert_eq!(
        cart_8k.save_state(),
        saved_8k,
        "single-bank cartridge SaveState must round-trip without mutating upper_bank"
    );

    // Exact 16 KiB (still 1 bank) and alternate mappers on single-bank ROMs also stay clamped.
    let mut rom_16k = rom_8k.clone();
    rom_16k.resize(COLECO_BANK_BYTES, 0xFF);
    let mut cart_16k = ColecoCartridge::from_bytes(&rom_16k).expect("load 16 KiB ROM");
    assert_eq!(cart_16k.num_16k_banks, 1);
    assert_eq!(cart_16k.upper_bank, 0);
    cart_16k.set_mapper(ColecoMapperKind::CartSram);
    assert_eq!(cart_16k.upper_bank, 0);
    cart_16k.set_mapper(ColecoMapperKind::ActivisionEeprom);
    assert_eq!(cart_16k.upper_bank, 0);
    let saved_16k = cart_16k.save_state();
    cart_16k.load_state(&saved_16k);
    assert_eq!(cart_16k.save_state(), saved_16k);

    // 32 KiB Standard ROM (2 x 16 KiB banks) keeps upper_bank = 1 and round-trips identically.
    let mut rom_32k = rom_8k.clone();
    rom_32k.resize(COLECO_STANDARD_ROM_BYTES, 0xFF);
    let mut cart_32k = ColecoCartridge::from_bytes(&rom_32k).expect("load 32 KiB ROM");
    assert_eq!(cart_32k.mapper, ColecoMapperKind::Standard);
    assert_eq!(cart_32k.num_16k_banks, 2);
    assert_eq!(cart_32k.fixed_bank, 0);
    assert_eq!(cart_32k.upper_bank, 1);
    let saved_32k = cart_32k.save_state();
    cart_32k.load_state(&saved_32k);
    assert_eq!(cart_32k.save_state(), saved_32k);

    // 2. Full ColecoMachine SaveState split-run bit-exact WMLT bytes + state hash on <= 16 KiB ROM.
    let inputs = load_smoke_movie_inputs();
    let new_machine_with_8k = || {
        let mut m = ColecoMachine::new();
        m.load_rom_bytes(&rom_8k).expect("mount 8 KiB Standard ROM");
        let cart = m.bus().cart.as_ref().expect("mounted cartridge");
        assert_eq!(cart.mapper, ColecoMapperKind::Standard);
        assert_eq!(cart.num_16k_banks, 1);
        assert_eq!(cart.upper_bank, 0);
        m
    };

    let mut full = new_machine_with_8k();
    let mut fb_full = OwnedFramebuffer::new_single(COLECO_OVERSCAN_WIDTH, COLECO_OVERSCAN_HEIGHT);
    let mut audio_full = VecAudioSink::with_capacity_frames(120 * 1024);
    for inp in &inputs {
        let mut ctx = FrameContext::new(inp, &mut fb_full, &mut audio_full);
        ctx.drc_fill_ratio = 0.5;
        full.run_frame(&mut ctx).expect("full run_frame");
    }
    let full_fb_hash = fb_hash(&fb_full);
    let full_audio_hash = audio_hash(&audio_full);
    let full_wmlt =
        save_machine_state(&full, COLECO_SCHEMA_VERSION, false).expect("save full WMLT");
    let full_state_hash = xxhash64(&full_wmlt, 0);

    let mut split_a = new_machine_with_8k();
    let mut fb_split = OwnedFramebuffer::new_single(COLECO_OVERSCAN_WIDTH, COLECO_OVERSCAN_HEIGHT);
    let mut audio_split = VecAudioSink::with_capacity_frames(120 * 1024);
    for inp in &inputs[..60] {
        let mut ctx = FrameContext::new(inp, &mut fb_split, &mut audio_split);
        ctx.drc_fill_ratio = 0.5;
        split_a.run_frame(&mut ctx).expect("split half 1 run_frame");
    }
    let mid_wmlt =
        save_machine_state(&split_a, COLECO_SCHEMA_VERSION, true).expect("save midpoint WMLT");

    let mut split_b = new_machine_with_8k();
    load_machine_state(
        &mut split_b,
        &mid_wmlt,
        COLECO_SCHEMA_VERSION,
        SchemaPolicy::StrictExact,
        true,
    )
    .expect("load midpoint WMLT");
    for inp in &inputs[60..] {
        let mut ctx = FrameContext::new(inp, &mut fb_split, &mut audio_split);
        ctx.drc_fill_ratio = 0.5;
        split_b.run_frame(&mut ctx).expect("split half 2 run_frame");
    }
    let split_wmlt =
        save_machine_state(&split_b, COLECO_SCHEMA_VERSION, false).expect("save split WMLT");
    let split_state_hash = xxhash64(&split_wmlt, 0);

    assert_eq!(
        fb_hash(&fb_split),
        full_fb_hash,
        "<= 16 KiB SaveState split-run framebuffer must be bit-exact"
    );
    assert_eq!(
        audio_hash(&audio_split),
        full_audio_hash,
        "<= 16 KiB SaveState split-run audio must be bit-exact"
    );
    assert_eq!(
        split_state_hash, full_state_hash,
        "<= 16 KiB SaveState split-run WMLT state hash must be bit-exact"
    );
    assert_eq!(
        split_wmlt, full_wmlt,
        "<= 16 KiB SaveState split-run serialized WMLT bytes must be bit-exact"
    );

    // 3. Rewind round-trip bit-exact WMLT bytes + state hash on <= 16 KiB Standard ROM.
    let mut rw_machine = new_machine_with_8k();
    let mut rewind = RewindBuffer::new(RewindConfig {
        enabled: true,
        stride: 1,
        max_bytes: 16 * 1024 * 1024,
        schema_version: COLECO_SCHEMA_VERSION,
    });
    let mut fb_rw = OwnedFramebuffer::new_single(COLECO_OVERSCAN_WIDTH, COLECO_OVERSCAN_HEIGHT);
    let mut null_audio = NullAudioSink::new();
    let mut audio_ref_tail = VecAudioSink::with_capacity_frames(30 * 1024);

    rewind
        .record_machine_frame(&mut rw_machine, 0, InputFrame::neutral())
        .expect("record frame 0");
    for (i, inp) in inputs.iter().enumerate() {
        let st = if i >= 90 {
            let mut ctx = FrameContext::new(inp, &mut fb_rw, &mut audio_ref_tail);
            ctx.drc_fill_ratio = 0.5;
            rw_machine
                .run_frame(&mut ctx)
                .expect("rw ref tail run_frame")
        } else {
            let mut ctx = FrameContext::new(inp, &mut fb_rw, &mut null_audio);
            ctx.drc_fill_ratio = 0.5;
            rw_machine.run_frame(&mut ctx).expect("rw ref run_frame")
        };
        rewind
            .record_machine_frame(&mut rw_machine, st.frame_number, *inp)
            .expect("record rewind frame");
    }
    let ref_rw_fb_hash = fb_hash(&fb_rw);
    let ref_rw_audio_hash = audio_hash(&audio_ref_tail);
    let ref_rw_wmlt =
        save_machine_state(&rw_machine, COLECO_SCHEMA_VERSION, false).expect("save ref rw WMLT");
    let ref_rw_state_hash = xxhash64(&ref_rw_wmlt, 0);

    let landed = rewind
        .rewind_frames(30, &mut rw_machine, &mut fb_rw)
        .expect("rewind 30 frames");
    assert_eq!(landed, 90);

    let mut audio_replay_tail = VecAudioSink::with_capacity_frames(30 * 1024);
    for inp in &inputs[90..] {
        let mut ctx = FrameContext::new(inp, &mut fb_rw, &mut audio_replay_tail);
        ctx.drc_fill_ratio = 0.5;
        rw_machine.run_frame(&mut ctx).expect("rw replay run_frame");
    }
    let rep_rw_wmlt =
        save_machine_state(&rw_machine, COLECO_SCHEMA_VERSION, false).expect("save replay rw WMLT");
    let rep_rw_state_hash = xxhash64(&rep_rw_wmlt, 0);

    assert_eq!(
        fb_hash(&fb_rw),
        ref_rw_fb_hash,
        "<= 16 KiB Rewind round-trip framebuffer must be bit-exact"
    );
    assert_eq!(
        audio_hash(&audio_replay_tail),
        ref_rw_audio_hash,
        "<= 16 KiB Rewind round-trip audio must be bit-exact"
    );
    assert_eq!(
        rep_rw_state_hash, ref_rw_state_hash,
        "<= 16 KiB Rewind round-trip WMLT state hash must be bit-exact"
    );
    assert_eq!(
        rep_rw_wmlt, ref_rw_wmlt,
        "<= 16 KiB Rewind round-trip serialized WMLT bytes must be bit-exact"
    );
    assert_eq!(
        rep_rw_state_hash, full_state_hash,
        "<= 16 KiB Rewind round-trip WMLT state hash must match continuous run"
    );
}

#[test]
fn i2c_24c08_and_24c256_eeprom_megacart_1mb_and_save_persistence() {
    // 1. 1 MiB (64-bank) MegaCart header detection & all 64 banks switching via $FFC0..=$FFFF
    let mut rom_1mb = vec![0x00u8; 64 * COLECO_BANK_BYTES];
    for bank in 0..64usize {
        rom_1mb[bank * COLECO_BANK_BYTES] = (bank as u8) ^ 0xA5;
    }
    let last_off = 63 * COLECO_BANK_BYTES;
    rom_1mb[last_off] = 0xAA;
    rom_1mb[last_off + 1] = 0x55;
    rom_1mb[last_off + 0x0A] = 0x34;
    rom_1mb[last_off + 0x0B] = 0x82;

    let hdr = inspect_coleco_header(&rom_1mb);
    assert_eq!(hdr.kind, ColecoHeaderKind::StandardAa55);
    assert_eq!(hdr.detected_mapper, ColecoMapperKind::MegaCart);
    assert_eq!(hdr.fixed_bank, 63);
    assert_eq!(hdr.num_16k_banks, 64);
    assert_eq!(hdr.start_game_pc, 0x8234);

    let mut cart = ColecoCartridge::from_bytes(&rom_1mb).unwrap();
    assert_eq!(cart.read(0x8000), 0xAA);
    assert_eq!(cart.read(0x8001), 0x55);
    for bank in 0..63u16 {
        let _ = cart.read(0xFFC0 + bank);
        assert_eq!(cart.upper_bank, bank as u8);
        assert_eq!(cart.read(0xC000), (bank as u8) ^ 0xA5);
    }

    // 2. Direct 24C08 (1 KiB) I2C EEPROM multi-block write & sequential read test
    let mut eep8 = ColecoI2cEeprom::new(ColecoEepromKind::X24c08);
    let send_start = |e: &mut ColecoI2cEeprom| {
        e.set_sda(true);
        e.set_scl(true);
        e.set_sda(false);
        e.set_scl(false);
    };
    let send_stop = |e: &mut ColecoI2cEeprom| {
        e.set_scl(false);
        e.set_sda(false);
        e.set_scl(true);
        e.set_sda(true);
    };
    let write_byte = |e: &mut ColecoI2cEeprom, val: u8| {
        for bit in (0..8).rev() {
            e.set_sda(((val >> bit) & 1) != 0);
            e.set_scl(true);
            e.set_scl(false);
        }
        e.set_sda(true);
        e.set_scl(true);
        assert!(!e.read_sda(), "EEPROM must ACK valid byte");
        e.set_scl(false);
    };
    let read_byte = |e: &mut ColecoI2cEeprom, ack: bool| -> u8 {
        let mut out = 0u8;
        for _ in 0..8 {
            e.set_sda(true);
            e.set_scl(true);
            out = (out << 1) | u8::from(e.read_sda());
            e.set_scl(false);
        }
        e.set_sda(!ack);
        e.set_scl(true);
        e.set_scl(false);
        out
    };

    // Write 0x42, 0x99 to 24C08 block 2 (device 0xA4), offset 0x05 -> physical 0x205, 0x206
    send_start(&mut eep8);
    write_byte(&mut eep8, 0xA4);
    write_byte(&mut eep8, 0x05);
    write_byte(&mut eep8, 0x42);
    write_byte(&mut eep8, 0x99);
    send_stop(&mut eep8);
    assert_eq!(eep8.data.len(), EEPROM_24C08_BYTES);
    assert_eq!(eep8.data[0x205], 0x42);
    assert_eq!(eep8.data[0x206], 0x99);

    // Random sequential read back from 0x205
    send_start(&mut eep8);
    write_byte(&mut eep8, 0xA4);
    write_byte(&mut eep8, 0x05);
    send_start(&mut eep8);
    write_byte(&mut eep8, 0xA5);
    assert_eq!(read_byte(&mut eep8, true), 0x42);
    assert_eq!(read_byte(&mut eep8, false), 0x99);
    send_stop(&mut eep8);

    // 3. Persistent SAVE slot (media_slots::SAVE) flush & reload round-trip
    let mut m = ColecoMachine::with_config(ColecoConfig {
        sgm: true,
        controller: ColecoControllerMode::SuperAction,
        ..ColecoConfig::default()
    });
    let save_backing = MemoryBlockStorage::new_writable(vec![0xFFu8; EEPROM_24C256_BYTES]);
    m.mount_media(media_slots::SAVE, Box::new(save_backing))
        .unwrap();
    let _ = run_frames_collect(&mut m, 10, &InputFrame::neutral());
    assert!(
        m.media_slot_dirty(media_slots::SAVE),
        "pc={:#06X} digest={:#04X} eep={:#04X} sram={:#04X} eep_active={} eep_dirty={} sram_dirty={}",
        m.cpu().pc,
        m.bus().ram[usize::from(smoke_addrs::MEGACART_DIGEST)],
        m.bus().ram[usize::from(smoke_addrs::EEPROM_VERIFY)],
        m.bus().ram[usize::from(smoke_addrs::SRAM_VERIFY)],
        m.bus().cart.as_ref().unwrap().eeprom_active,
        m.bus().cart.as_ref().unwrap().eeprom.dirty,
        m.bus().cart.as_ref().unwrap().sram_dirty,
    );
    m.flush_persistent_storage().unwrap();
    assert!(!m.media_slot_dirty(media_slots::SAVE));

    let exported = m.export_media_bytes(media_slots::SAVE);
    assert_eq!(exported.len(), EEPROM_24C256_BYTES);
    assert_eq!(exported[0x0012], 0xC7);

    // Also verify Cartridge SRAM export/import size (8 KiB)
    let mut sram_cart =
        ColecoCartridge::from_bytes(&build_smoke_rom(ColecoSmokeScenario::NtscTms9918aModes))
            .unwrap();
    sram_cart.set_mapper(ColecoMapperKind::CartSram);
    sram_cart.write(0xE005, 0x77);
    let sram_bytes = sram_cart.export_save_bytes();
    assert_eq!(sram_bytes.len(), COLECO_CART_SRAM_BYTES);
    assert_eq!(sram_bytes[5], 0x77);
}

#[test]
fn byo_bios_mount_override_and_clear_firmware_reverts_to_hle() {
    let mut m = ColecoMachine::new();
    assert!(!m.bus().byo_bios_active());

    // Reject wrong BIOS length
    assert!(m
        .mount_firmware(firmware_ids::COLECO_BIOS, vec![0u8; 1024])
        .is_err());

    // Minimal clean-room custom 8 KiB Z80 BIOS that writes 0xBE to $7000 and halts!
    let mut custom_bios = vec![0x00u8; COLECO_BIOS_BYTES];
    let code: [u8; 12] = [
        0xF3, 0x31, 0xB9, 0x73, 0x3E, 0xBE, 0x32, 0x00, 0x70, 0x76, 0x18, 0xFE,
    ];
    custom_bios[..code.len()].copy_from_slice(&code);

    m.mount_firmware(firmware_ids::COLECO_BIOS, custom_bios)
        .unwrap();
    assert!(m.bus().byo_bios_active());
    let _ = run_frames_collect(&mut m, 2, &InputFrame::neutral());
    assert_eq!(
        m.bus().ram[0x7000], 0xBE,
        "mounted BYO coleco-bios must execute natively with zero HLE trap interference"
    );

    // Switching bios_mode to Hle forces Clean-Room HLE OS7 even while BYO BIOS stays mounted!
    assert!(m.set_bios_mode(ColecoBiosMode::Hle));
    assert!(!m.bus().byo_bios_active());
    let _ = run_frames_collect(&mut m, 5, &InputFrame::neutral());
    assert_ne!(m.bus().ram[0x7000], 0xBE);

    // Back to Auto -> BYO BIOS resumes; clear_firmware reverts cleanly to HLE!
    assert!(m.set_bios_mode(ColecoBiosMode::Auto));
    assert!(m.bus().byo_bios_active());
    m.clear_firmware(firmware_ids::COLECO_BIOS).unwrap();
    assert!(!m.bus().byo_bios_active());
    assert_eq!(build_hle_os7_rom(ColecoRegion::Ntsc)[0x0069], 60);
    assert_eq!(build_hle_os7_rom(ColecoRegion::Pal)[0x0069], 50);
}

#[test]
fn cheats_ram_sgm_and_cow_rom_plus_keypad_encoding() {
    // Verify all 14 keypad + Super Action buttons round-trip through encode -> decode
    let pairs: [(u32, u8); 14] = [
        (coleco_buttons::KEY_0, 0),
        (coleco_buttons::KEY_1, 1),
        (coleco_buttons::KEY_2, 2),
        (coleco_buttons::KEY_3, 3),
        (coleco_buttons::KEY_4, 4),
        (coleco_buttons::KEY_5, 5),
        (coleco_buttons::KEY_6, 6),
        (coleco_buttons::KEY_7, 7),
        (coleco_buttons::KEY_8, 8),
        (coleco_buttons::KEY_9, 9),
        (coleco_buttons::KEY_STAR, 10),
        (coleco_buttons::KEY_HASH, 11),
        (coleco_buttons::FIRE_PURPLE, 12),
        (coleco_buttons::FIRE_BLUE, 13),
    ];
    for (bit, expected) in pairs {
        let (_, kbyte) = ColecoBus::encode_controller_bits(bit, false, false);
        assert_eq!(decode_keypad_nibble(kbyte), expected);
    }

    // Verify ColecoCheatDecoder for Base RAM, SGM RAM, and CoW ROM
    let mut m = ColecoMachine::new();
    let decoder = ColecoCheatDecoder;
    let mut table = CheatTable::new();
    table.add(CheatEntry {
        id: 0,
        name: String::from("FreezeLives"),
        raw_code: String::from("7040:99"),
        enabled: true,
        kind: decoder.decode("7040:99").unwrap(),
    });
    table.add(CheatEntry {
        id: 0,
        name: String::from("RomPatch"),
        raw_code: String::from("ROM:0002:42"),
        enabled: true,
        kind: decoder.decode("ROM:0002:42").unwrap(),
    });
    m.sync_cheats(&table);

    let _ = run_frames_collect(&mut m, 3, &InputFrame::neutral());
    assert_eq!(m.bus().ram[0x7040], 0x99);
    assert_eq!(m.bus().peek_mem(0x8002), 0x42);
}

#[test]
fn debug_inspector_and_breakpoints() {
    let mut m = ColecoMachine::new();
    let _ = run_frames_collect(&mut m, 5, &InputFrame::neutral());

    assert_eq!(m.cpu_count(), 1);
    let regs = m.read_registers(0);
    assert!(regs.iter().any(|r| r.name == "PC"));
    assert!(regs.iter().any(|r| r.name == "SP"));
    assert!(regs.iter().any(|r| r.name == "AF"));

    let dis = m.disassemble(0, 0x8000, 4);
    assert_eq!(dis.len(), 4);
    assert!(dis.iter().all(|d| !d.text.is_empty()));

    let mut buf = [0u8; 4];
    assert_eq!(m.read_memory(0, 0x7000, &mut buf), 4);
    assert_eq!(m.write_memory(0, 0x7020, &[0x12, 0x34]), 2);
    let mut rd = [0u8; 2];
    assert_eq!(m.read_memory(0, 0x7020, &mut rd), 2);
    assert_eq!(rd, [0x12, 0x34]);

    let snap = m.inspect_video_state();
    assert_eq!(snap.palettes_rgba.len(), 16);
    assert_eq!(snap.tile_atlas_width, 128);
    assert_eq!(snap.tile_atlas_height, 128);
    assert_eq!(snap.tile_atlas_rgba.len(), 128 * 128 * 4);
    assert!(!snap.oam_summary.is_empty());
    assert!(snap.extra_registers.iter().any(|r| r.name == "VDP_R1"));
    assert!(snap.extra_registers.iter().any(|r| r.name == "SN_T0"));
    assert!(snap.extra_registers.iter().any(|r| r.name == "AY_T0"));

    // Execution breakpoint check
    let target_pc = u32::from(m.cpu().pc);
    let bp_id = m.set_breakpoint(0, target_pc, BreakpointKind::Execute);
    assert_eq!(m.list_breakpoints().len(), 1);
    let mut fb = OwnedFramebuffer::new_single(COLECO_OVERSCAN_WIDTH, COLECO_OVERSCAN_HEIGHT);
    let mut audio = NullAudioSink::new();
    let inp = InputFrame::neutral();
    let mut ctx = FrameContext::new(&inp, &mut fb, &mut audio);
    let step = m.step_cycles(1000, &mut ctx).unwrap();
    assert_eq!(step.hit_breakpoint, Some(bp_id));
    m.clear_breakpoint(bp_id);
    assert!(m.list_breakpoints().is_empty());
}

#[test]
fn eject_cartridge_boots_clean_room_hle_ready_screen() {
    let mut m = ColecoMachine::new();
    m.eject_media(media_slots::CARTRIDGE).unwrap();
    m.reset(ResetKind::Hard);
    let (fb, _) = run_frames_collect(&mut m, 3, &InputFrame::neutral());
    let pixels = fb.buffer(0).expect("display 0");
    let first_px = &pixels[0..4];
    let has_fg = pixels.chunks_exact(4).any(|px| px != first_px);
    assert!(has_fg, "clean-room HLE ready banner must render visible text");
}

#[cfg(feature = "wasm")]
#[test]
fn wasm_api_bridge_exports_and_pointer_input() {
    use wasmulator_coleco::WasmulatorColeco;

    let mut core = WasmulatorColeco::new();
    assert!(core.descriptor_json().contains("\"ColecoVision"));
    assert_eq!(core.input_buffer_len(), 128);
    assert_eq!(
        core.video_buffer_len(0),
        u32::from(COLECO_OVERSCAN_WIDTH) * u32::from(COLECO_OVERSCAN_HEIGHT) * 4
    );

    core.set_coleco_config("ntsc", true, true, true, "auto", "roller");
    let cfg_json = core.coleco_config_json();
    assert!(cfg_json.contains("\"sgm\":true"));
    assert!(cfg_json.contains("\"overscan_border\":true"));
    assert!(cfg_json.contains("\"controller\":\"roller\""));

    let mut inp = InputFrame::neutral();
    inp.pad_buttons[0] = coleco_buttons::KEY_5 | coleco_buttons::FIRE_L;
    inp.pointer_x = 12;
    inp.pointer_y = -8;
    inp.pointer_buttons = 1;
    inp.pointer_flags = pointer_flags::ACTIVE | pointer_flags::RELATIVE;
    core.bridge_mut()
        .input_buffer_mut()
        .copy_from_slice(&inp.to_bytes());

    let audio_frames = core.run_frame(0.5, true).unwrap();
    assert!(audio_frames > 0);
    assert_eq!(core.video_width(0), COLECO_OVERSCAN_WIDTH);
    assert_eq!(core.video_height(0), COLECO_OVERSCAN_HEIGHT);

    core.set_video_options(false, false);
    let _ = core.run_frame(0.5, true).unwrap();
    assert_eq!(core.video_width(0), COLECO_ACTIVE_WIDTH);
    assert_eq!(core.video_height(0), COLECO_ACTIVE_HEIGHT);
}

#[test]
fn perf_smoke_throughput_check() {
    use std::time::Instant;
    let mut m = ColecoMachine::new();
    let mut fb = OwnedFramebuffer::new_single(COLECO_OVERSCAN_WIDTH, COLECO_OVERSCAN_HEIGHT);
    let mut audio = NullAudioSink::new();
    let inp = InputFrame::neutral();
    // Warm up 10 frames
    for _ in 0..10 {
        let mut ctx = FrameContext::new(&inp, &mut fb, &mut audio);
        m.run_frame(&mut ctx).unwrap();
    }
    let frames = 300usize;
    let start = Instant::now();
    for _ in 0..frames {
        let mut ctx = FrameContext::new(&inp, &mut fb, &mut audio);
        m.run_frame(&mut ctx).unwrap();
    }
    let elapsed = start.elapsed().as_secs_f64();
    let fps = (frames as f64) / elapsed.max(1e-6);
    let realtime_x = fps / 59.9227;
    eprintln!(
        "[sys-coleco perf] {frames} frames in {:.3} ms => {:.1} FPS ({:.1}x realtime)",
        elapsed * 1000.0,
        fps,
        realtime_x
    );
    // In release builds, enforce >= 30x realtime (>= 1800 FPS); in debug builds, just assert completion.
    if !cfg!(debug_assertions) {
        assert!(
            realtime_x >= 30.0,
            "release throughput must be >= 30x realtime (>= 1800 FPS), got {realtime_x:.1}x ({fps:.1} FPS)"
        );
    }
}
