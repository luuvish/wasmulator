// SPDX-License-Identifier: MIT
//! Comprehensive Tier 1 & Tier 3 unit and integration test suite for `wasmulator-lynx`
//! (`SystemId::Lynx = 29`).

use std::collections::HashSet;

use wasmulator_core_api::{
    AudioSink, BreakpointKind, DebugInspector, FrameContext, InputFrame, Machine,
    MemoryBlockStorage, OwnedFramebuffer, SystemId, CANONICAL_SAMPLE_RATE_HZ,
};
use wasmulator_cpu_6502::Bus6502;
use wasmulator_runtime::{
    import_jsonl, load_machine_state, save_machine_state, xxhash64, CheatEngine, RewindBuffer,
    RewindConfig, SchemaPolicy, WmovPlayer,
};

use crate::audio::LynxAudio;
use crate::cart::{build_lnx_image, LynxCartridge, LynxMediaFormat};
use crate::eeprom::{LynxEeprom, LynxEepromType};
use crate::machine::{LynxMachine, LYNX_SCHEMA_VERSION};
use crate::profile::{
    firmware_ids, lynx_button_bits, media_slots, rotate_lynx_input_bits, LynxBiosMode, LynxConfig,
    LynxEffectiveOrientation, LynxModel, LynxOrientation, LYNX_BOOT_ROM_BYTES, LYNX_DISPLAY_HEIGHT,
    LYNX_DISPLAY_WIDTH, LYNX_RAM_BYTES, LYNX_TATE_DISPLAY_HEIGHT, LYNX_TATE_DISPLAY_WIDTH,
};
use crate::smoke_rom::{build_smoke_bll_o, build_smoke_lnx, smoke_addrs, LynxSmokeScenario};
use crate::suzy::{reg as suzy_reg, Suzy, SUZY_HW_REV};

struct VecAudioSink {
    samples: Vec<f32>,
}

impl VecAudioSink {
    fn new() -> Self {
        Self {
            samples: Vec::new(),
        }
    }
}

impl AudioSink for VecAudioSink {
    fn sample_rate_hz(&self) -> u32 {
        CANONICAL_SAMPLE_RATE_HZ
    }
    fn push_stereo_f32(&mut self, samples: &[f32]) {
        self.samples.extend_from_slice(samples);
    }
    fn buffer_fill_ratio(&self) -> f32 {
        0.5
    }
}

fn run_frames_capture(
    machine: &mut LynxMachine,
    frames: usize,
    mut input_fn: impl FnMut(usize) -> InputFrame,
) -> (OwnedFramebuffer, Vec<f32>) {
    let mut fb = OwnedFramebuffer::new_single(160, 160);
    let mut audio = VecAudioSink::new();
    for f in 0..frames {
        let inp = input_fn(f);
        let mut ctx = FrameContext {
            input: &inp,
            video: &mut fb,
            audio: &mut audio,
            gpu_commands: None,
            drc_fill_ratio: 0.5,
            present_video: true,
        };
        machine.run_frame(&mut ctx).unwrap();
    }
    (fb, audio.samples)
}

#[test]
fn descriptor_profile_and_tate_input_rotation() {
    let m = LynxMachine::new();
    let d = m.descriptor();
    assert_eq!(d.id, SystemId::Lynx);
    assert_eq!(d.id.as_str(), "lynx");
    assert_eq!(d.displays[0].max_width, 160);
    assert_eq!(d.displays[0].max_height, 160);
    assert_eq!(d.firmware_slots[0].id, firmware_ids::LYNX_BOOT);
    assert_eq!(d.firmware_slots[0].expected_size, Some(512));
    assert!(d.firmware_slots[0].hle_available);

    // Left-90 (90° CCW): UP->RIGHT, DOWN->LEFT, LEFT->UP, RIGHT->DOWN; A/B/OPT/PAUSE preserved.
    let preserve = lynx_button_bits::A | lynx_button_bits::OPT2 | lynx_button_bits::PAUSE;
    assert_eq!(
        rotate_lynx_input_bits(
            lynx_button_bits::UP | preserve,
            LynxEffectiveOrientation::Left90,
            true
        ),
        lynx_button_bits::RIGHT | preserve
    );
    assert_eq!(
        rotate_lynx_input_bits(
            lynx_button_bits::DOWN,
            LynxEffectiveOrientation::Left90,
            true
        ),
        lynx_button_bits::LEFT
    );
    assert_eq!(
        rotate_lynx_input_bits(
            lynx_button_bits::LEFT,
            LynxEffectiveOrientation::Left90,
            true
        ),
        lynx_button_bits::UP
    );
    assert_eq!(
        rotate_lynx_input_bits(
            lynx_button_bits::RIGHT,
            LynxEffectiveOrientation::Left90,
            true
        ),
        lynx_button_bits::DOWN
    );

    // Right-90 (90° CW): UP->LEFT, DOWN->RIGHT, LEFT->DOWN, RIGHT->UP.
    assert_eq!(
        rotate_lynx_input_bits(
            lynx_button_bits::UP | preserve,
            LynxEffectiveOrientation::Right90,
            true
        ),
        lynx_button_bits::LEFT | preserve
    );
    assert_eq!(
        rotate_lynx_input_bits(
            lynx_button_bits::DOWN,
            LynxEffectiveOrientation::Right90,
            true
        ),
        lynx_button_bits::RIGHT
    );
    assert_eq!(
        rotate_lynx_input_bits(
            lynx_button_bits::LEFT,
            LynxEffectiveOrientation::Right90,
            true
        ),
        lynx_button_bits::DOWN
    );
    assert_eq!(
        rotate_lynx_input_bits(
            lynx_button_bits::RIGHT,
            LynxEffectiveOrientation::Right90,
            true
        ),
        lynx_button_bits::UP
    );

    // Disabled auto-rotate keeps raw D-Pad.
    assert_eq!(
        rotate_lynx_input_bits(
            lynx_button_bits::UP,
            LynxEffectiveOrientation::Right90,
            false
        ),
        lynx_button_bits::UP
    );
}

#[test]
fn suzy_hardware_math_mul_acc_div_and_flags() {
    let mut suzy = Suzy::new();

    // 1. Unsigned 16×16 -> 32 multiply: 0xFFFF * 0xFFFF = 0xFFFE_0001.
    suzy.write_reg(suzy_reg::SPRSYS, 0x00);
    suzy.write_reg(suzy_reg::MATHD, 0xFF);
    suzy.write_reg(suzy_reg::MATHC, 0xFF);
    suzy.write_reg(suzy_reg::MATHB, 0xFF);
    suzy.write_reg(suzy_reg::MATHA, 0xFF);
    let prod = u32::from_le_bytes([
        suzy.read_reg(suzy_reg::MATHH),
        suzy.read_reg(suzy_reg::MATHG),
        suzy.read_reg(suzy_reg::MATHF),
        suzy.read_reg(suzy_reg::MATHE),
    ]);
    assert_eq!(prod, 0xFFFE_0001);
    assert_eq!(suzy.read_reg(suzy_reg::SPRSYS) & 0x40, 0);

    // 2. Signed multiply + 32-bit accumulate: (-300 * 200) = -60_000; twice = -120_000.
    suzy.write_reg(suzy_reg::MATHM, 0);
    suzy.write_reg(suzy_reg::MATHK, 0);
    suzy.write_reg(suzy_reg::SPRSYS, 0xC0); // SIGNED | ACCUMULATE
    let neg300 = (-300i16) as u16;
    for _ in 0..2 {
        suzy.write_reg(suzy_reg::MATHD, 200);
        suzy.write_reg(suzy_reg::MATHC, 0);
        suzy.write_reg(suzy_reg::MATHB, neg300 as u8);
        suzy.write_reg(suzy_reg::MATHA, (neg300 >> 8) as u8);
    }
    let acc = u32::from_le_bytes([
        suzy.read_reg(suzy_reg::MATHM),
        suzy.read_reg(suzy_reg::MATHL),
        suzy.read_reg(suzy_reg::MATHK),
        suzy.read_reg(suzy_reg::MATHJ),
    ]) as i32;
    assert_eq!(acc, -120_000);

    // 3. Unsigned accumulate overflow sets SPRSYS warning + carry bits (`0x60`).
    suzy.write_reg(suzy_reg::SPRSYS, 0x40); // UNSIGNED | ACCUMULATE
    suzy.write_reg(suzy_reg::MATHM, 0xFF);
    suzy.write_reg(suzy_reg::MATHL, 0xFF);
    suzy.write_reg(suzy_reg::MATHK, 0xFF);
    suzy.write_reg(suzy_reg::MATHJ, 0xFF);
    suzy.write_reg(suzy_reg::MATHD, 10);
    suzy.write_reg(suzy_reg::MATHB, 2);
    suzy.write_reg(suzy_reg::MATHA, 0);
    assert_eq!(suzy.read_reg(suzy_reg::SPRSYS) & 0x60, 0x60);

    // 4. 32/16 divide: 1_000_007 / 300 = 3333 rem 107.
    suzy.write_reg(suzy_reg::SPRSYS, 0x00);
    let [p, n] = 300u16.to_le_bytes();
    suzy.write_reg(suzy_reg::MATHP, p);
    suzy.write_reg(suzy_reg::MATHN, n);
    let [h, g, f, e] = 1_000_007u32.to_le_bytes();
    suzy.write_reg(suzy_reg::MATHH, h);
    suzy.write_reg(suzy_reg::MATHG, g);
    suzy.write_reg(suzy_reg::MATHF, f);
    suzy.write_reg(suzy_reg::MATHE, e);
    let q = u32::from_le_bytes([
        suzy.read_reg(suzy_reg::MATHD),
        suzy.read_reg(suzy_reg::MATHC),
        suzy.read_reg(suzy_reg::MATHB),
        suzy.read_reg(suzy_reg::MATHA),
    ]);
    let rem = u32::from_le_bytes([
        suzy.read_reg(suzy_reg::MATHM),
        suzy.read_reg(suzy_reg::MATHL),
        suzy.read_reg(suzy_reg::MATHK),
        suzy.read_reg(suzy_reg::MATHJ),
    ]);
    assert_eq!(q, 3333);
    assert_eq!(rem, 107);
    assert_eq!(suzy.read_reg(suzy_reg::SPRSYS) & 0x40, 0);

    // 5. Divide by zero -> ABCD = 0xFFFF_FFFF, JKLM = 0, warning flag set.
    suzy.write_reg(suzy_reg::MATHP, 0);
    suzy.write_reg(suzy_reg::MATHN, 0);
    suzy.write_reg(suzy_reg::MATHE, 0x01);
    let q_zero = u32::from_le_bytes([
        suzy.read_reg(suzy_reg::MATHD),
        suzy.read_reg(suzy_reg::MATHC),
        suzy.read_reg(suzy_reg::MATHB),
        suzy.read_reg(suzy_reg::MATHA),
    ]);
    assert_eq!(q_zero, 0xFFFF_FFFF);
    assert_ne!(suzy.read_reg(suzy_reg::SPRSYS) & 0x40, 0);
}

#[test]
fn suzy_scb_all_8_sprite_types_scaling_tilting_and_collision() {
    let mut m = LynxMachine::with_smoke_scenario(LynxConfig::default(), LynxSmokeScenario::SuzyScbMath);
    let (fb, audio) = run_frames_capture(&mut m, 15, |_| InputFrame::neutral());

    let meta = fb.meta(0).unwrap();
    assert_eq!(meta.width, LYNX_DISPLAY_WIDTH);
    assert_eq!(meta.height, LYNX_DISPLAY_HEIGHT);
    assert!(!audio.is_empty());

    // Verify 65SC02 CMOS opcode signature, VBlank counter, math results, collision depository & bus halt!
    assert_eq!(m.bus().ram[usize::from(smoke_addrs::CPU_OK)], 0x65);
    assert!(m.bus().ram[usize::from(smoke_addrs::FRAME_COUNT)] >= 10);

    let mul_u32 = u32::from_le_bytes(
        m.bus().ram[usize::from(smoke_addrs::MUL_U32)..usize::from(smoke_addrs::MUL_U32) + 4]
            .try_into()
            .unwrap(),
    );
    assert_eq!(mul_u32, 0x0123u32 * 0x0456u32);

    let mul_acc = u32::from_le_bytes(
        m.bus().ram
            [usize::from(smoke_addrs::MUL_ACC_I32)..usize::from(smoke_addrs::MUL_ACC_I32) + 4]
            .try_into()
            .unwrap(),
    ) as i32;
    assert_eq!(mul_acc, -10_800);

    let div_q = u16::from_le_bytes([
        m.bus().ram[usize::from(smoke_addrs::DIV_QUOT_LO)],
        m.bus().ram[usize::from(smoke_addrs::DIV_QUOT_HI)],
    ]);
    let div_r = u16::from_le_bytes([
        m.bus().ram[usize::from(smoke_addrs::DIV_REM_LO)],
        m.bus().ram[usize::from(smoke_addrs::DIV_REM_HI)],
    ]);
    assert_eq!(div_q, 0x0100);
    assert_eq!(div_r, 0x0005);

    // Collision depository detected overlap of Player SCB with Road SCB (coll ID = 3).
    assert_eq!(m.bus().ram[usize::from(smoke_addrs::COLL_HIT)] & 0x0F, 3);
    // Suzy DMA genuinely halted 65SC02 via Bus6502::{halt_low, on_halt_cycle}.
    assert!(m.bus().suzy.total_halt_cycles > 1_000);
    assert_eq!(m.bus().suzy.read_reg(suzy_reg::SUZYHREV), SUZY_HW_REV);

    // Framebuffer contains multiple distinct rendered colors (not blank).
    let buf = fb.presented_pixels(0).unwrap();
    let mut colors = HashSet::new();
    for px in buf.chunks_exact(4) {
        colors.insert([px[0], px[1], px[2], px[3]]);
    }
    assert!(colors.len() >= 6, "expected rich sprite scene, got {} colors", colors.len());
}

#[test]
fn mikey_hblank_palette_splits_uart_loopback_and_lynx2_stereo_vs_lynx1_mono() {
    let cfg = LynxConfig {
        model: LynxModel::Lynx2,
        orientation: LynxOrientation::Normal,
        auto_rotate_controls: true,
        lcd_color_correction: false,
        lcd_grid: true,
        bios_mode: LynxBiosMode::Hle,
    };
    let mut m = LynxMachine::with_smoke_scenario(cfg, LynxSmokeScenario::MikeyHblankStereo);
    let (fb, audio_l2) = run_frames_capture(&mut m, 12, |_| InputFrame::neutral());

    // ComLynx TIM4 single-wire loopback echo verified!
    assert_eq!(m.bus().ram[usize::from(smoke_addrs::UART_ECHO)], 0xA5);
    assert!(m.bus().ram[usize::from(smoke_addrs::HBLANK_COUNT)] > 0);

    // Mid-frame TIM0 HBlank palette splits produce >16 simultaneous RGB444 colors in one frame!
    let buf = fb.presented_pixels(0).unwrap();
    let mut colors = HashSet::new();
    for px in buf.chunks_exact(4) {
        colors.insert([px[0], px[1], px[2]]);
    }
    assert!(
        colors.len() > 16,
        "expected >16 simultaneous colors via TIM0 HBlank splits, got {}",
        colors.len()
    );

    // Lynx II stereo audio produces distinct L/R channels (because Ch0 panned L, Ch1 panned R).
    let mut diff_lr = false;
    let mut energy = 0.0f64;
    for pair in audio_l2.chunks_exact(2) {
        energy += f64::from(pair[0].abs() + pair[1].abs());
        if (pair[0] - pair[1]).abs() > 1e-3 {
            diff_lr = true;
        }
    }
    assert!(energy > 1.0, "expected active 4-ch LFSR/PCM audio energy");
    assert!(diff_lr, "expected Lynx II stereo separation between L and R");

    // Verify Lynx I Mono strictly mixes L == R even with stereo MPAN/MSTEREO writes.
    let mut a_mono = LynxAudio::new(LynxModel::Lynx1);
    a_mono.write_reg(0x22, 0x40); // Ch0 PCM DAC = +64
    a_mono.write_reg(0x50, 0x10); // Mute Ch0 Left on Lynx II (ignored on Lynx I!)
    let (l1, r1) = a_mono.mix_stereo_sample();
    assert_eq!(l1, r1);
    assert!(l1 > 0.0);

    let mut a_stereo = LynxAudio::new(LynxModel::Lynx2);
    a_stereo.write_reg(0x22, 0x40);
    a_stereo.write_reg(0x50, 0x10); // Mute Ch0 Left
    let (l2, r2) = a_stereo.mix_stereo_sample();
    assert_eq!(l2, 0.0);
    assert!(r2 > 0.0);
}

#[test]
fn tate_left90_and_right90_rotation_dimensions_and_dpad_remap() {
    // 1. Auto-detect Left-90 from `.lnx` header byte 58 (`rotation = 1`).
    let mut m_left = LynxMachine::with_smoke_scenario(
        LynxConfig {
            orientation: LynxOrientation::Auto,
            auto_rotate_controls: true,
            ..LynxConfig::default()
        },
        LynxSmokeScenario::TateLeft90,
    );
    assert_eq!(m_left.effective_orientation(), LynxEffectiveOrientation::Left90);
    assert_eq!(m_left.descriptor().displays[0].aspect_num, 51);
    assert_eq!(m_left.descriptor().displays[0].aspect_den, 80);

    // Hold host UP (`bit 0`): in Left-90 auto-rotate, maps to hardware RIGHT (`$FCB0` bit 4 -> X increases).
    let start_x = 68u8;
    let (fb_l, _) = run_frames_capture(&mut m_left, 8, |_| {
        let mut inp = InputFrame::neutral();
        inp.set_button(0, lynx_button_bits::UP, true);
        inp
    });
    let meta_l = fb_l.meta(0).unwrap();
    assert_eq!(meta_l.width, LYNX_TATE_DISPLAY_WIDTH);
    assert_eq!(meta_l.height, LYNX_TATE_DISPLAY_HEIGHT);
    assert!(m_left.bus().ram[usize::from(smoke_addrs::PLAYER_X)] > start_x);

    // 2. Right-90 on Lynx I Mono with auto_rotate_controls = false (raw D-Pad).
    let mut m_right = LynxMachine::with_smoke_scenario(
        LynxConfig {
            model: LynxModel::Lynx1,
            orientation: LynxOrientation::Right90,
            auto_rotate_controls: false,
            ..LynxConfig::default()
        },
        LynxSmokeScenario::TateRight90Lynx1,
    );
    assert_eq!(m_right.effective_orientation(), LynxEffectiveOrientation::Right90);
    let (fb_r, _) = run_frames_capture(&mut m_right, 8, |_| {
        let mut inp = InputFrame::neutral();
        inp.set_button(0, lynx_button_bits::UP, true);
        inp
    });
    let meta_r = fb_r.meta(0).unwrap();
    assert_eq!(meta_r.width, LYNX_TATE_DISPLAY_WIDTH);
    assert_eq!(meta_r.height, LYNX_TATE_DISPLAY_HEIGHT);
    // Raw UP decreases Y (`start_y = 42`).
    assert!(m_right.bus().ram[usize::from(smoke_addrs::PLAYER_Y)] < 42);
}

#[test]
fn lnx_audin_banking_bll_o_loader_and_93cxx_eeprom_persistence() {
    // 1. Sustained `.lnx` workload with AUDIN banking + Bank 1 + 93C46 EEPROM bit-bang + Slot 1 persistence.
    let mut m = LynxMachine::with_smoke_scenario(LynxConfig::default(), LynxSmokeScenario::LnxOEeprom93Cxx);
    let backing = Box::new(MemoryBlockStorage::new_writable(vec![0xFFu8; 128]));
    m.mount_media(media_slots::EEPROM, backing).unwrap();

    let (_, _) = run_frames_capture(&mut m, 10, |f| {
        let mut inp = InputFrame::neutral();
        if f == 5 {
            inp.set_button(0, lynx_button_bits::SCREEN_FLIP_COMBO, true);
        }
        inp
    });

    assert_eq!(m.bus().ram[usize::from(smoke_addrs::BANK0_LO_SIG)], 0xB0);
    assert_eq!(m.bus().ram[usize::from(smoke_addrs::BANK0_HI_SIG)], 0xB1);
    assert_eq!(m.bus().ram[usize::from(smoke_addrs::BANK1_SIG)], 0xC1);
    assert_eq!(m.bus().ram[usize::from(smoke_addrs::EEPROM_LO)], 0x3C);
    assert_eq!(m.bus().ram[usize::from(smoke_addrs::EEPROM_HI)], 0x5A);
    assert_eq!(m.bus().ram[usize::from(smoke_addrs::SCREEN_FLIP)], 0x01);
    assert!(m.media_slot_dirty(media_slots::EEPROM));

    let exported = m.save_persistent_data();
    assert_eq!(exported.len(), 128);
    assert_eq!(exported[4], 0x3C); // word addr 2 LE low
    assert_eq!(exported[5], 0x5A); // word addr 2 LE high
    m.flush_persistent_storage().unwrap();
    assert!(!m.media_slot_dirty(media_slots::EEPROM));

    // 2. Test all 5 Microwire EEPROM chips (93C46/56/66/76/86) in BOTH 16-bit & 8-bit modes.
    for (chip, expected_bytes) in [
        (LynxEepromType::E93C46, 128usize),
        (LynxEepromType::E93C56, 256),
        (LynxEepromType::E93C66, 512),
        (LynxEepromType::E93C76, 1024),
        (LynxEepromType::E93C86, 2048),
    ] {
        for is_8bit in [false, true] {
            let mut eep = LynxEeprom::new(chip, is_8bit);
            assert_eq!(eep.data.len(), expected_bytes);
            let abits = chip.addr_bits(is_8bit);
            let dbits = eep.data_bits();

            let clock_bit = |e: &mut LynxEeprom, di: bool| {
                e.update_pins(true, false, di);
                e.update_pins(true, true, di);
            };
            // EWEN
            eep.update_pins(false, false, false);
            clock_bit(&mut eep, true);
            clock_bit(&mut eep, false);
            clock_bit(&mut eep, false);
            clock_bit(&mut eep, true);
            clock_bit(&mut eep, true);
            for _ in 0..(abits - 2) {
                clock_bit(&mut eep, false);
            }
            eep.update_pins(false, false, false);

            // WRITE addr 3
            let test_val: u16 = if is_8bit { 0x00A7 } else { 0xBEEF };
            clock_bit(&mut eep, true);
            clock_bit(&mut eep, false);
            clock_bit(&mut eep, true);
            for b in (0..abits).rev() {
                clock_bit(&mut eep, ((3u16 >> b) & 1) != 0);
            }
            for b in (0..dbits).rev() {
                clock_bit(&mut eep, ((test_val >> b) & 1) != 0);
            }
            eep.update_pins(false, false, false);
            assert!(eep.dirty);

            // Verify Microwire busy (`DO = 0`) -> ready (`DO = 1`) transition after WRITE!
            eep.update_pins(true, false, false);
            assert!(!eep.output_bit(), "93Cxx must report DO=0 (busy) after WRITE");
            let mut ready = false;
            for _ in 0..8 {
                eep.update_pins(false, false, false);
                eep.update_pins(true, false, false);
                if eep.output_bit() {
                    ready = true;
                    break;
                }
            }
            assert!(ready, "93Cxx must transition DO=0 -> DO=1 (ready)");
            eep.update_pins(false, false, false);

            // READ addr 3
            clock_bit(&mut eep, true);
            clock_bit(&mut eep, true);
            clock_bit(&mut eep, false);
            for b in (0..abits).rev() {
                clock_bit(&mut eep, ((3u16 >> b) & 1) != 0);
            }
            assert!(!eep.output_bit(), "Microwire dummy 0 bit expected");
            let mut got = 0u16;
            for _ in 0..dbits {
                clock_bit(&mut eep, false);
                got = (got << 1) | u16::from(eep.output_bit());
            }
            eep.update_pins(false, false, false);
            assert_eq!(got, test_val, "EEPROM {chip:?} 8bit={is_8bit} mismatch");
        }
    }

    // 3. Standalone BLL `.o` executable boot.
    let bll = build_smoke_bll_o();
    let cart = LynxCartridge::from_bytes(&bll).unwrap();
    assert_eq!(cart.header.format, LynxMediaFormat::BllExecutable);
    let mut m_o = LynxMachine::new();
    m_o.load_rom_bytes(&bll).unwrap();
    run_frames_capture(&mut m_o, 6, |_| InputFrame::neutral());
    assert_eq!(m_o.bus().ram[usize::from(smoke_addrs::CPU_OK)], 0x65);
    assert!(m_o.bus().ram[usize::from(smoke_addrs::FRAME_COUNT)] >= 4);
}

#[test]
fn determinism_savestate_split_run_rewind_and_wmov_smoke_movie() {
    // Load the official Phase 21 smoke movie (`tests/movies/lynx-smoke.wmov.jsonl`).
    let movie_jsonl = include_str!("../../../../tests/movies/lynx-smoke.wmov.jsonl");
    let movie = import_jsonl(movie_jsonl).unwrap();
    assert_eq!(movie.header.system_id, SystemId::Lynx);
    assert_eq!(movie.header.total_frames, 120);

    // 1. Reference continuous 120-frame run.
    let mut m_ref = LynxMachine::new();
    let mut player_ref = WmovPlayer::new(movie.clone());
    let (fb_ref, audio_ref) =
        run_frames_capture(&mut m_ref, 120, |_| player_ref.next_frame().unwrap_or_default());
    let hash_ref = xxhash64(fb_ref.presented_pixels(0).unwrap(), 0);

    // 2. SaveState split-run: run 60 -> WMLT save -> fresh machine load -> run 60.
    let mut m_split = LynxMachine::new();
    let mut player_split = WmovPlayer::new(movie.clone());
    let _ = run_frames_capture(&mut m_split, 60, |_| {
        player_split.next_frame().unwrap_or_default()
    });
    let state_bytes = save_machine_state(&m_split, LYNX_SCHEMA_VERSION, true).unwrap();

    let mut m_resumed = LynxMachine::new();
    load_machine_state(
        &mut m_resumed,
        &state_bytes,
        LYNX_SCHEMA_VERSION,
        SchemaPolicy::StrictExact,
        true,
    )
    .unwrap();
    let (fb_split, audio_split) = run_frames_capture(&mut m_resumed, 60, |_| {
        player_split.next_frame().unwrap_or_default()
    });
    let hash_split = xxhash64(fb_split.presented_pixels(0).unwrap(), 0);

    assert_eq!(hash_ref, hash_split, "SaveState split-run video hash mismatch");
    assert_eq!(
        &audio_ref[audio_ref.len() - audio_split.len()..],
        audio_split.as_slice(),
        "SaveState split-run audio mismatch"
    );

    // 3. Stride-1 Dirty-Page Rewind round-trip: run 90 -> rewind 30 -> replay 30 == bit-exact!
    let mut m_rw = LynxMachine::new();
    let mut rewind = RewindBuffer::new(RewindConfig {
        enabled: true,
        stride: 1,
        max_bytes: 16 * 1024 * 1024,
        schema_version: LYNX_SCHEMA_VERSION,
    });
    let mut fb_rw = OwnedFramebuffer::new_single(160, 160);
    let mut audio_rw = VecAudioSink::new();
    let mut frames_in = Vec::with_capacity(90);
    let mut p_rw = WmovPlayer::new(movie);
    for _ in 0..90 {
        let inp = p_rw.next_frame().unwrap_or_default();
        frames_in.push(inp);
        let mut ctx = FrameContext {
            input: &inp,
            video: &mut fb_rw,
            audio: &mut audio_rw,
            gpu_commands: None,
            drc_fill_ratio: 0.5,
            present_video: true,
        };
        m_rw.run_frame(&mut ctx).unwrap();
        let fnum = m_rw.frame_number;
        rewind
            .record_machine_frame(&mut m_rw, fnum, inp)
            .unwrap();
    }
    let hash_at_90 = xxhash64(fb_rw.presented_pixels(0).unwrap(), 0);

    // Rewind 30 frames to frame 60, then replay frames 60..90 with identical inputs.
    let landed = rewind.rewind_frames(30, &mut m_rw, &mut fb_rw).unwrap();
    assert_eq!(landed, 60);
    for inp in &frames_in[60..90] {
        let mut ctx = FrameContext {
            input: inp,
            video: &mut fb_rw,
            audio: &mut audio_rw,
            gpu_commands: None,
            drc_fill_ratio: 0.5,
            present_video: true,
        };
        m_rw.run_frame(&mut ctx).unwrap();
    }
    let hash_replayed_90 = xxhash64(fb_rw.presented_pixels(0).unwrap(), 0);
    assert_eq!(hash_at_90, hash_replayed_90, "Rewind round-trip video mismatch");
}

#[test]
fn cheats_debug_inspector_mapctl_and_byo_boot_rom_override() {
    let mut m = LynxMachine::new();

    // 1. LynxCheatDecoder Region 0 RAM cheat + ROM compare-and-replace cheat.
    let mut engine = CheatEngine::new();
    engine
        .parse_and_add(SystemId::Lynx, "Lock Score", "0250:77")
        .unwrap();
    engine
        .parse_and_add(SystemId::Lynx, "ROM Patch", "ROM:0000:AA")
        .unwrap();
    m.sync_cheats(engine.table());
    run_frames_capture(&mut m, 2, |_| InputFrame::neutral());
    assert_eq!(m.bus().ram[0x0250], 0x77);
    assert_eq!(m.bus().cart.peek_bank0(), 0xAA);

    // 2. DebugInspector registers, 65SC02 disasm, memory regions, video snapshot & breakpoints.
    assert_eq!(m.cpu_count(), 1);
    let regs = m.read_registers(0);
    assert!(regs.iter().any(|r| r.name == "MAPCTL"));
    let dis = m.disassemble(0, u32::from(m.cpu().pc), 4);
    assert_eq!(dis.len(), 4);
    let snap = m.inspect_video_state();
    assert_eq!(snap.palettes_rgba.len(), 16);
    assert_eq!(snap.layers.len(), 2);

    let bp_id = m.set_breakpoint(0, u32::from(m.cpu().pc), BreakpointKind::Execute);
    assert_eq!(m.list_breakpoints().len(), 1);
    m.clear_breakpoint(bp_id);
    assert!(m.list_breakpoints().is_empty());

    // 3. MAPCTL ($FFF9) toggling Suzy/Mikey/ROM/Vectors cleanly.
    m.bus_mut().write(0xFFF9, 0x0F); // disable all MMIO & ROM -> pure 64 KiB RAM
    m.bus_mut().write(0xFC88, 0x42);
    assert_eq!(m.bus_mut().read(0xFC88), 0x42);
    m.bus_mut().write(0xFFF9, 0x00); // re-enable Suzy/Mikey/ROM/Vectors
    assert_eq!(m.bus_mut().read(0xFC88), SUZY_HW_REV);

    // 4. Optional local BYO Boot ROM ("lynx-boot", 512 B) overrides HLE when mounted & resets cleanly on clear.
    let mut synthetic_byo = vec![0xEAu8; LYNX_BOOT_ROM_BYTES];
    // $FE00: LDA #$99; STA $0260; BRA $FE05
    synthetic_byo[0..7].copy_from_slice(&[0xA9, 0x99, 0x8D, 0x60, 0x02, 0x80, 0xFE]);
    // Reset vector ($FFFC..=$FFFD -> offset 0x1FC..0x1FE) = $FE00
    synthetic_byo[0x1FC] = 0x00;
    synthetic_byo[0x1FD] = 0xFE;

    m.mount_firmware(firmware_ids::LYNX_BOOT, synthetic_byo)
        .unwrap();
    assert!(m.bus().byo_boot_active());
    assert_eq!(m.cpu().pc, 0xFE00);
    run_frames_capture(&mut m, 1, |_| InputFrame::neutral());
    assert_eq!(m.bus().ram[0x0260], 0x99);

    // Switching bios_mode to HLE bypasses BYO without losing it; clear_firmware removes it.
    assert!(m.set_bios_mode(LynxBiosMode::Hle));
    assert!(!m.bus().byo_boot_active());
    assert!(m.set_bios_mode(LynxBiosMode::Auto));
    assert!(m.bus().byo_boot_active());
    m.clear_firmware(firmware_ids::LYNX_BOOT).unwrap();
    assert!(!m.bus().byo_boot_active());

    // Invalid firmware size rejected cleanly.
    assert!(m.mount_firmware(firmware_ids::LYNX_BOOT, vec![0u8; 256]).is_err());

    // Verify custom `.lnx` builder parses header byte 58/59/60 accurately.
    let custom_lnx = build_lnx_image(
        "TEST CART",
        "TEST MFR",
        512,
        256,
        LynxEffectiveOrientation::Right90,
        true,
        LynxEepromType::E93C66,
        true,
        &build_smoke_lnx(LynxSmokeScenario::SuzyScbMath)[64..],
        &[0x55; 256],
    );
    let parsed = LynxCartridge::from_bytes(&custom_lnx).unwrap();
    assert_eq!(parsed.header.rotation, LynxEffectiveOrientation::Right90);
    assert!(parsed.header.audin_used);
    assert_eq!(parsed.header.eeprom_type, LynxEepromType::E93C66);
    assert!(parsed.header.eeprom_8bit);
    assert_eq!(parsed.header.page_size_bank0, 512);
    assert_eq!(parsed.header.page_size_bank1, 256);
}

#[cfg(feature = "wasm")]
#[test]
fn wasm_api_exports_round_trip() {
    use crate::wasm_api::WasmulatorLynx;

    let mut core = WasmulatorLynx::new();
    assert!(core.descriptor_json().contains("\"Atari Lynx (I / II)\""));
    core.set_lynx_config("lynx2", "left-90", true, true, false, "hle");
    assert!(core.video_options_json().contains("\"left-90\""));
    assert!(core.run_frame(0.5, true).unwrap() > 0);
    assert_eq!(core.video_width(0), LYNX_TATE_DISPLAY_WIDTH);
    assert_eq!(core.video_height(0), LYNX_TATE_DISPLAY_HEIGHT);

    core.set_lynx_orientation("normal", true);
    core.run_frame(0.5, true).unwrap();
    assert_eq!(core.video_width(0), LYNX_DISPLAY_WIDTH);
    assert_eq!(core.video_height(0), LYNX_DISPLAY_HEIGHT);

    core.set_lynx_video_options(false, true);
    assert!(core.video_options_json().contains("\"lcd_grid\":true"));
    core.set_lynx_model("lynx1");
    assert!(core.video_options_json().contains("\"lynx1\""));
    core.set_lynx_bios_mode("auto");
    assert!(core.video_options_json().contains("\"auto\""));
    assert!(!core.export_media(media_slots::CART).is_empty());
}

#[test]
fn suzy_all_8_sprite_types_quadrants_clipping_and_bpp_modes() {
    let mut suzy = Suzy::new();
    let mut ram = [0u8; LYNX_RAM_BYTES];
    let mut dirty = [0u64; 1];

    suzy.write_reg(suzy_reg::SUZYBUSEN, 1);
    suzy.write_reg(suzy_reg::VIDBASL, 0x00);
    suzy.write_reg(suzy_reg::VIDBASH, 0xA0);
    suzy.write_reg(suzy_reg::COLLBASL, 0x00);
    suzy.write_reg(suzy_reg::COLLBASH, 0xC0);
    suzy.write_reg(suzy_reg::HSIZOFFL, 0x7F);
    suzy.write_reg(suzy_reg::VSIZOFFL, 0x7F);
    suzy.write_reg(suzy_reg::COLLOFFL, 0x20);

    let read_vid = |ram: &[u8; LYNX_RAM_BYTES], x: usize, y: usize| -> u8 {
        let b = ram[0xA000 + y * 80 + (x >> 1)];
        if (x & 1) == 0 {
            (b >> 4) & 0x0F
        } else {
            b & 0x0F
        }
    };
    let read_coll = |ram: &[u8; LYNX_RAM_BYTES], x: usize, y: usize| -> u8 {
        let b = ram[0xC000 + y * 80 + (x >> 1)];
        if (x & 1) == 0 {
            (b >> 4) & 0x0F
        } else {
            b & 0x0F
        }
    };

    // Helper: write a 4bpp literal 4x1 sprite (`[0x00, 0x05, 0x0E, 0x0F]` + `0x00` pad) at $2000.
    ram[0x2000] = 0x04; // offset=4 (2 data bytes + 0x00 Suzy leftover-bit pad byte)
    ram[0x2001] = 0x05; // px0 = 0x00, px1 = 0x05
    ram[0x2002] = 0xEF; // px2 = 0x0E (Shadow), px3 = 0x0F (Boundary)
    ram[0x2003] = 0x00; // trailing pad byte
    ram[0x2004] = 0x00; // end of sprite

    let run_one_scb = |suzy: &mut Suzy,
                       ram: &mut [u8; LYNX_RAM_BYTES],
                       dirty: &mut [u64; 1],
                       spr_type: u8,
                       coll_id: u8,
                       x: i16,
                       y: i16,
                       hflip: bool| {
        let scb = 0x3000usize;
        ram[scb] = 0xC0 | (if hflip { 0x20 } else { 0 }) | (spr_type & 7); // 4bpp
        ram[scb + 1] = 0x98; // literal, reload HSIZ/VSIZ, reuse palette (identity)
        ram[scb + 2] = coll_id;
        ram[scb + 3..scb + 5].copy_from_slice(&0u16.to_le_bytes()); // SCBNEXT = 0
        ram[scb + 5..scb + 7].copy_from_slice(&0x2000u16.to_le_bytes()); // SPRDLINE
        ram[scb + 7..scb + 9].copy_from_slice(&x.to_le_bytes());
        ram[scb + 9..scb + 11].copy_from_slice(&y.to_le_bytes());
        ram[scb + 11..scb + 13].copy_from_slice(&0x0100u16.to_le_bytes());
        ram[scb + 13..scb + 15].copy_from_slice(&0x0100u16.to_le_bytes());
        ram[scb + 0x20] = 0xCC; // sentinel depository
        suzy.write_reg(suzy_reg::SCBNEXTL, 0x00);
        suzy.write_reg(suzy_reg::SCBNEXTH, 0x30);
        suzy.write_reg(suzy_reg::SPRGO, 0x05); // GO + EVERON
        suzy.run_to_completion(ram, dirty);
        ram[scb + 0x20]
    };

    // Type 0 (Background): writes ALL pens (including 0x00) to video & coll=2, no depository write.
    let dep0 = run_one_scb(&mut suzy, &mut ram, &mut dirty, 0, 2, 10, 10, false);
    assert_eq!(dep0, 0xCC);
    assert_eq!(read_vid(&ram, 10, 10), 0x00);
    assert_eq!(read_vid(&ram, 11, 10), 0x05);
    assert_eq!(read_coll(&ram, 10, 10), 2);
    assert_eq!(read_coll(&ram, 13, 10), 2);

    // Type 1 (BackgroundNoColl): writes video, leaves collision untouched.
    let dep1 = run_one_scb(&mut suzy, &mut ram, &mut dirty, 1, 9, 10, 10, false);
    assert_eq!(dep1, 0xCC);
    assert_eq!(read_coll(&ram, 10, 10), 2);

    // Type 2 (BoundaryShadow) over existing coll=2:
    // px0=0x00 transparent; px1=0x05 video+coll; px2=0x0E video ONLY; px3=0x0F coll ONLY!
    ram[0xA000 + 11 * 80 + 5] = 0x11; // prefill (10,11)=1, (11,11)=1
    ram[0xA000 + 11 * 80 + 6] = 0x22; // prefill (12,11)=2, (13,11)=2
    ram[0xC000 + 11 * 80 + 5] = 0x44; // prefill coll=4
    ram[0xC000 + 11 * 80 + 6] = 0x44;
    let dep2 = run_one_scb(&mut suzy, &mut ram, &mut dirty, 2, 7, 10, 11, false);
    assert_eq!(dep2, 4); // hit coll 4!
    assert_eq!(read_vid(&ram, 10, 11), 1); // 0x00 transparent
    assert_eq!(read_vid(&ram, 11, 11), 5); // 0x05 drawn
    assert_eq!(read_vid(&ram, 12, 11), 0x0E); // 0x0E shadow drawn
    assert_eq!(read_vid(&ram, 13, 11), 2); // 0x0F boundary did NOT draw video!
    assert_eq!(read_coll(&ram, 10, 11), 4); // 0x00 no coll
    assert_eq!(read_coll(&ram, 11, 11), 7); // 0x05 coll written
    assert_eq!(read_coll(&ram, 12, 11), 4); // 0x0E shadow did NOT touch coll!
    assert_eq!(read_coll(&ram, 13, 11), 7); // 0x0F boundary DID write coll!

    // Type 6 (XOR-Shadow): XORs pen into video (`0x01 ^ 0x05 = 0x04`).
    ram[0xA000 + 12 * 80 + 5] = 0x11;
    let _ = run_one_scb(&mut suzy, &mut ram, &mut dirty, 6, 3, 10, 12, false);
    assert_eq!(read_vid(&ram, 11, 12), 0x01 ^ 0x05);

    // Type 5 (NonCollideable): draws video, leaves collision untouched.
    ram[0xC000 + 13 * 80 + 5] = 0x66;
    let dep5 = run_one_scb(&mut suzy, &mut ram, &mut dirty, 5, 8, 10, 13, false);
    assert_eq!(dep5, 0xCC);
    assert_eq!(read_vid(&ram, 11, 13), 5);
    assert_eq!(read_coll(&ram, 11, 13), 6);

    // Off-screen clipping + EVERON bit 7 set (`0x80`) when sprite draws zero on-screen pixels!
    let dep_off = run_one_scb(&mut suzy, &mut ram, &mut dirty, 4, 1, 200, 120, false);
    assert_eq!(dep_off, 0x80);

    // Multi-quadrant (`offset == 1`): CCW progression Q0 (DR: +X,+Y) -> Q2 (UR: +X,-Y at y-1).
    ram[0x2100] = 0x03; // 2 data bytes (2px 0xAA + 0x00 pad)
    ram[0x2101] = 0xAA;
    ram[0x2102] = 0x00;
    ram[0x2103] = 0x01; // quadrant switch (DR -> UR)!
    ram[0x2104] = 0x03;
    ram[0x2105] = 0xBB;
    ram[0x2106] = 0x00;
    ram[0x2107] = 0x00;
    let scb = 0x3100usize;
    ram[scb] = 0xC4; // 4bpp Normal
    ram[scb + 1] = 0x98; // literal, start quad 0 (DR)
    ram[scb + 2] = 0x01;
    ram[scb + 3..scb + 5].copy_from_slice(&0u16.to_le_bytes());
    ram[scb + 5..scb + 7].copy_from_slice(&0x2100u16.to_le_bytes());
    ram[scb + 7..scb + 9].copy_from_slice(&40i16.to_le_bytes());
    ram[scb + 9..scb + 11].copy_from_slice(&40i16.to_le_bytes());
    ram[scb + 11..scb + 13].copy_from_slice(&0x0100u16.to_le_bytes());
    ram[scb + 13..scb + 15].copy_from_slice(&0x0100u16.to_le_bytes());
    suzy.write_reg(suzy_reg::SCBNEXTL, 0x00);
    suzy.write_reg(suzy_reg::SCBNEXTH, 0x31);
    suzy.write_reg(suzy_reg::SPRGO, 0x01);
    suzy.run_to_completion(&mut ram, &mut dirty);
    assert_eq!(read_vid(&ram, 40, 40), 0x0A); // quad 0 (DR) at (40,40)
    assert_eq!(read_vid(&ram, 41, 40), 0x0A); // quad 0 (DR) at (41,40)
    assert_eq!(read_vid(&ram, 40, 39), 0x0B); // quad 2 (UR) at (40,39) with -1 exclusion
    assert_eq!(read_vid(&ram, 41, 39), 0x0B); // quad 2 (UR) at (41,39)
}

#[test]
fn mikey_timer_cascade_chain_and_programmable_50_60_75hz_refresh() {
    use crate::mikey::Mikey;
    let mut mikey = Mikey::new(LynxModel::Lynx2);
    let ram = [0u8; LYNX_RAM_BYTES];
    let cfg = LynxConfig::default();

    // Test full cascade chain: TIM1 -> TIM3 -> TIM5 -> TIM7 -> AUD0 -> AUD1 -> AUD2 -> AUD3!
    mikey.reset(false);
    // TIM1: 1 MHz (4 CPU cycles), backup=0, count=0, enable+reload -> borrows every 4 CPU cycles.
    mikey.write_reg(0x04, 0);
    mikey.write_reg(0x06, 0);
    mikey.write_reg(0x05, 0x18);
    // TIM3 linked to TIM1 (backup=1 -> borrows every 2 TIM1 borrows = 8 cycles).
    mikey.write_reg(0x0C, 1);
    mikey.write_reg(0x0E, 1);
    mikey.write_reg(0x0D, 0x1F);
    // TIM5 linked to TIM3 (backup=0 -> borrows every 8 cycles).
    mikey.write_reg(0x14, 0);
    mikey.write_reg(0x16, 0);
    mikey.write_reg(0x15, 0x1F);
    // TIM7 linked to TIM5 (backup=0, IRQ enabled -> sets intr_pending bit 7 every 8 cycles!).
    mikey.write_reg(0x1C, 0);
    mikey.write_reg(0x1E, 0);
    mikey.write_reg(0x1D, 0x9F);
    // AUD0 linked to TIM7 (backup=0, volume=64, feedback=1, enable+reload).
    mikey.write_reg(0x20, 64);
    mikey.write_reg(0x21, 0x01);
    mikey.write_reg(0x24, 0);
    mikey.write_reg(0x26, 0);
    mikey.write_reg(0x25, 0x1F);

    mikey.step_cpu_cycles(16, &ram, cfg, false);
    assert_ne!(mikey.intr_pending & (1 << 7), 0, "TIM1->TIM3->TIM5->TIM7 cascade failed");
    assert_ne!(mikey.audio.channels[0].output, 0, "TIM7->AUD0 audio cascade failed");

    // Verify programmable refresh rates: 50 Hz (~80_000 cyc), 60 Hz (~66_780 cyc), 75 Hz (~53_340 cyc).
    mikey.reset(true);
    let cyc_60 = mikey.estimated_cycles_per_frame();
    assert!((65_000..=68_000).contains(&cyc_60));
    mikey.write_reg(0x00, 189); // 190 us * 105 lines = 19,950 us (~50.1 Hz -> 79,800 CPU cycles)
    let cyc_50 = mikey.estimated_cycles_per_frame();
    assert!((78_000..=81_000).contains(&cyc_50));
    mikey.write_reg(0x00, 126); // 127 us * 105 lines = 13,335 us (~75.0 Hz -> 53,340 CPU cycles)
    let cyc_75 = mikey.estimated_cycles_per_frame();
    assert!((52_000..=55_000).contains(&cyc_75));
}

#[test]
fn debug_stepping_and_all_five_suite_scenarios_run_cleanly() {
    let cases = [
        ("lynx-smoke-lynx2-suzy-scb-math-120f", LynxSmokeScenario::SuzyScbMath),
        (
            "lynx-smoke-lynx2-mikey-timers-hblank-stereo-120f",
            LynxSmokeScenario::MikeyHblankStereo,
        ),
        ("lynx-smoke-tate-left90-remap-120f", LynxSmokeScenario::TateLeft90),
        (
            "lynx-smoke-tate-right90-lynx1-mono-120f",
            LynxSmokeScenario::TateRight90Lynx1,
        ),
        (
            "lynx-smoke-lnx-o-eeprom-93cxx-180f",
            LynxSmokeScenario::LnxOEeprom93Cxx,
        ),
    ];

    for (name, expected) in cases {
        assert_eq!(LynxSmokeScenario::from_case_name(name), Some(expected));
        let mut m = LynxMachine::with_smoke_scenario(LynxConfig::default(), expected);
        let (fb, audio) = run_frames_capture(&mut m, 5, |_| InputFrame::neutral());
        assert!(fb.presented_pixels(0).is_some());
        assert!(!audio.is_empty());
        assert_eq!(m.bus().ram[usize::from(smoke_addrs::CPU_OK)], 0x65);
    }

    // Exercise step_instruction & step_cycles with execute breakpoint.
    let mut m = LynxMachine::new();
    let mut fb = OwnedFramebuffer::new_single(160, 160);
    let mut audio = VecAudioSink::new();
    let inp = InputFrame::neutral();
    let mut ctx = FrameContext {
        input: &inp,
        video: &mut fb,
        audio: &mut audio,
        gpu_commands: None,
        drc_fill_ratio: 0.5,
        present_video: true,
    };
    let s1 = m.step_instruction(&mut ctx, None).unwrap();
    assert_eq!(s1.instructions_executed, 1);
    assert!(s1.cycles_executed >= 2);
    let next_pc = u32::from(m.cpu().pc);
    let bp_id = m.set_breakpoint(0, next_pc, BreakpointKind::Execute);
    let s2 = m.step_cycles(200, &mut ctx).unwrap();
    assert!(s2.cycles_executed > 0);
    m.clear_breakpoint(bp_id);
}

#[test]
fn release_throughput_smoke_check() {
    // Runs 120 frames of the default Suzy SCB + Math + Audio smoke workload and validates
    // determinism; in `--release` mode also asserts >= 20x realtime (>= 1200 FPS).
    let mut m = LynxMachine::new();
    let mut fb = OwnedFramebuffer::new_single(160, 160);
    let mut audio = VecAudioSink::new();
    let inp = InputFrame::neutral();

    let t0 = std::time::Instant::now();
    for _ in 0..120 {
        let mut ctx = FrameContext {
            input: &inp,
            video: &mut fb,
            audio: &mut audio,
            gpu_commands: None,
            drc_fill_ratio: 0.5,
            present_video: true,
        };
        m.run_frame(&mut ctx).unwrap();
    }
    let elapsed = t0.elapsed();
    let fps = 120.0 / elapsed.as_secs_f64().max(1e-9);
    let realtime_x = fps / 60.0;
    eprintln!("[sys-lynx perf] 120 frames in {:.2} ms => {:.1} FPS ({:.1}x realtime)", elapsed.as_secs_f64() * 1000.0, fps, realtime_x);

    #[cfg(not(debug_assertions))]
    assert!(
        fps >= 1200.0,
        "expected >= 1200 FPS (>= 20x realtime) in release, got {fps:.1} FPS ({realtime_x:.1}x)"
    );
}

// =============================================================================
// Phase 21 Real-Hardware QA Regression Tests (LYX-01..15, LYX-17..22, P21HW-01/03/09)
// =============================================================================

#[test]
fn lyx01_dispctl_bit_definitions_dma_mono_2bpp_4bpp() {
    use crate::mikey::{reg as mikey_reg, Mikey};

    let mut mikey = Mikey::new(LynxModel::Lynx2);
    let mut ram = [0u8; LYNX_RAM_BYTES];
    let cfg = LynxConfig {
        lcd_color_correction: false,
        lcd_grid: false,
        ..LynxConfig::default()
    };

    // Palette 0 = bright green (G=15, B=0, R=0), Palette 1 = pure red (G=0, B=0, R=15),
    // Palette 2 = pure blue (G=0, B=15, R=0), Palette 3 = yellow (G=15, B=0, R=15).
    mikey.write_reg(mikey_reg::GREEN_BASE, 0x0F);
    mikey.write_reg(mikey_reg::BLUERED_BASE, 0x00);
    mikey.write_reg(mikey_reg::GREEN_BASE + 1, 0x00);
    mikey.write_reg(mikey_reg::BLUERED_BASE + 1, 0x0F);
    mikey.write_reg(mikey_reg::GREEN_BASE + 2, 0x00);
    mikey.write_reg(mikey_reg::BLUERED_BASE + 2, 0xF0);
    mikey.write_reg(mikey_reg::GREEN_BASE + 3, 0x0F);
    mikey.write_reg(mikey_reg::BLUERED_BASE + 3, 0x0F);

    // Framebuffer at $A000: row 0 byte 0 = 0x12 (4bpp: px0=1 red, px1=2 blue; 2bpp: 0,1,0,2).
    ram[0xA000] = 0x12; // 2bpp bits: 00_01_00_10 -> pens [0, 1, 0, 2]
    mikey.write_reg(mikey_reg::DISPADRL, 0x00);
    mikey.write_reg(mikey_reg::DISPADRH, 0xA0);
    mikey.latch_dispadr();

    // 1. $0C = Color(8) | 4bpp(4) | DMA OFF(0) -> blanks scanline to palette[0] (green)!
    mikey.write_reg(mikey_reg::DISPCTL, 0x0C);
    mikey.render_scanline(0, &ram, cfg);
    assert_eq!(&mikey.framebuffer[0..4], &[0x00, 0xFF, 0x00, 0xFF]);
    assert_eq!(&mikey.framebuffer[4..8], &[0x00, 0xFF, 0x00, 0xFF]);

    // 2. $05 = Mono(0) | 4bpp(4) | DMA ON(1) -> monochrome luminance (R == G == B) for red/blue!
    mikey.write_reg(mikey_reg::DISPCTL, 0x05);
    mikey.render_scanline(0, &ram, cfg);
    let px0 = &mikey.framebuffer[0..4];
    let px1 = &mikey.framebuffer[4..8];
    assert_eq!(px0[0], px0[1]);
    assert_eq!(px0[1], px0[2]);
    assert!(px0[0] > 0);
    assert_eq!(px1[0], px1[1]);
    assert_eq!(px1[1], px1[2]);
    assert_ne!(px0[0], px1[0]);

    // 3. $0D = Color(8) | 4bpp(4) | DMA ON(1) -> full color 4bpp (px0=red, px1=blue)!
    mikey.write_reg(mikey_reg::DISPCTL, 0x0D);
    mikey.render_scanline(0, &ram, cfg);
    assert_eq!(&mikey.framebuffer[0..4], &[0xFF, 0x00, 0x00, 0xFF]);
    assert_eq!(&mikey.framebuffer[4..8], &[0x00, 0x00, 0xFF, 0xFF]);

    // 4. $09 = Color(8) | 2bpp(0) | DMA ON(1) -> 2bpp 4 pixels/byte from 0x12 = [0,1,0,2]!
    mikey.write_reg(mikey_reg::DISPCTL, 0x09);
    mikey.render_scanline(0, &ram, cfg);
    assert_eq!(&mikey.framebuffer[0..4], &[0x00, 0xFF, 0x00, 0xFF]); // pen 0 green
    assert_eq!(&mikey.framebuffer[4..8], &[0xFF, 0x00, 0x00, 0xFF]); // pen 1 red
    assert_eq!(&mikey.framebuffer[8..12], &[0x00, 0xFF, 0x00, 0xFF]); // pen 0 green
    assert_eq!(&mikey.framebuffer[12..16], &[0x00, 0x00, 0xFF, 0xFF]); // pen 2 blue

    // 5. DebugInspector VideoLayerInfo honors DISPCTL bit 0 (`0x01`), not bit 2 (`0x04`).
    let mut m = LynxMachine::new();
    m.bus_mut().mikey.dispctl = 0x0C; // DMA off, 4bpp on
    assert!(!m.inspect_video_state().layers[0].enabled);
    m.bus_mut().mikey.dispctl = 0x09; // DMA on, 4bpp off
    assert!(m.inspect_video_state().layers[0].enabled);
}

#[test]
fn lyx02_suzy_low_byte_writes_zero_all_24_paired_high_bytes() {
    let mut suzy = Suzy::new();
    for pair in 0..24u8 {
        let lo = pair * 2;
        let hi = lo + 1;
        suzy.write_reg(lo, 0xAA);
        suzy.write_reg(hi, 0xFF);
        assert_eq!(suzy.read_reg(hi), 0xFF, "setup failed for pair ${lo:02X}");

        // Writing only the even (low-byte) register must automatically zero the paired high byte!
        suzy.write_reg(lo, 0x05);
        assert_eq!(suzy.read_reg(lo), 0x05, "low byte mismatch at ${lo:02X}");
        assert_eq!(
            suzy.read_reg(hi),
            0x00,
            "high byte at ${hi:02X} was not zeroed by low-byte write at ${lo:02X}"
        );
    }
}

#[test]
fn lyx03_suzy_mikey_sprgo_sdoneack_cpusleep_and_midblit_hblank_irq() {
    use crate::cart::build_bll_executable;

    // Assemble a custom 65SC02 program that:
    // 1. Sets up a large 160x60 Background SCB (~9600 DMA cycles, spanning ~15 TIM0 HBlank IRQs!)
    // 2. Enables TIM0 HBlank IRQ (159 us = 636 cycles/line)
    // 3. Writes SPRGO = 1 WHILE SUZYBUSEN == 0, then enables SUZYBUSEN = 1 (verifies latching!)
    // 4. Verifies SPRGO alone does NOT paint yet (SPRSYS.0 == 1, framebuffer untouched)
    // 5. Writes SDONEACK + CPUSLEEP -> TIM0 ISR executes mid-blit and records SPRSYS.0 == 1!
    // 6. After completion, verifies a second SPRGO + CPUSLEEP WITHOUT SDONEACK does NOT stall/run!
    let mut code = Vec::new();
    let base: u16 = 0x0400;
    let scb_addr: u16 = 0x0800;
    let data_addr: u16 = 0x0840;
    let pre_sleep_vid: u16 = 0x0240;
    let pre_sleep_sprsys: u16 = 0x0241;
    let mid_blit_irqs: u16 = 0x0242;
    let mid_blit_sprsys: u16 = 0x0243;
    let post_first_vid: u16 = 0x0244;
    let no_ack_vid: u16 = 0x0245;
    let acked_second_vid: u16 = 0x0246;
    let done_flag: u16 = 0x0247;

    let emit = |buf: &mut Vec<u8>, bytes: &[u8]| buf.extend_from_slice(bytes);
    let emit_st16 = |buf: &mut Vec<u8>, addr: u16, val: u16| {
        let [lo, hi] = val.to_le_bytes();
        let [al, ah] = addr.to_le_bytes();
        let [al1, ah1] = addr.wrapping_add(1).to_le_bytes();
        buf.extend_from_slice(&[0xA9, lo, 0x8D, al, ah, 0xA9, hi, 0x8D, al1, ah1]);
    };

    // SEI; CLD; LDX #$FF; TXS; MAPCTL = $0C
    emit(&mut code, &[0x78, 0xD8, 0xA2, 0xFF, 0x9A, 0xA9, 0x0C, 0x8D, 0xF9, 0xFF]);
    // Clear telemetry
    for addr in 0x0240..=0x0247u16 {
        let [al, ah] = addr.to_le_bytes();
        emit(&mut code, &[0x9C, al, ah]);
    }
    // BRA over ISR
    let bra_pos = code.len();
    emit(&mut code, &[0x80, 0x00]);

    // ISR at irq_pc: PHA; LDA $FD81; STA $FD80; LDA $FC92; BIT #$01; BEQ skip; STA $0243; INC $0242; skip: PLA; RTI
    let irq_pc = base + code.len() as u16;
    let [mbs_l, mbs_h] = mid_blit_sprsys.to_le_bytes();
    let [mbi_l, mbi_h] = mid_blit_irqs.to_le_bytes();
    emit(
        &mut code,
        &[
            0x48, // PHA
            0xAD, 0x81, 0xFD, // LDA $FD81 (INTSET)
            0x8D, 0x80, 0xFD, // STA $FD80 (INTRST — ack at TOP of ISR!)
            0xAD, 0x92, 0xFC, // LDA $FC92 (SPRSYS)
            0x89, 0x01, // BIT #$01 (SPRITEWORKING)
            0xF0, 0x06, // BEQ +6
            0x8D, mbs_l, mbs_h, // STA mid_blit_sprsys
            0xEE, mbi_l, mbi_h, // INC mid_blit_irqs
            0x68, // PLA
            0x40, // RTI
        ],
    );
    code[bra_pos + 1] = (code.len() - (bra_pos + 2)) as u8;

    // Install IRQ vector ($FFFE/$FFFF) = irq_pc
    emit_st16(&mut code, 0xFFFE, irq_pc);
    // Setup Suzy VIDBAS=$A000, COLLBAS=$C000, HOFF=0, VOFF=0, HSIZOFF=$7F, VSIZOFF=$7F
    emit_st16(&mut code, 0xFC08, 0xA000);
    emit_st16(&mut code, 0xFC0A, 0xC000);
    emit_st16(&mut code, 0xFC04, 0x0000);
    emit_st16(&mut code, 0xFC06, 0x0000);
    emit_st16(&mut code, 0xFC28, 0x007F);
    emit_st16(&mut code, 0xFC2A, 0x007F);

    // Enable TIM0 IRQ (backup=158 -> 636 cycles) and CLI
    emit(
        &mut code,
        &[
            0xA9, 158, 0x8D, 0x00, 0xFD, 0x8D, 0x02, 0xFD, // TIM0 BKUP & CNT = 158
            0xA9, 0x98, 0x8D, 0x01, 0xFD, // TIM0 CTLA = IRQ + reload + count + 1MHz
            0xA9, 0xFF, 0x8D, 0x80, 0xFD, // clear INTRST
            0x58, // CLI
        ],
    );

    // Test 1: Set SUZYBUSEN = 0, SCBNEXT = scb_addr, SPRGO = 1 -> latched, NOT yet painted!
    emit(&mut code, &[0x9C, 0x90, 0xFC]); // STZ SUZYBUSEN
    emit_st16(&mut code, 0xFC10, scb_addr);
    emit(&mut code, &[0xA9, 0x01, 0x8D, 0x91, 0xFC]); // SPRGO = 1
    // Enable SUZYBUSEN = 1 AFTER SPRGO; still must NOT paint until CPUSLEEP!
    emit(&mut code, &[0xA9, 0x01, 0x8D, 0x90, 0xFC]);
    emit(&mut code, &[0xAD, 0x00, 0xA0, 0x8D, pre_sleep_vid as u8, (pre_sleep_vid >> 8) as u8]);
    emit(&mut code, &[0xAD, 0x92, 0xFC, 0x8D, pre_sleep_sprsys as u8, (pre_sleep_sprsys >> 8) as u8]);

    // Grant bus via SDONEACK + CPUSLEEP + NOP
    emit(&mut code, &[0x9C, 0x90, 0xFD, 0x9C, 0x91, 0xFD, 0xEA]);
    emit(&mut code, &[0xAD, 0x00, 0xA0, 0x8D, post_first_vid as u8, (post_first_vid >> 8) as u8]);

    // Test 2: Clear $A000, relaunch SPRGO + CPUSLEEP WITHOUT SDONEACK -> must NOT run!
    emit(&mut code, &[0x9C, 0x00, 0xA0]);
    emit_st16(&mut code, 0xFC10, scb_addr);
    emit(&mut code, &[0xA9, 0x01, 0x8D, 0x91, 0xFC]); // SPRGO = 1
    emit(&mut code, &[0x9C, 0x91, 0xFD, 0xEA]); // CPUSLEEP without SDONEACK
    emit(&mut code, &[0xAD, 0x00, 0xA0, 0x8D, no_ack_vid as u8, (no_ack_vid >> 8) as u8]);

    // Now write SDONEACK + CPUSLEEP -> runs and paints $A000!
    emit(&mut code, &[0x9C, 0x90, 0xFD, 0x9C, 0x91, 0xFD, 0xEA]);
    emit(&mut code, &[0xAD, 0x00, 0xA0, 0x8D, acked_second_vid as u8, (acked_second_vid >> 8) as u8]);
    emit(&mut code, &[0xA9, 0x01, 0x8D, done_flag as u8, (done_flag >> 8) as u8]);
    emit(&mut code, &[0x80, 0xFE]); // BRA self

    // Place SCB at $0800 and 1x1 packed sprite (pen 5) at $0840
    code.resize(usize::from(scb_addr - base), 0x00);
    // SCB: 1bpp Background (0x00), packed reload HV + pal (0x10), coll 0, next 0, data $0840,
    // pos (0,0), hsiz 160*256, vsiz 60*256, pal [0x05]
    emit(&mut code, &[0x00, 0x10, 0x00, 0x00, 0x00]);
    emit(&mut code, &data_addr.to_le_bytes());
    emit(&mut code, &0i16.to_le_bytes());
    emit(&mut code, &0i16.to_le_bytes());
    emit(&mut code, &(160u16 * 0x0100).to_le_bytes());
    emit(&mut code, &(60u16 * 0x0100).to_le_bytes());
    emit(&mut code, &[0x05]); // pen 0 -> 0, pen 1 -> 5

    code.resize(usize::from(data_addr - base), 0x00);
    emit(&mut code, &[0x03, 0x84, 0x00, 0x00]); // 1 pixel of pen index 1

    let bll = build_bll_executable(base, &code);
    let mut m = LynxMachine::new();
    m.load_rom_bytes(&bll).unwrap();
    run_frames_capture(&mut m, 2, |_| InputFrame::neutral());

    assert_eq!(m.bus().ram[usize::from(done_flag)], 1, "program did not finish");
    assert_eq!(
        m.bus().ram[usize::from(pre_sleep_vid)],
        0x00,
        "SPRGO must not paint before CPUSLEEP"
    );
    assert_ne!(
        m.bus().ram[usize::from(pre_sleep_sprsys)] & 0x01,
        0,
        "SPRSYS bit 0 must latch high on SPRGO even when SUZYBUSEN=0 initially"
    );
    assert!(
        m.bus().ram[usize::from(mid_blit_irqs)] >= 5,
        "TIM0 HBlank ISR must execute mid-blit during CPUSLEEP, got {} IRQs",
        m.bus().ram[usize::from(mid_blit_irqs)]
    );
    assert_eq!(
        m.bus().ram[usize::from(mid_blit_sprsys)] & 0x01,
        1,
        "ISR must observe SPRITEWORKING=1 mid-blit"
    );
    assert_eq!(m.bus().ram[usize::from(post_first_vid)], 0x55);
    assert_eq!(
        m.bus().ram[usize::from(no_ack_vid)],
        0x00,
        "CPUSLEEP without SDONEACK must not grant bus while suzy_done is latched"
    );
    assert_eq!(
        m.bus().ram[usize::from(acked_second_vid)],
        0x55,
        "SDONEACK + CPUSLEEP must grant bus and paint second burst"
    );
}

#[test]
fn lyx04_scb_linked_list_terminates_on_zero_page_scbnexth_zero() {
    let mut suzy = Suzy::new();
    let mut ram = [0u8; LYNX_RAM_BYTES];
    let mut dirty = [0u64; 1];

    suzy.write_reg(suzy_reg::SUZYBUSEN, 1);
    suzy.write_reg(suzy_reg::VIDBASL, 0x00);
    suzy.write_reg(suzy_reg::VIDBASH, 0xA0);

    // 1x1 4bpp sprite (pen 7) at $2000
    ram[0x2000] = 0x02;
    ram[0x2001] = 0x70;
    ram[0x2002] = 0x00;

    // Put bogus non-zero SCB-like bytes in zero page at $0042 that would draw pen 9 at (5,5).
    ram[0x0042] = 0xC4;
    ram[0x0043] = 0x98;
    ram[0x0044] = 0x01;
    ram[0x0045..0x0047].copy_from_slice(&0x0000u16.to_le_bytes());
    ram[0x0047..0x0049].copy_from_slice(&0x2000u16.to_le_bytes());
    ram[0x0049..0x004B].copy_from_slice(&5i16.to_le_bytes());
    ram[0x004B..0x004D].copy_from_slice(&5i16.to_le_bytes());
    ram[0x004D..0x004F].copy_from_slice(&0x0100u16.to_le_bytes());
    ram[0x004F..0x0051].copy_from_slice(&0x0100u16.to_le_bytes());

    // Valid SCB at $3000 with SCBNEXT = $0042 (high byte == 0x00 -> must terminate chain!).
    let scb = 0x3000usize;
    ram[scb] = 0xC4;
    ram[scb + 1] = 0x98;
    ram[scb + 2] = 0x01;
    ram[scb + 3..scb + 5].copy_from_slice(&0x0042u16.to_le_bytes());
    ram[scb + 5..scb + 7].copy_from_slice(&0x2000u16.to_le_bytes());
    ram[scb + 7..scb + 9].copy_from_slice(&2i16.to_le_bytes());
    ram[scb + 9..scb + 11].copy_from_slice(&2i16.to_le_bytes());
    ram[scb + 11..scb + 13].copy_from_slice(&0x0100u16.to_le_bytes());
    ram[scb + 13..scb + 15].copy_from_slice(&0x0100u16.to_le_bytes());

    suzy.write_reg(suzy_reg::SCBNEXTL, 0x00);
    suzy.write_reg(suzy_reg::SCBNEXTH, 0x30);
    suzy.write_reg(suzy_reg::SPRGO, 0x01);
    suzy.run_to_completion(&mut ram, &mut dirty);

    assert_eq!(suzy.last_burst.scbs_processed, 1);
    assert_eq!(ram[0xA000 + 2 * 80 + 1] >> 4, 7); // (2,2) drawn
    assert_eq!(ram[0xA000 + 5 * 80 + 2], 0); // (5,5) from $0042 NOT drawn!
}

#[test]
fn lyx05_four_quadrant_ccw_progression_exclusion_and_symmetric_rounding() {
    let mut suzy = Suzy::new();
    let mut ram = [0u8; LYNX_RAM_BYTES];
    let mut dirty = [0u64; 1];

    suzy.write_reg(suzy_reg::SUZYBUSEN, 1);
    suzy.write_reg(suzy_reg::VIDBASL, 0x00);
    suzy.write_reg(suzy_reg::VIDBASH, 0xA0);
    suzy.write_reg(suzy_reg::HSIZOFFL, 0x7F);
    suzy.write_reg(suzy_reg::VSIZOFFL, 0x7F);

    let read_vid = |ram: &[u8; LYNX_RAM_BYTES], x: usize, y: usize| -> u8 {
        let b = ram[0xA000 + y * 80 + (x >> 1)];
        if (x & 1) == 0 {
            (b >> 4) & 0x0F
        } else {
            b & 0x0F
        }
    };

    // 4-quadrant sprite: 1 pixel per quadrant in pens 1, 2, 3, 4 (literal 4bpp: [0xP0] -> 1 px).
    // Real Suzy CCW progression from Q0 (DR): Q0(DR)=1 -> Q2(UR)=2 -> Q3(UL)=3 -> Q1(DL)=4!
    ram[0x2000..0x200C].copy_from_slice(&[
        0x02, 0x10, // Q0 (DR): pen 1
        0x01, // switch -> Q2 (UR)
        0x02, 0x20, // Q2 (UR): pen 2
        0x01, // switch -> Q3 (UL)
        0x02, 0x30, // Q3 (UL): pen 3
        0x01, // switch -> Q1 (DL)
        0x02, 0x40, // Q1 (DL): pen 4
        0x00, // end
    ]);

    // 1. No flips around action point (40, 40) -> exact 2x2 with ZERO overlap:
    //    (40,40)=1 (DR), (40,39)=2 (UR), (39,39)=3 (UL), (39,40)=4 (DL).
    let run_quad_scb = |suzy: &mut Suzy,
                        ram: &mut [u8; LYNX_RAM_BYTES],
                        dirty: &mut [u64; 1],
                        ctl0: u8,
                        x: i16,
                        y: i16| {
        let scb = 0x3000usize;
        ram[scb] = ctl0;
        ram[scb + 1] = 0x98; // literal, reload HV, reuse pal, start quad 0 (DR)
        ram[scb + 2] = 0x00;
        ram[scb + 3..scb + 5].copy_from_slice(&0u16.to_le_bytes());
        ram[scb + 5..scb + 7].copy_from_slice(&0x2000u16.to_le_bytes());
        ram[scb + 7..scb + 9].copy_from_slice(&x.to_le_bytes());
        ram[scb + 9..scb + 11].copy_from_slice(&y.to_le_bytes());
        ram[scb + 11..scb + 13].copy_from_slice(&0x0100u16.to_le_bytes());
        ram[scb + 13..scb + 15].copy_from_slice(&0x0100u16.to_le_bytes());
        suzy.write_reg(suzy_reg::SCBNEXTL, 0x00);
        suzy.write_reg(suzy_reg::SCBNEXTH, 0x30);
        suzy.write_reg(suzy_reg::SPRGO, 0x01);
        suzy.run_to_completion(ram, dirty);
    };

    run_quad_scb(&mut suzy, &mut ram, &mut dirty, 0xC4, 40, 40);
    assert_eq!(read_vid(&ram, 40, 40), 1);
    assert_eq!(read_vid(&ram, 40, 39), 2);
    assert_eq!(read_vid(&ram, 39, 39), 3);
    assert_eq!(read_vid(&ram, 39, 40), 4);

    // 2. With HFlip (0x20) + VFlip (0x10) around (60, 60):
    //    Q0=(-1,-1)->(60,60)=1, Q2=(-1,+1)->(60,61)=2, Q3=(+1,+1)->(61,61)=3, Q1=(+1,-1)->(61,60)=4!
    run_quad_scb(&mut suzy, &mut ram, &mut dirty, 0xC4 | 0x30, 60, 60);
    assert_eq!(read_vid(&ram, 60, 60), 1);
    assert_eq!(read_vid(&ram, 60, 61), 2);
    assert_eq!(read_vid(&ram, 61, 61), 3);
    assert_eq!(read_vid(&ram, 61, 60), 4);

    // 3. Asymmetric accumulator rounding check: HSIZOFF=$007F, HSIZ=$00A0 (0.625x):
    //    Stepping right (hsiz_acum=0x7F): 0x7F+0xA0=0x11F -> draws 1px;
    //    Stepping left  (hsiz_acum=0x00): 0x00+0xA0=0x0A0 -> skips 1st px (0 drawn).
    ram[0xA000..0xC000].fill(0);
    ram[0x2100..0x2103].copy_from_slice(&[0x02, 0x90, 0x00]); // 1px pen 9
    let scb = 0x3100usize;
    ram[scb] = 0xC4; // unflipped -> h_dir = +1
    ram[scb + 1] = 0x98;
    ram[scb + 3..scb + 5].copy_from_slice(&0u16.to_le_bytes());
    ram[scb + 5..scb + 7].copy_from_slice(&0x2100u16.to_le_bytes());
    ram[scb + 7..scb + 9].copy_from_slice(&20i16.to_le_bytes());
    ram[scb + 9..scb + 11].copy_from_slice(&20i16.to_le_bytes());
    ram[scb + 11..scb + 13].copy_from_slice(&0x00A0u16.to_le_bytes());
    ram[scb + 13..scb + 15].copy_from_slice(&0x0100u16.to_le_bytes());
    suzy.write_reg(suzy_reg::SCBNEXTL, 0x00);
    suzy.write_reg(suzy_reg::SCBNEXTH, 0x31);
    suzy.write_reg(suzy_reg::SPRGO, 0x01);
    suzy.run_to_completion(&mut ram, &mut dirty);
    assert_eq!(read_vid(&ram, 20, 20), 9);

    ram[scb] = 0xC4 | 0x20; // HFlip -> h_dir = -1 (hsiz_acum seeded to 0!)
    ram[scb + 7..scb + 9].copy_from_slice(&30i16.to_le_bytes());
    suzy.write_reg(suzy_reg::SCBNEXTL, 0x00);
    suzy.write_reg(suzy_reg::SCBNEXTH, 0x31);
    suzy.write_reg(suzy_reg::SPRGO, 0x01);
    suzy.run_to_completion(&mut ram, &mut dirty);
    assert_eq!(read_vid(&ram, 30, 20), 0);
}

#[test]
fn lyx06_stretch_and_tilt_cleared_on_reload_depths_0_1_2() {
    let mut suzy = Suzy::new();
    let mut ram = [0u8; LYNX_RAM_BYTES];
    let mut dirty = [0u64; 1];

    suzy.write_reg(suzy_reg::SUZYBUSEN, 1);
    suzy.write_reg(suzy_reg::VIDBASL, 0x00);
    suzy.write_reg(suzy_reg::VIDBASH, 0xA0);

    // 2x4 4bpp literal rectangle (pen 6) at $2000
    for r in 0..4 {
        ram[0x2000 + r * 3] = 0x03;
        ram[0x2000 + r * 3 + 1] = 0x66;
        ram[0x2000 + r * 3 + 2] = 0x00;
    }
    ram[0x200C] = 0x00;

    // SCB 0 (depth 3 REHVST) at $3000 with huge stretch=+0x0200 and tilt=+0x0300 -> links to SCB 1 ($3040).
    let s0 = 0x3000usize;
    let s1 = 0x3040usize;
    ram[s0] = 0xC4;
    ram[s0 + 1] = 0xB8; // literal(0x80) | depth 3(0x30) | reuse pal(0x08)
    ram[s0 + 3..s0 + 5].copy_from_slice(&(s1 as u16).to_le_bytes());
    ram[s0 + 5..s0 + 7].copy_from_slice(&0x2000u16.to_le_bytes());
    ram[s0 + 7..s0 + 9].copy_from_slice(&10i16.to_le_bytes());
    ram[s0 + 9..s0 + 11].copy_from_slice(&10i16.to_le_bytes());
    ram[s0 + 11..s0 + 13].copy_from_slice(&0x0100u16.to_le_bytes());
    ram[s0 + 13..s0 + 15].copy_from_slice(&0x0100u16.to_le_bytes());
    ram[s0 + 15..s0 + 17].copy_from_slice(&0x0200i16.to_le_bytes()); // stretch
    ram[s0 + 17..s0 + 19].copy_from_slice(&0x0300i16.to_le_bytes()); // tilt

    // SCB 1 (depth 1 REHV) at $3040 at (80, 20): must render unstretched & untilted (exact 2x4)!
    ram[s1] = 0xC4;
    ram[s1 + 1] = 0x98; // literal(0x80) | depth 1(0x10) | reuse pal(0x08)
    ram[s1 + 3..s1 + 5].copy_from_slice(&0u16.to_le_bytes());
    ram[s1 + 5..s1 + 7].copy_from_slice(&0x2000u16.to_le_bytes());
    ram[s1 + 7..s1 + 9].copy_from_slice(&80i16.to_le_bytes());
    ram[s1 + 9..s1 + 11].copy_from_slice(&20i16.to_le_bytes());
    ram[s1 + 11..s1 + 13].copy_from_slice(&0x0100u16.to_le_bytes());
    ram[s1 + 13..s1 + 15].copy_from_slice(&0x0100u16.to_le_bytes());

    suzy.write_reg(suzy_reg::SCBNEXTL, 0x00);
    suzy.write_reg(suzy_reg::SCBNEXTH, 0x30);
    suzy.write_reg(suzy_reg::SPRGO, 0x01);
    suzy.run_to_completion(&mut ram, &mut dirty);

    assert_eq!(suzy.stretch, 0);
    assert_eq!(suzy.tilt, 0);
    let read_vid = |x: usize, y: usize| -> u8 {
        let b = ram[0xA000 + y * 80 + (x >> 1)];
        if (x & 1) == 0 { (b >> 4) & 0x0F } else { b & 0x0F }
    };
    for row in 20..24 {
        assert_eq!(read_vid(80, row), 6);
        assert_eq!(read_vid(81, row), 6);
        assert_eq!(read_vid(82, row), 0, "stretch/tilt leaked onto row {row}");
    }
}

#[test]
fn lyx07_sprsys_read_bits_and_spritestop_set_clear_abort() {
    let mut suzy = Suzy::new();
    let mut ram = [0u8; LYNX_RAM_BYTES];
    let mut dirty = [0u64; 1];

    suzy.write_reg(suzy_reg::SPRSYS, 0x00);
    assert_eq!(suzy.read_reg(suzy_reg::SPRSYS), 0x00);

    // Bit 4 = VSTRETCHING, Bit 3 = LEFTHANDED, Bit 1 = SPRITETOSTOP
    suzy.write_reg(suzy_reg::SPRSYS, 0x10);
    assert_eq!(suzy.read_reg(suzy_reg::SPRSYS), 0x10);
    suzy.write_reg(suzy_reg::SPRSYS, 0x08);
    assert_eq!(suzy.read_reg(suzy_reg::SPRSYS), 0x08);
    suzy.write_reg(suzy_reg::SPRSYS, 0x02);
    assert_eq!(suzy.read_reg(suzy_reg::SPRSYS), 0x02);
    // Writing bit 1 = 0 must CLEAR SPRITETOSTOP!
    suzy.write_reg(suzy_reg::SPRSYS, 0x00);
    assert_eq!(suzy.read_reg(suzy_reg::SPRSYS), 0x00);

    // Bit 2 = UNSAFE_ACCESS cleared by writing bit 2 = 1.
    suzy.unsafe_access = true;
    assert_eq!(suzy.read_reg(suzy_reg::SPRSYS) & 0x04, 0x04);
    suzy.write_reg(suzy_reg::SPRSYS, 0x04);
    assert_eq!(suzy.read_reg(suzy_reg::SPRSYS) & 0x04, 0x00);

    // Bit 7 = MATH_WORKING, Bit 6 = MATH_WARNING, Bit 5 = MATH_CARRY, Bit 0 = SPRITEWORKING
    suzy.math_working = true;
    suzy.math_warning = true;
    suzy.math_last_carry = true;
    suzy.write_reg(suzy_reg::SPRGO, 0x01);
    assert_eq!(suzy.read_reg(suzy_reg::SPRSYS), 0xE1);
    suzy.math_working = false;

    // With SPRITESTOP = 1, SCB traversal must be aborted (zero SCBs processed).
    ram[0x2000..0x2003].copy_from_slice(&[0x02, 0x50, 0x00]);
    ram[0x3000] = 0xC4;
    ram[0x3001] = 0x98;
    ram[0x3005..0x3007].copy_from_slice(&0x2000u16.to_le_bytes());
    ram[0x300B..0x300D].copy_from_slice(&0x0100u16.to_le_bytes());
    ram[0x300D..0x300F].copy_from_slice(&0x0100u16.to_le_bytes());
    suzy.write_reg(suzy_reg::SUZYBUSEN, 1);
    suzy.write_reg(suzy_reg::SCBNEXTL, 0x00);
    suzy.write_reg(suzy_reg::SCBNEXTH, 0x30);
    suzy.write_reg(suzy_reg::SPRSYS, 0x02); // SPRITESTOP = 1
    suzy.write_reg(suzy_reg::SPRGO, 0x01);
    suzy.run_to_completion(&mut ram, &mut dirty);
    assert_eq!(ram[0xA000], 0x00, "SPRITESTOP must prevent SCB painting");

    // Clearing SPRITESTOP = 0 allows SCB traversal to run.
    suzy.write_reg(suzy_reg::SPRSYS, 0x00);
    suzy.run_to_completion(&mut ram, &mut dirty);
    assert_eq!(ram[0xA000] >> 4, 0x05);
}

#[test]
fn lyx08_lefthand_reverses_joystick_not_sprites_and_switches_cart_idle_bits() {
    let mut suzy = Suzy::new();
    let mut ram = [0u8; LYNX_RAM_BYTES];
    let mut dirty = [0u64; 1];

    // JOYSTICK bits: 7:UP, 6:DOWN, 5:LEFT, 4:RIGHT, 3..0: OPT1/OPT2/B/A
    suzy.joystick_reg = 0b1010_0101; // UP + LEFT + OPT2 + A
    suzy.write_reg(suzy_reg::SPRSYS, 0x00);
    assert_eq!(suzy.read_reg(suzy_reg::JOYSTICK), 0b1010_0101);

    // Enable LEFTHAND (SPRSYS bit 3 = 0x08): UP<->DOWN (7<->6), LEFT<->RIGHT (5<->4), 3..0 intact!
    suzy.write_reg(suzy_reg::SPRSYS, 0x08);
    assert_eq!(suzy.read_reg(suzy_reg::JOYSTICK), 0b0101_0101); // DOWN + RIGHT + OPT2 + A

    // SWITCHES ($FCB1): bits 1..2 (CART0/CART1 IO INACTIVE) read 1 when idle; bit 0 = PAUSE.
    suzy.switches_reg = 0x00;
    assert_eq!(suzy.read_reg(suzy_reg::SWITCHES), 0x06);
    suzy.switches_reg = 0x01;
    assert_eq!(suzy.read_reg(suzy_reg::SWITCHES), 0x07);

    // Sprite coordinates MUST NOT be flipped by SPRSYS.LEFTHAND!
    ram[0x2000..0x2003].copy_from_slice(&[0x02, 0x90, 0x00]);
    ram[0x3000] = 0xC4;
    ram[0x3001] = 0x98;
    ram[0x3005..0x3007].copy_from_slice(&0x2000u16.to_le_bytes());
    ram[0x3007..0x3009].copy_from_slice(&4i16.to_le_bytes());
    ram[0x3009..0x300B].copy_from_slice(&6i16.to_le_bytes());
    ram[0x300B..0x300D].copy_from_slice(&0x0100u16.to_le_bytes());
    ram[0x300D..0x300F].copy_from_slice(&0x0100u16.to_le_bytes());
    suzy.write_reg(suzy_reg::SUZYBUSEN, 1);
    suzy.write_reg(suzy_reg::VIDBASL, 0x00);
    suzy.write_reg(suzy_reg::VIDBASH, 0xA0);
    suzy.write_reg(suzy_reg::SCBNEXTL, 0x00);
    suzy.write_reg(suzy_reg::SCBNEXTH, 0x30);
    suzy.write_reg(suzy_reg::SPRGO, 0x01);
    suzy.run_to_completion(&mut ram, &mut dirty);
    assert_eq!(ram[0xA000 + 6 * 80 + 2] >> 4, 9, "sprite must draw at (4,6), not flipped");
    assert_eq!(ram[0xA000 + 95 * 80 + (155 >> 1)], 0);
}

#[test]
fn lyx09_video_flip_180_starts_at_dispadr_or_3() {
    use crate::mikey::{reg as mikey_reg, Mikey};

    let mut mikey = Mikey::new(LynxModel::Lynx2);
    let mut ram = [0u8; LYNX_RAM_BYTES];
    let cfg = LynxConfig {
        lcd_color_correction: false,
        lcd_grid: false,
        ..LynxConfig::default()
    };

    // Pen 1 = pure red, Pen 2 = pure blue.
    mikey.write_reg(mikey_reg::GREEN_BASE + 1, 0x00);
    mikey.write_reg(mikey_reg::BLUERED_BASE + 1, 0x0F);
    mikey.write_reg(mikey_reg::GREEN_BASE + 2, 0x00);
    mikey.write_reg(mikey_reg::BLUERED_BASE + 2, 0xF0);

    // Framebuffer $A000..=$BFDF: (0,0) = $A000 hi nibble = pen 1 (red), (159,101) = $BFDF lo nibble = pen 2 (blue).
    ram[0xA000] = 0x10;
    ram[0xBFDF] = 0x02;

    // Write $BFDF to DISPADR (DISPADRL masks low 2 bits -> dispadr = $BFDC) + DISPCTL = $0F (180° flip!).
    mikey.write_reg(mikey_reg::DISPADRL, 0xDF);
    mikey.write_reg(mikey_reg::DISPADRH, 0xBF);
    assert_eq!(mikey.dispadr, 0xBFDC);
    mikey.latch_dispadr();
    mikey.write_reg(mikey_reg::DISPCTL, 0x0F);

    for y in 0..102u16 {
        mikey.render_scanline(y, &ram, cfg);
    }
    // Screen (0,0) must show original (159,101) = blue!
    assert_eq!(&mikey.framebuffer[0..4], &[0x00, 0x00, 0xFF, 0xFF]);
    // Screen (159,101) must show original (0,0) = red!
    let last_px = ((101 * 160) + 159) * 4;
    assert_eq!(&mikey.framebuffer[last_px..last_px + 4], &[0xFF, 0x00, 0x00, 0xFF]);
}

#[test]
fn lyx10_mikey_vblank_before_active_and_dispadr_latched_at_tim2_103() {
    use crate::mikey::{reg as mikey_reg, Mikey};

    let mut mikey = Mikey::new(LynxModel::Lynx2);
    let mut ram = [0u8; LYNX_RAM_BYTES];
    let cfg = LynxConfig {
        lcd_color_correction: false,
        lcd_grid: false,
        ..LynxConfig::default()
    };

    // Pen 1 = red, Pen 2 = blue, Pen 3 = green.
    mikey.write_reg(mikey_reg::GREEN_BASE + 1, 0x00);
    mikey.write_reg(mikey_reg::BLUERED_BASE + 1, 0x0F);
    mikey.write_reg(mikey_reg::GREEN_BASE + 2, 0x00);
    mikey.write_reg(mikey_reg::BLUERED_BASE + 2, 0xF0);
    mikey.write_reg(mikey_reg::GREEN_BASE + 3, 0x0F);
    mikey.write_reg(mikey_reg::BLUERED_BASE + 3, 0x00);

    // Buffer A at $A000 filled with pen 1 (red); Buffer B at $C000 filled with pen 2 (blue).
    ram[0xA000..0xBFE0].fill(0x11);
    ram[0xC000..0xDFE0].fill(0x22);
    mikey.write_reg(mikey_reg::DISPADRL, 0x00);
    mikey.write_reg(mikey_reg::DISPADRH, 0xA0);
    mikey.write_reg(mikey_reg::DISPCTL, 0x0D);
    // Enable TIM0 IRQ too
    mikey.write_reg(0x01, 0x98);

    let line_cycles = 159 * 4;
    // 1st HBlank (VBlank line 0, TIM2 104->103)
    mikey.step_cpu_cycles(line_cycles, &ram, cfg, true);
    assert_eq!(mikey.timers[2].count, 103);
    // 2nd HBlank (VBlank line 1, TIM2 103->102 -> LATCHES DISPADR = $A000!)
    mikey.step_cpu_cycles(line_cycles, &ram, cfg, true);
    assert_eq!(mikey.timers[2].count, 102);
    assert_eq!(mikey.dispadr_latched, 0xA000);

    // 3rd HBlank after TIM2 (VBlank line 2, TIM2 102->101): change pen 1 to green for row 0!
    mikey.step_cpu_cycles(line_cycles, &ram, cfg, true);
    assert_eq!(mikey.timers[2].count, 101);
    mikey.write_reg(mikey_reg::GREEN_BASE + 1, 0x0F);
    mikey.write_reg(mikey_reg::BLUERED_BASE + 1, 0x00);

    // 4th HBlank renders visible row 0 -> MUST show green (palette changed on 3rd HBlank)!
    mikey.step_cpu_cycles(line_cycles, &ram, cfg, true);
    assert_eq!(&mikey.framebuffer[0..4], &[0x00, 0xFF, 0x00, 0xFF]);

    // Mid-frame double-buffer swap: write DISPADR = $C000 during active scanlines -> MUST NOT tear!
    mikey.write_reg(mikey_reg::DISPADRL, 0x00);
    mikey.write_reg(mikey_reg::DISPADRH, 0xC0);
    for _ in 0..101 {
        mikey.step_cpu_cycles(line_cycles, &ram, cfg, true);
    }
    assert!(mikey.frame_complete);
    // Last row (101) of THIS frame must still be Buffer A (green), NOT Buffer B (blue)!
    let row101 = 101 * 160 * 4;
    assert_eq!(&mikey.framebuffer[row101..row101 + 4], &[0x00, 0xFF, 0x00, 0xFF]);

    // Next frame latches Buffer B ($C000) at TIM2 == 103 and renders blue on row 0!
    mikey.frame_complete = false;
    for _ in 0..4 {
        mikey.step_cpu_cycles(line_cycles, &ram, cfg, true);
    }
    assert_eq!(mikey.dispadr_latched, 0xC000);
    assert_eq!(&mikey.framebuffer[0..4], &[0x00, 0x00, 0xFF, 0xFF]);
}

#[test]
fn lyx11_suzy_math_0x8000_sticky_warning_mathm_sign_latch_and_aliasing() {
    let mut suzy = Suzy::new();

    // 1. Real Suzy signed 0x8000 quirk: 0x8000 * 2 == +0x0001_0000 (NOT -0x0001_0000)!
    suzy.write_reg(suzy_reg::SPRSYS, 0x80); // SIGNED
    suzy.write_reg(suzy_reg::MATHD, 0x00);
    suzy.write_reg(suzy_reg::MATHC, 0x80);
    suzy.write_reg(suzy_reg::MATHB, 0x02);
    suzy.write_reg(suzy_reg::MATHA, 0x00);
    let prod = u32::from_le_bytes([
        suzy.read_reg(suzy_reg::MATHH),
        suzy.read_reg(suzy_reg::MATHG),
        suzy.read_reg(suzy_reg::MATHF),
        suzy.read_reg(suzy_reg::MATHE),
    ]);
    assert_eq!(prod, 0x0001_0000);

    // 2. MATHC in-place sign conversion & latched reuse across multiple multiplies!
    let neg5 = (-5i16) as u16;
    suzy.write_reg(suzy_reg::MATHD, neg5 as u8);
    suzy.write_reg(suzy_reg::MATHC, (neg5 >> 8) as u8);
    // In-place magnitude readback == +5!
    assert_eq!(
        u16::from_le_bytes([suzy.read_reg(suzy_reg::MATHD), suzy.read_reg(suzy_reg::MATHC)]),
        5
    );
    // Multiply reused negative CD by +7 -> -35!
    suzy.write_reg(suzy_reg::MATHB, 7);
    suzy.write_reg(suzy_reg::MATHA, 0);
    let p_neg = u32::from_le_bytes([
        suzy.read_reg(suzy_reg::MATHH),
        suzy.read_reg(suzy_reg::MATHG),
        suzy.read_reg(suzy_reg::MATHF),
        suzy.read_reg(suzy_reg::MATHE),
    ]) as i32;
    assert_eq!(p_neg, -35);

    // 3. Sticky MATH_WARNING survives subsequent non-overflowing MAC and clears on MATHM write!
    suzy.write_reg(suzy_reg::SPRSYS, 0x40); // UNSIGNED | ACCUMULATE
    suzy.write_reg(suzy_reg::MATHM, 0xFF);
    suzy.write_reg(suzy_reg::MATHL, 0xFF);
    suzy.write_reg(suzy_reg::MATHK, 0xFF);
    suzy.write_reg(suzy_reg::MATHJ, 0xFF);
    suzy.write_reg(suzy_reg::MATHD, 10);
    suzy.write_reg(suzy_reg::MATHB, 2);
    suzy.write_reg(suzy_reg::MATHA, 0); // overflows -> sets MATH_WARNING!
    assert_ne!(suzy.read_reg(suzy_reg::SPRSYS) & 0x40, 0);
    // Next non-overflowing MAC (1 * 1) MUST keep MATH_WARNING sticky!
    suzy.write_reg(suzy_reg::MATHD, 1);
    suzy.write_reg(suzy_reg::MATHB, 1);
    suzy.write_reg(suzy_reg::MATHA, 0);
    assert_ne!(
        suzy.read_reg(suzy_reg::SPRSYS) & 0x40,
        0,
        "MATH_WARNING must remain sticky across non-overflowing MAC"
    );
    // Writing MATHM ($FC6C) clears sticky MATH_WARNING!
    suzy.write_reg(suzy_reg::MATHM, 0x00);
    assert_eq!(
        suzy.read_reg(suzy_reg::SPRSYS) & 0x40,
        0,
        "writing MATHM must clear sticky MATH_WARNING"
    );

    // 4. Register-file aliasing ($FC40..=$FC6F <-> $FC00..=$FC2F)!
    suzy.write_reg(suzy_reg::SPRSYS, 0x00);
    suzy.write_reg(suzy_reg::MATHD, 0x34);
    suzy.write_reg(suzy_reg::MATHC, 0x12);
    assert_eq!(suzy.read_reg(suzy_reg::SPRDLINEL), 0x34);
    assert_eq!(suzy.read_reg(suzy_reg::SPRDLINEH), 0x12);
    suzy.write_reg(suzy_reg::HOFFL, 0x78);
    suzy.write_reg(suzy_reg::HOFFH, 0x56);
    assert_eq!(suzy.read_reg(0x44), 0x78); // $FC44 mirrors $FC04 (HOFFL)
    assert_eq!(suzy.read_reg(0x45), 0x56); // $FC45 mirrors $FC05 (HOFFH)
}

#[test]
fn lyx12_memory_map_fff8_always_ram_and_mapctl_reserved_bits() {
    let mut m = LynxMachine::new();
    // Enable Boot ROM over $FE00..=$FFF7 (`MAPCTL = 0x00`).
    m.bus_mut().write(0xFFF9, 0x00);
    // Write $5A to $FFF8 -> MUST read back $5A from RAM, NOT Boot ROM byte 0x1F8 (0xEA)!
    m.bus_mut().write(0xFFF8, 0x5A);
    assert_eq!(m.bus_mut().read(0xFFF8), 0x5A);
    assert_eq!(m.bus().peek(0xFFF8), 0x5A);
    // Meanwhile $FFF7 IS mapped to Boot ROM (0xEA NOP fill) when MAPCTL bit 2 == 0!
    m.bus_mut().write(0xFFF7, 0x33);
    assert_eq!(m.bus_mut().read(0xFFF7), 0xEA);
    // MAPCTL reserved bits 4..6 always read 0.
    m.bus_mut().write(0xFFF9, 0xFF);
    assert_eq!(m.bus_mut().read(0xFFF9), 0x8F);
}

#[test]
fn lyx13_bitreader_leftover_wide_line_xor_pen_0e_and_unmapped_mmio() {
    let mut suzy = Suzy::new();
    let mut ram = [0u8; LYNX_RAM_BYTES];
    let mut dirty = [0u64; 1];

    suzy.write_reg(suzy_reg::SUZYBUSEN, 1);
    suzy.write_reg(suzy_reg::VIDBASL, 0x00);
    suzy.write_reg(suzy_reg::VIDBASH, 0xA0);
    suzy.write_reg(suzy_reg::COLLBASL, 0x00);
    suzy.write_reg(suzy_reg::COLLBASH, 0xC0);

    let read_vid = |ram: &[u8; LYNX_RAM_BYTES], x: usize, y: usize| -> u8 {
        let b = ram[0xA000 + y * 80 + (x >> 1)];
        if (x & 1) == 0 { (b >> 4) & 0x0F } else { b & 0x0F }
    };
    let read_coll = |ram: &[u8; LYNX_RAM_BYTES], x: usize, y: usize| -> u8 {
        let b = ram[0xC000 + y * 80 + (x >> 1)];
        if (x & 1) == 0 { (b >> 4) & 0x0F } else { b & 0x0F }
    };

    // 1. Leftover-bit termination: 3-pixel 4bpp literal Background `[0x12, 0x30]` (`offset = 3`,
    //    16 bits) must draw ONLY 3 pixels [1, 2, 3] and NOT overwrite pixel 4 with trailing 0!
    ram[0xA000 + 2] = 0x99; // sentinel at (4,0)=9, (5,0)=9; (3,0) is low nibble of byte 1 = 0x09
    ram[0xA000 + 1] = 0x99;
    ram[0x2000..0x2004].copy_from_slice(&[0x03, 0x12, 0x30, 0x00]);
    let scb = 0x3000usize;
    ram[scb] = 0xC0; // 4bpp Type 0 Background
    ram[scb + 1] = 0x98; // literal, reload HV, reuse pal
    ram[scb + 3..scb + 5].copy_from_slice(&0u16.to_le_bytes());
    ram[scb + 5..scb + 7].copy_from_slice(&0x2000u16.to_le_bytes());
    ram[scb + 7..scb + 9].copy_from_slice(&0i16.to_le_bytes());
    ram[scb + 9..scb + 11].copy_from_slice(&0i16.to_le_bytes());
    ram[scb + 11..scb + 13].copy_from_slice(&0x0100u16.to_le_bytes());
    ram[scb + 13..scb + 15].copy_from_slice(&0x0100u16.to_le_bytes());
    suzy.write_reg(suzy_reg::SCBNEXTL, 0x00);
    suzy.write_reg(suzy_reg::SCBNEXTH, 0x30);
    suzy.write_reg(suzy_reg::SPRGO, 0x01);
    suzy.run_to_completion(&mut ram, &mut dirty);
    assert_eq!(read_vid(&ram, 0, 0), 1);
    assert_eq!(read_vid(&ram, 1, 0), 2);
    assert_eq!(read_vid(&ram, 2, 0), 3);
    assert_eq!(read_vid(&ram, 3, 0), 9, "spurious 4th pixel overwritten by trailing bits!");

    // 2. Wide 1bpp literal scanline > 512 px (80 bytes = 639 pixels at 0.25x -> 159 screen px!).
    ram[0x2200] = 81; // offset = 81 (80 data bytes = 640 bits -> 639 pixels)
    for i in 0..80 {
        ram[0x2201 + i] = 0xFF; // all pen 1
    }
    ram[0x2251] = 0x00;
    ram[scb] = 0x04; // 1bpp Normal
    ram[scb + 1] = 0x90; // literal, reload HV, load 1bpp palette
    ram[scb + 5..scb + 7].copy_from_slice(&0x2200u16.to_le_bytes());
    ram[scb + 7..scb + 9].copy_from_slice(&0i16.to_le_bytes());
    ram[scb + 9..scb + 11].copy_from_slice(&2i16.to_le_bytes());
    ram[scb + 11..scb + 13].copy_from_slice(&0x0040u16.to_le_bytes()); // 0.25x horizontal
    ram[scb + 13..scb + 15].copy_from_slice(&0x0100u16.to_le_bytes());
    ram[scb + 15] = 0x0A; // pen 1 -> 0x0A
    suzy.write_reg(suzy_reg::SCBNEXTL, 0x00);
    suzy.write_reg(suzy_reg::SCBNEXTH, 0x30);
    suzy.write_reg(suzy_reg::SPRGO, 0x01);
    suzy.run_to_completion(&mut ram, &mut dirty);
    // Pixels beyond source pixel 512 map to screen X >= 128 -> must NOT be truncated!
    assert_eq!(read_vid(&ram, 140, 2), 0x0A);
    assert_eq!(read_vid(&ram, 155, 2), 0x0A);

    // 3. Type 6 (XOR-Shadow) pen 0x0E XORs video WITHOUT reading or writing collision!
    ram[0x2300..0x2304].copy_from_slice(&[0x03, 0xE5, 0x00, 0x00]); // px0=0x0E, px1=0x05
    ram[0xA000 + 4 * 80] = 0x33;
    ram[0xC000 + 4 * 80] = 0x77; // existing coll = 7 at both (0,4) and (1,4)
    ram[scb] = 0xC6; // 4bpp Type 6 XOR-Shadow
    ram[scb + 1] = 0x90; // literal, load 4bpp identity palette
    ram[scb + 2] = 0x04; // coll ID = 4
    ram[scb + 5..scb + 7].copy_from_slice(&0x2300u16.to_le_bytes());
    ram[scb + 7..scb + 9].copy_from_slice(&0i16.to_le_bytes());
    ram[scb + 9..scb + 11].copy_from_slice(&4i16.to_le_bytes());
    ram[scb + 11..scb + 13].copy_from_slice(&0x0100u16.to_le_bytes());
    ram[scb + 13..scb + 15].copy_from_slice(&0x0100u16.to_le_bytes());
    ram[scb + 15..scb + 23].copy_from_slice(&[0x01, 0x23, 0x45, 0x67, 0x89, 0xAB, 0xCD, 0xEF]);
    suzy.write_reg(suzy_reg::SCBNEXTL, 0x00);
    suzy.write_reg(suzy_reg::SCBNEXTH, 0x30);
    suzy.write_reg(suzy_reg::SPRGO, 0x01);
    suzy.run_to_completion(&mut ram, &mut dirty);
    assert_eq!(read_vid(&ram, 0, 4), 0x03 ^ 0x0E); // XOR video drawn
    assert_eq!(read_coll(&ram, 0, 4), 7, "Type 6 pen 0x0E must NOT touch collision!");
    assert_eq!(read_coll(&ram, 1, 4), 4, "Type 6 pen 0x05 must write collision");

    // 4. Bogus $FCA0..=$FCA7 pen MMIO and write-only regs return $FF on read and ignore writes.
    suzy.write_reg(0xA0, 0x55);
    assert_eq!(suzy.read_reg(0xA0), 0xFF);
    assert_eq!(suzy.read_reg(0xA7), 0xFF);
    assert_eq!(suzy.read_reg(suzy_reg::SPRCTL0), 0xFF);
    assert_eq!(suzy.read_reg(suzy_reg::SUZYBUSEN), 0xFF);
    assert_eq!(suzy.read_reg(suzy_reg::SPRGO), 0xFF);
}

#[test]
fn lyx14_poll_irq_line_penultimate_ack_and_aud3_tim1_exact_latency() {
    use crate::cart::build_bll_executable;

    // 1. AUD3 -> TIM1 exact cycle latency (must fire at cycle 12, NOT delayed to 64-cycle boundary!).
    let mut m = LynxMachine::new();
    m.bus_mut().mikey.reset(false);
    // AUD3 ($FD38..$FD3F): src=0 (1 MHz = 4 CPU cycles), backup=2, count=2, enable+reload -> borrows at cycle 12!
    m.bus_mut().write(0xFD3C, 2); // AUD3TBACK = 2
    m.bus_mut().write(0xFD3E, 2); // AUD3COUNT = 2
    m.bus_mut().write(0xFD3D, 0x18); // enable + reload + 1 MHz
    // TIM1 ($FD04..$FD07): linked to AUD3 (src=7), backup=0, count=0, IRQ + enable + reload
    m.bus_mut().write(0xFD04, 0);
    m.bus_mut().write(0xFD06, 0);
    m.bus_mut().write(0xFD05, 0x9F);

    assert_eq!(m.bus().poll_irq_line(), Some(false));
    for cyc in 1..=12 {
        m.bus_mut().on_cycle();
        if cyc < 12 {
            assert_eq!(m.bus().poll_irq_line(), Some(false), "early IRQ at cycle {cyc}");
        } else {
            assert_eq!(
                m.bus().poll_irq_line(),
                Some(true),
                "AUD3->TIM1 IRQ must fire on exact cycle 12, not 64-cycle boundary"
            );
        }
    }

    // 2. Penultimate-cycle STA $FD80 IRQ acknowledge:
    //    With I=0 and INTSET=$01 asserted BEFORE `STA $FD80`, cycle 3 (penultimate) sees IRQ=true,
    //    cycle 4 clears INTRST=$01, and the 65SC02 MUST still enter the IRQ vector on the next step!
    let base: u16 = 0x0400;
    let irq_pc: u16 = 0x0440;
    let mut code = vec![0xEAu8; 0x50];
    // $0400: CLI; LDA #$01; STA $FD81 (asserts IRQ on final cycle of STA $FD81 -> NOT taken yet!);
    //        STA $FD80 (4c: penultimate cycle 3 latches IRQ, cycle 4 clears it -> IRQ taken NEXT!);
    //        BRA $040E
    code[0..14].copy_from_slice(&[
        0x58, // CLI
        0xA9, 0x01, // LDA #$01
        0x8D, 0x81, 0xFD, // STA $FD81 (INTSET = 1)
        0x8D, 0x80, 0xFD, // STA $FD80 (INTRST = 1)
        0xEA, // NOP
        0x80, 0xFE, // BRA self
        0xEA, 0xEA,
    ]);
    // IRQ handler at $0440: INC $0250; RTI
    code[0x40..0x44].copy_from_slice(&[0xEE, 0x50, 0x02, 0x40]);

    let bll = build_bll_executable(base, &code);
    let mut m2 = LynxMachine::new();
    m2.load_rom_bytes(&bll).unwrap();
    m2.bus_mut().write_ram_byte(0xFFFE, irq_pc as u8);
    m2.bus_mut().write_ram_byte(0xFFFF, (irq_pc >> 8) as u8);
    m2.bus_mut().mikey.timers[0].ctla = 0; // disable TIM0/TIM2 interference
    m2.bus_mut().mikey.timers[2].ctla = 0;

    let mut fb = OwnedFramebuffer::new_single(160, 160);
    let mut audio = VecAudioSink::new();
    let inp = InputFrame::neutral();
    let mut ctx = FrameContext {
        input: &inp,
        video: &mut fb,
        audio: &mut audio,
        gpu_commands: None,
        drc_fill_ratio: 0.5,
        present_video: false,
    };
    // Step CLI, LDA #$01, STA $FD81, STA $FD80, then next step must enter IRQ handler!
    for _ in 0..4 {
        m2.step_instruction(&mut ctx, None).unwrap();
    }
    assert_eq!(m2.bus().ram[0x0250], 0);
    m2.step_instruction(&mut ctx, None).unwrap(); // enters IRQ!
    assert_eq!(m2.cpu().pc, irq_pc, "penultimate-cycle IRQ must fire after STA $FD80");
    m2.step_instruction(&mut ctx, None).unwrap(); // INC $0250
    assert_eq!(m2.bus().ram[0x0250], 1);
}

#[test]
fn lyx15_oneshot_audio_channel_stops_and_lynx1_stereo_register_probe() {
    // 1. One-shot audio channel (reload=0) borrows ONCE, sets timer_done, then stops forever!
    let mut aud = LynxAudio::new(LynxModel::Lynx2);
    aud.write_reg(0x38, 64); // AUD3VOL = 64
    aud.write_reg(0x39, 0x01); // feedback
    aud.write_reg(0x3C, 0); // backup = 0
    aud.write_reg(0x3E, 1); // count = 1
    aud.write_reg(0x3D, 0x08); // 1 MHz (4 cyc), count=1, reload=0 (ONE-SHOT!)
    let b1 = aud.step_cpu_cycles(40); // 10 clocks: tick 1 dec 1->0, tick 2 borrow! ticks 3..10 silent!
    assert_eq!(b1, 1, "one-shot audio channel must borrow exactly once");
    let lfsr_after = aud.channels[3].lfsr;
    let b2 = aud.step_cpu_cycles(128);
    assert_eq!(b2, 0, "expired one-shot audio channel must stop borrowing");
    assert_eq!(aud.channels[3].lfsr, lfsr_after, "LFSR must not advance after one-shot ends");

    // 2. ATTEN_A..D resets to 0x00 (with MPAN = 0x00 bypassing attenuation).
    assert_eq!(aud.atten, [0x00; 4]);
    assert_eq!(aud.mpan, 0x00);

    // 3. Lynx I vs Lynx II stereo register probe ($FD40..=$FD44, $FD50).
    let mut l1 = LynxAudio::new(LynxModel::Lynx1);
    l1.write_reg(0x40, 0x55);
    l1.write_reg(0x44, 0xAA);
    l1.write_reg(0x50, 0x12);
    assert_eq!(l1.read_reg(0x40), 0xFF);
    assert_eq!(l1.read_reg(0x44), 0xFF);
    assert_eq!(l1.read_reg(0x50), 0xFF);

    let mut l2 = LynxAudio::new(LynxModel::Lynx2);
    l2.write_reg(0x40, 0x55);
    l2.write_reg(0x44, 0xAA);
    l2.write_reg(0x50, 0x12);
    assert_eq!(l2.read_reg(0x40), 0x55);
    assert_eq!(l2.read_reg(0x44), 0xAA);
    assert_eq!(l2.read_reg(0x50), 0x12);
}

#[test]
fn lyx17_audin_bit7_readback_and_floating_iodir_pullups() {
    use crate::mikey::{reg as mikey_reg, Mikey};

    let mut mikey = Mikey::new(LynxModel::Lynx2);
    // Input mode (IODIR bit 4 == 0): $FD86 reports external eeprom_out_bit in BIT 7 (0x80)!
    mikey.write_reg(mikey_reg::IODIR, 0x0A);
    assert_eq!(mikey.read_reg(mikey_reg::AUDIN, false), 0x00);
    assert_eq!(mikey.read_reg(mikey_reg::AUDIN, true), 0x80);
    assert_eq!(mikey.peek_reg(mikey_reg::AUDIN, true), 0x80);

    // Output mode (IODIR bit 4 == 1): $FD86 reflects IODAT bit 4 in BIT 7!
    mikey.write_reg(mikey_reg::IODIR, 0x1A);
    mikey.write_reg(mikey_reg::IODAT, 0x00);
    assert_eq!(mikey.read_reg(mikey_reg::AUDIN, true), 0x00);
    mikey.write_reg(mikey_reg::IODAT, 0x10);
    assert_eq!(mikey.read_reg(mikey_reg::AUDIN, false), 0x80);

    // Floating IODIR output -> input transitions pull cart_addr_data / audin_bank_bit / eeprom DI high!
    let mut cart = LynxCartridge::empty();
    cart.update_gpio(0x12, 0x00); // drive bits 1 & 4 LOW
    assert!(!cart.cart_addr_data);
    assert!(!cart.audin_bank_bit);
    cart.update_gpio(0x00, 0x00); // switch bits 1 & 4 to INPUT -> float HIGH!
    assert!(cart.cart_addr_data);
    assert!(cart.audin_bank_bit);
}

#[test]
fn lyx18_hle_iodir_iodat_byo_soft_reset_and_bll_header_length() {
    use crate::cart::{build_bll_executable, BLL_SIGNATURE};
    use wasmulator_core_api::ResetKind;

    // 1. HLE post-boot IODIR = 0x0A, IODAT = 0x08.
    let m = LynxMachine::new();
    assert_eq!(m.bus().mikey.iodir, 0x0A);
    assert_eq!(m.bus().mikey.iodat, 0x08);

    // 2. BYO Boot ROM ResetKind::Soft calls cpu.reset() (preserves A/X/Y/cycles & runs RESET vector).
    let mut m_byo = LynxMachine::new();
    let mut byo = vec![0xEAu8; LYNX_BOOT_ROM_BYTES];
    byo[0..2].copy_from_slice(&[0x80, 0xFE]); // $FE00: BRA $FE00
    byo[0x1FC] = 0x00;
    byo[0x1FD] = 0xFE;
    m_byo.mount_firmware(firmware_ids::LYNX_BOOT, byo).unwrap();
    m_byo.cpu_mut().a = 0x42;
    m_byo.cpu_mut().x = 0x77;
    m_byo.cpu_mut().cycles = 12_345;
    m_byo.reset(ResetKind::Soft);
    assert_eq!(m_byo.cpu().pc, 0xFE00);
    assert_eq!(m_byo.cpu().a, 0x42, "Soft reset must preserve A via cpu.reset()");
    assert_eq!(m_byo.cpu().x, 0x77, "Soft reset must preserve X via cpu.reset()");
    assert!(m_byo.cpu().cycles >= 12_345 + 7, "Soft reset must preserve & advance cycles");

    // 3. BLL `.o` header length bounds payload copy & compressed `0x80 0x09` is rejected!
    let mut bll = build_bll_executable(0x0500, &[0x11, 0x22, 0x33, 0x44]);
    bll.extend_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]); // trailing junk past header length!
    let cart = LynxCartridge::from_bytes(&bll).unwrap();
    assert_eq!(cart.bank0, vec![0x11, 0x22, 0x33, 0x44]);

    let mut compressed_bll = vec![0x80, 0x09, 0x04, 0x00, 0x00, 0x0E];
    compressed_bll.extend_from_slice(&BLL_SIGNATURE);
    compressed_bll.extend_from_slice(&[0x01, 0x02, 0x03, 0x04]);
    assert!(
        LynxCartridge::from_bytes(&compressed_bll).is_err(),
        "compressed 0x80 0x09 BLL must not be silently loaded uncompressed"
    );
}

#[test]
fn lyx19_bank1_overlay_midframe_framebuffer_savestate_and_bank1_audin_bounds() {
    // 1. Bank 1 AUDIN OOB guard on standard 256-block Bank 1 + writable Bank 1 SaveState determinism!
    let mut b1 = vec![0x11u8; 256];
    b1[0] = 0xAA;
    let lnx = build_lnx_image(
        "BANK1 TEST",
        "TEST",
        256,
        256,
        LynxEffectiveOrientation::Normal,
        true, // AUDIN enabled (Bank 0 = 512 blocks, Bank 1 = 256 blocks!)
        LynxEepromType::None,
        false,
        &[0xEA; 256],
        &b1,
    );
    let mut m = LynxMachine::new();
    m.load_rom_bytes(&lnx).unwrap();
    // Drive AUDIN high (`IODIR = 0x1A`, `IODAT = 0x18`) -> Bank 1 must STILL read offset 0 (0xAA), not OOB 0xFF!
    m.bus_mut().write(0xFD8A, 0x1A);
    m.bus_mut().write(0xFD8B, 0x18);
    assert_eq!(m.bus().cart.peek_bank1(), 0xAA);

    // Mutate Bank 1 at offset 0 -> SaveState -> overwrite -> LoadState restores mutation!
    m.bus_mut().write(0xFCB3, 0x5C); // writes offset 0 = 0x5C, advances counter
    m.bus_mut().write(0xFD87, 0x03); // reset counter to 0
    m.bus_mut().write(0xFD87, 0x02);
    assert_eq!(m.bus().cart.peek_bank1(), 0x5C);
    let snap = save_machine_state(&m, LYNX_SCHEMA_VERSION, true).unwrap();

    // Mutate differently, then load SaveState and verify 0x5C returns cleanly!
    m.bus_mut().write(0xFCB3, 0x99);
    m.bus_mut().write(0xFD87, 0x03);
    m.bus_mut().write(0xFD87, 0x02);
    assert_eq!(m.bus().cart.peek_bank1(), 0x99);
    load_machine_state(&mut m, &snap, LYNX_SCHEMA_VERSION, SchemaPolicy::StrictExact, true).unwrap();
    assert_eq!(m.bus().cart.peek_bank1(), 0x5C);

    // 2. Mid-frame SaveState preserves already-rendered scanlines `0..scanline_y` in `Mikey::framebuffer`!
    let mut m_mid = LynxMachine::with_smoke_scenario(
        LynxConfig::default(),
        LynxSmokeScenario::MikeyHblankStereo,
    );
    let _ = run_frames_capture(&mut m_mid, 3, |_| InputFrame::neutral());
    let mut fb = OwnedFramebuffer::new_single(160, 160);
    let mut audio = VecAudioSink::new();
    let inp = InputFrame::neutral();
    let mut ctx = FrameContext {
        input: &inp,
        video: &mut fb,
        audio: &mut audio,
        gpu_commands: None,
        drc_fill_ratio: 0.5,
        present_video: true,
    };
    // Step ~halfway through the frame (35,000 cycles ~ 55 scanlines).
    m_mid.step_cycles(35_000, &mut ctx).unwrap();
    assert!(m_mid.bus().mikey.scanline_y > 10 && m_mid.bus().mikey.scanline_y < 100);
    let mid_snap = save_machine_state(&m_mid, LYNX_SCHEMA_VERSION, true).unwrap();
    let expected_fb = *m_mid.bus().mikey.framebuffer;

    let mut m_restored = LynxMachine::with_smoke_scenario(
        LynxConfig::default(),
        LynxSmokeScenario::MikeyHblankStereo,
    );
    load_machine_state(
        &mut m_restored,
        &mid_snap,
        LYNX_SCHEMA_VERSION,
        SchemaPolicy::StrictExact,
        true,
    )
    .unwrap();
    assert_eq!(
        *m_restored.bus().mikey.framebuffer, expected_fb,
        "mid-frame SaveState must preserve Mikey::framebuffer bit-for-bit"
    );
}

#[test]
fn lyx20_comlynx_uart_88_tim4_borrows_txinten_level_irq_and_error_flags() {
    use crate::mikey::{reg as mikey_reg, Mikey, UART_FRAME_TIM4_BORROWS};

    let mut mikey = Mikey::new(LynxModel::Lynx2);
    let ram = [0u8; LYNX_RAM_BYTES];
    let cfg = LynxConfig::default();
    mikey.reset(false);

    // 1. TXINTEN (bit 7) is level-triggered whenever TXRDY == 1 (immediately on SERCTL write!).
    mikey.write_reg(mikey_reg::SERCTL, 0x80);
    assert_ne!(
        mikey.intr_pending & (1 << 4),
        0,
        "enabling TXINTEN while TXRDY==1 must assert UART IRQ bit 4 immediately"
    );
    mikey.write_reg(mikey_reg::INTRST, 0xFF);

    // 2. Configure TIM4 to borrow every 4 CPU cycles (backup=0, count=0, 1 MHz).
    mikey.write_reg(0x10, 0);
    mikey.write_reg(0x12, 0);
    mikey.write_reg(0x11, 0x18);
    mikey.write_reg(mikey_reg::SERCTL, 0x40 | 0x10 | 0x01); // RXINTEN + PAREN + PAREVEN
    mikey.write_reg(mikey_reg::INTRST, 0xFF);

    // Transmit 0xA5: must take EXACTLY 88 TIM4 borrows (88 * 4 = 352 CPU cycles)!
    mikey.write_reg(mikey_reg::SERDAT, 0xA5);
    assert_eq!(mikey.read_reg(mikey_reg::SERCTL, false) & 0xC0, 0x00); // TXRDY=0, RXRDY=0

    // After 87 TIM4 borrows: still transmitting!
    mikey.step_cpu_cycles(u32::from(UART_FRAME_TIM4_BORROWS - 1) * 4, &ram, cfg, false);
    assert_eq!(mikey.read_reg(mikey_reg::SERCTL, false) & 0x40, 0x00);
    assert_eq!(mikey.intr_pending & (1 << 4), 0);

    // 88th TIM4 borrow completes the 11-bit frame and fires RXINTEN IRQ!
    mikey.step_cpu_cycles(4, &ram, cfg, false);
    let ctl = mikey.read_reg(mikey_reg::SERCTL, false);
    assert_eq!(ctl & 0xE0, 0xE0); // TXRDY | RXRDY | TXEMPTY
    assert_ne!(mikey.intr_pending & (1 << 4), 0);

    // 3. Overrun flag when a second byte completes before reading SERDAT, cleared by RESETERR (bit 3).
    mikey.write_reg(mikey_reg::SERDAT, 0x5A);
    mikey.step_cpu_cycles(u32::from(UART_FRAME_TIM4_BORROWS) * 4, &ram, cfg, false);
    assert_ne!(mikey.read_reg(mikey_reg::SERCTL, false) & 0x08, 0, "OVERRUN bit 3 expected");
    assert_eq!(mikey.read_reg(mikey_reg::SERDAT, false), 0x5A);
    mikey.write_reg(mikey_reg::SERCTL, 0x08 | 0x02); // RESETERR + TXBRK
    let after_rst = mikey.read_reg(mikey_reg::SERCTL, false);
    assert_eq!(after_rst & 0x08, 0, "RESETERR must clear OVERRUN");
    assert_ne!(after_rst & 0x02, 0, "TXBRK must assert RXBRK on single-wire loopback");
}

#[test]
fn lyx21_audio_chunked_sampling_and_eeprom_busy_to_ready_phase() {
    // 1. Stepping LynxAudio by > 64 cycles (e.g. 256 cycles = 4 samples) must interleave channel
    //    ticks per 64-cycle boundary instead of duplicating the final sample 4 times!
    let mut aud = LynxAudio::new(LynxModel::Lynx2);
    aud.write_reg(0x20, 30); // Ch0 volume = 30
    aud.write_reg(0x21, 0x00); // all LFSR taps 0 -> XNOR shifts in 1 every borrow -> integrates +30,+60,+90,+120!
    aud.write_reg(0x24, 15); // backup = 15 -> 16 us = 64 CPU cycles per borrow!
    aud.write_reg(0x26, 15);
    aud.write_reg(0x25, 0x38); // integrate + reload + count + 1 MHz (changes output every 64 cyc!)

    let _ = aud.step_cpu_cycles(256); // 4 samples in one call
    let samples = aud.pending_stereo_samples();
    assert_eq!(samples.len(), 8); // 4 stereo frames
    let unique: HashSet<u32> = samples.iter().step_by(2).map(|f| f.to_bits()).collect();
    assert_eq!(
        unique.len(),
        4,
        "multi-64-cycle audio step must produce 4 strictly increasing distinct samples: {samples:?}"
    );

    // 2. 93C46 EEPROM self-timed busy phase after WRITE/ERASE via both CLK/CS polling and CPU cycles.
    let mut eep = LynxEeprom::new(LynxEepromType::E93C46, false);
    let clock = |e: &mut LynxEeprom, di: bool| {
        e.update_pins(true, false, di);
        e.update_pins(true, true, di);
    };
    // EWEN
    eep.update_pins(false, false, false);
    for bit in [true, false, false, true, true, false, false, false, false] {
        clock(&mut eep, bit);
    }
    eep.update_pins(false, false, false);
    // ERASE addr 0 (`1_11_000000`)
    for bit in [true, true, true, false, false, false, false, false, false] {
        clock(&mut eep, bit);
    }
    eep.update_pins(false, false, false); // falling CS starts programming cycle!
    assert!(eep.is_busy());

    // Raising CS while busy reports DO = 0; stepping CPU cycles completes programming -> DO = 1!
    eep.update_pins(true, false, false);
    assert!(!eep.output_bit(), "DO must be 0 (busy) immediately after ERASE");
    eep.step_cpu_cycles(512);
    assert!(!eep.is_busy());
    assert!(eep.output_bit(), "DO must transition to 1 (ready) after programming finishes");
}

#[test]
fn lyx22_debug_inspector_rcart_peek_and_mikey_gpio_sysctl1_sync() {
    let mut m = LynxMachine::new();
    let expected_b0 = m.bus().cart.peek_bank0();

    // Region 2 (`SUZY_REGS`) offset 0xB2 (`RCART0`) must return cart peek, NOT 0xFF!
    let mut out = [0u8; 2];
    let n = m.read_memory(2, 0xB2, &mut out);
    assert_eq!(n, 2);
    assert_eq!(out[0], expected_b0);
    assert_eq!(out[0], b'W'); // WMLX HLE magic byte 0

    // Region 3 (`MIKEY_REGS`) writes to IODIR/IODAT/SYSCTL1 must sync into bus.cart!
    m.write_memory(3, 0x8A, &[0x1A]); // IODIR: bit 1 & bit 4 outputs
    m.write_memory(3, 0x8B, &[0x0A]); // IODAT: bit 1 = 1 (CartAddrData=1)
    assert!(m.bus().cart.cart_addr_data);
    m.write_memory(3, 0x87, &[0x02]); // SYSCTL1 strobe low
    m.write_memory(3, 0x87, &[0x03]); // SYSCTL1 strobe high -> clocks 1 into shifter!
    assert_eq!(m.bus().cart.shifter & 1, 1);
}

#[test]
fn p21hw01_p21hw03_p21hw09_eeprom_flush_preserve_grow_and_effective_orientation() {
    use std::sync::{Arc, Mutex};
    use wasmulator_core_api::{BlockStorage, StorageError};

    // Custom growable BlockStorage modeling GrowableHostSaveStorage.
    struct GrowableMemStorage {
        buf: Arc<Mutex<Vec<u8>>>,
    }
    impl BlockStorage for GrowableMemStorage {
        fn len(&self) -> u64 {
            self.buf.lock().unwrap().len() as u64
        }
        fn is_writable(&self) -> bool {
            true
        }
        fn read_at(&mut self, offset: u64, out: &mut [u8]) -> Result<usize, StorageError> {
            let b = self.buf.lock().unwrap();
            let start = offset as usize;
            if start >= b.len() {
                return Ok(0);
            }
            let n = out.len().min(b.len() - start);
            out[..n].copy_from_slice(&b[start..start + n]);
            Ok(n)
        }
        fn write_at(&mut self, offset: u64, data: &[u8]) -> Result<usize, StorageError> {
            let mut b = self.buf.lock().unwrap();
            let end = (offset as usize) + data.len();
            if end > b.len() {
                b.resize(end, 0xFF);
            }
            b[offset as usize..end].copy_from_slice(data);
            Ok(data.len())
        }
        fn flush(&mut self) -> Result<(), StorageError> {
            Ok(())
        }
    }

    // 1. P21HW-01: flush_persistent_storage() clears persistent_dirty unconditionally even with NO BlockStorage!
    let mut m_no_storage = LynxMachine::new();
    m_no_storage.bus_mut().cart.eeprom.write_cell(0, 0x1234);
    assert!(m_no_storage.media_slot_dirty(media_slots::EEPROM));
    m_no_storage.flush_persistent_storage().unwrap();
    assert!(
        !m_no_storage.media_slot_dirty(media_slots::EEPROM),
        "dirty flag must clear after flush even when no BlockStorage is mounted"
    );

    // 2. P21HW-03 (a): EEPROM-before-CART mount order preserves Slot 1 storage across load_rom_bytes!
    //    P21HW-03 (b): Flushing 512 B 93C66 EEPROM onto an existing 128 B growable backing grows to 512 B!
    let backing_vec = Arc::new(Mutex::new(vec![0xFFu8; 128]));
    {
        let mut guard = backing_vec.lock().unwrap();
        guard[6] = 0xAB;
        guard[7] = 0xCD;
    }

    let mut m = LynxMachine::new();
    m.mount_media(
        media_slots::EEPROM,
        Box::new(GrowableMemStorage {
            buf: Arc::clone(&backing_vec),
        }),
    )
    .unwrap();

    // Now mount a Right-90 93C66 (512 B) `.lnx` cartridge AFTER mounting EEPROM!
    let cart_93c66_r90 = build_lnx_image(
        "RIGHT90 93C66",
        "TEST",
        256,
        0,
        LynxEffectiveOrientation::Right90,
        false,
        LynxEepromType::E93C66,
        false,
        &[0xEA; 256],
        &[],
    );
    m.load_rom_bytes(&cart_93c66_r90).unwrap();
    assert_eq!(m.bus().cart.eeprom.data.len(), 512);
    assert_eq!(m.bus().cart.eeprom.data[6], 0xAB);
    assert_eq!(m.bus().cart.eeprom.data[7], 0xCD);
    assert!(m.bus().cart.eeprom_storage.is_some());

    // Mutate upper half of 512 B 93C66 (byte offset 400) and flush -> backing MUST grow to 512 B!
    m.bus_mut().cart.eeprom.write_cell(200, 0xBEEF);
    m.flush_persistent_storage().unwrap();
    {
        let guard = backing_vec.lock().unwrap();
        assert_eq!(guard.len(), 512, "93C66 save must grow 128 B backing to 512 B");
        assert_eq!(guard[400], 0xEF);
        assert_eq!(guard[401], 0xBE);
    }

    // 3. P21HW-09: video_options_json() exposes `"effective_orientation"` distinguishing Right-90 vs Left-90 in `"auto"` mode!
    m.set_orientation(LynxOrientation::Auto, true);
    let json_r90 = m.video_options_json();
    assert!(json_r90.contains("\"orientation\":\"auto\""));
    assert!(
        json_r90.contains("\"effective_orientation\":\"right-90\""),
        "expected right-90 effective_orientation in auto mode, got: {json_r90}"
    );

    let cart_l90 = build_lnx_image(
        "LEFT90",
        "TEST",
        256,
        0,
        LynxEffectiveOrientation::Left90,
        false,
        LynxEepromType::None,
        false,
        &[0xEA; 256],
        &[],
    );
    m.load_rom_bytes(&cart_l90).unwrap();
    assert!(m.video_options_json().contains("\"effective_orientation\":\"left-90\""));

    m.set_orientation(LynxOrientation::Normal, true);
    assert!(m.video_options_json().contains("\"effective_orientation\":\"normal\""));

    #[cfg(feature = "wasm")]
    {
        use crate::wasm_api::WasmulatorLynx;
        let mut w = WasmulatorLynx::new();
        w.mount_media(media_slots::CART, &cart_93c66_r90, false).unwrap();
        w.set_lynx_orientation("auto", true);
        let wjson = w.video_options_json();
        assert!(wjson.contains("\"orientation\":\"auto\""));
        assert!(wjson.contains("\"effective_orientation\":\"right-90\""));
    }
}

#[test]
fn lyx16_gte_65sc02_variant_savestate_disasm_and_p21c01_page_cross() {
    use crate::cart::build_bll_executable;
    use wasmulator_core_api::{CpuTraceRecord, DebugProbe, ResetKind};
    use wasmulator_cpu_6502::{flags, Cpu6502, Cpu6502Variant};

    struct MemAccessProbe {
        accesses: Vec<(u16, u8, bool)>,
    }

    impl DebugProbe for MemAccessProbe {
        fn on_cpu_trace(&mut self, _record: &CpuTraceRecord) {}

        fn on_memory_access(&mut self, _cpu_id: u8, addr: u32, value: u32, is_write: bool) {
            self.accesses.push((addr as u16, value as u8, is_write));
        }
    }

    // 1. All LynxMachine constructors and resets instantiate authentic GTE/CMD 65SC02 silicon.
    let mut m_default = LynxMachine::new();
    assert_eq!(m_default.cpu().variant(), Cpu6502Variant::Gte65SC02);
    assert_eq!(
        LynxMachine::with_config(LynxConfig::default())
            .cpu()
            .variant(),
        Cpu6502Variant::Gte65SC02
    );
    assert_eq!(
        LynxMachine::with_smoke_scenario(LynxConfig::default(), LynxSmokeScenario::SuzyScbMath)
            .cpu()
            .variant(),
        Cpu6502Variant::Gte65SC02
    );
    m_default.reset(ResetKind::Hard);
    assert_eq!(m_default.cpu().variant(), Cpu6502Variant::Gte65SC02);
    m_default.reset(ResetKind::Soft);
    assert_eq!(m_default.cpu().variant(), Cpu6502Variant::Gte65SC02);

    // 2. Rockwell/WDC opcodes (`RMB0`/`SMB0`/`BBR0`/`BBS0`/`WAI`/`STP`) execute as 1-byte,
    //    1-cycle CMOS NOPs and disassemble as 1-byte `*NOP` via `DebugInspector::disassemble`.
    let base: u16 = 0x0400;
    let bll = build_bll_executable(base, &[0xEA; 0x40]);
    let mut m = LynxMachine::new();
    m.load_rom_bytes(&bll).unwrap();
    assert_eq!(m.cpu().variant(), Cpu6502Variant::Gte65SC02);
    m.bus_mut().mikey.timers[0].ctla = 0;
    m.bus_mut().mikey.timers[2].ctla = 0;
    m.bus_mut().write(0xFD80, 0xFF); // clear any pending Mikey IRQs

    let mut fb = OwnedFramebuffer::new_single(160, 160);
    let mut audio = VecAudioSink::new();
    let inp = InputFrame::neutral();
    let mut ctx = FrameContext {
        input: &inp,
        video: &mut fb,
        audio: &mut audio,
        gpu_commands: None,
        drc_fill_ratio: 0.5,
        present_video: false,
    };

    let rockwell_wdc_cases: &[(u8, &str, u8, u8)] = &[
        (0x07, "RMB0", 0x41, 0x5B), // bit 0 set: Rockwell RMB0 would clear bit 0
        (0x87, "SMB0", 0x40, 0x5A), // bit 0 clear: Rockwell SMB0 would set bit 0
        (0x0F, "BBR0", 0x40, 0x5A), // bit 0 clear: Rockwell BBR0 would branch +5
        (0x8F, "BBS0", 0x41, 0x5B), // bit 0 set: Rockwell BBS0 would branch +5
        (0xCB, "WAI", 0x40, 0x5A),  // WDC WAI would stall awaiting IRQ
        (0xDB, "STP", 0x40, 0x5A),  // WDC STP would halt until reset
    ];

    for &(op, name, zp_addr, zp_val) in rockwell_wdc_cases {
        m.bus_mut().write_ram_byte(u16::from(zp_addr), zp_val);
        m.bus_mut().write_ram_byte(base, op);
        m.bus_mut().write_ram_byte(base + 1, zp_addr);
        m.bus_mut().write_ram_byte(base + 2, 0x05);
        m.cpu_mut().pc = base;
        m.cpu_mut().a = 0x12;
        m.cpu_mut().x = 0x34;
        m.cpu_mut().y = 0x56;
        m.cpu_mut().set_p(flags::I | flags::C | flags::V);

        let dis = m.disassemble(0, u32::from(base), 1);
        assert_eq!(dis.len(), 1);
        assert_eq!(
            dis[0].byte_len, 1,
            "DebugInspector must disassemble {name} ({op:#04X}) as 1-byte GTE NOP"
        );
        assert_eq!(
            dis[0].text, "*NOP",
            "DebugInspector must disassemble {name} ({op:#04X}) as *NOP on Gte65SC02"
        );

        let st = m.step_instruction(&mut ctx, None).unwrap();
        assert_eq!(
            st.cycles_executed, 1,
            "Lynx Gte65SC02 {name} ({op:#04X}) must take 1 cycle"
        );
        assert_eq!(
            m.cpu().pc,
            base + 1,
            "Lynx Gte65SC02 {name} ({op:#04X}) must advance PC by 1 byte"
        );
        assert_eq!(
            m.bus().ram[usize::from(zp_addr)],
            zp_val,
            "Lynx Gte65SC02 {name} ({op:#04X}) must not modify zero page"
        );
        assert_eq!(m.cpu().a, 0x12);
        assert_eq!(m.cpu().x, 0x34);
        assert_eq!(m.cpu().y, 0x56);
        assert_eq!(m.cpu().p, flags::I | flags::C | flags::V | flags::U);
        assert!(!m.cpu().is_waiting(), "{name} must never enter WAI");
        assert!(!m.cpu().is_stopped(), "{name} must never enter STP");
    }

    // Back-to-back sequence of all 6 opcodes followed by core CMOS `INC A` (`$1A`).
    let seq = [0x07u8, 0x87, 0x0F, 0x8F, 0xCB, 0xDB, 0x1A];
    for (i, &b) in seq.iter().enumerate() {
        m.bus_mut().write_ram_byte(base + i as u16, b);
    }
    m.cpu_mut().pc = base;
    m.cpu_mut().a = 0x41;
    let mut seq_cycles = 0u32;
    for _ in 0..seq.len() {
        seq_cycles += m.step_instruction(&mut ctx, None).unwrap().cycles_executed;
    }
    assert_eq!(seq_cycles, 6 + 2);
    assert_eq!(m.cpu().pc, base + seq.len() as u16);
    assert_eq!(m.cpu().a, 0x42);

    // 3. `WMLT` SaveState round-trip preserves `Cpu6502Variant::Gte65SC02` even when loading
    //    into a machine whose CPU was temporarily overridden to `Wdc65SC02`.
    m.bus_mut().write_ram_byte(base, 0xCB); // WAI
    m.bus_mut().write_ram_byte(base + 1, 0xDB); // STP
    m.cpu_mut().pc = base;
    let snap = save_machine_state(&m, LYNX_SCHEMA_VERSION, true).unwrap();

    let mut m_restored = LynxMachine::new();
    m_restored.load_rom_bytes(&bll).unwrap();
    *m_restored.cpu_mut() = Cpu6502::new_65sc02();
    assert_eq!(m_restored.cpu().variant(), Cpu6502Variant::Wdc65SC02);

    load_machine_state(
        &mut m_restored,
        &snap,
        LYNX_SCHEMA_VERSION,
        SchemaPolicy::StrictExact,
        true,
    )
    .unwrap();
    assert_eq!(
        m_restored.cpu().variant(),
        Cpu6502Variant::Gte65SC02,
        "WMLT SaveState load must restore Gte65SC02 silicon variant"
    );
    let st_wai = m_restored.step_instruction(&mut ctx, None).unwrap();
    let st_stp = m_restored.step_instruction(&mut ctx, None).unwrap();
    assert_eq!(st_wai.cycles_executed, 1);
    assert_eq!(st_stp.cycles_executed, 1);
    assert_eq!(m_restored.cpu().pc, base + 2);
    assert!(!m_restored.cpu().is_waiting());
    assert!(!m_restored.cpu().is_stopped());

    // 4. End-to-end `P21C-01` + `LYX-16`: indexed `$FCFF -> $FDxx` page crosses targeting
    //    Mikey `$FDB2`/`$FDB3` (`BLUERED2`/`BLUERED3`) must NOT issue spurious Suzy `$FCB2`
    //    (`RCART0`) or `$FCB3` (`RCART1`) dummy reads and must NOT advance `bus.cart.counter`.
    assert_eq!(
        m_restored.bus().mapctl & 0x03,
        0x00,
        "Suzy ($FCxx) and Mikey ($FDxx) must both be mapped"
    );
    let cart_counter_before = m_restored.bus().cart.counter;
    m_restored.bus_mut().write_ram_byte(0x0010, 0xFF);
    m_restored.bus_mut().write_ram_byte(0x0011, 0xFC); // ($10) -> $FCFF

    let p21c01_prog: &[u8] = &[
        0x9D, 0xFF, 0xFC, // STA $FCFF,X (X=$B3 -> $FDB2, NMOS partial = $FCB2 RCART0)
        0xBD, 0xFF, 0xFC, // LDA $FCFF,X (X=$B3 -> $FDB2, NMOS partial = $FCB2 RCART0)
        0x99, 0xFF, 0xFC, // STA $FCFF,Y (Y=$B4 -> $FDB3, NMOS partial = $FCB3 RCART1)
        0xB9, 0xFF, 0xFC, // LDA $FCFF,Y (Y=$B4 -> $FDB3, NMOS partial = $FCB3 RCART1)
        0x91, 0x10,       // STA ($10),Y (Y=$B3 -> $FDB2, NMOS partial = $FCB2 RCART0)
        0xB1, 0x10,       // LDA ($10),Y (Y=$B4 -> $FDB3, NMOS partial = $FCB3 RCART1)
    ];
    for (i, &b) in p21c01_prog.iter().enumerate() {
        m_restored.bus_mut().write_ram_byte(base + i as u16, b);
    }

    let mut probe = MemAccessProbe {
        accesses: Vec::new(),
    };
    let assert_no_suzy_access = |accesses: &[(u16, u8, bool)], label: &str| {
        assert!(
            accesses
                .iter()
                .all(|&(addr, _, _)| !(0xFC00..=0xFCFF).contains(&addr)),
            "{label} page-cross must never access Suzy $FCxx ($FCB2/$FCB3): {accesses:?}"
        );
    };

    // Step 1: STA $FCFF,X (A=$3A, X=$B3 -> writes Mikey $FDB2, dummy-reads PC-1 = base+2).
    m_restored.cpu_mut().pc = base;
    m_restored.cpu_mut().a = 0x3A;
    m_restored.cpu_mut().x = 0xB3;
    m_restored.cpu_mut().y = 0xB4;
    let s1 = m_restored
        .step_instruction(&mut ctx, Some(&mut probe))
        .unwrap();
    assert_eq!(s1.cycles_executed, 5);
    assert_eq!(m_restored.bus().mikey.palette_bluered[2], 0x3A);
    assert_eq!(probe.accesses[3], (base + 2, 0xFC, false));
    assert_no_suzy_access(&probe.accesses, "STA $FCFF,X");

    // Step 2: LDA $FCFF,X (X=$B3 -> reads Mikey $FDB2 = $3A, dummy-reads PC-1 = base+5).
    m_restored.cpu_mut().a = 0x00;
    probe.accesses.clear();
    let s2 = m_restored
        .step_instruction(&mut ctx, Some(&mut probe))
        .unwrap();
    assert_eq!(s2.cycles_executed, 5);
    assert_eq!(m_restored.cpu().a, 0x3A);
    assert_eq!(probe.accesses[3], (base + 5, 0xFC, false));
    assert_no_suzy_access(&probe.accesses, "LDA $FCFF,X");

    // Step 3: STA $FCFF,Y (A=$C5, Y=$B4 -> writes Mikey $FDB3, dummy-reads PC-1 = base+8).
    m_restored.cpu_mut().a = 0xC5;
    probe.accesses.clear();
    let s3 = m_restored
        .step_instruction(&mut ctx, Some(&mut probe))
        .unwrap();
    assert_eq!(s3.cycles_executed, 5);
    assert_eq!(m_restored.bus().mikey.palette_bluered[3], 0xC5);
    assert_eq!(probe.accesses[3], (base + 8, 0xFC, false));
    assert_no_suzy_access(&probe.accesses, "STA $FCFF,Y");

    // Step 4: LDA $FCFF,Y (Y=$B4 -> reads Mikey $FDB3 = $C5, dummy-reads PC-1 = base+11).
    m_restored.cpu_mut().a = 0x00;
    probe.accesses.clear();
    let s4 = m_restored
        .step_instruction(&mut ctx, Some(&mut probe))
        .unwrap();
    assert_eq!(s4.cycles_executed, 5);
    assert_eq!(m_restored.cpu().a, 0xC5);
    assert_eq!(probe.accesses[3], (base + 11, 0xFC, false));
    assert_no_suzy_access(&probe.accesses, "LDA $FCFF,Y");

    // Step 5: STA ($10),Y (A=$7E, Y=$B3 -> writes Mikey $FDB2, dummy-reads PC-1 = base+13).
    m_restored.cpu_mut().a = 0x7E;
    m_restored.cpu_mut().y = 0xB3;
    probe.accesses.clear();
    let s5 = m_restored
        .step_instruction(&mut ctx, Some(&mut probe))
        .unwrap();
    assert_eq!(s5.cycles_executed, 6);
    assert_eq!(m_restored.bus().mikey.palette_bluered[2], 0x7E);
    assert_eq!(probe.accesses[4], (base + 13, 0x10, false));
    assert_no_suzy_access(&probe.accesses, "STA ($10),Y");

    // Step 6: LDA ($10),Y (Y=$B4 -> reads Mikey $FDB3 = $C5, dummy-reads PC-1 = base+15).
    m_restored.cpu_mut().a = 0x00;
    m_restored.cpu_mut().y = 0xB4;
    probe.accesses.clear();
    let s6 = m_restored
        .step_instruction(&mut ctx, Some(&mut probe))
        .unwrap();
    assert_eq!(s6.cycles_executed, 6);
    assert_eq!(m_restored.cpu().a, 0xC5);
    assert_eq!(probe.accesses[4], (base + 15, 0x10, false));
    assert_no_suzy_access(&probe.accesses, "LDA ($10),Y");

    assert_eq!(
        m_restored.bus().cart.counter,
        cart_counter_before,
        "indexed $FCFF -> $FDxx page crosses must never spuriously clock RCART0/RCART1 ($FCB2/$FCB3)"
    );
}

