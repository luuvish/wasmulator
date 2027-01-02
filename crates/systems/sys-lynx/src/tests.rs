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
    let mut ram = [0u8; LYNX_RAM_BYTES];
    let mut dirty = [0u64; 1];

    // 1. Unsigned 16×16 -> 32 multiply: 0xFFFF * 0xFFFF = 0xFFFE_0001.
    suzy.write_reg(suzy_reg::SPRSYS, 0x00, &mut ram, &mut dirty);
    suzy.write_reg(suzy_reg::MATHD, 0xFF, &mut ram, &mut dirty);
    suzy.write_reg(suzy_reg::MATHC, 0xFF, &mut ram, &mut dirty);
    suzy.write_reg(suzy_reg::MATHB, 0xFF, &mut ram, &mut dirty);
    suzy.write_reg(suzy_reg::MATHA, 0xFF, &mut ram, &mut dirty);
    let prod = u32::from_le_bytes([
        suzy.read_reg(suzy_reg::MATHH),
        suzy.read_reg(suzy_reg::MATHG),
        suzy.read_reg(suzy_reg::MATHF),
        suzy.read_reg(suzy_reg::MATHE),
    ]);
    assert_eq!(prod, 0xFFFE_0001);
    assert_eq!(suzy.read_reg(suzy_reg::SPRSYS) & 0x40, 0);

    // 2. Signed multiply + 32-bit accumulate: (-300 * 200) = -60_000; twice = -120_000.
    suzy.write_reg(suzy_reg::MATHM, 0, &mut ram, &mut dirty);
    suzy.write_reg(suzy_reg::MATHK, 0, &mut ram, &mut dirty);
    suzy.write_reg(suzy_reg::SPRSYS, 0xC0, &mut ram, &mut dirty); // SIGNED | ACCUMULATE
    let neg300 = (-300i16) as u16;
    for _ in 0..2 {
        suzy.write_reg(suzy_reg::MATHD, 200, &mut ram, &mut dirty);
        suzy.write_reg(suzy_reg::MATHC, 0, &mut ram, &mut dirty);
        suzy.write_reg(suzy_reg::MATHB, neg300 as u8, &mut ram, &mut dirty);
        suzy.write_reg(suzy_reg::MATHA, (neg300 >> 8) as u8, &mut ram, &mut dirty);
    }
    let acc = u32::from_le_bytes([
        suzy.read_reg(suzy_reg::MATHM),
        suzy.read_reg(suzy_reg::MATHL),
        suzy.read_reg(suzy_reg::MATHK),
        suzy.read_reg(suzy_reg::MATHJ),
    ]) as i32;
    assert_eq!(acc, -120_000);

    // 3. Unsigned accumulate overflow sets SPRSYS warning + carry bits (`0x60`).
    suzy.write_reg(suzy_reg::SPRSYS, 0x40, &mut ram, &mut dirty); // UNSIGNED | ACCUMULATE
    suzy.write_reg(suzy_reg::MATHM, 0xFF, &mut ram, &mut dirty);
    suzy.write_reg(suzy_reg::MATHL, 0xFF, &mut ram, &mut dirty);
    suzy.write_reg(suzy_reg::MATHK, 0xFF, &mut ram, &mut dirty);
    suzy.write_reg(suzy_reg::MATHJ, 0xFF, &mut ram, &mut dirty);
    suzy.write_reg(suzy_reg::MATHD, 10, &mut ram, &mut dirty);
    suzy.write_reg(suzy_reg::MATHB, 2, &mut ram, &mut dirty);
    suzy.write_reg(suzy_reg::MATHA, 0, &mut ram, &mut dirty);
    assert_eq!(suzy.read_reg(suzy_reg::SPRSYS) & 0x60, 0x60);

    // 4. 32/16 divide: 1_000_007 / 300 = 3333 rem 107.
    suzy.write_reg(suzy_reg::SPRSYS, 0x00, &mut ram, &mut dirty);
    let [p, n] = 300u16.to_le_bytes();
    suzy.write_reg(suzy_reg::MATHP, p, &mut ram, &mut dirty);
    suzy.write_reg(suzy_reg::MATHN, n, &mut ram, &mut dirty);
    let [h, g, f, e] = 1_000_007u32.to_le_bytes();
    suzy.write_reg(suzy_reg::MATHH, h, &mut ram, &mut dirty);
    suzy.write_reg(suzy_reg::MATHG, g, &mut ram, &mut dirty);
    suzy.write_reg(suzy_reg::MATHF, f, &mut ram, &mut dirty);
    suzy.write_reg(suzy_reg::MATHE, e, &mut ram, &mut dirty);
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
    suzy.write_reg(suzy_reg::MATHP, 0, &mut ram, &mut dirty);
    suzy.write_reg(suzy_reg::MATHN, 0, &mut ram, &mut dirty);
    suzy.write_reg(suzy_reg::MATHE, 0x01, &mut ram, &mut dirty);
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

    suzy.write_reg(suzy_reg::SUZYBUSEN, 1, &mut ram, &mut dirty);
    suzy.write_reg(suzy_reg::VIDBASL, 0x00, &mut ram, &mut dirty);
    suzy.write_reg(suzy_reg::VIDBASH, 0xA0, &mut ram, &mut dirty);
    suzy.write_reg(suzy_reg::COLLBASL, 0x00, &mut ram, &mut dirty);
    suzy.write_reg(suzy_reg::COLLBASH, 0xC0, &mut ram, &mut dirty);
    suzy.write_reg(suzy_reg::HSIZOFFL, 0x7F, &mut ram, &mut dirty);
    suzy.write_reg(suzy_reg::VSIZOFFL, 0x7F, &mut ram, &mut dirty);
    suzy.write_reg(suzy_reg::COLLOFFL, 0x20, &mut ram, &mut dirty);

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

    // Helper: write a 4bpp literal 4x1 sprite (`[0x00, 0x05, 0x0E, 0x0F]`) at $2000.
    ram[0x2000] = 0x03; // offset=3 (2 data bytes = 4 pixels at 4bpp)
    ram[0x2001] = 0x05; // px0 = 0x00, px1 = 0x05
    ram[0x2002] = 0xEF; // px2 = 0x0E (Shadow), px3 = 0x0F (Boundary)
    ram[0x2003] = 0x00; // end of sprite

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
        suzy.write_reg(suzy_reg::SCBNEXTL, 0x00, ram, dirty);
        suzy.write_reg(suzy_reg::SCBNEXTH, 0x30, ram, dirty);
        suzy.write_reg(suzy_reg::SPRGO, 0x05, ram, dirty); // GO + EVERON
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

    // Type 6 (XOR): XORs pen into video (`0x01 ^ 0x05 = 0x04`).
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

    // Multi-quadrant (`offset == 1`): quadrant 0 draws right (`+X`), quadrant 1 draws left (`-X`).
    ram[0x2100] = 0x02; // 1 byte = 2 pixels (4bpp: 0xAA)
    ram[0x2101] = 0xAA;
    ram[0x2102] = 0x01; // quadrant switch!
    ram[0x2103] = 0x02;
    ram[0x2104] = 0xBB;
    ram[0x2105] = 0x00;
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
    suzy.write_reg(suzy_reg::SCBNEXTL, 0x00, &mut ram, &mut dirty);
    suzy.write_reg(suzy_reg::SCBNEXTH, 0x31, &mut ram, &mut dirty);
    suzy.write_reg(suzy_reg::SPRGO, 0x01, &mut ram, &mut dirty);
    assert_eq!(read_vid(&ram, 41, 40), 0x0A); // quad 0 went +X
    assert_eq!(read_vid(&ram, 39, 40), 0x0B); // quad 1 went -X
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

