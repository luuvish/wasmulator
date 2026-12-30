// SPDX-License-Identifier: MIT
//! Real open-source Mega Drive / Genesis hardware test ROM integration suite.
//!
//! All referenced ROMs are strictly permissively licensed (MIT / Zlib) and stored in
//! git-ignored `local/test-suites/md/`. Every test gracefully skips when a ROM is not
//! cached locally so `cargo test -p wasmulator-md --release` works both offline and
//! after fetching the pinned open-source suites.

use std::collections::HashSet;
use std::fs;
use std::path::PathBuf;

use wasmulator_core_api::{
    button_bits, FrameContext, InputFrame, Machine, NullAudioSink, OwnedFramebuffer, VecAudioSink,
};
use wasmulator_md::{MdMachine, MD_SCHEMA_VERSION};
use wasmulator_runtime_common::{
    load_machine_state, save_machine_state, sha256, RewindBuffer, RewindConfig, SchemaPolicy,
};

fn md_suite_rom(rel: &str) -> Option<Vec<u8>> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../local/test-suites/md")
        .join(rel);
    fs::read(path).ok()
}

fn step_frames(
    machine: &mut MdMachine,
    count: usize,
    input: InputFrame,
    capture_audio: bool,
) -> (OwnedFramebuffer, Vec<f32>) {
    let mut fb = OwnedFramebuffer::new_single(320, 480);
    let mut audio =
        VecAudioSink::with_capacity_frames(if capture_audio { count * 1024 } else { 0 });
    let mut null_audio = NullAudioSink::new();
    for i in 0..count {
        fb.begin_frame();
        let present = i + 1 == count;
        if capture_audio {
            let mut ctx =
                FrameContext::new(&input, &mut fb, &mut audio).with_present_video(present);
            machine.run_frame(&mut ctx).expect("run_frame succeeds");
        } else {
            let mut ctx =
                FrameContext::new(&input, &mut fb, &mut null_audio).with_present_video(present);
            machine.run_frame(&mut ctx).expect("run_frame succeeds");
        }
    }
    (fb, audio.samples().to_vec())
}

fn assert_savestate_split_and_rewind_determinism(rom: &[u8], total_frames: usize) {
    let split = total_frames / 2;
    let rewind_back = (total_frames / 4).max(4);
    let input = InputFrame::neutral();

    // 1. SaveState split-run determinism
    let mut m_full = MdMachine::new();
    m_full.load_cartridge_bytes(rom).unwrap();
    let (fb_full, _) = step_frames(&mut m_full, total_frames, input, false);
    let hash_full = sha256(fb_full.buffer(0).unwrap());
    let st_full = save_machine_state(&m_full, MD_SCHEMA_VERSION, false).unwrap();

    let mut m_half = MdMachine::new();
    m_half.load_cartridge_bytes(rom).unwrap();
    let _ = step_frames(&mut m_half, split, input, false);
    let snap = save_machine_state(&m_half, MD_SCHEMA_VERSION, true).unwrap();

    let mut m_resumed = MdMachine::new();
    m_resumed.load_cartridge_bytes(rom).unwrap();
    load_machine_state(
        &mut m_resumed,
        &snap,
        MD_SCHEMA_VERSION,
        SchemaPolicy::StrictExact,
        true,
    )
    .unwrap();
    let (fb_split, _) = step_frames(&mut m_resumed, total_frames - split, input, false);
    let hash_split = sha256(fb_split.buffer(0).unwrap());
    let st_split = save_machine_state(&m_resumed, MD_SCHEMA_VERSION, false).unwrap();

    assert_eq!(hash_full, hash_split, "SaveState split-run video mismatch");
    assert_eq!(
        sha256(&st_full),
        sha256(&st_split),
        "SaveState split-run guest state mismatch"
    );

    // 2. Rewind round-trip determinism
    let mut m_rw = MdMachine::new();
    m_rw.load_cartridge_bytes(rom).unwrap();
    let mut fb_rw = OwnedFramebuffer::new_single(320, 480);
    let mut null_audio = NullAudioSink::new();
    let mut rewind = RewindBuffer::new(RewindConfig {
        enabled: true,
        stride: 1,
        max_bytes: 16 * 1024 * 1024,
        schema_version: MD_SCHEMA_VERSION,
    });
    rewind.record_machine_frame(&mut m_rw, 0, input).unwrap();
    for f in 0..total_frames {
        fb_rw.begin_frame();
        let mut ctx = FrameContext::new(&input, &mut fb_rw, &mut null_audio)
            .with_present_video(f + 1 == total_frames);
        m_rw.run_frame(&mut ctx).unwrap();
        rewind
            .record_machine_frame(&mut m_rw, (f + 1) as u64, input)
            .unwrap();
    }
    let ref_hash = sha256(fb_rw.buffer(0).unwrap());
    let landed = rewind
        .rewind_frames(rewind_back, &mut m_rw, &mut fb_rw)
        .unwrap();
    assert_eq!(landed, (total_frames - rewind_back) as u64);
    let (fb_rep, _) = step_frames(&mut m_rw, rewind_back, input, false);
    assert_eq!(
        ref_hash,
        sha256(fb_rep.buffer(0).unwrap()),
        "Rewind round-trip video mismatch"
    );
}

#[test]
fn real_rom_megadoctor_hardware_diagnostics_and_determinism() {
    let Some(rom) = md_suite_rom("megadoctor/megadoctor.md") else {
        return;
    };
    let mut machine = MdMachine::new();
    machine.load_cartridge_bytes(&rom).unwrap();
    let (fb60, _) = step_frames(&mut machine, 60, InputFrame::neutral(), false);
    let hash60 = sha256(fb60.buffer(0).unwrap());

    // MegaDoctor uploads a Z80 test program that writes [0x11, 0x22, 0x33, 0x44] to Z80 RAM $0100.
    assert_eq!(
        &machine.bus().z80_ram[0x0100..0x0104],
        &[0x11, 0x22, 0x33, 0x44],
        "MegaDoctor Z80 execution test must write 11 22 33 44 to Z80 RAM $0100"
    );

    // Bouncing sprite demo must animate smoothly over the next 60 frames.
    let (fb120, _) = step_frames(&mut machine, 60, InputFrame::neutral(), false);
    assert_ne!(
        hash60,
        sha256(fb120.buffer(0).unwrap()),
        "MegaDoctor bouncing sprite must animate across frames"
    );

    assert_savestate_split_and_rewind_determinism(&rom, 40);
}

#[test]
fn real_rom_stereo_test_ym2612_echo_dac_panning_and_determinism() {
    let Some(rom) = md_suite_rom("stereo-test/stereo-test.bin") else {
        return;
    };
    let mut machine = MdMachine::new();
    machine.load_cartridge_bytes(&rom).unwrap();

    // Warmup 30 frames (idle silence after DAC ladder DC settling)
    let _ = step_frames(&mut machine, 30, InputFrame::neutral(), false);

    let channel_rms = |samples: &[f32]| -> (f32, f32, f32) {
        let mut sl = 0.0f64;
        let mut sr = 0.0f64;
        let mut pk = 0.0f32;
        let mut n = 0usize;
        for pair in samples.chunks_exact(2) {
            sl += f64::from(pair[0]) * f64::from(pair[0]);
            sr += f64::from(pair[1]) * f64::from(pair[1]);
            pk = pk.max(pair[0].abs()).max(pair[1].abs());
            n += 1;
        }
        let n_f = (n.max(1)) as f64;
        ((sl / n_f).sqrt() as f32, (sr / n_f).sqrt() as f32, pk)
    };

    // Press A -> LEFT channel only
    let mut btn_a = InputFrame::neutral();
    btn_a.pad_buttons[0] = button_bits::A;
    let (_, mut pcm_l) = step_frames(&mut machine, 8, btn_a, true);
    let (_, tail_l) = step_frames(&mut machine, 32, InputFrame::neutral(), true);
    pcm_l.extend_from_slice(&tail_l);
    let (rms_ll, rms_lr, pk_l) = channel_rms(&pcm_l);
    assert!(rms_ll > 0.015, "A=LEFT must produce left audio ({rms_ll})");
    assert!(
        rms_lr < 0.0005,
        "A=LEFT must keep right channel silent ({rms_lr})"
    );
    assert!(pk_l < 0.95, "no audio clipping ({pk_l})");

    // Press B -> CENTER (both channels balanced)
    let mut btn_b = InputFrame::neutral();
    btn_b.pad_buttons[0] = button_bits::B;
    let (_, mut pcm_c) = step_frames(&mut machine, 8, btn_b, true);
    let (_, tail_c) = step_frames(&mut machine, 32, InputFrame::neutral(), true);
    pcm_c.extend_from_slice(&tail_c);
    let (rms_cl, rms_cr, _) = channel_rms(&pcm_c);
    assert!(rms_cl > 0.015 && rms_cr > 0.015, "B=CENTER both active");
    assert!(
        (rms_cl - rms_cr).abs() < 0.002,
        "B=CENTER must be balanced (L={rms_cl}, R={rms_cr})"
    );

    // Press C (`button_bits::R`) -> RIGHT channel only
    let mut btn_c = InputFrame::neutral();
    btn_c.pad_buttons[0] = button_bits::R;
    let (_, mut pcm_r) = step_frames(&mut machine, 8, btn_c, true);
    let (_, tail_r) = step_frames(&mut machine, 32, InputFrame::neutral(), true);
    pcm_r.extend_from_slice(&tail_r);
    let (rms_rl, rms_rr, _) = channel_rms(&pcm_r);
    assert!(
        rms_rr > 0.015,
        "C=RIGHT must produce right audio ({rms_rr})"
    );
    assert!(
        rms_rl < 0.0005,
        "C=RIGHT must keep left channel silent ({rms_rl})"
    );

    assert_savestate_split_and_rewind_determinism(&rom, 40);
}

#[test]
fn real_roms_svpdev_comm_gfx_speed_and_mem_reader() {
    // 1. SVP_tests: BASIC SVP COMM TEST -> OK (DRAM[0x300000] == 0xFFAA, XST == 0x1010)
    if let Some(rom) = md_suite_rom("svpdev/svp_tests.bin") {
        let mut machine = MdMachine::new();
        machine.load_cartridge_bytes(&rom).unwrap();
        let _ = step_frames(&mut machine, 30, InputFrame::neutral(), false);
        let svp = machine
            .bus()
            .cart
            .as_ref()
            .unwrap()
            .svp
            .as_ref()
            .expect("SVP auto-detected");
        assert_eq!(
            svp.read_dram16(0),
            0xFFAA,
            "SVP_tests BASIC SVP COMM TEST must write 0xFFAA to DRAM[0x300000]"
        );
        assert_eq!(svp.xst, 0x1010, "SVP_tests XST confirmation must be 0x1010");
        assert_savestate_split_and_rewind_determinism(&rom, 24);
    }

    // 2. SVP_basic_gfx: 64x64 solid colored tile square via SVP DRAM -> VDP DMA (0 missing px!)
    if let Some(rom) = md_suite_rom("svpdev/svp_basic_gfx.bin") {
        let mut machine = MdMachine::new();
        machine.load_cartridge_bytes(&rom).unwrap();
        let (fb10, _) = step_frames(&mut machine, 10, InputFrame::neutral(), false);
        let px = fb10.buffer(0).unwrap();
        // Verify bottom-right pixel of the 64x64 SVP square (x=191, y=95) matches center (x=160, y=64)
        // and is non-black — proving zero 1-word DMA notch!
        let center_off = (64 * 320 + 160) * 4;
        let corner_off = (95 * 320 + 191) * 4;
        let center_rgb = &px[center_off..center_off + 3];
        let corner_rgb = &px[corner_off..corner_off + 3];
        assert_ne!(center_rgb, &[0, 0, 0], "SVP square must be colored");
        assert_eq!(
            center_rgb, corner_rgb,
            "SVP 64x64 square bottom-right corner must have zero missing pixels"
        );
        assert_savestate_split_and_rewind_determinism(&rom, 24);
    }

    // 3. SVP_speed_test: IRAM copy via `((r0))` and execution from IRAM (press B)
    if let Some(rom) = md_suite_rom("svpdev/svp_speed_test.bin") {
        let mut machine = MdMachine::new();
        machine.load_cartridge_bytes(&rom).unwrap();
        let _ = step_frames(&mut machine, 20, InputFrame::neutral(), false);
        let mut btn_b = InputFrame::neutral();
        btn_b.pad_buttons[0] = button_bits::B;
        let _ = step_frames(&mut machine, 10, btn_b, false);
        let _ = step_frames(&mut machine, 40, InputFrame::neutral(), false);
        let svp = machine.bus().cart.as_ref().unwrap().svp.as_ref().unwrap();
        let iter_lo = u32::from(svp.read_dram16(0));
        let iter_hi = u32::from(svp.read_dram16(2));
        let total = (iter_hi << 16) | iter_lo;
        assert!(
            total > 100_000,
            "SVP_speed_test IRAM loop must execute >100k iterations (got 0x{total:08X})"
        );
    }

    // 4. SVP_mem_reader: paging RIGHT dumps ROM words `0xDEAD 0xBEEF` at 0xFFFA..0xFFFF
    if let Some(rom) = md_suite_rom("svpdev/svp_mem_reader.bin") {
        let mut machine = MdMachine::new();
        machine.load_cartridge_bytes(&rom).unwrap();
        let _ = step_frames(&mut machine, 20, InputFrame::neutral(), false);
        let mut right = InputFrame::neutral();
        right.pad_buttons[0] = button_bits::RIGHT;
        for _ in 0..14 {
            let _ = step_frames(&mut machine, 4, right, false);
            let _ = step_frames(&mut machine, 4, InputFrame::neutral(), false);
        }
        let _ = step_frames(&mut machine, 10, InputFrame::neutral(), false);
        let svp = machine.bus().cart.as_ref().unwrap().svp.as_ref().unwrap();
        // Last 6 words of page 0xFF66..0xFFFF (`index 148..153`, DRAM word 148..153) are DEAD BEEF x3
        assert_eq!(svp.read_dram16(148 * 2), 0xDEAD);
        assert_eq!(svp.read_dram16(149 * 2), 0xBEEF);
    }
}

#[test]
fn real_roms_sgdk_vdp_shadow_highlight_hint_linescroll_joy_and_multitasking() {
    // 1. VDP Shadow & Highlight mode: verifies shadow, normal, and highlight DAC levels render
    if let Some(rom) = md_suite_rom("sgdk-samples/hilight-shadow.bin") {
        let mut machine = MdMachine::new();
        machine.load_cartridge_bytes(&rom).unwrap();
        let (fb, _) = step_frames(&mut machine, 60, InputFrame::neutral(), false);
        assert!(machine.bus().vdp.is_shadow_highlight());
        let unique_colors: HashSet<[u8; 3]> = fb
            .buffer(0)
            .unwrap()
            .chunks_exact(4)
            .map(|p| [p[0], p[1], p[2]])
            .collect();
        assert!(
            unique_colors.len() >= 10,
            "hilight-shadow must render shadow/normal/highlight palette tiers (got {} colors)",
            unique_colors.len()
        );
        assert_savestate_split_and_rewind_determinism(&rom, 40);
    }

    // 2. VDP H-INT raster vertical scaling (`hint-scaling.bin`)
    if let Some(rom) = md_suite_rom("sgdk-samples/hint-scaling.bin") {
        let mut machine = MdMachine::new();
        machine.load_cartridge_bytes(&rom).unwrap();
        let (fb30, _) = step_frames(&mut machine, 30, InputFrame::neutral(), false);
        let (fb60, _) = step_frames(&mut machine, 30, InputFrame::neutral(), false);
        assert_ne!(
            sha256(fb30.buffer(0).unwrap()),
            sha256(fb60.buffer(0).unwrap()),
            "H-INT scaling demo must animate smoothly across frames"
        );
    }

    // 3. VDP per-line H-scroll (`linescroll.bin`) responds to RIGHT D-Pad input
    if let Some(rom) = md_suite_rom("sgdk-samples/linescroll.bin") {
        let mut m_idle = MdMachine::new();
        m_idle.load_cartridge_bytes(&rom).unwrap();
        let (fb_idle, _) = step_frames(&mut m_idle, 90, InputFrame::neutral(), false);

        let mut m_move = MdMachine::new();
        m_move.load_cartridge_bytes(&rom).unwrap();
        let _ = step_frames(&mut m_move, 40, InputFrame::neutral(), false);
        let mut right = InputFrame::neutral();
        right.pad_buttons[0] = button_bits::RIGHT;
        let (fb_move, _) = step_frames(&mut m_move, 50, right, false);

        assert_ne!(
            sha256(fb_idle.buffer(0).unwrap()),
            sha256(fb_move.buffer(0).unwrap()),
            "linescroll must scroll floor when RIGHT is pressed"
        );
    }

    // 4. 3-button vs 6-button controller test (`joy-test.bin`)
    if let Some(rom) = md_suite_rom("sgdk-samples/joy-test.bin") {
        let mut m6 = MdMachine::new();
        m6.set_pad_mode(true);
        m6.load_cartridge_bytes(&rom).unwrap();
        let mut pressed = InputFrame::neutral();
        pressed.pad_buttons[0] = button_bits::A | button_bits::X | button_bits::Z;
        let (fb6, _) = step_frames(&mut m6, 40, pressed, false);

        let mut m3 = MdMachine::new();
        m3.set_pad_mode(false);
        m3.load_cartridge_bytes(&rom).unwrap();
        let (fb3, _) = step_frames(&mut m3, 40, pressed, false);

        assert_ne!(
            sha256(fb6.buffer(0).unwrap()),
            sha256(fb3.buffer(0).unwrap()),
            "joy-test must visually distinguish 6-button vs 3-button pads"
        );
    }

    // 5. 68000 User/Supervisor multitasking + VINT preemption (`multitasking.bin`)
    if let Some(rom) = md_suite_rom("sgdk-samples/multitasking.bin") {
        let mut machine = MdMachine::new();
        machine.load_cartridge_bytes(&rom).unwrap();
        let (fb120, _) = step_frames(&mut machine, 120, InputFrame::neutral(), false);
        let (fb350, _) = step_frames(&mut machine, 230, InputFrame::neutral(), false);
        assert_ne!(
            sha256(fb120.buffer(0).unwrap()),
            sha256(fb350.buffer(0).unwrap()),
            "multitasking sample must transition from PENDING to TIMEOUT"
        );
    }

    // 6. H32 256x224 bitmap DMA samples (`cube-3d.bin`, `partic.bin`) and `hello-world.bin`
    for rel in [
        "sgdk-samples/hello-world.bin",
        "sgdk-samples/cube-3d.bin",
        "sgdk-samples/partic.bin",
    ] {
        if let Some(rom) = md_suite_rom(rel) {
            let mut machine = MdMachine::new();
            machine.load_cartridge_bytes(&rom).unwrap();
            let (fb, _) = step_frames(&mut machine, 60, InputFrame::neutral(), false);
            let non_black = fb
                .buffer(0)
                .unwrap()
                .chunks_exact(4)
                .filter(|p| p[0] != 0 || p[1] != 0 || p[2] != 0)
                .count();
            assert!(
                non_black > 50,
                "{rel} must render visible pixels (got {non_black})"
            );
        }
    }
}
