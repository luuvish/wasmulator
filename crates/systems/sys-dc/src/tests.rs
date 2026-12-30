// SPDX-License-Identifier: MIT
//! Comprehensive integration tests for the clean-room Sega Dreamcast system engine (`wasmulator-dc`).

use wasmulator_core_api::{
    button_bits, BreakpointKind, DebugInspector, FrameContext, GpuCommandBuffer, GpuCommandOpcode,
    InputFrame, Machine, MemoryBlockStorage, NullAudioSink, OwnedFramebuffer,
    ShaderPipelineId, SliceAudioSink, SystemId,
};
use wasmulator_cpu_sh4::{BusSh4, Sh4State};
use wasmulator_dc_pvr2::dc_pipeline_flags;
use wasmulator_runtime::{
    load_machine_state, save_machine_state, CheatEngine, RewindBuffer, RewindConfig, SchemaPolicy,
    DEFAULT_REWIND_MAX_BYTES,
};

use crate::bus::{istext, istnrm};
use crate::gdrom::{ata_reg, g1_reg, spi};
use crate::hle_bios::{DC_BOOT_ENTRY_PC, HLE_FONT_VADDR};
use crate::machine::{DcMachine, DC_SCHEMA_VERSION};
use crate::maple::{cmd as maple_cmd, dc_btn, func as maple_func, reg as maple_reg};
use crate::profile::{
    firmware_ids, media_slots, DcCableKind, DcMapleSlotKind, DcRegion, DcVideoOptions,
    DC_BIOS_BYTES, DC_DISPLAY_HEIGHT, DC_DISPLAY_WIDTH, DC_FLASH_BYTES, DC_VMU_BYTES,
    DC_VMU_LCD_HEIGHT, DC_VMU_LCD_WIDTH,
};
use crate::test_rom::{
    build_sh4_elf, build_synthetic_gdrom_track_2352, build_synthetic_smoke_bin, smoke_addr, Sh4Asm,
};
use crate::vmu::{is_vmu_formatted, VMU_BLOCK_SIZE};
use crate::WasmulatorDc;

struct FrameCapture {
    fb: OwnedFramebuffer,
    audio: Vec<f32>,
    gpu_cmds: GpuCommandBuffer,
    rumble: [[u8; 2]; 4],
}

fn run_one_frame(machine: &mut DcMachine, input: &InputFrame) -> FrameCapture {
    let mut fb = OwnedFramebuffer::new_dual(
        (DC_DISPLAY_WIDTH, DC_DISPLAY_HEIGHT),
        (DC_VMU_LCD_WIDTH, DC_VMU_LCD_HEIGHT),
    );
    fb.begin_frame();
    let mut audio_buf = vec![0.0f32; 4096 * 2];
    let mut audio = SliceAudioSink::new(&mut audio_buf, 48_000, 0.5);
    let mut gpu_cmds = GpuCommandBuffer::with_capacity(64 * 1024);
    let stats = {
        let mut ctx = FrameContext {
            input,
            video: &mut fb,
            audio: &mut audio,
            gpu_commands: Some(&mut gpu_cmds),
            drc_fill_ratio: 0.5,
            present_video: true,
        };
        machine.run_frame(&mut ctx).expect("run_frame")
    };
    let written = audio.written_samples();
    FrameCapture {
        fb,
        audio: audio_buf[..written].to_vec(),
        gpu_cmds,
        rumble: stats.rumble,
    }
}

fn read_main_ram_u32(machine: &DcMachine, offset: u32) -> u32 {
    let o = (offset & 0x00FF_FFFF) as usize;
    u32::from_le_bytes(machine.bus().main_ram[o..o + 4].try_into().unwrap())
}

fn read_main_ram_f32(machine: &DcMachine, offset: u32) -> f32 {
    f32::from_bits(read_main_ram_u32(machine, offset))
}

#[test]
fn smoke_workload_fpu_sq_ta_wgp1_oit_modifier_punchthrough_and_sw_raster() {
    let mut dc = DcMachine::new();
    assert_eq!(dc.descriptor().id, SystemId::Dc);
    assert_eq!(dc.descriptor().displays.len(), 2);
    assert_eq!(dc.descriptor().displays[0].max_width, 640);
    assert_eq!(dc.descriptor().displays[0].max_height, 480);
    assert_eq!(dc.descriptor().displays[1].max_width, 48);
    assert_eq!(dc.descriptor().displays[1].max_height, 32);

    let neutral = InputFrame::neutral();
    let cap1 = run_one_frame(&mut dc, &neutral);
    let cap2 = run_one_frame(&mut dc, &neutral);

    // 1. Verify SH-4 VBlank IRQ handler incremented frame counter.
    assert!(read_main_ram_u32(&dc, smoke_addr::FRAME_COUNTER) >= 2);

    // 2. Verify SH-4 FPU `FTRV` & `FIPR` results in Main RAM:
    //    Input FV0 = [300.0, 90.0, 0.70, 1.0], XMTRX translates X by +20.0 -> [320.0, 90.0, 0.70, 1.0]
    //    FIPR FV4=[0.5, 0.5, 0.5, 0.5], FV0 -> 0.5*(320 + 90 + 0.7 + 1.0) = 205.85
    assert!((read_main_ram_f32(&dc, smoke_addr::FPU_RESULT) - 320.0).abs() < 1e-3);
    assert!((read_main_ram_f32(&dc, smoke_addr::FPU_RESULT + 4) - 90.0).abs() < 1e-3);
    assert!((read_main_ram_f32(&dc, smoke_addr::FPU_RESULT + 8) - 0.70).abs() < 1e-3);
    assert!((read_main_ram_f32(&dc, smoke_addr::FPU_RESULT + 12) - 205.85).abs() < 1e-2);

    // 3. Verify Store Queue submitted all 4 PowerVR2 TA polygon lists!
    let ta = &dc.bus().pvr2.ta;
    assert!(ta.opaque.len() >= 3, "expected opaque quad + FTRV triangle");
    assert!(ta.opaque_mv.len() >= 2, "expected 2-volume modifier shadow");
    assert!(ta.translucent.len() >= 2, "expected overlapping OIT triangles");
    assert!(ta.punch_through.len() >= 2, "expected punch-through textured quad");

    // 4. Verify locked WGP1 stream binds `ShaderPipelineId::DcPvr2` (5) with OIT + MV + PT,
    //    emits `UploadTexture` on Frame 1 (`cap1`), and 64-bit content-hash deduplicates on
    //    Frame 2 (`cap2`, emitting `BindTexture` without redundant upload)!
    let saw_upload_tex_f1 = cap1
        .gpu_cmds
        .iter()
        .any(|c| c.opcode == GpuCommandOpcode::UploadTexture);
    assert!(saw_upload_tex_f1, "missing UploadTexture for punch-through quad on frame 1");

    let cmds: Vec<_> = cap2.gpu_cmds.iter().collect();
    assert!(cmds.len() >= 8);
    let mut saw_opaque = false;
    let mut saw_mv = false;
    let mut saw_translucent_oit = false;
    let mut saw_pt = false;
    let mut saw_bind_tex = false;
    for c in &cmds {
        if c.opcode == GpuCommandOpcode::BindPipeline {
            let pid = u16::from_le_bytes([c.payload[0], c.payload[1]]);
            assert_eq!(ShaderPipelineId::from_u16(pid), Some(ShaderPipelineId::DcPvr2));
            let list = c.flags & dc_pipeline_flags::LIST_TYPE_MASK;
            match list {
                0 => saw_opaque = true,
                1 => saw_mv = true,
                2 => {
                    assert_ne!(c.flags & dc_pipeline_flags::OIT_PREFERRED, 0);
                    saw_translucent_oit = true;
                }
                4 => saw_pt = true,
                _ => {}
            }
        } else if c.opcode == GpuCommandOpcode::BindTexture {
            saw_bind_tex = true;
        }
    }
    assert!(saw_opaque, "missing Opaque DcPvr2 pipeline bind");
    assert!(saw_mv, "missing OpaqueModifierVolume DcPvr2 pipeline bind");
    assert!(saw_translucent_oit, "missing Translucent OIT DcPvr2 pipeline bind");
    assert!(saw_pt, "missing PunchThrough DcPvr2 pipeline bind");
    assert!(saw_bind_tex, "missing BindTexture for deduplicated punch-through texture on frame 2");

    // 5. Verify deterministic SW rasterizer output on display_id = 0 (`640 × 480`).
    let px0 = cap2.fb.presented_pixels(0).expect("display 0 presented");
    assert_eq!(px0.len(), 640 * 480 * 4);
    let sample_px = |x: usize, y: usize| -> [u8; 4] {
        let o = (y * 640 + x) * 4;
        [px0[o], px0[o + 1], px0[o + 2], px0[o + 3]]
    };
    let bg = sample_px(10, 10);
    let ground_unshadowed = sample_px(120, 200);
    let oit_overlap = sample_px(300, 260);
    assert_ne!(bg, ground_unshadowed, "opaque quad should draw over border color");
    assert_ne!(ground_unshadowed, oit_overlap, "OIT translucent overlap should blend");

    // 6. Verify live animated `48 × 32` VMU LCD on display_id = 1 changed between frame 1 & frame 2!
    let vmu1 = cap1.fb.presented_pixels(1).expect("display 1 frame 1");
    let vmu2 = cap2.fb.presented_pixels(1).expect("display 1 frame 2");
    assert_eq!(vmu1.len(), 48 * 32 * 4);
    assert_eq!(vmu2.len(), 48 * 32 * 4);
    assert_ne!(vmu1, vmu2, "VMU LCD on display_id=1 must animate live");
}

#[test]
fn aica_audio_48khz_drc_arm7di_and_gdi_iso9660_gdrom_cdda_boot() {
    let mut dc = DcMachine::new();
    let cap = run_one_frame(&mut dc, &InputFrame::neutral());
    // 48 kHz @ 60 Hz VGA ≈ 800 stereo frames (~1600 interleaved f32 samples).
    assert!(cap.audio.len() >= 1400, "got {} audio samples", cap.audio.len());
    let energy: f32 = cap.audio.iter().map(|s| s.abs()).sum();
    assert!(energy > 1.0, "expected audible AICA Ch 0 PCM16 output (energy={energy})");

    // Release AICA ARM7DI from reset running real ARMv4 code inside 2 MiB Wave RAM!
    // Program at ARM 0x0000_0000:
    //   MOV R0, #0x42          (0xE3A00042)
    //   MOV R1, #0x1000        (0xE3A01A01)
    //   STR R0, [R1]           (0xE5810000)
    //   B   .                  (0xEAFFFFFE)
    let arm_prog: [u32; 4] = [0xE3A0_0042, 0xE3A0_1A01, 0xE581_0000, 0xEAFF_FFFE];
    for (i, &w) in arm_prog.iter().enumerate() {
        dc.bus_mut().write32(0x0080_0000 + (i as u32) * 4, w);
    }
    // Release ARM7DI reset (`0x0070_2C00 = 0`) and run 1 frame.
    dc.bus_mut().write32(0x0070_2C00, 0);
    let _ = run_one_frame(&mut dc, &InputFrame::neutral());
    assert!(!dc.bus().aica.arm_in_reset());
    assert_eq!(dc.bus_mut().read32(0x0080_1000), 0x42);

    // Build a genuine 3-track Dreamcast `.gdi` GD-ROM disc (Track 1 data, Track 2 Red Book CD-DA,
    // Track 3 High-Density LBA 45000 with IP.BIN + ISO9660 + 1ST_READ.BIN) and boot it!
    let smoke_bin = build_synthetic_smoke_bin();
    let track1 = build_synthetic_gdrom_track_2352(&[], 0, "LOW DENSITY", "JUE");
    // Track 2: 2 sectors of Red Book CD-DA stereo 16-bit PCM tone (+8192 / -8192)
    let mut track2 = vec![0u8; 2 * 2352];
    for chunk in track2.chunks_exact_mut(4) {
        chunk[0..2].copy_from_slice(&8192i16.to_le_bytes());
        chunk[2..4].copy_from_slice(&(-8192i16).to_le_bytes());
    }
    let track3 = build_synthetic_gdrom_track_2352(
        &smoke_bin,
        45_000,
        "WASMULATOR DC GDROM",
        "E", // PAL-only area symbol to test auto-PAL detection!
    );

    let gdi_text = "3\n\
                    1 0 4 2352 track01.bin 0\n\
                    2 200 0 2352 track02.raw 0\n\
                    3 45000 4 2352 track03.bin 0\n";
    let files: Vec<Box<dyn wasmulator_core_api::BlockStorage>> = vec![
        Box::new(MemoryBlockStorage::new_read_only(track1)),
        Box::new(MemoryBlockStorage::new_read_only(track2)),
        Box::new(MemoryBlockStorage::new_read_only(track3)),
    ];

    let mut gd_dc = DcMachine::new();
    gd_dc.mount_gdi(gdi_text, files).expect("mount_gdi");
    assert!(gd_dc.bus().gdrom.has_disc());
    assert!(gd_dc.detected_pal, "expected PAL detection from IP.BIN area 'E'");
    // Verify IP.BIN was copied to 0x8C00_8000 and 1ST_READ.BIN booted cleanly!
    assert_eq!(&gd_dc.bus().main_ram[0x8000..0x8010], b"SEGA SEGAKATANA ");
    let _ = run_one_frame(&mut gd_dc, &InputFrame::neutral());
    assert!(read_main_ram_u32(&gd_dc, smoke_addr::FRAME_COUNTER) >= 1);

    // Exercise G1-ATA SPI `CD_READ` + G1 DMA into Main RAM (`0x0C0A_0000`, LBA 45000 = FAD 45150)!
    {
        let bus = gd_dc.bus_mut();
        bus.write32(0x005F_7000 + ata_reg::ERROR_FEATURES, 1); // DMA mode
        bus.write32(0x005F_7000 + ata_reg::STATUS_CMD, 0xA0); // PACKET
        let fad: u32 = 45_150;
        let pkt: [u8; 12] = [
            spi::CD_READ,
            0x02, // data sector 2048B
            ((fad >> 16) & 0xFF) as u8,
            ((fad >> 8) & 0xFF) as u8,
            (fad & 0xFF) as u8,
            0,
            0,
            0,
            0,
            0,
            1, // 1 sector
            0,
        ];
        for chunk in pkt.chunks_exact(2) {
            let w = u16::from_le_bytes([chunk[0], chunk[1]]);
            bus.write16(0x005F_7000 + ata_reg::DATA, w);
        }
        bus.write32(0x005F_7400 + g1_reg::SB_GDSTAR, 0x0C0A_0000);
        bus.write32(0x005F_7400 + g1_reg::SB_GDLEN, 2048);
        bus.write32(0x005F_7400 + g1_reg::SB_GDDIR, 1);
        bus.write32(0x005F_7400 + g1_reg::SB_GDEN, 1);
        bus.write32(0x005F_7400 + g1_reg::SB_GDST, 1);
        assert_ne!(bus.holly.istnrm & istnrm::G1_GDROM_DMA, 0);
        assert_eq!(&bus.main_ram[0x0A_0000..0x0A_0010], b"SEGA SEGAKATANA ");
    }

    // Exercise Red Book CD-DA playback on Track 2 (LBA 200 = FAD 350) -> AICA `EXTS`!
    gd_dc.bus_mut().gdrom.start_cdda(350, 352, 0);
    let (cl, cr) = gd_dc.bus_mut().gdrom.step_cdda_sample();
    assert_eq!((cl, cr), (8192, -8192));

    // Also test standalone SH-4 `.elf` boot!
    let elf = build_sh4_elf(DC_BOOT_ENTRY_PC, &smoke_bin);
    let mut elf_dc = DcMachine::new();
    elf_dc
        .mount_media(
            media_slots::DISC,
            Box::new(MemoryBlockStorage::new_read_only(elf)),
        )
        .expect("mount ELF");
    let _ = run_one_frame(&mut elf_dc, &InputFrame::neutral());
    assert!(read_main_ram_u32(&elf_dc, smoke_addr::FRAME_COUNTER) >= 1);
}

#[test]
fn maple_4p_analog_triggers_rumble_vmu_persistence_and_display1_lcd() {
    let mut dc = DcMachine::new();

    // Frame 1: Pull P1 Analog Right Trigger (axis 5 = 32767 -> 255) + Analog Left Trigger (16384 -> 128)
    //          + Stick LX/LY + A button -> triggers Jump Pack rumble on Frame 2!
    let mut inp = InputFrame::neutral();
    inp.set_button(0, button_bits::A | button_bits::RIGHT, true);
    inp.set_axis(0, 0, 24_576); // LX -> ~0xE0
    inp.set_axis(0, 1, -16_384); // LY -> ~0x40
    inp.set_axis(0, 4, 16_384); // Analog LT -> ~128
    inp.set_axis(0, 5, 32_767); // Analog RT -> 255
    inp.set_button(1, button_bits::B | button_bits::START, true);
    inp.set_axis(1, 5, 20_000);
    inp.set_button(2, button_bits::X, true);
    inp.set_button(3, button_bits::Y, true);

    let _ = run_one_frame(&mut dc, &inp);
    let cap2 = run_one_frame(&mut dc, &inp);

    // Check P1 Maple GET_COND word stored by guest SH-4 smoke workload.
    let btn_word = read_main_ram_u32(&dc, smoke_addr::MAPLE_BTN_WORD);
    let buttons_lo = (btn_word & 0xFFFF) as u16;
    let rtrig = ((btn_word >> 16) & 0xFF) as u8;
    let ltrig = ((btn_word >> 24) & 0xFF) as u8;
    assert_eq!(buttons_lo & dc_btn::A, 0, "P1 A must be active-low pressed");
    assert_eq!(buttons_lo & dc_btn::DPAD_RIGHT, 0, "P1 RIGHT must be pressed");
    assert_eq!(rtrig, 255, "Analog RT axis 5 must map to 255");
    assert!((127..=129).contains(&ltrig), "Analog LT axis 4 got {ltrig}");

    let joy_word = read_main_ram_u32(&dc, smoke_addr::MAPLE_JOY_WORD);
    let joyx = (joy_word & 0xFF) as u8;
    let joyy = ((joy_word >> 8) & 0xFF) as u8;
    assert!(joyx > 0xD0, "LX expected > 0xD0, got {joyx:#x}");
    assert!(joyy < 0x50, "LY expected < 0x50, got {joyy:#x}");

    // Check Jump Pack Puru Puru rumble propagated to FrameStats.rumble[0]!
    assert!(
        cap2.rumble[0][0] > 0 || cap2.rumble[0][1] > 0,
        "expected active P1 Jump Pack rumble, got {:?}",
        cap2.rumble[0]
    );

    // Check 4P Maple pads directly on ports 1, 2, 3.
    assert_eq!(dc.bus().maple.pads[1].buttons & dc_btn::B, 0);
    assert_eq!(dc.bus().maple.pads[1].buttons & dc_btn::START, 0);
    assert!(dc.bus().maple.pads[1].rtrig > 140);
    assert_eq!(dc.bus().maple.pads[2].buttons & dc_btn::X, 0);
    assert_eq!(dc.bus().maple.pads[3].buttons & dc_btn::Y, 0);

    // Check VMU A1 formatted clean-room 256-block filesystem + Maple BLOCK_WRITE/BLOCK_READ persistence!
    assert!(is_vmu_formatted(&dc.bus().maple.vmus[0].flash));
    let backing = MemoryBlockStorage::new_writable(vec![0u8; DC_VMU_BYTES]);
    dc.mount_media(media_slots::VMU_A1, Box::new(backing))
        .expect("mount VMU_A1");

    // Issue Maple BLOCK_WRITE to VMU A1 block 42 (phase 0, 128 bytes) via Maple DMA!
    let chain_off = 0x000B_0000usize;
    let mut words: Vec<u32> = vec![
        // Desc: LAST, port 0, len_words = 34 (func + addr + 32 data words = 128 B)
        0x8000_0000 | 34,
        0x0C0B_1000,
        u32::from(maple_cmd::BLOCK_WRITE) | (0x01 << 8) | (34 << 24),
        maple_func::MEMCARD,
        // Block 42 in Maple big-endian bits 31..16 = (42u16.swap_bytes() << 16)
        u32::from(42u16.swap_bytes()) << 16,
    ];
    for i in 0..32u32 {
        words.push(0xDC00_0000 | i);
    }
    for (i, &w) in words.iter().enumerate() {
        dc.bus_mut().write32(0x0C00_0000 + (chain_off + i * 4) as u32, w);
    }
    dc.bus_mut().write32(0x005F_6C00 + maple_reg::SB_MDSTAR, 0x0C00_0000 + chain_off as u32);
    dc.bus_mut().write32(0x005F_6C00 + maple_reg::SB_MDEN, 1);
    dc.bus_mut().write32(0x005F_6C00 + maple_reg::SB_MDST, 1);

    assert!(dc.is_persistent_dirty());
    let exported_vmu = dc.export_media_bytes(media_slots::VMU_A1);
    assert_eq!(exported_vmu.len(), DC_VMU_BYTES);
    let blk42_off = 42 * VMU_BLOCK_SIZE;
    assert_eq!(
        u32::from_le_bytes(exported_vmu[blk42_off..blk42_off + 4].try_into().unwrap()),
        0xDC00_0000
    );
    assert_eq!(
        u32::from_le_bytes(exported_vmu[blk42_off + 124..blk42_off + 128].try_into().unwrap()),
        0xDC00_001F
    );

    // Reload exported VMU bytes into a fresh DcMachine -> persistence verified!
    dc.flush_persistent_storage().expect("flush VMU");
    assert!(!dc.is_persistent_dirty());
    let mut dc2 = DcMachine::new();
    dc2.mount_media(
        media_slots::VMU_A1,
        Box::new(MemoryBlockStorage::new_writable(exported_vmu)),
    )
    .expect("reload VMU");
    let mut blk_read = [0u8; VMU_BLOCK_SIZE];
    dc2.bus().maple.vmus[0].read_block(42, &mut blk_read);
    assert_eq!(
        u32::from_le_bytes(blk_read[0..4].try_into().unwrap()),
        0xDC00_0000
    );
}

#[test]
fn stage1_ir_wasm_jit_and_native_jit_bit_exact_parity() {
    let mut inputs = Vec::new();
    for f in 0..4u32 {
        let mut inp = InputFrame::neutral();
        if f >= 1 {
            inp.set_button(0, button_bits::A, true);
            inp.set_axis(0, 5, 28_000);
        }
        inputs.push(inp);
    }

    type ParitySnapshot = (Vec<u8>, Vec<u8>, Vec<f32>, Vec<u8>, [[u8; 2]; 4], u32, [u32; 16]);
    let run_seq = |dc: &mut DcMachine| -> ParitySnapshot {
        let mut last = None;
        for inp in &inputs {
            last = Some(run_one_frame(dc, inp));
        }
        let cap = last.unwrap();
        let px0 = cap.fb.presented_pixels(0).unwrap().to_vec();
        let px1 = cap.fb.presented_pixels(1).unwrap().to_vec();
        let wgp1 = cap.gpu_cmds.as_bytes().to_vec();
        (
            px0,
            px1,
            cap.audio,
            wgp1,
            cap.rumble,
            dc.cpu().pc(),
            dc.cpu().state().r,
        )
    };

    // Stage 1: DecodedBlockCache IR
    let mut stage1 = DcMachine::new();
    stage1.set_use_wasm_jit(false);
    let ref_out = run_seq(&mut stage1);
    assert_eq!(ref_out.0.len(), 640 * 480 * 4);
    assert_eq!(ref_out.1.len(), 48 * 32 * 4);
    assert!(!ref_out.3.is_empty());

    // Stage 2A: wasm-jit (`Sh4WasmJitBackend`)
    #[cfg(feature = "wasm-jit")]
    {
        let mut stage2a = DcMachine::new();
        stage2a.set_use_wasm_jit(true);
        let wasm_out = run_seq(&mut stage2a);
        assert_eq!(wasm_out.0, ref_out.0, "Stage 2A display 0 mismatch");
        assert_eq!(wasm_out.1, ref_out.1, "Stage 2A display 1 VMU LCD mismatch");
        assert_eq!(wasm_out.2, ref_out.2, "Stage 2A audio mismatch");
        assert_eq!(wasm_out.3, ref_out.3, "Stage 2A WGP1 command stream mismatch");
        assert_eq!(wasm_out.4, ref_out.4, "Stage 2A rumble mismatch");
        assert_eq!(wasm_out.5, ref_out.5, "Stage 2A PC mismatch");
        assert_eq!(wasm_out.6, ref_out.6, "Stage 2A GPRs mismatch");
    }

    // Stage 2B: Cranelift native-jit (`Sh4NativeJitBackend`)
    #[cfg(feature = "native-jit")]
    {
        let mut stage2b = DcMachine::new_with_native_jit();
        let native_out = run_seq(&mut stage2b);
        assert_eq!(native_out.0, ref_out.0, "Stage 2B display 0 mismatch");
        assert_eq!(native_out.1, ref_out.1, "Stage 2B display 1 VMU LCD mismatch");
        assert_eq!(native_out.2, ref_out.2, "Stage 2B audio mismatch");
        assert_eq!(native_out.3, ref_out.3, "Stage 2B WGP1 command stream mismatch");
        assert_eq!(native_out.4, ref_out.4, "Stage 2B rumble mismatch");
        assert_eq!(native_out.5, ref_out.5, "Stage 2B PC mismatch");
        assert_eq!(native_out.6, ref_out.6, "Stage 2B GPRs mismatch");
    }
}

#[test]
fn wmlt_savestate_split_run_and_dirty_page_rewind_determinism() {
    let mut seq = Vec::new();
    for f in 0..8u32 {
        let mut inp = InputFrame::neutral();
        if f % 2 == 1 {
            inp.set_button(0, button_bits::A, true);
            inp.set_axis(0, 5, 25_000);
        }
        seq.push(inp);
    }

    // Continuous 8-frame reference run
    let mut cont = DcMachine::new();
    let mut cont_frames = Vec::new();
    for inp in &seq {
        cont_frames.push(run_one_frame(&mut cont, inp));
    }

    // Split run: 4 frames -> WMLT compressed SaveState -> fresh machine -> 4 frames
    let mut split = DcMachine::new();
    for inp in &seq[..4] {
        let _ = run_one_frame(&mut split, inp);
    }
    let state_bytes = save_machine_state(&split, DC_SCHEMA_VERSION, true).expect("save WMLT");
    assert_eq!(&state_bytes[0..4], b"WMLT");
    assert_eq!(u16::from_le_bytes([state_bytes[8], state_bytes[9]]), 16);

    let mut resumed = DcMachine::new();
    load_machine_state(
        &mut resumed,
        &state_bytes,
        DC_SCHEMA_VERSION,
        SchemaPolicy::StrictExact,
        true,
    )
    .expect("load WMLT");

    let mut resumed_last = None;
    for inp in &seq[4..] {
        resumed_last = Some(run_one_frame(&mut resumed, inp));
    }
    let r_last = resumed_last.unwrap();
    let c_last = cont_frames.last().unwrap();
    assert_eq!(r_last.fb.presented_pixels(0), c_last.fb.presented_pixels(0));
    assert_eq!(r_last.fb.presented_pixels(1), c_last.fb.presented_pixels(1));
    assert_eq!(r_last.audio, c_last.audio);
    assert_eq!(r_last.gpu_cmds.as_bytes(), c_last.gpu_cmds.as_bytes());
    assert_eq!(r_last.rumble, c_last.rumble);
    assert_eq!(resumed.cpu().state(), cont.cpu().state());

    // Dirty-Page XOR+LZ4 Rewind (stride = 6 over 26 MiB RAM+VRAM+AICA within 64 MiB cap!)
    let mut rw_dc = DcMachine::new();
    let mut rewind = RewindBuffer::new(RewindConfig {
        enabled: true,
        stride: 6,
        max_bytes: DEFAULT_REWIND_MAX_BYTES,
        schema_version: DC_SCHEMA_VERSION,
    });
    let mut fb = OwnedFramebuffer::new_dual(
        (DC_DISPLAY_WIDTH, DC_DISPLAY_HEIGHT),
        (DC_VMU_LCD_WIDTH, DC_VMU_LCD_HEIGHT),
    );
    let mut audio = NullAudioSink::new();
    let mut gpu = GpuCommandBuffer::with_capacity(64 * 1024);

    let mut frame3_counter = 0u32;
    let mut frame3_vmu = Vec::new();
    for (idx, inp) in seq.iter().enumerate() {
        fb.begin_frame();
        let mut ctx = FrameContext {
            input: inp,
            video: &mut fb,
            audio: &mut audio,
            gpu_commands: Some(&mut gpu),
            drc_fill_ratio: 0.5,
            present_video: true,
        };
        let stats = rw_dc.run_frame(&mut ctx).unwrap();
        rewind
            .record_machine_frame(&mut rw_dc, stats.frame_number, *inp)
            .expect("record rewind");
        if idx == 2 {
            frame3_counter = read_main_ram_u32(&rw_dc, smoke_addr::FRAME_COUNTER);
            frame3_vmu = fb.presented_pixels(1).unwrap().to_vec();
        }
    }
    assert!(rewind.memory_usage_bytes() <= DEFAULT_REWIND_MAX_BYTES);

    // Rewind 5 frames (frame 8 -> frame 3) across keyframe + micro-replay!
    let landed = rewind
        .rewind_frames(5, &mut rw_dc, &mut fb)
        .expect("rewind 5 frames");
    assert_eq!(landed, 3);
    assert_eq!(
        read_main_ram_u32(&rw_dc, smoke_addr::FRAME_COUNTER),
        frame3_counter
    );
    assert_eq!(fb.presented_pixels(1).unwrap(), frame3_vmu.as_slice());
}

#[test]
fn codebreaker_cheats_hle_bios_syscalls_byo_bios_loopback_net_and_debug_inspector() {
    // 1. CodeBreaker & Raw cheats applied cleanly to 16 MiB little-endian Main RAM
    let mut dc = DcMachine::new();
    let mut cheats = CheatEngine::new();
    cheats
        .parse_and_add(SystemId::Dc, "Write32", "02050000 CAFEBABE")
        .unwrap();
    cheats
        .parse_and_add(
            SystemId::Dc,
            "CondEq16",
            "0D050000 0000BABE\n01050004 00001234",
        )
        .unwrap();
    cheats
        .parse_and_add(SystemId::Dc, "Raw8", "8C050008:8:99")
        .unwrap();
    dc.sync_cheats(cheats.table());
    assert_eq!(read_main_ram_u32(&dc, 0x05_0000), 0xCAFE_BABE);
    assert_eq!(read_main_ram_u32(&dc, 0x05_0004) & 0xFFFF, 0x1234);
    assert_eq!(dc.bus().main_ram[0x05_0008], 0x99);

    // 2. Guest SH-4 program exercising HLE BIOS syscalls (FONT, FLASHROM_INFO, SYSINFO_ID, MISC MEMINFO)
    let mut asm = Sh4Asm::new(DC_BOOT_ENTRY_PC);
    // Call FONT_ADDRESS (`0x8C00_00B4`, R1 = 0) -> store R0 to 0x8C06_0000
    asm.mov_lit32(2, 0x8C00_00B4);
    asm.mov_l_load(2, 2);
    asm.mov_imm(1, 0);
    asm.jsr(2);
    asm.nop();
    asm.mov_lit32(3, 0x8C06_0000);
    asm.mov_l_store(0, 3);
    // Call SYSINFO_ID (`0x8C00_00B0`, R7 = 3) -> store R0 to 0x8C06_0004
    asm.mov_lit32(2, 0x8C00_00B0);
    asm.mov_l_load(2, 2);
    asm.mov_imm(7, 3);
    asm.jsr(2);
    asm.nop();
    asm.mov_l_store_disp(0, 1, 3);
    // Call FLASHROM_INFO (`0x8C00_00B8`, R7 = 0, R4 = 1, R5 = 0x8C06_0010) -> store R0 to 0x8C06_0008
    asm.mov_lit32(2, 0x8C00_00B8);
    asm.mov_l_load(2, 2);
    asm.mov_imm(7, 0);
    asm.mov_imm(4, 1);
    asm.mov_lit32(5, 0x8C06_0010);
    asm.jsr(2);
    asm.nop();
    asm.mov_l_store_disp(0, 2, 3);
    // Call SYSTEM MEMINFO (`0x8C00_00E0`, R7 = 2) -> store R0 to 0x8C06_000C
    asm.mov_lit32(2, 0x8C00_00E0);
    asm.mov_l_load(2, 2);
    asm.mov_imm(7, 2);
    asm.jsr(2);
    asm.nop();
    asm.mov_l_store_disp(0, 3, 3);
    asm.sleep();
    asm.bra_to(asm.pos() - 1);
    asm.nop();
    asm.emit_literal_pool();

    let mut sys_dc = DcMachine::new();
    sys_dc
        .mount_media(
            media_slots::DISC,
            Box::new(MemoryBlockStorage::new_read_only(asm.to_bytes())),
        )
        .expect("mount syscall test bin");
    let _ = run_one_frame(&mut sys_dc, &InputFrame::neutral());
    assert_eq!(read_main_ram_u32(&sys_dc, 0x06_0000), HLE_FONT_VADDR);
    assert_eq!(read_main_ram_u32(&sys_dc, 0x06_0004), 0x8C00_0068);
    assert_eq!(read_main_ram_u32(&sys_dc, 0x06_0008), 0);
    assert_eq!(read_main_ram_u32(&sys_dc, 0x06_0010), 0x1A000); // Partition 1 start
    assert_eq!(read_main_ram_u32(&sys_dc, 0x06_0014), 0x02000); // Partition 1 size
    assert_eq!(read_main_ram_u32(&sys_dc, 0x06_000C), 0x8D00_0000); // 16 MiB top
    assert!(sys_dc.bus().hle_bios.syscalls_handled >= 4);

    // 3. Optional BYO `dc-bios` (2 MiB) & `dc-flash` (128 KiB) override + clear back to HLE!
    let mut fake_bios = vec![0u8; DC_BIOS_BYTES];
    // Put `MOV #0x55, R0; SLEEP; BRA -2; NOP` at reset vector `0x0000_0000`
    fake_bios[0..2].copy_from_slice(&0xE055u16.to_le_bytes());
    fake_bios[2..4].copy_from_slice(&0x001Bu16.to_le_bytes());
    fake_bios[4..6].copy_from_slice(&0xAFFDu16.to_le_bytes());
    fake_bios[6..8].copy_from_slice(&0x0009u16.to_le_bytes());

    let mut fake_flash = vec![0xAAu8; DC_FLASH_BYTES];
    fake_flash[0] = 0x42;
    sys_dc
        .mount_firmware(firmware_ids::FLASH, fake_flash)
        .expect("mount BYO flash");
    assert_eq!(sys_dc.bus().flash_rom[0], 0x42);

    sys_dc
        .mount_firmware(firmware_ids::BIOS, fake_bios)
        .expect("mount BYO bios");
    assert!(!sys_dc.bus().hle_bios_active);
    assert_eq!(sys_dc.cpu().pc(), Sh4State::RESET_PC);
    let _ = run_one_frame(&mut sys_dc, &InputFrame::neutral());
    assert_eq!(sys_dc.cpu().gpr(0), 0x55);

    sys_dc
        .clear_firmware(firmware_ids::BIOS)
        .expect("clear BYO bios");
    assert!(sys_dc.bus().hle_bios_active);
    assert_eq!(sys_dc.cpu().pc(), DC_BOOT_ENTRY_PC);

    // 4. Clean-Room Local Loopback Modem/BBA Stub (`0x0060_0000`, zero sockets!)
    assert_eq!(dc.bus_mut().read32(0x0060_0400), 0x0400_0000);
    assert_eq!(dc.bus_mut().read32(0x0060_1400), 0x8139_10EC);
    dc.bus_mut().write32(0x0060_1780, 0x1122_3344);
    assert_eq!(dc.bus_mut().read32(0x0060_1784), 4);
    assert_eq!(dc.bus_mut().read32(0x0060_1780), 0x1122_3344);
    assert_eq!(dc.bus_mut().read32(0x0060_1784), 0);
    // Verify external BBA IRQ mask wiring
    dc.bus_mut().write32(0x0060_173C, 0x0000_0005);
    dc.bus_mut().write32(0x0060_1780, 0x5566_7788);
    assert_ne!(dc.bus().holly.istext & istext::EXPANSION, 0);

    // 5. Dual-CPU DebugInspector (SH-4 + ARM7DI AICA + 6 memory regions + video snapshot + breakpoints)
    let mut dbg_dc = DcMachine::new();
    let _ = run_one_frame(&mut dbg_dc, &InputFrame::neutral());
    assert_eq!(dbg_dc.cpu_count(), 2);
    let sh4_regs = dbg_dc.read_registers(0);
    assert!(sh4_regs.iter().any(|r| r.name == "PC"));
    assert!(sh4_regs.iter().any(|r| r.name == "FR0"));
    assert!(sh4_regs.iter().any(|r| r.name == "XF0"));
    assert!(sh4_regs.iter().any(|r| r.name == "QACR0"));
    let arm_regs = dbg_dc.read_registers(1);
    assert!(arm_regs.iter().any(|r| r.name == "CPSR"));
    assert!(arm_regs.iter().any(|r| r.name == "ARM_RESET"));

    let sh4_dis = dbg_dc.disassemble(0, DC_BOOT_ENTRY_PC, 4);
    assert_eq!(sh4_dis.len(), 4);
    assert!(!sh4_dis[0].text.is_empty());
    let arm_dis = dbg_dc.disassemble(1, 0, 2);
    assert_eq!(arm_dis.len(), 2);

    assert_eq!(dbg_dc.memory_regions().len(), 6);
    assert_eq!(dbg_dc.write_memory(0, 0x8C07_0000, &[0xDE, 0xAD]), 2);
    let mut rb = [0u8; 2];
    assert_eq!(dbg_dc.read_memory(0, 0x0007_0000, &mut rb), 2);
    assert_eq!(rb, [0xDE, 0xAD]);

    let vsnap = dbg_dc.inspect_video_state();
    assert_eq!(vsnap.tile_atlas_width, 640);
    assert_eq!(vsnap.tile_atlas_height, 480);
    assert!(vsnap.layers.iter().any(|l| l.name.contains("VMU LCD")));

    let bp_id = dbg_dc.set_breakpoint(0, DC_BOOT_ENTRY_PC, BreakpointKind::Execute);
    assert_eq!(dbg_dc.list_breakpoints().len(), 1);
    dbg_dc.clear_breakpoint(bp_id);
    assert!(dbg_dc.list_breakpoints().is_empty());

    // 6. WasmulatorDc Hybrid ABI export alignment with apps/web
    let mut wasm = WasmulatorDc::new();
    assert!(wasm.descriptor_json().contains("\"Sega Dreamcast (DC)\""));
    assert_eq!(wasm.video_buffer_len(0), 640 * 480 * 4);
    assert_eq!(wasm.video_buffer_len(1), 48 * 32 * 4);
    wasm.set_dc_config("ntsc-u", "vga", 2, true, true, false, true);
    wasm.set_dc_maple_port(0, "vmu-rumble");
    let vjson = wasm.video_options_json();
    assert!(vjson.contains("\"internal_scale\":2"));
    assert!(vjson.contains("\"oit_enabled\":true"));
    assert!(vjson.contains("\"show_vmu_lcd\":true"));
    let af = wasm.run_frame(0.5, true).expect("wasm run_frame");
    assert!(af >= 700);
    assert_eq!(wasm.video_width(0), 640);
    assert_eq!(wasm.video_height(0), 480);
    assert_eq!(wasm.video_width(1), 48);
    assert_eq!(wasm.video_height(1), 32);
    assert_eq!(wasm.export_media(media_slots::VMU_A1).len(), DC_VMU_BYTES);
    wasm.reset(false);
    wasm.set_region("pal");
    wasm.set_dc_cable("rgb");
    assert_eq!(wasm.bridge().machine().descriptor().native_fps_num, 50);
    wasm.set_dc_video_options(4, false, false, true, false);
    assert_eq!(
        wasm.bridge().machine().video_options(),
        DcVideoOptions {
            internal_scale: 4,
            oit_enabled: false,
            modifier_volumes: false,
            widescreen_16x9: true,
            show_vmu_lcd: false,
        }
    );
    assert_eq!(wasm.bridge().machine().config().region, DcRegion::Pal);
    assert_eq!(wasm.bridge().machine().config().cable, DcCableKind::Rgb);
    assert_eq!(
        wasm.bridge().machine().config().maple_ports[0],
        DcMapleSlotKind::VmuRumble
    );
}

#[test]
fn holly_irq_levels_ch2_ta_dma_g2_aica_dma_and_dirty_page_banks() {
    use crate::bus::{g2_reg, sb_reg};
    use wasmulator_dc_pvr2::{ta_cmd_end_of_list, ta_cmd_polygon_global, ta_vtx_type0, ListType};

    let mut dc = DcMachine::new();

    // 1. Holly SB_IML6 / SB_IML4 / SB_IML2 priority routing to SH-4 external IRL (6 > 4 > 2).
    {
        let bus = dc.bus_mut();
        bus.holly.reset();
        assert_eq!(bus.external_irl(), 0);
        bus.holly.istnrm = istnrm::VBLANK_IN | istnrm::MAPLE_DMA | istnrm::G2_AICA_DMA;
        bus.holly.iml2nrm = istnrm::G2_AICA_DMA;
        assert_eq!(bus.external_irl(), 2); // INTEVT 0x3A0
        bus.holly.iml4nrm = istnrm::MAPLE_DMA;
        assert_eq!(bus.external_irl(), 4); // INTEVT 0x360
        bus.holly.iml6nrm = istnrm::VBLANK_IN;
        assert_eq!(bus.external_irl(), 6); // INTEVT 0x320
        // Write-1-to-clear SB_ISTNRM clears VBLANK_IN -> falls back to level 4!
        bus.write32(0x005F_6800 + sb_reg::SB_ISTNRM, istnrm::VBLANK_IN);
        assert_eq!(bus.external_irl(), 4);
    }

    // 2. Ch2 TA DMA (`on_dmac_transfer(ch = 2)`) submits 32B polygon packets directly into PVR2 TA!
    {
        let bus = dc.bus_mut();
        bus.pvr2.ta.list_init();
        let pkts: [[u32; 8]; 5] = [
            ta_cmd_polygon_global(0x02, ListType::Opaque, 6 << 29, 1 << 29, 0),
            ta_vtx_type0(10.0, 10.0, 0.5, 0xFFFF_0000, false),
            ta_vtx_type0(50.0, 10.0, 0.5, 0xFF00_FF00, false),
            ta_vtx_type0(30.0, 50.0, 0.5, 0xFF00_00FF, true),
            ta_cmd_end_of_list(),
        ];
        let src_off = 0x000C_0000u32;
        for (i, pkt) in pkts.iter().enumerate() {
            for (j, &w) in pkt.iter().enumerate() {
                bus.write32(0x0C00_0000 + src_off + (i * 32 + j * 4) as u32, w);
            }
        }
        bus.write32(0x005F_6800 + sb_reg::SB_C2DSTAT, 0x1000_0000);
        bus.write32(0x005F_6800 + sb_reg::SB_C2DLEN, (pkts.len() * 32) as u32);
        bus.write32(0x005F_6800 + sb_reg::SB_C2DST, 1);
        assert!(bus.on_dmac_transfer(2, 0x0C00_0000 + src_off, 0, (pkts.len() * 32) as u32));
        assert_eq!(bus.pvr2.ta.opaque.len(), 1);
        assert_ne!(bus.holly.istnrm & istnrm::CH2_TA_DMA, 0);
        assert_ne!(bus.holly.istnrm & istnrm::END_OF_OPAQUE, 0);
    }

    // 3. G2 AICA DMA (`SB_ADST`) copies Main RAM <-> AICA Wave RAM & raises `G2_AICA_DMA`!
    {
        let bus = dc.bus_mut();
        for i in 0..16u32 {
            bus.write32(0x0C0D_0000 + i * 4, 0xA1CA_0000 | i);
        }
        bus.write32(0x005F_7800 + g2_reg::SB_ADSTAG, 0x0080_4000);
        bus.write32(0x005F_7800 + g2_reg::SB_ADSTAR, 0x0C0D_0000);
        bus.write32(0x005F_7800 + g2_reg::SB_ADLEN, 64);
        bus.write32(0x005F_7800 + g2_reg::SB_ADDIR, 0); // Main RAM -> AICA
        bus.write32(0x005F_7800 + g2_reg::SB_ADEN, 1);
        bus.write32(0x005F_7800 + g2_reg::SB_ADST, 1);
        assert_ne!(bus.holly.istnrm & istnrm::G2_AICA_DMA, 0);
        assert_eq!(bus.aica.sh4_read_ram_u32(0x4000), 0xA1CA_0000);
        assert_eq!(bus.aica.sh4_read_ram_u32(0x403C), 0xA1CA_000F);
    }

    // 4. Combined 26 MiB Dirty-Page Bitset tracks Main RAM (words 0..64), VRAM (64..96), AICA (96..104).
    let mut bitset = [0u64; 128];
    dc.take_dirty_pages(&mut bitset); // clear initial dirty state
    dc.take_dirty_pages(&mut bitset);
    assert!(bitset.iter().all(|&w| w == 0));

    // Touch page 3 of Main RAM (0x3000), page 5 of VRAM (0x5000), page 2 of AICA RAM (0x2000).
    dc.bus_mut().write32(0x0C00_3000, 0x1234_5678);
    dc.bus_mut().write32(0x0400_5000, 0x8765_4321);
    dc.bus_mut().write32(0x0080_2000, 0xDEAD_BEEF);
    dc.take_dirty_pages(&mut bitset);
    assert_ne!(bitset[0] & (1u64 << 3), 0, "Main RAM page 3 dirty");
    assert_ne!(bitset[64] & (1u64 << 5), 0, "PVR2 VRAM page 5 dirty");
    assert_ne!(bitset[96] & (1u64 << 2), 0, "AICA Wave RAM page 2 dirty");
}

#[test]
fn maple_device_discovery_slot_configs_and_gdrom_hle_syscalls() {
    let mut dc = DcMachine::new();
    // Configure Port B = VmuOnly, Port C = RumbleOnly, Port D = None
    dc.set_maple_port(1, DcMapleSlotKind::VmuOnly);
    dc.set_maple_port(2, DcMapleSlotKind::RumbleOnly);
    dc.set_maple_port(3, DcMapleSlotKind::None);

    // Issue Maple GET_INFO to Port B VMU (present) and Port B Rumble (absent -> 0xFFFF_FFFF)
    let chain = 0x000E_0000u32;
    let cmds: [u32; 6] = [
        // Desc 0: GET_INFO Port B1 VMU (`dest = (1<<6) | 0x01 = 0x41`), recv 0x0C0E_1000
        0,
        0x0C0E_1000,
        u32::from(maple_cmd::GET_INFO) | (0x41 << 8),
        // Desc 1 (LAST): GET_INFO Port B2 Rumble (`dest = (1<<6) | 0x02 = 0x42`), recv 0x0C0E_1100
        0x8000_0000,
        0x0C0E_1100,
        u32::from(maple_cmd::GET_INFO) | (0x42 << 8),
    ];
    for (i, &w) in cmds.iter().enumerate() {
        dc.bus_mut().write32(0x0C00_0000 + chain + (i * 4) as u32, w);
    }
    dc.bus_mut().write32(0x005F_6C00 + maple_reg::SB_MDSTAR, 0x0C00_0000 + chain);
    dc.bus_mut().write32(0x005F_6C00 + maple_reg::SB_MDEN, 1);
    dc.bus_mut().write32(0x005F_6C00 + maple_reg::SB_MDST, 1);

    assert_eq!(
        read_main_ram_u32(&dc, 0x0E_1000) & 0xFF,
        u32::from(maple_cmd::RESPONSE_DEVINFO)
    );
    assert_eq!(read_main_ram_u32(&dc, 0x0E_1100), 0xFFFF_FFFF);

    // Mount synthetic GD-ROM disc and verify HLE BIOS `GDROM` syscall (`0x8C00_00BC`, R6 = 0)!
    let mut asm = Sh4Asm::new(DC_BOOT_ENTRY_PC);
    // Call GDROM_CHECK_DRIVE (R6 = 0, R7 = 4, R4 = 0x8C06_1000)
    asm.mov_lit32(2, 0x8C00_00BC);
    asm.mov_l_load(2, 2);
    asm.mov_imm(6, 0);
    asm.mov_imm(7, 4);
    asm.mov_lit32(4, 0x8C06_1000);
    asm.jsr(2);
    asm.nop();
    // Call GDROM_SEND_COMMAND PIOREAD (R6 = 0, R7 = 0, R4 = 16, R5 = params @ 0x8C06_1020)
    asm.mov_lit32(5, 0x8C06_1020);
    asm.mov_lit32(0, 150); // FAD 150 (LBA 0 = IP.BIN)
    asm.mov_l_store(0, 5);
    asm.mov_imm(0, 1); // 1 sector
    asm.mov_l_store_disp(0, 1, 5);
    asm.mov_lit32(0, 0x8C06_2000); // dst
    asm.mov_l_store_disp(0, 2, 5);
    asm.mov_lit32(2, 0x8C00_00BC);
    asm.mov_l_load(2, 2);
    asm.mov_imm(6, 0);
    asm.mov_imm(7, 0);
    asm.mov_imm(4, 16); // PIOREAD
    asm.jsr(2);
    asm.nop();
    asm.sleep();
    asm.bra_to(asm.pos() - 1);
    asm.nop();
    asm.emit_literal_pool();

    let disc_track = build_synthetic_gdrom_track_2352(&asm.to_bytes(), 0, "GDROM HLE TEST", "JUE");
    let mut gdc = DcMachine::new();
    gdc.mount_media(
        media_slots::DISC,
        Box::new(MemoryBlockStorage::new_read_only(disc_track)),
    )
    .expect("mount ISO");
    let _ = run_one_frame(&mut gdc, &InputFrame::neutral());

    // Verify CHECK_DRIVE returned status 1 (PAUSE/READY) and PIOREAD copied IP.BIN to 0x8C06_2000!
    assert_eq!(read_main_ram_u32(&gdc, 0x06_1000), 1);
    assert_eq!(&gdc.bus().main_ram[0x06_2000..0x06_2010], b"SEGA SEGAKATANA ");
}

/// Builds a synthetic `< 16 MiB` multi-session DiscJuggler v3.5 `.cdi` (Session 1 Audio/2352
/// zeros + Session 2 Mode2/2336 at LBA `11_702` with `IP.BIN`, ISO9660 PVD, and scrambled
/// `1ST_READ.BIN`) to test `.cdi` sniffing before `FlatBin`, MIL-CD descrambling, and TOC.
fn build_synthetic_milcd_cdi_v35(plain_boot_bin: &[u8]) -> Vec<u8> {
    use wasmulator_cdrom_drive::{
        CDI_TRACK_START_MARK, CDI_V35_VERSION, ISO9660_STANDARD_ID, MODE2_RAW_SIZE,
        RAW_SECTOR_SIZE, USER_DATA_SIZE,
    };

    const S1_PREGAP: u32 = 2;
    const S1_LEN: u32 = 4;
    const S2_START_LBA: u32 = 11_702;
    const S2_PREGAP: u32 = 2;

    let scrambled = crate::loader::scramble_milcd_binary(plain_boot_bin);
    let file_sectors = scrambled.len().div_ceil(USER_DATA_SIZE).max(1) as u32;
    let s2_len = 24 + file_sectors;

    // Session 1: zeroed Audio/2352 track (exactly like real homebrew `.cdi`s!)
    let s1_payload = vec![0u8; ((S1_PREGAP + S1_LEN) as usize) * RAW_SECTOR_SIZE];

    // Session 2: Mode2/2336 (8B XA Form 1 subheader + 2048B user data + 280B parity)
    let mut s2_payload = vec![0u8; ((S2_PREGAP + s2_len) as usize) * MODE2_RAW_SIZE];
    let write_s2_sector = |buf: &mut [u8], rel_lba: u32, user: &[u8; USER_DATA_SIZE]| {
        let sec_idx = (S2_PREGAP + rel_lba) as usize;
        let base = sec_idx * MODE2_RAW_SIZE;
        buf[base..base + 8].copy_from_slice(&[0x00, 0x00, 0x09, 0x00, 0x00, 0x00, 0x09, 0x00]);
        buf[base + 8..base + 8 + USER_DATA_SIZE].copy_from_slice(user);
    };

    // LBA S2_START_LBA + 0: IP.BIN
    let mut ip = [0x20u8; USER_DATA_SIZE];
    ip[0x00..0x10].copy_from_slice(b"SEGA SEGAKATANA ");
    ip[0x30..0x33].copy_from_slice(b"JUE");
    ip[0x60..0x6C].copy_from_slice(b"1ST_READ.BIN");
    ip[0x80..0x8F].copy_from_slice(b"SYNTH MILCD CDI");
    write_s2_sector(&mut s2_payload, 0, &ip);

    // LBA S2_START_LBA + 16: ISO9660 PVD pointing to root dir at S2_START_LBA + 18
    let root_lba = S2_START_LBA + 18;
    let file_lba = S2_START_LBA + 20;
    let mut pvd = [0u8; USER_DATA_SIZE];
    pvd[0] = 0x01;
    pvd[1..6].copy_from_slice(ISO9660_STANDARD_ID);
    pvd[6] = 0x01;
    pvd[156] = 34;
    pvd[158..162].copy_from_slice(&root_lba.to_le_bytes());
    pvd[166..170].copy_from_slice(&(USER_DATA_SIZE as u32).to_le_bytes());
    pvd[181] = 0x02; // directory
    pvd[188] = 1;
    pvd[189] = 0;
    write_s2_sector(&mut s2_payload, 16, &pvd);

    // LBA S2_START_LBA + 17: Volume Descriptor Set Terminator
    let mut term = [0u8; USER_DATA_SIZE];
    term[0] = 0xFF;
    term[1..6].copy_from_slice(ISO9660_STANDARD_ID);
    write_s2_sector(&mut s2_payload, 17, &term);

    // LBA S2_START_LBA + 18: Root directory with `1ST_READ.BIN;1`
    let mut root = [0u8; USER_DATA_SIZE];
    let fname = b"1ST_READ.BIN;1";
    let rec_len = (33 + fname.len() + 1) & !1;
    root[0] = rec_len as u8;
    root[2..6].copy_from_slice(&file_lba.to_le_bytes());
    root[10..14].copy_from_slice(&(scrambled.len() as u32).to_le_bytes());
    root[25] = 0x00; // regular file
    root[32] = fname.len() as u8;
    root[33..33 + fname.len()].copy_from_slice(fname);
    write_s2_sector(&mut s2_payload, 18, &root);

    // LBA S2_START_LBA + 20..: scrambled 1ST_READ.BIN sectors
    for s in 0..file_sectors {
        let mut sec = [0u8; USER_DATA_SIZE];
        let start = (s as usize) * USER_DATA_SIZE;
        let take = scrambled.len().saturating_sub(start).min(USER_DATA_SIZE);
        if take > 0 {
            sec[..take].copy_from_slice(&scrambled[start..start + take]);
        }
        write_s2_sector(&mut s2_payload, 20 + s, &sec);
    }

    // Assemble DiscJuggler v3.5 container with 2-session footer.
    let mut out = Vec::with_capacity(s1_payload.len() + s2_payload.len() + 1024);
    out.extend_from_slice(&s1_payload);
    out.extend_from_slice(&s2_payload);

    let mut meta = Vec::new();
    meta.extend_from_slice(&2u16.to_le_bytes()); // 2 sessions
    let tracks = [
        (0u32, 2u32, 0u32, 0u32, S1_PREGAP, S1_LEN),
        (2u32, 1u32, 4u32, S2_START_LBA, S2_PREGAP, s2_len),
    ];
    for (mode, ss_code, ctrl, start_lba, pregap, len) in tracks {
        meta.extend_from_slice(&1u16.to_le_bytes()); // 1 track in this session
        meta.extend_from_slice(&0u32.to_le_bytes()); // extra_flag = 0
        meta.extend_from_slice(&CDI_TRACK_START_MARK);
        meta.extend_from_slice(&CDI_TRACK_START_MARK);
        meta.extend_from_slice(&[0xAB, 0x00, 0x10, 0x02]);
        meta.push(8);
        meta.extend_from_slice(b"test.cdi");
        meta.extend_from_slice(&[0u8; 11]);
        meta.extend_from_slice(&2u32.to_le_bytes());
        meta.extend_from_slice(&0u32.to_le_bytes());
        meta.extend_from_slice(&0x8000_0000u32.to_le_bytes());
        meta.extend_from_slice(&[0u8; 8]);
        meta.extend_from_slice(&2u16.to_le_bytes());
        meta.extend_from_slice(&pregap.to_le_bytes());
        meta.extend_from_slice(&len.to_le_bytes());
        meta.extend_from_slice(&[0u8; 6]);
        meta.extend_from_slice(&mode.to_le_bytes());
        meta.extend_from_slice(&[0u8; 12]);
        meta.extend_from_slice(&start_lba.to_le_bytes());
        meta.extend_from_slice(&(pregap + len).to_le_bytes());
        meta.extend_from_slice(&[0u8; 16]);
        meta.extend_from_slice(&ss_code.to_le_bytes());
        meta.extend_from_slice(&ctrl.to_le_bytes());
        meta.extend_from_slice(&[0u8; 25]);
        meta.extend_from_slice(&[0x00, 0xFF, 0xFF, 0xFF, 0xFF]);
        meta.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
        meta.extend_from_slice(&[0u8; 78]);
        meta.extend_from_slice(&[0u8; 13]); // v3.5 session trailer
    }
    out.extend_from_slice(&meta);
    let footer_len = (meta.len() + 8) as u32;
    out.extend_from_slice(&CDI_V35_VERSION.to_le_bytes());
    out.extend_from_slice(&footer_len.to_le_bytes());
    out
}

#[test]
fn milcd_descrambler_roundtrip_and_small_cdi_auto_boot() {
    use crate::loader::{descramble_milcd_binary, open_auto_media, scramble_milcd_binary, AutoDetectedMedia};

    // 1. Round-trip across edge sizes: 0, <32B, 32B, 64B, 128B, 2 KiB, non-aligned 39110B, >64 KiB.
    for size in [0usize, 17, 32, 64, 128, 2048, 39_110, 70_000] {
        let plain: Vec<u8> = (0..size)
            .map(|i| ((i.wrapping_mul(37).wrapping_add(i >> 5)) & 0xFF) as u8)
            .collect();
        let scrambled = scramble_milcd_binary(&plain);
        assert_eq!(scrambled.len(), plain.len());
        if size >= 128 {
            assert_ne!(scrambled, plain, "expected non-trivial permutation for size {size}");
        }
        let recovered = descramble_milcd_binary(&scrambled);
        assert_eq!(recovered, plain, "round-trip mismatch for size {size}");
    }

    // 2. Synthetic `< 16 MiB` `.cdi` with zeroed Session 1 audio + scrambled Session 2 `1ST_READ.BIN`.
    let mut asm = Sh4Asm::new(DC_BOOT_ENTRY_PC);
    asm.mov_lit32(1, 0x8C06_3000);
    asm.mov_lit32(0, 0xC0DE_CD15);
    asm.mov_l_store(0, 1);
    asm.sleep();
    asm.bra_to(asm.pos() - 1);
    asm.nop();
    asm.emit_literal_pool();
    let mut boot_bin = asm.to_bytes();
    boot_bin.resize(4096, 0x09); // ensure >= 64B so scrambling truly shuffles slices

    let cdi_bytes = build_synthetic_milcd_cdi_v35(&boot_bin);
    assert!(cdi_bytes.len() < 16 * 1024 * 1024, "must test <16 MiB CDI sniff before FlatBin");

    // Verify `open_auto_media` sniffs `.cdi` BEFORE falling back to `FlatBin`.
    let detected = open_auto_media(Box::new(MemoryBlockStorage::new_read_only(cdi_bytes.clone())))
        .expect("open_auto_media CDI");
    assert!(matches!(detected, AutoDetectedMedia::Disc(_)));

    // Boot via `DcMachine::mount_media`, verify MIL-CD descrambling + execution + TOC/session!
    let mut dc = DcMachine::new();
    dc.mount_media(
        media_slots::DISC,
        Box::new(MemoryBlockStorage::new_read_only(cdi_bytes)),
    )
    .expect("mount CDI");
    let _ = run_one_frame(&mut dc, &InputFrame::neutral());
    assert_eq!(read_main_ram_u32(&dc, 0x06_3000), 0xC0DE_CD15);

    // Verify GD-ROM TOC and session descriptors report Session 1 (FAD 150) & Session 2 (FAD 11852).
    let toc = dc.bus().gdrom.build_toc_bytes(false);
    let tr1 = u32::from_le_bytes(toc[0..4].try_into().unwrap());
    let tr2 = u32::from_le_bytes(toc[4..8].try_into().unwrap());
    assert_eq!(tr1, (0x01 << 24) | 150);
    assert_eq!(tr2, (0x41 << 24) | (11_702 + 150));

    let ses0 = dc.bus_mut().gdrom.build_session_bytes(0);
    assert_eq!(ses0[2], 2, "expected 2 sessions on MIL-CD CDI");
    let ses2 = dc.bus_mut().gdrom.build_session_bytes(2);
    assert_eq!(ses2[2], 2, "session 2 starts at track 2");
    let ses2_fad = (u32::from(ses2[3]) << 16) | (u32::from(ses2[4]) << 8) | u32::from(ses2[5]);
    assert_eq!(ses2_fad, 11_702 + 150);
}

#[test]
fn hle_bios_gdrom_r6_selector_and_no_disc_error() {
    // 1. Standalone (NO disc): R6 = 0 GDROM `CMD_INIT` + `CHECK_COMMAND` returns -1 + `ERR_NO_DISC (2)`,
    //    while R6 = -1 MISC `R7 = 2` (`MEMINFO`) returns `0x8D00_0000`!
    let mut asm = Sh4Asm::new(DC_BOOT_ENTRY_PC);
    // Call 0x8C00_00BC with R6 = -1 (MISC), R7 = 2 (MEMINFO) -> store to 0x8C06_4000
    asm.mov_lit32(2, 0x8C00_00BC);
    asm.mov_l_load(2, 2);
    asm.mov_imm(6, -1);
    asm.mov_imm(7, 2);
    asm.jsr(2);
    asm.nop();
    asm.mov_lit32(3, 0x8C06_4000);
    asm.mov_l_store(0, 3);

    // Call 0x8C00_00BC with R6 = 0 (GDROM), R7 = 4 (CHECK_DRIVE, R4 = 0x8C06_4010)
    asm.mov_lit32(2, 0x8C00_00BC);
    asm.mov_l_load(2, 2);
    asm.mov_imm(6, 0);
    asm.mov_imm(7, 4);
    asm.mov_lit32(4, 0x8C06_4010);
    asm.jsr(2);
    asm.nop();

    // Call GDROM_SEND_COMMAND(CMD_INIT=24) with R6 = 0, R7 = 0
    asm.mov_lit32(2, 0x8C00_00BC);
    asm.mov_l_load(2, 2);
    asm.mov_imm(6, 0);
    asm.mov_imm(7, 0);
    asm.mov_imm(4, 24);
    asm.mov_imm(5, 0);
    asm.jsr(2);
    asm.nop();
    asm.mov_l_store_disp(0, 1, 3); // req_id @ 0x8C06_4004

    // Call GDROM_CHECK_COMMAND(req_id=R0, status_ptr=0x8C06_4020) with R6 = 0, R7 = 1
    asm.mov_reg(0, 4);
    asm.mov_lit32(5, 0x8C06_4020);
    asm.mov_lit32(2, 0x8C00_00BC);
    asm.mov_l_load(2, 2);
    asm.mov_imm(6, 0);
    asm.mov_imm(7, 1);
    asm.jsr(2);
    asm.nop();
    asm.mov_l_store_disp(0, 2, 3); // status rv @ 0x8C06_4008

    asm.sleep();
    asm.bra_to(asm.pos() - 1);
    asm.nop();
    asm.emit_literal_pool();

    let mut dc = DcMachine::new();
    dc.mount_media(
        media_slots::DISC,
        Box::new(MemoryBlockStorage::new_read_only(asm.to_bytes())),
    )
    .expect("mount test bin");
    let _ = run_one_frame(&mut dc, &InputFrame::neutral());

    assert_eq!(read_main_ram_u32(&dc, 0x06_4000), 0x8D00_0000); // R6 == -1 -> MISC MEMINFO
    assert_eq!(read_main_ram_u32(&dc, 0x06_4010), 7); // NODISC
    assert_eq!(read_main_ram_u32(&dc, 0x06_4004), 1); // accepted handle
    assert_eq!(read_main_ram_u32(&dc, 0x06_4008), 0xFFFF_FFFF); // FAILED (no disc)
    assert_eq!(read_main_ram_u32(&dc, 0x06_4020), 2); // status[0] = ERR_NO_DISC (2)
}

#[test]
fn hle_bios_dmaor_and_holly_ch2_dma_kos_trigger_sequence() {
    use crate::bus::sb_reg;

    // 1. Verify HLE BIOS initializes SH-4 DMAOR = 0x8201 and `on_dmac_transfer` ignores `c2dst == 0`.
    let mut dc = DcMachine::new();
    assert_eq!(dc.cpu().state().periph.dmac.dmaor, 0x8201);
    assert!(dc.cpu().state().periph.dmac.master_enabled());
    dc.bus_mut().holly.c2dst = 0;
    assert!(!dc.bus_mut().on_dmac_transfer(2, 0x0C01_0000, 0, 64));

    // 2. Run real SH-4 guest code executing exact KOS `_pvr_dma_transfer` register sequence:
    //    - Writes 64B pattern at 0x8C07_0000 (and 64B pattern at 0x8C07_0100)
    //    - Arms SAR2 / DMATCR2 / CHCR2 = 0x12C1 (external DREQ, 32B burst, SM=inc, DE=1) BEFORE
    //      writing SB_C2DSTAT / SB_C2DLEN / SB_C2DST = 1!
    //    - Saves CHCR2 before SB_C2DST (must NOT have TE set yet!) and after SB_C2DST (must have TE set!)
    //    - Transfer 1: `0x1100_4000` (`LMMODE0 = 0` -> 64-bit VRAM @ `0x4000`)
    //    - Transfer 2: `0x1300_8000` (`LMMODE1 = 1` -> 32-bit VRAM @ `0x8000`)
    let mut asm = Sh4Asm::new(DC_BOOT_ENTRY_PC);
    // Fill source buffers in Main RAM
    asm.mov_lit32(1, 0x8C07_0000);
    asm.mov_lit32(0, 0x1122_3344);
    asm.mov_imm(2, 16); // 16 u32s = 64 bytes
    let fill1 = asm.pos();
    asm.mov_l_store(0, 1);
    asm.add_imm(1, 4);
    asm.dt(2);
    asm.bf_to(fill1);

    asm.mov_lit32(1, 0x8C07_0100);
    asm.mov_lit32(0, 0xAABB_CCDD);
    asm.mov_imm(2, 16);
    let fill2 = asm.pos();
    asm.mov_l_store(0, 1);
    asm.add_imm(1, 4);
    asm.dt(2);
    asm.bf_to(fill2);

    // Transfer 1 (64-bit VRAM via 0x1100_4000, LMMODE0 = 0)
    asm.mov_lit32(4, 0xA05F_6800); // Holly SB base
    asm.mov_lit32(5, 0xFFA0_0020); // SH-4 DMAC Ch2 base (SAR2, DAR2, DMATCR2, CHCR2)
    asm.mov_lit32(6, 0x8C07_1000); // telemetry out
    asm.mov_lit32(0, 0x0C07_0000);
    asm.mov_l_store(0, 5); // SAR2
    asm.mov_imm(0, 2); // 2 × 32B = 64B
    asm.mov_l_store_disp(0, 2, 5); // DMATCR2 (+0x08)
    asm.mov_lit32(0, 0x0000_12C1); // SM=inc, RS=2 (ext), TS=4 (32B), DE=1
    asm.mov_l_store_disp(0, 3, 5); // CHCR2 (+0x0C)
    // Snapshot CHCR2 BEFORE SB_C2DST = 1 (TE bit 1 must STILL be 0!)
    asm.mov_l_load_disp(5, 3, 0);
    asm.mov_l_store(0, 6); // [0] = pre-trigger CHCR2
    // Now program SB_C2DSTAT, SB_C2DLEN, SB_C2DST = 1
    asm.mov_lit32(0, 0x1100_4000);
    asm.mov_l_store(0, 4); // SB_C2DSTAT (+0x00)
    asm.mov_imm(0, 64);
    asm.mov_l_store_disp(0, 1, 4); // SB_C2DLEN (+0x04)
    asm.mov_imm(0, 1);
    asm.mov_l_store_disp(0, 2, 4); // SB_C2DST = 1 (+0x08) -> yields & executes Ch2 DMA!
    // Snapshot CHCR2, DMATCR2, SB_C2DST AFTER trigger!
    asm.mov_l_load_disp(5, 3, 0);
    asm.mov_l_store_disp(0, 1, 6); // [1] = post-trigger CHCR2 (TE=1!)
    asm.mov_l_load_disp(5, 2, 0);
    asm.mov_l_store_disp(0, 2, 6); // [2] = post-trigger DMATCR2 (0!)
    asm.mov_l_load_disp(4, 2, 0);
    asm.mov_l_store_disp(0, 3, 6); // [3] = post-trigger SB_C2DST (0!)

    // Transfer 2 (32-bit VRAM via 0x1300_8000, LMMODE1 = 1)
    asm.mov_lit32(7, 0xA05F_6800 + sb_reg::SB_LMMODE1);
    asm.mov_imm(0, 1);
    asm.mov_l_store(0, 7); // SB_LMMODE1 = 1
    asm.mov_imm(0, 0);
    asm.mov_l_store_disp(0, 3, 5); // clear CHCR2
    asm.mov_lit32(0, 0x0C07_0100);
    asm.mov_l_store(0, 5); // SAR2
    asm.mov_imm(0, 2);
    asm.mov_l_store_disp(0, 2, 5); // DMATCR2
    asm.mov_lit32(0, 0x0000_12C1);
    asm.mov_l_store_disp(0, 3, 5); // CHCR2
    asm.mov_lit32(0, 0x1300_8000);
    asm.mov_l_store(0, 4); // SB_C2DSTAT
    asm.mov_imm(0, 64);
    asm.mov_l_store_disp(0, 1, 4); // SB_C2DLEN
    asm.mov_imm(0, 1);
    asm.mov_l_store_disp(0, 2, 4); // SB_C2DST = 1

    asm.sleep();
    asm.bra_to(asm.pos() - 1);
    asm.nop();
    asm.emit_literal_pool();

    let mut ch2_dc = DcMachine::new();
    ch2_dc
        .mount_media(
            media_slots::DISC,
            Box::new(MemoryBlockStorage::new_read_only(asm.to_bytes())),
        )
        .expect("mount Ch2 DMA test");
    let _ = run_one_frame(&mut ch2_dc, &InputFrame::neutral());

    let pre_chcr = read_main_ram_u32(&ch2_dc, 0x07_1000);
    let post_chcr = read_main_ram_u32(&ch2_dc, 0x07_1004);
    let post_tcr = read_main_ram_u32(&ch2_dc, 0x07_1008);
    let post_c2dst = read_main_ram_u32(&ch2_dc, 0x07_100C);
    assert_eq!(pre_chcr & 2, 0, "CHCR2.TE must remain 0 before SB_C2DST = 1");
    assert_ne!(post_chcr & 2, 0, "CHCR2.TE must be set after SB_C2DST = 1");
    assert_eq!(post_tcr, 0, "DMATCR2 must be cleared to 0 after transfer");
    assert_eq!(post_c2dst, 0, "SB_C2DST must clear to 0 after transfer");
    assert_ne!(ch2_dc.bus().holly.istnrm & istnrm::CH2_TA_DMA, 0);
    assert_eq!(ch2_dc.bus_mut().pvr2.vram64_read_u32(0x0000_4000), 0x1122_3344);
    assert_eq!(ch2_dc.bus_mut().pvr2.vram64_read_u32(0x0000_403C), 0x1122_3344);
    assert_eq!(ch2_dc.bus_mut().pvr2.vram32_read_u32(0x0000_8000), 0xAABB_CCDD);
    assert_eq!(ch2_dc.bus_mut().pvr2.vram32_read_u32(0x0000_803C), 0xAABB_CCDD);
}

#[test]
fn vmu_function_data_clock_bfont_ascii_smc_audit_gaps_bba_and_wasm_gdi_mount() {
    use crate::hle_bios::{build_clean_room_hle_bios_rom, HLE_FONT_ROM_OFFSET};

    // 1. Maple VMU `function_data` MSB-to-LSB order (`[CLOCK, LCD, MEMCARD]`) + CLOCK GET_COND/SET_COND/BREAD/BWRITE.
    let mut dc = DcMachine::new();
    let chain = 0x000E_2000u32;
    let cmds: [u32; 22] = [
        // Desc 0: GET_INFO Port A1 VMU (`dest = 0x01`) -> recv 0x0C0E_3000
        0,
        0x0C0E_3000,
        u32::from(maple_cmd::GET_INFO) | (0x01 << 8),
        // Desc 1: GET_COND CLOCK -> recv 0x0C0E_3100
        1,
        0x0C0E_3100,
        u32::from(maple_cmd::GET_COND) | (0x01 << 8) | (1 << 24),
        maple_func::CLOCK,
        // Desc 2: SET_COND CLOCK (`vmu_beep_raw`) -> recv 0x0C0E_3140
        2,
        0x0C0E_3140,
        u32::from(maple_cmd::SET_COND) | (0x01 << 8) | (2 << 24),
        maple_func::CLOCK,
        0x0000_4080,
        // Desc 3: BLOCK_READ CLOCK (`vmu_get_datetime`) -> recv 0x0C0E_3180
        2,
        0x0C0E_3180,
        u32::from(maple_cmd::BLOCK_READ) | (0x01 << 8) | (2 << 24),
        maple_func::CLOCK,
        0,
        // Desc 4 (LAST): BLOCK_WRITE CLOCK (`vmu_set_datetime`) -> recv 0x0C0E_31C0
        0x8000_0000 | 2,
        0x0C0E_31C0,
        u32::from(maple_cmd::BLOCK_WRITE) | (0x01 << 8) | (2 << 24),
        maple_func::CLOCK,
        0,
    ];
    for (i, &w) in cmds.iter().enumerate() {
        dc.bus_mut().write32(0x0C00_0000 + chain + (i * 4) as u32, w);
    }
    dc.bus_mut().write32(0x005F_6C00 + maple_reg::SB_MDSTAR, 0x0C00_0000 + chain);
    dc.bus_mut().write32(0x005F_6C00 + maple_reg::SB_MDEN, 1);
    dc.bus_mut().write32(0x005F_6C00 + maple_reg::SB_MDST, 1);

    assert_eq!(read_main_ram_u32(&dc, 0x0E_3000) & 0xFF, u32::from(maple_cmd::RESPONSE_DEVINFO));
    assert_eq!(
        read_main_ram_u32(&dc, 0x0E_3004),
        maple_func::MEMCARD | maple_func::LCD | maple_func::CLOCK
    );
    assert_eq!(read_main_ram_u32(&dc, 0x0E_3008), 0x403F_7E7E); // function_data[0] = CLOCK
    assert_eq!(read_main_ram_u32(&dc, 0x0E_300C), 0x0000_0000); // function_data[1] = LCD
    assert_eq!(read_main_ram_u32(&dc, 0x0E_3010), 0x000F_4100); // function_data[2] = MEMCARD
    assert_eq!(read_main_ram_u32(&dc, 0x0E_3100) & 0xFF, u32::from(maple_cmd::RESPONSE_DATATRF));
    assert_eq!(read_main_ram_u32(&dc, 0x0E_3104), maple_func::CLOCK);
    assert_eq!(read_main_ram_u32(&dc, 0x0E_3140) & 0xFF, u32::from(maple_cmd::RESPONSE_OK));
    assert_eq!(read_main_ram_u32(&dc, 0x0E_3180) & 0xFF, u32::from(maple_cmd::RESPONSE_DATATRF));
    assert_eq!(read_main_ram_u32(&dc, 0x0E_3184), maple_func::CLOCK);
    assert_eq!(
        read_main_ram_u32(&dc, 0x0E_3188),
        u32::from_le_bytes([0xD0, 0x07, 0x01, 0x01])
    ); // 2000-01-01
    assert_eq!(
        read_main_ram_u32(&dc, 0x0E_318C),
        u32::from_le_bytes([12, 0, 0, 5])
    ); // 12:00:00 Sat
    assert_eq!(read_main_ram_u32(&dc, 0x0E_31C0) & 0xFF, u32::from(maple_cmd::RESPONSE_OK));

    // 2. Non-RAM writes (VRAM, TA, Holly, AICA, GAPS PCI) NEVER trigger SH-4 SMC invalidations.
    {
        let bus = dc.bus_mut();
        bus.smc_pages.fill(0);
        bus.smc_any = false;
        bus.write32(0x0400_1000, 0x1234_5678);
        bus.write16(0x0500_2000, 0xABCD);
        bus.write8(0x0500_2004, 0xEE);
        bus.write32(0x1000_0000, 0);
        bus.write32(0x1100_0000, 0x55AA_55AA);
        bus.write32(0x1300_0000, 0xAA55_AA55);
        bus.write32(0x005F_6884, 1);
        bus.write32(0x0080_1000, 0xDEAD_BEEF);
        bus.write8(0x0100_1737, 0x10);
        bus.write_store_queue(0x0400_3000, &[0x33u8; 32]);
        bus.write_store_queue(0x0500_3000, &[0x44u8; 32]);
        bus.write_store_queue(0x1000_0000, &[0u8; 32]);
        assert!(!bus.smc_any, "non-RAM writes must NEVER mark SH-4 SMC dirty");
        assert!(bus.smc_pages.iter().all(|&w| w == 0));

        // Writing Main RAM page 0x12 marks ONLY Main RAM page 0x12.
        bus.write32(0x0C01_2000, 0xCAFE_F00D);
        assert!(bus.smc_any);
        assert_eq!(bus.smc_pages[0], 1u64 << 0x12);
    }

    // 3. Full printable ASCII `0x20..=0x7E` 12×24 bfont glyphs (no framed boxes!).
    let bios = build_clean_room_hle_bios_rom();
    let glyph = |ch: u8| -> &[u8] {
        let off = HLE_FONT_ROM_OFFSET + usize::from(ch - 0x20) * 36;
        &bios[off..off + 36]
    };
    assert!(glyph(b' ').iter().all(|&b| b == 0));
    for ch in 0x21u8..=0x7Eu8 {
        assert!(
            glyph(ch).iter().any(|&b| b != 0),
            "ASCII glyph {ch:#x} ('{}') must be non-empty",
            ch as char
        );
    }
    assert_ne!(glyph(b'G'), glyph(b'H'));
    assert_ne!(glyph(b'A'), glyph(b'a'));
    assert_ne!(glyph(b'Z'), glyph(b'z'));
    assert_ne!(glyph(b'!'), glyph(b'?'));

    // 4. `show_vmu_lcd = false` skips `display_id = 1` presentation completely!
    let mut vmu_off = DcMachine::new();
    let mut opts = vmu_off.video_options();
    opts.show_vmu_lcd = false;
    vmu_off.set_video_options(opts);
    let cap_off = run_one_frame(&mut vmu_off, &InputFrame::neutral());
    assert!(
        cap_off.fb.presented_pixels(1).is_none(),
        "display_id=1 must NOT be presented when show_vmu_lcd == false"
    );
    opts.show_vmu_lcd = true;
    vmu_off.set_video_options(opts);
    let cap_on = run_one_frame(&mut vmu_off, &InputFrame::neutral());
    assert!(cap_on.fb.presented_pixels(1).is_some());

    // 5. Clean-room Loopback GAPS PCI BBA probe string `"GAPSPCI_BRIDGE_2"` at `0x0100_1400`.
    let mut gaps_id = [0u8; 16];
    for (i, b) in gaps_id.iter_mut().enumerate() {
        *b = dc.bus_mut().read8(0x0100_1400 + i as u32);
    }
    assert_eq!(&gaps_id, b"GAPSPCI_BRIDGE_2");
    assert_eq!(dc.bus_mut().read32(0x0100_1418) & 1, 1);
    assert_eq!(dc.bus_mut().read32(0x0100_141C), 0x4147_4553);
    assert_eq!(dc.bus_mut().read32(0x0100_1600), 0x8139_10EC);
    dc.bus_mut().write8(0x0100_1737, 0x10); // RT_CMD_RESET self-clears
    assert_eq!(dc.bus_mut().read8(0x0100_1737) & 0x10, 0);
    assert_ne!(dc.bus_mut().read8(0x0100_1737) & 0x01, 0); // RX buf empty
    assert_ne!(dc.bus_mut().read32(0x0100_1710) & 0x2000, 0); // TX host owns
    assert_ne!(dc.bus_mut().read16(0x0100_1764) & 0x0004, 0); // MII link up

    // 6. Display scanout always honors `FB_R_SOF1` in VRAM (never stale SW rasterizer buffer).
    let mut scan_dc = DcMachine::new();
    let _ = run_one_frame(&mut scan_dc, &InputFrame::neutral()); // populates rasterizer.framebuffer
    // Switch `FB_R_SOF1` to a fresh VRAM buffer at `0x0020_0000` (all zeros) with display enabled,
    // and paint pixel (0, 0) bright red (`0xF800` in RGB565) via both 64-bit & 32-bit VRAM.
    scan_dc.bus_mut().pvr2.regs.fb_r_sof1 = 0x0020_0000;
    scan_dc.bus_mut().pvr2.regs.fb_r_ctrl = 0x05; // RGB565 + enabled
    scan_dc.bus_mut().pvr2.vram.write64_u16(0x0020_0000, 0xF800);
    scan_dc.bus_mut().pvr2.vram.write32_area_u16(0x0020_0000, 0xF800);
    let mut fb = OwnedFramebuffer::new_dual(
        (DC_DISPLAY_WIDTH, DC_DISPLAY_HEIGHT),
        (DC_VMU_LCD_WIDTH, DC_VMU_LCD_HEIGHT),
    );
    fb.begin_frame();
    let mut audio = NullAudioSink::new();
    let mut ctx = FrameContext {
        input: &InputFrame::neutral(),
        video: &mut fb,
        audio: &mut audio,
        gpu_commands: None,
        drc_fill_ratio: 0.5,
        present_video: true,
    };
    scan_dc.set_software_3d_enabled(false);
    // Present current VRAM frame cleanly without STARTRENDER overwriting `0x0020_0000`
    let (dw, dh, px) = scan_dc.bus().pvr2.read_display_rgba8888();
    assert_eq!((dw, dh), (640, 480));
    assert_eq!(&px[0..4], &[0xFF, 0x00, 0x00, 0xFF]);
    let _ = scan_dc.run_frame(&mut ctx).expect("scanout frame");

    // 7. `WasmulatorDc` staged multi-track `.gdi` mount (`mount_gdi_track` + `load_gdi_manifest`).
    let smoke_bin = build_synthetic_smoke_bin();
    let t1 = build_synthetic_gdrom_track_2352(&[], 0, "LOW", "JUE");
    let t2 = vec![0u8; 2 * 2352];
    let t3 = build_synthetic_gdrom_track_2352(&smoke_bin, 45_000, "WASM GDI TEST", "U");
    let gdi = "3\n\
               1 0 4 2352 track01.bin 0\n\
               2 200 0 2352 track02.raw 0\n\
               3 45000 4 2352 track03.bin 0\n";

    let mut wasm = WasmulatorDc::new();
    // Missing track must return Err cleanly.
    wasm.mount_gdi_track("track01.bin", &t1);
    assert!(wasm.bridge_mut().machine_mut().load_gdi_manifest(gdi).is_err());

    // Stage remaining tracks (with path prefix & uppercase to verify normalization!) and load.
    wasm.mount_gdi_track("disc/TRACK02.RAW", &t2);
    wasm.mount_gdi_track("track03.bin", &t3);
    wasm.bridge_mut()
        .machine_mut()
        .load_gdi_manifest(gdi)
        .expect("load_gdi_manifest");
    assert!(wasm.bridge().machine().bus().gdrom.has_disc());
    assert_eq!(
        &wasm.bridge().machine().bus().main_ram[0x8000..0x8010],
        b"SEGA SEGAKATANA "
    );
    let _ = wasm.run_frame(0.5, true).expect("run GDI frame");
    assert!(read_main_ram_u32(wasm.bridge().machine(), smoke_addr::FRAME_COUNTER) >= 1);
}

#[test]
fn gaps_pci_bba_stateful_scratchpad_mar_linkchg_and_default_rtc_2000() {
    use crate::bus::LoopbackNetStub;
    use wasmulator_sound_aica::{DC_RTC_DEFAULT_SECONDS, DC_RTC_UNIX_EPOCH_OFFSET};

    let mut dc = DcMachine::new();

    // 1. Default AICA RTC is `2000-01-01 00:00:00 UTC` (`year >= 2000`, never < 2000 or 1970 underflow).
    let rtc_hi = dc.bus_mut().read32(0x0071_0000);
    let rtc_lo = dc.bus_mut().read32(0x0071_0004);
    let rtc_secs = (rtc_hi << 16) | (rtc_lo & 0xFFFF);
    assert_eq!(rtc_secs, DC_RTC_DEFAULT_SECONDS);
    assert_eq!(rtc_secs, 1_577_836_800);
    assert_eq!(rtc_secs - DC_RTC_UNIX_EPOCH_OFFSET, 946_684_800);

    // 2. KOS 2.3.0 `gaps_init()` GAPS RAM clear (`0x0184_0000..0x0184_6000`) must NOT alias
    //    into GAPS PCI bridge / RTL8139C registers at `0x0100_1400..0x0100_17FF`.
    assert_eq!(
        dc.bus_mut().read32(0x0100_141C),
        LoopbackNetStub::GAPS_DEFAULT_VERIFY_ID
    );
    dc.bus_mut().write32(0x0184_141C, 0x0000_0000);
    dc.bus_mut().write8(0x0184_141C, 0x00);
    dc.bus_mut().write16(0x0184_141E, 0x0000);
    dc.bus_mut().write32(0x0184_1708, 0xDEAD_BEEF);
    dc.bus_mut().write32(0x0184_170C, 0xCAFE_BABE);
    dc.bus_mut().write8(0x0184_1737, 0x00);
    assert_eq!(dc.bus_mut().read32(0x0100_141C), 0x4147_4553);
    assert_eq!(dc.bus_mut().read32(0x0100_1708), 0);
    assert_eq!(dc.bus_mut().read32(0x0100_170C), 0);
    assert_eq!(dc.bus_mut().read32(0x0184_141C), 0);

    // 3. KOS 2.3.0 `gaps_init()` stateful R/W verify sequence on `0xA100_141C` (`0x0100_141C`).
    let orig = dc.bus_mut().read32(0x0100_141C);
    assert_eq!(orig, 0x4147_4553);
    dc.bus_mut().write32(0x0100_141C, 0x55AA_FF00);
    assert_eq!(dc.bus_mut().read32(0x0100_141C), 0x55AA_FF00);
    dc.bus_mut().write32(0x0100_141C, 0xAA55_00FF);
    assert_eq!(dc.bus_mut().read32(0x0100_141C), 0xAA55_00FF);
    // Byte and halfword R/W on `0x141C..0x141F` match little-endian lanes.
    dc.bus_mut().write8(0x0100_141C, 0x11);
    dc.bus_mut().write16(0x0100_141E, 0x2233);
    assert_eq!(dc.bus_mut().read32(0x0100_141C), 0x2233_0011);
    assert_eq!(dc.bus_mut().read8(0x0100_141C), 0x11);
    assert_eq!(dc.bus_mut().read16(0x0100_141E), 0x2233);
    dc.bus_mut().write32(0x0100_141C, orig);
    assert_eq!(dc.bus_mut().read32(0x0100_141C), 0x4147_4553);

    // 4. KOS 2.3.0 `rtl_init()` stateful R/W verify on `RT_MAR0` (`0x1708`) and `RT_MAR4` (`0x170C`).
    dc.bus_mut().write32(0x0100_1708, 0x55AA_FF00);
    dc.bus_mut().write32(0x0100_170C, 0xAA55_00FF);
    assert_eq!(dc.bus_mut().read32(0x0100_1708), 0x55AA_FF00);
    assert_eq!(dc.bus_mut().read32(0x0100_170C), 0xAA55_00FF);
    dc.bus_mut().write8(0x0100_1709, 0x77);
    dc.bus_mut().write16(0x0100_170E, 0x8899);
    assert_eq!(dc.bus_mut().read32(0x0100_1708), 0x55AA_7700);
    assert_eq!(dc.bus_mut().read32(0x0100_170C), 0x8899_00FF);
    dc.bus_mut().write32(0x0100_1708, 0xFFFF_FFFF);
    dc.bus_mut().write32(0x0100_170C, 0xFFFF_FFFF);
    assert_eq!(dc.bus_mut().read32(0x0100_1708), 0xFFFF_FFFF);
    assert_eq!(dc.bus_mut().read32(0x0100_170C), 0xFFFF_FFFF);

    // 5. MII BMCR reset / restart auto-negotiation (`0x1762 = 0x9200`) signals `RT_INT_LINKCHG`
    //    (`0x0020`) into `RT_INTRSTATUS` (`0x173E`) and Holly `SB_ISTEXT` `EXPANSION`, then clears
    //    cleanly on W1C acknowledge.
    dc.bus_mut().write16(0x0100_173E, 0xFFFF);
    dc.bus_mut().write16(0x0100_173C, 0xC07F);
    assert_eq!(dc.bus_mut().holly.istext & istext::EXPANSION, 0);
    dc.bus_mut().write16(0x0100_1762, 0x9200);
    assert_eq!(dc.bus_mut().read16(0x0100_173E) & 0x0020, 0x0020);
    assert_ne!(dc.bus_mut().holly.istext & istext::EXPANSION, 0);
    assert_ne!(dc.bus_mut().read16(0x0100_1764) & 0x0004, 0); // BMSR link up
    dc.bus_mut().write16(0x0100_173E, 0x0020);
    assert_eq!(dc.bus_mut().read16(0x0100_173E) & 0x0020, 0);
    assert_eq!(dc.bus_mut().holly.istext & istext::EXPANSION, 0);

    // 6. Serde default compatibility for legacy JSON snapshots missing `gaps_141c`/`mar`,
    //    plus WMLT SaveState preservation and `reset()` restoration.
    let legacy_json = r#"{
        "mac": [0, 208, 241, 0, 0, 1],
        "cmd_reg": 12,
        "irq_mask": 0,
        "irq_status": 0,
        "loopback_fifo": [],
        "tx_packets": 0,
        "rx_packets": 0
    }"#;
    let parsed: LoopbackNetStub =
        serde_json::from_str(legacy_json).expect("deserialize legacy LoopbackNetStub JSON");
    assert_eq!(parsed.gaps_141c, 0x4147_4553);
    assert_eq!(parsed.mar, [0, 0]);

    dc.bus_mut().write32(0x0100_141C, 0x1234_5678);
    dc.bus_mut().write32(0x0100_1708, 0xCAFE_F00D);
    dc.bus_mut().write32(0x0100_170C, 0xBEEF_1234);
    let saved = save_machine_state(&dc, DC_SCHEMA_VERSION, true).expect("save WMLT");
    let mut restored = DcMachine::new();
    load_machine_state(
        &mut restored,
        &saved,
        DC_SCHEMA_VERSION,
        SchemaPolicy::StrictExact,
        true,
    )
    .expect("load WMLT");
    assert_eq!(restored.bus_mut().read32(0x0100_141C), 0x1234_5678);
    assert_eq!(restored.bus_mut().read32(0x0100_1708), 0xCAFE_F00D);
    assert_eq!(restored.bus_mut().read32(0x0100_170C), 0xBEEF_1234);

    restored.bus_mut().net_stub.reset();
    assert_eq!(restored.bus_mut().read32(0x0100_141C), 0x4147_4553);
    assert_eq!(restored.bus_mut().read32(0x0100_1708), 0);
    assert_eq!(restored.bus_mut().read32(0x0100_170C), 0);
}
