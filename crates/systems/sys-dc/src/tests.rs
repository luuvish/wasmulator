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

    // Mount synthetic GD-ROM disc and verify HLE BIOS `GDROM` syscall (`0x8C00_00BC`: CHECK_DRIVE + PIOREAD)!
    let mut asm = Sh4Asm::new(DC_BOOT_ENTRY_PC);
    // Call GDROM_CHECK_DRIVE (R6 = -1, R7 = 4, R4 = 0x8C06_1000)
    asm.mov_lit32(2, 0x8C00_00BC);
    asm.mov_l_load(2, 2);
    asm.mov_imm(6, -1);
    asm.mov_imm(7, 4);
    asm.mov_lit32(4, 0x8C06_1000);
    asm.jsr(2);
    asm.nop();
    // Call GDROM_SEND_COMMAND PIOREAD (R6 = -1, R7 = 0, R4 = 16, R5 = params @ 0x8C06_1020)
    asm.mov_lit32(5, 0x8C06_1020);
    asm.mov_lit32(0, 150); // FAD 150 (LBA 0 = IP.BIN)
    asm.mov_l_store(0, 5);
    asm.mov_imm(0, 1); // 1 sector
    asm.mov_l_store_disp(0, 1, 5);
    asm.mov_lit32(0, 0x8C06_2000); // dst
    asm.mov_l_store_disp(0, 2, 5);
    asm.mov_lit32(2, 0x8C00_00BC);
    asm.mov_l_load(2, 2);
    asm.mov_imm(6, -1);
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
