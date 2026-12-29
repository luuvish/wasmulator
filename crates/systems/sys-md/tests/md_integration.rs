// SPDX-License-Identifier: MIT
//! End-to-end integration tests for `wasmulator-md` booting the clean-room synthetic smoke ROM.

use wasmulator_core_api::{
    button_bits, FrameContext, InputFrame, Machine, MemoryBlockStorage, OwnedFramebuffer,
    VecAudioSink,
};
use wasmulator_md::{
    build_synthetic_smoke_rom, media_slots, smoke_addrs, MdMachine, MD_DISPLAY_HEIGHT,
    MD_DISPLAY_WIDTH,
};

fn run_frames(
    machine: &mut MdMachine,
    count: usize,
    input: InputFrame,
) -> (OwnedFramebuffer, VecAudioSink, u32) {
    let mut fb = OwnedFramebuffer::new_single(320, 480);
    let mut audio = VecAudioSink::with_capacity_frames(4096 * count.max(1));
    let mut last_audio = 0u32;
    for _ in 0..count {
        fb.begin_frame();
        let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
        let stats = machine.run_frame(&mut ctx).expect("run_frame succeeds");
        last_audio = stats.audio_frames_produced;
    }
    (fb, audio, last_audio)
}

#[test]
fn synthetic_smoke_rom_boots_video_audio_z80_input_and_sram() {
    let rom = build_synthetic_smoke_rom();
    assert_eq!(rom.len(), 65_536);

    let mut machine = MdMachine::new();
    let rom_storage = MemoryBlockStorage::new_read_only(rom);
    machine
        .mount_media(media_slots::CARTRIDGE, Box::new(rom_storage))
        .expect("mount cartridge");

    // Mount writable 8 KiB SRAM backing storage on Slot 1
    let save_storage = MemoryBlockStorage::new_writable(vec![0xFFu8; 8192]);
    machine
        .mount_media(media_slots::SAVE, Box::new(save_storage))
        .expect("mount save slot");

    let (fb1, audio1, last_audio_frames) = run_frames(&mut machine, 6, InputFrame::neutral());

    // 1. 68000 VINT & HINT interrupts both executed cleanly
    let wram = &machine.bus().wram;
    let frame_cnt = u16::from_be_bytes([wram[0], wram[1]]);
    let hint_cnt = u16::from_be_bytes([wram[2], wram[3]]);
    assert!(
        frame_cnt >= 5,
        "expected >=5 VINT increments, got {frame_cnt}"
    );
    assert!(
        hint_cnt >= 5,
        "expected >=5 HINT increments, got {hint_cnt}"
    );

    // 2. Z80 Sound Sub-CPU booted via BUSREQ/RESET and ticked heartbeat in Z80 RAM `$1000`
    let z80_heartbeat = machine.bus().z80_ram[usize::from(smoke_addrs::Z80_HEARTBEAT_ADDR)];
    assert!(
        z80_heartbeat > 0,
        "expected Z80 sound driver to increment heartbeat at $1000"
    );

    // 3. Video output: 320x224 with multiple colors & visible mid-frame HINT water palette split!
    let meta = fb1.meta(0).expect("display 0 present");
    assert_eq!(meta.width, MD_DISPLAY_WIDTH);
    assert_eq!(meta.height, MD_DISPLAY_HEIGHT);
    let pixels = fb1.buffer(0).expect("fb buffer");
    // Column x=0 of Tile 1 is transparent (color 0), exposing CRAM[0] backdrop!
    // Top half (y=10) renders sky CRAM[0]=0x0E62 -> [52, 116, 255, 255]
    // Bottom half (y=180, after HINT at line 111) renders underwater CRAM[0]=0x0A40 -> [0, 87, 172, 255]!
    let top_row_off = 10 * usize::from(MD_DISPLAY_WIDTH) * 4;
    let top_sky_px = &pixels[top_row_off..top_row_off + 4];
    let bottom_row_off = 180 * usize::from(MD_DISPLAY_WIDTH) * 4;
    let bottom_water_px = &pixels[bottom_row_off..bottom_row_off + 4];
    assert_eq!(top_sky_px, &[52, 116, 255, 255], "top half sky backdrop");
    assert_eq!(
        bottom_water_px,
        &[0, 87, 172, 255],
        "bottom half HINT underwater palette split"
    );
    // Sprite 0 is centered around (140, 96), check distinct rendered sprite pixel too
    let sprite_off = (100 * usize::from(MD_DISPLAY_WIDTH) + 144) * 4;
    let sprite_px = &pixels[sprite_off..sprite_off + 4];
    assert_ne!(
        top_sky_px, sprite_px,
        "Sprite 0 must render distinct color over BG"
    );
    assert_eq!(
        machine.bus().vdp.cram[0],
        0x0E62,
        "VINT restores sky color 0x0E62 at VBlank"
    );

    // 4. 48 kHz audio produced by YM2612 FM + SN76489 PSG (~801 stereo frames/frame at 59.92 Hz)
    assert!(
        (780..=825).contains(&last_audio_frames),
        "expected ~801 stereo frames at 48 kHz, got {last_audio_frames}"
    );
    let peak = audio1
        .samples()
        .iter()
        .fold(0.0f32, |acc, &s| acc.max(s.abs()));
    assert!(
        peak > 0.05,
        "expected audible YM2612+PSG waveform, got peak {peak}"
    );

    // 5. Controller input moves Sprite 0 right & down
    let initial_spr_x = u16::from_be_bytes([wram[4], wram[5]]);
    let initial_spr_y = u16::from_be_bytes([wram[6], wram[7]]);

    let mut right_down = InputFrame::neutral();
    right_down.pad_buttons[0] = button_bits::RIGHT | button_bits::DOWN;
    let (_fb2, _, _) = run_frames(&mut machine, 4, right_down);

    let moved_spr_x = u16::from_be_bytes([machine.bus().wram[4], machine.bus().wram[5]]);
    let moved_spr_y = u16::from_be_bytes([machine.bus().wram[6], machine.bus().wram[7]]);
    assert!(
        moved_spr_x > initial_spr_x,
        "holding RIGHT must increase Sprite 0 X ({initial_spr_x} -> {moved_spr_x})"
    );
    assert!(
        moved_spr_y > initial_spr_y,
        "holding DOWN must increase Sprite 0 Y ({initial_spr_y} -> {moved_spr_y})"
    );

    // 6. Battery SRAM wrote magic 0x5A + live frame counter, exports & flushes cleanly
    let exported_save = machine.export_media_bytes(media_slots::SAVE);
    assert_eq!(exported_save[0], 0x5A, "SRAM odd-lane index 0 = 0x5A");
    assert!(
        exported_save[1] >= 9,
        "SRAM odd-lane index 1 tracks frame counter (got {})",
        exported_save[1]
    );
    machine
        .flush_persistent_storage()
        .expect("flush persistent SRAM");
    assert!(
        !machine.bus().cart.as_ref().unwrap().is_save_dirty(),
        "dirty flag clears after flush_persistent_storage"
    );
}
