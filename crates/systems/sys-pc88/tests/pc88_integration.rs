// SPDX-License-Identifier: MIT
//! Comprehensive integration tests for the clean-room NEC PC-8801mkII SR / PC-8801MA system
//! engine (`wasmulator-pc88`, `SystemId::Pc88 = 10`).

use std::time::Instant;

use wasmulator_core_api::{
    button_bits, pointer_flags, BreakpointKind, DebugInspector, FrameContext, InputFrame, Machine,
    MemoryBlockStorage, NullAudioSink, OwnedFramebuffer, ResetKind, SystemId, VecAudioSink,
};
use wasmulator_cpu_z80::BusZ80;
use wasmulator_fdc_disk::{D88Image, D88MediaType};
use wasmulator_jis_font::{pc88_jis_to_rom_addr, pc88_kanji_rom_read};
use wasmulator_pc88::{
    build_synthetic_smoke_d88, build_t88_image, firmware_ids, media_slots, smoke_addrs,
    Pc88BootMode, Pc88Config, Pc88Machine, Pc88Profile, PC88_SCHEMA_VERSION,
};
use wasmulator_runtime_common::{
    load_machine_state, save_machine_state, CheatEngine, RewindBuffer, RewindConfig, SchemaPolicy,
};

fn run_frames_capture(
    machine: &mut Pc88Machine,
    frames: usize,
    input: &InputFrame,
) -> (Vec<u8>, Vec<f32>) {
    let mut video = OwnedFramebuffer::new_single(640, 400);
    let mut audio = VecAudioSink::with_capacity_frames(2048);
    let mut last_audio = Vec::new();
    for _ in 0..frames {
        audio.clear();
        let mut ctx = FrameContext::new(input, &mut video, &mut audio);
        machine.run_frame(&mut ctx).expect("run_frame");
        last_audio = audio.samples().to_vec();
    }
    (video.buffer(0).unwrap().to_vec(), last_audio)
}

#[test]
fn hle_ipl_d88_boot_dual_z80_alu_kanji_opn_and_opna() {
    let smoke_d88 = build_synthetic_smoke_d88();

    for profile in [Pc88Profile::Mk2Sr, Pc88Profile::Ma] {
        let mut machine = Pc88Machine::with_config(Pc88Config::for_profile(profile));
        machine
            .mount_media(
                media_slots::DRIVE_1,
                Box::new(MemoryBlockStorage::new_writable(smoke_d88.clone())),
            )
            .expect("mount smoke .d88 in Drive 1");
        machine.reset(ResetKind::Hard);

        let mut input = InputFrame::neutral();
        // Hold 'A' (Row 2 col 1), SPACE (Row 9 col 6), Joypad UP + Trigger A
        input.keyboard_matrix[2] = 1 << 1;
        input.keyboard_matrix[9] = 1 << 6;
        input.set_button(0, button_bits::UP | button_bits::A, true);

        let (pixels, audio) = run_frames_capture(&mut machine, 6, &input);

        // Verify IPL Sector 1 booted via PPI + uPD765A and loaded Stage 2 Sectors 2..=3 to $9000
        let ram = &machine.bus().main_ram;
        assert_eq!(
            ram[usize::from(smoke_addrs::STAGE2_MAGIC)],
            0x88,
            "Stage 2 smoke magic must be set for {profile:?}"
        );
        assert_eq!(
            ram[usize::from(smoke_addrs::ALU_COMPARE_OK)],
            0xFF,
            "Hardware ALU 3-plane color compare must return 0xFF for {profile:?}"
        );
        assert_ne!(
            ram[usize::from(smoke_addrs::KANJI_L1_CHECKSUM)],
            0,
            "JIS Kanji Level 1 ($E8..=$EB) fetch must be non-zero"
        );
        assert_ne!(
            ram[usize::from(smoke_addrs::KANJI_L2_CHECKSUM)],
            0,
            "JIS Kanji Level 2 ($EC..=$EF) fetch must be non-zero"
        );

        // Verify ALU VRAM-to-VRAM 3-plane latch copy duplicated row 0 ($C000) to row 16 ($C500)
        assert_eq!(machine.bus().video.gvram[0x0500], 0xFF); // Plane B
        assert_eq!(machine.bus().video.gvram[16_384 + 0x0500], 0x00); // Plane R
        assert_eq!(machine.bus().video.gvram[32_768 + 0x0500], 0xFF); // Plane G

        // Verify all 3 hardware IM 2 interrupt sources fired cleanly (VRTC, 600Hz, OPN/OPNA Timer)
        assert!(
            ram[usize::from(smoke_addrs::IRQ_VRTC_COUNT)] >= 4,
            "VRTC IM 2 IRQ must fire once per frame (got {})",
            ram[usize::from(smoke_addrs::IRQ_VRTC_COUNT)]
        );
        assert!(
            ram[usize::from(smoke_addrs::IRQ_TIMER_COUNT)] >= 20,
            "600 Hz Timer IM 2 IRQ must fire regularly (got {})",
            ram[usize::from(smoke_addrs::IRQ_TIMER_COUNT)]
        );
        assert!(
            ram[usize::from(smoke_addrs::IRQ_OPN_COUNT)] >= 1,
            "OPN/OPNA FM Timer A IM 2 IRQ must fire (got {})",
            ram[usize::from(smoke_addrs::IRQ_OPN_COUNT)]
        );

        // Verify 12x8 active-low keyboard matrix and OPN Joypad readback
        assert_eq!(
            ram[usize::from(smoke_addrs::KEY_ROW2)],
            !(1u8 << 1),
            "Keyboard Row 2 active-low bit 1 ('A') must be clear"
        );
        assert_eq!(
            ram[usize::from(smoke_addrs::KEY_ROW9)],
            !(1u8 << 6),
            "Keyboard Row 9 active-low bit 6 (SPACE) must be clear"
        );
        assert_eq!(
            ram[usize::from(smoke_addrs::JOY_PORT_A)] & 0x0F,
            0x0E,
            "OPN Joypad Port A active-low UP (bit 0) must be clear"
        );
        assert_eq!(
            ram[usize::from(smoke_addrs::JOY_PORT_B)] & 0x03,
            0x02,
            "OPN Joypad Port B active-low Trigger A (bit 0) must be clear"
        );

        // Verify 640x400 analog 512-color framebuffer: pixel (0,0) = Pal 5 (R=1->36, G=6->219, B=7->255)
        assert_eq!(pixels.len(), 640 * 400 * 4);
        assert_eq!(&pixels[0..4], &[36, 219, 255, 255]);

        // Verify audible 48 kHz stereo OPN/OPNA output (~866 stereo frames = ~1732 f32 samples)
        assert!(
            audio.len() >= 1600,
            "expected ~866 stereo frames at 48 kHz, got {} samples",
            audio.len()
        );
        assert!(
            audio.iter().any(|&s| s.abs() > 0.02),
            "OPN/OPNA audio must be audible for {profile:?}"
        );

        // Verify Sub-CPU Z80 actually executed in lockstep with Main CPU
        assert!(machine.sub_cpu().cycles > 0);
    }
}

#[test]
fn hle_n88_basic_boot_without_media_renders_ank_and_kanji_and_echoes_keyboard() {
    let mut machine = Pc88Machine::new();
    let neutral = InputFrame::neutral();
    let (pixels_before, _) = run_frames_capture(&mut machine, 3, &neutral);

    // Must render non-black pixels from both TVRAM ANK text and GVRAM JIS Kanji glyphs
    let non_bg = pixels_before
        .chunks_exact(4)
        .filter(|px| px[0] > 40 || px[1] > 40 || px[2] > 80)
        .count();
    assert!(
        non_bg > 2_000,
        "HLE N88-BASIC screen with JIS Kanji must draw crisp glyphs (got {non_bg} lit px)"
    );

    // Press Shift + 'A' (Row 8 col 6 + Row 2 col 1) -> echoes 'A' into TVRAM cursor row 8 col 2
    let mut key_in = InputFrame::neutral();
    key_in.keyboard_matrix[8] = 1 << 6; // SHIFT
    key_in.keyboard_matrix[2] = 1 << 1; // A
    let _ = run_frames_capture(&mut machine, 2, &key_in);

    let tvram_cell = machine.bus().video.tvram[0x03C8 + 8 * 120 + 2];
    assert_eq!(tvram_cell, b'A', "HLE BASIC prompt must echo typed 'A'");
}

#[test]
fn dual_drive_d88_hot_swap_write_copy_format_dirty_flush_and_export() {
    let d1_bytes = D88Image::new_blank(D88MediaType::TwoD, "DISK-ONE").to_bytes();
    let d2_bytes = D88Image::new_blank(D88MediaType::TwoD, "DISK-TWO").to_bytes();

    let mut machine = Pc88Machine::new();
    machine
        .mount_media(
            media_slots::DRIVE_1,
            Box::new(MemoryBlockStorage::new_writable(d1_bytes)),
        )
        .unwrap();
    machine
        .mount_media(
            media_slots::DRIVE_2,
            Box::new(MemoryBlockStorage::new_writable(d2_bytes)),
        )
        .unwrap();

    // Helper driving Main CPU PPI ports $FC..=$FF using authentic PC-8801 ($91) protocol:
    // Main sends via Port B ($FD) with ATN latch ($0F -> wait RFD -> $0E -> $FD -> DAV $09/$08)
    // and receives via Port A ($FC) with RFD ($0B/$0A) and DAC ($0D/$0C).
    let ppi_send = |m: &mut Pc88Machine, byte: u8, atn: bool| {
        if atn {
            m.bus_mut().write_io(0xFF, 0x0F); // ATN = 1
            assert_ne!(m.bus_mut().read_io(0xFE) & 0x02, 0);
            m.bus_mut().write_io(0xFF, 0x0E); // ATN = 0 (latched across ATN=0 -> DAV=1)
        } else {
            assert_ne!(m.bus_mut().read_io(0xFE) & 0x02, 0);
        }
        m.bus_mut().write_io(0xFD, byte); // Port B ($FD)
        m.bus_mut().write_io(0xFF, 0x09); // DAV = 1
        assert_ne!(m.bus_mut().read_io(0xFE) & 0x04, 0);
        m.bus_mut().write_io(0xFF, 0x08); // DAV = 0
        assert_eq!(m.bus_mut().read_io(0xFE) & 0x04, 0);
    };
    let ppi_recv = |m: &mut Pc88Machine| -> u8 {
        m.bus_mut().write_io(0xFF, 0x0B); // RFD = 1
        assert_ne!(m.bus_mut().read_io(0xFE) & 0x01, 0);
        m.bus_mut().write_io(0xFF, 0x0A); // RFD = 0
        let b = m.bus_mut().read_io(0xFC); // Port A ($FC)
        m.bus_mut().write_io(0xFF, 0x0D); // DAC = 1
        assert_eq!(m.bus_mut().read_io(0xFE) & 0x01, 0);
        m.bus_mut().write_io(0xFF, 0x0C); // DAC = 0
        b
    };

    // 0x14 Device Status -> both Drive 0 & Drive 1 mounted (0x03)
    ppi_send(&mut machine, 0x14, true);
    assert_eq!(ppi_recv(&mut machine), 0x03);

    // 0x07 Drive Status (0 params) -> drives 0 & 1 connected (0x30) + mounted (0x03) = 0x33
    ppi_send(&mut machine, 0x07, true);
    assert_eq!(ppi_recv(&mut machine), 0x33);

    // 0x11 Fast Write: 1 sector to Drive 0, Track 1 (Cyl 0 Head 1), Sector 3
    ppi_send(&mut machine, 0x11, true);
    ppi_send(&mut machine, 1, false);
    ppi_send(&mut machine, 0, false);
    ppi_send(&mut machine, 1, false);
    ppi_send(&mut machine, 3, false);
    for i in 0..256u16 {
        ppi_send(&mut machine, ((i * 3) ^ 0x55) as u8, false);
    }

    // 0x04 Copy: copy Drive 0 Track 1 Sector 3 -> Drive 1 Track 2 Sector 4
    ppi_send(&mut machine, 0x04, true);
    ppi_send(&mut machine, 1, false);
    ppi_send(&mut machine, 0, false);
    ppi_send(&mut machine, 1, false);
    ppi_send(&mut machine, 3, false);
    ppi_send(&mut machine, 1, false);
    ppi_send(&mut machine, 2, false);
    ppi_send(&mut machine, 4, false);

    // 0x06 Result Status -> 0x00 OK
    ppi_send(&mut machine, 0x06, true);
    assert_eq!(ppi_recv(&mut machine), 0x00);

    // 0x05 Format Track on Drive 1 Track 3
    ppi_send(&mut machine, 0x05, true);
    ppi_send(&mut machine, 1, false);
    ppi_send(&mut machine, 3, false);
    ppi_send(&mut machine, 0x06, true);
    assert_eq!(ppi_recv(&mut machine), 0x00);

    // Verify dirty tracking & flush + export_media persistence on both drives!
    let mut video = OwnedFramebuffer::new_single(640, 400);
    let mut audio = NullAudioSink::default();
    let input = InputFrame::neutral();
    let mut ctx = FrameContext::new(&input, &mut video, &mut audio).with_present_video(false);
    let stats = machine.run_frame(&mut ctx).unwrap();
    assert!(
        stats.persistent_dirty,
        "writable .d88 edits must report persistent_dirty"
    );

    machine
        .flush_persistent_storage()
        .expect("flush dirty .d88");

    let exported_d2 = machine.export_media_bytes(media_slots::DRIVE_2);
    let parsed_d2 = D88Image::parse(&exported_d2).expect("parse exported Drive 2 .d88");
    let (_, copied) = parsed_d2
        .find_sector(2, 1, 0, 4, 1)
        .expect("copied sector on Drive 2 Track 2 Sector 4");
    assert_eq!(copied.data[0], 0x55);
    assert_eq!(copied.data[1], 3 ^ 0x55);

    // Hot-swap eject Drive 2 -> 0x14 Device Status drops to 0x01
    machine.eject_media(media_slots::DRIVE_2).unwrap();
    ppi_send(&mut machine, 0x14, true);
    assert_eq!(ppi_recv(&mut machine), 0x01);
}

#[test]
fn video_modes_scanlines_highres_400_crtc_attrs_and_kanji_ports() {
    let mut machine = Pc88Machine::new();
    let input = InputFrame::neutral();
    // Boot 1 frame first so HLE N88-BASIC initialization completes cleanly
    let _ = run_frames_capture(&mut machine, 1, &input);

    // 1. Verify scanlines_200 toggle takes effect immediately without hard reset
    machine.bus_mut().video.analog_palette = true;
    machine.bus_mut().video.port_31 = 0x19;
    machine.bus_mut().video.crtc.display_enabled = false;
    machine.bus_mut().video.write_palette(3, (7 << 3) | 7); // R=7, B=7
    machine.bus_mut().video.write_palette(3, 0x40); // G=0 -> Magenta (255, 0, 255)
    machine.bus_mut().video.gvram[0] = 0xFF; // B
    machine.bus_mut().video.gvram[16_384] = 0xFF; // R -> Color 3

    machine.set_pc88_profile(Pc88Profile::Mk2Sr, Pc88BootMode::V2, false);
    let (px_no_sl, _) = run_frames_capture(&mut machine, 1, &input);
    let odd_row_off = 640 * 4;
    assert_eq!(&px_no_sl[0..4], &[255, 0, 255, 255]);
    assert_eq!(&px_no_sl[odd_row_off..odd_row_off + 4], &[255, 0, 255, 255]);

    machine.set_pc88_profile(Pc88Profile::Mk2Sr, Pc88BootMode::V2, true);
    let (px_sl, _) = run_frames_capture(&mut machine, 1, &input);
    assert_eq!(&px_sl[0..4], &[255, 0, 255, 255]);
    assert_eq!(
        &px_sl[odd_row_off..odd_row_off + 4],
        &[255 >> 2, 0, 255 >> 2, 255]
    );

    // 2. Verify 640x400 high-resolution monochrome mode (bit 4=0, bit 0=0, bit 3=1 -> $31 = 0x08)
    machine.bus_mut().video.port_31 = 0x08;
    machine.bus_mut().video.gvram.fill(0);
    machine.bus_mut().video.gvram[0] = 0x80; // Top half (y=0, x=0) in Plane 0
    machine.bus_mut().video.gvram[16_384] = 0x80; // Bottom half (y=200, x=0) in Plane 1
    let bus = machine.bus_mut();
    bus.video.render_frame(&bus.main_ram);
    assert_eq!(
        &machine.bus().video.framebuffer[0..4],
        &[255, 255, 255, 255]
    );
    let y200_off = 200 * 640 * 4;
    assert_eq!(
        &machine.bus().video.framebuffer[y200_off..y200_off + 4],
        &[255, 255, 255, 255]
    );

    // 3. Verify Kanji ROM Level 1 ($E8..=$EB) & Level 2 ($EC..=$EF) match wasmulator-jis-font bit-for-bit
    for jis in [0x0041u16, 0x2121, 0x467C, 0x5021, 0x7021] {
        let (lvl2, base) = pc88_jis_to_rom_addr(jis).expect("valid JIS code");
        let (p_lo, p_hi, p_st) = if lvl2 {
            (0xEC, 0xED, 0xEE)
        } else {
            (0xE8, 0xE9, 0xEA)
        };
        for row in 0..4u16 {
            let addr = base + row;
            machine.bus_mut().write_io(p_lo, (addr & 0xFF) as u8);
            machine.bus_mut().write_io(p_hi, (addr >> 8) as u8);
            machine.bus_mut().write_io(p_st, 0);
            let left = machine.bus_mut().read_io(p_hi);
            let right = machine.bus_mut().read_io(p_lo);
            assert_eq!((left, right), pc88_kanji_rom_read(lvl2, u32::from(addr)));
        }
    }
}

#[test]
fn cassette_t88_and_cmt_usart_and_controls() {
    let mut header = vec![0xD3u8; 10];
    header.extend_from_slice(b"TAPE88");
    let block2 = [0xAAu8, 0xBB, 0xCC, 0xDD];
    let t88 = build_t88_image(&[&header, &block2]);

    let mut machine = Pc88Machine::new();
    machine
        .mount_media(
            media_slots::CASSETTE,
            Box::new(MemoryBlockStorage::new_read_only(t88)),
        )
        .expect("mount .t88");

    let st = machine.cassette_status_json();
    assert!(st.contains("\"loaded\":true"));
    assert!(st.contains("\"name\":\"TAPE88\""));
    assert!(st.contains("\"blockCount\":2"));

    // Turn cassette motor ON via port $30 bit 2
    machine.bus_mut().write_io(0x30, 0x05);
    machine.bus_mut().cassette.step_cycles(4_096);
    assert_ne!(machine.bus_mut().read_io(0x21) & 0x02, 0); // RxRDY
    assert_eq!(machine.bus_mut().read_io(0x20), 0xD3);

    machine.cassette_fast_forward();
    assert!(machine.cassette_status_json().contains("\"blockIndex\":1"));
    machine.bus_mut().cassette.step_cycles(5_000);
    assert_eq!(machine.bus_mut().read_io(0x20), 0xAA);

    machine.cassette_rewind();
    assert!(machine.cassette_status_json().contains("\"byteOffset\":0"));

    // Mount raw .cmt image
    let cmt = vec![0x11u8, 0x22, 0x33, 0x44];
    machine
        .mount_media(
            media_slots::CASSETTE,
            Box::new(MemoryBlockStorage::new_read_only(cmt)),
        )
        .expect("mount .cmt");
    machine.bus_mut().write_io(0x30, 0x05);
    machine.bus_mut().cassette.step_cycles(5_000);
    assert_eq!(machine.bus_mut().read_io(0x20), 0x11);
}

#[test]
fn bus_mouse_4nibble_strobe_exram_512k_and_text_window() {
    let mut machine = Pc88Machine::new();

    // 1. PC-8801 Relative Bus Mouse via OPN $0E/$0F + $40 bit 6 strobe
    let mut input = InputFrame::neutral();
    input.pointer_flags = pointer_flags::ACTIVE | pointer_flags::RELATIVE;
    input.pointer_x = 12; // -12 = 0xF4 (high nibble 0xF, low nibble 0x4)
    input.pointer_y = -5; // +5  = 0x05 (high nibble 0x0, low nibble 0x5)
    input.pointer_buttons = 0x01; // Left button pressed
    machine.bus_mut().set_input_frame(&input);

    let read_opn_reg = |m: &mut Pc88Machine, reg: u8| -> u8 {
        m.bus_mut().write_io(0x44, reg);
        m.bus_mut().read_io(0x45)
    };

    // Strobe rising -> X high nibble (0xF)
    machine.bus_mut().write_io(0x40, 0x40);
    assert_eq!(read_opn_reg(&mut machine, 0x0E) & 0x0F, 0x0F);
    // Strobe falling -> X low nibble (0x4)
    machine.bus_mut().write_io(0x40, 0x00);
    assert_eq!(read_opn_reg(&mut machine, 0x0E) & 0x0F, 0x04);
    // Strobe rising -> Y high nibble (0x0)
    machine.bus_mut().write_io(0x40, 0x40);
    assert_eq!(read_opn_reg(&mut machine, 0x0E) & 0x0F, 0x00);
    // Strobe falling -> Y low nibble (0x5)
    machine.bus_mut().write_io(0x40, 0x00);
    assert_eq!(read_opn_reg(&mut machine, 0x0E) & 0x0F, 0x05);
    // Left mouse button active-low bit 0 on OPN Port B ($0F)
    assert_eq!(read_opn_reg(&mut machine, 0x0F) & 0x03, 0x02);

    // 2. Expanded RAM 512 KiB (16 banks x 32 KiB via $E2/$E3)
    machine.bus_mut().write_io(0xE2, 0x11); // Enable ExRAM Read + Write at $0000..=$7FFF
    for bank in 0..16u8 {
        machine.bus_mut().write_io(0xE3, bank);
        machine
            .bus_mut()
            .write_mem(0x1234, bank.wrapping_mul(13) ^ 0xA5);
    }
    for bank in 0..16u8 {
        machine.bus_mut().write_io(0xE3, bank);
        assert_eq!(
            machine.bus_mut().read_mem(0x1234),
            bank.wrapping_mul(13) ^ 0xA5
        );
    }
    machine.bus_mut().write_io(0xE2, 0x00);

    // 3. Text Window ($70 / $78) maps $8000..=$83FF in ROM mode ($31 bit 1 == 0)
    machine.bus_mut().write_io(0x31, 0x19); // ROM mode
    machine.bus_mut().main_ram[0xA505] = 0x77;
    machine.bus_mut().main_ram[0xA605] = 0x88;
    machine.bus_mut().write_io(0x70, 0xA5);
    assert_eq!(machine.bus_mut().read_mem(0x8005), 0x77);
    machine.bus_mut().write_io(0x78, 0x00); // Increment text window -> 0xA6
    assert_eq!(machine.bus_mut().read_io(0x70), 0xA6);
    assert_eq!(machine.bus_mut().read_mem(0x8005), 0x88);
}

#[test]
fn byo_firmware_override_and_clear_without_slot_conflicts() {
    let mut machine = Pc88Machine::new();

    // 1. Mount custom BYO pc88-n88 (32 KiB): writes 0x42 to $B000 then halts cleanly
    let mut byo_n88 = vec![0x00u8; 32_768];
    byo_n88[0..7].copy_from_slice(&[
        0x3E, 0x42, // LD A, $42
        0x32, 0x00, 0xB0, // LD ($B000), A
        0x76, // HALT
        0x18, // JR ...
    ]);
    machine
        .mount_firmware(firmware_ids::N88, byo_n88)
        .expect("mount pc88-n88");

    // 2. Mount all 4 Ext ROMs (pc88-n88-0..3) with unique markers at $6000
    for (idx, slot) in [
        firmware_ids::N88_0,
        firmware_ids::N88_1,
        firmware_ids::N88_2,
        firmware_ids::N88_3,
    ]
    .iter()
    .enumerate()
    {
        let mut ext = vec![0xE0 + idx as u8; 8_192];
        ext[0] = 0xA0 + idx as u8;
        machine.mount_firmware(slot, ext).expect("mount ext rom");
    }

    // 3. Mount synthetic BYO Sub-CPU Disk ROM (pc88-disk): writes 0x99 to Sub-RAM $4000 then loops
    let mut byo_disk = vec![0x00u8; 2_048];
    byo_disk[0..7].copy_from_slice(&[
        0x3E, 0x99, // LD A, $99
        0x32, 0x00, 0x40, // LD ($4000), A
        0x18, 0xFE, // JR -2
    ]);
    machine
        .mount_firmware(firmware_ids::DISK, byo_disk)
        .expect("mount pc88-disk");

    // 4. Mount synthetic BYO Kanji ROM (256 KiB): custom pattern at Level 1 word 0x1000
    let mut byo_kanji = vec![0x00u8; 262_144];
    byo_kanji[0x1000 * 2] = 0x5A; // Left ($E9)
    byo_kanji[0x1000 * 2 + 1] = 0xA5; // Right ($E8)
    machine
        .mount_firmware(firmware_ids::KANJI, byo_kanji)
        .expect("mount pc88-kanji");

    machine.reset(ResetKind::Hard);
    let _ = run_frames_capture(&mut machine, 1, &InputFrame::neutral());

    // BYO N88 executed directly (no HLE traps!)
    assert_eq!(machine.bus().main_ram[0xB000], 0x42);
    // BYO Sub-CPU Disk ROM executed directly on Sub Z80!
    assert_eq!(machine.bus().sub.ram[0x0000], 0x99);

    // Verify all 4 Ext ROM banks switch cleanly via $71 (bit 0=0) + $32 (bits 1..0)
    machine.bus_mut().write_io(0x31, 0x19); // ROM mode
    machine.bus_mut().write_io(0x71, 0xFE); // Enable Ext ROM at $6000..=$7FFF
    for idx in 0..4u8 {
        machine.bus_mut().write_io(0x32, idx);
        assert_eq!(machine.bus_mut().read_mem(0x6000), 0xA0 + idx);
    }

    // Verify BYO Kanji ROM overrides embedded jis-font
    machine.bus_mut().write_io(0xE8, 0x00);
    machine.bus_mut().write_io(0xE9, 0x10);
    machine.bus_mut().write_io(0xEA, 0x00);
    assert_eq!(machine.bus_mut().read_io(0xE9), 0x5A);
    assert_eq!(machine.bus_mut().read_io(0xE8), 0xA5);

    // Clear all BYO firmware -> clean fallback to HLE / embedded jis-font!
    for slot in [
        firmware_ids::N88,
        firmware_ids::N88_0,
        firmware_ids::N88_1,
        firmware_ids::N88_2,
        firmware_ids::N88_3,
        firmware_ids::DISK,
        firmware_ids::KANJI,
    ] {
        machine.clear_firmware(slot).expect("clear_firmware");
    }
    assert!(machine.bus().using_hle_main_rom());
    assert!(machine.bus().sub.using_hle_disk_bios());
    machine.bus_mut().write_io(0xE8, 0x00);
    machine.bus_mut().write_io(0xE9, 0x10);
    assert_eq!(
        (
            machine.bus_mut().read_io(0xE9),
            machine.bus_mut().read_io(0xE8)
        ),
        pc88_kanji_rom_read(false, 0x1000)
    );
}

#[test]
fn savestate_split_run_determinism_under_10ms_and_rewind_roundtrip() {
    let smoke_d88 = build_synthetic_smoke_d88();

    for profile in [Pc88Profile::Mk2Sr, Pc88Profile::Ma] {
        // Machine A: continuous 16-frame run
        let mut ma = Pc88Machine::with_config(Pc88Config::for_profile(profile));
        ma.mount_media(
            media_slots::DRIVE_1,
            Box::new(MemoryBlockStorage::new_writable(smoke_d88.clone())),
        )
        .unwrap();
        ma.reset(ResetKind::Hard);

        // Machine B: split at frame 8 -> SaveState -> LoadState -> run 8 more frames
        let mut mb = Pc88Machine::with_config(Pc88Config::for_profile(profile));
        mb.mount_media(
            media_slots::DRIVE_1,
            Box::new(MemoryBlockStorage::new_writable(smoke_d88.clone())),
        )
        .unwrap();
        mb.reset(ResetKind::Hard);

        let mut input = InputFrame::neutral();
        input.keyboard_matrix[2] = 1 << 3; // 'C'

        let _ = run_frames_capture(&mut ma, 8, &input);
        let _ = run_frames_capture(&mut mb, 8, &input);

        // Measure SaveState capture + WMLT encode latency (budget <= 10 ms in release; relaxed in debug)
        let t0 = Instant::now();
        let wmlt = save_machine_state(&mb, PC88_SCHEMA_VERSION, true).expect("save_machine_state");
        let save_ms = t0.elapsed().as_secs_f64() * 1_000.0;
        let budget_ms = if cfg!(debug_assertions) { 100.0 } else { 10.0 };
        eprintln!(
            "PC-88 SaveState ({profile:?}) compressed={} B, elapsed={save_ms:.3} ms",
            wmlt.len()
        );
        assert!(
            save_ms <= budget_ms,
            "PC-88 SaveState ({profile:?}) took {save_ms:.2} ms (budget <= {budget_ms} ms)"
        );

        load_machine_state(
            &mut mb,
            &wmlt,
            PC88_SCHEMA_VERSION,
            SchemaPolicy::StrictExact,
            true,
        )
        .expect("load_machine_state");

        // Run remaining 8 frames with changed input
        input.keyboard_matrix[9] = 1 << 6; // SPACE
        let (px_a, aud_a) = run_frames_capture(&mut ma, 8, &input);
        let (px_b, aud_b) = run_frames_capture(&mut mb, 8, &input);

        assert_eq!(
            px_a, px_b,
            "split-run pixels must be bit-identical ({profile:?})"
        );
        assert_eq!(
            aud_a, aud_b,
            "split-run audio must be bit-identical ({profile:?})"
        );

        let sa = save_machine_state(&ma, PC88_SCHEMA_VERSION, false).unwrap();
        let sb = save_machine_state(&mb, PC88_SCHEMA_VERSION, false).unwrap();
        assert_eq!(
            sa, sb,
            "final SaveState bytes must be bit-identical ({profile:?})"
        );
    }

    // 1-Frame Stride Dirty-Page Rewind round-trip determinism
    let mut machine = Pc88Machine::new();
    machine
        .mount_media(
            media_slots::DRIVE_1,
            Box::new(MemoryBlockStorage::new_writable(smoke_d88)),
        )
        .unwrap();
    machine.reset(ResetKind::Hard);

    let mut rewind = RewindBuffer::new(RewindConfig {
        enabled: true,
        max_bytes: 16 * 1024 * 1024,
        stride: 1,
        schema_version: PC88_SCHEMA_VERSION,
    });
    let mut video = OwnedFramebuffer::new_single(640, 400);
    let mut audio = VecAudioSink::with_capacity_frames(2048);

    let mut frame_inputs = Vec::new();
    let mut target_px_at_12 = Vec::new();
    let mut target_aud_at_12 = Vec::new();

    for f in 0..15usize {
        let mut inp = InputFrame::neutral();
        if f % 3 == 0 {
            inp.keyboard_matrix[2] = 1 << ((f % 7) + 1);
        }
        frame_inputs.push(inp);

        audio.clear();
        let mut ctx = FrameContext::new(&inp, &mut video, &mut audio);
        let st = machine.run_frame(&mut ctx).unwrap();
        rewind
            .record_machine_frame(&mut machine, st.frame_number, inp)
            .expect("record rewind frame");

        if f == 12 {
            target_px_at_12 = video.buffer(0).unwrap().to_vec();
            target_aud_at_12 = audio.samples().to_vec();
        }
    }

    // Rewind 9 frames from frame 15 -> lands at frame 6, replay frames 6..=12, verify bit-exact at frame 12!
    let landed = rewind
        .rewind_frames(9, &mut machine, &mut video)
        .expect("rewind 9 frames");
    assert_eq!(landed, 6);

    for inp in &frame_inputs[6..=12] {
        audio.clear();
        let mut ctx = FrameContext::new(inp, &mut video, &mut audio);
        machine.run_frame(&mut ctx).unwrap();
    }
    assert_eq!(
        video.buffer(0).unwrap(),
        target_px_at_12.as_slice(),
        "replayed pixels after Rewind must be bit-identical"
    );
    assert_eq!(
        audio.samples(),
        target_aud_at_12.as_slice(),
        "replayed audio after Rewind must be bit-identical"
    );
}

#[test]
fn debug_inspector_dual_z80_and_raw_ram_cheats() {
    let mut machine = Pc88Machine::new();
    assert_eq!(machine.cpu_count(), 2);

    // Main Z80 (CPU 0) & Sub Z80 (CPU 1) register read/write + disassembly
    assert!(machine.write_register(0, "BC", 0x1234));
    assert!(machine.write_register(1, "DE", 0x5678));
    let main_regs = machine.read_registers(0);
    let sub_regs = machine.read_registers(1);
    assert!(main_regs
        .iter()
        .any(|r| r.name == "BC" && r.value == 0x1234));
    assert!(sub_regs.iter().any(|r| r.name == "DE" && r.value == 0x5678));

    let d_main = machine.disassemble(0, 0x0000, 4);
    let d_sub = machine.disassemble(1, 0x0000, 3);
    assert_eq!(d_main.len(), 4);
    assert_eq!(d_sub.len(), 3);

    // All 8 memory regions inspectable & writable (regions 0..=6)
    let regions = machine.memory_regions();
    assert_eq!(regions.len(), 8);
    assert_eq!(regions[0].name, "MAIN_RAM");
    assert_eq!(regions[2].name, "GVRAM");
    assert_eq!(regions[3].name, "TVRAM");
    assert_eq!(regions[4].name, "EX_RAM");
    assert_eq!(regions[5].name, "SUB_RAM");

    assert_eq!(machine.write_memory(0, 0xB200, &[0xDE, 0xAD]), 2);
    let mut buf = [0u8; 2];
    assert_eq!(machine.read_memory(0, 0xB200, &mut buf), 2);
    assert_eq!(buf, [0xDE, 0xAD]);

    // Video debug snapshot exposes CRTC/ALU/OPN/FDD registers
    let vid_snap = machine.inspect_video_state();
    assert_eq!(vid_snap.palettes_rgba.len(), 8);
    assert!(vid_snap.extra_registers.iter().any(|r| r.name == "ALU1_34"));
    assert!(vid_snap.extra_registers.iter().any(|r| r.name == "FDC_MSR"));

    // Breakpoint management on CPU 0 & CPU 1
    let bp0 = machine.set_breakpoint(0, 0x0100, BreakpointKind::Execute);
    let bp1 = machine.set_breakpoint(1, 0x0004, BreakpointKind::Execute);
    assert_eq!(machine.list_breakpoints().len(), 2);
    let mut video = OwnedFramebuffer::new_single(640, 400);
    let mut audio = NullAudioSink::default();
    let input = InputFrame::neutral();
    let mut ctx = FrameContext::new(&input, &mut video, &mut audio).with_present_video(false);
    let step = machine.step_cycles(500, &mut ctx).unwrap();
    assert_eq!(step.hit_breakpoint, Some(bp0));
    machine.clear_breakpoint(bp0);
    machine.clear_breakpoint(bp1);
    assert!(machine.list_breakpoints().is_empty());

    // Raw RAM cheats routed via SystemId::Pc88
    let mut engine = CheatEngine::new();
    engine
        .parse_and_add(SystemId::Pc88, "HpMax", "B300:16:03E7")
        .expect("parse PC-88 Raw RAM cheat");
    machine.sync_cheats(engine.table());
    assert_eq!(machine.bus().main_ram[0xB300], 0xE7);
    assert_eq!(machine.bus().main_ram[0xB301], 0x03);
}

#[test]
fn crtc_text_attributes_15khz_mode_beeper_and_opna_detection() {
    // 1. Verify YM2203 (Mk2Sr) vs YM2608 (Ma) hardware ID & extended port detection
    let mut mk2 = Pc88Machine::with_config(Pc88Config::for_profile(Pc88Profile::Mk2Sr));
    assert_eq!(mk2.bus_mut().read_io(0x46), 0xFF);
    assert_eq!(mk2.bus_mut().read_io(0x47), 0xFF);
    assert_eq!(mk2.bus_mut().read_io(0x6E), 0x80); // 4 MHz

    let mut ma = Pc88Machine::with_config(Pc88Config::for_profile(Pc88Profile::Ma));
    ma.bus_mut().write_io(0x44, 0xFF);
    assert_eq!(ma.bus_mut().read_io(0x45), 0x01); // YM2608 Device ID
    assert_eq!(ma.bus_mut().read_io(0x6E), 0x00); // 8 MHz

    // 2. Verify PC-8801 15 kHz N-mode (60.05 Hz -> ~800 stereo 48 kHz frames/frame) & Beeper ($40 bit 5)
    mk2.set_pc88_profile(Pc88Profile::Mk2Sr, Pc88BootMode::N, false);
    assert_eq!(mk2.descriptor().native_fps_num, 6005);
    assert_eq!(mk2.descriptor().native_fps_den, 100);
    assert_ne!(mk2.bus_mut().read_io(0x40) & 0x02, 0); // 15 kHz CRT flag
    mk2.bus_mut().write_io(0x40, 0x20); // Beeper ON
    let (_, beep_audio) = run_frames_capture(&mut mk2, 1, &InputFrame::neutral());
    assert!(
        (780..=820).contains(&(beep_audio.len() / 2)),
        "15 kHz 60.05 Hz frame should emit ~800 stereo frames, got {}",
        beep_audio.len() / 2
    );
    assert!(
        beep_audio.iter().any(|&s| s.abs() > 0.05),
        "PC-88 beeper ($40 bit 5) must emit audible signal"
    );

    // 3. Verify μPD3301 CRTC text attributes (reverse, underline, upperline, secret, semigraphics)
    let mut vid_m = Pc88Machine::new();
    let _ = run_frames_capture(&mut vid_m, 1, &InputFrame::neutral());
    let bus = vid_m.bus_mut();
    bus.video.port_31 = 0x11; // Graphics OFF so only CRTC text renders cleanly over black bg
    bus.video.port_30 = 0x01; // 80-col color text
    bus.video.crtc.display_enabled = true;
    bus.video.crtc.cursor_visible = false;
    bus.video.clear_tvram_spaces();
    // Row 0: col 0 = ' ' with Reverse(0x04), col 1 = 'A' with Secret(0x01), col 2 = 0xFF with Semigraphics(0x18|0xE0)
    // Authentic μPD3301 span semantics: each `(col_k, attr_k)` applies UP TO `col_k`.
    let r0 = 0x03C8usize;
    bus.video.tvram[r0] = b' ';
    bus.video.tvram[r0 + 1] = b'A';
    bus.video.tvram[r0 + 2] = 0xFF;
    bus.video.tvram[r0 + 80] = 1;
    bus.video.tvram[r0 + 81] = 0x04; // Reverse up to col 1 (col 0)
    bus.video.tvram[r0 + 82] = 2;
    bus.video.tvram[r0 + 83] = 0x01; // Secret up to col 2 (col 1)
    bus.video.tvram[r0 + 84] = 3;
    bus.video.tvram[r0 + 85] = 0x00; // Clear Secret decoration for col 2
    bus.video.tvram[r0 + 86] = 3;
    bus.video.tvram[r0 + 87] = 0xF8; // Color 7 + Semigraphics (0x10) + color-attr bit (0x08) for col 2
    bus.video.tvram[r0 + 88] = 0x80;
    bus.video.tvram[r0 + 89] = 0xE8; // Normal White text color for cols 3..80
    bus.video.render_frame(&bus.main_ram);

    // Col 0 (x=0..7) reversed space -> solid white
    assert_eq!(&bus.video.framebuffer[0..4], &[255, 255, 255, 255]);
    // Col 1 (x=8..15) secret 'A' -> hidden black across all 16 scanlines
    for y in 0..16usize {
        let off = (y * 640 + 10) * 4;
        assert_eq!(&bus.video.framebuffer[off..off + 4], &[0, 0, 0, 255]);
    }
    // Col 2 (x=16..23) semigraphics 0xFF -> solid white block!
    let sg_off = (4 * 640 + 18) * 4;
    assert_eq!(
        &bus.video.framebuffer[sg_off..sg_off + 4],
        &[255, 255, 255, 255]
    );
}

#[test]
fn real_hardware_registers_sub_cpu_commands_multidisk_and_firmware_validation() {
    // 1. DIP switches ($30 = 0x33 for 80x25 BASIC, $31 bit 0 = 0) & unpopulated 4th ROM -> 0xFF
    let mut m = Pc88Machine::new();
    assert_eq!(m.bus_mut().read_io(0x30), 0x33);
    assert_eq!(m.bus_mut().read_io(0x31) & 0x01, 0);
    m.bus_mut().write_io(0x31, 0x19); // ROM mode
    m.bus_mut().write_io(0x71, 0xFE); // Select 4th ROM socket 0 (unpopulated!)
    assert_eq!(m.bus_mut().read_mem(0x6000), 0xFF);
    m.bus_mut().write_io(0x71, 0xFF);

    // 2. Port $32 bit 5 Analog Palette, bit 7 Sound INT4 mask, and $35 bit 7 GAM / $5F banking
    m.bus_mut().write_io(0x32, 0xA0); // Analog ON (bit 5), ALU OFF, Sound INT4 masked (bit 7=1)
    assert!(m.bus().video.analog_palette);
    assert!(!m.bus().video.is_alu_gvram_mapped());
    assert_eq!(m.bus().irq.sound_mask_32, 0x80);

    m.bus_mut().main_ram[0xC123] = 0x5A;
    m.bus_mut().write_io(0x32, 0x60); // Analog ON, ALU mode ON (bit 6), Sound INT4 unmasked (bit 7=0)
    assert_eq!(m.bus().irq.sound_mask_32, 0x00);
    // GAM=0 ($35 = 0x00) -> $C000..=$FFFF still sees Main RAM!
    m.bus_mut().write_io(0x35, 0x00);
    assert_eq!(m.bus_mut().read_mem(0xC123), 0x5A);
    // GAM=1 ($35 = 0x80) -> $C000..=$FFFF sees ALU GVRAM!
    m.bus_mut().write_io(0x34, 0x07); // Nibble-split SET all 3 planes
    m.bus_mut().write_io(0x35, 0x80);
    m.bus_mut().write_mem(0xC123, 0xAA);
    assert_eq!(m.bus().video.gvram[0x0123], 0xAA);
    assert_eq!(m.bus().video.gvram[16_384 + 0x0123], 0xAA);
    assert_eq!(m.bus().video.gvram[32_768 + 0x0123], 0xAA);
    // Color compare against color 7 ($35 = 0x87) returns 0xAA
    m.bus_mut().write_io(0x35, 0x87);
    assert_eq!(m.bus_mut().read_mem(0xC123), 0xAA);
    // OUT ($5F) cleanly returns Main RAM!
    m.bus_mut().write_io(0x5F, 0x00);
    assert_eq!(m.bus_mut().read_mem(0xC123), 0x5A);

    // 3. High-Speed TVRAM stays visible even when $32 bit 4 = 1, and mono attr mode ($30 bit 1 = 1) works
    let r0 = 0x03C8usize;
    m.bus_mut().video.clear_tvram_spaces();
    m.bus_mut().video.port_31 = 0x11; // Graphics OFF
    m.bus_mut().video.port_30 = 0x03; // 80-col MONO attribute mode (bit 1 = 1)
    m.bus_mut().video.port_32 = 0x90; // TVRAM banked out of CPU ($32 bit 4 = 1)
    m.bus_mut().video.crtc.display_enabled = true;
    m.bus_mut().video.crtc.cursor_visible = false;
    m.bus_mut().video.tvram[r0] = b' ';
    m.bus_mut().video.tvram[r0 + 80] = 1;
    m.bus_mut().video.tvram[r0 + 81] = 0x0C; // bit 3 set (would be color in color mode, reverse in mono!)
    m.bus_mut().video.tvram[r0 + 82] = 0x80;
    m.bus_mut().video.tvram[r0 + 83] = 0x00;
    let bus = m.bus_mut();
    bus.video.render_frame(&bus.main_ram);
    assert_eq!(
        &m.bus().video.framebuffer[0..4],
        &[255, 255, 255, 255],
        "mono attribute mode + $32 bit 4=1 must still render reversed cell from High-Speed TVRAM"
    );

    // 4. HLE Main ROM version byte ($79D7: '4' mk2sr, '8' ma)
    assert_eq!(m.bus().hle_n88_rom[0x79D7], b'4');
    m.set_pc88_profile(Pc88Profile::Ma, Pc88BootMode::V2, false);
    assert_eq!(m.bus().hle_n88_rom[0x79D7], b'8');

    // 5. Firmware size validation & 9 slots (including pc88-n80 and pc88-kanji2)
    assert!(m.mount_firmware(firmware_ids::N88, vec![0; 1024]).is_err());
    assert!(m
        .mount_firmware(firmware_ids::N88_0, vec![0; 4096])
        .is_err());
    assert!(m.mount_firmware(firmware_ids::N80, vec![0; 1024]).is_err());
    assert!(m.mount_firmware(firmware_ids::DISK, vec![0; 4096]).is_err());
    assert!(m
        .mount_firmware(firmware_ids::KANJI, vec![0; 65_536])
        .is_err());
    assert!(m
        .mount_firmware(firmware_ids::KANJI2, vec![0; 262_144])
        .is_err());

    let mut n80 = vec![0x00u8; 32_768];
    n80[0] = 0x76; // HALT
    m.mount_firmware(firmware_ids::N80, n80).unwrap();
    let mut k2 = vec![0x00u8; 131_072];
    k2[0x1000 * 2] = 0xC3;
    k2[0x1000 * 2 + 1] = 0x3C;
    m.mount_firmware(firmware_ids::KANJI2, k2).unwrap();
    assert_eq!(m.bus().fetch_kanji_pair(true, 0x1000), (0xC3, 0x3C));
    m.set_pc88_profile(Pc88Profile::Mk2Sr, Pc88BootMode::N, false);
    assert!(!m.bus().using_hle_main_rom());
    assert_eq!(m.bus_mut().read_mem(0x0000), 0x76);
    m.clear_firmware(firmware_ids::N80).unwrap();
    m.clear_firmware(firmware_ids::KANJI2).unwrap();
    assert!(m.bus().using_hle_main_rom());

    // 6. Multi-disk `.d88` selection, names JSON, and per-drive dirty tracking
    let d_a = wasmulator_fdc_disk::D88Disk::new_blank(D88MediaType::TwoD, "A DISK   ");
    let d_b = wasmulator_fdc_disk::D88Disk::new_blank(D88MediaType::TwoD, "");
    let multi = D88Image::from_disks(vec![d_a, d_b]).unwrap().to_bytes();
    m.mount_media(
        media_slots::DRIVE_1,
        Box::new(MemoryBlockStorage::new_writable(multi)),
    )
    .unwrap();
    assert_eq!(m.disk_count(media_slots::DRIVE_1), 2);
    assert_eq!(m.current_disk(media_slots::DRIVE_1), 0);
    assert_eq!(
        m.disk_names_json(media_slots::DRIVE_1),
        "[\"A DISK\",\"Disk 2\"]"
    );
    assert!(!m.media_slot_dirty(media_slots::DRIVE_1));
    assert!(!m.media_slot_dirty(media_slots::DRIVE_2));
    m.select_disk(media_slots::DRIVE_1, 1).unwrap();
    assert_eq!(m.current_disk(media_slots::DRIVE_1), 1);
    assert!(m.select_disk(media_slots::DRIVE_1, 2).is_err());

    // 7. Sub-CPU 0x02 buffers at $5000, 0x12 double-edge Fast Send, 0x0E Read to addr, 0x0D Execute + HLE re-entry
    let mut mixed_d88 = D88Image::new_blank(D88MediaType::TwoD, "MIXED-512B");
    // Format Track 2 (Cyl 1 Head 0) with 9 x 512-byte sectors (N=2)
    let ids_512: Vec<(u8, u8, u8, u8)> = (1..=9).map(|r| (1, 0, r, 2)).collect();
    mixed_d88
        .format_track_from_ids(2, &ids_512, 0x00, 0x00)
        .unwrap();
    let payload_512: Vec<u8> = (0..512).map(|i| ((i * 7) ^ 0x3C) as u8).collect();
    mixed_d88
        .write_sector_data(2, 1, 0, 3, 2, &payload_512, false)
        .unwrap();
    m.set_pc88_profile(Pc88Profile::Mk2Sr, Pc88BootMode::V2, false);
    m.mount_media(
        media_slots::DRIVE_1,
        Box::new(MemoryBlockStorage::new_writable(mixed_d88.to_bytes())),
    )
    .unwrap();
    m.reset(ResetKind::Hard);

    let ppi_send = |m: &mut Pc88Machine, byte: u8, atn: bool| {
        if atn {
            m.bus_mut().write_io(0xFF, 0x0F);
            assert_ne!(m.bus_mut().read_io(0xFE) & 0x02, 0);
            m.bus_mut().write_io(0xFF, 0x0E);
        } else {
            assert_ne!(m.bus_mut().read_io(0xFE) & 0x02, 0);
        }
        m.bus_mut().write_io(0xFD, byte);
        m.bus_mut().write_io(0xFF, 0x09);
        assert_ne!(m.bus_mut().read_io(0xFE) & 0x04, 0);
        m.bus_mut().write_io(0xFF, 0x08);
        assert_eq!(m.bus_mut().read_io(0xFE) & 0x04, 0);
    };
    let ppi_fast_recv_pair = |m: &mut Pc88Machine| -> (u8, u8) {
        m.bus_mut().write_io(0xFF, 0x0B); // RFD = 1
        assert_ne!(m.bus_mut().read_io(0xFE) & 0x01, 0); // DAV = 1
        let b0 = m.bus_mut().read_io(0xFC);
        m.bus_mut().write_io(0xFF, 0x0A); // RFD = 0
        m.bus_mut().write_io(0xFF, 0x0D); // DAC = 1
        assert_eq!(m.bus_mut().read_io(0xFE) & 0x01, 0); // DAV = 0
        let b1 = m.bus_mut().read_io(0xFC);
        m.bus_mut().write_io(0xFF, 0x0C); // DAC = 0
        (b0, b1)
    };

    let ppi_recv = |m: &mut Pc88Machine| -> u8 {
        m.bus_mut().write_io(0xFF, 0x0B); // RFD = 1
        assert_ne!(m.bus_mut().read_io(0xFE) & 0x01, 0); // DAV = 1
        m.bus_mut().write_io(0xFF, 0x0A); // RFD = 0
        let b = m.bus_mut().read_io(0xFC); // Port A ($FC)
        m.bus_mut().write_io(0xFF, 0x0D); // DAC = 1
        assert_eq!(m.bus_mut().read_io(0xFE) & 0x01, 0); // DAV = 0
        m.bus_mut().write_io(0xFF, 0x0C); // DAC = 0
        b
    };
    let ppi_fast_send_pair = |m: &mut Pc88Machine, b0: u8, b1: u8| {
        assert_ne!(m.bus_mut().read_io(0xFE) & 0x02, 0); // RFD = 1
        m.bus_mut().write_io(0xFD, b0);
        m.bus_mut().write_io(0xFF, 0x09); // DAV = 1
        assert_ne!(m.bus_mut().read_io(0xFE) & 0x04, 0); // DAC = 1
        m.bus_mut().write_io(0xFD, b1);
        m.bus_mut().write_io(0xFF, 0x08); // DAV = 0
        assert_eq!(m.bus_mut().read_io(0xFE) & 0x04, 0); // DAC = 0
    };

    // 0x07 Drive Status (0 params) -> Drive 0 & 1 connected (0x30) + Drive 0 mounted (0x01) = 0x31
    ppi_send(&mut m, 0x07, true);
    assert_eq!(ppi_recv(&mut m), 0x31);

    // 0x02 Read Data (1 sector on 512B Track 2, Sector 3) -> lands in Sub-RAM $5000 (sub.ram[0x1000..])!
    ppi_send(&mut m, 0x02, true);
    ppi_send(&mut m, 1, false);
    ppi_send(&mut m, 0, false);
    ppi_send(&mut m, 2, false);
    ppi_send(&mut m, 3, false);
    assert_eq!(&m.bus().sub.ram[0x1000..0x1200], payload_512.as_slice());

    // 0x06 Send Result Status -> 0xC0 (bit 7 = done, bit 6 = read buffer ready, bit 0 = 0 OK)
    ppi_send(&mut m, 0x06, true);
    assert_eq!(ppi_recv(&mut m), 0xC0);

    // 0x12 Fast Send Data (double-edge: 2 bytes/cycle, 256 pairs = 512 bytes)
    ppi_send(&mut m, 0x12, true);
    let mut fast_out = Vec::with_capacity(512);
    for _ in 0..256 {
        let (b0, b1) = ppi_fast_recv_pair(&mut m);
        fast_out.push(b0);
        fast_out.push(b1);
    }
    assert_eq!(fast_out, payload_512);

    // 0x0C Write Memory (standard 4-param) -> writes $6200..$6203
    ppi_send(&mut m, 0x0C, true);
    ppi_send(&mut m, 0x62, false);
    ppi_send(&mut m, 0x00, false);
    ppi_send(&mut m, 0x00, false);
    ppi_send(&mut m, 0x04, false);
    for &b in &[0xDE, 0xAD, 0xBE, 0xEF] {
        ppi_send(&mut m, b, false);
    }
    assert_eq!(&m.bus().sub.ram[0x2200..0x2204], &[0xDE, 0xAD, 0xBE, 0xEF]);

    // 0x16 Fast Write Memory (double-edge: 2 bytes/cycle) -> writes $6300..$6303
    ppi_send(&mut m, 0x16, true);
    ppi_send(&mut m, 0x63, false);
    ppi_send(&mut m, 0x00, false);
    ppi_send(&mut m, 0x00, false);
    ppi_send(&mut m, 0x04, false);
    ppi_fast_send_pair(&mut m, 0x12, 0x34);
    ppi_fast_send_pair(&mut m, 0x56, 0x78);
    assert_eq!(&m.bus().sub.ram[0x2300..0x2304], &[0x12, 0x34, 0x56, 0x78]);

    // 0x0A Write Memory + 0x0D Execute Sub-CPU custom routine at $6000 (writes 0x77 to $6100 then JP $00C1!)
    let custom_sub_code: [u8; 8] = [
        0x3E, 0x77, // LD A, $77
        0x32, 0x00, 0x61, // LD ($6100), A
        0xC3, 0xC1, 0x00, // JP $00C1 -> Sub-ROM command-loop entry -> clean HLE re-entry!
    ];
    ppi_send(&mut m, 0x0A, true);
    ppi_send(&mut m, 0x60, false);
    ppi_send(&mut m, 0x00, false);
    ppi_send(&mut m, 0x00, false);
    ppi_send(&mut m, custom_sub_code.len() as u8, false);
    for &b in &custom_sub_code {
        ppi_send(&mut m, b, false);
    }
    ppi_send(&mut m, 0x0D, true);
    ppi_send(&mut m, 0x60, false);
    ppi_send(&mut m, 0x00, false);
    assert!(m.bus().sub.hle_disk.custom_sub_exec);

    let _ = run_frames_capture(&mut m, 1, &InputFrame::neutral());
    assert_eq!(
        m.bus().sub.ram[0x2100],
        0x77,
        "0x0D custom Sub-CPU routine must execute on real sub_cpu Z80"
    );
    assert!(
        !m.bus().sub.hle_disk.custom_sub_exec,
        "JP $00C1 from 0x0D custom Sub-CPU code must cleanly re-enter HLE command loop"
    );
}
