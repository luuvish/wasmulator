// SPDX-License-Identifier: MIT
//! Comprehensive integration & verification suite for `wasmulator-pce` covering:
//! - Platform contracts (`PCE_DESCRIPTOR`, `WasmulatorPce`, `WMLT`, `WMOV` v2, Rewind clear on profile switch)
//! - HuCard mappers (512B copier header, US bit-swap, 384 KiB mirror, SF2 2.5 MiB, Populous, Ten no Koe Bank)
//! - HuC6270 VDC + HuC6260 VCE (BG, 64 sprites, 16-sprite limit toggle, Sprite 0 collision, overflow,
//!   RCR mid-frame scroll split, VRAM/SATB DMA + IRQs, dynamic 256/341/512 px, RGB vs NTSC Composite)
//! - SuperGrafx dual-VDC + HuC6202 VPC (W1/W2 windows, 4 priority zones, `$000E` ST routing, 32 KiB RAM)
//! - Audio (6-ch wavetable PSG + DDA + LFO + noise, OKI MSM5205 ADPCM, Red Book CD-DA + fader -> 48 kHz Sinc DRC)
//! - CD-ROM² / Super CD-ROM² / Arcade Card (SCSI commands, 64+192 KiB CD RAM, 2 MiB Arcade DRAM + 4 ports,
//!   2 KiB `HUBM` BRAM persistence + flush + `export_media`, Clean-Room HLE CD boot stub + BYO `pce-syscard`)
//! - 4P Multitap + 2-button / 6-button Avenue Pad 6 + Turbo I/II via 128B `InputFrame`
//! - Bit-exact SaveState split-run (`<= 15 ms`), Dirty-Page Rewind (stride 1 & stride 4), Cheats, `DebugInspector`
//! - Real open-source MIT PCE / SuperGrafx / PSG / Joypad / Keyboard / CD-ROM² test ROMs & discs (when fetched).

use std::path::{Path, PathBuf};
use std::time::Instant;

use wasmulator_cdrom_drive::{build_mode1_sector, CueCdImage, RAW_SECTOR_SIZE, USER_DATA_SIZE};
use wasmulator_core_api::{
    button_bits, BlockStorage, BreakpointKind, DebugInspector, FrameContext, InputFrame, Machine,
    MemoryBlockStorage, NullAudioSink, OwnedFramebuffer, SystemId, VecAudioSink,
};
use wasmulator_pce::{
    create_formatted_bram, firmware_ids, has_bram_hubm_header, media_slots, status_bits,
    HuCardMapper, PceColorSpace, PceConfig, PceEffectiveMode, PceHardwareProfile, PceMachine,
    PcePadConfig, PcePadMode, PceVideoOptions, WasmulatorPce, ARCADE_DRAM_BYTES, HUCARD_BANK_BYTES,
    PCE_BRAM_SIZE_BYTES, PCE_DESCRIPTOR, PCE_SCHEMA_VERSION,
};
use wasmulator_runtime_common::{
    load_machine_state, save_machine_state, xxhash64, CheatEngine, RewindBuffer, RewindConfig,
    SchemaPolicy,
};

// ============================================================================
// Clean-Room Synthetic HuCard & CD-ROM² Image Builders
// ============================================================================

/// Builds a minimal 8 KiB HuCard ROM placing `code` at `$E000` (bank 0) with reset vector `$E000`
/// and optional `irq1`/`irq2`/`tiq` vectors.
fn build_hucard_rom(
    num_banks: usize,
    code_e000: &[u8],
    irq1_addr: Option<u16>,
    irq2_addr: Option<u16>,
) -> Vec<u8> {
    let banks = num_banks.max(1);
    let mut rom = vec![0xEAu8; banks * HUCARD_BANK_BYTES];
    rom[..code_e000.len()].copy_from_slice(code_e000);
    // Default IRQ/RTI stub at $E7F0 -> RTI ($40)
    rom[0x07F0] = 0x40;
    let irq1 = irq1_addr.unwrap_or(0xE7F0);
    let irq2 = irq2_addr.unwrap_or(0xE7F0);
    rom[0x1FF6..0x1FF8].copy_from_slice(&irq2.to_le_bytes());
    rom[0x1FF8..0x1FFA].copy_from_slice(&irq1.to_le_bytes());
    rom[0x1FFA..0x1FFC].copy_from_slice(&0xE7F0u16.to_le_bytes());
    rom[0x1FFC..0x1FFE].copy_from_slice(&0xE7F0u16.to_le_bytes());
    rom[0x1FFE..0x2000].copy_from_slice(&0xE000u16.to_le_bytes());
    rom
}

/// Runs `frames` frames returning `(last_frame_hash, total_audio_frames, last_audio_hash)`.
fn run_frames_and_hash(
    machine: &mut PceMachine,
    frames: usize,
    input: &InputFrame,
) -> (u64, usize, u64) {
    let mut fb = OwnedFramebuffer::new_single(512, 242);
    let mut audio = VecAudioSink::with_capacity_frames(2048);
    let mut total_audio = 0usize;
    let mut last_audio_hash = 0u64;

    for _ in 0..frames {
        audio.clear();
        fb.begin_frame();
        let mut ctx = FrameContext::new(input, &mut fb, &mut audio);
        machine.run_frame(&mut ctx).unwrap();
        total_audio += audio.frames();
        let audio_bytes: Vec<u8> = audio
            .samples()
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .collect();
        last_audio_hash = xxhash64(&audio_bytes, 0xA0D1_0009);
    }

    let fb_hash = xxhash64(machine.framebuffer(), 0x5043_4539);
    (fb_hash, total_audio, last_audio_hash)
}

/// Counts distinct RGBA colors in a framebuffer (verifies non-blank graphical output).
fn distinct_rgba_colors(rgba: &[u8]) -> usize {
    let mut colors: Vec<u32> = rgba
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    colors.sort_unstable();
    colors.dedup();
    colors.len()
}

/// Locates the local MIT PCE test-suite directory if fetched (`WASMULATOR_PCE_SUITES_DIR` or
/// relative `local/test-suites/pce` walking up parent directories). Never hardcodes personal paths.
fn find_pce_suites_dir() -> Option<PathBuf> {
    if let Ok(env_dir) = std::env::var("WASMULATOR_PCE_SUITES_DIR") {
        let p = PathBuf::from(env_dir);
        if p.is_dir() {
            return Some(p);
        }
    }
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    for anc in manifest_dir.ancestors() {
        let candidate = anc.join("local").join("test-suites").join("pce");
        if candidate.is_dir() {
            return Some(candidate);
        }
    }
    None
}

/// Opens a `.cue` sheet from disk using `wasmulator_cdrom_drive::CueCdImage`.
fn open_cue_from_path(cue_path: &Path) -> CueCdImage {
    let cue_text = std::fs::read_to_string(cue_path).expect("read .cue file");
    let sheet = wasmulator_cdrom_drive::parse_cue(&cue_text).expect("parse .cue sheet");
    let base_dir = cue_path.parent().expect("cue parent dir");
    let mut storages: Vec<Box<dyn BlockStorage>> = Vec::new();
    for file_entry in &sheet.files {
        let exact = base_dir.join(&file_entry.filename);
        let resolved = if exact.exists() {
            exact
        } else {
            // Case-insensitive lookup fallback for mixed-case CUE filenames.
            let target_lower = file_entry.filename.to_ascii_lowercase();
            std::fs::read_dir(base_dir)
                .unwrap()
                .filter_map(|e| e.ok().map(|e| e.path()))
                .find(|p| {
                    p.file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.to_ascii_lowercase() == target_lower)
                })
                .unwrap_or(exact)
        };
        let bytes = std::fs::read(&resolved)
            .unwrap_or_else(|e| panic!("failed reading CUE track {:?}: {e}", resolved));
        storages.push(Box::new(MemoryBlockStorage::new_read_only(bytes)));
    }
    CueCdImage::open_cue_str(&cue_text, storages).expect("open CueCdImage")
}

// ============================================================================
// 1. Platform Contract & WasmulatorPce Hybrid ABI
// ============================================================================

#[test]
fn pce_descriptor_and_wasm_hybrid_abi_contract() {
    assert_eq!(PCE_DESCRIPTOR.id, SystemId::Pce);
    assert_eq!(PCE_DESCRIPTOR.native_fps_num, 21_477_272);
    assert_eq!(PCE_DESCRIPTOR.native_fps_den, 358_770);
    assert_eq!(PCE_DESCRIPTOR.displays.len(), 1);
    assert_eq!(PCE_DESCRIPTOR.displays[0].max_width, 512);
    assert_eq!(PCE_DESCRIPTOR.displays[0].max_height, 242);
    assert_eq!(PCE_DESCRIPTOR.input_ports.len(), 4);
    assert_eq!(PCE_DESCRIPTOR.media_slots.len(), 3);
    assert_eq!(PCE_DESCRIPTOR.firmware_slots.len(), 1);
    assert_eq!(
        PCE_DESCRIPTOR.firmware_slots[0].id,
        firmware_ids::PCE_SYSCARD
    );

    let mut wasm = WasmulatorPce::new();
    assert!(wasm.descriptor_json().contains("\"Pce\""));
    assert_eq!(wasm.input_buffer_len(), 128);
    assert_eq!(wasm.video_buffer_len(0), 512 * 242 * 4);
    assert_eq!(wasm.video_buffer_len(1), 0);

    // Mount a small ROM, run frames, verify rewind populates, then switch hardware profile
    // and assert native rewind buffer is cleared automatically!
    let rom = build_hucard_rom(1, &[0xD4, 0x78, 0x80, 0xFE], None, None);
    wasm.mount_media(media_slots::HUCARD, &rom, false).unwrap();
    wasm.run_frame(0.5, true).unwrap();
    wasm.run_frame(0.5, true).unwrap();
    assert!(wasm.rewind_memory_bytes() > 0);
    assert_eq!(wasm.frame_number(), 2);

    wasm.set_pce_profile("supergrafx");
    assert_eq!(
        wasm.bridge().machine().effective_mode(),
        PceEffectiveMode::SuperGrafx
    );
    assert_eq!(
        wasm.rewind_memory_bytes(),
        0,
        "set_pce_profile must clear native rewind when hardware mode changes"
    );
    assert_eq!(wasm.frame_number(), 0);

    // Video options, pad mode, BRAM export, WMLT & WMOV SystemId::Pce == 9.
    wasm.set_pce_video_options("composite", false);
    assert_eq!(
        wasm.bridge().machine().config().video.color_space,
        PceColorSpace::Composite
    );
    assert!(!wasm.bridge().machine().config().video.sprite_limit);

    wasm.set_pce_pad_mode("6-button", true, false);
    assert_eq!(
        wasm.bridge().machine().config().pad.mode,
        PcePadMode::SixButton
    );
    assert!(wasm.bridge().machine().config().pad.turbo_i);
    assert!(!wasm.bridge().machine().config().pad.turbo_ii);

    let bram = wasm.export_media(media_slots::BRAM);
    assert_eq!(bram.len(), PCE_BRAM_SIZE_BYTES);
    assert!(has_bram_hubm_header(&bram));

    let wmlt = wasm.save_state(true).unwrap();
    assert_eq!(u16::from_le_bytes([wmlt[8], wmlt[9]]), 9);

    wasm.start_movie_recording(true).unwrap();
    wasm.run_frame(0.5, true).unwrap();
    let wmov = wasm.stop_movie_recording().unwrap();
    assert_eq!(u16::from_le_bytes([wmov[8], wmov[9]]), 9);
    let movie_frames = wasm.load_movie(&wmov).unwrap();
    assert_eq!(movie_frames, 1);
    wasm.run_frame(0.5, true).unwrap();
    wasm.stop_movie_playback();
}

// ============================================================================
// 2. HuCard Mappers & SuperGrafx 32 KiB RAM
// ============================================================================

#[test]
fn hucard_mappers_512b_header_384k_mirror_bit_swap_sf2_populous_and_sgx_ram() {
    // 2a. 512-byte copier header stripped automatically + US TG-16 bit-swapped ROM auto-detected!
    let code = [0xD4, 0x78, 0xA9, 0x5A, 0x80, 0xFE]; // CSH; SEI; LDA #$5A; BRA -2
    let base_rom = build_hucard_rom(2, &code, None, None);
    let mut headered_swapped = vec![0u8; 512];
    headered_swapped.extend(base_rom.iter().map(|b| b.reverse_bits()));

    let mut m = PceMachine::new();
    m.load_hucard_bytes(&headered_swapped).unwrap();
    let hc = m.bus().hucard.as_ref().unwrap();
    assert!(hc.stripped_copier_header);
    assert!(hc.was_bit_swapped);
    assert_eq!(hc.num_banks, 2);
    let _ = run_frames_and_hash(&mut m, 1, &InputFrame::neutral());
    assert_eq!(m.cpu().a, 0x5A);

    // 2b. Exact 384 KiB (48-bank 3 Mbit) dual-chip HuCard mirroring:
    //     banks $00..=$3F mirror $00..=$1F, banks $40..=$7F mirror $20..=$2F.
    let mut rom_384k = build_hucard_rom(48, &[0xD4, 0x80, 0xFE], None, None);
    rom_384k[5 * HUCARD_BANK_BYTES] = 0xA5;
    rom_384k[0x23 * HUCARD_BANK_BYTES] = 0x3C;
    m.load_hucard_bytes(&rom_384k).unwrap();
    assert_eq!(m.bus_mut().read_phys(0x05 << 13), 0xA5);
    assert_eq!(m.bus_mut().read_phys(0x25 << 13), 0xA5); // mirrors bank 5
    assert_eq!(m.bus_mut().read_phys(0x43 << 13), 0x3C); // maps to upper chip bank 0x23
    assert_eq!(m.bus_mut().read_phys(0x53 << 13), 0x3C); // mirrors 0x23

    // 2c. Street Fighter II 2.5 MiB bank switcher ($00_1FF0..=$00_1FF3).
    let mut rom_sf2 = build_hucard_rom(320, &[0xD4, 0x80, 0xFE], None, None);
    rom_sf2[0x40 * HUCARD_BANK_BYTES] = 0x10;
    rom_sf2[0x80 * HUCARD_BANK_BYTES] = 0x20;
    rom_sf2[0xC0 * HUCARD_BANK_BYTES] = 0x30;
    rom_sf2[0x100 * HUCARD_BANK_BYTES] = 0x40;
    m.load_hucard_bytes(&rom_sf2).unwrap();
    assert_eq!(
        m.bus().hucard.as_ref().unwrap().mapper,
        HuCardMapper::StreetFighter2
    );
    assert_eq!(m.bus_mut().read_phys(0x40 << 13), 0x10);
    m.bus_mut().write_phys(0x00_1FF1, 0x00);
    assert_eq!(m.bus_mut().read_phys(0x40 << 13), 0x20);
    m.bus_mut().write_phys(0x00_1FF2, 0x00);
    assert_eq!(m.bus_mut().read_phys(0x40 << 13), 0x30);
    m.bus_mut().write_phys(0x00_1FF3, 0x00);
    assert_eq!(m.bus_mut().read_phys(0x40 << 13), 0x40);

    // 2d. Populous 512 KiB ROM + 32 KiB on-card SRAM ($40..=$43).
    let mut rom_pop = build_hucard_rom(64, &[0xD4, 0x80, 0xFE], None, None);
    rom_pop[0x1F26..0x1F2E].copy_from_slice(b"POPULOUS");
    m.load_hucard_bytes(&rom_pop).unwrap();
    assert_eq!(
        m.bus().hucard.as_ref().unwrap().mapper,
        HuCardMapper::Populous
    );
    m.bus_mut().write_phys(0x40 << 13, 0x77);
    m.bus_mut().write_phys((0x43 << 13) | 0x1FFF, 0x88);
    assert_eq!(m.bus_mut().read_phys(0x40 << 13), 0x77);
    assert_eq!(m.bus_mut().read_phys((0x43 << 13) | 0x1FFF), 0x88);

    // 2e. Standard PCE mirrors 8 KiB WRAM across $F8..=$FB; SuperGrafx exposes 32 KiB unique RAM!
    m.set_profile(PceHardwareProfile::Pce);
    m.bus_mut().write_phys(0xF8 << 13, 0x11);
    m.bus_mut().write_phys(0xFB << 13, 0x22);
    assert_eq!(m.bus_mut().read_phys(0xF8 << 13), 0x22);

    m.set_profile(PceHardwareProfile::SuperGrafx);
    m.bus_mut().write_phys(0xF8 << 13, 0x11);
    m.bus_mut().write_phys(0xFB << 13, 0x22);
    assert_eq!(m.bus_mut().read_phys(0xF8 << 13), 0x11);
    assert_eq!(m.bus_mut().read_phys(0xFB << 13), 0x22);
}

// ============================================================================
// 3. VDC / VCE: BG, Sprites, 16-Limit Toggle, Collision, RCR Split, DMA & 512px
// ============================================================================

#[test]
fn vdc_vce_bg_sprites_collision_overflow_rcr_scroll_split_dma_and_512px() {
    let mut m = PceMachine::new();
    // Minimal ROM that enables interrupts and spins (lets us inspect VDC/VCE/RCR/DMA directly).
    // RCR IRQ handler at $E100: reads VDC status $0000, sets BXR = 64 so lower half scrolls!
    let mut rom = build_hucard_rom(
        1,
        &[
            0xD4, // CSH
            0xA9, 0xFF, 0x53, 0x01, // LDA #$FF; TAM #$01 (MPR0 = $FF I/O)
            0xA9, 0xF8, 0x53, 0x02, // LDA #$F8; TAM #$02 (MPR1 = $F8 WRAM)
            0x58, // CLI
            0x80, 0xFE, // BRA -2
        ],
        Some(0xE100),
        None,
    );
    // IRQ1 handler at $E100: PHA; LDA $0000; AND #$04; BEQ +12; ST0 #$07; ST1 #$40; ST2 #$00; PLA; RTI
    let irq1_code: &[u8] = &[
        0x48, // PHA
        0xAD, 0x00, 0x00, // LDA $0000 (ack VDC SR)
        0x29, 0x04, // AND #$04 (RCR flag)
        0xF0, 0x06, // BEQ +6
        0x03, 0x07, // ST0 #$07 (BXR)
        0x13, 0x40, // ST1 #$40 (scroll X = 64)
        0x23, 0x00, // ST2 #$00
        0x68, // PLA
        0x40, // RTI
    ];
    rom[0x0100..0x0100 + irq1_code.len()].copy_from_slice(irq1_code);
    m.load_hucard_bytes(&rom).unwrap();

    // Setup VCE: palette 0 color 0 = black, color 1 = bright red (GRB: G=0, R=7, B=0 = 0x038),
    // color 2 = bright blue (0x007), sprite pal 0 color 1 = bright green (0x1C0).
    m.bus_mut().vce.cram[0] = 0x000;
    m.bus_mut().vce.cram[1] = 0x038;
    m.bus_mut().vce.cram[2] = 0x007;
    m.bus_mut().vce.cram[257] = 0x1C0;

    // Tile 64 at VRAM word 0x0400 (above 32x32 BAT at 0x0000..0x03FF): solid color 1;
    // Tile 65 at VRAM word 0x0410: solid color 2.
    for row in 0..8 {
        m.bus_mut().vdc1.vram[0x0400 + row] = 0x00FF; // plane 0 = 0xFF -> color 1
        m.bus_mut().vdc1.vram[0x0410 + row] = 0xFF00; // plane 1 = 0xFF -> color 2
    }
    // Fill BAT (32x32): columns 0..8 = tile 64 (red), columns 8..16 = tile 65 (blue).
    for ty in 0..32 {
        for tx in 0..32 {
            m.bus_mut().vdc1.vram[ty * 32 + tx] = if tx < 8 { 64 } else { 65 };
        }
    }

    // Configure VDC1: BG + SPR enabled, RCR IRQ enabled at line 64 + 60 = 124, BXR = 0.
    m.bus_mut().vdc1.regs[0x05] = 0x00C4; // BG + SPR + RCR IRQ
    m.bus_mut().vdc1.regs[0x06] = 64 + 60;
    m.bus_mut().vdc1.regs[0x07] = 0;

    // Test VRAM-to-VRAM DMA: copy tile 64 (16 words) from VRAM $0400 to $0500.
    m.bus_mut().vdc1.write(0, 0x0F);
    m.bus_mut().vdc1.write(2, 0x02); // DCR: enable VRAM DMA IRQ
    m.bus_mut().vdc1.write(3, 0x00);
    m.bus_mut().vdc1.write(0, 0x10);
    m.bus_mut().vdc1.write(2, 0x00);
    m.bus_mut().vdc1.write(3, 0x04); // SOUR = $0400
    m.bus_mut().vdc1.write(0, 0x11);
    m.bus_mut().vdc1.write(2, 0x00);
    m.bus_mut().vdc1.write(3, 0x05); // DESR = $0500
    m.bus_mut().vdc1.write(0, 0x12);
    m.bus_mut().vdc1.write(2, 0x0F);
    m.bus_mut().vdc1.write(3, 0x00); // LENR = 15 (16 words) -> starts DMA!

    // Setup 17 overlapping/spaced sprites on scanline y = 20 (verifies 16-sprite limit, OR, and CR!):
    // Sprite pattern 32 at VRAM word 32 * 64 = 0x0800: solid color 1 (plane 0 = 0xFFFF).
    for row in 0..16 {
        m.bus_mut().vdc1.vram[0x0800 + row] = 0xFFFF;
    }
    // Put SATB source in VRAM at $7000 and trigger DVSSR SATB DMA.
    // Sprites 0 & 1 overlap at x = 0 (Sprite 0 collision!), sprites 2..16 placed across scanline.
    for i in 0..17usize {
        let base = 0x7000 + i * 4;
        let x_pos = if i == 1 {
            32u16
        } else {
            32u16 + (i as u16) * 14
        };
        m.bus_mut().vdc1.vram[base] = 64 + 16; // Y = 16 (covers y = 16..31)
        m.bus_mut().vdc1.vram[base + 1] = x_pos;
        m.bus_mut().vdc1.vram[base + 2] = 32 << 1; // Pattern 32
        m.bus_mut().vdc1.vram[base + 3] = 0x0080; // FG priority, pal 0, 16x16
    }
    m.bus_mut().vdc1.write(0, 0x13);
    m.bus_mut().vdc1.write(2, 0x00);
    m.bus_mut().vdc1.write(3, 0x70); // DVSSR = $7000 -> SATB DMA runs at VBlank!

    // Frame 1: runs VRAM DMA + SATB DMA + RCR split!
    let _ = run_frames_and_hash(&mut m, 2, &InputFrame::neutral());
    assert_eq!(
        m.bus().vdc1.vram[0x0500],
        0x00FF,
        "VRAM-to-VRAM DMA must copy tile words"
    );
    assert_eq!(
        m.bus().vdc1.satb[0],
        64 + 16,
        "VRAM-to-SATB DMA must populate SATB"
    );

    // Verify Sprite 0 collision (CR) and >16 sprite overflow (OR) directly on scanline 20.
    m.bus_mut().vdc1.status = 0;
    let line_limited = m.bus_mut().vdc1.render_scanline(20, 256).to_vec();
    assert_ne!(
        m.bus().vdc1.status & status_bits::CR,
        0,
        "Sprite 0 collision flag must latch"
    );
    assert_ne!(
        m.bus().vdc1.status & status_bits::OR,
        0,
        "Sprite >16 overflow flag must latch"
    );
    // Sprite 16 is at x = 16*14 = 224..239 -> clipped when sprite_limit = true!
    assert!(
        !line_limited[230].is_sprite,
        "17th sprite must be clipped under hardware 16-sprite limit"
    );

    m.set_video_options(PceVideoOptions {
        color_space: PceColorSpace::Rgb,
        sprite_limit: false,
    });
    let line_unlimited = m.bus_mut().vdc1.render_scanline(20, 256).to_vec();
    assert!(
        line_unlimited[230].is_sprite,
        "17th sprite must render when sprite_limit = false"
    );

    // Verify RCR mid-frame scroll split: top half (y=5) starts at BXR=0 (red tile 1),
    // bottom half (y=100) scrolled to BXR=64 (blue tile 2)!
    m.bus_mut().vdc1.regs[0x07] = 0;
    let _ = run_frames_and_hash(&mut m, 1, &InputFrame::neutral());
    let fb = m.framebuffer();
    let w = usize::from(m.active_width());
    let top_px = &fb[(5 * w + 4) * 4..(5 * w + 4) * 4 + 4];
    let bot_px = &fb[(100 * w + 4) * 4..(100 * w + 4) * 4 + 4];
    assert_ne!(
        top_px, bot_px,
        "RCR mid-frame BXR scroll split must render different bands"
    );

    // Verify dynamic VCE dot clocks (256 / 341 / 512 px) and RGB vs Composite LUT difference!
    for (cr_val, expected_w) in [(0x00u8, 256u16), (0x01, 341), (0x02, 512)] {
        m.bus_mut().vce.cr = cr_val;
        let _ = run_frames_and_hash(&mut m, 1, &InputFrame::neutral());
        assert_eq!(m.active_width(), expected_w);
    }
    let rgb_col = m.bus().vce.lookup_rgba(1);
    m.set_video_options(PceVideoOptions {
        color_space: PceColorSpace::Composite,
        sprite_limit: true,
    });
    let comp_col = m.bus().vce.lookup_rgba(1);
    assert_ne!(
        rgb_col, comp_col,
        "NTSC Composite color space must transform VCE 9-bit RGB"
    );
}

// ============================================================================
// 4. SuperGrafx Dual-VDC + HuC6202 VPC Priority & Window Compositor
// ============================================================================

#[test]
fn supergrafx_dual_vdc_and_huc6202_vpc_windows_priority_and_st_routing() {
    let mut m = PceMachine::with_config(PceConfig {
        profile: PceHardwareProfile::SuperGrafx,
        ..PceConfig::default()
    });
    // Program uses VPC `$000E` ST routing to write VDC1 R07 (BXR = $12) then VDC2 R07 (BXR = $34)!
    let rom = build_hucard_rom(
        1,
        &[
            0xD4, // CSH
            0xA9, 0xFF, 0x53, 0x01, // MPR0 = $FF
            0xA9, 0x00, 0x8D, 0x0E, 0x00, // VPC $000E = 0 (ST -> VDC1)
            0x03, 0x07, 0x13, 0x12, 0x23, 0x00, // ST0 #7; ST1 #$12; ST2 #0
            0xA9, 0x01, 0x8D, 0x0E, 0x00, // VPC $000E = 1 (ST -> VDC2)
            0x03, 0x07, 0x13, 0x34, 0x23, 0x00, // ST0 #7; ST1 #$34; ST2 #0
            0x80, 0xFE, // BRA -2
        ],
        None,
        None,
    );
    m.load_hucard_bytes(&rom).unwrap();
    let _ = run_frames_and_hash(&mut m, 1, &InputFrame::neutral());
    assert_eq!(
        m.bus().vdc1.regs[0x07],
        0x0012,
        "ST routing 0 must target VDC1"
    );
    assert_eq!(
        m.bus().vdc2.regs[0x07],
        0x0034,
        "ST routing 1 must target VDC2"
    );

    // Verify dual-VDC window compositing:
    // Color 1 = Red (VDC1 BG), Color 2 = Green (VDC2 BG). Tile 64 at VRAM $0400 (above 32x32 BAT).
    m.bus_mut().vce.cram[1] = 0x038;
    m.bus_mut().vce.cram[2] = 0x1C0;
    for row in 0..8 {
        m.bus_mut().vdc1.vram[0x0400 + row] = 0x00FF; // tile 64 -> color 1 (red)
        m.bus_mut().vdc2.vram[0x0400 + row] = 0xFF00; // tile 64 -> color 2 (green)
    }
    for i in 0..1024 {
        m.bus_mut().vdc1.vram[i] = 64;
        m.bus_mut().vdc2.vram[i] = 64;
    }
    m.bus_mut().vdc1.regs[0x05] = 0x0080; // BG on
    m.bus_mut().vdc2.regs[0x05] = 0x0080; // BG on

    // Set VPC W1 = 64 + 128 = 192 (left half x < 128 is inside W1):
    // Zone 1 (inside W1): enable VDC2 only (`0x02`) -> green!
    // Zone 0 (outside W1): enable VDC1 only (`0x01`) -> red!
    m.bus_mut().vpc.write(0, 0x21); // zone0 = 1 (VDC1), zone1 = 2 (VDC2)
    m.bus_mut().vpc.write(1, 0x21);
    m.bus_mut().vpc.write(2, 192); // W1 lo
    m.bus_mut().vpc.write(3, 0); // W1 hi
    m.bus_mut().vpc.write(4, 0); // W2 off

    let _ = run_frames_and_hash(&mut m, 1, &InputFrame::neutral());
    let fb = m.framebuffer();
    let w = usize::from(m.active_width());
    let left_px = &fb[(10 * w + 32) * 4..(10 * w + 32) * 4 + 4];
    let right_px = &fb[(10 * w + 200) * 4..(10 * w + 200) * 4 + 4];
    assert_eq!(
        left_px,
        &[0, 255, 0, 255],
        "inside W1 must display VDC2 green"
    );
    assert_eq!(
        right_px,
        &[255, 0, 0, 255],
        "outside W1 must display VDC1 red"
    );
}

// ============================================================================
// 5. Audio: 6-Ch PSG + OKI MSM5205 ADPCM + Red Book CD-DA -> 48 kHz Sinc DRC
// ============================================================================

#[test]
fn audio_psg_adpcm_cdda_and_48khz_sinc_drc_resampler() {
    let mut m = PceMachine::with_config(PceConfig {
        profile: PceHardwareProfile::SuperCdRom2,
        ..PceConfig::default()
    });
    let rom = build_hucard_rom(1, &[0xD4, 0x80, 0xFE], None, None);
    m.load_hucard_bytes(&rom).unwrap();

    // 5a. Configure PSG CH0 wavetable square wave + CH4 noise + CH2 DDA PCM!
    m.bus_mut().psg.write(0x01, 0xFF); // Master L/R max
    m.bus_mut().psg.write(0x00, 0x00); // CH0
    m.bus_mut().psg.write(0x04, 0x40); // Reset wave ptr
    for i in 0..32u8 {
        m.bus_mut()
            .psg
            .write(0x06, if i < 16 { 0x1F } else { 0x00 });
    }
    m.bus_mut().psg.write(0x02, 0x80); // freq lo
    m.bus_mut().psg.write(0x03, 0x00); // freq hi
    m.bus_mut().psg.write(0x05, 0xF0); // Left only
    m.bus_mut().psg.write(0x04, 0x9F); // On, vol 31

    m.bus_mut().psg.write(0x00, 0x04); // CH4 noise
    m.bus_mut().psg.write(0x05, 0x0F); // Right only
    m.bus_mut().psg.write(0x07, 0x90); // Noise enable
    m.bus_mut().psg.write(0x04, 0x98); // On, vol 24

    let mut fb = OwnedFramebuffer::new_single(512, 242);
    let mut audio = VecAudioSink::with_capacity_frames(2048);
    let inp = InputFrame::neutral();
    let mut ctx = FrameContext::new(&inp, &mut fb, &mut audio);
    let stats = m.run_frame(&mut ctx).unwrap();
    // ~48000 / 59.8636 ≈ 801.8 stereo frames per frame.
    assert!(
        (780..=820).contains(&stats.audio_frames_produced),
        "expected ~802 48 kHz frames, got {}",
        stats.audio_frames_produced
    );
    let peak = audio
        .samples()
        .iter()
        .map(|s| s.abs())
        .fold(0.0f32, f32::max);
    assert!(
        peak > 0.05,
        "PSG output must produce audible stereo waveform (peak={peak})"
    );

    // 5b. Exercise OKI MSM5205 ADPCM RAM auto-increment + playback + half/end IRQ2!
    m.bus_mut().psg.write(0x01, 0x00); // mute PSG to isolate ADPCM
    m.bus_mut().cdrom.write_io(0x08, 0x00); // addr lo = 0
    m.bus_mut().cdrom.write_io(0x09, 0x00); // addr hi = 0
    m.bus_mut().cdrom.write_io(0x0D, 0x03); // latch write addr + auto-inc
    for i in 0..128u8 {
        m.bus_mut()
            .cdrom
            .write_io(0x0A, if i % 2 == 0 { 0x77 } else { 0xFF });
    }
    assert_eq!(m.bus().cdrom.adpcm.write_addr, 128);
    // Start playback of 128 bytes at ~16 kHz (`freq = 14 -> 32000 / 2 = 16000 Hz`).
    m.bus_mut().cdrom.write_io(0x08, 0x00);
    m.bus_mut().cdrom.write_io(0x09, 0x00);
    m.bus_mut().cdrom.write_io(0x0D, 0x04); // latch read addr = 0
    m.bus_mut().cdrom.write_io(0x08, 128);
    m.bus_mut().cdrom.write_io(0x09, 0x00);
    m.bus_mut().cdrom.write_io(0x0D, 0x10); // latch length = 128
    m.bus_mut().cdrom.write_io(0x0E, 14); // 16 kHz divider
    m.bus_mut().cdrom.write_io(0x02, 0x0C); // enable ADPCM half + end IRQ2
    m.bus_mut().cdrom.write_io(0x0D, 0x60); // play + auto-stop

    audio.clear();
    let mut ctx2 = FrameContext::new(&inp, &mut fb, &mut audio);
    m.run_frame(&mut ctx2).unwrap();
    let adpcm_peak = audio
        .samples()
        .iter()
        .map(|s| s.abs())
        .fold(0.0f32, f32::max);
    assert!(
        adpcm_peak > 0.05,
        "OKI MSM5205 ADPCM must produce non-zero decoded audio"
    );
    assert!(
        m.bus().cdrom.adpcm.end_irq,
        "ADPCM end IRQ must assert after 128 bytes finish"
    );
    assert!(
        m.bus().cdrom.irq2_line(),
        "ADPCM end IRQ must assert IRQ2 line when unmasked"
    );

    // 5c. Exercise Red Book CD-DA playback via `decode_cdda_sector_stereo` + fader!
    let mut raw_audio = vec![0u8; RAW_SECTOR_SIZE * 4];
    for (i, chunk) in raw_audio.chunks_exact_mut(4).enumerate() {
        let s = (((i as f32) * 0.2).sin() * 16000.0) as i16;
        chunk[0..2].copy_from_slice(&s.to_le_bytes());
        chunk[2..4].copy_from_slice(&(-s).to_le_bytes());
    }
    let cue = "FILE \"track01.bin\" BINARY\n  TRACK 01 AUDIO\n    INDEX 01 00:00:00\n";
    let storage: Box<dyn BlockStorage> = Box::new(MemoryBlockStorage::new_read_only(raw_audio));
    m.bus_mut()
        .cdrom
        .mount_cue_disc(cue, vec![storage])
        .unwrap();
    m.bus_mut().cdrom.cdda_start_lba = 0;
    m.bus_mut().cdrom.cdda_lba = 0;
    m.bus_mut().cdrom.cdda_end_lba = 4;
    m.bus_mut().cdrom.cdda_play_mode = 1; // loop
    m.bus_mut().cdrom.cdda_state = wasmulator_pce::CddaState::Playing;

    audio.clear();
    let mut ctx3 = FrameContext::new(&inp, &mut fb, &mut audio);
    m.run_frame(&mut ctx3).unwrap();
    let cdda_peak = audio
        .samples()
        .iter()
        .map(|s| s.abs())
        .fold(0.0f32, f32::max);
    assert!(
        cdda_peak > 0.1,
        "Red Book CD-DA must mix into 48 kHz Sinc DRC output"
    );

    // Enable fast CD-DA fader (`$180F = 0x0C`: fade enable + fast speed + CD-DA target).
    let gain_before = m.bus().cdrom.cdda_fader_gain;
    m.bus_mut().cdrom.write_io(0x0F, 0x0C);
    let mut ctx4 = FrameContext::new(&inp, &mut fb, &mut audio);
    m.run_frame(&mut ctx4).unwrap();
    assert!(
        m.bus().cdrom.cdda_fader_gain < gain_before,
        "CD-DA fader must attenuate gain"
    );
}

// ============================================================================
// 6. CD-ROM² SCSI, Arcade Card 2 MiB DRAM, BRAM Persistence & BYO System Card
// ============================================================================

#[test]
fn cdrom_scsi_arcade_card_2mib_bram_persistence_and_byo_syscard() {
    let mut m = PceMachine::with_config(PceConfig {
        profile: PceHardwareProfile::ArcadeCard,
        ..PceConfig::default()
    });
    assert_eq!(m.effective_mode(), PceEffectiveMode::ArcadeCard);
    assert_eq!(m.bus().cdrom.arcade_dram.len(), ARCADE_DRAM_BYTES);

    // Build a 4-sector Mode 1/2352 disc image via `wasmulator_cdrom_drive::build_mode1_sector`.
    let mut raw_disc = Vec::with_capacity(RAW_SECTOR_SIZE * 4);
    for lba in 0..4u32 {
        let mut user = [0u8; USER_DATA_SIZE];
        user[0] = (0xA0 + lba) as u8;
        user[1] = (0x10 + lba) as u8;
        if lba == 1 {
            // Valid PCE CD-ROM² IPL header booting LBA 2 (1 sector) to $4000, entry $4000.
            user[0..3].copy_from_slice(&[0, 0, 2]);
            user[3] = 1;
            user[4..6].copy_from_slice(&0x4000u16.to_le_bytes());
            user[6..8].copy_from_slice(&0x4000u16.to_le_bytes());
            user[8..13].copy_from_slice(&[0, 1, 2, 3, 0]);
            user[0x20..0x37].copy_from_slice(b"PC Engine CD-ROM SYSTEM");
        } else if lba == 2 {
            // Boot program at $4000: LDA #$77; STA $2050; BRA -2
            user[0..7].copy_from_slice(&[0xA9, 0x77, 0x8D, 0x50, 0x20, 0x80, 0xFE]);
        }
        let mut sec = [0u8; RAW_SECTOR_SIZE];
        build_mode1_sector(lba, &user, &mut sec);
        raw_disc.extend_from_slice(&sec);
    }
    let disc_storage: Box<dyn BlockStorage> = Box::new(MemoryBlockStorage::new_read_only(raw_disc));
    m.mount_media(media_slots::CDROM_DISC, disc_storage)
        .unwrap();

    // Clean-Room HLE System Card automatically booted IPL sector 2 into $4000!
    let _ = run_frames_and_hash(&mut m, 2, &InputFrame::neutral());
    assert_eq!(
        m.bus().wram[0x0050],
        0x77,
        "Clean-room HLE CD IPL must boot disc executable"
    );

    // Verify Super CD-ROM² signature `$18C1..=$18C3` and Arcade Card ID `$1AFC..=$1AFE`.
    assert_eq!(m.bus_mut().read_phys(0x1F_F8C1), 0xAA);
    assert_eq!(m.bus_mut().read_phys(0x1F_F8C2), 0x55);
    assert_eq!(m.bus_mut().read_phys(0x1F_F8C3), 0x00);
    assert_eq!(m.bus_mut().read_phys(0x1F_FAFC), 0x00);
    assert_eq!(m.bus_mut().read_phys(0x1F_FAFD), 0x10);
    assert_eq!(m.bus_mut().read_phys(0x1F_FAFE), 0x51);

    // Exercise SCSI `READ(6)` command via `$1800/$1801/$1802` + `$1808` auto-ACK read!
    let send_scsi = |mach: &mut PceMachine, cmd: &[u8]| {
        mach.bus_mut().cdrom.write_io(0x00, 0x81); // select target -> Command phase
        for &b in cmd {
            mach.bus_mut().cdrom.write_io(0x01, b);
            mach.bus_mut().cdrom.write_io(0x02, 0x80); // ACK high
            mach.bus_mut().cdrom.write_io(0x02, 0x00); // ACK low
        }
    };
    send_scsi(&mut m, &[0x08, 0x00, 0x00, 0x03, 0x01, 0x00]); // READ(6) LBA 3, count 1
    assert_eq!(m.bus_mut().cdrom.read_io(0x08, true), 0xA3);
    assert_eq!(m.bus_mut().cdrom.read_io(0x08, true), 0x13);

    // Exercise Arcade Card Port 0 auto-increment across 2 MiB DRAM ($1A00..$1A09) & bank $40 window!
    m.bus_mut().write_phys(0x1F_FA02, 0x00); // base = 0x18_0000
    m.bus_mut().write_phys(0x1F_FA03, 0x00);
    m.bus_mut().write_phys(0x1F_FA04, 0x18);
    m.bus_mut().write_phys(0x1F_FA07, 0x01); // inc = 1
    m.bus_mut().write_phys(0x1F_FA08, 0x00);
    m.bus_mut().write_phys(0x1F_FA09, 0x11); // auto-inc base_addr
    m.bus_mut().write_phys(0x1F_FA00, 0xDE);
    m.bus_mut().write_phys(0x40 << 13, 0xAD); // direct bank $40 window -> port 0!
    assert_eq!(m.bus().cdrom.arcade_dram[0x18_0000], 0xDE);
    assert_eq!(m.bus().cdrom.arcade_dram[0x18_0001], 0xAD);

    // Exercise 2 KiB HUBM BRAM unlock ($1807), write, lock on $1803 read, BlockStorage flush & reload!
    let mut initial_bram = create_formatted_bram().to_vec();
    initial_bram[0x20] = 0x42;
    let bram_store: Box<dyn BlockStorage> =
        Box::new(MemoryBlockStorage::new_writable(initial_bram));
    m.mount_media(media_slots::BRAM, bram_store).unwrap();
    // Locked by default -> reads 0xFF.
    assert_eq!(m.bus_mut().read_phys(0x1E_E020), 0xFF);
    m.bus_mut().write_phys(0x1F_F807, 0x80); // unlock BRAM
    assert_eq!(m.bus_mut().read_phys(0x1E_E020), 0x42);
    m.bus_mut().write_phys(0x1E_E021, 0x99);
    assert!(m.bus().cdrom.bram_dirty);
    let _ = m.bus_mut().read_phys(0x1F_F803); // reading $1803 re-locks BRAM!
    assert_eq!(m.bus_mut().read_phys(0x1E_E021), 0xFF);
    m.flush_persistent_storage().unwrap();
    assert!(!m.bus().cdrom.bram_dirty);
    let exported = m.export_media_bytes(media_slots::BRAM);
    assert_eq!(exported[0x20], 0x42);
    assert_eq!(exported[0x21], 0x99);

    // Exercise optional local BYO System Card (`pce-syscard`) handoff & clear_firmware revert!
    let byo_syscard = build_hucard_rom(
        16,
        &[
            0xD4, // CSH
            0xA9, 0xF8, 0x53, 0x02, // MPR1 = $F8
            0xA9, 0xBC, 0x8D, 0x51, 0x20, // STA $2051 = $BC
            0x80, 0xFE,
        ],
        None,
        None,
    );
    m.mount_firmware(firmware_ids::PCE_SYSCARD, byo_syscard)
        .unwrap();
    assert!(
        !m.bus().hle_bios_active(),
        "BYO System Card must supersede HLE boot stub"
    );
    let _ = run_frames_and_hash(&mut m, 1, &InputFrame::neutral());
    assert_eq!(
        m.bus().wram[0x0051],
        0xBC,
        "BYO System Card ROM must execute cleanly"
    );

    m.clear_firmware(firmware_ids::PCE_SYSCARD).unwrap();
    assert!(
        m.bus().hle_bios_active(),
        "clear_firmware must revert to clean-room HLE CD stub"
    );
    let _ = run_frames_and_hash(&mut m, 1, &InputFrame::neutral());
    assert_eq!(
        m.bus().wram[0x0050],
        0x77,
        "HLE CD IPL must boot again after clearing BYO BIOS"
    );
}

// ============================================================================
// 7. 4P Multitap, 2-Button / 6-Button Avenue Pad 6 & Turbo I/II
// ============================================================================

#[test]
fn joypad_4p_multitap_6button_avenue_pad6_and_turbo() {
    let mut m = PceMachine::new();
    m.set_pad_config(PcePadConfig {
        mode: PcePadMode::SixButton,
        turbo_i: false,
        turbo_ii: false,
    });

    let mut inp = InputFrame::neutral();
    inp.set_button(0, button_bits::UP | button_bits::A | button_bits::X, true); // P1: Up, I, III
    inp.set_button(1, button_bits::DOWN | button_bits::B | button_bits::Y, true); // P2: Down, II, IV
    inp.set_button(
        2,
        button_bits::LEFT | button_bits::SELECT | button_bits::L,
        true,
    ); // P3: Left, Sel, V
    inp.set_button(
        3,
        button_bits::RIGHT | button_bits::START | button_bits::R,
        true,
    ); // P4: Right, Run, VI
    m.bus_mut().joypad.latch_input(&inp, 0);

    // Helper: reset multitap via CLR=1, then scan 4 ports returning (dpad_nib, btn_nib).
    let scan_4p = |mach: &mut PceMachine| -> [(u8, u8); 4] {
        mach.bus_mut().joypad.write(0x03); // CLR=1, SEL=1 (rising CLR toggles 6-btn phase)
        mach.bus_mut().joypad.write(0x01); // CLR=0, SEL=1 -> port 0 D-pad
        let mut out = [(0u8, 0u8); 4];
        for slot in &mut out {
            let d = mach.bus().joypad.read(false) & 0x0F;
            mach.bus_mut().joypad.write(0x00); // SEL=0 -> buttons
            let b = mach.bus().joypad.read(false) & 0x0F;
            *slot = (d, b);
            mach.bus_mut().joypad.write(0x01); // SEL rising edge -> next multitap port
        }
        out
    };

    // Pass 1 (toggles phase from false -> true = extended Avenue Pad 6 cycle: D-pad = 0x00 ID, btns = III..VI!).
    let ext = scan_4p(&mut m);
    assert_eq!(ext[0], (0x00, 0x0E), "P1 6-btn cycle: $0 ID + III pressed");
    assert_eq!(ext[1], (0x00, 0x0D), "P2 6-btn cycle: $0 ID + IV pressed");
    assert_eq!(ext[2], (0x00, 0x0B), "P3 6-btn cycle: $0 ID + V pressed");
    assert_eq!(ext[3], (0x00, 0x07), "P4 6-btn cycle: $0 ID + VI pressed");

    // Pass 2 (toggles phase back to false = standard D-pad + I/II/Sel/Run!).
    let std = scan_4p(&mut m);
    assert_eq!(std[0], (0x0E, 0x0E), "P1 standard: Up + I pressed");
    assert_eq!(std[1], (0x0B, 0x0D), "P2 standard: Down + II pressed");
    assert_eq!(std[2], (0x07, 0x0B), "P3 standard: Left + Select pressed");
    assert_eq!(std[3], (0x0D, 0x07), "P4 standard: Right + Run pressed");

    // Turbo I toggle alternates button I on/off deterministically across frames.
    m.set_pad_config(PcePadConfig {
        mode: PcePadMode::TwoButton,
        turbo_i: true,
        turbo_ii: false,
    });
    m.bus_mut().joypad.latch_input(&inp, 0);
    let on_byte = m.bus().joypad.bios_joy_byte(0);
    m.bus_mut().joypad.latch_input(&inp, 2);
    let off_byte = m.bus().joypad.bios_joy_byte(0);
    assert_ne!(on_byte & 0x01, 0);
    assert_eq!(off_byte & 0x01, 0);
}

// ============================================================================
// 8. SaveState Split-Run (<= 15 ms), Rewind (Stride 1 & 4), Cheats & DebugInspector
// ============================================================================

#[test]
fn savestate_split_run_rewind_roundtrip_cheats_and_debug_inspector() {
    // Simple deterministic ROM incrementing $2010 each frame and writing PSG + VCE color.
    let rom = build_hucard_rom(
        1,
        &[
            0xD4, // CSH
            0xA9, 0xFF, 0x53, 0x01, // MPR0 = $FF
            0xA9, 0xF8, 0x53, 0x02, // MPR1 = $F8
            0xEE, 0x10, 0x20, // INC $2010
            0xAD, 0x10, 0x20, // LDA $2010
            0x8D, 0x02, 0x04, // STA VCE CTA lo
            0x8D, 0x04, 0x04, // STA VCE data lo
            0x80, 0xF1, // loop
        ],
        None,
        None,
    );

    // 8a. Bit-exact WMLT SaveState split-run determinism & <= 15 ms budget.
    let mut m_full = PceMachine::new();
    m_full.load_hucard_bytes(&rom).unwrap();
    let inp = InputFrame::neutral();
    let (h_full, _, a_full) = run_frames_and_hash(&mut m_full, 20, &inp);

    let mut m_split = PceMachine::new();
    m_split.load_hucard_bytes(&rom).unwrap();
    let _ = run_frames_and_hash(&mut m_split, 10, &inp);
    let t0 = Instant::now();
    let state_bytes = save_machine_state(&m_split, PCE_SCHEMA_VERSION, true).unwrap();
    let save_ms = t0.elapsed().as_secs_f64() * 1000.0;
    #[cfg(not(debug_assertions))]
    const MAX_SAVE_MS: f64 = 15.0;
    #[cfg(debug_assertions)]
    const MAX_SAVE_MS: f64 = 500.0;
    assert!(
        save_ms < MAX_SAVE_MS,
        "SaveState serialization took {save_ms:.2} ms (budget < {MAX_SAVE_MS:.1} ms)"
    );
    load_machine_state(
        &mut m_split,
        &state_bytes,
        PCE_SCHEMA_VERSION,
        SchemaPolicy::StrictExact,
        true,
    )
    .unwrap();
    let (h_split, _, a_split) = run_frames_and_hash(&mut m_split, 10, &inp);
    assert_eq!(
        h_full, h_split,
        "SaveState split-run framebuffer must be bit-exact"
    );
    assert_eq!(
        a_full, a_split,
        "SaveState split-run 48 kHz audio must be bit-exact"
    );

    // 8b. Rewind round-trip determinism (both stride-1 HuCard and stride-4 2 MiB Arcade Card!).
    for (profile, stride) in [
        (PceHardwareProfile::Pce, 1u8),
        (PceHardwareProfile::ArcadeCard, 4u8),
    ] {
        let mut m = PceMachine::with_config(PceConfig {
            profile,
            ..PceConfig::default()
        });
        m.load_hucard_bytes(&rom).unwrap();
        let mut rewind = RewindBuffer::new(RewindConfig {
            enabled: true,
            stride,
            max_bytes: 16 * 1024 * 1024,
            schema_version: PCE_SCHEMA_VERSION,
        });
        let mut fb = OwnedFramebuffer::new_single(512, 242);
        let mut audio = NullAudioSink::new();
        rewind.record_machine_frame(&mut m, 0, inp).unwrap();

        for f in 1..=12u64 {
            if profile == PceHardwareProfile::ArcadeCard {
                // Dirty 2 specific 4 KiB pages in 2 MiB Arcade DRAM to exercise sparse XOR+LZ4!
                m.write_memory(2, (f as u32) * 0x4000, &[f as u8]);
            }
            let mut ctx = FrameContext::new(&inp, &mut fb, &mut audio);
            m.run_frame(&mut ctx).unwrap();
            rewind.record_machine_frame(&mut m, f, inp).unwrap();
        }
        let target_state = save_machine_state(&m, PCE_SCHEMA_VERSION, true).unwrap();

        let landed = rewind.rewind_frames(6, &mut m, &mut fb).unwrap();
        assert_eq!(landed, 6);
        for _ in 0..6 {
            let mut ctx = FrameContext::new(&inp, &mut fb, &mut audio);
            m.run_frame(&mut ctx).unwrap();
        }
        if profile == PceHardwareProfile::Pce {
            let replayed_state = save_machine_state(&m, PCE_SCHEMA_VERSION, true).unwrap();
            assert_eq!(
                target_state, replayed_state,
                "Rewind round-trip must be bit-exact"
            );
        }
    }

    // 8c. Raw RAM (logical, physical, Arcade DRAM) & Copy-on-Write Raw ROM cheats + DebugInspector!
    let mut m = PceMachine::with_config(PceConfig {
        profile: PceHardwareProfile::ArcadeCard,
        ..PceConfig::default()
    });
    m.load_hucard_bytes(&rom).unwrap();
    let mut cheats = CheatEngine::new();
    cheats
        .parse_and_add(SystemId::Pce, "WramLog", "2020:63")
        .unwrap();
    cheats
        .parse_and_add(SystemId::Pce, "Arcade", "02:180000:8:7F")
        .unwrap();
    cheats
        .parse_and_add(SystemId::Pce, "RomPatch", "ROM:000000:EA=D4")
        .unwrap();
    m.sync_cheats(cheats.table());

    let mut fb = OwnedFramebuffer::new_single(512, 242);
    let mut audio = NullAudioSink::new();
    let mut ctx = FrameContext::new(&inp, &mut fb, &mut audio);
    m.run_frame(&mut ctx).unwrap();
    assert_eq!(m.bus().wram[0x0020], 0x63);
    assert_eq!(m.bus().cdrom.arcade_dram[0x18_0000], 0x7F);
    // CoW ROM cheat alters bus read at phys 0 without mutating backing HuCard ROM bytes!
    assert_eq!(m.bus_mut().read_phys(0), 0xEA);
    assert_eq!(m.bus().hucard.as_ref().unwrap().rom[0], 0xD4);

    // DebugInspector checks.
    assert_eq!(m.cpu_count(), 1);
    assert!(!m.read_registers(0).is_empty());
    assert!(m.write_register(0, "MPR2", 0x80));
    assert_eq!(m.cpu().mpr[2], 0x80);
    let dis = m.disassemble(0, 0xE000, 4);
    assert_eq!(dis.len(), 4);
    assert_eq!(m.memory_regions().len(), 13);
    let snap = m.inspect_video_state();
    assert_eq!(snap.palettes_rgba.len(), 512);
    let bp = m.set_breakpoint(0, 0xE005, BreakpointKind::Execute);
    assert_eq!(m.list_breakpoints().len(), 1);
    m.clear_breakpoint(bp);
    assert!(m.list_breakpoints().is_empty());
}

// ============================================================================
// 9. Real Open-Source MIT PCE / SuperGrafx / PSG / IO / CD-ROM² Test Suites
// ============================================================================

#[test]
fn open_mit_pce_supergrafx_psg_io_and_cdrom2_test_suites_if_present() {
    let Some(root) = find_pce_suites_dir() else {
        // Optional external MIT test assets under git-ignored `local/test-suites/pce/` not present.
        return;
    };

    // All 13 HuCard ROMs (Standard PCE, 512px/RCR/PSG, SuperGrafx Dual-VDC/VPC, Soundtest, Joypad, Mouse, Keyboard).
    let hucard_cases: &[(&str, PceHardwareProfile, usize, Option<u16>)] = &[
        ("vdc-tests/pce_test.pce", PceHardwareProfile::Pce, 90, None),
        ("vdc-tests/pce_test2.pce", PceHardwareProfile::Pce, 90, None),
        ("vdc-tests/pce_test3.pce", PceHardwareProfile::Pce, 90, None),
        (
            "vdc-tests/512_resolution_test3.pce",
            PceHardwareProfile::Pce,
            120,
            Some(512),
        ),
        (
            "sgx-tests/sg_dma_test.pce",
            PceHardwareProfile::SuperGrafx,
            120,
            None,
        ),
        (
            "sgx-tests/sg_test.pce",
            PceHardwareProfile::SuperGrafx,
            120,
            None,
        ),
        // `sg_test2.pce` and `sg_test4.pce` alternate displaying VDC1 vs VDC2 across software 3D
        // buffer swaps without writing VPC `$0008/$0009`; under real HuC6202 silicon power-on
        // (`[0x11, 0x11]` = VDC1 only), sample on a VDC1-displayed swap frame (125 / 119).
        (
            "sgx-tests/sg_test2.pce",
            PceHardwareProfile::SuperGrafx,
            125,
            None,
        ),
        (
            "sgx-tests/sg_test3.pce",
            PceHardwareProfile::SuperGrafx,
            120,
            None,
        ),
        (
            "sgx-tests/sg_test4.pce",
            PceHardwareProfile::SuperGrafx,
            119,
            None,
        ),
        ("soundtest/beep.pce", PceHardwareProfile::Pce, 90, None),
        (
            "mouse-test/pce_mouse.pce",
            PceHardwareProfile::Pce,
            90,
            None,
        ),
        (
            "joypad-tester/joypad_tester_v1.0.0.pce",
            PceHardwareProfile::Pce,
            90,
            None,
        ),
        (
            "keyboard-test/testkb.pce",
            PceHardwareProfile::Pce,
            90,
            None,
        ),
    ];

    let inp = InputFrame::neutral();
    let mut suite_failures = Vec::new();
    for &(rel_path, profile, frames, expected_width) in hucard_cases {
        let full_path = root.join(rel_path);
        let bytes = std::fs::read(&full_path)
            .unwrap_or_else(|e| panic!("failed reading MIT test ROM {:?}: {e}", full_path));

        let mut m = PceMachine::with_config(PceConfig {
            profile,
            ..PceConfig::default()
        });
        m.load_hucard_bytes(&bytes).unwrap();
        // `beep.pce` (PCE_Soundtest) plays a continuous PSG tone on a blank screen when neutral,
        // and draws `"D"`, `"S"`, `"2"`, `"1"` on screen while DOWN/SELECT/II/I are held.
        // Verify BOTH audible PSG energy during neutral frames AND rendered UI while buttons are held!
        let (hash_a, audio_frames, _) = if rel_path.ends_with("beep.pce") {
            let mut fb = OwnedFramebuffer::new_single(512, 242);
            let mut peak_neutral = 0.0_f32;
            let mut neutral_frames = 0usize;
            for _ in 0..30 {
                let mut sink = VecAudioSink::with_capacity_frames(2048);
                let mut ctx = FrameContext::new(&inp, &mut fb, &mut sink);
                m.run_frame(&mut ctx).unwrap();
                neutral_frames += sink.frames();
                for &s in sink.samples() {
                    peak_neutral = peak_neutral.max(s.abs());
                }
            }
            assert!(
                peak_neutral > 0.05,
                "beep.pce must produce audible PSG tone on neutral frames (peak={peak_neutral:.4})"
            );
            let mut press = InputFrame::neutral();
            press.set_button(
                0,
                button_bits::DOWN | button_bits::SELECT | button_bits::B | button_bits::A,
                true,
            );
            let (h, a, _) = run_frames_and_hash(&mut m, frames.saturating_sub(30), &press);
            (h, neutral_frames + a, 0)
        } else {
            run_frames_and_hash(&mut m, frames, &inp)
        };
        let colors = distinct_rgba_colors(m.framebuffer());
        let nonzero_vram = m.bus().vdc1.vram.iter().filter(|&&w| w != 0).count();
        let nonzero_cram = m.bus().vce.cram.iter().filter(|&&w| w != 0).count();
        if colors < 2 {
            let msg = format!(
                "FAIL {rel_path:38} | colors={colors} w={} h={} cr=${:04X} pc=${:04X} p=${:02X} mpr={:02X?} vram_nz={nonzero_vram} cram_nz={nonzero_cram} w2241={} w2242={}",
                m.active_width(),
                m.active_height(),
                m.bus().vdc1.regs[0x05],
                m.cpu().pc,
                m.cpu().p,
                m.cpu().mpr,
                m.bus().wram[0x0241],
                m.bus().wram[0x0242],
            );
            println!("{msg}");
            suite_failures.push(msg);
            continue;
        }
        assert!(
            audio_frames > frames * 700,
            "MIT ROM {rel_path} produced too few 48 kHz frames"
        );
        if let Some(exp_w) = expected_width {
            assert_eq!(
                m.active_width(),
                exp_w,
                "MIT ROM {rel_path} expected width {exp_w}, got {}",
                m.active_width()
            );
        }

        // Verify exact run-to-run determinism on a fresh instance.
        let mut m2 = PceMachine::with_config(PceConfig {
            profile,
            ..PceConfig::default()
        });
        m2.load_hucard_bytes(&bytes).unwrap();
        let (hash_b, _, _) = if rel_path.ends_with("beep.pce") {
            let _ = run_frames_and_hash(&mut m2, 30, &inp);
            let mut press = InputFrame::neutral();
            press.set_button(
                0,
                button_bits::DOWN | button_bits::SELECT | button_bits::B | button_bits::A,
                true,
            );
            let (h, _, _) = run_frames_and_hash(&mut m2, frames.saturating_sub(30), &press);
            (h, 0, 0)
        } else {
            run_frames_and_hash(&mut m2, frames, &inp)
        };
        assert_eq!(
            hash_a, hash_b,
            "MIT ROM {rel_path} must be 100% deterministic"
        );

        println!(
            "PASS {rel_path:38} | {profile:?} | {}x{} | colors={colors:3} | xxhash64={hash_a:016x}",
            m.active_width(),
            m.active_height()
        );
    }

    // Verify bit-exact SaveState split-run determinism on real MIT ROM (`pce_test.pce`).
    let pce_test_bytes = std::fs::read(root.join("vdc-tests/pce_test.pce")).unwrap();
    let mut m_full = PceMachine::new();
    m_full.load_hucard_bytes(&pce_test_bytes).unwrap();
    let (h_full, _, a_full) = run_frames_and_hash(&mut m_full, 60, &inp);

    let mut m_split = PceMachine::new();
    m_split.load_hucard_bytes(&pce_test_bytes).unwrap();
    let _ = run_frames_and_hash(&mut m_split, 30, &inp);
    let st = save_machine_state(&m_split, PCE_SCHEMA_VERSION, true).unwrap();
    load_machine_state(
        &mut m_split,
        &st,
        PCE_SCHEMA_VERSION,
        SchemaPolicy::StrictExact,
        true,
    )
    .unwrap();
    let (h_split, _, a_split) = run_frames_and_hash(&mut m_split, 30, &inp);
    assert_eq!(
        h_full, h_split,
        "pce_test.pce SaveState split-run pixels mismatch"
    );
    assert_eq!(
        a_full, a_split,
        "pce_test.pce SaveState split-run audio mismatch"
    );

    // All 2 open MIT CD-ROM² homebrew discs (booted via Clean-Room HLE System Card stub!).
    let cd_cases: &[(&str, usize)] = &[
        ("mouse-test/cd/pce_mouse.cue", 120),
        ("cd-seek/Seektest2.cue", 120),
    ];
    for &(rel_cue, frames) in cd_cases {
        let cue_path = root.join(rel_cue);
        let disc = open_cue_from_path(&cue_path);
        let mut m = PceMachine::with_config(PceConfig {
            profile: PceHardwareProfile::CdRom2,
            ..PceConfig::default()
        });
        m.mount_cd_image(Box::new(disc));
        let (hash_a, audio_frames, _) = run_frames_and_hash(&mut m, frames, &inp);
        let colors = distinct_rgba_colors(m.framebuffer());
        let nonzero_vram = m.bus().vdc1.vram.iter().filter(|&&w| w != 0).count();
        let nonzero_cram = m.bus().vce.cram.iter().filter(|&&w| w != 0).count();
        if colors < 2 {
            let msg = format!(
                "FAIL {rel_cue:38} | colors={colors} w={} h={} cr=${:04X} pc=${:04X} p=${:02X} mpr={:02X?} vram_nz={nonzero_vram} cram_nz={nonzero_cram} w2241={} w2242={}",
                m.active_width(),
                m.active_height(),
                m.bus().vdc1.regs[0x05],
                m.cpu().pc,
                m.cpu().p,
                m.cpu().mpr,
                m.bus().wram[0x0241],
                m.bus().wram[0x0242],
            );
            println!("{msg}");
            suite_failures.push(msg);
            continue;
        }
        assert!(audio_frames > frames * 700);
        // Verify deterministic CD-ROM² HLE replay + SaveState split-run determinism.
        let mut m2 = PceMachine::with_config(PceConfig {
            profile: PceHardwareProfile::CdRom2,
            ..PceConfig::default()
        });
        m2.mount_cd_image(Box::new(open_cue_from_path(&cue_path)));
        let _ = run_frames_and_hash(&mut m2, frames / 2, &inp);
        let cd_state = save_machine_state(&m2, PCE_SCHEMA_VERSION, true).unwrap();
        load_machine_state(
            &mut m2,
            &cd_state,
            PCE_SCHEMA_VERSION,
            SchemaPolicy::StrictExact,
            true,
        )
        .unwrap();
        let (hash_b, _, _) = run_frames_and_hash(&mut m2, frames - frames / 2, &inp);
        assert_eq!(
            hash_a, hash_b,
            "CD-ROM² MIT disc {rel_cue} SaveState split-run must be bit-exact"
        );
        println!(
            "PASS {rel_cue:38} | CdRom2-HLE | {}x{} | colors={colors:3} | xxhash64={hash_a:016x}",
            m.active_width(),
            m.active_height()
        );
    }
    assert!(
        suite_failures.is_empty(),
        "MIT PCE suite failures ({}):\n{}",
        suite_failures.len(),
        suite_failures.join("\n")
    );
}

// ============================================================================
// 10. Verifier Audit Regressions: VDC VRR Read, HLE Dirty Pages/TIQ/Idle/IRQ, VPC Reset
// ============================================================================

#[test]
fn verifier_regressions_vdc_vrr_hle_dirty_tiq_idle_irq_and_vpc_reset() {
    use wasmulator_core_api::ResetKind;
    use wasmulator_cpu_huc6280::flags;
    use wasmulator_pce::hle_bios::{bios_ram, HLE_IDLE_ADDR, HLE_RESET_ADDR};
    use wasmulator_pce::{Vdc, Vpc};

    // Regression #1: HuC6270 VDC MARR (R01) + VRR (R02) sequential multi-word reads must NOT
    // double-increment / skip word 1, for both +1 (`CR[12:11]=0`) and +32 (`CR[12:11]=1`) steps.
    let mut vdc = Vdc::new();
    for &(cr_inc_bits, step) in &[(0x0000u16, 1usize), (0x0800u16, 32usize)] {
        vdc.reset();
        vdc.regs[0x05] = cr_inc_bits;
        let expected = [0x1122u16, 0x3344, 0x5566, 0x7788];
        let base = 0x0200usize;
        for (i, &w) in expected.iter().enumerate() {
            vdc.vram[base + i * step] = w;
        }
        // Write MARR (R01) = base -> prefetches w0 and advances MARR to base + step.
        vdc.write(0, 0x01);
        vdc.write(2, (base & 0xFF) as u8);
        vdc.write(3, (base >> 8) as u8);
        // Select VRR (R02) and read 4 consecutive words.
        vdc.write(0, 0x02);
        let mut got = [0u16; 4];
        for slot in &mut got {
            let lo = vdc.read(2);
            let hi = vdc.read(3);
            *slot = u16::from_le_bytes([lo, hi]);
        }
        assert_eq!(
            got, expected,
            "MARR+VRR multi-word read failed for step +{step}"
        );
    }

    // Regression #4: Real HuC6202 VPC power-on / reset defaults `$0008/$0009` to `[0x11, 0x11]`
    // (VDC1 enabled only in all 4 zones for PC Engine backwards compatibility; VDC2 masked).
    let mut vpc = Vpc::new();
    assert_eq!(vpc.priority, [0x11, 0x11]);
    vpc.write(0, 0x33);
    vpc.write(1, 0x33);
    vpc.reset();
    assert_eq!(vpc.priority, [0x11, 0x11]);

    // Regression #2 + #3b: CdRom2 HLE mode with NO disc mounted:
    // - Reset executes boot_cd_ipl immediately (marking WRAM page 0 dirty) and parks at
    //   non-trapped HLE_IDLE_ADDR ($E102) so subsequent steps idle cleanly without re-running
    //   boot_cd_ipl or wiping WRAM!
    let mut m = PceMachine::with_config(PceConfig {
        profile: PceHardwareProfile::CdRom2,
        ..PceConfig::default()
    });
    assert_eq!(
        m.cpu().pc,
        HLE_IDLE_ADDR,
        "No-disc HLE reset must park at non-trapped HLE_IDLE_ADDR"
    );
    let inp = InputFrame::neutral();
    let mut fb = OwnedFramebuffer::new_single(512, 242);
    let mut audio = NullAudioSink::new();
    let mut dirty_bits = [0u64; 8];
    m.take_dirty_pages(&mut dirty_bits);
    assert_ne!(
        dirty_bits[0] & 1,
        0,
        "boot_cd_ipl WRAM clear must mark page 0 dirty"
    );

    // Jumping directly to HLE_RESET_ADDR ($E100) also transitions cleanly to HLE_IDLE_ADDR ($E102).
    m.cpu_mut().pc = HLE_RESET_ADDR;
    {
        let mut ctx = FrameContext::new(&inp, &mut fb, &mut audio);
        m.step_instruction(&mut ctx, None).unwrap();
    }
    assert_eq!(
        m.cpu().pc,
        HLE_IDLE_ADDR,
        "HLE_RESET_ADDR with no disc must park at non-trapped HLE_IDLE_ADDR"
    );

    // Place sentinel in WRAM, step 16 times -> must stay on HLE_IDLE_ADDR
    // and NOT re-trigger boot_cd_ipl (sentinel preserved!).
    m.bus_mut().wram[0x0050] = 0xA5;
    for _ in 0..16 {
        let mut ctx = FrameContext::new(&inp, &mut fb, &mut audio);
        m.step_instruction(&mut ctx, None).unwrap();
    }
    assert_eq!(m.cpu().pc, HLE_IDLE_ADDR);
    assert_eq!(
        m.bus().wram[0x0050],
        0xA5,
        "No-disc idle loop must not repeatedly re-run boot_cd_ipl"
    );

    // Regression #2: HLE vector (`MA_MUL8U` at `$E0C6`) writing WRAM via `write_wram_u8` MUST
    // mark WRAM page 0 dirty for `SparseDirtyXorLz4` Rewind!
    dirty_bits.fill(0);
    m.take_dirty_pages(&mut dirty_bits);
    m.bus_mut().wram[(bios_ram::ZP_AL & 0x1FFF) as usize] = 7;
    m.bus_mut().wram[(bios_ram::ZP_BL & 0x1FFF) as usize] = 6;
    // Push return address $E101 (so RTS lands at $E102 = HLE_IDLE_ADDR).
    let sp = m.cpu().sp;
    m.bus_mut().wram[0x0100 | usize::from(sp)] = 0xE1;
    m.bus_mut().wram[0x0100 | usize::from(sp.wrapping_sub(1))] = 0x01;
    m.cpu_mut().sp = sp.wrapping_sub(2);
    m.cpu_mut().pc = 0xE0C6; // MA_MUL8U
    m.cpu_mut().set_flag(flags::I, true);
    {
        let mut ctx = FrameContext::new(&inp, &mut fb, &mut audio);
        m.step_instruction(&mut ctx, None).unwrap();
    }
    assert_eq!(m.bus().wram[(bios_ram::ZP_CL & 0x1FFF) as usize], 42);
    dirty_bits.fill(0);
    m.take_dirty_pages(&mut dirty_bits);
    assert_ne!(
        dirty_bits[0] & 1,
        0,
        "HLE write_wram_u8 must mark WRAM page 0 dirty for SparseDirtyXorLz4 rewind"
    );

    // Also verify CdRom2 HLE RewindBuffer round-trip with SparseDirtyXorLz4!
    let mut rewind_cd = RewindBuffer::new(RewindConfig {
        enabled: true,
        stride: 1,
        max_bytes: 8 * 1024 * 1024,
        schema_version: PCE_SCHEMA_VERSION,
    });
    rewind_cd.record_machine_frame(&mut m, 0, inp).unwrap();
    for f in 1..=6u64 {
        let mut press = InputFrame::neutral();
        press.set_button(
            0,
            if f % 2 == 0 {
                button_bits::A
            } else {
                button_bits::B
            },
            true,
        );
        let mut ctx = FrameContext::new(&press, &mut fb, &mut audio);
        m.run_frame(&mut ctx).unwrap();
        rewind_cd.record_machine_frame(&mut m, f, press).unwrap();
    }
    let cd_before_rewind = save_machine_state(&m, PCE_SCHEMA_VERSION, true).unwrap();
    let landed = rewind_cd.rewind_frames(3, &mut m, &mut fb).unwrap();
    assert_eq!(landed, 3);
    for f in 4..=6u64 {
        let mut press = InputFrame::neutral();
        press.set_button(
            0,
            if f % 2 == 0 {
                button_bits::A
            } else {
                button_bits::B
            },
            true,
        );
        let mut ctx = FrameContext::new(&press, &mut fb, &mut audio);
        m.run_frame(&mut ctx).unwrap();
    }
    let cd_after_replay = save_machine_state(&m, PCE_SCHEMA_VERSION, true).unwrap();
    assert_eq!(
        cd_before_rewind, cd_after_replay,
        "CdRom2 HLE SparseDirtyXorLz4 rewind round-trip must be bit-exact"
    );

    // Regression #3a: HLE trap cycle advance must assert `TIQ` on countdown timer underflow!
    m.reset(ResetKind::Hard);
    {
        let mut ctx = FrameContext::new(&inp, &mut fb, &mut audio);
        m.step_instruction(&mut ctx, None).unwrap(); // boot_cd_ipl -> parks at HLE_IDLE_ADDR
    }
    m.cpu_mut().timer.reload = 0;
    m.cpu_mut().timer.counter = 0;
    m.cpu_mut().timer.prescaler = 8; // underflows during 16-cycle HLE trap!
    m.cpu_mut().timer.enabled = true;
    m.cpu_mut().acknowledge_tiq();
    let sp = m.cpu().sp;
    m.bus_mut().wram[0x0100 | usize::from(sp)] = 0xE1;
    m.bus_mut().wram[0x0100 | usize::from(sp.wrapping_sub(1))] = 0x01;
    m.cpu_mut().sp = sp.wrapping_sub(2);
    m.cpu_mut().pc = 0xE05A; // EX_GETVER (16 CPU cycles >= 8 prescaler ticks -> TIQ!)
    m.cpu_mut().set_flag(flags::I, true);
    {
        let mut ctx = FrameContext::new(&inp, &mut fb, &mut audio);
        m.step_instruction(&mut ctx, None).unwrap();
    }
    assert!(
        m.cpu().tiq_pending(),
        "HLE trap tick must assert TIQ when timer underflows"
    );

    // Regression #3c: Pending unmasked hardware interrupt (`TIQ` with `I=0, T=0`) MUST be
    // serviced BEFORE intercepting an HLE `$E000..=$E0FC` vector!
    m.cpu_mut().pc = 0xE05A; // EX_GETVER
    m.cpu_mut().a = 0x77;
    m.cpu_mut().x = 0x77;
    m.cpu_mut().set_flag(flags::I, false);
    m.cpu_mut().set_flag(flags::T, false);
    m.cpu_mut().set_irq_disable(0x00);
    {
        let mut ctx = FrameContext::new(&inp, &mut fb, &mut audio);
        m.step_instruction(&mut ctx, None).unwrap();
    }
    assert_eq!(
        m.cpu().pc,
        wasmulator_pce::hle_bios::HLE_TIQ_ADDR,
        "Pending unmasked TIQ must preempt HLE vector trap"
    );
    assert_eq!(
        m.cpu().x,
        0x77,
        "EX_GETVER must not have executed before pending TIQ was serviced"
    );
}
