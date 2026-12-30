// SPDX-License-Identifier: MIT
//! Comprehensive Phase 13 NEC PC-9801 / PC-9821 integration test suite covering:
//! - Locked Phase 13 descriptor, ABI, and all 3 profiles (`pc9801vm`, `pc9801vx`, `pc9821`)
//! - Diskless HLE BIOS boot with embedded `jis-font` Kanji + interactive keyboard echo
//! - Master GDC 80×25 text/attributes + CG ports (`$A1/$A3/$A5/$A9`) ANK & JIS Kanji
//! - Slave GDC 16-color GRB444 + GRCG (TDW/RMW/TCR) + EGC (`$4A0..=$4AE` 16-bit ROP/shifter)
//! - PC-9821 256-color PEGC (`640×480` 60 Hz) + 80386 PM + 4 KiB Paging + x87 FPU + Stage 2 `runtime-jit`
//! - PC-9801-26K / PC-9801-86 (OPNA + PCM FIFO) / CS4231 WSS + PIT Beeper audio (`peak <= 1.0`, 0 NaN/Inf)
//! - Writable `.fdi`, multi-disk `.d88`, CoW `.hdi` (`WCOV`) overlay round-trip & standalone HDD IPL boot
//! - `WMLT` SaveState split-run determinism, stride-4 Rewind, Raw RAM cheats, `DebugInspector`,
//!   BYO firmware size validation & HLE fallback, and `WasmulatorPc98` control plane.

#![forbid(unsafe_code)]

use wasmulator_core_api::{
    button_bits, DebugInspector, FrameContext, InputFrame, Machine, MemoryBlockStorage,
    OwnedFramebuffer, PixelFormat, ResetKind, SystemId, VecAudioSink,
};
use wasmulator_cpu_x86::X86Bus;
use wasmulator_fdc_disk::{D88Disk, D88Image, D88MediaType};
use wasmulator_pc98::{
    firmware_ids, firmware_sizes, media_slots, Pc98Config, Pc98Machine, Pc98Profile,
    Pc98SoundBoard, WasmulatorPc98, PC98_DESCRIPTOR, PC98_DESCRIPTOR_31K, PC98_SCHEMA_VERSION,
};
use wasmulator_runtime_common::{
    load_machine_state, save_machine_state, xxhash64, CheatEngine, RewindBuffer, RewindConfig,
    SchemaPolicy,
};

fn build_anex86_fdi(ipl_code: &[u8]) -> Vec<u8> {
    let mut fdi = vec![0u8; 4096 + 1_261_568];
    // Anex86 4096-byte .fdi header (77 cyls × 2 heads × 8 sectors × 1024 B = 1,261,568 B)
    fdi[0..4].copy_from_slice(&0u32.to_le_bytes()); // dummy
    fdi[4..8].copy_from_slice(&0x90u32.to_le_bytes()); // fddtype = 2HD 1MB
    fdi[8..12].copy_from_slice(&4096u32.to_le_bytes()); // headersize
    fdi[12..16].copy_from_slice(&1_261_568u32.to_le_bytes()); // fddsize
    fdi[16..20].copy_from_slice(&1024u32.to_le_bytes()); // sectorsize
    fdi[20..24].copy_from_slice(&8u32.to_le_bytes()); // sectors
    fdi[24..28].copy_from_slice(&2u32.to_le_bytes()); // surfaces
    fdi[28..32].copy_from_slice(&77u32.to_le_bytes()); // cylinders
    let copy_len = ipl_code.len().min(1024);
    fdi[4096..4096 + copy_len].copy_from_slice(&ipl_code[..copy_len]);
    fdi
}

fn build_anex86_hdi(ipl_code: &[u8]) -> Vec<u8> {
    let data_bytes = 16usize * 4 * 32 * 512; // 1,048,576 B (16c/4h/32s × 512 B)
    let mut hdi = vec![0u8; 4096 + data_bytes];
    hdi[0..4].copy_from_slice(&0u32.to_le_bytes()); // dummy
    hdi[4..8].copy_from_slice(&0u32.to_le_bytes()); // hddtype
    hdi[8..12].copy_from_slice(&4096u32.to_le_bytes()); // headersize
    hdi[12..16].copy_from_slice(&(data_bytes as u32).to_le_bytes()); // hddsize
    hdi[16..20].copy_from_slice(&512u32.to_le_bytes()); // sectorsize
    hdi[20..24].copy_from_slice(&32u32.to_le_bytes()); // sectors
    hdi[24..28].copy_from_slice(&4u32.to_le_bytes()); // surfaces
    hdi[28..32].copy_from_slice(&16u32.to_le_bytes()); // cylinders
    let copy_len = ipl_code.len().min(512);
    hdi[4096..4096 + copy_len].copy_from_slice(&ipl_code[..copy_len]);
    hdi
}

fn run_frames(
    m: &mut Pc98Machine,
    count: usize,
    input: &InputFrame,
) -> (OwnedFramebuffer, Vec<f32>) {
    let mut fb = OwnedFramebuffer::new_single(640, 480);
    let mut audio = VecAudioSink::with_capacity_frames(4096);
    for _ in 0..count {
        fb.begin_frame();
        let mut ctx = FrameContext {
            input,
            video: &mut fb,
            audio: &mut audio,
            gpu_commands: None,
            drc_fill_ratio: 0.5,
            present_video: true,
        };
        m.run_frame(&mut ctx).expect("run_frame");
    }
    (fb, audio.samples().to_vec())
}

#[test]
fn test_descriptor_and_all_three_profiles_diskless_boot_and_keyboard_echo() {
    assert_eq!(PC98_DESCRIPTOR.id, SystemId::Pc98);
    assert_eq!(PC98_DESCRIPTOR.id as u16, 14);
    assert_eq!(PC98_DESCRIPTOR.display_name, "NEC PC-9801 / PC-9821");
    assert_eq!(PC98_DESCRIPTOR.native_fps_num, 56_420);
    assert_eq!(PC98_DESCRIPTOR.native_fps_den, 1_000);
    assert_eq!(PC98_DESCRIPTOR_31K.native_fps_num, 60_000);
    assert_eq!(PC98_DESCRIPTOR_31K.native_fps_den, 1_000);
    assert_eq!(PC98_DESCRIPTOR.default_rewind_stride, 4);
    assert!(!PC98_DESCRIPTOR.supports_gpu_3d);
    assert!(PC98_DESCRIPTOR.supports_save_state);
    assert_eq!(PC98_DESCRIPTOR.displays.len(), 1);
    assert_eq!(PC98_DESCRIPTOR.displays[0].label, "CRT");
    assert_eq!(PC98_DESCRIPTOR.displays[0].max_width, 640);
    assert_eq!(PC98_DESCRIPTOR.displays[0].max_height, 480);
    assert_eq!(PC98_DESCRIPTOR.input_ports.len(), 4);
    assert_eq!(PC98_DESCRIPTOR.media_slots.len(), 4);
    for slot in PC98_DESCRIPTOR.media_slots {
        assert!(!slot.required, "all PC-98 media slots must be optional");
    }
    assert_eq!(PC98_DESCRIPTOR.firmware_slots.len(), 4);
    for fw in PC98_DESCRIPTOR.firmware_slots {
        assert!(!fw.required && fw.hle_available);
    }

    // Boot all 3 profiles diskless -> renders non-blank JIS Kanji HLE screen & echoes typed key!
    for profile in [
        Pc98Profile::Pc9801Vm,
        Pc98Profile::Pc9801Vx,
        Pc98Profile::Pc9821,
    ] {
        let mut m = Pc98Machine::with_config(Pc98Config::for_profile(profile));
        let neutral = InputFrame::neutral();
        let (fb, samples) = run_frames(&mut m, 2, &neutral);
        let meta = fb.meta(0).unwrap();
        let pixels = fb.presented_pixels(0).unwrap();
        assert_eq!(meta.width, 640);
        assert_eq!(meta.height, 400);
        assert_eq!(meta.format, PixelFormat::Rgba8888);
        assert!(
            pixels
                .chunks_exact(4)
                .any(|p| p[0] > 0 || p[1] > 0 || p[2] > 0),
            "diskless HLE BIOS screen must render visible pixels for {profile:?}"
        );
        assert!(samples.iter().all(|s| s.is_finite() && s.abs() <= 1.0));

        // Type 'A' (PC-98 scan code 0x1D -> row 3, col 5) on keyboard matrix -> echoed to TVRAM row 14 col 2!
        let mut typed = InputFrame::neutral();
        typed.keyboard_matrix[0x1D >> 3] |= 1u8 << (0x1D & 7);
        let _ = run_frames(&mut m, 2, &typed);
        let cell = 14 * 80 + 2;
        assert_eq!(
            m.bus().video.tvram[cell * 2],
            b'a',
            "diskless HLE BIOS must echo typed key into TVRAM for {profile:?}"
        );
    }
}

#[test]
fn test_gdc_kanji_cg_port_and_grcg_egc_16col_plus_inputs() {
    // Clean-room 16-bit IPL program testing:
    //  1) CG port `$A1/$A3/$A5/$A9` reading JIS Kanji '日' (0x467C -> $A1=0x7C, $A3=0x26) left & right halves
    //  2) 16-color analog palette (`$6A=0x01`, `$A8/$AA/$AC/$AE`) + Slave GDC START (`$A2=0x0D`)
    //  3) GRCG TDW (`$7C=0x80`, `$7E=tile`) + TCR compare readback (`$A8000` -> `0xFF`)
    //  4) EGC (`$6A=0x05,0x07`, `$4A0..=$4AE` ROP `0xF0` FG fill + `0xCC` shifted blit)
    //  5) Live Bus Mouse `$7FD9/$7FDD` + OPN Joypad `$188/$18A` reg `$0E`/`$0F`
    #[rustfmt::skip]
    let ipl: Vec<u8> = vec![
        // 1. Read Kanji '日' (JIS 0x467C -> $A1=0x7C, $A3=0x26, row 4, left=$A5=0x24, right=$A5=0x04)
        0xB0, 0x7C, 0xE6, 0xA1,             // MOV AL, 0x7C; OUT 0xA1, AL
        0xB0, 0x26, 0xE6, 0xA3,             // MOV AL, 0x26; OUT 0xA3, AL
        0xB0, 0x24, 0xE6, 0xA5,             // MOV AL, 0x24 (bit5=1 left, row=4); OUT 0xA5, AL
        0xE4, 0xA9,                         // IN AL, 0xA9
        0xA2, 0x00, 0x20,                   // MOV [0x2000], AL
        0xB0, 0x04, 0xE6, 0xA5,             // MOV AL, 0x04 (bit5=0 right, row=4); OUT 0xA5, AL
        0xE4, 0xA9,                         // IN AL, 0xA9
        0xA2, 0x01, 0x20,                   // MOV [0x2001], AL

        // 2. Enable 16-color analog palette & Slave GDC START; program color #5 = (G=0x0F, R=0x0A, B=0x05)
        0xB0, 0x01, 0xE6, 0x6A,             // OUT 0x6A, 0x01 (16-col)
        0xB0, 0x0D, 0xE6, 0xA2,             // OUT 0xA2, 0x0D (Slave GDC START)
        0xB0, 0x05, 0xE6, 0xA8,             // PAL idx = 5
        0xB0, 0x0F, 0xE6, 0xAA,             // G = 0x0F
        0xB0, 0x0A, 0xE6, 0xAC,             // R = 0x0A
        0xB0, 0x05, 0xE6, 0xAE,             // B = 0x05

        // 3. GRCG TDW fill color 5 (planes 0=FF, 1=00, 2=FF, 3=00) at GVRAM[0] + TCR verify!
        0xB0, 0x80, 0xE6, 0x7C,             // GRCG TDW, all 4 planes enabled
        0xB0, 0xFF, 0xE6, 0x7E,             // tile[0] = 0xFF
        0xB0, 0x00, 0xE6, 0x7E,             // tile[1] = 0x00
        0xB0, 0xFF, 0xE6, 0x7E,             // tile[2] = 0xFF
        0xB0, 0x00, 0xE6, 0x7E,             // tile[3] = 0x00
        0xB8, 0x00, 0xA8, 0x8E, 0xC0,       // MOV ES, 0xA800
        0x26, 0xC6, 0x06, 0x00, 0x00, 0x00, // MOV BYTE ES:[0], 0 (TDW writes tiles!)
        0x26, 0xA0, 0x00, 0x00,             // MOV AL, ES:[0] (TCR read -> must be 0xFF!)
        0xA2, 0x02, 0x20,                   // MOV [0x2002], AL
        0xB0, 0x00, 0xE6, 0x7C,             // GRCG OFF

        // 4. EGC 16-bit FG color 12 (0x0C) fill at GVRAM[0x0050] (y=1, x=0..15)
        0xB0, 0x05, 0xE6, 0x6A,             // EGC unlock
        0xB0, 0x07, 0xE6, 0x6A,             // EGC enable
        0xBA, 0xA0, 0x04, 0xB8, 0xF0, 0xFF, 0xEF, // OUT 0x4A0, 0xFFF0 (all 4 planes writable)
        0xBA, 0xA2, 0x04, 0xB8, 0x00, 0x40, 0xEF, // OUT 0x4A2, 0x4000 (pattern = FG color)
        0xBA, 0xA4, 0x04, 0xB8, 0xF0, 0x0C, 0xEF, // OUT 0x4A4, 0x0CF0 (ROP=0xF0 Pat, CPU src, write ROP)
        0xBA, 0xA6, 0x04, 0xB8, 0x0C, 0x00, 0xEF, // OUT 0x4A6, 0x000C (FGC = color 12)
        0xBA, 0xA8, 0x04, 0xB8, 0xFF, 0xFF, 0xEF, // OUT 0x4A8, 0xFFFF (mask all)
        0xBA, 0xAC, 0x04, 0xB8, 0x00, 0x00, 0xEF, // OUT 0x4AC, 0x0000 (shift=0)
        0xBA, 0xAE, 0x04, 0xB8, 0x0F, 0x00, 0xEF, // OUT 0x4AE, 0x000F (16 bits)
        0x26, 0xC7, 0x06, 0x50, 0x00, 0xFF, 0xFF, // MOV WORD ES:[0x0050], 0xFFFF
        0xB0, 0x06, 0xE6, 0x6A,             // EGC disable

        // 5. Latch Bus Mouse delta + buttons & read OPN P1 Joypad
        0xBA, 0xDD, 0x7F, 0xB0, 0x00, 0xEE, // OUT 0x7FDD, 0x00 (HC=0)
        0xB0, 0x80, 0xEE,                   // OUT 0x7FDD, 0x80 (HC=1 latch X low)
        0xBA, 0xD9, 0x7F, 0xEC,             // IN AL, 0x7FD9
        0xA2, 0x03, 0x20,                   // MOV [0x2003], AL
        0xBA, 0x88, 0x01, 0xB0, 0x0F, 0xEE, // OPN addr 0x0F
        0xBA, 0x8A, 0x01, 0xB0, 0x80, 0xEE, // OPN port B = 0x80 (select P1)
        0xBA, 0x88, 0x01, 0xB0, 0x0E, 0xEE, // OPN addr 0x0E
        0xBA, 0x8A, 0x01, 0xEC,             // IN AL, 0x18A (P1 joypad)
        0xA2, 0x04, 0x20,                   // MOV [0x2004], AL

        // Hide text so pixel verification checks pure graphics layer
        0xB4, 0x0D, 0xCD, 0x18,             // INT 18h AH=0Dh (Text OFF)
        0xF4,                               // HLT
    ];

    let fdi = build_anex86_fdi(&ipl);
    let mut m = Pc98Machine::with_config(Pc98Config::for_profile(Pc98Profile::Pc9801Vx));
    m.mount_media(
        media_slots::FDD0,
        Box::new(MemoryBlockStorage::new_writable(fdi)),
    )
    .unwrap();
    m.reset(ResetKind::Hard);

    let mut input = InputFrame::neutral();
    input.pointer_x = 5;
    input.pointer_buttons = 0x01; // Left button pressed
    input.pad_buttons[0] = button_bits::UP | button_bits::A;

    let (fb, _) = run_frames(&mut m, 2, &input);
    let pixels = fb.presented_pixels(0).unwrap();
    let ram = &m.bus().conv_ram;

    // 1. CG Kanji '日' left/right glyph bytes non-zero
    assert_ne!(ram[0x2000], 0, "CG Kanji left half must be non-zero");
    assert_ne!(ram[0x2001], 0, "CG Kanji right half must be non-zero");
    // 2. GRCG TCR match byte == 0xFF
    assert_eq!(ram[0x2002], 0xFF, "GRCG TCR must match all 8 pixels");
    // 3. Pixel (0, 0) = color #5 (R=0xAA, G=0xFF, B=0x55)
    assert_eq!(&pixels[0..4], &[0xAA, 0xFF, 0x55, 0xFF]);
    // 4. Pixel (0, 1) = EGC FG color #12 (default green 0x00, 0xFF, 0x00)
    let y1_off = 640 * 4;
    assert_eq!(&pixels[y1_off..y1_off + 4], &[0x00, 0xFF, 0x00, 0xFF]);
    // 5. Bus Mouse: Left pressed (bit 7 = 0), X low nibble = 5
    assert_eq!(ram[0x2003] & 0x8F, 0x05);
    // 6. OPN P1 Joypad: Up (bit 0 = 0) and A (bit 4 = 0) active-low
    assert_eq!(ram[0x2004] & 0x11, 0x00);
}

#[test]
fn test_pc9821_pegc_640x480_386_pm_paging_x87_fpu_and_stage2_jit() {
    // Clean-room IPL for PC-9821:
    // - Enables A20 (`$F2`), enables PEGC 256-color `640×480` (`$6A=0x05,0x21`, `$E0100=1`, `$E0102=1`, `$9A8=1`, `$A2=0x0D`)
    // - Programs 24-bit palette entry 42 = (R=0x12, G=0xAB, B=0xCD) and entry 99 = (R=0xEE, G=0x44, B=0x22)
    // - Writes pixel (0,0)=42 via banked window `$A8000` (bank 0 = 0)
    // - Builds 32-bit GDT + 4 KiB Page Directory/Tables (identity 0..16 MiB + remap `0x0040_0000 -> 0x0003_0000`)
    // - Enters 32-bit Protected Mode + Paging (`CR0.PE | CR0.PG`)
    // - Writes pixel (1,0)=99 directly to PEGC linear framebuffer `$00F0_0001`!
    // - Verifies remapped page `0x0040_0000 -> 0x0003_0000`!
    // - Runs x87 FPU (`FNINIT; FLD1; FADD ST0,ST0; FADD ST0,ST0; FSQRT; FISTP` -> `sqrt(4.0) = 2`)
    // - Runs a hot 64-iteration 32-bit integer loop so Stage 2 `wasmulator-runtime-jit` compiles & executes!
    let mut m = Pc98Machine::with_config(Pc98Config::for_profile(Pc98Profile::Pc9821));

    // Pre-build 32-bit GDT at 0x0000_1000 & 4 KiB Page Dir/Tables at 0x0000_2000..0x0000_7000
    const fn seg_desc(base: u32, limit: u32, acc: u8, gran: u8) -> u64 {
        (limit as u64 & 0xFFFF)
            | ((base as u64 & 0xFFFF) << 16)
            | (((base as u64 >> 16) & 0xFF) << 32)
            | ((acc as u64) << 40)
            | ((((gran as u64) & 0xF0) | ((limit as u64 >> 16) & 0x0F)) << 48)
            | (((base as u64 >> 24) & 0xFF) << 56)
    }

    // Put a minimal IPL that sets up PEGC + A20 + jumps into 32-bit PM code at 0x0000_8000!
    #[rustfmt::skip]
    let ipl_real: Vec<u8> = vec![
        // Disable text, enable A20, Slave GDC START, PEGC 256-col + 640×480 31.4 kHz
        0xB4, 0x0D, 0xCD, 0x18,                   // INT 18h AH=0Dh (Text OFF)
        0xB0, 0x00, 0xE6, 0xF2,                   // OUT 0xF2, 0 (A20 ON)
        0xB0, 0x0D, 0xE6, 0xA2,                   // Slave GDC START
        0xB0, 0x05, 0xE6, 0x6A,                   // EGC/PEGC unlock
        0xB0, 0x21, 0xE6, 0x6A,                   // PEGC enable
        0xBA, 0xA8, 0x09, 0xB0, 0x01, 0xEE,       // OUT 0x9A8, 1 (31.4 kHz 640×480 60 Hz!)
        // MMIO [E000:0100] = 1 (256-col), [E000:0102] = 1 (linear $F00000), [E000:0004] = 0 (bank0=0)
        0xB8, 0x00, 0xE0, 0x8E, 0xC0,             // MOV ES, 0xE000
        0x26, 0xC6, 0x06, 0x00, 0x01, 0x01,       // MOV BYTE ES:[0x100], 1
        0x26, 0xC6, 0x06, 0x02, 0x01, 0x01,       // MOV BYTE ES:[0x102], 1
        0x26, 0xC6, 0x06, 0x04, 0x00, 0x00,       // MOV BYTE ES:[0x004], 0
        // Program 24-bit GRB palette entry 42 = (R=0x12, G=0xAB, B=0xCD) and entry 99 = (R=0xEE, G=0x44, B=0x22)
        0xB0, 42, 0xE6, 0xA8,
        0xB0, 0xAB, 0xE6, 0xAA,                   // G
        0xB0, 0x12, 0xE6, 0xAC,                   // R
        0xB0, 0xCD, 0xE6, 0xAE,                   // B
        0xB0, 99, 0xE6, 0xA8,
        0xB0, 0x44, 0xE6, 0xAA,                   // G
        0xB0, 0xEE, 0xE6, 0xAC,                   // R
        0xB0, 0x22, 0xE6, 0xAE,                   // B
        // Write banked pixel (0,0) = 42 at A800:0000
        0xB8, 0x00, 0xA8, 0x8E, 0xC0,
        0x26, 0xC6, 0x06, 0x00, 0x00, 42,
        // CLI, LGDT [0x0900], enable CR0.PE, far JMP 0x0008:0x8000 (32-bit PM!)
        0xFA,                                     // CLI
        0x31, 0xC0, 0x8E, 0xD8,                   // XOR AX, AX; MOV DS, AX
        0x0F, 0x01, 0x16, 0x00, 0x09,             // LGDT [0x0900]
        0x0F, 0x20, 0xC0,                         // MOV EAX, CR0
        0x0C, 0x01,                               // OR AL, 1
        0x0F, 0x22, 0xC0,                         // MOV CR0, EAX
        0x66, 0xEA, 0x00, 0x80, 0x00, 0x00, 0x08, 0x00, // JMP FAR 0x0008:0x00008000
    ];

    let fdi = build_anex86_fdi(&ipl_real);
    m.mount_media(
        media_slots::FDD0,
        Box::new(MemoryBlockStorage::new_writable(fdi)),
    )
    .unwrap();
    m.reset(ResetKind::Hard);

    // Populate GDT, GDTR pseudo-descriptor, Page Directory/Tables, and 32-bit PM payload in Conv RAM
    {
        let ram = &mut m.bus_mut().conv_ram;
        // GDTR at 0x0900: limit = 0x17, base = 0x0000_1000
        ram[0x0900..0x0902].copy_from_slice(&0x0017u16.to_le_bytes());
        ram[0x0902..0x0906].copy_from_slice(&0x0000_1000u32.to_le_bytes());
        // GDT[1] = 32-bit flat code (0x08), GDT[2] = 32-bit flat data (0x10)
        ram[0x1008..0x1010].copy_from_slice(&seg_desc(0, 0xF_FFFF, 0x9A, 0xC0).to_le_bytes());
        ram[0x1010..0x1018].copy_from_slice(&seg_desc(0, 0xF_FFFF, 0x92, 0xC0).to_le_bytes());

        // Page Directory at 0x2000:
        //   PDE[0] -> PT0 at 0x3000 (identity maps 0x0000_0000..0x003F_FFFF)
        //   PDE[1] -> PT1 at 0x4000 (remaps 0x0040_0000 -> phys 0x0003_0000!)
        //   PDE[3] -> PT3 at 0x5000 (identity maps 0x00C0_0000..0x00FF_FFFF incl. PEGC linear 0x00F0_0000!)
        ram[0x2000..0x2004].copy_from_slice(&(0x3000u32 | 0x07).to_le_bytes());
        ram[0x2004..0x2008].copy_from_slice(&(0x4000u32 | 0x07).to_le_bytes());
        ram[0x200C..0x2010].copy_from_slice(&(0x5000u32 | 0x07).to_le_bytes());
        for i in 0..1024u32 {
            let p0 = (i * 0x1000) | 0x03;
            let o0 = 0x3000 + (i as usize) * 4;
            ram[o0..o0 + 4].copy_from_slice(&p0.to_le_bytes());

            let p3 = (0x00C0_0000 + i * 0x1000) | 0x03;
            let o3 = 0x5000 + (i as usize) * 4;
            ram[o3..o3 + 4].copy_from_slice(&p3.to_le_bytes());
        }
        // Remap virtual 0x0040_0000 -> physical 0x0003_0000
        ram[0x4000..0x4004].copy_from_slice(&(0x0003_0000u32 | 0x03).to_le_bytes());

        // 32-bit Protected Mode code at 0x8000:
        #[rustfmt::skip]
        let pm32: Vec<u8> = vec![
            0x66, 0xB8, 0x10, 0x00,                   // MOV AX, 0x10
            0x8E, 0xD8, 0x8E, 0xC0, 0x8E, 0xD0,       // MOV DS/ES/SS, AX
            0xBC, 0x00, 0x90, 0x00, 0x00,             // MOV ESP, 0x9000
            // Load CR3 = 0x2000 & enable CR0.PG
            0xB8, 0x00, 0x20, 0x00, 0x00,             // MOV EAX, 0x2000
            0x0F, 0x22, 0xD8,                         // MOV CR3, EAX
            0x0F, 0x20, 0xC0,                         // MOV EAX, CR0
            0x0D, 0x00, 0x00, 0x00, 0x80,             // OR EAX, 0x80000000
            0x0F, 0x22, 0xC0,                         // MOV CR0, EAX
            // Write pixel (1,0) = 99 via PEGC linear framebuffer 0x00F0_0001!
            0xC6, 0x05, 0x01, 0x00, 0xF0, 0x00, 99,   // MOV BYTE [0x00F00001], 99
            // Write magic 0xCAFEBABE via remapped virtual address 0x0040_0000 -> phys 0x0003_0000!
            0xC7, 0x05, 0x00, 0x00, 0x40, 0x00, 0xBE, 0xBA, 0xFE, 0xCA,
            // x87 FPU test: sqrt(1.0 + 1.0 + 2.0) = sqrt(4.0) = 2 -> [0x0003_0004]
            0xDB, 0xE3,                               // FNINIT
            0xD9, 0xE8,                               // FLD1 (1.0)
            0xD8, 0xC0,                               // FADD ST(0), ST(0) (2.0)
            0xD8, 0xC0,                               // FADD ST(0), ST(0) (4.0)
            0xD9, 0xFA,                               // FSQRT (2.0)
            0xDB, 0x1D, 0x04, 0x00, 0x40, 0x00,       // FISTP DWORD [0x00400004]
            // Hot 64-iteration 32-bit loop triggering Stage 2 runtime-jit compilation & execution!
            0x31, 0xC0,                               // XOR EAX, EAX
            0xB9, 0x40, 0x00, 0x00, 0x00,             // MOV ECX, 64
            // loop_start:
            0x01, 0xC8,                               // ADD EAX, ECX
            0x49,                                     // DEC ECX
            0x75, 0xFB,                               // JNZ -5
            0xA3, 0x08, 0x00, 0x40, 0x00,             // MOV [0x00400008], EAX (sum 1..=64 = 2080)
            0xF4,                                     // HLT
        ];
        ram[0x8000..0x8000 + pm32.len()].copy_from_slice(&pm32);
    }

    let (fb, _) = run_frames(&mut m, 2, &InputFrame::neutral());
    let meta = fb.meta(0).unwrap();
    let pixels = fb.presented_pixels(0).unwrap();
    assert_eq!(m.descriptor().native_fps_num, 60_000);
    assert_eq!(meta.width, 640);
    assert_eq!(meta.height, 480);

    // Check banked PEGC pixel (0,0) = palette 42 (R=0x12, G=0xAB, B=0xCD)
    assert_eq!(&pixels[0..4], &[0x12, 0xAB, 0xCD, 0xFF]);
    // Check linear PEGC pixel (1,0) = palette 99 (R=0xEE, G=0x44, B=0x22)
    assert_eq!(&pixels[4..8], &[0xEE, 0x44, 0x22, 0xFF]);

    // Check paged write `0x0040_0000 -> phys 0x0003_0000`, x87 `sqrt(4)=2`, and JIT loop sum `2080`
    let ram = &m.bus().conv_ram;
    assert_eq!(
        u32::from_le_bytes(ram[0x30000..0x30004].try_into().unwrap()),
        0xCAFE_BABE
    );
    assert_eq!(
        u32::from_le_bytes(ram[0x30004..0x30008].try_into().unwrap()),
        2
    );
    assert_eq!(
        u32::from_le_bytes(ram[0x30008..0x3000C].try_into().unwrap()),
        2080
    );

    // Confirm Stage 2 runtime-jit compiled and executed the hot 32-bit loop!
    let jit_stats = m.cpu().executor().jit_stats();
    assert!(
        jit_stats.blocks_compiled >= 1 && jit_stats.blocks_executed >= 40,
        "Stage 2 runtime-jit must compile & execute hot 386 loop, got {jit_stats:?}"
    );
}

#[test]
fn test_pc9821_pegc_mmio_16bit_32bit_writes_not_swallowed_by_egc() {
    // Regression test: when EGC (`$6A=0x05`, `$6A=0x07`) AND PEGC (`$6A=0x21`) are enabled while
    // `pegc_256_mode` is still `false`, `is_egc_active()` is `true`. 16-bit and 32-bit accesses to
    // PEGC MMIO (`$E0000..$E0200`: `$E0004`, `$E0006`, `$E0100`, `$E0102`) must NOT be swallowed
    // by EGC Plane 3 GVRAM!
    let mut m = Pc98Machine::with_config(Pc98Config::for_profile(Pc98Profile::Pc9821));
    {
        let bus = m.bus_mut();
        bus.io_write8(0x6A, 0x05); // EGC unlock
        bus.io_write8(0x6A, 0x01); // Analog 16-color
        bus.io_write8(0x6A, 0x07); // EGC enable
        bus.io_write8(0x6A, 0x21); // PEGC enable (`pegc_256_mode` still false)

        assert!(bus.video.pegc_enable);
        assert!(!bus.video.is_pegc_256_active());
        assert!(bus.video.is_egc_active());

        // 16-bit bank/linear register writes & readbacks BEFORE `$E0100=1` (while EGC is active)
        bus.write16(0xE0004, 2);
        bus.write16(0xE0006, 3);
        bus.write16(0xE0102, 1);
        assert_eq!(bus.read16(0xE0004), 2);
        assert_eq!(bus.read16(0xE0006), 3);
        assert_eq!(bus.read16(0xE0102), 1);
        assert_eq!(bus.read32(0xE0004), 0x0003_0002);

        // Unaligned 16-bit access straddling `$E01FF..=$E0200` must still fall through cleanly
        bus.write16(0xE01FF, 0x1234);
        assert_eq!(bus.read16(0xE01FF) & 0x00FF, 0);

        // Reset PEGC MMIO registers and run the exact activation sequence (`$E0100=1`, `$E0102=1`, `$E0004=2`, `$E0006=3`)
        bus.write16(0xE0004, 0);
        bus.write16(0xE0006, 0);
        bus.write16(0xE0102, 0);
        assert!(bus.video.is_egc_active());

        bus.write16(0xE0100, 1);
        bus.write16(0xE0102, 1);
        bus.write16(0xE0004, 2);
        bus.write16(0xE0006, 3);

        assert!(bus.video.is_pegc_256_active());
        assert!(!bus.video.is_egc_active());
        assert!(bus.video.pegc_linear_enable);
        assert_eq!(bus.video.pegc_bank, [2, 3]);
        assert_eq!(bus.read16(0xE0100), 1);
        assert_eq!(bus.read16(0xE0102), 1);
        assert_eq!(bus.read16(0xE0004), 2);
        assert_eq!(bus.read16(0xE0006), 3);
        assert_eq!(bus.read32(0xE0100), 0x0001_0001);

        // Verify banked `$A8000` (bank 2 -> linear `$F10000`) & `$B0000` (bank 3 -> linear `$F18000`) + linear `$F00000`
        bus.write8(0x000A_8000, 0xA5);
        bus.write8(0x000B_0000, 0x5A);
        bus.write8(0x00F0_0000, 0x77);
        bus.write8(0x00F1_0001, 0xC3);
        bus.write8(0x00F1_8001, 0x3C);

        assert_eq!(bus.read8(0x00F0_0000), 0x77);
        assert_eq!(bus.read8(0x00F1_0000), 0xA5);
        assert_eq!(bus.read8(0x00F1_8000), 0x5A);
        assert_eq!(bus.read8(0x000A_8001), 0xC3);
        assert_eq!(bus.read8(0x000B_0001), 0x3C);

        // 32-bit deactivate -> reactivate round-trip while EGC remains enabled
        bus.write32(0xE0100, 0x0000_0000);
        assert!(!bus.video.is_pegc_256_active());
        assert!(bus.video.is_egc_active());
        bus.write32(0xE0100, 0x0001_0001);
        assert!(bus.video.is_pegc_256_active());
        assert!(bus.video.pegc_linear_enable);
    }

    // End-to-end CPU IPL execution using 16-bit `MOV WORD ES:[imm], imm16` after EGC+PEGC enable
    #[rustfmt::skip]
    let ipl: Vec<u8> = vec![
        0xB0, 0x05, 0xE6, 0x6A,                         // OUT 0x6A, 0x05 (EGC unlock)
        0xB0, 0x01, 0xE6, 0x6A,                         // OUT 0x6A, 0x01 (Analog 16)
        0xB0, 0x07, 0xE6, 0x6A,                         // OUT 0x6A, 0x07 (EGC enable)
        0xB0, 0x21, 0xE6, 0x6A,                         // OUT 0x6A, 0x21 (PEGC enable)
        0xB8, 0x00, 0xE0, 0x8E, 0xC0,                   // MOV AX, 0xE000; MOV ES, AX
        0x26, 0xC7, 0x06, 0x00, 0x01, 0x01, 0x00,       // MOV WORD ES:[0x0100], 1
        0x26, 0xC7, 0x06, 0x02, 0x01, 0x01, 0x00,       // MOV WORD ES:[0x0102], 1
        0x26, 0xC7, 0x06, 0x04, 0x00, 0x02, 0x00,       // MOV WORD ES:[0x0004], 2
        0x26, 0xC7, 0x06, 0x06, 0x00, 0x03, 0x00,       // MOV WORD ES:[0x0006], 3
        0xB8, 0x00, 0xA8, 0x8E, 0xC0,                   // MOV AX, 0xA800; MOV ES, AX
        0x26, 0xC6, 0x06, 0x00, 0x00, 0xAB,             // MOV BYTE ES:[0x0000], 0xAB
        0xB8, 0x00, 0xB0, 0x8E, 0xC0,                   // MOV AX, 0xB000; MOV ES, AX
        0x26, 0xC6, 0x06, 0x00, 0x00, 0xCD,             // MOV BYTE ES:[0x0000], 0xCD
        0xF4,                                           // HLT
    ];
    let fdi = build_anex86_fdi(&ipl);
    let mut m_ipl = Pc98Machine::with_config(Pc98Config::for_profile(Pc98Profile::Pc9821));
    m_ipl
        .mount_media(
            media_slots::FDD0,
            Box::new(MemoryBlockStorage::new_writable(fdi)),
        )
        .unwrap();
    m_ipl.reset(ResetKind::Hard);
    let _ = run_frames(&mut m_ipl, 2, &InputFrame::neutral());

    assert!(m_ipl.bus().video.is_pegc_256_active());
    assert!(m_ipl.bus().video.pegc_linear_enable);
    assert_eq!(m_ipl.bus().video.pegc_bank, [2, 3]);
    assert_eq!(m_ipl.bus_mut().read8(0x00F1_0000), 0xAB);
    assert_eq!(m_ipl.bus_mut().read8(0x00F1_8000), 0xCD);
}

#[test]
fn test_audio_26k_86_cs4231_and_beeper_finite_no_clip() {
    for (profile, sb, expect_86, expect_cs) in [
        (Pc98Profile::Pc9801Vm, Pc98SoundBoard::Auto, false, false),
        (Pc98Profile::Pc9801Vx, Pc98SoundBoard::Auto, true, false),
        (Pc98Profile::Pc9821, Pc98SoundBoard::Auto, true, true),
    ] {
        let mut m = Pc98Machine::with_config(Pc98Config {
            profile,
            sound_board: sb,
            scanlines_24k: false,
        });
        let bus = m.bus_mut();
        // Probe Sound ID `$A460` & CS4231 ID `$F40`
        let id86 = bus.audio.read_port(0xA460);
        let idcs = bus.audio.read_port(0xF40);
        assert_eq!(id86 != 0xFF, expect_86);
        assert_eq!(idcs != 0xFF, expect_cs);

        // Configure OPN/OPNA SSG audible tone on Ch A
        bus.audio.write_port(0x188, 0x00);
        bus.audio.write_port(0x18A, 0x80);
        bus.audio.write_port(0x188, 0x01);
        bus.audio.write_port(0x18A, 0x00);
        bus.audio.write_port(0x188, 0x07);
        bus.audio.write_port(0x18A, 0x3E);
        bus.audio.write_port(0x188, 0x08);
        bus.audio.write_port(0x18A, 0x0F);

        // Exercise PC-9801-86 16-bit Stereo PCM FIFO if present
        if expect_86 {
            bus.audio.write_port(0xA468, 0x80); // Enable FIFO 44.1 kHz
            for i in 0..256i16 {
                let s = ((i - 128) * 120).to_be_bytes();
                bus.audio.write_port(0xA46C, s[0]);
                bus.audio.write_port(0xA46C, s[1]);
                bus.audio.write_port(0xA46C, s[0]);
                bus.audio.write_port(0xA46C, s[1]);
            }
        }
        // Exercise CS4231 WSS 16-bit PCM codec if present
        if expect_cs {
            bus.audio.write_port(0xF44, 0x08);
            bus.audio.write_port(0xF45, 0x5A); // 16-bit stereo 44.1 kHz
            bus.audio.write_port(0xF44, 0x09);
            bus.audio.write_port(0xF45, 0x01); // PEN = 1
            for i in 0..128i16 {
                let s = ((i - 64) * 100).to_le_bytes();
                bus.audio.write_port(0xF47, s[0]);
                bus.audio.write_port(0xF47, s[1]);
                bus.audio.write_port(0xF47, s[0]);
                bus.audio.write_port(0xF47, s[1]);
            }
        }
        // Turn PIT Ch1 beeper ON via PPI `$37 = 0x06`
        bus.chipset.write_ppi_ctrl(0x06);

        let (_, samples) = run_frames(&mut m, 3, &InputFrame::neutral());
        assert!(!samples.is_empty(), "audio samples must be generated");
        assert!(
            samples.iter().all(|s| s.is_finite() && s.abs() <= 1.0),
            "audio must have 0 NaN/Inf and peak <= 1.0 for {profile:?}"
        );
        assert!(
            samples.iter().any(|s| s.abs() > 0.02),
            "audio must be audible for {profile:?}"
        );
    }
}

#[test]
fn test_fdd_fdi_d88_cow_hdi_boot_overlay_rtc_and_extmem() {
    // 1. Multi-disk `.d88` selection & disk names JSON
    let d1 = D88Disk::new_blank(D88MediaType::TwoHd, "System Disk A");
    let d2 = D88Disk::new_blank(D88MediaType::TwoHd, "Data Disk B");
    let d88_bytes = D88Image::from_disks(vec![d1, d2]).unwrap().to_bytes();

    let mut m = Pc98Machine::new();
    m.mount_media(
        media_slots::FDD0,
        Box::new(MemoryBlockStorage::new_writable(d88_bytes)),
    )
    .unwrap();
    assert_eq!(m.disk_count(media_slots::FDD0), 2);
    assert_eq!(m.current_disk(media_slots::FDD0), 0);
    assert!(m.disk_names_json(media_slots::FDD0).contains("Data Disk B"));
    m.select_disk(media_slots::FDD0, 1).unwrap();
    assert_eq!(m.current_disk(media_slots::FDD0), 1);

    // 2. Standalone `.hdi` CoW HDD IPL boot + `INT 1Bh` AH=84h sense + AH=05h/06h CoW write/readback + `INT 1Ch` RTC!
    #[rustfmt::skip]
    let hdd_ipl: Vec<u8> = vec![
        // Sense HDD geometry: INT 1Bh AH=0x84, AL=0x80
        0xB8, 0x80, 0x84, 0xCD, 0x1B,             // MOV AX, 0x8480; INT 1Bh
        0x89, 0x1E, 0x00, 0x30,                   // MOV [0x3000], BX (512)
        0x89, 0x0E, 0x02, 0x30,                   // MOV [0x3002], CX (16)
        0x89, 0x16, 0x04, 0x30,                   // MOV [0x3004], DX (0x0420 = 4h/32s)
        // Prepare 512-byte pattern at 0000:3100 (`0x5A, 0xA5, 0x42, 0x98`)
        0xC7, 0x06, 0x00, 0x31, 0x5A, 0xA5,
        0xC7, 0x06, 0x02, 0x31, 0x42, 0x98,
        // Write sector LBA 32 (CX=0, DH=1, DL=0) to HDD0 (`AL=0x80, AH=0x05`)
        0xB8, 0x80, 0x05,                         // MOV AX, 0x0580
        0xBB, 0x00, 0x02,                         // MOV BX, 512
        0xB9, 0x00, 0x00,                         // MOV CX, 0
        0xBA, 0x00, 0x01,                         // MOV DX, 0x0100 (DH=1, DL=0)
        0xBD, 0x00, 0x31,                         // MOV BP, 0x3100
        0xCD, 0x1B,                               // INT 1Bh (Write HDD -> dirty CoW!)
        // Read sector LBA 32 back into 0000:3400
        0xB8, 0x80, 0x06,                         // MOV AX, 0x0680
        0xBD, 0x00, 0x34,                         // MOV BP, 0x3400
        0xCD, 0x1B,                               // INT 1Bh (Read HDD)
        // Read 6-byte BCD RTC into 0000:3600 via INT 1Ch AH=00
        0xB4, 0x00, 0xBB, 0x00, 0x36, 0xCD, 0x1C,
        0xF4,                                     // HLT
    ];
    let hdi_bytes = build_anex86_hdi(&hdd_ipl);
    m.eject_media(media_slots::FDD0).unwrap();
    m.mount_media(
        media_slots::HDD0,
        Box::new(MemoryBlockStorage::new_read_only(hdi_bytes.clone())),
    )
    .unwrap();
    m.reset(ResetKind::Hard);
    let _ = run_frames(&mut m, 2, &InputFrame::neutral());

    let ram = &m.bus().conv_ram;
    assert_eq!(ram[0x0584], 0x80, "HDD boot DA/UA must be 0x80");
    assert_eq!(u16::from_le_bytes([ram[0x3000], ram[0x3001]]), 512);
    assert_eq!(u16::from_le_bytes([ram[0x3002], ram[0x3003]]), 16);
    assert_eq!(u16::from_le_bytes([ram[0x3004], ram[0x3005]]), 0x0420);
    assert_eq!(&ram[0x3400..0x3404], &[0x5A, 0xA5, 0x42, 0x98]);
    // RTC year 95 -> BCD 0x95
    assert_eq!(ram[0x3600], 0x95);
    assert!(m.media_slot_dirty(media_slots::HDD0));

    // Export sparse `WCOV` overlay -> mount fresh immutable HDI -> import overlay -> sector persists!
    let overlay = m.export_cow_overlay(media_slots::HDD0);
    assert_eq!(&overlay[0..4], b"WCOV");

    let mut m2 = Pc98Machine::new();
    m2.mount_media(
        media_slots::HDD0,
        Box::new(MemoryBlockStorage::new_read_only(hdi_bytes)),
    )
    .unwrap();
    m2.import_cow_overlay(media_slots::HDD0, &overlay).unwrap();
    let mut readback = [0u8; 4];
    m2.bus_mut()
        .storage
        .hdd_read_lba(32, &mut readback)
        .unwrap();
    assert_eq!(readback, [0x5A, 0xA5, 0x42, 0x98]);

    // Empty overlay import resets CoW cleanly
    m2.import_cow_overlay(media_slots::HDD0, &[]).unwrap();
    m2.bus_mut()
        .storage
        .hdd_read_lba(32, &mut readback)
        .unwrap();
    assert_eq!(readback, [0, 0, 0, 0]);

    // 3. Writable `.fdi` INT 1Bh AH=05h write + export_media(0) 4096-byte header preservation + INT 1Fh AH=90h!
    #[rustfmt::skip]
    let fdi_rw_ipl: Vec<u8> = vec![
        // Write 1024-byte sector C=0/H=0/R=2 (`N=3`, `DA/UA=0x90`) from 0000:4000 (`0xDE, 0xAD, 0xBE, 0xEF`)
        0xC7, 0x06, 0x00, 0x40, 0xDE, 0xAD,
        0xC7, 0x06, 0x02, 0x40, 0xBE, 0xEF,
        0xB8, 0x90, 0x05,                         // MOV AX, 0x0590 (Write FDD0)
        0xBB, 0x00, 0x04,                         // MOV BX, 1024
        0xB9, 0x00, 0x03,                         // MOV CX, 0x0300 (CH=N=3, CL=C=0)
        0xBA, 0x02, 0x00,                         // MOV DX, 0x0002 (DH=H=0, DL=R=2)
        0xBD, 0x00, 0x40,                         // MOV BP, 0x4000
        0xCD, 0x1B,                               // INT 1Bh
        // Read sector C=0/H=0/R=2 back into 0000:4800
        0xB8, 0x90, 0x56,                         // MOV AX, 0x5690 (MFM+Seek Read)
        0xBD, 0x00, 0x48,                         // MOV BP, 0x4800
        0xCD, 0x1B,                               // INT 1Bh
        // INT 1Fh AH=90h extended memory copy (4 bytes: 0x0000_4000 -> 0x0010_0000) via GDT at 0000:5000
        0xB4, 0x90,                               // MOV AH, 0x90
        0xB9, 0x04, 0x00,                         // MOV CX, 4
        0xBE, 0x00, 0x50,                         // MOV SI, 0x5000
        0xCD, 0x1F,                               // INT 1Fh
        0xF4,                                     // HLT
    ];
    let fdi_rw = build_anex86_fdi(&fdi_rw_ipl);
    let mut m3 = Pc98Machine::new();
    m3.mount_media(
        media_slots::FDD0,
        Box::new(MemoryBlockStorage::new_writable(fdi_rw.clone())),
    )
    .unwrap();
    m3.reset(ResetKind::Hard);
    // Populate INT 1Fh 48-byte GDT at 0x5000: src desc (+0x10) base=0x0000_4000, dst desc (+0x18) base=0x0010_0000
    {
        let ram = &mut m3.bus_mut().conv_ram;
        ram[0x5012] = 0x00;
        ram[0x5013] = 0x40;
        ram[0x5014] = 0x00;
        ram[0x501A] = 0x00;
        ram[0x501B] = 0x00;
        ram[0x501C] = 0x10;
    }
    let _ = run_frames(&mut m3, 2, &InputFrame::neutral());
    assert_eq!(
        &m3.bus().conv_ram[0x4800..0x4804],
        &[0xDE, 0xAD, 0xBE, 0xEF],
        "INT 1Bh FDD write/readback must match"
    );
    assert_eq!(
        &m3.bus().ext_ram[0..4],
        &[0xDE, 0xAD, 0xBE, 0xEF],
        "INT 1Fh AH=90h must copy into extended RAM"
    );
    assert!(m3.media_slot_dirty(media_slots::FDD0));
    let exported_fdi = m3.export_media_bytes(media_slots::FDD0);
    assert_eq!(exported_fdi.len(), fdi_rw.len());
    assert_eq!(&exported_fdi[0..32], &fdi_rw[0..32]);
    // Sector R=2 sits at byte offset 4096 + 1024 in the .fdi image
    assert_eq!(
        &exported_fdi[4096 + 1024..4096 + 1028],
        &[0xDE, 0xAD, 0xBE, 0xEF]
    );
}

#[test]
fn test_savestate_rewind_cheats_debug_byo_firmware_and_wasm_wrapper() {
    // 1. SaveState split-run determinism & stride-4 Dirty-Page Rewind
    let mut m_full = Pc98Machine::new();
    let mut m_split = Pc98Machine::new();

    let mut inp1 = InputFrame::neutral();
    inp1.keyboard_matrix[0x1D >> 3] |= 1 << (0x1D & 7); // 'A'
    let mut inp2 = InputFrame::neutral();
    inp2.keyboard_matrix[0x2D >> 3] |= 1 << (0x2D & 7); // 'B'

    let _ = run_frames(&mut m_full, 4, &inp1);
    let _ = run_frames(&mut m_split, 4, &inp1);

    let saved = save_machine_state(&m_split, PC98_SCHEMA_VERSION, true).expect("encode WMLT");
    let _ = run_frames(&mut m_full, 4, &inp2);

    let mut m_resumed = Pc98Machine::new();
    load_machine_state(
        &mut m_resumed,
        &saved,
        PC98_SCHEMA_VERSION,
        SchemaPolicy::StrictExact,
        true,
    )
    .unwrap();

    let (fb_full, aud_full) = run_frames(&mut m_full, 4, &inp2);
    let (fb_res, aud_res) = run_frames(&mut m_resumed, 4, &inp2);
    assert_eq!(
        xxhash64(fb_full.presented_pixels(0).unwrap(), 0),
        xxhash64(fb_res.presented_pixels(0).unwrap(), 0),
        "SaveState split-run pixels must be bit-exact"
    );
    assert_eq!(
        aud_full, aud_res,
        "SaveState split-run audio must be bit-exact"
    );

    // 2. Stride-4 Dirty-Page Rewind round-trip verifies framebuffer refreshes immediately!
    let mut rw_machine = Pc98Machine::new();
    let mut rewind = RewindBuffer::new(RewindConfig {
        enabled: true,
        max_bytes: 32 * 1024 * 1024,
        stride: 4,
        schema_version: PC98_SCHEMA_VERSION,
    });
    let mut fb = OwnedFramebuffer::new_single(640, 480);
    let mut audio = VecAudioSink::with_capacity_frames(4096);
    let mut hash_at_frame_2 = 0u64;
    for f in 0..8usize {
        let inp = if f == 1 {
            inp1
        } else if f == 5 {
            inp2
        } else {
            InputFrame::neutral()
        };
        fb.begin_frame();
        let mut ctx = FrameContext {
            input: &inp,
            video: &mut fb,
            audio: &mut audio,
            gpu_commands: None,
            drc_fill_ratio: 0.5,
            present_video: true,
        };
        let stats = rw_machine.run_frame(&mut ctx).unwrap();
        rewind
            .record_machine_frame(&mut rw_machine, stats.frame_number, inp)
            .unwrap();
        if f == 2 {
            hash_at_frame_2 = xxhash64(&rw_machine.bus().video.framebuffer[..640 * 400 * 4], 0);
        }
    }
    let landed = rewind.rewind_frames(5, &mut rw_machine, &mut fb).unwrap();
    assert_eq!(landed, 3);
    let rewound_hash = xxhash64(&rw_machine.bus().video.framebuffer[..640 * 400 * 4], 0);
    assert_eq!(
        rewound_hash, hash_at_frame_2,
        "load_state() must immediately refresh framebuffer on stride-4 rewind"
    );

    // 3. Raw RAM Cheats & DebugInspector
    let mut cheat_eng = CheatEngine::new();
    cheat_eng
        .parse_and_add(SystemId::Pc98, "HpMax", "0:002500:16:03E7")
        .unwrap();
    rw_machine.sync_cheats(cheat_eng.table());
    assert_eq!(
        u16::from_le_bytes([
            rw_machine.bus().conv_ram[0x2500],
            rw_machine.bus().conv_ram[0x2501]
        ]),
        0x03E7
    );
    assert_eq!(rw_machine.cpu_count(), 1);
    assert!(!rw_machine.read_registers(0).is_empty());
    assert!(!rw_machine
        .disassemble(0, rw_machine.cpu().state().eip, 4)
        .is_empty());
    let vsnap = rw_machine.inspect_video_state();
    assert_eq!(vsnap.layers.len(), 3);

    // 4. BYO Firmware size validation & clean HLE fallback
    assert!(rw_machine
        .mount_firmware(firmware_ids::BIOS, vec![0; 1024])
        .is_err());
    assert!(rw_machine
        .mount_firmware(firmware_ids::FONT, vec![0; 1024])
        .is_err());
    assert!(rw_machine
        .mount_firmware(firmware_ids::SOUND, vec![0; 1024])
        .is_err());
    assert!(rw_machine
        .mount_firmware(firmware_ids::ITF, vec![0; 1024])
        .is_err());

    rw_machine
        .mount_firmware(firmware_ids::BIOS, vec![0x90; firmware_sizes::BIOS_BYTES])
        .unwrap();
    rw_machine
        .mount_firmware(
            firmware_ids::FONT,
            vec![0xAA; firmware_sizes::FONT_BYTES_ALT],
        )
        .unwrap();
    rw_machine
        .mount_firmware(firmware_ids::SOUND, vec![0x55; firmware_sizes::SOUND_BYTES])
        .unwrap();
    rw_machine
        .mount_firmware(firmware_ids::ITF, vec![0xCC; firmware_sizes::ITF_BYTES])
        .unwrap();
    rw_machine.clear_firmware(firmware_ids::BIOS).unwrap();
    rw_machine.clear_firmware(firmware_ids::FONT).unwrap();
    rw_machine.clear_firmware(firmware_ids::SOUND).unwrap();
    rw_machine.clear_firmware(firmware_ids::ITF).unwrap();
    assert!(rw_machine.bus().byo_bios.is_none());
    assert!(rw_machine.bus().video.byo_font.is_none());

    // 5. WasmulatorPc98 control-plane contract smoke check
    let mut wasm_core = WasmulatorPc98::new();
    assert!(wasm_core
        .descriptor_json()
        .contains("NEC PC-9801 / PC-9821"));
    assert!(wasm_core
        .pc98_cow_stats_json()
        .contains("\"dirtyBlocks\":0"));
    assert!(wasm_core.pc98_jit_stats_json().contains("\"enabled\":true"));
    wasm_core.set_pc98_profile("pc9801vm", "26k", true);
    assert!(wasm_core
        .pc98_jit_stats_json()
        .contains("\"enabled\":false"));
    wasm_core.set_pc98_profile("pc9821", "86-cs4231", false);
    assert!(wasm_core.pc98_jit_stats_json().contains("\"enabled\":true"));
    assert!(wasm_core.run_frame(0.5, true).is_ok());
    assert_eq!(wasm_core.frame_number(), 1);

    // 6. Toggling ONLY `scanlines_24k` preserves native rewind history AND refreshes framebuffer immediately!
    wasm_core.set_rewind_config(true, 16, 1);
    for _ in 0..4 {
        assert!(wasm_core.run_frame(0.5, true).is_ok());
    }
    let rewind_before = wasm_core.rewind_memory_bytes();
    assert!(rewind_before > 0, "rewind buffer should hold frames");
    let before_fb = wasm_core.bridge().machine().bus().video.framebuffer.clone();
    wasm_core.set_pc98_profile("pc9821", "86-cs4231", true);
    assert_eq!(
        wasm_core.rewind_memory_bytes(),
        rewind_before,
        "scanlines_24k-only toggle must NOT wipe rewind buffer"
    );
    assert_ne!(
        wasm_core.bridge().machine().bus().video.framebuffer,
        before_fb,
        "scanlines_24k-only toggle must immediately re-render paused framebuffer"
    );
    // Changing hardware sound_board DOES clear rewind buffer
    wasm_core.set_pc98_profile("pc9821", "86", true);
    assert_eq!(wasm_core.rewind_memory_bytes(), 0);
}

#[test]
fn test_phase13_qa_fixes_bda_lba_ivt_chaining_seek_kanji_gr_vl_200line_and_if0_kbd() {
    // 1. Verify BDA (`0000:0501 = 0x04`, `0000:053C = 0x80`), PPI `$33` bit 3 = 1 (24.8 kHz CRT),
    //    and `.d98` extension in `PC98_DESCRIPTOR`.
    assert!(PC98_DESCRIPTOR.media_slots[0].extensions.contains(&".d98"));

    let mut hdi = build_anex86_hdi(&[
        // Hook INT 1Bh -> custom handler at 1FC0:0080 that chains via `PUSHF; CALL FAR [0x2000]`
        // and also reads LBA 1 via 21-bit LBA DA/UA = 0x00!
        0xFA, // CLI
        0x31, 0xC0, 0x8E, 0xD8, // XOR AX, AX; MOV DS, AX
        // Save original INT 1Bh vector (0000:006C..006F) -> [0x2000..0x2003]
        0xA1, 0x6C, 0x00, 0xA3, 0x00, 0x20, // MOV AX,[006C]; MOV [2000],AX
        0xA1, 0x6E, 0x00, 0xA3, 0x02, 0x20, // MOV AX,[006E]; MOV [2002],AX
        // Install custom INT 1Bh hook at 1FC0:0080
        0xC7, 0x06, 0x6C, 0x00, 0x80, 0x00, // MOV WORD [006C], 0x0080
        0xC7, 0x06, 0x6E, 0x00, 0xC0, 0x1F, // MOV WORD [006E], 0x1FC0
        // Read PPI Port B ($33) -> [0x2010]
        0xE4, 0x33, 0xA2, 0x10, 0x20,
        // Read LBA 1 via 21-bit LBA DA/UA = 0x00 through hooked INT 1Bh -> 0000:3000
        0xB8, 0x00, 0x06, // MOV AX, 0x0600 (AH=06 Read, AL=00 LBA HDD0!)
        0xBB, 0x00, 0x02, // MOV BX, 512
        0xB9, 0x01, 0x00, // MOV CX, 1 (LBA low 16 = 1)
        0xBA, 0x00, 0x00, // MOV DX, 0 (LBA hi 5 = 0)
        0x31, 0xED, 0x8E, 0xC5, // XOR BP, BP; MOV ES, BP
        0xBD, 0x00, 0x30, // MOV BP, 0x3000
        0xF9, // STC (verify HLE clears stacked CF on success!)
        0xCD, 0x1B, // INT 1Bh (hits custom hook -> chains via PUSHF; CALL FAR!)
        0x72, 0x05, // JC fail (should NOT jump!)
        0xC6, 0x06, 0x11, 0x20, 0xAA, // MOV BYTE [0x2011], 0xAA (success!)
        // Now test INT 18h AH=00h called with IF=0 (must wake cleanly on keypress, restore IF=0!)
        0xFA, // CLI (IF=0!)
        0xB4, 0x00, 0xCD, 0x18, // INT 18h AH=00h
        0xA3, 0x12, 0x20, // MOV [0x2012], AX (scancode + ascii)
        0x9C, 0x58, 0xA3, 0x14, 0x20, // PUSHF; POP AX; MOV [0x2014], AX (IF must be 0!)
        0xF4, // HLT
    ]);
    // Pad IPL code up to 0x80 and put custom INT 1Bh chaining hook at 1FC0:0080:
    //   INC BYTE PTR DS:[0x2016]
    //   PUSHF
    //   CALL FAR [0x2000]  ; chains to 0xF800:0058 HLE ROM trap stub, returns with updated CF in FLAGS!
    //   RETF 2             ; returns to INT 1Bh caller preserving updated FLAGS (authentic DOS hook idiom)
    let hook: [u8; 12] = [
        0xFE, 0x06, 0x16, 0x20, // INC BYTE PTR [0x2016]
        0x9C, // PUSHF
        0xFF, 0x1E, 0x00, 0x20, // CALL FAR [0x2000]
        0xCA, 0x02, 0x00, // RETF 2
    ];
    hdi[4096 + 0x80..4096 + 0x80 + hook.len()].copy_from_slice(&hook);
    // Write signature into LBA 1 (`offset 4096 + 512`)
    hdi[4096 + 512..4096 + 516].copy_from_slice(b"LBA1");

    let mut m = Pc98Machine::with_config(Pc98Config::for_profile(Pc98Profile::Pc9801Vx));
    m.mount_media(
        media_slots::HDD0,
        Box::new(MemoryBlockStorage::new_read_only(hdi)),
    )
    .unwrap();
    m.reset(ResetKind::Hard);

    // Check BDA immediately after HLE boot init
    assert_eq!(
        m.bus().conv_ram[0x0501],
        0x24,
        "0000:0501 must be 640K VM/VX normal CRT"
    );
    assert_eq!(
        m.bus().conv_ram[0x053C],
        0x80,
        "0000:053C must be 24.8kHz CRT"
    );

    // Frame 1: runs up to INT 18h AH=00h (IF=0) and halts waiting for key
    let _ = run_frames(&mut m, 1, &InputFrame::neutral());
    assert_eq!(
        m.bus().conv_ram[0x2010] & 0x08,
        0x08,
        "PPI $33 bit 3 must be 1"
    );
    assert_eq!(
        m.bus().conv_ram[0x2011],
        0xAA,
        "chained INT 1Bh must clear CF"
    );
    assert_eq!(
        m.bus().conv_ram[0x2016],
        1,
        "custom INT 1Bh hook must have run once"
    );
    assert_eq!(
        &m.bus().conv_ram[0x3000..0x3004],
        b"LBA1",
        "21-bit LBA 0x00 read must succeed"
    );

    // Frame 2: press 'a' (scancode 0x1D) -> must wake INT 18h AH=00h despite caller IF=0!
    let mut kbd = InputFrame::neutral();
    kbd.keyboard_matrix[0x1D >> 3] |= 1u8 << (0x1D & 7);
    let _ = run_frames(&mut m, 2, &kbd);
    assert_eq!(m.bus().conv_ram[0x2012], b'a');
    assert_eq!(m.bus().conv_ram[0x2013], 0x1D);
    assert_eq!(
        u16::from_le_bytes([m.bus().conv_ram[0x2014], m.bus().conv_ram[0x2015]]) & 0x0200,
        0,
        "IRET from INT 18h AH=00h must restore caller's original IF=0"
    );

    // 2. Verify P0-4 long seek (>33 tracks on 2HD, >16 tracks on 2DD) + P1-2 FM Track 0 IPL probe + 2DD DA/UA=0x70
    use wasmulator_fdc_disk::{
        D88Disk, D88Image, D88MediaType, D88Sector, D88_DENSITY_FM, D88_DENSITY_MFM,
    };
    let mut d2dd = D88Disk::new_unformatted(D88MediaType::TwoDd, "2DD-FM-TEST");
    // Track 0 Head 0: FM 128-byte IBM-3740 IPL sector!
    let mut ipl_fm = vec![0x90u8; 128];
    ipl_fm[0] = 0xF4; // HLT
    d2dd.track_mut(0).unwrap().sectors.push(D88Sector {
        c: 0,
        h: 0,
        r: 1,
        n: 0,
        density: D88_DENSITY_FM,
        deleted: false,
        status: 0,
        reserved: [0; 5],
        data: ipl_fm,
    });
    // Track 40 Head 0 (40 * 6ms = 240ms > old 100ms timeout!): MFM 512-byte sector
    let mut sec40 = vec![0u8; 512];
    sec40[0..4].copy_from_slice(b"TR40");
    d2dd.track_mut(40 * 2).unwrap().sectors.push(D88Sector {
        c: 40,
        h: 0,
        r: 1,
        n: 2,
        density: D88_DENSITY_MFM,
        deleted: false,
        status: 0,
        reserved: [0; 5],
        data: sec40,
    });
    let d88_2dd = D88Image::from_disks(vec![d2dd]).unwrap().to_bytes();
    let mut m_2dd = Pc98Machine::with_config(Pc98Config::for_profile(Pc98Profile::Pc9801Vm));
    m_2dd
        .mount_media(
            media_slots::FDD0,
            Box::new(MemoryBlockStorage::new_writable(d88_2dd)),
        )
        .unwrap();
    m_2dd.reset(ResetKind::Hard);
    assert_eq!(
        m_2dd.bus().conv_ram[0x0584],
        0x70,
        "2DD must boot with DA/UA 0x70"
    );
    assert_eq!(
        m_2dd.bus().conv_ram[0x055C] & 0x10,
        0x10,
        "2DD equip bit 4 must be set"
    );
    let mut rb = [0u8; 512];
    m_2dd
        .bus_mut()
        .storage
        .hle_fdd_read_with_mfm(0, 40, 0, 1, 2, true, &mut rb)
        .expect("40-track 2DD seek must succeed without 100ms timeout");
    assert_eq!(&rb[0..4], b"TR40");

    // 3. Verify P0-8 GR vs VL mode, P1-1 200-line Slave GDC, P1-6 CSRW=0x49 vs ZOOM=0x46, P2-2 CSRFORM LR=0
    let mut vid = wasmulator_pc98::Pc98Video::new(Pc98Profile::Pc9801Vx, false);
    // P1-6: 0x46 ZOOM must NOT overwrite cursor_addr; 0x49 CSRW MUST update cursor_addr
    vid.master_gdc.write_cmd(0x49);
    vid.master_gdc.write_param(0x34);
    vid.master_gdc.write_param(0x01);
    assert_eq!(vid.master_gdc.cursor_addr, 0x0134);
    vid.master_gdc.write_cmd(0x46);
    vid.master_gdc.write_param(0x02);
    assert_eq!(vid.master_gdc.cursor_addr, 0x0134);
    // P2-2: Master GDC CSRFORM LR=0 cursor-hide preserves lines_per_row=16
    vid.master_gdc.write_cmd(0x4B);
    vid.master_gdc.write_param(0x00);
    assert!(!vid.master_gdc.cursor_enabled);
    assert_eq!(vid.master_gdc.lines_per_row, 16);
    // P0-8: GR mode (`OUT 0x68, 0x01`, mode_ff1 bit 0 == 1) + AVRAM 0xF1 + TVRAM 0x00 renders BLANK (not white stripe!)
    vid.clear_text(0x00, 0xF1);
    vid.write_mode_ff1(0x01);
    vid.render_frame();
    assert_eq!(&vid.framebuffer[0..4], &[0, 0, 0, 0xFF]);
    // Enabling VL mode (`OUT 0x68, 0x00`, mode_ff1 bit 0 == 0) draws vertical line at pixel x=0
    vid.write_mode_ff1(0x00);
    vid.render_frame();
    assert_eq!(&vid.framebuffer[0..4], &[0xFF, 0xFF, 0xFF, 0xFF]);
    // P0-6: TVRAM Kanji renders both `ch_lo |= 0x80` and `ch_hi |= 0x80` right-half encodings identically!
    vid.clear_text(0x20, 0xE1);
    // Cell (0,0)-(0,1): JIS 0x2537 ('シ') with ch_lo |= 0x80
    vid.tvram[0] = 0x05;
    vid.tvram[1] = 0x37;
    vid.tvram[2] = 0x85;
    vid.tvram[3] = 0x37;
    // Cell (1,0)-(1,1): JIS 0x2537 ('シ') with ch_hi |= 0x80
    vid.tvram[160] = 0x05;
    vid.tvram[161] = 0x37;
    vid.tvram[162] = 0x05;
    vid.tvram[163] = 0xB7;
    vid.render_frame();
    for py in 0..16usize {
        let r0 = py * 640 * 4;
        let r1 = (16 + py) * 640 * 4;
        assert_eq!(
            &vid.framebuffer[r0..r0 + 16 * 4],
            &vid.framebuffer[r1..r1 + 16 * 4],
            "ch_lo|=0x80 and ch_hi|=0x80 Kanji encodings must render identically on row {py}"
        );
    }
    // Verify FDD Read ID rotates sectors across consecutive calls on raw/FDI media
    let fdi_rot = build_anex86_fdi(&[0xF4]);
    let mut m_rot = Pc98Machine::with_config(Pc98Config::for_profile(Pc98Profile::Pc9801Vx));
    m_rot
        .mount_media(
            media_slots::FDD0,
            Box::new(MemoryBlockStorage::new_writable(fdi_rot)),
        )
        .unwrap();
    m_rot.reset(ResetKind::Hard);
    let (_, _, r1, n1) = m_rot.bus_mut().storage.hle_fdd_read_id(0, 0, true).unwrap();
    let (_, _, r2, n2) = m_rot.bus_mut().storage.hle_fdd_read_id(0, 0, true).unwrap();
    assert_eq!((r1, n1), (1, 3));
    assert_eq!((r2, n2), (2, 3));
    // P1-1: Slave GDC 200-line mode (SL1=200, pitch=80 words = 160B/line) scan-doubles cleanly!
    vid.master_gdc.display_enabled = false;
    vid.slave_gdc.display_enabled = true;
    vid.analog_16_mode = true;
    vid.palette_rgb[1] = [0x12, 0x34, 0x56];
    vid.slave_gdc.pitch = 80;
    vid.slave_gdc.scroll_start[0] = 0;
    vid.slave_gdc.scroll_lines = [200, 0, 0, 0];
    // Write pixel (0, gy=199) at byte offset 199 * 160 = 31840 in plane 0
    vid.gvram[199 * 160] = 0x80;
    vid.render_frame();
    // Both y=398 and y=399 must display color #1 (scan-doubled from gy=199, ZERO wrap!)
    assert_eq!(
        &vid.framebuffer[398 * 640 * 4..398 * 640 * 4 + 4],
        &[0x12, 0x34, 0x56, 0xFF]
    );
    assert_eq!(
        &vid.framebuffer[399 * 640 * 4..399 * 640 * 4 + 4],
        &[0x12, 0x34, 0x56, 0xFF]
    );
}
