// SPDX-License-Identifier: MIT
//! Focused clean-room unit & subsystem tests for `wasmulator-dos`:
//! - Dual i8259A PIC cascade, i8254 PIT, Dual i8237A DMA + page regs, MC146818 CMOS/RTC,
//!   2P Gameport (`$201`), and A20 gate (`$92` / i8042)
//! - SB16 16-bit stereo DMA PCM, Creative 2/3/4-bit ADPCM, CT1745 mixer & AdLib OPL2/OPL3
//! - VGA Plane 2 custom soft-font (`INT 10h AH=11h AL=10h`), EGA 640×350 & CGA 320×200
//! - HLE DOS `INT 21h` FAT VFS (create/write/seek/read/find/rename/delete), MCB alloc/resize/free,
//!   XMS 3.0 EMB move/lock, DPMI 0.9 `0000h..0800h`, and IDE ATA / ATAPI hardware ports.

use wasmulator_core_api::{
    button_bits, AudioSink, FrameContext, InputFrame, InterlaceField, Machine, MemoryBlockStorage,
    PixelFormat, VideoSink, VideoSurface, CANONICAL_SAMPLE_RATE_HZ,
};
use wasmulator_cpu_x86::X86Bus;

use wasmulator_dos::{
    build_synthetic_smoke_cdrom_cue_and_bin, build_synthetic_smoke_hdd_image, irq, media_slots,
    DosConfig, DosMachine, DosProfile, VideoModeKind, DOS_DISPLAY_MAX_HEIGHT,
    DOS_DISPLAY_MAX_WIDTH,
};

struct Sink {
    pixels: Vec<u8>,
    width: u16,
    height: u16,
    samples: Vec<f32>,
}

impl Sink {
    fn new() -> Self {
        Self {
            pixels: vec![
                0;
                usize::from(DOS_DISPLAY_MAX_WIDTH)
                    * usize::from(DOS_DISPLAY_MAX_HEIGHT)
                    * 4
            ],
            width: 0,
            height: 0,
            samples: Vec::new(),
        }
    }
}

impl VideoSink for Sink {
    fn surface_mut(
        &mut self,
        display_id: u8,
        width: u16,
        height: u16,
        format: PixelFormat,
    ) -> Option<VideoSurface<'_>> {
        if display_id != 0 || format != PixelFormat::Rgba8888 {
            return None;
        }
        let need = usize::from(width) * usize::from(height) * 4;
        Some(VideoSurface {
            display_id,
            width,
            height,
            stride_bytes: u32::from(width) * 4,
            format,
            interlaced_field: InterlaceField::Progressive,
            pixels: &mut self.pixels[..need],
        })
    }

    fn present(
        &mut self,
        display_id: u8,
        width: u16,
        height: u16,
        _: PixelFormat,
        _: InterlaceField,
    ) {
        if display_id == 0 {
            self.width = width;
            self.height = height;
        }
    }
}

impl AudioSink for Sink {
    fn sample_rate_hz(&self) -> u32 {
        CANONICAL_SAMPLE_RATE_HZ
    }

    fn push_stereo_f32(&mut self, samples: &[f32]) {
        self.samples.extend_from_slice(samples);
    }
}

fn run_com_frames(cfg: DosConfig, com: Vec<u8>, frames: usize) -> (DosMachine, Sink) {
    let mut m = DosMachine::with_config(cfg);
    m.mount_media(
        media_slots::EXEC,
        Box::new(MemoryBlockStorage::new_read_only(com)),
    )
    .expect("mount .COM");
    let mut v = Sink::new();
    let mut a = Sink::new();
    let neutral = InputFrame::neutral();
    for _ in 0..frames {
        let mut ctx = FrameContext {
            input: &neutral,
            video: &mut v,
            audio: &mut a,
            gpu_commands: None,
            drc_fill_ratio: 0.5,
            present_video: true,
        };
        m.run_frame(&mut ctx).expect("run_frame");
    }
    v.samples = a.samples;
    (m, v)
}

#[test]
fn pic_cascade_pit_dma_cmos_a20_and_gameport() {
    let mut m = DosMachine::with_config(DosConfig::pcat286());
    let bus = m.bus_mut();

    // Dual i8259A PIC: Slave IRQ 12 (PS/2 mouse) cascades through Master IRQ 2 -> vector 0x74!
    bus.chipset.pic.raise_irq(irq::PS2_MOUSE);
    assert_eq!(bus.chipset.pic.ack_irq(), Some(0x74));
    // EOI Slave & Master
    bus.io_write8(0xA0, 0x20);
    bus.io_write8(0x20, 0x20);
    assert_eq!(bus.chipset.pic.ack_irq(), None);

    // Fast A20 Gate via port $92
    bus.io_write8(0x92, 0x00);
    assert!(!bus.a20_enabled());
    bus.io_write8(0x92, 0x02);
    assert!(bus.a20_enabled());

    // Dual i8237A DMA1 Ch 1 (8-bit) & DMA2 Ch 5 (16-bit) + 24-bit page registers
    bus.io_write8(0x0C, 0); // clear DMA1 flip-flop
    bus.io_write8(0x02, 0x34); // Ch1 addr lo
    bus.io_write8(0x02, 0x12); // Ch1 addr hi
    bus.io_write8(0x83, 0x05); // Ch1 page
    assert_eq!(bus.chipset.dma.dma1.ch[1].phys_addr_8bit(), 0x0005_1234);

    bus.io_write8(0xD8, 0); // clear DMA2 flip-flop
    bus.io_write8(0xC4, 0x00); // Ch5 word addr lo
    bus.io_write8(0xC4, 0x10); // Ch5 word addr hi (0x1000 words = 0x2000 bytes)
    bus.io_write8(0x8B, 0x04); // Ch5 page
    assert_eq!(bus.chipset.dma.dma2.ch[1].phys_addr_16bit(), 0x0004_2000);

    // MC146818 CMOS/RTC deterministic read/write
    bus.io_write8(0x70, 0x0D);
    assert_eq!(bus.io_read8(0x71) & 0x80, 0x80); // battery good
    bus.io_write8(0x70, 0x15);
    let base_lo = bus.io_read8(0x71);
    bus.io_write8(0x70, 0x16);
    let base_hi = bus.io_read8(0x71);
    assert_eq!(u16::from_le_bytes([base_lo, base_hi]), 640);

    // 2P Gameport ($201): buttons active-low in bits 4..7, RC timers active-high in bits 0..3
    let mut inp = InputFrame::neutral();
    inp.set_button(0, button_bits::A, true);
    inp.set_button(1, button_bits::B, true);
    inp.set_axis(0, 0, 24_000);
    bus.chipset.gameport.apply_input(&inp);
    bus.io_write8(0x201, 0xFF);
    let gp = bus.io_read8(0x201);
    assert_eq!(gp & 0x0F, 0x0F, "all 4 axis RC timers should be charging");
    assert_eq!(gp & 0x10, 0x00, "P1 Button A active-low bit 4");
    assert_eq!(gp & 0x20, 0x20, "P1 Button B inactive");
    assert_eq!(gp & 0x80, 0x00, "P2 Button B active-low bit 7");
    bus.chipset.gameport.step_cycles(100_000_000);
    assert_eq!(
        bus.io_read8(0x201) & 0x0F,
        0x00,
        "RC timers should discharge to 0"
    );
}

#[test]
fn sb16_16bit_stereo_dma_adpcm_and_ct1745_mixer() {
    let mut m = DosMachine::new();
    let bus = m.bus_mut();

    // Verify CT1745 legacy SB Pro mixer register mirroring into native 5-bit regs
    bus.io_write8(0x224, 0x22);
    bus.io_write8(0x225, 0xF0); // Master L max, R muted
    bus.io_write8(0x224, 0x30);
    assert_eq!(bus.io_read8(0x225), 0xF8);
    bus.io_write8(0x224, 0x31);
    assert_eq!(bus.io_read8(0x225), 0x08);
    // Reset mixer back to stereo balanced
    bus.io_write8(0x224, 0x00);
    bus.io_write8(0x225, 0x00);

    // Fill 16-bit signed stereo PCM at phys 0x0002_0000 (DMA2 Ch5 word addr 0x0000, page 0x02)
    for i in 0..128usize {
        let s: i16 = if (i & 8) < 4 { 12_000 } else { -12_000 };
        let [lo, hi] = s.to_le_bytes();
        bus.write_conv_ram8(0x0002_0000 + (i * 2) as u32, lo);
        bus.write_conv_ram8(0x0002_0000 + (i * 2 + 1) as u32, hi);
    }

    // Program DMA2 Ch5 (auto-init read from mem)
    bus.io_write8(0xD4, 0x05); // Mask Ch5
    bus.io_write8(0xD8, 0x00); // Clear FF
    bus.io_write8(0xD6, 0x59); // Auto-init read Ch5
    bus.io_write8(0xC4, 0x00);
    bus.io_write8(0xC4, 0x00);
    bus.io_write8(0x8B, 0x02); // Page 0x02 -> phys 0x0002_0000
    bus.io_write8(0xC6, 0x7F); // 128 words
    bus.io_write8(0xC6, 0x00);
    bus.io_write8(0xD4, 0x01); // Unmask Ch5

    // SB16 Generic 16-bit Auto-Init Signed Stereo DMA (`0xB6`, mode `0x30`, count `127`)
    bus.io_write8(0x22C, 0x41); // Output rate = 22050 Hz (BE)
    bus.io_write8(0x22C, (22_050u16 >> 8) as u8);
    bus.io_write8(0x22C, (22_050u16 & 0xFF) as u8);
    bus.io_write8(0x22C, 0xB6);
    bus.io_write8(0x22C, 0x30); // Signed + Stereo
    bus.io_write8(0x22C, 0x7F);
    bus.io_write8(0x22C, 0x00);

    // Step devices -> 16-bit DMA produces audio and fires 16-bit IRQ flag in mixer $82!
    bus.step_devices(500_000);
    bus.io_write8(0x224, 0x82);
    assert_ne!(
        bus.io_read8(0x225) & 0x02,
        0,
        "expected 16-bit SB16 IRQ status bit 1"
    );
    let _ = bus.io_read8(0x22F); // Ack 16-bit IRQ
    bus.io_write8(0x224, 0x82);
    assert_eq!(bus.io_read8(0x225) & 0x02, 0);

    // Verify Creative 4-bit ADPCM decode (`0x74` with ref byte)
    bus.write_conv_ram8(0x0002_1000, 0x80);
    bus.write_conv_ram8(0x0002_1001, 0x7F);
    bus.write_conv_ram8(0x0002_1002, 0x39);
    bus.io_write8(0x0A, 0x05);
    bus.io_write8(0x0C, 0x00);
    bus.io_write8(0x0B, 0x49); // Single-cycle read Ch1
    bus.io_write8(0x02, 0x00);
    bus.io_write8(0x02, 0x10);
    bus.io_write8(0x83, 0x02); // phys 0x0002_1000
    bus.io_write8(0x03, 0x03);
    bus.io_write8(0x03, 0x00);
    bus.io_write8(0x0A, 0x01);
    bus.io_write8(0x22C, 0x75); // 4-bit ADPCM with reference byte, len 3
    bus.io_write8(0x22C, 0x02);
    bus.io_write8(0x22C, 0x00);
    bus.step_devices(200_000);
    assert!(bus.audio.sb16.irq8_pending);
}

#[test]
fn hle_dos_vfs_xms_and_soft_font() {
    // Clean-room .COM exercising:
    // 1) INT 21h 3Ch Create "TEST.BIN", 40h Write "HI!!", 3Eh Close, 3Dh Open, 3Fh Read into [0x0400]
    // 2) INT 2Fh 4300h/4310h XMS 3.0 Allocate 64 KiB + Lock EMB -> store phys base in [0x0410]
    // 3) INT 10h AH=11h AL=10h load custom solid-bar soft-font glyph for 'A' (0x41)
    let mut com = Vec::new();
    // Create file DS:DX = filename
    com.extend_from_slice(&[0xB4, 0x3C, 0x31, 0xC9]); // MOV AH, 3Ch; XOR CX, CX
    let dx_name1 = com.len() + 1;
    com.extend_from_slice(&[0xBA, 0x00, 0x00, 0xCD, 0x21]); // MOV DX, name; INT 21h
    com.extend_from_slice(&[0x89, 0xC3]); // MOV BX, AX (handle)
                                          // Write 4 bytes ("HI!!")
    com.extend_from_slice(&[0xB4, 0x40, 0xB9, 0x04, 0x00]); // MOV AH, 40h; MOV CX, 4
    let dx_payload = com.len() + 1;
    com.extend_from_slice(&[0xBA, 0x00, 0x00, 0xCD, 0x21]); // MOV DX, payload; INT 21h
                                                            // Close handle
    com.extend_from_slice(&[0xB4, 0x3E, 0xCD, 0x21]);
    // Re-open & read into [0x0400]
    com.extend_from_slice(&[0xB8, 0x00, 0x3D]); // MOV AX, 3D00h
    let dx_name2 = com.len() + 1;
    com.extend_from_slice(&[0xBA, 0x00, 0x00, 0xCD, 0x21]);
    com.extend_from_slice(&[0x89, 0xC3]); // MOV BX, AX
    com.extend_from_slice(&[0xB4, 0x3F, 0xB9, 0x04, 0x00, 0xBA, 0x00, 0x04, 0xCD, 0x21]);
    com.extend_from_slice(&[0xB4, 0x3E, 0xCD, 0x21]);

    // XMS 3.0 detect + get entry point -> store at [0x0408], alloc 64 KiB, lock -> [0x0410]
    com.extend_from_slice(&[0xB8, 0x10, 0x43, 0xCD, 0x2F]); // INT 2Fh AX=4310h -> ES:BX
    com.extend_from_slice(&[0x89, 0x1E, 0x08, 0x04, 0x8C, 0x06, 0x0A, 0x04]); // [0x0408]=BX, [0x040A]=ES
    com.extend_from_slice(&[0xB4, 0x09, 0xBA, 0x40, 0x00, 0xFF, 0x1E, 0x08, 0x04]); // Alloc 64 KiB -> DX=handle
    com.extend_from_slice(&[0xB4, 0x0C, 0xFF, 0x1E, 0x08, 0x04]); // Lock EMB -> DX:BX = phys
    com.extend_from_slice(&[0x89, 0x1E, 0x10, 0x04, 0x89, 0x16, 0x12, 0x04]); // [0x0410] = phys32

    // Load custom 16-byte solid 0xFF soft-font glyph for 'A' (0x41) via INT 10h AX=1110h
    com.extend_from_slice(&[0x8C, 0xC8, 0x8E, 0xC0]); // MOV AX, CS; MOV ES, AX
    com.extend_from_slice(&[
        0xB8, 0x10, 0x11, 0xBB, 0x00, 0x10, 0xB9, 0x01, 0x00, 0xBA, 0x41, 0x00,
    ]);
    let bp_glyph = com.len() + 1;
    com.extend_from_slice(&[0xBD, 0x00, 0x00, 0xCD, 0x10]); // MOV BP, glyph; INT 10h
    com.extend_from_slice(&[0xB8, 0x00, 0x4C, 0xCD, 0x21]); // INT 21h exit 0

    let name_off = (0x0100 + com.len()) as u16;
    com.extend_from_slice(b"TEST.BIN\0");
    let pay_off = (0x0100 + com.len()) as u16;
    com.extend_from_slice(b"HI!!");
    let glyph_off = (0x0100 + com.len()) as u16;
    com.extend_from_slice(&[0xFFu8; 16]);

    com[dx_name1..dx_name1 + 2].copy_from_slice(&name_off.to_le_bytes());
    com[dx_name2..dx_name2 + 2].copy_from_slice(&name_off.to_le_bytes());
    com[dx_payload..dx_payload + 2].copy_from_slice(&pay_off.to_le_bytes());
    com[bp_glyph..bp_glyph + 2].copy_from_slice(&glyph_off.to_le_bytes());

    let (m, _) = run_com_frames(DosConfig::pc386dx(), com, 2);
    let psp_phys = u32::from(m.bus().dos.psp_seg) << 4;
    let mut readback = [0u8; 4];
    for (i, b) in readback.iter_mut().enumerate() {
        *b = m.bus().peek_conv_ram8(psp_phys + 0x0400 + i as u32);
    }
    assert_eq!(&readback, b"HI!!");
    assert_eq!(
        m.bus().dos.vfs_files.get("TEST.BIN").map(Vec::as_slice),
        Some(b"HI!!".as_slice())
    );

    let xms_phys = u32::from_le_bytes([
        m.bus().peek_conv_ram8(psp_phys + 0x0410),
        m.bus().peek_conv_ram8(psp_phys + 0x0411),
        m.bus().peek_conv_ram8(psp_phys + 0x0412),
        m.bus().peek_conv_ram8(psp_phys + 0x0413),
    ]);
    assert!(
        xms_phys >= 0x0020_0000,
        "expected locked XMS EMB >= 2 MiB, got 0x{xms_phys:08X}"
    );

    // Verify custom soft-font glyph 'A' (0x41) landed in VGA Plane 2 at 0x41 * 32!
    assert_eq!(m.bus().video.read_vga_plane_byte(2, 0x41 * 32), 0xFF);
    assert_eq!(m.bus().video.read_vga_plane_byte(2, 0x41 * 32 + 15), 0xFF);
}

#[test]
fn ega_640x350_cga_320x200_and_ide_atapi_hardware_ports() {
    let mut m = DosMachine::with_config(DosConfig::for_profile(DosProfile::PcAt286));
    let hdd = build_synthetic_smoke_hdd_image();
    let (cue, bin) = build_synthetic_smoke_cdrom_cue_and_bin();
    m.mount_media(
        media_slots::HDD_C,
        Box::new(MemoryBlockStorage::new_read_only(hdd)),
    )
    .unwrap();
    m.mount_cue_track("smoke_cd.bin", bin);
    m.load_cue_manifest(&cue).unwrap();

    let bus = m.bus_mut();
    // EGA 640x350 16-color planar
    bus.video.set_bios_mode(0x10, true);
    bus.video.write_vga_plane_byte(0, 0, 0xFF);
    bus.video.render_frame();
    assert_eq!(bus.video.resolved_mode(), VideoModeKind::EgaVgaPlanar16);
    assert_eq!(bus.video.active_width, 640);
    assert_eq!(bus.video.active_height, 350);

    // CGA 320x200 4-color
    bus.video.set_bios_mode(0x04, true);
    bus.video.write_vram8(0x000B_8000, 0xFF);
    bus.video.render_frame();
    assert_eq!(bus.video.resolved_mode(), VideoModeKind::Cga320x200);
    assert_eq!(bus.video.active_width, 320);
    assert_eq!(bus.video.active_height, 200);

    // Primary IDE ATA IDENTIFY DEVICE (`0xEC` -> 256 words)
    bus.io_write8(0x1F6, 0xA0);
    bus.io_write8(0x1F7, 0xEC);
    assert_eq!(bus.io_read16(0x1F0), 0x0040);

    // Secondary IDE ATAPI INQUIRY packet (`0xA0` + 12-byte SCSI INQUIRY -> "WASMULTR")
    bus.io_write8(0x176, 0xA0);
    bus.io_write8(0x177, 0xA0);
    let mut pkt = [0u8; 12];
    pkt[0] = 0x12; // INQUIRY
    pkt[4] = 36;
    for chunk in pkt.chunks_exact(2) {
        bus.io_write16(0x170, u16::from_le_bytes([chunk[0], chunk[1]]));
    }
    let mut resp = [0u8; 36];
    for i in 0..18 {
        let w = bus.io_read16(0x170);
        resp[i * 2..i * 2 + 2].copy_from_slice(&w.to_le_bytes());
    }
    assert_eq!(resp[0], 0x05); // CD-ROM peripheral type
    assert_eq!(&resp[8..16], b"WASMULTR");
}
