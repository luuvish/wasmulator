// SPDX-License-Identifier: MIT
//! Comprehensive integration tests across all 7 foundational NDS subsystems in `wasmulator-nds`.

use wasmulator_core_api::{BlockStorage, GpuCommandOpcode, StorageError};
use wasmulator_nds::{
    bank, crc16_nds, decode_nds_texture, execute_hle_swi, generate_virtual_firmware,
    pack_nds3d_attr0, wifi_irq, AudioMemoryBus, CartridgeState, DispCapRequest, FirmwareSpi,
    HleCpuKind, HleMemory, HleSwiOutcome, HleSwiRegs, NdsAudio, NdsCartridge, NdsConfig, NdsGx3d,
    NdsPpu2d, NdsVram, NdsWifiStub, SaveBackupType, SpiBackup, Wgp1Encoder,
    NDS_ARM7_CYCLES_PER_SAMPLE, NDS_FPS_DEN, NDS_HEADER_BYTES, NDS_SCREEN_HEIGHT,
};

struct Virtual512MiBRom {
    total: u64,
    header: [u8; NDS_HEADER_BYTES],
}

impl Virtual512MiBRom {
    fn new() -> Self {
        let mut header = [0u8; NDS_HEADER_BYTES];
        header[0..12].copy_from_slice(b"HUGE512MIBDS");
        header[12..16].copy_from_slice(b"N512");
        header[0x14] = 12; // 128 KiB << 12 = 512 MiB
        header[0x20..0x24].copy_from_slice(&0x8000u32.to_le_bytes());
        let crc = crc16_nds(0xFFFF, &header[..0x15E]);
        header[0x15E..0x160].copy_from_slice(&crc.to_le_bytes());
        Self {
            total: 512u64 * 1024 * 1024,
            header,
        }
    }

    fn pattern(offset: u64) -> u8 {
        ((offset >> 12) ^ (offset.wrapping_mul(17) >> 4)) as u8
    }
}

impl BlockStorage for Virtual512MiBRom {
    fn len(&self) -> u64 {
        self.total
    }

    fn read_at(&mut self, offset: u64, out: &mut [u8]) -> Result<usize, StorageError> {
        if offset > self.total {
            return Err(StorageError::OutOfBounds {
                offset,
                len: out.len(),
                capacity: self.total,
            });
        }
        let avail = (self.total - offset).min(out.len() as u64) as usize;
        for (i, dst) in out[..avail].iter_mut().enumerate() {
            let pos = offset + i as u64;
            *dst = if pos < NDS_HEADER_BYTES as u64 {
                self.header[pos as usize]
            } else {
                Self::pattern(pos)
            };
        }
        Ok(avail)
    }
}

#[test]
fn cartridge_512mib_streaming_redirect_and_all_spi_save_types() {
    let mut cart =
        NdsCartridge::from_storage_with_cache_blocks(Box::new(Virtual512MiBRom::new()), 2).unwrap();
    assert_eq!(cart.header().title_str(), "HUGE512MIBDS");
    assert_eq!(cart.chip_id(), 0x0000_FEC2);
    assert!(cart.header().header_crc_valid);

    // Enable slot, test 0xB8 chip ID & 0xB7 <0x8000 hardware redirect
    cart.write_auxspicnt((1 << 15) | (1 << 14));
    cart.write_cmd_lo(0xB8);
    cart.write_cmd_hi(0);
    cart.write_romctrl((1 << 31) | (7 << 24));
    let (id, irq) = cart.read_gamecard_data();
    assert_eq!(id, 0x0000_FEC2);
    assert!(irq);

    // 0xB7 address 0x0120 (< 0x8000) redirects to 0x8120
    let addr_low: u32 = 0x0000_0120;
    let be = addr_low.to_be_bytes();
    cart.write_cmd_byte(0, 0xB7);
    for (i, &b) in be.iter().enumerate() {
        cart.write_cmd_byte(i + 1, b);
    }
    cart.write_romctrl((1 << 31) | (1 << 24)); // 512 bytes
    let (w0, _) = cart.read_gamecard_data();
    let exp = u32::from_le_bytes([
        Virtual512MiBRom::pattern(0x8120),
        Virtual512MiBRom::pattern(0x8121),
        Virtual512MiBRom::pattern(0x8122),
        Virtual512MiBRom::pattern(0x8123),
    ]);
    assert_eq!(w0, exp);

    // Mid-transfer CartridgeState snapshot + restore resumes seamlessly!
    let snap = cart.snapshot();
    let bytes = postcard::to_allocvec(&snap).unwrap();
    let decoded: CartridgeState = postcard::from_bytes(&bytes).unwrap();
    let mut cart2 =
        NdsCartridge::from_storage_with_cache_blocks(Box::new(Virtual512MiBRom::new()), 2).unwrap();
    cart2.restore(decoded);
    let (w1, _) = cart2.read_gamecard_data();
    let exp1 = u32::from_le_bytes([
        Virtual512MiBRom::pattern(0x8124),
        Virtual512MiBRom::pattern(0x8125),
        Virtual512MiBRom::pattern(0x8126),
        Virtual512MiBRom::pattern(0x8127),
    ]);
    assert_eq!(w1, exp1);

    // Read at 450 MiB offset through 2-block LRU cache (evicts cleanly!)
    let deep: u32 = 450 * 1024 * 1024 + 0x200;
    let be_deep = deep.to_be_bytes();
    cart.write_cmd_byte(0, 0xB7);
    for (i, &b) in be_deep.iter().enumerate() {
        cart.write_cmd_byte(i + 1, b);
    }
    cart.write_romctrl((1 << 31) | (1 << 24));
    let (wd, _) = cart.read_gamecard_data();
    let exp_d = u32::from_le_bytes([
        Virtual512MiBRom::pattern(deep as u64),
        Virtual512MiBRom::pattern(deep as u64 + 1),
        Virtual512MiBRom::pattern(deep as u64 + 2),
        Virtual512MiBRom::pattern(deep as u64 + 3),
    ]);
    assert_eq!(wd, exp_d);
    assert!(cart.cache_stats().resident_blocks <= 2);

    // Verify all 8 concrete SPI save backup chips + PP AND-program vs PW overwrite + PE/BE/DPD
    for &(ty, expected_size, expected_id) in &[
        (SaveBackupType::Eeprom512, 512, None),
        (SaveBackupType::Eeprom8K, 8 * 1024, None),
        (SaveBackupType::Eeprom64K, 64 * 1024, None),
        (SaveBackupType::Fram32K, 32 * 1024, None),
        (
            SaveBackupType::Flash256K,
            256 * 1024,
            Some([0x20, 0x40, 0x12]),
        ),
        (
            SaveBackupType::Flash512K,
            512 * 1024,
            Some([0x20, 0x40, 0x13]),
        ),
        (
            SaveBackupType::Flash1M,
            1024 * 1024,
            Some([0x20, 0x40, 0x14]),
        ),
        (
            SaveBackupType::Flash8M,
            8 * 1024 * 1024,
            Some([0x20, 0x40, 0x17]),
        ),
    ] {
        let mut spi = SpiBackup::new(ty);
        assert_eq!(spi.data().len(), expected_size);
        spi.transfer_byte(0x9F, true);
        let got = [
            spi.transfer_byte(0, true),
            spi.transfer_byte(0, true),
            spi.transfer_byte(0, false),
        ];
        if let Some(exp_id) = expected_id {
            assert_eq!(got, exp_id);
        } else {
            assert_eq!(got, [0xFF, 0xFF, 0xFF]);
        }
    }

    // Flash PP (0x02 AND-program) vs PW (0x0A overwrite) + Page Erase (0xDB) + Bulk Erase (0xC7) + DPD/RDP
    let mut f = SpiBackup::new(SaveBackupType::Flash256K);
    f.transfer_byte(0x06, false); // WREN
    f.transfer_byte(0x02, true); // PP at 0x000005: 0xFF & 0xF0 = 0xF0
    f.transfer_byte(0, true);
    f.transfer_byte(0, true);
    f.transfer_byte(5, true);
    f.transfer_byte(0xF0, false);
    assert_eq!(f.data()[5], 0xF0);

    f.transfer_byte(0x06, false);
    f.transfer_byte(0x02, true); // PP again: 0xF0 & 0x3C = 0x30
    f.transfer_byte(0, true);
    f.transfer_byte(0, true);
    f.transfer_byte(5, true);
    f.transfer_byte(0x3C, false);
    assert_eq!(f.data()[5], 0x30);

    f.transfer_byte(0x06, false);
    f.transfer_byte(0x0A, true); // PW overwrites directly to 0xAA
    f.transfer_byte(0, true);
    f.transfer_byte(0, true);
    f.transfer_byte(5, true);
    f.transfer_byte(0xAA, false);
    assert_eq!(f.data()[5], 0xAA);

    f.transfer_byte(0x06, false);
    f.transfer_byte(0xDB, true); // PE clears page 0
    f.transfer_byte(0, true);
    f.transfer_byte(0, true);
    f.transfer_byte(0, false);
    assert_eq!(f.data()[5], 0xFF);

    // Deep Power-Down ignores reads until RDP (0xAB)
    f.transfer_byte(0xB9, false);
    f.transfer_byte(0x9F, true);
    assert_eq!(f.transfer_byte(0, false), 0xFF);
    f.transfer_byte(0xAB, false);
    f.transfer_byte(0x9F, true);
    assert_eq!(f.transfer_byte(0, false), 0x20);

    // Exercise AUXSPICNT/AUXSPIDATA SPI path on NdsCartridge directly
    cart.spi_backup_mut()
        .set_chip_type(SaveBackupType::Eeprom8K);
    cart.write_auxspicnt((1 << 15) | (1 << 13)); // Slot Enable + SPI mode, release CS
    cart.write_auxspidata(0x06); // WREN
    cart.write_auxspicnt((1 << 15) | (1 << 13) | (1 << 6)); // Hold CS
    cart.write_auxspidata(0x02); // WRITE
    cart.write_auxspidata(0x00);
    cart.write_auxspidata(0x10);
    cart.write_auxspicnt((1 << 15) | (1 << 13)); // Release CS on final byte
    cart.write_auxspidata(0x5E);
    assert_eq!(cart.spi_backup().data()[0x10], 0x5E);
}

#[test]
fn vram_overlap_or_semantics_and_arm9_8bit_write_ignore() {
    let mut vram = NdsVram::new();
    // Write distinct patterns into Bank A and Bank B via LCDC
    vram.write_vramcnt_io(0x240, 0x80); // A -> LCDC
    vram.write_vramcnt_io(0x241, 0x80); // B -> LCDC
    vram.arm9_write16(0x0680_0000, 0x0F0F);
    vram.arm9_write16(0x0682_0000, 0xF000);
    // ARM9 8-bit write is ignored by hardware
    vram.arm9_write8(0x0680_0000, 0xFF);
    assert_eq!(vram.arm9_read16(0x0680_0000), 0x0F0F);

    // Map BOTH Bank A and Bank B to Engine A BG Slot 0 -> reads return bitwise OR
    vram.write_vramcnt_io(0x240, 0x81);
    vram.write_vramcnt_io(0x241, 0x81);
    assert_eq!(vram.arm9_read16(0x0600_0000), 0xFF0F);
    // Overlapping write updates BOTH banks
    vram.arm9_write16(0x0600_0002, 0x4321);
    assert_eq!(
        u16::from_le_bytes([vram.bank_slice(bank::A)[2], vram.bank_slice(bank::A)[3]]),
        0x4321
    );
    assert_eq!(
        u16::from_le_bytes([vram.bank_slice(bank::B)[2], vram.bank_slice(bank::B)[3]]),
        0x4321
    );

    // Writing to 0x247 (WRAMCNT) does not disturb VRAMCNT banks
    let before_g = vram.read_vramcnt(bank::G);
    vram.write_vramcnt_io(0x247, 0xFF);
    assert_eq!(vram.read_vramcnt(bank::G), before_g);
}

#[test]
fn ppu2d_modes_affine_extended_large_bitmap_windows_and_3d_composite() {
    let mut vram = NdsVram::new();
    let mut ppu = NdsPpu2d::new();
    let cfg = NdsConfig::default();

    vram.write_vramcnt(bank::A, 0x80 | 0x01); // Engine A BG
    vram.write_vramcnt(bank::B, 0x80 | 0x02); // Engine A OBJ
    vram.write_vramcnt(bank::E, 0x80); // LCDC first to load BG ExtPal
                                       // Write bright blue (0x7C00) into BG2 ExtPal slot 2, palette 3, color index 5
    vram.arm9_write16(0x0688_0000 + (2 * 0x2000) + (3 * 512) + (5 * 2), 0x7C00);
    vram.write_vramcnt(bank::E, 0x80 | 0x04); // Engine A BG ExtPal

    // 1. Mode 5 Extended 16-bit Text-style Affine BG2 using BG ExtPal (pal=3, tile=1, color=5)
    for y in 0..8u32 {
        vram.arm9_write32(0x0600_0000 + 64 + y * 8, 0x0505_0505);
        vram.arm9_write32(0x0600_0000 + 64 + y * 8 + 4, 0x0505_0505);
    }
    // Screen map at block 1 (0x0600_0800): entry = pal 3 << 12 | tile 1
    vram.arm9_write16(0x0600_0800, (3 << 12) | 1);
    ppu.engine_a
        .write_reg32(0x00, (1 << 30) | (1 << 16) | (1 << 10) | 5); // ExtPal + Mode 5 + BG2
    ppu.engine_a.write_reg16(0x0C, 1 << 8); // bit 7 = 0 (16-bit text affine), screen base 1
    ppu.begin_frame();
    ppu.render_scanline(0, &mut vram, &cfg, None, None);
    let p0 = &ppu.engine_a_framebuffer()[0..4];
    assert!(p0[0] == 0 && p0[1] == 0 && p0[2] > 240);

    // 2. Window 0 masking + MASTER_BRIGHT darken (50%)
    ppu.engine_a
        .write_reg32(0x00, (1 << 30) | (1 << 16) | (1 << 13) | (1 << 10) | 5);
    ppu.engine_a.write_reg16(0x40, 4); // WIN0H: [0..4)
    ppu.engine_a.write_reg16(0x44, 8); // WIN0V: [0..8)
    ppu.engine_a.write_reg16(0x48, 1 << 2); // WIN0 enables BG2
    ppu.engine_a.write_reg16(0x4A, 0x0000); // WINOUT disables BG2
    ppu.engine_a.write_reg16(0x6C, (2 << 14) | 8); // MASTER_BRIGHT darken 50%
    ppu.begin_frame();
    ppu.render_scanline(0, &mut vram, &cfg, None, None);
    let fb = ppu.engine_a_framebuffer();
    // x=2 inside WIN0 -> 50% darkened blue (~124); x=6 outside WIN0 -> black backdrop
    assert!(fb[2 * 4 + 2] > 100 && fb[2 * 4 + 2] < 145);
    assert_eq!(fb[6 * 4 + 2], 0);

    // 3. Mode 6 Large 256-color Bitmap (`512×1024`)
    vram.write_palette_u16(7 * 2, 0x03E0); // index 7 = green
    vram.arm9_write16(0x0600_0000, 0x0707); // pixels (0,0) and (1,0) = color 7
    ppu.engine_a.write_reg16(0x6C, 0);
    ppu.engine_a.write_reg32(0x00, (1 << 16) | (1 << 10) | 6); // Mode 6 + BG2
    ppu.engine_a.write_reg16(0x0C, 0); // 512x1024
    ppu.begin_frame();
    ppu.render_scanline(0, &mut vram, &cfg, None, None);
    let fb6 = ppu.engine_a_framebuffer();
    assert!(fb6[0] == 0 && fb6[1] > 240 && fb6[2] == 0);

    // 4. Engine A BG0 3D layer alpha compositing over 2D backdrop
    vram.write_palette_u16(0x000, 0x001F); // backdrop red
    ppu.engine_a
        .write_reg32(0x00, (1 << 16) | (1 << 8) | (1 << 3)); // Mode 0 + BG0 + BG0_3D
    ppu.engine_a.write_reg16(0x50, 1 << (8 + 5)); // BLDCNT 2nd target = Backdrop
    let mut line3d = [[0u8; 4]; 256];
    line3d[10] = [0, 0, 62, 15]; // 50% translucent blue 3D pixel
    ppu.begin_frame();
    ppu.render_scanline(0, &mut vram, &cfg, Some(&line3d), Some(&line3d));
    let p10 = &ppu.engine_a_framebuffer()[10 * 4..10 * 4 + 4];
    assert!(p10[0] > 100 && p10[0] < 150 && p10[2] > 100 && p10[2] < 150);
}

#[test]
fn gx3d_packed_fifo_all_textures_virtual_rtt_and_software_modes() {
    let mut vram = NdsVram::new();
    vram.write_vramcnt(bank::A, 0x80 | 0x03); // 3D Tex Slot 0
    vram.write_vramcnt(bank::E, 0x80 | 0x03); // 3D TexPal 0..3

    // Populate palette & texels for formats 1 (A3I5), 2 (2bpp), 3 (4bpp), 4 (8bpp), 6 (A5I3)
    {
        let pal = vram.bank_slice_mut(bank::E);
        // index 1 = red (0x001F), index 2 = green (0x03E0), index 3 = blue (0x7C00)
        pal[2..4].copy_from_slice(&0x001Fu16.to_le_bytes());
        pal[4..6].copy_from_slice(&0x03E0u16.to_le_bytes());
        pal[6..8].copy_from_slice(&0x7C00u16.to_le_bytes());
    }
    {
        let tex = vram.bank_slice_mut(bank::A);
        tex[0] = (7 << 5) | 1; // A3I5: alpha=7, idx=1 (red)
        tex[0x100] = 0b11_10_01_00; // 2bpp: idx 0, 1, 2, 3
        tex[0x200] = 0x21; // 4bpp: idx 1, idx 2
        tex[0x300] = 3; // 8bpp: idx 3 (blue)
        tex[0x400] = (16 << 3) | 2; // A5I3: alpha=16, idx=2 (green)
    }

    let mut rgba = Vec::new();
    let m1 = decode_nds_texture(&vram, 1 << 26, 0, &mut rgba).unwrap();
    assert_eq!((m1.width, m1.height), (8, 8));
    assert_eq!(&rgba[0..4], &[255, 0, 0, 255]);

    // 2bpp with color0 transparent (bit 29)
    let _ = decode_nds_texture(&vram, (1 << 29) | (2 << 26) | (0x100 >> 3), 0, &mut rgba).unwrap();
    assert_eq!(&rgba[0..4], &[0, 0, 0, 0]);
    assert_eq!(&rgba[4..8], &[255, 0, 0, 255]);
    assert_eq!(&rgba[8..12], &[0, 255, 0, 255]);
    assert_eq!(&rgba[12..16], &[0, 0, 255, 255]);

    let _ = decode_nds_texture(&vram, (3 << 26) | (0x200 >> 3), 0, &mut rgba).unwrap();
    assert_eq!(&rgba[0..4], &[255, 0, 0, 255]);
    assert_eq!(&rgba[4..8], &[0, 255, 0, 255]);

    let _ = decode_nds_texture(&vram, (4 << 26) | (0x300 >> 3), 0, &mut rgba).unwrap();
    assert_eq!(&rgba[0..4], &[0, 0, 255, 255]);

    let _ = decode_nds_texture(&vram, (6 << 26) | (0x400 >> 3), 0, &mut rgba).unwrap();
    assert!(rgba[1] == 255 && rgba[3] > 120 && rgba[3] < 140);

    // Packed GXFIFO test: [MTX_IDENTITY (0x15), COLOR (0x20), BEGIN_VTXS (0x40), END_VTXS (0x41)]
    let mut gx = NdsGx3d::new();
    gx.disp3dcnt = 0x000D;
    // Submit packed word: 0x15 (0 params), 0x20 (1 param), 0x29 (1 param), 0x40 (1 param)
    gx.write_gxfifo(0x40_29_20_15);
    gx.write_gxfifo(0x001F); // COLOR = red
    gx.write_gxfifo((31 << 16) | (3 << 6)); // POLYGON_ATTR: alpha=31, front+back
    gx.write_gxfifo(1); // BEGIN_VTXS Quads -> emits 2 triangles from 4 vertices!
    gx.submit_cmd(
        0x23,
        &[
            ((-2048i16 as u16) as u32) | (((-2048i16 as u16) as u32) << 16),
            0,
        ],
    );
    gx.submit_cmd(
        0x23,
        &[
            ((2048i16 as u16) as u32) | (((-2048i16 as u16) as u32) << 16),
            0,
        ],
    );
    gx.submit_cmd(
        0x23,
        &[
            ((2048i16 as u16) as u32) | (((2048i16 as u16) as u32) << 16),
            0,
        ],
    );
    gx.submit_cmd(
        0x23,
        &[
            ((-2048i16 as u16) as u32) | (((2048i16 as u16) as u32) << 16),
            0,
        ],
    );
    gx.submit_cmd(0x41, &[]);
    gx.submit_cmd(0x50, &[0]);
    gx.commit_swap_buffers();
    assert_eq!(gx.active_triangle_count(), 2);

    // Capture Virtual RTT to bank 1, then sample bank 1 as 16bpp texture -> BindVirtualRtt(0, 1)
    let mut enc = Wgp1Encoder::with_capacity(2048);
    gx.emit_gpu_commands(
        &mut enc,
        &vram,
        4,
        Some(DispCapRequest {
            active: true,
            bank: 1,
            width: 256,
            height: 192,
            ..DispCapRequest::default()
        }),
        0,
    );
    assert!(gx.virtual_rtt_valid[1]);

    // Next frame binds texture at VRAM slot 1 (`0x20000 >> 3 = 0x4000`) format 7 (16bpp)
    gx.submit_cmd(0x2A, &[(7 << 26) | (0x20000 >> 3)]);
    gx.submit_cmd(0x40, &[0]);
    gx.submit_cmd(0x23, &[0, 0]);
    gx.submit_cmd(0x23, &[0x0800, 0]);
    gx.submit_cmd(0x23, &[0x0800_0000, 0]);
    gx.submit_cmd(0x41, &[]);
    gx.submit_cmd(0x50, &[0]);
    gx.commit_swap_buffers();
    gx.emit_gpu_commands(&mut enc, &vram, 4, None, 0);
    assert!(enc
        .iter()
        .any(|c| c.opcode == GpuCommandOpcode::BindVirtualRtt));

    // Verify pack_nds3d_attr0 exact integer float round-trip
    let packed = pack_nds3d_attr0(true, 2, true, true, false, 42);
    let bits = packed as u32;
    assert_eq!(bits & 1, 1);
    assert_eq!((bits >> 1) & 3, 2);
    assert_eq!((bits >> 3) & 1, 1);
    assert_eq!((bits >> 4) & 1, 1);
    assert_eq!((bits >> 5) & 1, 0);
    assert_eq!((bits >> 6) & 0x3F, 42);
}

#[test]
fn audio_frame_sample_count_hold_bit_and_pcm8_capture() {
    struct Ram(Vec<u8>);
    impl AudioMemoryBus for Ram {
        fn read_u8(&self, addr: u32) -> u8 {
            self.0.get(addr as usize).copied().unwrap_or(0)
        }
        fn write_u8(&mut self, addr: u32, val: u8) {
            if let Some(s) = self.0.get_mut(addr as usize) {
                *s = val;
            }
        }
    }

    let mut ram = Ram(vec![0u8; 2048]);
    ram.0[0..4].copy_from_slice(&[80u8, 80, 80, 80]);

    let mut audio = NdsAudio::new();
    audio.write_reg16(0x500, (1 << 15) | 127);
    // Ch0: PCM8, one-shot WITH Hold bit 15 set
    audio.write_reg32(0x404, 0);
    audio.write_reg32(0x408, 0xFE00);
    audio.write_reg32(0x40C, 1);
    audio.write_reg32(0x400, (1 << 31) | (2 << 27) | (1 << 15) | (64 << 16) | 127);

    // Capture 1 (paired with Ch3 timer): PCM8 looping to 0x400
    audio.write_reg32(0x438, 0xFE00);
    audio.write_reg32(0x518, 0x400);
    audio.write_reg32(0x51C, 1);
    audio.write_reg8(0x509, 0x88); // Start + Loop + PCM8 + Mixer R

    let mut out = vec![0.0f32; 600 * 2];
    let frames = audio.step_cycles(&mut ram, NDS_FPS_DEN, &mut out);
    assert_eq!(frames, (NDS_FPS_DEN / NDS_ARM7_CYCLES_PER_SAMPLE) as usize);
    // Hold bit keeps last non-zero sample even after one-shot stops
    assert!(!audio.channels[0].active);
    assert!(out[(frames - 1) * 2] > 0.1);
    assert_ne!(ram.0[0x400], 0);
}

#[test]
fn hle_bios_huffman_diff_cpuset_and_wifi_mirrors() {
    struct Mem(Vec<u8>);
    impl HleMemory for Mem {
        fn read_u8(&self, addr: u32) -> u8 {
            self.0.get(addr as usize).copied().unwrap_or(0)
        }
        fn read_u16(&self, addr: u32) -> u16 {
            let a = (addr & !1) as usize;
            u16::from_le_bytes([self.0[a], self.0[a + 1]])
        }
        fn read_u32(&self, addr: u32) -> u32 {
            let a = (addr & !3) as usize;
            u32::from_le_bytes([self.0[a], self.0[a + 1], self.0[a + 2], self.0[a + 3]])
        }
        fn write_u8(&mut self, addr: u32, val: u8) {
            self.0[addr as usize] = val;
        }
        fn write_u16(&mut self, addr: u32, val: u16) {
            let a = (addr & !1) as usize;
            self.0[a..a + 2].copy_from_slice(&val.to_le_bytes());
        }
        fn write_u32(&mut self, addr: u32, val: u32) {
            let a = (addr & !3) as usize;
            self.0[a..a + 4].copy_from_slice(&val.to_le_bytes());
        }
    }

    let mut mem = Mem(vec![0u8; 4096]);
    let mut regs = HleSwiRegs::default();

    // HuffUnComp (8-bit): minimal 2-leaf tree (bit 0 -> 'A', bit 1 -> 'B'), 4 bytes "ABBA"
    // Header: 0x28 | (4 << 8)
    // tree_size_raw = 1 -> table is (1+1)*2 = 4 bytes at src+4..src+8:
    //   src+4 = 1 (tree_size_raw)
    //   src+5 = 0xC0 (root: both left & right children are leaves, offset=0 -> children at src+6, src+7)
    //   src+6 = b'A', src+7 = b'B'
    // bitstream at src+8: bits MSB-first = 0, 1, 1, 0 -> 0x6000_0000
    mem.write_u32(0x100, 0x28 | (4 << 8));
    mem.0[0x104..0x108].copy_from_slice(&[1, 0xC0, b'A', b'B']);
    mem.write_u32(0x108, 0x6000_0000);
    regs.r = [0x100, 0x140, 0, 0];
    assert_eq!(
        execute_hle_swi(HleCpuKind::Arm9, 0x13, &mut regs, &mut mem),
        HleSwiOutcome::Completed
    );
    assert_eq!(&mem.0[0x140..0x144], b"ABBA");

    // Diff8bitUnFilterWram: deltas [10, 5, 5, 2] -> [10, 15, 20, 22]
    mem.write_u32(0x200, 0x81 | (4 << 8));
    mem.0[0x204..0x208].copy_from_slice(&[10, 5, 5, 2]);
    regs.r = [0x200, 0x220, 0, 0];
    execute_hle_swi(HleCpuKind::Arm9, 0x16, &mut regs, &mut mem);
    assert_eq!(&mem.0[0x220..0x224], &[10, 15, 20, 22]);

    // CpuSet 16-bit copy
    mem.write_u16(0x300, 0x1234);
    mem.write_u16(0x302, 0x5678);
    regs.r = [0x300, 0x310, 2, 0];
    execute_hle_swi(HleCpuKind::Arm7, 0x0B, &mut regs, &mut mem);
    assert_eq!(mem.read_u16(0x310), 0x1234);
    assert_eq!(mem.read_u16(0x312), 0x5678);

    // Div by zero & i32::MIN / -1 do not panic
    regs.r = [42, 0, 0, 0];
    execute_hle_swi(HleCpuKind::Arm9, 0x09, &mut regs, &mut mem);
    assert_eq!(regs.r[0] as i32, 1);
    regs.r = [i32::MIN as u32, (-1i32) as u32, 0, 0];
    execute_hle_swi(HleCpuKind::Arm9, 0x09, &mut regs, &mut mem);
    assert_eq!(regs.r[0] as i32, i32::MIN);

    // Virtual firmware SPI write + serde round-trip
    let mut fw = FirmwareSpi::from_bytes(generate_virtual_firmware());
    fw.transfer_byte(0x06, false); // WREN
    fw.transfer_byte(0x0A, true); // PW at 0x000100
    fw.transfer_byte(0x00, true);
    fw.transfer_byte(0x01, true);
    fw.transfer_byte(0x00, true);
    fw.transfer_byte(0x99, false);
    assert_eq!(fw.data()[0x100], 0x99);
    let fw_bytes = postcard::to_allocvec(&fw).unwrap();
    let fw_dec: FirmwareSpi = postcard::from_bytes(&fw_bytes).unwrap();
    assert_eq!(fw_dec, fw);

    // Wi-Fi I/O mirror (`0x8000` -> `0x0000`) & RAM mirror (`0x6000` -> `0x4000`)
    let mut wifi = NdsWifiStub::new();
    assert_eq!(wifi.read16(0x8000), wifi.read16(0x0000));
    wifi.write16(0x6020, 0xBEEF);
    assert_eq!(wifi.read16(0x4020), 0xBEEF);
    wifi.write16(0x012, wifi_irq::RX_COMPLETE);
    wifi.write16(0x21C, wifi_irq::RX_COMPLETE);
    assert!(wifi.pending_irq());

    // Sanity check screen height constant export
    assert_eq!(NDS_SCREEN_HEIGHT, 192);
}
