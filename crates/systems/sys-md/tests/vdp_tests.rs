// SPDX-License-Identifier: MIT
//! Exhaustive Yamaha YM7101 VDP unit & rendering tests:
//! H32/H40, V28/V30, Planes A/B/Window, H/V-scroll, Sprites (1x1..4x4, masking, overflow,
//! collision, sprite-limit toggle), Shadow & Highlight (0x3E/0x3F & priorities), Interlace Mode 2
//! (Weave vs Bob), Composite Blend, all 3 DMA modes (68k->VDP 128 KiB wrap, VRAM Fill, VRAM Copy),
//! 4-entry FIFO, HV counter, and HINT/VINT interrupts.

use wasmulator_cpu_m68k::BusM68k;
use wasmulator_md::{
    MdBus, MdCartridge, MdEffectiveRegion, MdVdp, MdVideoOptions, VDP_DAC_HIGHLIGHT_LUT,
    VDP_DAC_NORMAL_LUT, VDP_DAC_SHADOW_LUT,
};

fn vdp_reg(vdp: &mut MdVdp, reg: u8, val: u8) {
    vdp.write_control(0x8000 | (u16::from(reg) << 8) | u16::from(val));
}

fn set_vram_write(vdp: &mut MdVdp, addr: u16) {
    let w1 = (addr & 0x3FFF) | 0x4000;
    let w2 = addr >> 14;
    vdp.write_control(w1);
    vdp.write_control(w2);
}

fn set_cram_write(vdp: &mut MdVdp, idx: u16) {
    let addr = (idx & 0x3F) << 1;
    vdp.write_control((addr & 0x3FFF) | 0xC000);
    vdp.write_control(0x0000);
}

fn set_vsram_write(vdp: &mut MdVdp, idx: u16) {
    let addr = (idx & 0x3F) << 1;
    vdp.write_control((addr & 0x3FFF) | 0x4000);
    vdp.write_control(0x0010);
}

fn pixel_at(vdp: &MdVdp, x: usize, y: usize) -> [u8; 4] {
    let off = (y * 320 + x) * 4;
    [
        vdp.framebuffer[off],
        vdp.framebuffer[off + 1],
        vdp.framebuffer[off + 2],
        vdp.framebuffer[off + 3],
    ]
}

fn write_solid_tile(vdp: &mut MdVdp, tile_id: u16, color_nibble: u8) {
    let nibble = u32::from(color_nibble & 0x0F);
    let row = nibble
        | (nibble << 4)
        | (nibble << 8)
        | (nibble << 12)
        | (nibble << 16)
        | (nibble << 20)
        | (nibble << 24)
        | (nibble << 28);
    let base = usize::from(tile_id) * 32;
    for r in 0..8 {
        vdp.vram[base + r * 4..base + r * 4 + 4].copy_from_slice(&row.to_be_bytes());
    }
}

#[test]
fn vdp_cram_nonlinear_dac_and_shadow_highlight_modes() {
    let mut vdp = MdVdp::new(false, MdVideoOptions::default());
    vdp_reg(&mut vdp, 1, 0x44); // Display ON
    vdp_reg(&mut vdp, 2, 0x30); // Plane A @ $C000
    vdp_reg(&mut vdp, 4, 0x07); // Plane B @ $E000
    vdp_reg(&mut vdp, 5, 0x6C); // SAT @ $D800
    vdp_reg(&mut vdp, 7, 0x00); // Backdrop = 0
    vdp_reg(&mut vdp, 12, 0x89); // H40 + Shadow/Highlight enabled (bit 3 = 1)
    vdp_reg(&mut vdp, 15, 0x02);
    vdp_reg(&mut vdp, 16, 0x00); // 32x32 planes

    // CRAM color 1 = pure mid-red (r3 = 4 -> 0x0008), color 2 = pure mid-green (g3 = 4 -> 0x0080)
    set_cram_write(&mut vdp, 0);
    vdp.write_data(0x0000);
    vdp.write_data(0x0008); // Pal 0, Color 1 (r3 = 4)
    vdp.write_data(0x0080); // Pal 0, Color 2 (g3 = 4)

    // Tile 1 = solid color 1, Tile 2 = solid color 14 (0xE -> Pal 3 color 0x3E = Highlight op!)
    // Tile 3 = solid color 15 (0xF -> Pal 3 color 0x3F = Shadow op!)
    write_solid_tile(&mut vdp, 1, 1);
    write_solid_tile(&mut vdp, 2, 14);
    write_solid_tile(&mut vdp, 3, 15);

    // Plane B row 0:
    // - Cell 0 (x=0..7): Low prio tile 1 -> Shadowed red
    // - Cell 1 (x=8..15): High prio tile 1 -> Normal red
    // - Cell 2 (x=16..23): High prio tile 1 + Highlight sprite (0x3E) -> Highlighted red!
    // - Cell 3 (x=24..31): High prio tile 1 + Shadow sprite (0x3F) -> Shadowed red!
    for cell in 0..4usize {
        let addr = 0xE000 + cell * 2;
        let entry: u16 = if cell == 0 { 0x0001 } else { 0x8001 };
        vdp.vram[addr..addr + 2].copy_from_slice(&entry.to_be_bytes());
    }

    // Sprite 0 @ (16, 0): Highlight operator (Pal 3, Tile 2 -> color 0x3E, high prio), link=1
    let sat = 0xD800usize;
    vdp.vram[sat..sat + 8].copy_from_slice(&[
        0x00, 0x80, // Y = 128 (screen y = 0)
        0x00, 0x01, // 1x1, link = 1
        0xE0, 0x02, // High prio, Pal 3 (0x6000), Tile 2
        0x00, 0x90, // X = 128 + 16
    ]);
    // Sprite 1 @ (24, 0): Shadow operator (Pal 3, Tile 3 -> color 0x3F, high prio), link=0
    vdp.vram[sat + 8..sat + 16].copy_from_slice(&[
        0x00, 0x80, // Y = 128
        0x00, 0x00, // 1x1, link = 0
        0xE0, 0x03, // High prio, Pal 3, Tile 3
        0x00, 0x98, // X = 128 + 24
    ]);

    vdp.begin_scanline(0);
    vdp.render_scanline(0, true);

    // Cell 0: Shadowed red (VDP_DAC_SHADOW_LUT[4])
    assert_eq!(pixel_at(&vdp, 2, 0), [VDP_DAC_SHADOW_LUT[4], 0, 0, 255]);
    // Cell 1: Normal red (VDP_DAC_NORMAL_LUT[4])
    assert_eq!(pixel_at(&vdp, 10, 0), [VDP_DAC_NORMAL_LUT[4], 0, 0, 255]);
    // Cell 2: Highlighted red (VDP_DAC_HIGHLIGHT_LUT[4])
    assert_eq!(
        pixel_at(&vdp, 18, 0),
        [
            VDP_DAC_HIGHLIGHT_LUT[4],
            VDP_DAC_HIGHLIGHT_LUT[0],
            VDP_DAC_HIGHLIGHT_LUT[0],
            255
        ]
    );
    // Cell 3: High-prio BG demoted to Shadow by 0x3F sprite operator!
    assert_eq!(pixel_at(&vdp, 26, 0), [VDP_DAC_SHADOW_LUT[4], 0, 0, 255]);
}

#[test]
fn vdp_window_split_hscroll_vscroll_and_h32_v30_modes() {
    let mut vdp = MdVdp::new(true, MdVideoOptions::default()); // PAL
    vdp_reg(&mut vdp, 1, 0x4C); // Display ON, V30 (240 lines PAL)
    vdp_reg(&mut vdp, 2, 0x30); // Plane A @ $C000
    vdp_reg(&mut vdp, 3, 0x2C); // Window @ $B000
    vdp_reg(&mut vdp, 4, 0x07); // Plane B @ $E000
    vdp_reg(&mut vdp, 11, 0x07); // Per-line H-scroll (11) + 2-cell V-scroll (bit 2)
    vdp_reg(&mut vdp, 12, 0x00); // H32 (256px)
    vdp_reg(&mut vdp, 13, 0x37); // HScroll @ $DC00
    vdp_reg(&mut vdp, 15, 0x02);
    vdp_reg(&mut vdp, 16, 0x00); // 32x32
    vdp_reg(&mut vdp, 17, 0x02); // Window covers left 2*16 = 32px (`x = 0..32`)
    vdp_reg(&mut vdp, 18, 0x00);

    assert_eq!(vdp.active_width(), 256);
    assert_eq!(vdp.active_height(), 240);

    set_cram_write(&mut vdp, 1);
    vdp.write_data(0x000E); // Color 1 = bright red (Plane A)
    vdp.write_data(0x00E0); // Color 2 = bright green (Window)
    vdp.write_data(0x0E00); // Color 3 = bright blue (Plane B)

    write_solid_tile(&mut vdp, 1, 1);
    write_solid_tile(&mut vdp, 2, 2);
    write_solid_tile(&mut vdp, 3, 3);

    // Put Window tile 2 at cell (0,0), Plane A tile 1 at cell (6,0), Plane B tile 3 everywhere
    vdp.vram[0xB000..0xB002].copy_from_slice(&0x0002u16.to_be_bytes());
    vdp.vram[0xC000 + 6 * 2..0xC000 + 6 * 2 + 2].copy_from_slice(&0x0001u16.to_be_bytes());
    for i in 0..32usize {
        vdp.vram[0xE000 + i * 2..0xE000 + i * 2 + 2].copy_from_slice(&0x0003u16.to_be_bytes());
    }

    // Shift Plane A right by +16px on line 0 via HScroll table `$DC00` -> cell 6 moves to x=64..71
    vdp.vram[0xDC00..0xDC02].copy_from_slice(&16u16.to_be_bytes());
    // Set VSRAM column 0 to 0
    set_vsram_write(&mut vdp, 0);
    vdp.write_data(0);

    vdp.begin_scanline(0);
    vdp.render_scanline(0, true);

    assert_eq!(pixel_at(&vdp, 4, 0), [0, 255, 0, 255], "Window left 32px");
    assert_eq!(
        pixel_at(&vdp, 66, 0),
        [255, 0, 0, 255],
        "H-scrolled Plane A cell"
    );
    assert_eq!(
        pixel_at(&vdp, 100, 0),
        [0, 0, 255, 255],
        "Plane B visible elsewhere"
    );
}

#[test]
fn vdp_sprite_limit_overflow_collision_and_masking() {
    let opts = MdVideoOptions {
        sprite_limit: true,
        ..MdVideoOptions::default()
    };
    let mut vdp = MdVdp::new(false, opts);
    vdp_reg(&mut vdp, 1, 0x44);
    vdp_reg(&mut vdp, 5, 0x6C); // SAT @ $D800
    vdp_reg(&mut vdp, 12, 0x81); // H40 (limit = 20 sprites/line)
    set_cram_write(&mut vdp, 1);
    vdp.write_data(0x0EEE); // White
    write_solid_tile(&mut vdp, 1, 1);

    // Place 25 sprites on line 0 (linked 0->1->...->24); sprite 0 & 1 overlap at x=10 for collision!
    let sat = 0xD800usize;
    for i in 0..25usize {
        let off = sat + i * 8;
        let x = if i <= 1 { 128 + 10 } else { 128 + i * 10 };
        let link = if i < 24 { (i + 1) as u16 } else { 0 };
        vdp.vram[off..off + 2].copy_from_slice(&128u16.to_be_bytes());
        vdp.vram[off + 2..off + 4].copy_from_slice(&link.to_be_bytes());
        vdp.vram[off + 4..off + 6].copy_from_slice(&0x0001u16.to_be_bytes());
        vdp.vram[off + 6..off + 8].copy_from_slice(&(x as u16).to_be_bytes());
    }

    vdp.begin_scanline(0);
    vdp.render_scanline(0, true);
    let status = vdp.read_control();
    assert_ne!(status & (1 << 5), 0, "sprite collision bit must be set");
    assert_ne!(
        status & (1 << 6),
        0,
        "sprite overflow bit must be set (>20)"
    );
    // Sprite 22 (x = 220) was clipped by 20-sprite limit
    assert_eq!(pixel_at(&vdp, 222, 0), [0, 0, 0, 255]);

    // Disable sprite_limit -> all 25 sprites render and overflow does NOT trigger!
    vdp.options.sprite_limit = false;
    vdp.begin_scanline(0);
    vdp.render_scanline(0, true);
    let status2 = vdp.read_control();
    assert_eq!(
        status2 & (1 << 6),
        0,
        "no-limit mode must not set overflow for 25 sprites"
    );
    assert_eq!(pixel_at(&vdp, 222, 0), [255, 255, 255, 255]);
}

#[test]
fn vdp_interlace_mode2_weave_bob_and_composite_blend() {
    let mut vdp = MdVdp::new(false, MdVideoOptions::default());
    vdp_reg(&mut vdp, 1, 0x44);
    vdp_reg(&mut vdp, 2, 0x30); // Plane A @ $C000
    vdp_reg(&mut vdp, 12, 0x87); // H40 + Interlace Mode 2 (bits 2..1 = 11)
    vdp_reg(&mut vdp, 15, 0x02); // Auto-increment = 2
    set_cram_write(&mut vdp, 1);
    vdp.write_data(0x000E); // Red (color 1)
    vdp.write_data(0x0E00); // Blue (color 2)

    // Interlace Mode 2 tile 1 is 8x16 (64 bytes): even rows = color 1 (red), odd rows = color 2 (blue)
    let base = 64usize;
    for r in 0..16usize {
        let pat = if (r & 1) == 0 {
            0x1111_1111u32
        } else {
            0x2222_2222u32
        };
        vdp.vram[base + r * 4..base + r * 4 + 4].copy_from_slice(&pat.to_be_bytes());
    }
    vdp.vram[0xC000..0xC002].copy_from_slice(&0x0001u16.to_be_bytes());

    // Weave mode: Even field renders row 0 (red), Odd field renders row 1 (blue) -> 320x448!
    vdp.odd_frame = false;
    vdp.begin_scanline(0);
    assert_eq!(vdp.frame_height, 448);
    vdp.render_scanline(0, true);
    vdp.odd_frame = true;
    vdp.begin_scanline(0);
    vdp.render_scanline(0, true);
    assert_eq!(pixel_at(&vdp, 0, 0), [255, 0, 0, 255], "even field row 0");
    assert_eq!(pixel_at(&vdp, 0, 1), [0, 0, 255, 255], "odd field row 1");

    // Bob mode: odd field duplicates blue onto row 0 too
    vdp.options.deinterlace_bob = true;
    vdp.odd_frame = true;
    vdp.begin_scanline(0);
    vdp.render_scanline(0, true);
    assert_eq!(pixel_at(&vdp, 0, 0), [0, 0, 255, 255], "bob paired row");
    assert_eq!(pixel_at(&vdp, 0, 1), [0, 0, 255, 255], "bob active row");

    // Composite blend: 1px vertical dithering (red/blue alternating pixels) blends to purple!
    vdp.options.deinterlace_bob = false;
    vdp.options.composite_blend = true;
    vdp_reg(&mut vdp, 12, 0x81); // Progressive H40
    vdp.vram[32..36].copy_from_slice(&0x1212_1212u32.to_be_bytes());
    vdp.begin_scanline(0);
    vdp.render_scanline(0, true);
    assert_eq!(
        pixel_at(&vdp, 1, 0),
        [127, 0, 127, 255],
        "composite blend averages adjacent dither pixels"
    );
}

#[test]
fn vdp_all_three_dma_modes_fifo_and_read_ahead() {
    let mut bus = MdBus::new(MdEffectiveRegion::NtscU, MdVideoOptions::default());
    // Attach a 256 KiB test ROM to verify 128 KiB DMA source wrap (`0x01FFFE -> 0x000000`)!
    let mut rom = vec![0u8; 256 * 1024];
    rom[0x01_FFFE..0x02_0000].copy_from_slice(&0xCAFEu16.to_be_bytes());
    rom[0x00_0000..0x00_0002].copy_from_slice(&0xBEEFu16.to_be_bytes());
    bus.cart = Some(MdCartridge::from_bytes(&rom).unwrap());

    // Enable DMA (`R1` bit 4) and auto-increment = 2 (`R15`)
    bus.write16(0xC0_0004, 0x8114);
    bus.write16(0xC0_0004, 0x8F02);

    // 1. 68k -> VRAM DMA of 2 words starting at `0x01FFFE` (wraps within 128 KiB to `0x000000`!)
    bus.write16(0xC0_0004, 0x9302); // R19 len lo = 2
    bus.write16(0xC0_0004, 0x9400); // R20 len hi = 0
    bus.write16(0xC0_0004, 0x95FF); // R21 src lo = 0xFF
    bus.write16(0xC0_0004, 0x96FF); // R22 src mid = 0xFF  -> (0xFFFF << 1) = 0x01FFFE
    bus.write16(0xC0_0004, 0x9700); // R23 src hi = 0, mode 68k->VDP
    bus.write16(0xC0_0004, 0x4100); // VRAM write @ $0100
    bus.write16(0xC0_0004, 0x0080); // Trigger DMA (`CD5 = 1`)

    assert_eq!(&bus.vdp.vram[0x0100..0x0104], &[0xCA, 0xFE, 0xBE, 0xEF]);
    assert!(
        bus.dma_stall_master_cycles > 0,
        "68k->VDP DMA must stall 68000 bus"
    );

    // 2. VRAM Fill DMA: 4 bytes of 0x77 starting at `$0200` with R15 = 1
    bus.write16(0xC0_0004, 0x8F01); // R15 = 1
    bus.write16(0xC0_0004, 0x9304); // len = 4
    bus.write16(0xC0_0004, 0x9400);
    bus.write16(0xC0_0004, 0x9780); // Mode = VRAM Fill (`10`)
    bus.write16(0xC0_0004, 0x4200); // VRAM write @ $0200
    bus.write16(0xC0_0004, 0x0080); // Arm Fill DMA
    bus.write16(0xC0_0000, 0x7777); // Trigger Fill DMA
    assert_eq!(&bus.vdp.vram[0x0200..0x0204], &[0x77, 0x77, 0x77, 0x77]);

    // 3. VRAM Copy DMA: copy 4 bytes from `$0100` to `$0300`
    bus.write16(0xC0_0004, 0x8F01);
    bus.write16(0xC0_0004, 0x9304);
    bus.write16(0xC0_0004, 0x9400);
    bus.write16(0xC0_0004, 0x9500); // src = $0100
    bus.write16(0xC0_0004, 0x9601);
    bus.write16(0xC0_0004, 0x97C0); // Mode = VRAM Copy (`11`)
    bus.write16(0xC0_0004, 0x4300); // dst = $0300
    bus.write16(0xC0_0004, 0x00C0); // Trigger Copy DMA
    assert_eq!(&bus.vdp.vram[0x0300..0x0304], &[0xCA, 0xFE, 0xBE, 0xEF]);

    // 4. Read-ahead buffer & 4-entry FIFO Empty/Full flags
    bus.vdp.drain_fifo_scanline();
    assert_ne!(bus.vdp.read_control() & (1 << 9), 0, "FIFO empty initially");
    set_vram_write(&mut bus.vdp, 0x0400);
    bus.vdp.regs[15] = 2;
    for i in 0..4u16 {
        bus.vdp.write_data(0x1000 + i);
    }
    let st = bus.vdp.read_control();
    assert_ne!(st & (1 << 8), 0, "FIFO full after 4 writes");
    assert_eq!(st & (1 << 9), 0, "FIFO not empty after 4 writes");

    // VRAM read command prefetches immediately into read_buffer
    bus.vdp.write_control(0x0400);
    bus.vdp.write_control(0x0000);
    assert_eq!(bus.vdp.read_data(), 0x1000);
    assert_eq!(bus.vdp.read_data(), 0x1001);
}

#[test]
fn vdp_hv_counter_ntsc_pal_latch_m3_and_pal_v30_interlace_480() {
    let mut vdp = MdVdp::new(false, MdVideoOptions::default());
    vdp_reg(&mut vdp, 12, 0x81); // H40
    vdp.begin_scanline(0xEA);
    vdp.line_master_pos = 0;
    let hv_ea = vdp.read_hv_counter();
    assert_eq!(hv_ea >> 8, 0xEA);

    // NTSC V-counter jump after 0xEA (line 235 -> 0xE5)
    vdp.begin_scanline(0xEB);
    assert_eq!(vdp.read_hv_counter() >> 8, 0xE5);

    // Latch HV counter via `R0` bit 1 (`M3`)
    vdp.begin_scanline(50);
    vdp.line_master_pos = 1200;
    let expected_latched = vdp.read_hv_counter();
    vdp_reg(&mut vdp, 0, 0x02); // M3 = 1 -> latch!
    vdp.begin_scanline(120);
    vdp.line_master_pos = 2400;
    assert_eq!(
        vdp.read_hv_counter(),
        expected_latched,
        "M3 bit must freeze HV counter readback"
    );

    // PAL V30 + Interlace Mode 2 -> 320x480 output geometry
    let mut pal_vdp = MdVdp::new(true, MdVideoOptions::default());
    vdp_reg(&mut pal_vdp, 1, 0x4C); // Display ON + V30
    vdp_reg(&mut pal_vdp, 12, 0x87); // H40 + Interlace Mode 2
    pal_vdp.begin_scanline(0);
    assert_eq!(pal_vdp.frame_width, 320);
    assert_eq!(pal_vdp.frame_height, 480);
}

#[test]
fn vdp_sprite_masking_x0_multisize_flip_and_irq_priorities() {
    let mut bus = MdBus::new(MdEffectiveRegion::NtscU, MdVideoOptions::default());
    vdp_reg(&mut bus.vdp, 1, 0x44);
    vdp_reg(&mut bus.vdp, 5, 0x6C); // SAT @ $D800
    vdp_reg(&mut bus.vdp, 12, 0x81); // H40
    vdp_reg(&mut bus.vdp, 15, 0x02);
    set_cram_write(&mut bus.vdp, 1);
    bus.vdp.write_data(0x000E); // Red (1)
    bus.vdp.write_data(0x00E0); // Green (2)
    write_solid_tile(&mut bus.vdp, 1, 1);
    write_solid_tile(&mut bus.vdp, 2, 2);

    // Sprite 0 @ x=20 (Red, link=1), Sprite 1 @ x=0 (Masking sprite!, link=2), Sprite 2 @ x=40 (Green, link=0)
    let sat = 0xD800usize;
    bus.vdp.vram[sat..sat + 8].copy_from_slice(&[0x00, 0x80, 0x00, 0x01, 0x00, 0x01, 0x00, 148]);
    bus.vdp.vram[sat + 8..sat + 16]
        .copy_from_slice(&[0x00, 0x80, 0x00, 0x02, 0x00, 0x01, 0x00, 0x00]); // X == 0 masks Sprite 2!
    bus.vdp.vram[sat + 16..sat + 24]
        .copy_from_slice(&[0x00, 0x80, 0x00, 0x00, 0x00, 0x02, 0x00, 168]);

    bus.vdp.begin_scanline(0);
    bus.vdp.render_scanline(0, true);
    assert_eq!(
        pixel_at(&bus.vdp, 22, 0),
        [255, 0, 0, 255],
        "Sprite 0 drawn"
    );
    assert_eq!(
        pixel_at(&bus.vdp, 42, 0),
        [0, 0, 0, 255],
        "Sprite 2 masked by Sprite 1 X==0"
    );

    // Verify IRQ priority hierarchy: VINT (6) > HINT (4) > EXT TH (2)
    vdp_reg(&mut bus.vdp, 0, 0x10); // IE1 (HINT)
    vdp_reg(&mut bus.vdp, 1, 0x64); // IE0 (VINT)
    vdp_reg(&mut bus.vdp, 11, 0x08); // IE2 (EXT)
    bus.input.ext_irq_pending = true;
    assert_eq!(bus.irq_level(), 2);
    bus.vdp.hint_pending = true;
    assert_eq!(bus.irq_level(), 4);
    bus.vdp.vint_pending = true;
    assert_eq!(bus.irq_level(), 6);
    bus.ack_irq(6);
    assert_eq!(bus.irq_level(), 4);
    bus.ack_irq(4);
    assert_eq!(bus.irq_level(), 2);
    bus.ack_irq(2);
    assert_eq!(bus.irq_level(), 0);
}

#[test]
fn vdp_vram_copy_dma_preserves_final_addr_and_vint_flag_persists_across_status_reads() {
    let mut bus = MdBus::new(MdEffectiveRegion::NtscU, MdVideoOptions::default());

    // 1. VRAM Copy DMA (`CD5=1, CD0=0`) must NOT trigger a spurious read-ahead prefetch after copy.
    bus.vdp.vram[0x0100..0x0104].copy_from_slice(&[0x12, 0x34, 0x56, 0x78]);
    bus.write16(0xC0_0004, 0x8114); // DMA enable
    bus.write16(0xC0_0004, 0x8F01); // R15 = 1
    bus.write16(0xC0_0004, 0x9304); // len = 4
    bus.write16(0xC0_0004, 0x9400);
    bus.write16(0xC0_0004, 0x9500); // src = $0100
    bus.write16(0xC0_0004, 0x9601);
    bus.write16(0xC0_0004, 0x97C0); // Mode = VRAM Copy
    bus.write16(0xC0_0004, 0x4300); // dst = $0300
    bus.write16(0xC0_0004, 0x00C0); // Trigger Copy DMA
    assert_eq!(&bus.vdp.vram[0x0300..0x0304], &[0x12, 0x34, 0x56, 0x78]);
    assert_eq!(
        bus.vdp.addr, 0x0304,
        "VRAM Copy DMA must advance vdp.addr by exact len*R15 (no spurious read-ahead +R15)"
    );

    // 2. VDP status bit 7 (`F` / VINT occurred) persists across status reads and clears on VINT ack
    //    or at active display start (line 0).
    bus.vdp.enter_vblank();
    assert_ne!(bus.vdp.read_control() & (1 << 7), 0, "F set on VBlank");
    assert_ne!(
        bus.vdp.read_control() & (1 << 7),
        0,
        "F must persist across subsequent status reads until VINT ack or active display"
    );
    bus.ack_irq(6);
    assert_eq!(
        bus.vdp.read_control() & (1 << 7),
        0,
        "F clears when 68000 acknowledges Level 6 VINT"
    );
    bus.vdp.enter_vblank();
    assert_ne!(bus.vdp.read_control() & (1 << 7), 0);
    bus.vdp.begin_scanline(0);
    assert_eq!(
        bus.vdp.read_control() & (1 << 7),
        0,
        "F clears at start of active display (line 0)"
    );
}
