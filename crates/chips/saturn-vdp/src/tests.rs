// SPDX-License-Identifier: MIT
//! Comprehensive unit test suite for Sega Saturn VDP1, VDP2, 8-level Priority Compositor,
//! locked `WGP1` `SHADER_SATURN_VDP1` (`48B` vertex / `64B` Slot 0 / Virtual RTT) emitter,
//! and `serde` serialization round-trips.

use alloc::vec::Vec;

use wasmulator_core_api::{
    GpuCommandBuffer, GpuCommandOpcode, InterlaceField, OwnedFramebuffer, ShaderPipelineId,
};

use crate::*;

/// Helper: writes a 16-word VDP1 command at byte `addr` in VDP1 VRAM.
fn write_vdp1_cmd(vdp1: &mut Vdp1, addr: u32, words: [u16; 16]) {
    vdp1.vram_write_words(addr, &words);
}

/// Helper: writes a 4-corner Gouraud table into VDP1 VRAM at `addr` (8-byte aligned).
fn write_gouraud_table(vdp1: &mut Vdp1, addr: u32, corners: [u16; 4]) {
    vdp1.vram_write_words(addr, &corners);
}

/// Helper: sets VDP2 to active `320×224` progressive display with RGB+Palette sprites enabled
/// and Sprite priority register 0 set to `sp_pri`.
fn setup_basic_vdp2(vdp: &mut SaturnVdp, sp_pri: u8) {
    vdp.vdp2.reg_write_u16(vdp2_reg::TVMD, 0x8000); // DISP=1, 320x224 progressive
    vdp.vdp2.reg_write_u16(vdp2_reg::SPCTL, 0x0020); // SPCLMD=1 (RGB + Palette), SPTYPE=0
    vdp.vdp2.reg_write_u16(vdp2_reg::PRISA, sp_pri as u16);
    vdp.vdp1.regs.ewdr = 0x0000;
    vdp.vdp1.regs.ewlr = 0x0000;
    vdp.vdp1.regs.ewrr = (40 << 9) | 223; // 320x224 erase rect
}

/// Helper: sets up an identity or custom Rotation Parameter Table in VDP2 VRAM at `base`.
#[allow(clippy::too_many_arguments)]
fn write_rot_table(
    vdp2: &mut Vdp2,
    base: u32,
    xst: f32,
    yst: f32,
    dxst: f32,
    dyst: f32,
    dx: f32,
    dy: f32,
    mat: [f32; 6],
    kx: f32,
    ky: f32,
    kast: f32,
    dkast: f32,
    dkax: f32,
) {
    let wfp = |v: &mut Vdp2, off: u32, f: f32| {
        let fixed = (f * 65536.0) as i32 as u32;
        v.vram_write_u32(base + off, fixed);
    };
    wfp(vdp2, 0x00, xst);
    wfp(vdp2, 0x04, yst);
    wfp(vdp2, 0x08, 0.0);
    wfp(vdp2, 0x0C, dxst);
    wfp(vdp2, 0x10, dyst);
    wfp(vdp2, 0x14, dx);
    wfp(vdp2, 0x18, dy);
    wfp(vdp2, 0x1C, mat[0]);
    wfp(vdp2, 0x20, mat[1]);
    wfp(vdp2, 0x24, mat[2]);
    wfp(vdp2, 0x28, mat[3]);
    wfp(vdp2, 0x2C, mat[4]);
    wfp(vdp2, 0x30, mat[5]);
    // Px, Py, Pz, Cx, Cy, Cz = 0
    for off in [0x34u32, 0x36, 0x38, 0x3C, 0x3E, 0x40] {
        vdp2.vram_write_u16(base + off, 0);
    }
    wfp(vdp2, 0x44, 0.0); // Mx
    wfp(vdp2, 0x48, 0.0); // My
    wfp(vdp2, 0x4C, kx);
    wfp(vdp2, 0x50, ky);
    wfp(vdp2, 0x54, kast);
    wfp(vdp2, 0x58, dkast);
    wfp(vdp2, 0x5C, dkax);
}

#[test]
fn vdp1_distorted_quad_gouraud_and_projective_uv() {
    let mut vdp = SaturnVdp::new();
    setup_basic_vdp2(&mut vdp, 5);

    // 8×8 RGB555 texture at VRAM 0x1000: solid mid-gray (16, 16, 16) with MSB=1.
    let base_px = encode_saturn_rgb555(16, 16, 16, true);
    for i in 0..(8 * 8) {
        vdp.vdp1.vram_write_u16(0x1000 + (i as u32) * 2, base_px);
    }
    // Gouraud table at 0x2000: A=(31,16,16) [+15 R], B=(16,31,16) [+15 G], C=(16,16,31) [+15 B], D=(0,0,0) [-16 all]
    write_gouraud_table(
        &mut vdp.vdp1,
        0x2000,
        [
            encode_saturn_rgb555(31, 16, 16, false),
            encode_saturn_rgb555(16, 31, 16, false),
            encode_saturn_rgb555(16, 16, 31, false),
            encode_saturn_rgb555(0, 0, 0, false),
        ],
    );

    // Command 0: System clip (319, 223)
    write_vdp1_cmd(&mut vdp.vdp1, 0x0000, vdp1_cmd_system_clip(319, 223));
    // Command 1: Distorted sprite (COMM=2), CM=5 (RGB555), CC=4 (Gouraud) -> CMDPMOD = (5<<3)|4 = 0x002C
    // Trapezoid: A=(40,20), B=(60,20), C=(80,60), D=(20,60)
    write_vdp1_cmd(
        &mut vdp.vdp1,
        0x0020,
        [
            0x0002,       // Distorted sprite
            0x0000,       // CMDLINK
            0x002C,       // CM=5 (RGB555), CC=4 (Gouraud)
            0x0000,       // CMDCOLR
            0x1000 >> 3,  // CMDSRCA
            (1 << 8) | 8, // 8x8
            40,
            20, // A
            60,
            20, // B
            80,
            60, // C
            20,
            60,          // D
            0x2000 >> 3, // CMDGRDA
            0,
        ],
    );
    write_vdp1_cmd(&mut vdp.vdp1, 0x0040, vdp1_cmd_end());

    vdp.vdp1_reg_write_u16(vdp1_reg::PTMR, 1);
    assert!(vdp.vdp1.take_draw_end_irq());
    assert_eq!(vdp.vdp1_reg_read_u16(vdp1_reg::EDSR) & 2, 2);

    // Check top-left corner A=(40,20): base (16,16,16) + (+15,0,0) = (31,16,16)
    let px_a = vdp.vdp1.read_draw_pixel(40, 20);
    assert_eq!(px_a & 0x8000, 0x8000);
    assert_eq!(px_a & 0x1F, 31);
    // Check bottom-left corner D=(20,60): base (16,16,16) + (-16,-16,-16) = (0,0,0)
    let px_d = vdp.vdp1.read_draw_pixel(20, 60);
    assert_eq!(px_d & 0x8000, 0x8000);
    assert_eq!(px_d & 0x7FFF, 0);
    // Check trapezoid exterior pixel (25, 22) untouched
    assert_eq!(vdp.vdp1.read_draw_pixel(25, 22), 0);

    // Verify exact projective homography q_persp on the trapezoid!
    let snap = vdp.vdp1.active_captured_frame();
    assert_eq!(snap.primitives.len(), 1);
    let q = snap.primitives[0].q_persp;
    // Top edge width 20, bottom edge width 60 => q_bottom / q_top == 3.0!
    assert!((q[2] / q[0] - 3.0).abs() < 1e-4, "expected q2/q0=3, got {q:?}");
    assert!((q[3] / q[1] - 3.0).abs() < 1e-4, "expected q3/q1=3, got {q:?}");
}

#[test]
fn vdp1_polygon_polyline_line_clipping_and_call_return() {
    let mut vdp = SaturnVdp::new();
    setup_basic_vdp2(&mut vdp, 4);

    let red = encode_saturn_rgb555(31, 0, 0, true);
    let green = encode_saturn_rgb555(0, 31, 0, true);
    let blue = encode_saturn_rgb555(0, 0, 31, true);

    // 0x0000: System clip (319, 223)
    write_vdp1_cmd(&mut vdp.vdp1, 0x0000, vdp1_cmd_system_clip(319, 223));
    // 0x0020: User clip [10..=30, 10..=30]
    write_vdp1_cmd(&mut vdp.vdp1, 0x0020, vdp1_cmd_user_clip(10, 10, 30, 30));
    // 0x0040: Local coordinate (+5, +5)
    write_vdp1_cmd(&mut vdp.vdp1, 0x0040, vdp1_cmd_local_coord(5, 5));
    // 0x0060: CALL subroutine at 0x0200 (JP = 2 => 0x2000, Skip+Call = 0x6000)
    write_vdp1_cmd(
        &mut vdp.vdp1,
        0x0060,
        [0x6000, 0x0200 >> 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    );
    // 0x0080: Polyline (COMM=5) in blue around (50,50)-(60,50)-(60,60)-(50,60) + local (5,5)
    write_vdp1_cmd(
        &mut vdp.vdp1,
        0x0080,
        [0x0005, 0, 0x0000, blue, 0, 0, 50, 50, 60, 50, 60, 60, 50, 60, 0, 0],
    );
    // 0x00A0: Line (COMM=6) in green from (70,10) to (80,10) + local (5,5) => (75,15)..(85,15)
    write_vdp1_cmd(
        &mut vdp.vdp1,
        0x00A0,
        [0x0006, 0, 0x0000, green, 0, 0, 70, 10, 80, 10, 0, 0, 0, 0, 0, 0],
    );
    // 0x00C0: End
    write_vdp1_cmd(&mut vdp.vdp1, 0x00C0, vdp1_cmd_end());

    // Subroutine at 0x0200: Non-textured red polygon clipped INSIDE user clip [10..=30, 10..=30]
    // Verts (0,0)..(40,40) + local (5,5) = (5,5)..(45,45), CLIP=1, CMOD=0 (0x0400)
    // JP = 3 (Return => 0x3000) | COMM=4 => 0x3004
    write_vdp1_cmd(
        &mut vdp.vdp1,
        0x0200,
        [0x3004, 0, 0x0400, red, 0, 0, 0, 0, 40, 0, 40, 40, 0, 40, 0, 0],
    );

    vdp.vdp1_reg_write_u16(vdp1_reg::PTMR, 1);

    // Polygon inside user clip drawn, outside clipped!
    assert_eq!(vdp.vdp1.read_draw_pixel(20, 20), red);
    assert_eq!(vdp.vdp1.read_draw_pixel(8, 8), 0);
    assert_eq!(vdp.vdp1.read_draw_pixel(35, 35), 0);

    // Polyline edge (55..=65, 55) drawn in blue, interior (60, 60) empty!
    assert_eq!(vdp.vdp1.read_draw_pixel(60, 55), blue);
    assert_eq!(vdp.vdp1.read_draw_pixel(60, 60), 0);

    // Line (75..=85, 15) drawn in green!
    assert_eq!(vdp.vdp1.read_draw_pixel(80, 15), green);
    assert_eq!(vdp.vdp1.read_draw_pixel(80, 16), 0);

    // Verify user clip OUTSIDE (CMOD=1 => 0x0600)
    write_vdp1_cmd(
        &mut vdp.vdp1,
        0x0200,
        [0x3004, 0, 0x0600, green, 0, 0, 0, 0, 40, 0, 40, 40, 0, 40, 0, 0],
    );
    vdp.vdp1.erase_draw_fb();
    vdp.vdp1_reg_write_u16(vdp1_reg::PTMR, 1);
    assert_eq!(vdp.vdp1.read_draw_pixel(20, 20), 0); // inside user clip suppressed!
    assert_eq!(vdp.vdp1.read_draw_pixel(8, 8), green); // outside user clip drawn!
}

#[test]
fn vdp1_mesh_checkerboard_vs_smooth_and_color_modes_end_code() {
    let mut vdp = SaturnVdp::new();
    setup_basic_vdp2(&mut vdp, 5);

    let bg_col = encode_saturn_rgb555(20, 20, 20, true);
    let fg_col = encode_saturn_rgb555(0, 30, 0, true);

    // First draw solid background quad (0..=15, 0..=15), then mesh quad on top.
    write_vdp1_cmd(&mut vdp.vdp1, 0x0000, vdp1_cmd_system_clip(319, 223));
    write_vdp1_cmd(
        &mut vdp.vdp1,
        0x0020,
        [0x0004, 0, 0x0000, bg_col, 0, 0, 0, 0, 15, 0, 15, 15, 0, 15, 0, 0],
    );
    write_vdp1_cmd(
        &mut vdp.vdp1,
        0x0040,
        [0x0004, 0, 0x0100, fg_col, 0, 0, 0, 0, 15, 0, 15, 15, 0, 15, 0, 0], // MESH=1
    );
    write_vdp1_cmd(&mut vdp.vdp1, 0x0060, vdp1_cmd_end());

    // 1) Authentic checkerboard dither (mesh_smooth_alpha = false)
    vdp.video_cfg.mesh_smooth_alpha = false;
    vdp.vdp1_reg_write_u16(vdp1_reg::PTMR, 1);
    assert_eq!(vdp.vdp1.read_draw_pixel(4, 4), fg_col); // (4+4)%2 == 0 -> drawn
    assert_eq!(vdp.vdp1.read_draw_pixel(5, 4), bg_col); // (5+4)%2 == 1 -> skipped!

    // 2) Smooth alpha toggle (mesh_smooth_alpha = true) -> blends 50/50 at BOTH even & odd pixels!
    vdp.video_cfg.mesh_smooth_alpha = true;
    vdp.vdp1.erase_draw_fb();
    vdp.vdp1_reg_write_u16(vdp1_reg::PTMR, 1);
    let expected_blend = rgb555_half_blend(fg_col, bg_col);
    assert_eq!(vdp.vdp1.read_draw_pixel(4, 4), expected_blend);
    assert_eq!(vdp.vdp1.read_draw_pixel(5, 4), expected_blend);

    // 3) 4bpp Color LUT mode (CM=1) + two-End-Code row termination (ECD=0)
    // LUT at 0x3000: entry 1 = fg_col, entry 2 = bg_col
    vdp.vdp1.vram_write_u16(0x3000 + 2, fg_col);
    vdp.vdp1.vram_write_u16(0x3000 + 4, bg_col);
    // 8×1 4bpp pattern at 0x3100: [1, F(1st end), 2, F(2nd end), 1, 1, 1, 1]
    vdp.vdp1.vram_write_u8(0x3100, 0x1F);
    vdp.vdp1.vram_write_u8(0x3101, 0x2F);
    vdp.vdp1.vram_write_u8(0x3102, 0x11);
    vdp.vdp1.vram_write_u8(0x3103, 0x11);

    vdp.vdp1.erase_draw_fb();
    write_vdp1_cmd(&mut vdp.vdp1, 0x0000, vdp1_cmd_system_clip(319, 223));
    write_vdp1_cmd(
        &mut vdp.vdp1,
        0x0020,
        [
            0x0000,       // Normal sprite
            0,
            0x0008,       // CM=1 (CLUT), ECD=0, SPD=0
            0x3000 >> 3,  // LUT addr
            0x3100 >> 3,  // Char addr
            (1 << 8) | 1, // 8x1
            10,
            10,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        ],
    );
    write_vdp1_cmd(&mut vdp.vdp1, 0x0040, vdp1_cmd_end());
    vdp.vdp1_reg_write_u16(vdp1_reg::PTMR, 1);

    assert_eq!(vdp.vdp1.read_draw_pixel(10, 10), fg_col); // nib 0 = 1
    assert_eq!(vdp.vdp1.read_draw_pixel(11, 10), 0); // nib 1 = 1st end code -> skipped
    assert_eq!(vdp.vdp1.read_draw_pixel(12, 10), bg_col); // nib 2 = 2 -> drawn!
    assert_eq!(vdp.vdp1.read_draw_pixel(13, 10), 0); // nib 3 = 2nd end code -> terminates row!
    assert_eq!(vdp.vdp1.read_draw_pixel(14, 10), 0); // nib 4..7 aborted after 2nd end code!
}

#[test]
fn vdp1_double_buffer_swap_and_wgp1_snapshot_survives_vram_overwrite() {
    let mut vdp = SaturnVdp::new();
    setup_basic_vdp2(&mut vdp, 5);

    let cyan = encode_saturn_rgb555(0, 31, 31, true);
    write_vdp1_cmd(&mut vdp.vdp1, 0x0000, vdp1_cmd_system_clip(319, 223));
    write_vdp1_cmd(
        &mut vdp.vdp1,
        0x0020,
        [0x0004, 0, 0, cyan, 0, 0, 10, 10, 30, 10, 30, 30, 10, 30, 0, 0],
    );
    write_vdp1_cmd(&mut vdp.vdp1, 0x0040, vdp1_cmd_end());

    // Draw into draw_fb, then swap so it moves to display_fb + captured_display.
    vdp.vdp1_reg_write_u16(vdp1_reg::PTMR, 1);
    let fb_before = vdp.vdp1.draw_fb_idx;
    vdp.vdp1_swap_framebuffers();
    assert_ne!(vdp.vdp1.draw_fb_idx, fb_before);
    // Old CEF shifted to BEF (bit 0)
    assert_eq!(vdp.vdp1_reg_read_u16(vdp1_reg::EDSR), 0x0001);
    // Display FB holds the cyan quad; newly active Draw FB was erased!
    assert_eq!(vdp.vdp1.read_display_pixel(20, 20), cyan);
    assert_eq!(vdp.vdp1.read_draw_pixel(20, 20), 0);

    // Guest immediately overwrites command table at 0x0000 with an empty END command!
    write_vdp1_cmd(&mut vdp.vdp1, 0x0000, vdp1_cmd_end());

    // WGP1 emission MUST still contain the snapshotted cyan polygon in Pass 0!
    let mut cmd_buf = GpuCommandBuffer::with_capacity(4096);
    vdp.emit_gpu_commands(&mut cmd_buf, ShaderPipelineId::Present2D);

    let draw_calls: usize = cmd_buf
        .iter()
        .filter(|c| c.opcode == GpuCommandOpcode::DrawIndexed)
        .count();
    // Pass 0 has 1 VDP1 quad draw + Pass 1 has VDP2 back + VDP1 Virtual RTT blit = >= 3 draws!
    assert!(
        draw_calls >= 3,
        "snapshot must survive VRAM overwrite; saw only {draw_calls} draws"
    );
}

#[test]
fn vdp2_dynamic_resolutions_and_bob_weave_deinterlace() {
    let mut vdp = SaturnVdp::new();

    // 320x224
    vdp.vdp2.reg_write_u16(vdp2_reg::TVMD, 0x8000);
    assert_eq!(vdp.vdp2.display_dimensions(), (320, 224));
    assert_eq!(vdp.vdp2.interlace_field(), InterlaceField::Progressive);

    // 352x240
    vdp.vdp2.reg_write_u16(vdp2_reg::TVMD, 0x8011);
    assert_eq!(vdp.vdp2.display_dimensions(), (352, 240));

    // Hi-res 640x448 double-density interlaced NTSC
    vdp.vdp2.reg_write_u16(vdp2_reg::TVMD, 0x80C2);
    assert_eq!(vdp.vdp2.display_dimensions(), (640, 448));

    // Hi-res 704x512 double-density interlaced PAL
    vdp.set_pal(true);
    vdp.vdp2.reg_write_u16(vdp2_reg::TVMD, 0x80E3);
    assert_eq!(vdp.vdp2.display_dimensions(), (704, 512));

    // Verify Bob vs Weave deinterlace on a per-line alternating back screen in 320x448 interlaced.
    vdp.set_pal(false);
    vdp.vdp2.reg_write_u16(vdp2_reg::TVMD, 0x80C0); // 320x448 double-density interlace
    vdp.vdp2.reg_write_u16(vdp2_reg::BKTAU, 0x8000); // Per-line back screen at VRAM 0x0
    vdp.vdp2.reg_write_u16(vdp2_reg::BKTAL, 0x0000);
    let red = encode_saturn_rgb555(31, 0, 0, true);
    let blue = encode_saturn_rgb555(0, 0, 31, true);
    for y in 0..448u32 {
        vdp.vdp2
            .vram_write_u16(y * 2, if (y & 1) == 0 { red } else { blue });
    }

    // Bob on even field: both row 0 and row 1 sample even line (red).
    vdp.video_cfg.deinterlace = DeinterlaceMode::Bob;
    vdp.vdp2.odd_field = false;
    let out_bob = vdp.render_frame();
    assert_eq!(out_bob.height, 448);
    assert_eq!(&out_bob.rgba[0..4], &[255, 0, 0, 255]);
    assert_eq!(&out_bob.rgba[320 * 4..320 * 4 + 4], &[255, 0, 0, 255]);

    // Weave across even then odd field: row 0 retains even (red), row 1 updates to odd (blue)!
    vdp.video_cfg.deinterlace = DeinterlaceMode::Weave;
    vdp.vdp2.odd_field = false;
    let _ = vdp.render_frame();
    vdp.vdp2.odd_field = true;
    let out_weave = vdp.render_frame();
    assert_eq!(&out_weave.rgba[0..4], &[255, 0, 0, 255]);
    assert_eq!(&out_weave.rgba[320 * 4..320 * 4 + 4], &[0, 0, 255, 255]);
}

#[test]
fn vdp2_nbg_cell_bitmap_line_scroll_zoom_and_mosaic() {
    let mut vdp = SaturnVdp::new();
    vdp.vdp2.reg_write_u16(vdp2_reg::TVMD, 0x8000); // 320x224
    vdp.vdp2.reg_write_u16(vdp2_reg::BGON, 0x0003); // NBG0 + NBG1 enabled
    vdp.vdp2.reg_write_u16(vdp2_reg::PRINA, 0x0305); // NBG0 pri=5, NBG1 pri=3

    // CRAM Mode 1 (2048 RGB555): index 1 = red, index 2 = green, index 3 = blue
    vdp.vdp2.reg_write_u16(vdp2_reg::RAMCTL, 0x1000);
    vdp.vdp2.cram_write_u16(2, encode_saturn_rgb555(31, 0, 0, false));
    vdp.vdp2.cram_write_u16(4, encode_saturn_rgb555(0, 31, 0, false));
    vdp.vdp2.cram_write_u16(6, encode_saturn_rgb555(0, 0, 31, false));

    // --- NBG0: 1×1 cell (8×8), 16 colors (4bpp), 1-word pattern name, page at 0x00000 ---
    // Tile 1 at char_num=1 -> byte 0x20: fill with color index 1 (red)
    for b in 0..32u32 {
        vdp.vdp2.vram_write_u8(0x0020 + b, 0x11);
    }
    // Tile 2 at char_num=2 -> byte 0x40: fill with color index 2 (green)
    for b in 0..32u32 {
        vdp.vdp2.vram_write_u8(0x0040 + b, 0x22);
    }
    // Pattern name page 1 at VRAM 0x02000 (MPABN0 plane A = 1, 8 KiB page shift = 13)
    // Cell (0,0) = tile 1 (red), Cell (1,0) = tile 2 (green)
    vdp.vdp2.vram_write_u16(0x02000, 0x0001);
    vdp.vdp2.vram_write_u16(0x02002, 0x0002);
    vdp.vdp2.reg_write_u16(vdp2_reg::PNCN0, 0x8000); // PNB=1 (1-word)
    vdp.vdp2.reg_write_u16(vdp2_reg::MPABN0, 0x0101);
    vdp.vdp2.reg_write_u16(vdp2_reg::MPCDN0, 0x0101);

    // Line scroll table for NBG0 at VRAM 0x10000 (LSCX=1, interval=1 line):
    // Line 0: scroll_x = 0.0 -> x=0 hits tile 1 (red)
    // Line 1: scroll_x = 8.0 -> x=0 hits tile 2 (green)!
    vdp.vdp2.reg_write_u16(vdp2_reg::SCRCTL, 0x0002); // N0LSCX=1
    vdp.vdp2.reg_write_u16(vdp2_reg::LSTA0U, 0x0000);
    vdp.vdp2.reg_write_u16(vdp2_reg::LSTA0L, (0x10000 >> 1) as u16);
    vdp.vdp2.vram_write_u32(0x10000, 0x0000_0000);
    vdp.vdp2.vram_write_u32(0x10004, 0x0008_0000);

    // Coordinate increment zoom X on NBG0 = 2.0 (ZMXIN0 = 2): at line 0, screen x=4 samples map x=8 (tile 2 green!)
    vdp.vdp2.reg_write_u16(vdp2_reg::ZMXIN0, 2);
    vdp.vdp2.reg_write_u16(vdp2_reg::ZMYIN0, 1);

    // --- NBG1: Bitmap mode (512×256, 8bpp) in bank 1 (MPOFN NBG1=1 -> VRAM 0x20000) ---
    // CHCTLA: NBG0=cell 16col (0x00), NBG1=bitmap 256col (BMEN=1 [bit9], CHCN=1 [bit12]) -> 0x1200
    vdp.vdp2.reg_write_u16(vdp2_reg::CHCTLA, 0x1200);
    vdp.vdp2.reg_write_u16(vdp2_reg::MPOFN, 0x0010); // NBG1 bank 1 (0x20000)
    // Paint pixel (20, 20) of NBG1 bitmap with color index 3 (blue)
    vdp.vdp2.vram_write_u8(0x20000 + 20 * 512 + 20, 3);

    let out = vdp.render_frame();
    let px = |x: usize, y: usize| -> [u8; 4] {
        let o = (y * 320 + x) * 4;
        [out.rgba[o], out.rgba[o + 1], out.rgba[o + 2], out.rgba[o + 3]]
    };

    // Line 0, x=0 -> map x=0 (red); Line 0, x=4 (2x zoom) -> map x=8 (green)!
    assert_eq!(px(0, 0), [255, 0, 0, 255]);
    assert_eq!(px(4, 0), [0, 255, 0, 255]);
    // Line 1, x=0 -> line scroll +8 -> map x=8 (green)!
    assert_eq!(px(0, 1), [0, 255, 0, 255]);
    // Pixel (20, 20): NBG0 is transparent (tile 0), NBG1 bitmap shows blue!
    assert_eq!(px(20, 20), [0, 0, 255, 255]);

    // Test Mosaic (MZCTL: 4×4 horizontal/vertical mosaic on NBG0): x=0..3 all repeat x=0 (red).
    vdp.vdp2.reg_write_u16(vdp2_reg::ZMXIN0, 2); // without mosaic, x=4 is green; with 8px mosaic, x=0..7 all sample x=0 (red)!
    vdp.vdp2.reg_write_u16(vdp2_reg::MZCTL, 0x0701); // MZSZH=7 (8px), N0MZE=1
    let out_mz = vdp.render_frame();
    let o = 4 * 4;
    assert_eq!(&out_mz.rgba[o..o + 4], &[255, 0, 0, 255]);
}

#[test]
fn vdp2_rbg0_rotation_and_horizon_coefficient_table() {
    let mut vdp = SaturnVdp::new();
    vdp.vdp2.reg_write_u16(vdp2_reg::TVMD, 0x8000); // 320x224
    vdp.vdp2.reg_write_u16(vdp2_reg::BGON, 0x0010); // RBG0 enabled
    vdp.vdp2.reg_write_u16(vdp2_reg::PRIR, 0x0006); // RBG0 pri=6
    // RBG0 bitmap mode 512×256, 8bpp (CHCTLB: R0BMEN=bit9, R0CHCN=1 [bit12] -> 0x1200)
    vdp.vdp2.reg_write_u16(vdp2_reg::CHCTLB, 0x1200);
    vdp.vdp2.reg_write_u16(vdp2_reg::MPOFR, 0x0001); // RA bitmap at bank 1 (0x20000)

    // CRAM: index 1 = yellow, index 2 = cyan
    vdp.vdp2.cram_write_u16(2, encode_saturn_rgb555(31, 31, 0, false));
    vdp.vdp2.cram_write_u16(4, encode_saturn_rgb555(0, 31, 31, false));
    // Paint RBG0 bitmap: x < 64 => yellow (1), x >= 64 => cyan (2)
    for y in 0..128usize {
        for x in 0..128usize {
            vdp.vdp2
                .vram_write_u8(0x20000 + (y * 512 + x) as u32, if x < 64 { 1 } else { 2 });
        }
    }

    // Back screen color = dark blue (0, 0, 16) at VRAM 0x00000
    vdp.vdp2.vram_write_u16(0x00000, encode_saturn_rgb555(0, 0, 16, true));
    vdp.vdp2.reg_write_u16(vdp2_reg::BKTAU, 0x0000);
    vdp.vdp2.reg_write_u16(vdp2_reg::BKTAL, 0x0000);

    // Rotation Parameter Table A at VRAM 0x01000:
    // 90° swap matrix: A=0, B=1, D=1, E=0 (MapX = Kx * y, MapY = Ky * x)!
    // Coefficient Table at VRAM bank 0 (0x00100, KAst = 0x40 dwords = 0x100 bytes, dKAst = 1.0/line):
    //   Line 0..10: transparent horizon cutoff (bit 31 = 1) -> shows Back Screen sky!
    //   Line 11: K = 1.0 -> at (x=10, y=11): MapX = 11 (<64 yellow)
    //   Line 12: K = 8.0 -> at (x=10, y=12): MapX = 96 (>=64 cyan)!
    vdp.vdp2.reg_write_u16(vdp2_reg::RPTAU, 0);
    vdp.vdp2.reg_write_u16(vdp2_reg::RPTAL, (0x01000 >> 1) as u16);
    vdp.vdp2.reg_write_u16(vdp2_reg::KTCTL, 0x0001); // RA KTE=1, 32-bit coeff, KTMD=0 (Kx & Ky)
    vdp.vdp2.reg_write_u16(vdp2_reg::KTAOF, 0x0000);

    for line in 0..20u32 {
        let addr = 0x00100 + line * 4;
        if line <= 10 {
            vdp.vdp2.vram_write_u32(addr, 0x8000_0000); // Horizon sky transparent!
        } else if line == 11 {
            vdp.vdp2.vram_write_u32(addr, 0x0001_0000); // K = 1.0
        } else {
            vdp.vdp2.vram_write_u32(addr, 0x0008_0000); // K = 8.0
        }
    }

    write_rot_table(
        &mut vdp.vdp2,
        0x01000,
        0.0,
        0.0,
        0.0,
        1.0,
        1.0,
        0.0,
        [0.0, 1.0, 0.0, 1.0, 0.0, 0.0],
        1.0,
        1.0,
        64.0, // 0x100 / 4 = 64
        1.0,  // +1 entry per scanline
        0.0,
    );

    let out = vdp.render_frame();
    let px = |x: usize, y: usize| -> [u8; 4] {
        let o = (y * 320 + x) * 4;
        [out.rgba[o], out.rgba[o + 1], out.rgba[o + 2], out.rgba[o + 3]]
    };

    // Sky line y=5: transparent coeff -> Back Screen dark blue!
    let sky = decode_saturn_rgb555(encode_saturn_rgb555(0, 0, 16, true), 255);
    assert_eq!(px(10, 5), sky);
    // Floor line y=11 (K=1.0 -> MapX=11): yellow!
    assert_eq!(px(10, 11), [255, 255, 0, 255]);
    // Floor line y=12 (K=8.0 -> MapX=96): cyan!
    assert_eq!(px(10, 12), [0, 255, 255, 255]);
}

#[test]
fn vdp2_windows_color_calc_ratio_additive_color_offset_and_priority_mixer() {
    let mut vdp = SaturnVdp::new();
    setup_basic_vdp2(&mut vdp, 4); // VDP1 Sprite pri = 4

    // CRAM Mode 2 (1024 × RGB888) to also verify RGB888 CRAM!
    vdp.vdp2.reg_write_u16(vdp2_reg::RAMCTL, 0x2000);
    // Index 1 = (200, 0, 0) [NBG0], Index 2 = (0, 200, 0) [NBG1]
    vdp.vdp2.cram_write_u32(4, encode_saturn_rgb888(200, 0, 0, false));
    vdp.vdp2.cram_write_u32(8, encode_saturn_rgb888(0, 200, 0, false));

    // NBG0 = bitmap 512×256 8bpp at bank 0 (0x00000), pri = 6 (ABOVE sprite pri 4!)
    // NBG1 = bitmap 512×256 8bpp at bank 1 (0x20000), pri = 2 (BELOW sprite pri 4!)
    vdp.vdp2.reg_write_u16(vdp2_reg::BGON, 0x0003);
    vdp.vdp2.reg_write_u16(vdp2_reg::CHCTLA, 0x1212);
    vdp.vdp2.reg_write_u16(vdp2_reg::MPOFN, 0x0010);
    vdp.vdp2.reg_write_u16(vdp2_reg::PRINA, 0x0206); // NBG0=6, NBG1=2

    // Fill NBG0 left region (x=0..40, y=0..40) with index 1 (red), NBG1 everywhere (x=0..80, y=0..40) with index 2 (green).
    for y in 0..40usize {
        for x in 0..40usize {
            vdp.vdp2.vram_write_u8((y * 512 + x) as u32, 1);
        }
        for x in 0..80usize {
            vdp.vdp2.vram_write_u8(0x20000 + (y * 512 + x) as u32, 2);
        }
    }

    // Window 0 restricts NBG0 to x in [0..=20] (hi-res dot coords: 0..=40, y: 0..=40)
    vdp.vdp2.reg_write_u16(vdp2_reg::WPSX0, 0);
    vdp.vdp2.reg_write_u16(vdp2_reg::WPEX0, 40); // >>1 = 20
    vdp.vdp2.reg_write_u16(vdp2_reg::WPSY0, 0);
    vdp.vdp2.reg_write_u16(vdp2_reg::WPEY0, 40);
    vdp.vdp2.reg_write_u16(vdp2_reg::WCTLA, 0x0003); // NBG0: W0E=1, W0A=1 (inside W0)

    // Draw a VDP1 blue RGB555 quad covering x=10..=60, y=0..=30
    let blue = encode_saturn_rgb555(0, 0, 31, true);
    write_vdp1_cmd(&mut vdp.vdp1, 0x0000, vdp1_cmd_system_clip(319, 223));
    write_vdp1_cmd(
        &mut vdp.vdp1,
        0x0020,
        [0x0004, 0, 0, blue, 0, 0, 10, 0, 60, 0, 60, 30, 10, 30, 0, 0],
    );
    write_vdp1_cmd(&mut vdp.vdp1, 0x0040, vdp1_cmd_end());
    vdp.vdp1_reg_write_u16(vdp1_reg::PTMR, 1);
    vdp.vdp1_swap_framebuffers();

    // 1) Check 8-level Priority Mixer + Window 0 + VDP2 front overlay mask:
    let out = vdp.render_frame();
    let px = |buf: &[u8], x: usize, y: usize| -> [u8; 4] {
        let o = (y * 320 + x) * 4;
        [buf[o], buf[o + 1], buf[o + 2], buf[o + 3]]
    };

    // At x=15, y=10: NBG0 (pri 6, inside W0) beats Sprite (pri 4) -> red AND front overlay alpha=255!
    assert_eq!(px(&out.rgba, 15, 10), [200, 0, 0, 255]);
    assert!(out.has_front_overlay);
    assert_eq!(px(&out.vdp2_front_rgba, 15, 10), [200, 0, 0, 255]);

    // At x=25, y=10: NBG0 clipped out by W0 -> Sprite (pri 4) beats NBG1 (pri 2) -> blue AND front overlay alpha=0!
    assert_eq!(px(&out.rgba, 25, 10), [0, 0, 255, 255]);
    assert_eq!(px(&out.vdp2_front_rgba, 25, 10)[3], 0);
    // And VDP2 back plane has NBG1 green behind the sprite!
    assert_eq!(px(&out.vdp2_back_rgba, 25, 10), [0, 200, 0, 255]);

    // 2) Enable Color Calculation Ratio Mode (50/50, ratio=16) on NBG0 (over Sprite blue at x=15):
    vdp.vdp2.reg_write_u16(vdp2_reg::CCCTL, 0x0001); // N0CCEN=1, CCMD=0 (ratio)
    vdp.vdp2.reg_write_u16(vdp2_reg::CCRNA, 16); // 16/32 = 50%
    let out_ratio = vdp.render_frame();
    // 50% of (200,0,0) + 50% of (0,0,255) = (100, 0, 127)
    assert_eq!(px(&out_ratio.rgba, 15, 10), [100, 0, 127, 255]);

    // 3) Switch to Additive Mode (CCMD=1): (200,0,0) + (0,0,255) = (200, 0, 255)
    vdp.vdp2.reg_write_u16(vdp2_reg::CCCTL, 0x0101); // CCMD=1 | N0CCEN=1
    let out_add = vdp.render_frame();
    assert_eq!(px(&out_add.rgba, 15, 10), [200, 0, 255, 255]);

    // 4) Apply Color Offset A (+40 R, -50 B) on NBG0 (CLOFEN bit 0):
    vdp.vdp2.reg_write_u16(vdp2_reg::CLOFEN, 0x0001);
    vdp.vdp2.reg_write_u16(vdp2_reg::COAR, 40u16);
    vdp.vdp2.reg_write_u16(vdp2_reg::COAG, 0);
    vdp.vdp2.reg_write_u16(vdp2_reg::COAB, (-50i16 as u16) & 0x01FF);
    let out_off = vdp.render_frame();
    assert_eq!(px(&out_off.rgba, 15, 10), [240, 0, 205, 255]);
}

#[test]
fn wgp1_48b_vertex_64b_slot0_and_virtual_rtt_pass_contract() {
    // 1. Verify exact 48-byte vertex encode/decode round-trip.
    let v = SaturnVdp1Vertex {
        pos: [-0.5, 0.25, 0.75, 1.5],
        uv_tex: [0.75, 0.375, tex_mode::VDP1_SPRITE, (mesh_flag::MESH_DITHER | mesh_flag::GOURAUD_ACTIVE) as f32],
        gouraud_color: [0.25, -0.25, 0.125, 1.0],
    };
    let mut vb = Vec::new();
    v.write_le_bytes(&mut vb);
    assert_eq!(vb.len(), SHADER_SATURN_VDP1_VERTEX_STRIDE as usize);
    assert_eq!(vb.len(), 48);
    assert_eq!(SaturnVdp1Vertex::from_le_bytes(&vb), Some(v));

    // 2. Verify exact 64-byte Slot 0 uniform encode/decode round-trip.
    let s0 = SaturnUniformSlot0 {
        viewport_params: [320.0, 224.0, 3.0, 1.0],
        clip_rect: [10.0, 20.0, 100.0, 120.0],
        color_offset: [0.1, -0.2, 0.05, 0.5],
        flags_ext: [
            pass_kind::VDP1_RTT,
            blend_mode::HALF_TRANS,
            slot0_flag::CLIP_INSIDE | slot0_flag::VDP1_MESH_SMOOTH,
            5,
        ],
    };
    let raw_s0 = s0.to_le_bytes();
    assert_eq!(raw_s0.len(), SHADER_SATURN_VDP1_UNIFORM_SLOT0_BYTES);
    assert_eq!(raw_s0.len(), 64);
    assert_eq!(SaturnUniformSlot0::from_le_bytes(&raw_s0), Some(s0));
    assert_eq!(
        pack_pipeline_flags(blend_mode::SHADOW, pass_kind::VDP2_COMPOSITE, slot0_flag::CLIP_OUTSIDE),
        (4u16) | (1u16 << 3) | (2u16 << 5)
    );

    // 3. Emit full two-pass Virtual RTT (rt=1 -> rt=0) WGP1 stream and inspect every opcode!
    let mut vdp = SaturnVdp::new();
    setup_basic_vdp2(&mut vdp, 4);
    vdp.set_video_config(SaturnVideoConfig {
        internal_scale: 4,
        mesh_smooth_alpha: true,
        deinterlace: DeinterlaceMode::Bob,
    });

    // Draw a textured RGB555 sprite in VDP1 + trigger a CPU FB read (to test async readback flag!)
    let white = encode_saturn_rgb555(31, 31, 31, true);
    for i in 0..64u32 {
        vdp.vdp1.vram_write_u16(0x1000 + i * 2, white);
    }
    write_vdp1_cmd(&mut vdp.vdp1, 0x0000, vdp1_cmd_system_clip(319, 223));
    write_vdp1_cmd(
        &mut vdp.vdp1,
        0x0020,
        [
            0x0000,
            0,
            0x0128, // MESH=1, CM=5 (RGB555)
            0,
            0x1000 >> 3,
            (1 << 8) | 8,
            16,
            16,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        ],
    );
    write_vdp1_cmd(&mut vdp.vdp1, 0x0040, vdp1_cmd_end());
    vdp.vdp1_reg_write_u16(vdp1_reg::PTMR, 1);
    let _ = vdp.vdp1.fb_read_u16(0); // Flag CPU FB readback!
    // Enable VDP2 Sprite ratio color calculation (`ratio = 16/32 => sp_alpha = 0.5`) so Pass 1
    // RTT blit verifies `gouraud_color.a == 1.0` while `slot0.color_offset[3] == 0.5` (no squaring!).
    vdp.vdp2.reg_write_u16(vdp2_reg::CCCTL, 1 << 6); // SPCCEN=1, CCMD=0 (ratio)
    vdp.vdp2.reg_write_u16(vdp2_reg::CCRSA, 16); // sprite ratio 0 = 16/32 -> sp_alpha = 0.5

    let mut out = GpuCommandBuffer::with_capacity(4096);
    vdp.emit_gpu_commands(&mut out, ShaderPipelineId::Present2D);

    let mut pass_rts = Vec::new();
    let mut saw_capture_rt1_async = false;
    let mut saw_bind_rtt1 = false;
    let mut saw_vtx_48 = false;
    let mut saw_slot0_64_scale4 = false;
    let mut saw_rtt_quad_alpha_one = false;
    let mut saw_rtt_slot0_half_ratio = false;
    let mut last_slot0: Option<SaturnUniformSlot0> = None;

    for cmd in out.iter() {
        match cmd.opcode {
            GpuCommandOpcode::BeginPass => {
                let rt = u32::from_le_bytes([
                    cmd.payload[0],
                    cmd.payload[1],
                    cmd.payload[2],
                    cmd.payload[3],
                ]);
                pass_rts.push(rt);
            }
            GpuCommandOpcode::CaptureVirtualRtt => {
                let rtt_id = u32::from_le_bytes([
                    cmd.payload[0],
                    cmd.payload[1],
                    cmd.payload[2],
                    cmd.payload[3],
                ]);
                if rtt_id == VDP1_VIRTUAL_RTT_ID
                    && (cmd.flags & CAPTURE_RTT_FLAG_ASYNC_CPU_READBACK) != 0
                {
                    saw_capture_rt1_async = true;
                }
            }
            GpuCommandOpcode::BindVirtualRtt => {
                let rtt_id = u32::from_le_bytes([
                    cmd.payload[4],
                    cmd.payload[5],
                    cmd.payload[6],
                    cmd.payload[7],
                ]);
                if rtt_id == VDP1_VIRTUAL_RTT_ID {
                    saw_bind_rtt1 = true;
                    if let Some(u) = last_slot0 {
                        assert_eq!(u.flags_ext[1], blend_mode::RATIO_ALPHA);
                        assert!((u.color_offset[3] - 0.5).abs() < 1e-5);
                        saw_rtt_slot0_half_ratio = true;
                    }
                }
            }
            GpuCommandOpcode::UploadVertices => {
                let stride = u16::from_le_bytes([cmd.payload[0], cmd.payload[1]]);
                assert_eq!(stride, 48);
                saw_vtx_48 = true;
                let vtx_count = u32::from_le_bytes([
                    cmd.payload[4],
                    cmd.payload[5],
                    cmd.payload[6],
                    cmd.payload[7],
                ]) as usize;
                for vi in 0..vtx_count {
                    let off = 8 + vi * 48;
                    let vert = SaturnVdp1Vertex::from_le_bytes(&cmd.payload[off..off + 48]).unwrap();
                    if (vert.uv_tex[2] - tex_mode::VDP1_RTT_BLIT).abs() < 1e-5 {
                        assert!(
                            (vert.gouraud_color[3] - 1.0).abs() < 1e-5,
                            "RTT blit vertex gouraud_color.a must stay 1.0 so RATIO_ALPHA does not square cc_ratio"
                        );
                        saw_rtt_quad_alpha_one = true;
                    }
                }
            }
            GpuCommandOpcode::SetUniforms => {
                let slot = u32::from_le_bytes([
                    cmd.payload[0],
                    cmd.payload[1],
                    cmd.payload[2],
                    cmd.payload[3],
                ]);
                let len = u32::from_le_bytes([
                    cmd.payload[4],
                    cmd.payload[5],
                    cmd.payload[6],
                    cmd.payload[7],
                ]) as usize;
                assert_eq!(slot, 0);
                assert_eq!(len, 64);
                let u = SaturnUniformSlot0::from_le_bytes(&cmd.payload[8..8 + 64]).unwrap();
                last_slot0 = Some(u);
                if (u.viewport_params[2] - 4.0).abs() < 1e-4
                    && (u.viewport_params[3] - 1.0).abs() < 1e-4
                {
                    saw_slot0_64_scale4 = true;
                }
            }
            _ => {}
        }
    }

    assert_eq!(pass_rts, alloc::vec![1, 0]);
    assert!(saw_capture_rt1_async);
    assert!(saw_bind_rtt1);
    assert!(saw_vtx_48);
    assert!(saw_slot0_64_scale4);
    assert!(saw_rtt_quad_alpha_one);
    assert!(saw_rtt_slot0_half_ratio);

    // Also verify VideoSink presentation helper works cleanly.
    let mut fb = OwnedFramebuffer::new_single(704, 512);
    fb.begin_frame();
    vdp.render_to_sink(&mut fb);
    assert!(fb.presented_pixels(0).is_some());
}

#[cfg(feature = "serde")]
#[test]
fn serde_round_trip_postcard_and_json() {
    let mut vdp = SaturnVdp::new();
    setup_basic_vdp2(&mut vdp, 6);
    vdp.set_video_config(SaturnVideoConfig {
        internal_scale: 3,
        mesh_smooth_alpha: true,
        deinterlace: DeinterlaceMode::Weave,
    });
    vdp.vdp1.vram_write_u32(0x1234, 0xDEAD_BEEF);
    vdp.vdp2.vram_write_u32(0x4320, 0xCAFE_BABE);
    vdp.vdp2.cram_write_u16(0x0010, encode_saturn_rgb555(12, 24, 30, true));

    let bin = postcard::to_allocvec(&vdp).expect("postcard encode");
    let mut decoded: SaturnVdp = postcard::from_bytes(&bin).expect("postcard decode");
    decoded.post_load_restore();

    assert_eq!(decoded.video_cfg, vdp.video_cfg);
    assert_eq!(decoded.vdp1.vram_read_u32(0x1234), 0xDEAD_BEEF);
    assert_eq!(decoded.vdp2.vram_read_u32(0x4320), 0xCAFE_BABE);
    assert_eq!(
        decoded.vdp2.cram_read_u16(0x0010),
        encode_saturn_rgb555(12, 24, 30, true)
    );
    assert_eq!(decoded.vdp1.vram.len(), VDP1_VRAM_BYTES);
    assert_eq!(decoded.vdp2.vram.len(), VDP2_VRAM_BYTES);
    assert_eq!(decoded.vdp2.cram.len(), VDP2_CRAM_BYTES);

    // JSON round-trip of config & register structs
    let cfg_json = serde_json::to_string(&vdp.video_cfg).expect("json encode");
    let cfg_back: SaturnVideoConfig = serde_json::from_str(&cfg_json).expect("json decode");
    assert_eq!(cfg_back, vdp.video_cfg);
}

#[test]
fn vdp1_scaled_sprite_flip_color_banks_and_half_lum_trans_shadow() {
    let mut vdp = SaturnVdp::new();
    setup_basic_vdp2(&mut vdp, 5);

    // 8×2 8bpp (256-color bank, CM=4) texture at VRAM 0x1000: left half = 1, right half = 2
    for row in 0..2u32 {
        for col in 0..8u32 {
            vdp.vdp1
                .vram_write_u8(0x1000 + row * 8 + col, if col < 4 { 1 } else { 2 });
        }
    }

    // Scaled sprite (COMM=1), ZP=0x0A (center-center anchor at (20,20), size 16×4), H-flip (DIR bit 4 = 0x10)
    // CM=4 (256-col bank: 4<<3 = 0x20), CMDCOLR = 0x0100
    write_vdp1_cmd(&mut vdp.vdp1, 0x0000, vdp1_cmd_system_clip(319, 223));
    write_vdp1_cmd(
        &mut vdp.vdp1,
        0x0020,
        [
            0x0A11, // ZP=0xA, H-flip, COMM=1 (scaled)
            0,
            0x0020, // CM=4 (256-col bank)
            0x0100, // bank 0x0100
            0x1000 >> 3,
            (1 << 8) | 2, // 8×2
            20,
            20, // center (20,20)
            16,
            4, // display 16×4 => x in [12..=27], y in [18..=21]
            0,
            0,
            0,
            0,
            0,
            0,
        ],
    );
    // Test Half-Luminance (CC=2), Half-Transparent (CC=3), and Shadow (CC=1) on RGB555 quads!
    let full_white = encode_saturn_rgb555(30, 30, 30, true);
    let full_red = encode_saturn_rgb555(30, 0, 0, true);
    // Base white quad at (40..=60, 10..=20)
    write_vdp1_cmd(
        &mut vdp.vdp1,
        0x0040,
        [0x0004, 0, 0x0000, full_white, 0, 0, 40, 10, 60, 10, 60, 20, 40, 20, 0, 0],
    );
    // Half-lum red at (40..=44, 10..=20) -> (15, 0, 0)
    write_vdp1_cmd(
        &mut vdp.vdp1,
        0x0060,
        [0x0004, 0, 0x0002, full_red, 0, 0, 40, 10, 44, 10, 44, 20, 40, 20, 0, 0],
    );
    // Half-trans red over white at (46..=50, 10..=20) -> (30, 15, 15)
    write_vdp1_cmd(
        &mut vdp.vdp1,
        0x0080,
        [0x0004, 0, 0x0003, full_red, 0, 0, 46, 10, 50, 10, 50, 20, 46, 20, 0, 0],
    );
    // Shadow sprite (CC=1) over white at (52..=56, 10..=20) -> halves white (30,30,30) -> (15,15,15)
    write_vdp1_cmd(
        &mut vdp.vdp1,
        0x00A0,
        [0x0004, 0, 0x0001, 0, 0, 0, 52, 10, 56, 10, 56, 20, 52, 20, 0, 0],
    );
    write_vdp1_cmd(&mut vdp.vdp1, 0x00C0, vdp1_cmd_end());

    vdp.vdp1_reg_write_u16(vdp1_reg::PTMR, 1);

    // H-flipped scaled sprite: left side (x=12) gets right texel (2), right side (x=27) gets left texel (1)!
    assert_eq!(vdp.vdp1.read_draw_pixel(12, 20), 0x0102);
    assert_eq!(vdp.vdp1.read_draw_pixel(27, 20), 0x0101);
    assert_eq!(vdp.vdp1.read_draw_pixel(42, 15), encode_saturn_rgb555(15, 0, 0, true));
    assert_eq!(vdp.vdp1.read_draw_pixel(48, 15), encode_saturn_rgb555(30, 15, 15, true));
    assert_eq!(vdp.vdp1.read_draw_pixel(54, 15), encode_saturn_rgb555(15, 15, 15, true));
}

#[test]
fn vdp2_vcsc_line_window_line_color_shadow_and_rbg0_rpw() {
    let mut vdp = SaturnVdp::new();
    vdp.vdp2.reg_write_u16(vdp2_reg::TVMD, 0x8000); // 320x224
    vdp.vdp2.reg_write_u16(vdp2_reg::BGON, 0x0011); // NBG0 + RBG0
    vdp.vdp2.reg_write_u16(vdp2_reg::PRINA, 0x0005); // NBG0 pri=5
    vdp.vdp2.reg_write_u16(vdp2_reg::PRIR, 0x0003); // RBG0 pri=3
    vdp.vdp2.reg_write_u16(vdp2_reg::SPCTL, 0x0020);
    vdp.vdp2.reg_write_u16(vdp2_reg::PRISA, 0x0006);

    // CRAM Mode 1: 1=red(255,0,0), 2=green(0,255,0), 3=blue(0,0,255), 4=yellow(255,255,0)
    vdp.vdp2.reg_write_u16(vdp2_reg::RAMCTL, 0x1000);
    vdp.vdp2.cram_write_u16(2, encode_saturn_rgb555(31, 0, 0, false));
    vdp.vdp2.cram_write_u16(4, encode_saturn_rgb555(0, 31, 0, false));
    vdp.vdp2.cram_write_u16(6, encode_saturn_rgb555(0, 0, 31, false));
    vdp.vdp2.cram_write_u16(8, encode_saturn_rgb555(31, 31, 0, false));

    // NBG0 bitmap 512×256 8bpp in bank 0 (0x00000): y=0..7 => red(1), y=8..15 => green(2)
    vdp.vdp2.reg_write_u16(vdp2_reg::CHCTLA, 0x0012);
    for y in 0..16usize {
        for x in 0..32usize {
            vdp.vdp2
                .vram_write_u8((y * 512 + x) as u32, if y < 8 { 1 } else { 2 });
        }
    }
    // Vertical Cell Scroll (VCSTA at VRAM 0x18000): col 0 (x=0..7) offset=0, col 1 (x=8..15) offset=+8!
    vdp.vdp2.reg_write_u16(vdp2_reg::SCRCTL, 0x0001); // N0VCSC=1
    vdp.vdp2.reg_write_u16(vdp2_reg::VCSTAU, 0);
    vdp.vdp2.reg_write_u16(vdp2_reg::VCSTAL, (0x18000 >> 1) as u16);
    vdp.vdp2.vram_write_u32(0x18000, 0x0000_0000);
    vdp.vdp2.vram_write_u32(0x18004, 0x0008_0000);

    // Line Window Table 0 (LWTA0 at 0x19000): on line 0, W0 = [0..=20] (hi-res 0..=40); on line 1, W0 = [0..=4] (hi-res 0..=8)
    vdp.vdp2.reg_write_u16(vdp2_reg::LWTA0U, 0x8000);
    vdp.vdp2.reg_write_u16(vdp2_reg::LWTA0L, (0x19000 >> 1) as u16);
    vdp.vdp2.vram_write_u16(0x19000, 0);
    vdp.vdp2.vram_write_u16(0x19002, 40); // line 0: x in [0..=20]
    vdp.vdp2.vram_write_u16(0x19004, 0);
    vdp.vdp2.vram_write_u16(0x19006, 8); // line 1: x in [0..=4]
    vdp.vdp2.reg_write_u16(vdp2_reg::WCTLA, 0x0003); // NBG0 inside W0

    // RBG0 bitmap 512×256 8bpp: RA bank 1 (0x20000) filled with blue(3), RB bank 2 (0x40000) filled with yellow(4)
    vdp.vdp2.reg_write_u16(vdp2_reg::CHCTLB, 0x1200);
    vdp.vdp2.reg_write_u16(vdp2_reg::MPOFR, 0x0021); // RA=bank 1, RB=bank 2
    for y in 0..8usize {
        for x in 0..32usize {
            vdp.vdp2.vram_write_u8(0x20000 + (y * 512 + x) as u32, 3);
            vdp.vdp2.vram_write_u8(0x40000 + (y * 512 + x) as u32, 4);
        }
    }
    vdp.vdp2.reg_write_u16(vdp2_reg::RPTAU, 0);
    vdp.vdp2.reg_write_u16(vdp2_reg::RPTAL, (0x1A000 >> 1) as u16);
    write_rot_table(&mut vdp.vdp2, 0x1A000, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, [1.0, 0.0, 0.0, 0.0, 1.0, 0.0], 1.0, 1.0, 0.0, 0.0, 0.0);
    write_rot_table(&mut vdp.vdp2, 0x1A080, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, [1.0, 0.0, 0.0, 0.0, 1.0, 0.0], 1.0, 1.0, 0.0, 0.0, 0.0);
    // RPMD = 3 (Switch RA/RB by Rotation Parameter Window using W0!)
    vdp.vdp2.reg_write_u16(vdp2_reg::RPMD, 3);
    vdp.vdp2.reg_write_u16(vdp2_reg::WCTLD, 0x0003); // RPW = inside W0 -> RA inside W0, RB outside W0!

    // Place a Normal Shadow sprite pixel (0x7FFE) at (2, 0) in VDP1 display FB and enable NBG0 shadow (SDCTL bit 0)
    vdp.vdp1.fb_write_u16(2 * 2, 0x7FFE);
    vdp.vdp1_swap_framebuffers();
    vdp.vdp2.reg_write_u16(vdp2_reg::SDCTL, 0x0001); // N0SDE=1

    let out = vdp.render_frame();
    let px = |x: usize, y: usize| -> [u8; 4] {
        let o = (y * 320 + x) * 4;
        [out.rgba[o], out.rgba[o + 1], out.rgba[o + 2], out.rgba[o + 3]]
    };

    // Line 0, col 0 (x=0): NBG0 red; at x=2: normal shadow halves red (255>>1 = 127)!
    assert_eq!(px(0, 0), [255, 0, 0, 255]);
    assert_eq!(px(2, 0), [127, 0, 0, 255]);
    // Line 0, col 1 (x=10): VCSC shifts Y by +8 -> NBG0 green!
    assert_eq!(px(10, 0), [0, 255, 0, 255]);
    // Line 1, x=10: Line Window 0 ends at x=4 -> NBG0 clipped, AND RPW outside W0 -> RBG0 switches to RB yellow!
    assert_eq!(px(10, 1), [255, 255, 0, 255]);

    // Verify scanline VBlank transition helper triggers VDP1 VBlank hook cleanly.
    let mut hit_vblank = false;
    for _ in 0..263 {
        if vdp.step_scanline() {
            hit_vblank = true;
            break;
        }
    }
    assert!(hit_vblank);
}

#[test]
fn vdp2_nbg2_nbg3_2x2_cells_line_color_screen_sprite_window_and_rbg1() {
    let mut vdp = SaturnVdp::new();
    vdp.vdp2.reg_write_u16(vdp2_reg::TVMD, 0x8000); // 320x224
    vdp.vdp2.reg_write_u16(vdp2_reg::RAMCTL, 0x1000); // CRAM Mode 1 (2048 RGB555)
    // CRAM: 1 = red, 2 = green, 3 = blue, 4 = white
    vdp.vdp2.cram_write_u16(2, encode_saturn_rgb555(31, 0, 0, false));
    vdp.vdp2.cram_write_u16(4, encode_saturn_rgb555(0, 31, 0, false));
    vdp.vdp2.cram_write_u16(6, encode_saturn_rgb555(0, 0, 31, false));
    vdp.vdp2.cram_write_u16(8, encode_saturn_rgb555(31, 31, 31, false));

    // Enable NBG2 (bit 2), NBG3 (bit 3), and RBG1 (bit 5)
    vdp.vdp2.reg_write_u16(vdp2_reg::BGON, (1 << 2) | (1 << 3) | (1 << 5));
    // CHCTLB: NBG2 = 2×2 cell 16-col (bit 0 = 1), NBG3 = 1×1 cell 256-col (bit 5 = 1) -> 0x0021
    vdp.vdp2.reg_write_u16(vdp2_reg::CHCTLB, 0x0021);
    // Priorities: RBG1 (uses PRINA low = 3), NBG2 = 5, NBG3 = 4
    vdp.vdp2.reg_write_u16(vdp2_reg::PRINA, 0x0003);
    vdp.vdp2.reg_write_u16(vdp2_reg::PRINB, 0x0405);

    // NBG2: 2-word pattern name (PNB=0), 2×2 cell (4 KiB page shift=12), plane A = 2 (0x02000)
    // Sub-cell 0 (TL) at char_num=4 (0x80) filled with color 1 (red); sub-cell 1 (TR) at 0xA0 filled with color 2 (green).
    for b in 0..32u32 {
        vdp.vdp2.vram_write_u8(0x0080 + b, 0x11);
        vdp.vdp2.vram_write_u8(0x00A0 + b, 0x22);
    }
    vdp.vdp2.reg_write_u16(vdp2_reg::PNCN2, 0x0000); // 2-word pattern name
    vdp.vdp2.reg_write_u16(vdp2_reg::MPABN2, 0x0202);
    vdp.vdp2.reg_write_u16(vdp2_reg::MPCDN2, 0x0202);
    // Cell (0,0) at 0x02000: H-flip = 1 (bit 14 of w0), char_num = 4 -> flips TL(red) and TR(green)!
    vdp.vdp2.vram_write_u16(0x02000, 0x4000);
    vdp.vdp2.vram_write_u16(0x02002, 0x0004);

    // NBG3: 1-word pattern name (PNB=1), 1×1 cell 256-col, page 3 (0x06000)
    for b in 0..64u32 {
        vdp.vdp2.vram_write_u8(0x0200 + b, 3); // char_num = 0x200>>5 = 16, blue
    }
    vdp.vdp2.reg_write_u16(vdp2_reg::PNCN3, 0x8000);
    vdp.vdp2.reg_write_u16(vdp2_reg::MPABN3, 0x0303);
    vdp.vdp2.reg_write_u16(vdp2_reg::MPCDN3, 0x0303);
    vdp.vdp2.vram_write_u16(0x06000 + 4, 16); // cell (2,0) => x=16..23 blue

    // Line Color Screen (LCTA at 0x08000, single color = CRAM index 4 white) blended 50/50 into NBG3!
    vdp.vdp2.vram_write_u16(0x08000, 4);
    vdp.vdp2.reg_write_u16(vdp2_reg::LCTAU, 0);
    vdp.vdp2.reg_write_u16(vdp2_reg::LCTAL, (0x08000 >> 1) as u16);
    vdp.vdp2.reg_write_u16(vdp2_reg::LNCLEN, 1 << 3); // NBG3 uses Line Color Screen
    vdp.vdp2.reg_write_u16(vdp2_reg::CCCTL, 1 << 3); // NBG3 Color Calc enabled (ratio)
    vdp.vdp2.reg_write_u16(vdp2_reg::CCRNB, 16 << 8); // NBG3 ratio = 16/32 (50%)

    // Sprite Window (`SPWINEN = 1`, Type 2 bit 15 = Sprite Window bit) gating NBG2!
    vdp.vdp2.reg_write_u16(vdp2_reg::SPCTL, 0x0012); // SPCLMD=0, SPWINEN=1, SPTYPE=2
    vdp.vdp2.reg_write_u16(vdp2_reg::WCTLB, 0x0030); // NBG2: SWE=1 (bit 5), SWA=1 (bit 4, inside SW)
    // Mark pixel (2, 2) with Sprite Window bit 15 = 1 (col=0 transparent sprite carrying SPWIN mask!)
    vdp.vdp1.fb_write_u16((2 * 512 + 2) * 2, 0x8000);
    vdp.vdp1.fb_write_u16((2 * 512 + 10) * 2, 0x8000);
    vdp.vdp1_swap_framebuffers();

    let out = vdp.render_frame();
    let px = |x: usize, y: usize| -> [u8; 4] {
        let o = (y * 320 + x) * 4;
        [out.rgba[o], out.rgba[o + 1], out.rgba[o + 2], out.rgba[o + 3]]
    };

    // At (2,2) inside SPWIN: NBG2 2×2 H-flipped shows TR sub-cell (green) on left!
    assert_eq!(px(2, 2), [0, 255, 0, 255]);
    // At (10,2) inside SPWIN: NBG2 2×2 H-flipped shows TL sub-cell (red) on right!
    assert_eq!(px(10, 2), [255, 0, 0, 255]);
    // At (4,2) outside SPWIN: NBG2 clipped out!
    assert_eq!(px(4, 2), [0, 0, 0, 255]);
    // At (18,2): NBG3 blue (0,0,255) blended 50/50 with Line Color white (255,255,255) = (127,127,255)!
    assert_eq!(px(18, 2), [127, 127, 255, 255]);
}

#[test]
fn streaming_xxhash64_matches_slice_xxhash64_bit_exact() {
    let seed = 0x5341_5456_4450_3101u64;
    let mut data = Vec::with_capacity(256);
    for i in 0..256usize {
        data.push((i.wrapping_mul(37).wrapping_add(13)) as u8);
    }
    for len in [0usize, 1, 3, 4, 7, 8, 15, 31, 32, 33, 63, 64, 95, 127, 256] {
        let expected = xxhash64(&data[..len], seed);
        for chunk_sz in [1usize, 2, 3, 7, 16, 32, 64] {
            let mut h = util::XxHash64::new(seed);
            for chunk in data[..len].chunks(chunk_sz) {
                h.write(chunk);
            }
            assert_eq!(
                h.finish(),
                expected,
                "streaming xxhash64 mismatch at len={len}, chunk={chunk_sz}"
            );
        }
    }
}

#[test]
fn vdp2_cram_lut_cache_tracks_modes_writes_and_post_load_invalidation() {
    let mut vdp2 = Vdp2::new();

    // Mode 0: 1024 mirrored RGB555
    vdp2.reg_write_u16(vdp2_reg::RAMCTL, 0x0000);
    let c0 = encode_saturn_rgb555(31, 10, 5, false);
    vdp2.cram_write_u16(6, c0); // index 3
    let lut0 = *vdp2.ensure_cram_rgba_lut();
    assert_eq!(lut0[3].to_ne_bytes(), decode_saturn_rgb555(c0, 255));
    assert_eq!(lut0[1027].to_ne_bytes(), decode_saturn_rgb555(c0, 255));

    // Mode 1: 2048 full RGB555 (upper half distinct from lower half)
    vdp2.reg_write_u16(vdp2_reg::RAMCTL, 0x1000);
    let c1 = encode_saturn_rgb555(4, 28, 30, false);
    vdp2.cram_write_u16(1027 * 2, c1);
    let lut1 = *vdp2.ensure_cram_rgba_lut();
    assert_eq!(lut1[3].to_ne_bytes(), decode_saturn_rgb555(c0, 255));
    assert_eq!(lut1[1027].to_ne_bytes(), decode_saturn_rgb555(c1, 255));

    // Mode 2: 1024 RGB888
    vdp2.reg_write_u16(vdp2_reg::RAMCTL, 0x2000);
    vdp2.cram_write_u32(12, encode_saturn_rgb888(12, 134, 245, false)); // index 3
    let lut2 = *vdp2.ensure_cram_rgba_lut();
    assert_eq!(lut2[3].to_ne_bytes(), [12, 134, 245, 255]);
    assert_eq!(lut2[1027].to_ne_bytes(), [12, 134, 245, 255]);

    // Simulate SaveState direct RAM overwrite + post_load_restore() invalidation
    vdp2.cram[12..16].copy_from_slice(&encode_saturn_rgb888(99, 88, 77, false).to_be_bytes());
    vdp2.post_load_restore();
    assert!(vdp2.cram_rgba_lut_if_fresh().is_none());
    let lut3 = *vdp2.ensure_cram_rgba_lut();
    assert_eq!(lut3[3].to_ne_bytes(), [99, 88, 77, 255]);
}

#[test]
fn vdp2_composite_reuses_buffers_and_clears_front_overlay_across_frames() {
    let mut vdp = SaturnVdp::new();
    setup_basic_vdp2(&mut vdp, 4); // Sprite pri = 4
    vdp.vdp2.reg_write_u16(vdp2_reg::BGON, 0x0001); // NBG0
    vdp.vdp2.reg_write_u16(vdp2_reg::PRINA, 0x0006); // NBG0 pri = 6 (> Sprite pri 4)
    vdp.vdp2.reg_write_u16(vdp2_reg::PNCN0, 0x8000); // 1-word PNB
    vdp.vdp2.reg_write_u16(vdp2_reg::MPABN0, 0x0101);
    vdp.vdp2.reg_write_u16(vdp2_reg::MPCDN0, 0x0101);
    vdp.vdp2.cram_write_u16(2, encode_saturn_rgb555(31, 0, 0, false));
    for b in 0..32u32 {
        vdp.vdp2.vram_write_u8(0x0020 + b, 0x11);
    }
    vdp.vdp2.vram_write_u16(0x02000, 0x0001);

    // Draw a sprite at (0..=7, 0..=7) under NBG0 -> creates front overlay
    let blue = encode_saturn_rgb555(0, 0, 31, true);
    vdp.vdp1.fb_write_u16(0, blue);
    vdp.vdp1_swap_framebuffers();

    let ptr_rgba_1 = {
        let out = vdp.render_frame();
        assert!(out.has_front_overlay);
        assert_eq!(out.vdp2_front_rgba[3], 255);
        out.rgba.as_ptr()
    };

    // Lower NBG0 priority below Sprite -> front overlay must clear cleanly while reusing buffers!
    vdp.vdp2.reg_write_u16(vdp2_reg::PRINA, 0x0002);
    let ptr_rgba_2 = {
        let out = vdp.render_frame();
        assert!(!out.has_front_overlay);
        assert_eq!(out.vdp2_front_rgba[3], 0);
        assert_eq!(&out.rgba[0..4], &[0, 0, 255, 255]);
        out.rgba.as_ptr()
    };
    assert_eq!(
        ptr_rgba_1, ptr_rgba_2,
        "render_frame must reuse last_composite buffer without reallocating"
    );
}

#[test]
fn vdp2_fast_paths_match_general_paths_bit_exact_for_nbg_and_rbg() {
    let mut vdp = SaturnVdp::new();
    vdp.vdp2.reg_write_u16(vdp2_reg::TVMD, 0x8000); // 320x224
    vdp.vdp2.reg_write_u16(vdp2_reg::BGON, 0x0011); // NBG0 + RBG0
    vdp.vdp2.reg_write_u16(vdp2_reg::PRINA, 0x0004); // NBG0 pri 4
    vdp.vdp2.reg_write_u16(vdp2_reg::PRIR, 0x0002); // RBG0 pri 2
    vdp.vdp2.reg_write_u16(vdp2_reg::PNCN0, 0x8000); // 1-word PNB
    vdp.vdp2.reg_write_u16(vdp2_reg::PNCR, 0x8000);
    vdp.vdp2.reg_write_u16(vdp2_reg::MPABN0, 0x0101);
    vdp.vdp2.reg_write_u16(vdp2_reg::MPCDN0, 0x0101);
    vdp.vdp2.reg_write_u16(vdp2_reg::MPABRA, 0x0202);
    vdp.vdp2.reg_write_u16(vdp2_reg::MPCDRA, 0x0202);
    vdp.vdp2.reg_write_u16(vdp2_reg::SCXIN0, 5); // Non-tile-aligned scroll!
    vdp.vdp2.reg_write_u16(vdp2_reg::SCYIN0, 3);
    vdp.vdp2.reg_write_u16(vdp2_reg::RPTAL, (0x08000 >> 1) as u16);

    for i in 1..16u16 {
        vdp.vdp2
            .cram_write_u16(u32::from(i) * 2, encode_saturn_rgb555((i * 2) as u8, (31 - i) as u8, i as u8, false));
    }
    // Tile 1 (asymmetric pattern with H/V flip sensitivity and transparent nibbles)
    for y in 0..8u32 {
        for bx in 0..4u32 {
            let hi = ((y + bx) % 5) as u8;
            let lo = ((y * 2 + bx + 1) % 6) as u8;
            vdp.vdp2.vram_write_u8(0x0020 + y * 4 + bx, (hi << 4) | lo);
        }
    }
    // Fill NBG0 and RBG0 pages with mixed flips and palettes
    for idx in 0..256u32 {
        let flips = ((idx & 3) << 10) as u16;
        vdp.vdp2.vram_write_u16(0x02000 + idx * 2, flips | 0x0001);
        vdp.vdp2.vram_write_u16(0x04000 + idx * 2, flips | 0x0001);
    }
    write_rot_table(
        &mut vdp.vdp2,
        0x08000,
        -12.5,
        7.25,
        0.125,
        0.95,
        0.875,
        -0.25,
        [0.875, -0.25, 0.0, 0.25, 0.875, 0.0],
        1.0,
        1.0,
        0.0,
        0.0,
        0.0,
    );

    // Render via unwindowed fast paths
    let fast_rgba = vdp.render_frame().rgba.clone();

    // Enable an all-screen W0 window [0..=639, 0..=223] on both NBG0 & RBG0 to force the general path!
    vdp.vdp2.reg_write_u16(vdp2_reg::WPSX0, 0);
    vdp.vdp2.reg_write_u16(vdp2_reg::WPEX0, 700);
    vdp.vdp2.reg_write_u16(vdp2_reg::WPSY0, 0);
    vdp.vdp2.reg_write_u16(vdp2_reg::WPEY0, 223);
    vdp.vdp2.reg_write_u16(vdp2_reg::WCTLA, 0x0003); // NBG0 inside W0
    vdp.vdp2.reg_write_u16(vdp2_reg::WCTLC, 0x0003); // RBG0 inside W0
    let general_rgba = vdp.render_frame().rgba.clone();

    assert_eq!(
        fast_rgba, general_rgba,
        "NBG0/RBG0 4bpp fast paths must match general paths 100% bit-for-bit"
    );

    // Also verify 8bpp (256-color) + CNSM=1 fast paths match general paths 100% bit-for-bit!
    vdp.vdp2.reg_write_u16(vdp2_reg::CHCTLA, 0x0010); // NBG0 8bpp cell
    vdp.vdp2.reg_write_u16(vdp2_reg::CHCTLB, 0x1000); // RBG0 8bpp cell
    vdp.vdp2.reg_write_u16(vdp2_reg::PNCN0, 0xC000); // 1-word PNB + CNSM=1
    vdp.vdp2.reg_write_u16(vdp2_reg::PNCR, 0xC000);
    vdp.vdp2.reg_write_u16(vdp2_reg::WCTLA, 0x0000);
    vdp.vdp2.reg_write_u16(vdp2_reg::WCTLC, 0x0000);
    let fast_8bpp = vdp.render_frame().rgba.clone();

    vdp.vdp2.reg_write_u16(vdp2_reg::WCTLA, 0x0003);
    vdp.vdp2.reg_write_u16(vdp2_reg::WCTLC, 0x0003);
    let general_8bpp = vdp.render_frame().rgba.clone();
    assert_eq!(
        fast_8bpp, general_8bpp,
        "NBG0/RBG0 8bpp+CNSM fast paths must match general paths 100% bit-for-bit"
    );
}

/// Helper: extracts all Pass 0 (`rt = 1`) `SaturnVdp1Vertex` records emitted by `emit_gpu_commands`.
fn extract_pass0_vertices(cmd_buf: &GpuCommandBuffer) -> Vec<SaturnVdp1Vertex> {
    let mut in_pass0 = false;
    let mut verts = Vec::new();
    for cmd in cmd_buf.iter() {
        match cmd.opcode {
            GpuCommandOpcode::BeginPass => {
                let rt = u32::from_le_bytes([
                    cmd.payload[0],
                    cmd.payload[1],
                    cmd.payload[2],
                    cmd.payload[3],
                ]);
                in_pass0 = rt == VDP1_VIRTUAL_RTT_ID;
            }
            GpuCommandOpcode::EndPass => {
                in_pass0 = false;
            }
            GpuCommandOpcode::UploadVertices if in_pass0 => {
                let count = u32::from_le_bytes([
                    cmd.payload[4],
                    cmd.payload[5],
                    cmd.payload[6],
                    cmd.payload[7],
                ]) as usize;
                for i in 0..count {
                    let off = 8 + i * SHADER_SATURN_VDP1_VERTEX_STRIDE as usize;
                    verts.push(
                        SaturnVdp1Vertex::from_le_bytes(
                            &cmd.payload[off..off + SHADER_SATURN_VDP1_VERTEX_STRIDE as usize],
                        )
                        .expect("valid 48-byte SaturnVdp1Vertex"),
                    );
                }
            }
            _ => {}
        }
    }
    verts
}

/// Helper: counts Pass 0 (`rt = 1`) `DrawIndexed` commands and total indices emitted.
fn count_pass0_draws(cmd_buf: &GpuCommandBuffer) -> (usize, u32) {
    let mut in_pass0 = false;
    let mut draws = 0usize;
    let mut indices = 0u32;
    for cmd in cmd_buf.iter() {
        match cmd.opcode {
            GpuCommandOpcode::BeginPass => {
                let rt = u32::from_le_bytes([
                    cmd.payload[0],
                    cmd.payload[1],
                    cmd.payload[2],
                    cmd.payload[3],
                ]);
                in_pass0 = rt == VDP1_VIRTUAL_RTT_ID;
            }
            GpuCommandOpcode::EndPass => {
                in_pass0 = false;
            }
            GpuCommandOpcode::DrawIndexed if in_pass0 => {
                draws += 1;
                indices += u32::from_le_bytes([
                    cmd.payload[4],
                    cmd.payload[5],
                    cmd.payload[6],
                    cmd.payload[7],
                ]);
            }
            _ => {}
        }
    }
    (draws, indices)
}

#[test]
fn wgp1_inclusive_quad_extent_ndc_bounds_and_sprite_parity() {
    let mut vdp = SaturnVdp::new();
    // 320x240 progressive (matching `joengine/minimal`), RGB+Palette sprites enabled, prio 5.
    vdp.vdp2.reg_write_u16(vdp2_reg::TVMD, 0x8010);
    vdp.vdp2.reg_write_u16(vdp2_reg::SPCTL, 0x0020);
    vdp.vdp2.reg_write_u16(vdp2_reg::PRISA, 0x0505);
    vdp.vdp1.regs.ewrr = (40 << 9) | 239;

    let white = encode_saturn_rgb555(31, 31, 31, true);
    let red = encode_saturn_rgb555(31, 0, 0, true);
    // 8x8 solid red RGB555 texture at VRAM 0x1000.
    for i in 0..64u32 {
        vdp.vdp1.vram_write_u16(0x1000 + i * 2, red);
    }

    // 1. Axis-aligned untextured quad `(4,4)..(315,235)` (inclusive) + Normal 8x8 sprite at (16,16)
    //    + Scaled sprite (12..=27, 18..=21) + 1x1 polygon at (10,10).
    write_vdp1_cmd(&mut vdp.vdp1, 0x0000, vdp1_cmd_system_clip(319, 239));
    // Cmd 1: Polygon (COMM=4) `(4,4)..(315,235)`
    write_vdp1_cmd(
        &mut vdp.vdp1,
        0x0020,
        [0x0004, 0, 0x0000, white, 0, 0, 4, 4, 315, 4, 315, 235, 4, 235, 0, 0],
    );
    // Cmd 2: Normal Sprite (COMM=0) 8x8 at (16, 16) -> inclusive 16..=23, 16..=23
    write_vdp1_cmd(
        &mut vdp.vdp1,
        0x0040,
        [0x0000, 0, 0x0028, 0, 0x1000 >> 3, (1 << 8) | 8, 16, 16, 0, 0, 0, 0, 0, 0, 0, 0],
    );
    // Cmd 3: Scaled Sprite (COMM=1, ZP=0 2-point) `(12,18)..(27,21)`
    write_vdp1_cmd(
        &mut vdp.vdp1,
        0x0060,
        [0x0001, 0, 0x0028, 0, 0x1000 >> 3, (1 << 8) | 8, 12, 18, 0, 0, 27, 21, 0, 0, 0, 0],
    );
    // Cmd 4: Degenerate 1x1 polygon at (10, 10)
    write_vdp1_cmd(
        &mut vdp.vdp1,
        0x0080,
        [0x0004, 0, 0x0000, white, 0, 0, 10, 10, 10, 10, 10, 10, 10, 10, 0, 0],
    );
    write_vdp1_cmd(&mut vdp.vdp1, 0x00A0, vdp1_cmd_end());

    vdp.vdp1_reg_write_u16(vdp1_reg::PTMR, 1);

    // SW rasterizer draws inclusive pixels 4..=315 and 4..=235, leaving 3 and 316 / 236 untouched.
    assert_eq!(vdp.vdp1.read_draw_pixel(4, 4), white);
    assert_eq!(vdp.vdp1.read_draw_pixel(315, 235), white);
    assert_eq!(vdp.vdp1.read_draw_pixel(3, 4), 0);
    assert_eq!(vdp.vdp1.read_draw_pixel(316, 235), 0);
    assert_eq!(vdp.vdp1.read_draw_pixel(315, 236), 0);

    let mut cmd_buf = GpuCommandBuffer::with_capacity(4096);
    vdp.emit_gpu_commands(&mut cmd_buf, ShaderPipelineId::SaturnVdp1);
    let verts = extract_pass0_vertices(&cmd_buf);
    assert_eq!(verts.len(), 16, "expected 4 quads = 16 vertices in Pass 0");

    let ndc_x = |px: f32| (px / 320.0) * 2.0 - 1.0;
    let ndc_y = |py: f32| 1.0 - (py / 240.0) * 2.0;

    // Quad 0: `(4,4)..(315,235)` MUST expand cleanly to `(4,4)..(316,236)`!
    let q0 = &verts[0..4];
    assert!((q0[0].pos[0] - ndc_x(4.0)).abs() < 1e-5);
    assert!((q0[0].pos[1] - ndc_y(4.0)).abs() < 1e-5);
    assert!((q0[1].pos[0] - ndc_x(316.0)).abs() < 1e-5);
    assert!((q0[1].pos[1] - ndc_y(4.0)).abs() < 1e-5);
    assert!((q0[2].pos[0] - ndc_x(316.0)).abs() < 1e-5);
    assert!((q0[2].pos[1] - ndc_y(236.0)).abs() < 1e-5);
    assert!((q0[3].pos[0] - ndc_x(4.0)).abs() < 1e-5);
    assert!((q0[3].pos[1] - ndc_y(236.0)).abs() < 1e-5);

    // Quad 1: Normal 8x8 sprite at (16,16) MUST span exactly `(16,16)..(24,24)` (not double-expanded!).
    let q1 = &verts[4..8];
    assert!((q1[0].pos[0] - ndc_x(16.0)).abs() < 1e-5);
    assert!((q1[0].pos[1] - ndc_y(16.0)).abs() < 1e-5);
    assert!((q1[2].pos[0] - ndc_x(24.0)).abs() < 1e-5);
    assert!((q1[2].pos[1] - ndc_y(24.0)).abs() < 1e-5);

    // Quad 2: Scaled sprite `(12,18)..(27,21)` MUST span exactly `(12,18)..(28,22)`!
    let q2 = &verts[8..12];
    assert!((q2[0].pos[0] - ndc_x(12.0)).abs() < 1e-5);
    assert!((q2[0].pos[1] - ndc_y(18.0)).abs() < 1e-5);
    assert!((q2[2].pos[0] - ndc_x(28.0)).abs() < 1e-5);
    assert!((q2[2].pos[1] - ndc_y(22.0)).abs() < 1e-5);

    // Quad 3: 1x1 polygon at (10,10) MUST span `(10,10)..(11,11)`!
    let q3 = &verts[12..16];
    assert!((q3[0].pos[0] - ndc_x(10.0)).abs() < 1e-5);
    assert!((q3[0].pos[1] - ndc_y(10.0)).abs() < 1e-5);
    assert!((q3[2].pos[0] - ndc_x(11.0)).abs() < 1e-5);
    assert!((q3[2].pos[1] - ndc_y(11.0)).abs() < 1e-5);

    // General distorted trapezoid `(40,20)-(60,20)-(80,60)-(20,60)` expands outward to cover
    // top row `y = 20.0`, bottom row `y = 61.0`, and right corner `x > 80.5`.
    let trap = emitter::expand_inclusive_quad([[40.0, 20.0], [60.0, 20.0], [80.0, 60.0], [20.0, 60.0]]);
    assert!((trap[0][1] - 20.0).abs() < 1e-4, "top edge must stay at y=20.0: {trap:?}");
    assert!((trap[1][1] - 20.0).abs() < 1e-4, "top edge must stay at y=20.0: {trap:?}");
    assert!((trap[2][1] - 61.0).abs() < 1e-4, "bottom edge must expand to y=61.0: {trap:?}");
    assert!((trap[3][1] - 61.0).abs() < 1e-4, "bottom edge must expand to y=61.0: {trap:?}");
    assert!(trap[2][0] > 80.5, "bottom-right corner must enclose pixel center 80.5: {trap:?}");
    assert!(trap[3][0] < 20.5, "bottom-left corner must enclose pixel center 20.5: {trap:?}");
}

#[test]
fn vdp1_distorted_perspective_quad_has_zero_interior_diagonal_holes() {
    let mut vdp = SaturnVdp::new();
    setup_basic_vdp2(&mut vdp, 5);

    let solid_tex_px = encode_saturn_rgb555(18, 24, 30, true);
    let bg_px = encode_saturn_rgb555(20, 20, 20, true);
    let fg_px = encode_saturn_rgb555(0, 30, 10, true);
    for i in 0..64u32 {
        vdp.vdp1.vram_write_u16(0x1000 + i * 2, solid_tex_px);
    }

    // 1. 45-degree rotated square (worst case for diagonal 8-connected line stepping cracks!):
    //    Center (60, 60), radius 40 -> A=(60,20), B=(100,60), C=(60,100), D=(20,60).
    write_vdp1_cmd(&mut vdp.vdp1, 0x0000, vdp1_cmd_system_clip(319, 223));
    write_vdp1_cmd(
        &mut vdp.vdp1,
        0x0020,
        [
            0x0002,       // Distorted sprite (textured)
            0,
            0x0028,       // CM=5 (RGB555)
            0,
            0x1000 >> 3,
            (1 << 8) | 8, // 8x8
            60,
            20,
            100,
            60,
            60,
            100,
            20,
            60,
            0,
            0,
        ],
    );
    write_vdp1_cmd(&mut vdp.vdp1, 0x0040, vdp1_cmd_end());
    vdp.vdp1_reg_write_u16(vdp1_reg::PTMR, 1);

    let mut holes_diamond = 0usize;
    let mut interior_checked = 0usize;
    for y in 20..=100i32 {
        for x in 20..=100i32 {
            let manhattan = (x - 60).abs() + (y - 60).abs();
            let px = vdp.vdp1.read_draw_pixel(x as usize, y as usize);
            if manhattan <= 40 {
                interior_checked += 1;
                if px != solid_tex_px {
                    holes_diamond += 1;
                }
            } else if manhattan > 41 {
                assert_eq!(px, 0, "exterior pixel ({x},{y}) leaked outside diamond");
            }
        }
    }
    assert!(interior_checked > 3000);
    assert_eq!(
        holes_diamond, 0,
        "45-degree distorted quad had {holes_diamond} interior black holes!"
    );

    // 2. Tilted perspective floor tile (as in `jo_transparency`):
    //    A=(180, 30), B=(270, 58), C=(225, 165), D=(115, 122).
    let pts = [[180i32, 30], [270, 58], [225, 165], [115, 122]];
    vdp.vdp1.erase_draw_fb();
    write_vdp1_cmd(&mut vdp.vdp1, 0x0000, vdp1_cmd_system_clip(319, 223));
    write_vdp1_cmd(
        &mut vdp.vdp1,
        0x0020,
        [
            0x0002,
            0,
            0x0028,
            0,
            0x1000 >> 3,
            (1 << 8) | 8,
            pts[0][0] as u16,
            pts[0][1] as u16,
            pts[1][0] as u16,
            pts[1][1] as u16,
            pts[2][0] as u16,
            pts[2][1] as u16,
            pts[3][0] as u16,
            pts[3][1] as u16,
            0,
            0,
        ],
    );
    write_vdp1_cmd(&mut vdp.vdp1, 0x0040, vdp1_cmd_end());
    vdp.vdp1_reg_write_u16(vdp1_reg::PTMR, 1);

    let edge_fn = |p: [i32; 2], q: [i32; 2], x: i32, y: i32| -> i64 {
        (q[0] - p[0]) as i64 * (y - p[1]) as i64 - (q[1] - p[1]) as i64 * (x - p[0]) as i64
    };
    let mut holes_persp = 0usize;
    let mut persp_checked = 0usize;
    for y in 30..=165i32 {
        for x in 115..=270i32 {
            let inside = edge_fn(pts[0], pts[1], x, y) >= 0
                && edge_fn(pts[1], pts[2], x, y) >= 0
                && edge_fn(pts[2], pts[3], x, y) >= 0
                && edge_fn(pts[3], pts[0], x, y) >= 0;
            if inside {
                persp_checked += 1;
                if vdp.vdp1.read_draw_pixel(x as usize, y as usize) != solid_tex_px {
                    holes_persp += 1;
                }
            }
        }
    }
    assert!(persp_checked > 8000);
    assert_eq!(
        holes_persp, 0,
        "perspective floor quad had {holes_persp} interior diagonal holes!"
    );

    // 3. Half-transparent distorted quad over solid background MUST NOT double-blend along
    //    the shared triangle diagonal or perimeter edges!
    vdp.vdp1.erase_draw_fb();
    write_vdp1_cmd(&mut vdp.vdp1, 0x0000, vdp1_cmd_system_clip(319, 223));
    write_vdp1_cmd(
        &mut vdp.vdp1,
        0x0020,
        [0x0004, 0, 0x0000, bg_px, 0, 0, 10, 10, 120, 10, 120, 120, 10, 120, 0, 0],
    );
    write_vdp1_cmd(
        &mut vdp.vdp1,
        0x0040,
        [0x0004, 0, 0x0003, fg_px, 0, 0, 60, 20, 100, 60, 60, 100, 20, 60, 0, 0],
    );
    write_vdp1_cmd(&mut vdp.vdp1, 0x0060, vdp1_cmd_end());
    vdp.vdp1_reg_write_u16(vdp1_reg::PTMR, 1);

    let expected_half = rgb555_half_blend(fg_px, bg_px);
    for y in 20..=100i32 {
        for x in 20..=100i32 {
            if (x - 60).abs() + (y - 60).abs() <= 40 {
                assert_eq!(
                    vdp.vdp1.read_draw_pixel(x as usize, y as usize),
                    expected_half,
                    "pixel ({x},{y}) was missed or double-blended on half-transparent distorted quad"
                );
            }
        }
    }
}

#[test]
fn spctl_spclmd_and_priority_zero_parity_between_vdp2_render_and_emitter() {
    let mut vdp = SaturnVdp::new();
    vdp.vdp2.reg_write_u16(vdp2_reg::TVMD, 0x8000); // 320x224 progressive
    vdp.vdp2.reg_write_u16(vdp2_reg::PRISA, 0x0606); // pri[0]=6, pri[1]=6
    vdp.vdp2.reg_write_u16(vdp2_reg::PRISB, 0x0000); // pri[2]=0, pri[3]=0
    vdp.vdp2.cram_write_u16(2, encode_saturn_rgb555(0, 31, 0, false)); // CRAM[1] = green
    vdp.vdp1.regs.ewrr = (40 << 9) | 223;

    let rgb_red = encode_saturn_rgb555(31, 0, 0, true); // 0x801F (MSB=1)
    let rgb_blue = encode_saturn_rgb555(0, 0, 31, true); // 0xFC00 (MSB=1)
    let pal_green: u16 = 0x0001; // palette index 1, pri_idx=0 in SPTYPE 0

    // 8x8 RGB555 red texture at VRAM 0x1000
    for i in 0..64u32 {
        vdp.vdp1.vram_write_u16(0x1000 + i * 2, rgb_red);
    }

    // Draw 3 non-overlapping VDP1 primitives:
    //   1) Textured RGB555 red sprite at (10..=17, 10..=17)
    //   2) Untextured RGB555 blue polygon at (40..=55, 10..=25)
    //   3) Untextured palette green polygon at (80..=95, 10..=25)
    write_vdp1_cmd(&mut vdp.vdp1, 0x0000, vdp1_cmd_system_clip(319, 223));
    write_vdp1_cmd(
        &mut vdp.vdp1,
        0x0020,
        [0x0000, 0, 0x0028, 0, 0x1000 >> 3, (1 << 8) | 8, 10, 10, 0, 0, 0, 0, 0, 0, 0, 0],
    );
    write_vdp1_cmd(
        &mut vdp.vdp1,
        0x0040,
        [0x0004, 0, 0x0000, rgb_blue, 0, 0, 40, 10, 55, 10, 55, 25, 40, 25, 0, 0],
    );
    write_vdp1_cmd(
        &mut vdp.vdp1,
        0x0060,
        [0x0004, 0, 0x0000, pal_green, 0, 0, 80, 10, 95, 10, 95, 25, 80, 25, 0, 0],
    );
    write_vdp1_cmd(&mut vdp.vdp1, 0x0080, vdp1_cmd_end());
    vdp.vdp1_reg_write_u16(vdp1_reg::PTMR, 1);

    let px_at = |rgba: &[u8], x: usize, y: usize| -> [u8; 4] {
        let o = (y * 320 + x) * 4;
        [rgba[o], rgba[o + 1], rgba[o + 2], rgba[o + 3]]
    };

    // Case A: `SPCTL = 0x0000` (`SPCLMD = 0`, palette-only mode, `PRISB = 0`):
    //   RGB555 sprites decode as pri_idx 2/3 -> priority 0 (hidden), while palette green (pri 6) is visible!
    vdp.vdp2.reg_write_u16(vdp2_reg::SPCTL, 0x0000);
    assert_eq!(decode_vdp1_texel_rgba8888(&vdp.vdp2, rgb_red, false), [0, 0, 0, 0]);
    assert_eq!(decode_vdp1_texel_rgba8888(&vdp.vdp2, pal_green, false), [0, 255, 0, 255]);
    {
        let sw = vdp.render_frame();
        assert_eq!(px_at(&sw.rgba, 12, 12), [0, 0, 0, 255]); // RGB555 red hidden
        assert_eq!(px_at(&sw.rgba, 45, 15), [0, 0, 0, 255]); // RGB555 blue hidden
        assert_eq!(px_at(&sw.rgba, 85, 15), [0, 255, 0, 255]); // palette green visible
    }
    let mut gpu = GpuCommandBuffer::with_capacity(4096);
    vdp.emit_gpu_commands(&mut gpu, ShaderPipelineId::SaturnVdp1);
    let (draws_a, indices_a) = count_pass0_draws(&gpu);
    assert_eq!(draws_a, 1, "only palette green quad should draw when SPCLMD=0");
    assert_eq!(indices_a, 6);

    // Case B: `SPCTL = 0x0020` (`SPCLMD = 1`, RGB + Palette mixed):
    //   ALL 3 quads MUST render in BOTH SW FB and WGP1 Pass 0!
    vdp.vdp2.reg_write_u16(vdp2_reg::SPCTL, 0x0020);
    assert_eq!(decode_vdp1_texel_rgba8888(&vdp.vdp2, rgb_red, false), [255, 0, 0, 255]);
    {
        let sw = vdp.render_frame();
        assert_eq!(px_at(&sw.rgba, 12, 12), [255, 0, 0, 255]);
        assert_eq!(px_at(&sw.rgba, 45, 15), [0, 0, 255, 255]);
        assert_eq!(px_at(&sw.rgba, 85, 15), [0, 255, 0, 255]);
    }
    vdp.emit_gpu_commands(&mut gpu, ShaderPipelineId::SaturnVdp1);
    let (_draws_b, indices_b) = count_pass0_draws(&gpu);
    assert_eq!(indices_b, 18, "all 3 quads (18 indices) must draw when SPCLMD=1");

    // Case C: `PRISA = 0x0000` (all sprite priorities 0):
    //   ALL 3 quads MUST be hidden in BOTH SW FB and WGP1 Pass 0!
    vdp.vdp2.reg_write_u16(vdp2_reg::PRISA, 0x0000);
    assert_eq!(decode_vdp1_texel_rgba8888(&vdp.vdp2, rgb_red, false), [0, 0, 0, 0]);
    assert_eq!(decode_vdp1_texel_rgba8888(&vdp.vdp2, pal_green, false), [0, 0, 0, 0]);
    {
        let sw = vdp.render_frame();
        assert_eq!(px_at(&sw.rgba, 12, 12), [0, 0, 0, 255]);
        assert_eq!(px_at(&sw.rgba, 45, 15), [0, 0, 0, 255]);
        assert_eq!(px_at(&sw.rgba, 85, 15), [0, 0, 0, 255]);
    }
    vdp.emit_gpu_commands(&mut gpu, ShaderPipelineId::SaturnVdp1);
    let (draws_c, indices_c) = count_pass0_draws(&gpu);
    assert_eq!(draws_c, 0, "priority-0 sprites must emit 0 Pass 0 draws");
    assert_eq!(indices_c, 0);
}

#[test]
fn wgp1_emitter_texture_cache_cap_below_host_lru_limit() {
    // Cap must stay strictly below HostWgpuRenderer's 256-entry LRU limit.
    const HOST_LRU_CAP: usize = 256;
    const {
        assert!(MAX_UPLOADED_TEX_HASHES < HOST_LRU_CAP);
    }
    assert_eq!(MAX_UPLOADED_TEX_HASHES, 224);

    let mut vdp = SaturnVdp::new();
    setup_basic_vdp2(&mut vdp, 5);

    // Sentinel sprite texture at VRAM 0x1000 (unchanged across all frames) + changing sprite at 0x1100.
    let sentinel_px = encode_saturn_rgb555(31, 31, 0, true);
    for i in 0..64u32 {
        vdp.vdp1.vram_write_u16(0x1000 + i * 2, sentinel_px);
    }
    write_vdp1_cmd(&mut vdp.vdp1, 0x0000, vdp1_cmd_system_clip(319, 223));
    write_vdp1_cmd(
        &mut vdp.vdp1,
        0x0020,
        [0x0000, 0, 0x0028, 0, 0x1000 >> 3, (1 << 8) | 8, 8, 8, 0, 0, 0, 0, 0, 0, 0, 0],
    );
    write_vdp1_cmd(
        &mut vdp.vdp1,
        0x0040,
        [0x0000, 0, 0x0028, 0, 0x1100 >> 3, (1 << 8) | 8, 32, 8, 0, 0, 0, 0, 0, 0, 0, 0],
    );
    write_vdp1_cmd(&mut vdp.vdp1, 0x0060, vdp1_cmd_end());

    let mut gpu = GpuCommandBuffer::with_capacity(8192);
    let count_uploads = |buf: &GpuCommandBuffer| -> usize {
        buf.iter()
            .filter(|c| c.opcode == GpuCommandOpcode::UploadTexture)
            .count()
    };

    // Frame 0 uploads sentinel + dynamic sprite + VDP2 back = 3 textures.
    vdp.vdp1.vram_write_u16(0x1100, encode_saturn_rgb555(1, 0, 0, true));
    vdp.vdp1_reg_write_u16(vdp1_reg::PTMR, 1);
    vdp.emit_gpu_commands(&mut gpu, ShaderPipelineId::SaturnVdp1);
    assert_eq!(count_uploads(&gpu), 3);

    // Repeating the identical frame emits 0 texture uploads (cache hit).
    vdp.emit_gpu_commands(&mut gpu, ShaderPipelineId::SaturnVdp1);
    assert_eq!(count_uploads(&gpu), 0);

    // Cycle > MAX_UPLOADED_TEX_HASHES unique textures (still < 256 host LRU cap) and verify
    // the emitter prunes and re-uploads all 3 active textures (including sentinel) before 256!
    let mut saw_prune_reupload = false;
    for step in 1..=(HOST_LRU_CAP - 10) {
        let r = (step & 31) as u8;
        let g = ((step >> 5) & 31) as u8;
        let b = (1 + ((step >> 10) & 15)) as u8;
        vdp.vdp1.vram_write_u16(0x1100, encode_saturn_rgb555(r, g, b, true));
        vdp.vdp1_reg_write_u16(vdp1_reg::PTMR, 1);
        vdp.emit_gpu_commands(&mut gpu, ShaderPipelineId::SaturnVdp1);
        if count_uploads(&gpu) >= 3 {
            saw_prune_reupload = true;
            assert!(
                step <= MAX_UPLOADED_TEX_HASHES + 2,
                "pruning occurred too late at step {step}"
            );
            break;
        }
    }
    assert!(
        saw_prune_reupload,
        "emitter must prune and re-upload sentinel texture before reaching host 256-entry LRU cap"
    );
}
