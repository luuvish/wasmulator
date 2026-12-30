// SPDX-License-Identifier: MIT
//! Comprehensive unit tests for `wasmulator-dc-pvr2` (PowerVR2 CLX2 TA, Texture Decoder,
//! Holly/SPG/Fog/Palette Registers, 8 MiB VRAM, SW OIT+Modifier+Fog+PT Rasterizer, Locked
//! `WGP1` Emitter, Virtual RTTs, and `serde` SaveStates).

use alloc::vec::Vec;
use wasmulator_core_api::{GpuCommandBuffer, GpuCommandOpcode, ShaderPipelineId};

use crate::*;

/// Configures a compact `64 × 64` render target for fast deterministic rasterizer tests.
fn setup_small_pvr2(w: u16, h: u16) -> Pvr2 {
    let mut pvr = Pvr2::new();
    pvr.mmio_write_u32(reg::FB_X_CLIP, (w as u32 - 1) << 16);
    pvr.mmio_write_u32(reg::FB_Y_CLIP, (h as u32 - 1) << 16);
    // RGB565 read & write
    pvr.mmio_write_u32(reg::FB_R_CTRL, 0x0000_0005);
    pvr.mmio_write_u32(reg::FB_W_CTRL, 0x0000_0001);
    pvr.mmio_write_u32(reg::FB_W_LINESTRIDE, ((w as u32) * 2) / 8);
    let x_dwords = ((w as u32) / 2).saturating_sub(1);
    pvr.mmio_write_u32(
        reg::FB_R_SIZE,
        (1 << 20) | (((h as u32) - 1) << 10) | x_dwords,
    );
    pvr.mmio_write_u32(reg::VO_BORDER_COL, 0x0000_0000);
    pvr.mmio_write_u32(reg::ISP_BACKGND_D, 0.0f32.to_bits());
    pvr
}

/// Default ISP word: depth_func = 6 (GEq), cull = 0 (Disabled), z_write = enabled.
const ISP_GEQ: u32 = 6 << 29;
/// Default TSP word: src = SrcAlpha (4), dst = InvSrcAlpha (5), fog = Off (2), use_alpha = 1,
/// tex_env = ModulateAlpha (3), 8×8 texture.
const TSP_ALPHA_NOFOG: u32 = (4 << 29) | (5 << 26) | (2 << 22) | (1 << 20) | (3 << 6);

fn px_at(pvr: &Pvr2, x: u16, y: u16) -> [u8; 4] {
    let off = (y as usize * pvr.rasterizer.width as usize + x as usize) * 4;
    [
        pvr.rasterizer.framebuffer[off],
        pvr.rasterizer.framebuffer[off + 1],
        pvr.rasterizer.framebuffer[off + 2],
        pvr.rasterizer.framebuffer[off + 3],
    ]
}

#[test]
fn holly_registers_id_spg_and_vram_views() {
    let mut pvr = Pvr2::new();
    assert_eq!(pvr.mmio_read_u32(reg::PVR2_MMIO_BASE + reg::ID), 0x17FD_11DB);
    assert_eq!(pvr.mmio_read_u32(reg::ID), PVR2_ID_VALUE);
    assert_eq!(pvr.mmio_read_u32(reg::REVISION), PVR2_REVISION_VALUE);

    // ID is read-only
    pvr.mmio_write_u32(reg::ID, 0xDEAD_BEEF);
    assert_eq!(pvr.mmio_read_u32(reg::ID), 0x17FD_11DB);

    // Display defaults: 640×480 VGA
    assert_eq!(pvr.regs.display_dimensions(), (640, 480));
    assert!(pvr.regs.is_vga());

    // SPG scanline stepping triggers VBlankIn, VBlankOut, and HBlankIn
    pvr.mmio_write_u32(reg::SPG_LOAD, (19 << 16) | 857); // 20 lines
    pvr.mmio_write_u32(reg::SPG_VBLANK_INT, (2 << 16) | 16);
    pvr.mmio_write_u32(reg::SPG_HBLANK_INT, 5); // mode 0: trigger on line 5
    let mut saw_vb_in = false;
    let mut saw_vb_out = false;
    let mut saw_hb = false;
    for _ in 0..25 {
        pvr.step_scanline();
        let irqs = pvr.take_interrupts();
        saw_vb_in |= irqs.vblank_in;
        saw_vb_out |= irqs.vblank_out;
        saw_hb |= irqs.hblank_in;
    }
    assert!(saw_vb_in && saw_vb_out && saw_hb);

    // 8 MiB VRAM 64-bit linear vs 32-bit bank-interleaved bijection
    for addr in [0x0000_0000u32, 0x0000_0004, 0x0012_3458, 0x0040_0000, 0x0040_0004, 0x007F_FFFC] {
        let a64 = map_32bit_to_64bit(addr) as u32;
        assert_eq!(map_64bit_to_32bit(a64) as u32, addr);
    }
    // Writing via 32-bit bank 0 word 0 (0x000000) maps to 64-bit offset 0x000000,
    // writing via 32-bit bank 1 word 0 (0x400000) maps to 64-bit offset 0x000004!
    pvr.vram32_write_u32(0x0000_0000, 0x1122_3344);
    pvr.vram32_write_u32(0x0040_0000, 0x5566_7788);
    assert_eq!(pvr.vram.read64_u32(0x0000_0000), 0x1122_3344);
    assert_eq!(pvr.vram.read64_u32(0x0000_0004), 0x5566_7788);
    assert_eq!(pvr.vram32_read_u32(0x0000_0000), 0x1122_3344);
    assert_eq!(pvr.vram32_read_u32(0x0040_0000), 0x5566_7788);
    assert!(pvr.vram.is_range_dirty(0, 8));
}

#[test]
fn ta_parses_all_five_lists_control_cmds_and_dma_chunking() {
    let mut pvr = setup_small_pvr2(64, 64);
    pvr.mmio_write_u32(reg::TA_LIST_INIT, 0x8000_0000);

    // User Tile Clip & Object List Set
    pvr.ta_submit_words(&ta_cmd_user_tile_clip(1, 1, 2, 2));
    assert_eq!(
        pvr.ta.user_clip,
        TileClipRect {
            min_x: 32,
            min_y: 32,
            max_x: 96,
            max_y: 96
        }
    );
    pvr.ta_submit_words(&ta_cmd_object_list_set(0x0012_3400));
    assert_eq!(pvr.ta.object_list_set_addr, 0x0012_3400);

    // Submit 1 triangle in each of the 5 lists via unaligned DMA stream chunks (7 bytes at a time!)
    let mut stream = Vec::new();
    let push_w = |s: &mut Vec<u8>, w: [u32; 8]| {
        for word in w {
            s.extend_from_slice(&word.to_le_bytes());
        }
    };

    // 0: Opaque
    push_w(&mut stream, ta_cmd_polygon_global(0, ListType::Opaque, ISP_GEQ, TSP_ALPHA_NOFOG, 0));
    push_w(&mut stream, ta_vtx_type0(0.0, 0.0, 0.5, 0xFFFF_0000, false));
    push_w(&mut stream, ta_vtx_type0(32.0, 0.0, 0.5, 0xFFFF_0000, false));
    push_w(&mut stream, ta_vtx_type0(0.0, 32.0, 0.5, 0xFFFF_0000, true));
    push_w(&mut stream, ta_cmd_end_of_list());

    // 1: Opaque Modifier Volume
    push_w(
        &mut stream,
        ta_cmd_polygon_global(0, ListType::OpaqueModifierVolume, 1 << 29, 0, 0),
    );
    let (mv0, mv1) = ta_vtx_type17_mv([0.0, 0.0, 0.8], [32.0, 0.0, 0.8], [0.0, 32.0, 0.8], true);
    push_w(&mut stream, mv0);
    push_w(&mut stream, mv1);
    push_w(&mut stream, ta_cmd_end_of_list());

    // 2: Translucent
    push_w(
        &mut stream,
        ta_cmd_polygon_global(0, ListType::Translucent, ISP_GEQ, TSP_ALPHA_NOFOG, 0),
    );
    push_w(&mut stream, ta_vtx_type0(0.0, 0.0, 0.6, 0x8000_FF00, false));
    push_w(&mut stream, ta_vtx_type0(32.0, 0.0, 0.6, 0x8000_FF00, false));
    push_w(&mut stream, ta_vtx_type0(0.0, 32.0, 0.6, 0x8000_FF00, true));
    push_w(&mut stream, ta_cmd_end_of_list());

    // 3: Translucent Modifier Volume
    push_w(
        &mut stream,
        ta_cmd_polygon_global(0, ListType::TranslucentModifierVolume, 1 << 29, 0, 0),
    );
    let (tmv0, tmv1) =
        ta_vtx_type17_mv([0.0, 0.0, 0.9], [32.0, 0.0, 0.9], [0.0, 32.0, 0.9], true);
    push_w(&mut stream, tmv0);
    push_w(&mut stream, tmv1);
    push_w(&mut stream, ta_cmd_end_of_list());

    // 4: Punch-Through
    push_w(
        &mut stream,
        ta_cmd_polygon_global(0, ListType::PunchThrough, ISP_GEQ, TSP_ALPHA_NOFOG, 0),
    );
    push_w(&mut stream, ta_vtx_type0(0.0, 0.0, 0.7, 0xFF00_00FF, false));
    push_w(&mut stream, ta_vtx_type0(32.0, 0.0, 0.7, 0xFF00_00FF, false));
    push_w(&mut stream, ta_vtx_type0(0.0, 32.0, 0.7, 0xFF00_00FF, true));
    push_w(&mut stream, ta_cmd_end_of_list());

    for chunk in stream.chunks(7) {
        pvr.ta_submit_dma(chunk);
    }

    assert_eq!(pvr.ta.opaque.len(), 1);
    assert_eq!(pvr.ta.opaque_mv.len(), 1);
    assert_eq!(pvr.ta.translucent.len(), 1);
    assert_eq!(pvr.ta.translucent_mv.len(), 1);
    assert_eq!(pvr.ta.punch_through.len(), 1);
    assert_eq!(pvr.ta.lists_completed, 0b1_1111);

    let irqs = pvr.take_interrupts();
    assert!(irqs.end_of_opaque);
    assert!(irqs.end_of_opaque_mv);
    assert!(irqs.end_of_translucent);
    assert!(irqs.end_of_translucent_mv);
    assert!(irqs.end_of_punch_through);
}

#[test]
fn ta_parses_all_18_vertex_types_0_through_17() {
    let mut pvr = Pvr2::new();
    let check_vtype = |pvr: &mut Pvr2,
                       expected: u8,
                       para_low: u32,
                       list_type: ListType,
                       is_sprite: bool,
                       global_extra: Option<[u32; 8]>,
                       v_packets: &[[u32; 8]]| {
        pvr.ta.list_init();
        if is_sprite {
            pvr.ta_submit_words(&ta_cmd_sprite_global(
                para_low,
                list_type,
                ISP_GEQ,
                TSP_ALPHA_NOFOG,
                0,
                0xFFFF_8040,
                0x0010_2030,
            ));
        } else {
            let mut g = ta_cmd_polygon_global(para_low, list_type, ISP_GEQ, TSP_ALPHA_NOFOG, 0);
            if (para_low & (3 << 4)) == (2 << 4) && (para_low & (1 << 6)) == 0 {
                // IntensityMode1 non-two-volume face color (a,r,g,b)
                g[4] = 1.0f32.to_bits();
                g[5] = 0.8f32.to_bits();
                g[6] = 0.4f32.to_bits();
                g[7] = 0.2f32.to_bits();
            }
            pvr.ta_submit_words(&g);
            if let Some(ext) = global_extra {
                pvr.ta_submit_words(&ext);
            }
        }
        assert_eq!(pvr.ta.current_global.vertex_type(), expected, "vtype mismatch");
        for pkt in v_packets {
            pvr.ta_submit_words(pkt);
        }
        assert!(
            pvr.ta.total_triangles() >= 1,
            "vertex type {expected} produced no geometry"
        );
    };

    let v32 = |x: f32, y: f32, w4: u32, w5: u32, w6: u32, w7: u32, eos: bool| -> [u32; 8] {
        [
            (7 << 29) | if eos { 1 << 28 } else { 0 },
            x.to_bits(),
            y.to_bits(),
            0.5f32.to_bits(),
            w4,
            w5,
            w6,
            w7,
        ]
    };
    let uv16 = encode_uv16(0.5, 0.25);
    assert_eq!(decode_uv16(uv16), (0.5, 0.25));

    // Type 0: untextured packed
    check_vtype(
        &mut pvr,
        0,
        0,
        ListType::Opaque,
        false,
        None,
        &[
            v32(0.0, 0.0, 0, 0, 0xFFFF_0000, 0, false),
            v32(10.0, 0.0, 0, 0, 0xFFFF_0000, 0, false),
            v32(0.0, 10.0, 0, 0, 0xFFFF_0000, 0, true),
        ],
    );
    // Type 1: untextured floating
    check_vtype(
        &mut pvr,
        1,
        1 << 4,
        ListType::Opaque,
        false,
        None,
        &[
            v32(0.0, 0.0, 1.0f32.to_bits(), 1.0f32.to_bits(), 0, 0, false),
            v32(10.0, 0.0, 1.0f32.to_bits(), 1.0f32.to_bits(), 0, 0, false),
            v32(0.0, 10.0, 1.0f32.to_bits(), 1.0f32.to_bits(), 0, 0, true),
        ],
    );
    // Type 2: untextured intensity
    check_vtype(
        &mut pvr,
        2,
        2 << 4,
        ListType::Opaque,
        false,
        None,
        &[
            v32(0.0, 0.0, 0, 0, 0.5f32.to_bits(), 0, false),
            v32(10.0, 0.0, 0, 0, 0.5f32.to_bits(), 0, false),
            v32(0.0, 10.0, 0, 0, 0.5f32.to_bits(), 0, true),
        ],
    );
    assert!((pvr.ta.opaque[0].verts[0].base_color[0] - 0.4).abs() < 1e-4);

    // Type 3: textured packed 32-bit UV
    check_vtype(
        &mut pvr,
        3,
        1 << 3,
        ListType::Opaque,
        false,
        None,
        &[
            v32(0.0, 0.0, 0.25f32.to_bits(), 0.75f32.to_bits(), 0xFFFF_FFFF, 0, false),
            v32(10.0, 0.0, 1.0f32.to_bits(), 0, 0xFFFF_FFFF, 0, false),
            v32(0.0, 10.0, 0, 1.0f32.to_bits(), 0xFFFF_FFFF, 0, true),
        ],
    );
    assert_eq!(pvr.ta.opaque[0].verts[0].u, 0.25);

    // Type 4: textured packed 16-bit UV
    check_vtype(
        &mut pvr,
        4,
        (1 << 3) | 1,
        ListType::Opaque,
        false,
        None,
        &[
            v32(0.0, 0.0, uv16, 0, 0xFFFF_FFFF, 0, false),
            v32(10.0, 0.0, uv16, 0, 0xFFFF_FFFF, 0, false),
            v32(0.0, 10.0, uv16, 0, 0xFFFF_FFFF, 0, true),
        ],
    );
    assert_eq!(pvr.ta.opaque[0].verts[0].u, 0.5);
    assert_eq!(pvr.ta.opaque[0].verts[0].v, 0.25);

    // Type 5 & 6: 64B textured floating (32-bit & 16-bit UV)
    let fcol_half = [
        1.0f32.to_bits(),
        0.5f32.to_bits(),
        0.25f32.to_bits(),
        0.75f32.to_bits(),
        0,
        0,
        0,
        0,
    ];
    for (vt, uv_bit) in [(5u8, 0u32), (6u8, 1u32)] {
        check_vtype(
            &mut pvr,
            vt,
            (1 << 4) | (1 << 3) | uv_bit,
            ListType::Opaque,
            false,
            None,
            &[
                v32(0.0, 0.0, uv16, 0, 0, 0, false),
                fcol_half,
                v32(10.0, 0.0, uv16, 0, 0, 0, false),
                fcol_half,
                v32(0.0, 10.0, uv16, 0, 0, 0, true),
                fcol_half,
            ],
        );
    }

    // Type 7 & 8: textured intensity (32-bit & 16-bit UV) with 64B global + offset
    let off_global = [
        1.0f32.to_bits(),
        0.2f32.to_bits(),
        0.2f32.to_bits(),
        0.2f32.to_bits(),
        0,
        0,
        0,
        0,
    ];
    for (vt, uv_bit) in [(7u8, 0u32), (8u8, 1u32)] {
        check_vtype(
            &mut pvr,
            vt,
            (2 << 4) | (1 << 3) | (1 << 2) | uv_bit,
            ListType::Opaque,
            false,
            Some(off_global),
            &[
                v32(0.0, 0.0, uv16, 0, 1.0f32.to_bits(), 0.5f32.to_bits(), false),
                v32(10.0, 0.0, uv16, 0, 1.0f32.to_bits(), 0.5f32.to_bits(), false),
                v32(0.0, 10.0, uv16, 0, 1.0f32.to_bits(), 0.5f32.to_bits(), true),
            ],
        );
    }

    // Types 9 & 10: untextured two-volume packed & intensity
    check_vtype(
        &mut pvr,
        9,
        1 << 6,
        ListType::Opaque,
        false,
        None,
        &[
            v32(0.0, 0.0, 0xFFFF_0000, 0xFF00_00FF, 0, 0, false),
            v32(10.0, 0.0, 0xFFFF_0000, 0xFF00_00FF, 0, 0, false),
            v32(0.0, 10.0, 0xFFFF_0000, 0xFF00_00FF, 0, 0, true),
        ],
    );
    assert_eq!(pvr.ta.opaque[0].verts[0].base_color_1[2], 1.0);

    let tv_int_global = [
        1.0f32.to_bits(),
        1.0f32.to_bits(),
        0,
        0,
        1.0f32.to_bits(),
        0,
        0,
        1.0f32.to_bits(),
    ];
    check_vtype(
        &mut pvr,
        10,
        (1 << 6) | (2 << 4),
        ListType::Opaque,
        false,
        Some(tv_int_global),
        &[
            v32(0.0, 0.0, 1.0f32.to_bits(), 0.5f32.to_bits(), 0, 0, false),
            v32(10.0, 0.0, 1.0f32.to_bits(), 0.5f32.to_bits(), 0, 0, false),
            v32(0.0, 10.0, 1.0f32.to_bits(), 0.5f32.to_bits(), 0, 0, true),
        ],
    );
    assert!((pvr.ta.opaque[0].verts[0].base_color_1[2] - 0.5).abs() < 1e-4);

    // Types 11, 12, 13, 14: 64B textured two-volume (packed/intensity × 32-bit/16-bit UV)
    let tv_second = [uv16, 0, 0xFF00_FF00, 0, 0, 0, 0, 0];
    for (vt, col, uv_bit, ext) in [
        (11u8, 0u32, 0u32, None),
        (12u8, 0u32, 1u32, None),
        (13u8, 2u32, 0u32, Some(tv_int_global)),
        (14u8, 2u32, 1u32, Some(tv_int_global)),
    ] {
        check_vtype(
            &mut pvr,
            vt,
            (1 << 6) | (col << 4) | (1 << 3) | uv_bit,
            ListType::Opaque,
            false,
            ext,
            &[
                v32(0.0, 0.0, uv16, 0, 0xFFFF_FFFF, 0, false),
                tv_second,
                v32(10.0, 0.0, uv16, 0, 0xFFFF_FFFF, 0, false),
                tv_second,
                v32(0.0, 10.0, uv16, 0, 0xFFFF_FFFF, 0, true),
                tv_second,
            ],
        );
    }

    // Types 15 & 16: 64B Sprites (non-textured & textured) -> emit 2 triangles per quad
    let spr_w0 = [
        (7 << 29) | (1 << 28),
        0.0f32.to_bits(),
        0.0f32.to_bits(),
        0.5f32.to_bits(),
        16.0f32.to_bits(),
        0.0f32.to_bits(),
        0.5f32.to_bits(),
        16.0f32.to_bits(),
    ];
    let spr_w1 = [
        16.0f32.to_bits(),
        0.5f32.to_bits(),
        0.0f32.to_bits(),
        16.0f32.to_bits(),
        0,
        encode_uv16(0.0, 0.0),
        encode_uv16(1.0, 0.0),
        encode_uv16(1.0, 1.0),
    ];
    check_vtype(&mut pvr, 15, 0, ListType::Opaque, true, None, &[spr_w0, spr_w1]);
    assert_eq!(pvr.ta.opaque.len(), 2);
    check_vtype(&mut pvr, 16, 1 << 3, ListType::Opaque, true, None, &[spr_w0, spr_w1]);
    assert_eq!(pvr.ta.opaque.len(), 2);
    assert_eq!(pvr.ta.opaque[1].verts[2].v, 1.0); // computed uv_d.v = va + vc - vb

    // Type 17: 64B Modifier Volume polygon
    let (mv0, mv1) = ta_vtx_type17_mv([0.0, 0.0, 0.8], [16.0, 0.0, 0.8], [0.0, 16.0, 0.8], true);
    check_vtype(
        &mut pvr,
        17,
        0,
        ListType::OpaqueModifierVolume,
        false,
        None,
        &[mv0, mv1],
    );
    assert_eq!(pvr.ta.opaque_mv.len(), 1);
}

#[test]
fn texture_decoder_twiddled_vq_yuv_palette_stride_mipmaps_and_hash_dedup() {
    let mut pvr = Pvr2::new();

    // 1. Morton Z-order verification: y in even bits, x in odd bits
    assert_eq!(twiddle_index(0, 0, 8, 8), 0);
    assert_eq!(twiddle_index(0, 1, 8, 8), 1);
    assert_eq!(twiddle_index(1, 0, 8, 8), 2);
    assert_eq!(twiddle_index(1, 1, 8, 8), 3);
    // Non-square 16×8 tile layout
    assert_eq!(twiddle_index(8, 0, 16, 8), 64);

    // 2. Twiddled 8×8 RGB565 texture at VRAM 0x1000 + duplicate at 0x2000 for 64-bit hash dedup
    let mut fill_twiddled_rgb565 = |base: u32| {
        for y in 0..8u32 {
            for x in 0..8u32 {
                let tw = twiddle_index(x, y, 8, 8);
                let col = if (x + y) % 2 == 0 { 0xF800u16 } else { 0x001Fu16 }; // Red / Blue
                pvr.vram.write64_u16(base + tw * 2, col);
            }
        }
    };
    fill_twiddled_rgb565(0x1000);
    fill_twiddled_rgb565(0x2000);

    let tsp_8x8 = 0u32; // u=8, v=8
    let tcw_a = (1 << 27) | (0x1000 >> 3); // RGB565 twiddled
    let tcw_b = (1 << 27) | (0x2000 >> 3);
    let desc_a = TextureDescriptor::from_tsp_tcw(tsp_8x8, tcw_a);
    let desc_b = TextureDescriptor::from_tsp_tcw(tsp_8x8, tcw_b);
    let hash_a = pvr.tex_cache.get_or_decode(desc_a, &pvr.vram, &pvr.regs);
    let hash_b = pvr.tex_cache.get_or_decode(desc_b, &pvr.vram, &pvr.regs);
    assert_eq!(hash_a, hash_b, "identical textures must deduplicate via 64-bit hash");
    assert_eq!(pvr.tex_cache.len(), 1);
    let tex_a = pvr.tex_cache.get(hash_a).unwrap();
    assert_eq!(&tex_a.rgba[0..4], &[255, 0, 0, 255]); // (0,0) red
    assert_eq!(&tex_a.rgba[4..8], &[0, 0, 255, 255]); // (1,0) blue

    // 3. VQ 256-entry 2×2 codebook decompression (8×8 ARGB4444)
    let vq_base = 0x1_0000u32;
    // Codebook entry 7: (0,0)=Red, (0,1)=Green, (1,0)=Blue, (1,1)=White
    let cb7 = vq_base + 7 * 8;
    pvr.vram.write64_u16(cb7, 0xFF00); // (0,0) ARGB4444 red
    pvr.vram.write64_u16(cb7 + 2, 0xF0F0); // (0,1) green
    pvr.vram.write64_u16(cb7 + 4, 0xF00F); // (1,0) blue
    pvr.vram.write64_u16(cb7 + 6, 0xFFFF); // (1,1) white
    // Index map starts at vq_base + 2048; put code 7 at block (0,0)
    pvr.vram.write64_u8(vq_base + 2048, 7);
    let tcw_vq = (1 << 30) | (2 << 27) | (vq_base >> 3); // VQ + ARGB4444
    let vq_rgba = decode_texture_rgba8888(
        &TextureDescriptor::from_tsp_tcw(tsp_8x8, tcw_vq),
        &pvr.vram,
        &pvr.regs,
    );
    assert_eq!(&vq_rgba[0..4], &[255, 0, 0, 255]); // (0,0) red
    assert_eq!(&vq_rgba[4..8], &[0, 0, 255, 255]); // (1,0) blue
    assert_eq!(&vq_rgba[(8 * 4)..(8 * 4 + 4)], &[0, 255, 0, 255]); // (0,1) green
    assert_eq!(&vq_rgba[(9 * 4)..(9 * 4 + 4)], &[255, 255, 255, 255]); // (1,1) white

    // 4. YUV422 → RGBA decode (neutral chroma U=128, V=128, Y0=200, Y1=50)
    let (y0_px, y1_px) = decode_yuv422_pair((200 << 8) | 128, (50 << 8) | 128);
    assert_eq!(y0_px, [200, 200, 200, 255]);
    assert_eq!(y1_px, [50, 50, 50, 255]);
    let yuv_base = 0x2_0000u32;
    pvr.vram.write64_u16(yuv_base, (200 << 8) | 128);
    pvr.vram.write64_u16(yuv_base + 2, (50 << 8) | 128);
    // Non-twiddled YUV422 (scan_order = 1)
    let tcw_yuv = (3 << 27) | (1 << 26) | (yuv_base >> 3);
    let yuv_rgba = decode_texture_rgba8888(
        &TextureDescriptor::from_tsp_tcw(tsp_8x8, tcw_yuv),
        &pvr.vram,
        &pvr.regs,
    );
    assert_eq!(&yuv_rgba[0..4], &[200, 200, 200, 255]);
    assert_eq!(&yuv_rgba[4..8], &[50, 50, 50, 255]);

    // 5. 4bpp & 8bpp Paletted from PALETTE_RAM (ARGB8888 format)
    pvr.mmio_write_u32(reg::PAL_RAM_CTRL, 3); // ARGB8888
    pvr.mmio_write_u32(reg::PALETTE_RAM_START + (16 + 3) * 4, 0xFF12_3456); // bank 1, idx 3
    pvr.mmio_write_u32(reg::PALETTE_RAM_START + (256 + 9) * 4, 0xFFAA_BBCC); // bank 1, idx 9
    let pal4_base = 0x3_0000u32;
    pvr.vram.write64_u8(pal4_base, 0x03); // twiddle 0 = nibble 3
    let tcw_p4 = (5 << 27) | (1 << 21) | (pal4_base >> 3); // 4bpp, bank 1
    let p4_rgba = decode_texture_rgba8888(
        &TextureDescriptor::from_tsp_tcw(tsp_8x8, tcw_p4),
        &pvr.vram,
        &pvr.regs,
    );
    assert_eq!(&p4_rgba[0..4], &[0x12, 0x34, 0x56, 0xFF]);

    let pal8_base = 0x3_1000u32;
    pvr.vram.write64_u8(pal8_base, 9);
    let tcw_p8 = (6 << 27) | (1 << 25) | (pal8_base >> 3); // 8bpp, bank 1
    let p8_rgba = decode_texture_rgba8888(
        &TextureDescriptor::from_tsp_tcw(tsp_8x8, tcw_p8),
        &pvr.vram,
        &pvr.regs,
    );
    assert_eq!(&p8_rgba[0..4], &[0xAA, 0xBB, 0xCC, 0xFF]);

    // 6. Stride non-twiddled layout (TEXT_CONTROL stride = 1 -> 32 pixels)
    pvr.mmio_write_u32(reg::TEXT_CONTROL, 1); // 32-pixel stride
    let stride_base = 0x4_0000u32;
    // Row 1, col 0 sits at byte offset 32 * 2 = 64
    pvr.vram.write64_u16(stride_base + 64, 0x07E0); // RGB565 green
    let tcw_stride = (1 << 27) | (1 << 26) | (1 << 25) | (stride_base >> 3);
    let stride_rgba = decode_texture_rgba8888(
        &TextureDescriptor::from_tsp_tcw(tsp_8x8, tcw_stride),
        &pvr.vram,
        &pvr.regs,
    );
    assert_eq!(&stride_rgba[(8 * 4)..(8 * 4 + 4)], &[0, 255, 0, 255]);

    // 7. Mipmap offset verification (8×8 16bpp = 0x30, 8×8 VQ = 0x06)
    let mip_desc = TextureDescriptor::from_tsp_tcw(tsp_8x8, (1 << 31) | (1 << 27));
    assert_eq!(mipmap_base_offset(&mip_desc), 0x30);
    let mip_vq = TextureDescriptor::from_tsp_tcw(tsp_8x8, (1 << 31) | (1 << 30) | (1 << 27));
    assert_eq!(mipmap_base_offset(&mip_vq), 0x06);
}

#[test]
fn sw_rasterizer_oit_translucent_is_order_independent() {
    let run_scene = |near_first: bool| -> [u8; 4] {
        let mut pvr = setup_small_pvr2(32, 32);
        pvr.mmio_write_u32(reg::TA_LIST_INIT, 0x8000_0000);

        // Opaque dark background quad (black, inv_w = 0.1)
        pvr.ta_submit_words(&ta_cmd_polygon_global(
            0,
            ListType::Opaque,
            ISP_GEQ,
            TSP_ALPHA_NOFOG,
            0,
        ));
        pvr.ta_submit_words(&ta_vtx_type0(0.0, 0.0, 0.1, 0xFF00_0000, false));
        pvr.ta_submit_words(&ta_vtx_type0(32.0, 0.0, 0.1, 0xFF00_0000, false));
        pvr.ta_submit_words(&ta_vtx_type0(0.0, 32.0, 0.1, 0xFF00_0000, false));
        pvr.ta_submit_words(&ta_vtx_type0(32.0, 32.0, 0.1, 0xFF00_0000, true));
        pvr.ta_submit_words(&ta_cmd_end_of_list());

        // Translucent list: Near Red (inv_w=0.8, alpha=0.5) & Far Blue (inv_w=0.4, alpha=0.5)
        let submit_quad = |pvr: &mut Pvr2, inv_w: f32, argb: u32| {
            pvr.ta_submit_words(&ta_cmd_polygon_global(
                0,
                ListType::Translucent,
                ISP_GEQ,
                TSP_ALPHA_NOFOG,
                0,
            ));
            pvr.ta_submit_words(&ta_vtx_type0(0.0, 0.0, inv_w, argb, false));
            pvr.ta_submit_words(&ta_vtx_type0(32.0, 0.0, inv_w, argb, false));
            pvr.ta_submit_words(&ta_vtx_type0(0.0, 32.0, inv_w, argb, false));
            pvr.ta_submit_words(&ta_vtx_type0(32.0, 32.0, inv_w, argb, true));
        };

        if near_first {
            submit_quad(&mut pvr, 0.8, 0x80FF_0000); // Near Red first (wrong painter's order!)
            submit_quad(&mut pvr, 0.4, 0x8000_00FF); // Far Blue second
        } else {
            submit_quad(&mut pvr, 0.4, 0x8000_00FF); // Far Blue first
            submit_quad(&mut pvr, 0.8, 0x80FF_0000); // Near Red second
        }
        pvr.ta_submit_words(&ta_cmd_end_of_list());
        pvr.mmio_write_u32(reg::STARTRENDER, 1);

        px_at(&pvr, 16, 16)
    };

    let px_near_first = run_scene(true);
    let px_far_first = run_scene(false);
    // Exact bit-for-bit OIT equivalence regardless of submission order!
    assert_eq!(px_near_first, px_far_first);
    // Far blue (0.5 over black -> B=128) then Near red (0.5 over that -> R=128, B=64)
    assert!((px_near_first[0] as i32 - 128).abs() <= 2, "R={}", px_near_first[0]);
    assert!((px_near_first[2] as i32 - 64).abs() <= 2, "B={}", px_near_first[2]);
}

#[test]
fn sw_rasterizer_modifier_volumes_punch_through_fog_and_offset_rgb() {
    let mut pvr = setup_small_pvr2(32, 32);
    // Enable cheap shadow scaling = 0.5 (0x180)
    pvr.mmio_write_u32(reg::FPU_SHAD_SCALE, 0x0000_0180);
    pvr.mmio_write_u32(reg::PT_ALPHA_REF, 128);
    pvr.mmio_write_u32(reg::TA_LIST_INIT, 0x8000_0000);

    // Opaque quad covering full 32×32 with shadow bit set (bit 7), bright gray (200, 200, 200)
    pvr.ta_submit_words(&ta_cmd_polygon_global(
        1 << 7, // shadow_affected = true
        ListType::Opaque,
        ISP_GEQ,
        TSP_ALPHA_NOFOG,
        0,
    ));
    pvr.ta_submit_words(&ta_vtx_type0(0.0, 0.0, 0.5, 0xFFC8_C8C8, false));
    pvr.ta_submit_words(&ta_vtx_type0(32.0, 0.0, 0.5, 0xFFC8_C8C8, false));
    pvr.ta_submit_words(&ta_vtx_type0(0.0, 32.0, 0.5, 0xFFC8_C8C8, false));
    pvr.ta_submit_words(&ta_vtx_type0(32.0, 32.0, 0.5, 0xFFC8_C8C8, true));
    pvr.ta_submit_words(&ta_cmd_end_of_list());

    // Opaque Modifier Volume covering left half (x in 0..16, inv_w = 0.8 > 0.5)
    pvr.ta_submit_words(&ta_cmd_polygon_global(
        0,
        ListType::OpaqueModifierVolume,
        1 << 29, // FirstPolygonInclude
        0,
        0,
    ));
    let (a0, a1) = ta_vtx_type17_mv([0.0, 0.0, 0.8], [16.0, 0.0, 0.8], [0.0, 32.0, 0.8], false);
    pvr.ta_submit_words(&a0);
    pvr.ta_submit_words(&a1);
    let (b0, b1) = ta_vtx_type17_mv([16.0, 0.0, 0.8], [16.0, 32.0, 0.8], [0.0, 32.0, 0.8], true);
    pvr.ta_submit_words(&b0);
    pvr.ta_submit_words(&b1);
    pvr.ta_submit_words(&ta_cmd_end_of_list());

    // Punch-through quad on bottom-right: alpha 64 (fails < 128) vs alpha 200 (passes >= 128)
    pvr.ta_submit_words(&ta_cmd_polygon_global(
        0,
        ListType::PunchThrough,
        ISP_GEQ,
        TSP_ALPHA_NOFOG,
        0,
    ));
    // Passing green PT triangle at x=20..30, y=20..30
    pvr.ta_submit_words(&ta_vtx_type0(20.0, 20.0, 0.9, 0xC800_FF00, false));
    pvr.ta_submit_words(&ta_vtx_type0(30.0, 20.0, 0.9, 0xC800_FF00, false));
    pvr.ta_submit_words(&ta_vtx_type0(20.0, 30.0, 0.9, 0xC800_FF00, true));
    // Failing blue PT triangle at x=20..30, y=2..12 (alpha = 0x40 = 64 < 128)
    pvr.ta_submit_words(&ta_vtx_type0(20.0, 2.0, 0.9, 0x4000_00FF, false));
    pvr.ta_submit_words(&ta_vtx_type0(30.0, 2.0, 0.9, 0x4000_00FF, false));
    pvr.ta_submit_words(&ta_vtx_type0(20.0, 12.0, 0.9, 0x4000_00FF, true));
    pvr.ta_submit_words(&ta_cmd_end_of_list());

    pvr.mmio_write_u32(reg::STARTRENDER, 1);

    // Inside shadow volume (x=8, y=16): darkened from 200 to ~100!
    let shadowed = px_at(&pvr, 8, 16);
    assert!((shadowed[0] as i32 - 100).abs() <= 2, "shadowed={shadowed:?}");
    // Outside shadow volume (x=24, y=16): remains 200
    let lit = px_at(&pvr, 24, 16);
    assert!((lit[0] as i32 - 200).abs() <= 2, "lit={lit:?}");
    // Punch-through passing pixel (x=22, y=22): green
    assert_eq!(px_at(&pvr, 22, 22), [0, 255, 0, 255]);
    // Punch-through discarded pixel (x=22, y=4): stays opaque lit gray (200)
    assert!((px_at(&pvr, 22, 4)[0] as i32 - 200).abs() <= 2);

    // Verify VRAM writeback + read_display_rgba8888 round-trip (RGB565)
    let (dw, dh, disp) = pvr.read_display_rgba8888();
    assert_eq!((dw, dh), (32, 32));
    let off = (22 * 32 + 22) * 4;
    assert_eq!(disp[off + 1], 255); // Green survived RGB565 VRAM writeback!

    // Fog table + specular offset RGB test
    let mut fog_pvr = setup_small_pvr2(16, 16);
    fog_pvr.mmio_write_u32(reg::FOG_COL_RAM, 0x0000_00FF); // Blue fog
    fog_pvr.mmio_write_u32(reg::FOG_DENSITY, 0x0000_8000); // density = 1.0
    let mut table = [0.5f32; FOG_TABLE_ENTRIES];
    table[0] = 0.5;
    fog_pvr.regs.set_fog_table_f32(&table);
    fog_pvr.mmio_write_u32(reg::TA_LIST_INIT, 0x8000_0000);
    // Textured=1 (with white 8×8 texture), offset=1, fog_mode=0 (Table)
    for y in 0..8u32 {
        for x in 0..8u32 {
            let tw = twiddle_index(x, y, 8, 8);
            fog_pvr.vram.write64_u16(0x1000 + tw * 2, 0xFFFF);
        }
    }
    let tsp_fog = (4 << 29) | (5 << 26) | (1 << 20) | (1 << 6); // fog=Table (0), Modulate
    let tcw_white = (1 << 27) | (0x1000 >> 3);
    fog_pvr.ta_submit_words(&ta_cmd_polygon_global(
        (1 << 3) | (1 << 2), // textured + offset
        ListType::Opaque,
        ISP_GEQ,
        tsp_fog,
        tcw_white,
    ));
    // Base red (128,0,0) + specular offset green (0,128,0) -> (128,128,0), then 50% blue fog -> (64,64,128)
    fog_pvr.ta_submit_words(&ta_vtx_type3(0.0, 0.0, 0.5, 0.0, 0.0, 0xFF80_0000, 0x0000_8000, false));
    fog_pvr.ta_submit_words(&ta_vtx_type3(16.0, 0.0, 0.5, 1.0, 0.0, 0xFF80_0000, 0x0000_8000, false));
    fog_pvr.ta_submit_words(&ta_vtx_type3(0.0, 16.0, 0.5, 0.0, 1.0, 0xFF80_0000, 0x0000_8000, false));
    fog_pvr.ta_submit_words(&ta_vtx_type3(16.0, 16.0, 0.5, 1.0, 1.0, 0xFF80_0000, 0x0000_8000, true));
    fog_pvr.ta_submit_words(&ta_cmd_end_of_list());
    fog_pvr.mmio_write_u32(reg::STARTRENDER, 1);

    let fp = px_at(&fog_pvr, 8, 8);
    assert!((fp[0] as i32 - 64).abs() <= 3, "fog R={fp:?}");
    assert!((fp[1] as i32 - 64).abs() <= 3, "fog G={fp:?}");
    assert!((fp[2] as i32 - 128).abs() <= 3, "fog B={fp:?}");
}

#[test]
fn wgp1_emitter_locked_contract_determinism_and_virtual_rtt() {
    let build_stream = || -> Vec<u8> {
        let mut pvr = setup_small_pvr2(320, 240);
        pvr.set_primary_fb_addr(0x0000_0000);
        pvr.mmio_write_u32(reg::FOG_COL_RAM, 0x0010_2030);
        pvr.mmio_write_u32(reg::FOG_COL_VERT, 0x0040_5060);
        let fog_vals = [0.75f32; FOG_TABLE_ENTRIES];
        pvr.regs.set_fog_table_f32(&fog_vals);

        let mut cmd = GpuCommandBuffer::with_capacity(4096);

        // Pass 1: Render to offscreen VRAM Virtual RTT at 0x0020_0000
        pvr.mmio_write_u32(reg::FB_W_SOF1, 0x0020_0000);
        pvr.mmio_write_u32(reg::TA_LIST_INIT, 0x8000_0000);
        let tsp_fog = (4 << 29) | (5 << 26) | (1 << 20); // fog_mode = Table (0)
        pvr.ta_submit_words(&ta_cmd_polygon_global(
            1 << 7,
            ListType::Opaque,
            ISP_GEQ,
            tsp_fog,
            0,
        ));
        pvr.ta_submit_words(&ta_vtx_type0(0.0, 0.0, 0.5, 0xFFFF_0000, false));
        pvr.ta_submit_words(&ta_vtx_type0(320.0, 0.0, 0.5, 0xFF00_FF00, false));
        pvr.ta_submit_words(&ta_vtx_type0(0.0, 240.0, 0.5, 0xFF00_00FF, true));
        pvr.ta_submit_words(&ta_cmd_end_of_list());
        // Simulate CPU reading RTT VRAM to trigger ASYNC_CPU_READBACK flag on capture
        pvr.emit_gpu_pass(&mut cmd, ShaderPipelineId::N64Rdp);

        // Pass 2: Render to primary display 0x0000_0000 sampling the RTT at 0x0020_0000!
        pvr.mmio_write_u32(reg::FB_W_SOF1, 0x0000_0000);
        pvr.mmio_write_u32(reg::TA_LIST_INIT, 0x8000_0000);
        let tcw_rtt = (1 << 27) | (0x0020_0000 >> 3);
        let tsp_tex = (4 << 29) | (5 << 26) | (2 << 22) | (1 << 20) | (1 << 16) | (1 << 13) | (3 << 6);
        pvr.ta_submit_words(&ta_cmd_polygon_global(
            1 << 3, // textured
            ListType::Translucent,
            ISP_GEQ,
            tsp_tex,
            tcw_rtt,
        ));
        pvr.ta_submit_words(&ta_vtx_type3(0.0, 0.0, 0.8, 0.0, 0.0, 0x80FF_FFFF, 0, false));
        pvr.ta_submit_words(&ta_vtx_type3(320.0, 0.0, 0.8, 1.0, 0.0, 0x80FF_FFFF, 0, false));
        pvr.ta_submit_words(&ta_vtx_type3(0.0, 240.0, 0.8, 0.0, 1.0, 0x80FF_FFFF, 0, true));
        pvr.ta_submit_words(&ta_cmd_end_of_list());
        pvr.emit_gpu_pass(&mut cmd, ShaderPipelineId::N64Rdp);

        cmd.as_bytes().to_vec()
    };

    let run1 = build_stream();
    let run2 = build_stream();
    assert_eq!(run1, run2, "WGP1 stream must be bit-exact deterministic");

    // Inspect decoded commands to verify locked wire layouts
    let mut saw_slot0 = false;
    let mut saw_slot1 = false;
    let mut saw_vtx_stride_64 = false;
    let mut saw_capture_rtt = false;
    let mut saw_bind_rtt = false;
    let mut saw_bind_pipe_flags = Vec::new();

    for c in wasmulator_core_api::GpuCommandIter::new(&run1) {
        match c.opcode {
            GpuCommandOpcode::BindPipeline => {
                saw_bind_pipe_flags.push(c.flags);
            }
            GpuCommandOpcode::UploadVertices => {
                let stride = u16::from_le_bytes([c.payload[0], c.payload[1]]);
                assert_eq!(stride, SHADER_DC_PVR2_VERTEX_STRIDE);
                assert_eq!(stride, 64);
                let v0 = DcPvr2Vertex::from_le_bytes(&c.payload[8..72]).unwrap();
                assert!((v0.pos[0] - (-1.0)).abs() < 1e-5); // x=0 -> NDC -1
                assert!((v0.pos[1] - 1.0).abs() < 1e-5); // y=0 -> NDC +1
                saw_vtx_stride_64 = true;
            }
            GpuCommandOpcode::SetUniforms => {
                let slot = u32::from_le_bytes([c.payload[0], c.payload[1], c.payload[2], c.payload[3]]);
                let len = u32::from_le_bytes([c.payload[4], c.payload[5], c.payload[6], c.payload[7]]) as usize;
                let data = &c.payload[8..8 + len];
                if slot == 0 {
                    assert_eq!(len, 96);
                    let u0 = DcUniformSlot0::from_le_bytes(data).unwrap();
                    assert_eq!(u0.pvr_params[0], 320.0);
                    assert_eq!(u0.pvr_params[1], 240.0);
                    assert_eq!(u0.blend_modes[0], 4); // SrcAlpha
                    assert_eq!(u0.blend_modes[1], 5); // InvSrcAlpha
                    saw_slot0 = true;
                } else if slot == 1 {
                    assert_eq!(len, 512);
                    let f0 = f32::from_bits(u32::from_le_bytes([data[0], data[1], data[2], data[3]]));
                    assert!((f0 - 0.75).abs() < 0.01);
                    saw_slot1 = true;
                }
            }
            GpuCommandOpcode::CaptureVirtualRtt => {
                let rtt_id = u32::from_le_bytes([c.payload[0], c.payload[1], c.payload[2], c.payload[3]]);
                assert_eq!(rtt_id, 1);
                saw_capture_rtt = true;
            }
            GpuCommandOpcode::BindVirtualRtt => {
                let rtt_id = u32::from_le_bytes([c.payload[4], c.payload[5], c.payload[6], c.payload[7]]);
                assert_eq!(rtt_id, 1);
                saw_bind_rtt = true;
            }
            _ => {}
        }
    }

    assert!(saw_slot0 && saw_slot1 && saw_vtx_stride_64 && saw_capture_rtt && saw_bind_rtt);
    assert_eq!(DC_PVR2_PIPELINE_RAW, 5);
    // Pass 1 flags: Opaque(0) | DEPTH_WRITE | GEq(6<<4) | USE_ALPHA | FOG_TABLE(0) | OIT | SHADOW
    assert_eq!(
        saw_bind_pipe_flags[0] & dc_pipeline_flags::SHADOW_AFFECTED,
        dc_pipeline_flags::SHADOW_AFFECTED
    );
    assert_eq!(
        saw_bind_pipe_flags[1] & dc_pipeline_flags::LIST_TYPE_MASK,
        ListType::Translucent as u16
    );
    assert_eq!(
        saw_bind_pipe_flags[1] & dc_pipeline_flags::TEXTURED,
        dc_pipeline_flags::TEXTURED
    );
}

#[cfg(feature = "serde")]
#[test]
fn serde_savestate_round_trip_postcard_and_json() {
    let mut pvr = setup_small_pvr2(32, 32);
    pvr.mmio_write_u32(reg::FOG_COL_RAM, 0x00AA_BBCC);
    pvr.mmio_write_u32(reg::PALETTE_RAM_START + 8, 0xFF11_2233);
    pvr.vram.write64_u32(0x1000, 0xCAFE_BABE);
    pvr.mmio_write_u32(reg::TA_LIST_INIT, 0x8000_0000);
    pvr.ta_submit_words(&ta_cmd_polygon_global(0, ListType::Opaque, ISP_GEQ, TSP_ALPHA_NOFOG, 0));
    pvr.ta_submit_words(&ta_vtx_type0(0.0, 0.0, 0.5, 0xFFFF_0000, false));
    pvr.ta_submit_words(&ta_vtx_type0(32.0, 0.0, 0.5, 0xFFFF_0000, false));
    pvr.ta_submit_words(&ta_vtx_type0(0.0, 32.0, 0.5, 0xFFFF_0000, true));
    pvr.ta_submit_words(&ta_cmd_end_of_list());

    // Postcard binary round-trip
    let bin = postcard::to_allocvec(&pvr).expect("postcard serialize");
    let mut restored: Pvr2 = postcard::from_bytes(&bin).expect("postcard deserialize");
    restored.post_load_restore();

    assert_eq!(restored.mmio_read_u32(reg::FOG_COL_RAM), 0x00AA_BBCC);
    assert_eq!(restored.mmio_read_u32(reg::PALETTE_RAM_START + 8), 0xFF11_2233);
    assert_eq!(restored.vram.read64_u32(0x1000), 0xCAFE_BABE);
    assert_eq!(restored.ta.opaque.len(), 1);

    // Rendering on both original and restored produces bit-identical pixels
    pvr.mmio_write_u32(reg::STARTRENDER, 1);
    restored.mmio_write_u32(reg::STARTRENDER, 1);
    assert_eq!(pvr.rasterizer.framebuffer, restored.rasterizer.framebuffer);

    // JSON round-trip on registers + TA state
    let json = serde_json::to_string(&pvr.regs).expect("json regs serialize");
    let regs_back: Pvr2Regs = serde_json::from_str(&json).expect("json regs deserialize");
    assert_eq!(regs_back, pvr.regs);
}

#[test]
fn sw_rasterizer_bilinear_vs_point_filtering_and_vertex_fog() {
    let mut pvr = setup_small_pvr2(16, 16);
    // Build an 8×8 non-twiddled RGB565 texture: left half (x<4) black, right half (x>=4) white
    let tex_base = 0x8000u32;
    for y in 0..8u32 {
        for x in 0..8u32 {
            let col = if x < 4 { 0x0000u16 } else { 0xFFFFu16 };
            pvr.vram.write64_u16(tex_base + (y * 8 + x) * 2, col);
        }
    }
    let tcw = (1 << 27) | (1 << 26) | (tex_base >> 3); // RGB565 non-twiddled

    // Point sampling at exact boundary u=0.5 (x=8)
    let tsp_point = (4 << 29) | (5 << 26) | (2 << 22) | (1 << 20) | (1 << 16) | (1 << 15); // Decal (0), Point, Clamp
    pvr.mmio_write_u32(reg::TA_LIST_INIT, 0x8000_0000);
    pvr.ta_submit_words(&ta_cmd_polygon_global(1 << 3, ListType::Opaque, ISP_GEQ, tsp_point, tcw));
    pvr.ta_submit_words(&ta_vtx_type3(0.0, 0.0, 0.5, 0.5, 0.5, 0xFFFF_FFFF, 0, false));
    pvr.ta_submit_words(&ta_vtx_type3(16.0, 0.0, 0.5, 0.5, 0.5, 0xFFFF_FFFF, 0, false));
    pvr.ta_submit_words(&ta_vtx_type3(0.0, 16.0, 0.5, 0.5, 0.5, 0xFFFF_FFFF, 0, false));
    pvr.ta_submit_words(&ta_vtx_type3(16.0, 16.0, 0.5, 0.5, 0.5, 0xFFFF_FFFF, 0, true));
    pvr.ta_submit_words(&ta_cmd_end_of_list());
    pvr.mmio_write_u32(reg::STARTRENDER, 1);
    let point_px = px_at(&pvr, 8, 8);
    assert_eq!(point_px[0], 255); // Point hits texel x=4 (white)

    // Bilinear sampling at exact boundary u=0.5 sits halfway between texel 3 (black) & 4 (white) -> ~128!
    let tsp_bilerp = tsp_point | (1 << 13);
    pvr.mmio_write_u32(reg::TA_LIST_INIT, 0x8000_0000);
    pvr.ta_submit_words(&ta_cmd_polygon_global(
        1 << 3,
        ListType::Opaque,
        ISP_GEQ,
        tsp_bilerp,
        tcw,
    ));
    pvr.ta_submit_words(&ta_vtx_type3(0.0, 0.0, 0.5, 0.5, 0.5, 0xFFFF_FFFF, 0, false));
    pvr.ta_submit_words(&ta_vtx_type3(16.0, 0.0, 0.5, 0.5, 0.5, 0xFFFF_FFFF, 0, false));
    pvr.ta_submit_words(&ta_vtx_type3(0.0, 16.0, 0.5, 0.5, 0.5, 0xFFFF_FFFF, 0, false));
    pvr.ta_submit_words(&ta_vtx_type3(16.0, 16.0, 0.5, 0.5, 0.5, 0xFFFF_FFFF, 0, true));
    pvr.ta_submit_words(&ta_cmd_end_of_list());
    pvr.mmio_write_u32(reg::STARTRENDER, 1);
    let bilerp_px = px_at(&pvr, 8, 8);
    assert!(
        (bilerp_px[0] as i32 - 128).abs() <= 2,
        "expected ~128 bilinear blend, got {bilerp_px:?}"
    );

    // Per-vertex fog (`fog_mode = 1`, `FOG_COL_VERT = green`, offset.a = 0x80 = 0.5)
    pvr.mmio_write_u32(reg::FOG_COL_VERT, 0x0000_FF00);
    let tsp_vfog = (4 << 29) | (5 << 26) | (1 << 22) | (1 << 20) | (1 << 6); // fog=Vert, Modulate
    pvr.mmio_write_u32(reg::TA_LIST_INIT, 0x8000_0000);
    pvr.ta_submit_words(&ta_cmd_polygon_global(1 << 3, ListType::Opaque, ISP_GEQ, tsp_vfog, tcw));
    // Sample white half (u=0.75) modulated by red -> red (255,0,0), 50% green vertex fog -> (128,128,0)
    pvr.ta_submit_words(&ta_vtx_type3(0.0, 0.0, 0.5, 0.75, 0.5, 0xFFFF_0000, 0x8000_0000, false));
    pvr.ta_submit_words(&ta_vtx_type3(16.0, 0.0, 0.5, 0.75, 0.5, 0xFFFF_0000, 0x8000_0000, false));
    pvr.ta_submit_words(&ta_vtx_type3(0.0, 16.0, 0.5, 0.75, 0.5, 0xFFFF_0000, 0x8000_0000, false));
    pvr.ta_submit_words(&ta_vtx_type3(16.0, 16.0, 0.5, 0.75, 0.5, 0xFFFF_0000, 0x8000_0000, true));
    pvr.ta_submit_words(&ta_cmd_end_of_list());
    pvr.mmio_write_u32(reg::STARTRENDER, 1);
    let vf = px_at(&pvr, 8, 8);
    assert!((vf[0] as i32 - 128).abs() <= 2 && (vf[1] as i32 - 128).abs() <= 2, "vf={vf:?}");
}

#[test]
fn sw_rasterizer_two_volume_material_and_exclude_modifier_and_translucent_mv() {
    let mut pvr = setup_small_pvr2(32, 32);
    pvr.mmio_write_u32(reg::FPU_SHAD_SCALE, 0x0000_0180); // 0.5 cheap shadow
    pvr.mmio_write_u32(reg::TA_LIST_INIT, 0x8000_0000);

    // Opaque two-volume quad (shadow=1, two_volume=1, Type 9): outside=RED, inside=BLUE
    let para_tv = (1 << 7) | (1 << 6);
    pvr.ta_submit_words(&ta_cmd_polygon_global(
        para_tv,
        ListType::Opaque,
        ISP_GEQ,
        TSP_ALPHA_NOFOG,
        0,
    ));
    let v9 = |x: f32, y: f32, eos: bool| -> [u32; 8] {
        [
            (7 << 29) | if eos { 1 << 28 } else { 0 },
            x.to_bits(),
            y.to_bits(),
            0.5f32.to_bits(),
            0xFFFF_0000, // outside: Red
            0xFF00_00FF, // inside: Blue
            0,
            0,
        ]
    };
    pvr.ta_submit_words(&v9(0.0, 0.0, false));
    pvr.ta_submit_words(&v9(32.0, 0.0, false));
    pvr.ta_submit_words(&v9(0.0, 32.0, false));
    pvr.ta_submit_words(&v9(32.0, 32.0, true));
    pvr.ta_submit_words(&ta_cmd_end_of_list());

    // Opaque MV 1 (Include): covers x=0..24
    pvr.ta_submit_words(&ta_cmd_polygon_global(
        0,
        ListType::OpaqueModifierVolume,
        1 << 29, // Include
        0,
        0,
    ));
    let (m0, m1) = ta_vtx_type17_mv([0.0, 0.0, 0.8], [24.0, 0.0, 0.8], [0.0, 32.0, 0.8], false);
    let (m2, m3) = ta_vtx_type17_mv([24.0, 0.0, 0.8], [24.0, 32.0, 0.8], [0.0, 32.0, 0.8], true);
    pvr.ta_submit_words(&m0);
    pvr.ta_submit_words(&m1);
    pvr.ta_submit_words(&m2);
    pvr.ta_submit_words(&m3);

    // Opaque MV 2 (Exclude): cuts hole x=0..10 (new volume_id via FirstPolygonInclude then Exclude)
    pvr.ta_submit_words(&ta_cmd_polygon_global(
        0,
        ListType::OpaqueModifierVolume,
        1 << 29, // starts new volume_id
        0,
        0,
    ));
    pvr.ta_submit_words(&ta_cmd_polygon_global(
        0,
        ListType::OpaqueModifierVolume,
        2 << 29, // LastPolygonExclude on same volume_id
        0,
        0,
    ));
    let (e0, e1) = ta_vtx_type17_mv([0.0, 0.0, 0.8], [10.0, 0.0, 0.8], [0.0, 32.0, 0.8], false);
    let (e2, e3) = ta_vtx_type17_mv([10.0, 0.0, 0.8], [10.0, 32.0, 0.8], [0.0, 32.0, 0.8], true);
    pvr.ta_submit_words(&e0);
    pvr.ta_submit_words(&e1);
    pvr.ta_submit_words(&e2);
    pvr.ta_submit_words(&e3);
    pvr.ta_submit_words(&ta_cmd_end_of_list());

    pvr.mmio_write_u32(reg::STARTRENDER, 1);

    // x=4 (excluded hole): back to Red
    assert_eq!(px_at(&pvr, 4, 16), [255, 0, 0, 255]);
    // x=16 (inside MV): switched to two-volume inside color Blue!
    assert_eq!(px_at(&pvr, 16, 16), [0, 0, 255, 255]);
    // x=28 (outside MV): stays Red
    assert_eq!(px_at(&pvr, 28, 16), [255, 0, 0, 255]);
}

#[test]
fn sw_rasterizer_cull_mode_cw_and_ccw_parity() {
    // Y-down screen-space triangles centered around (16, 20):
    // - CW:  (16, 4) -> (28, 28) -> (4, 28)
    // - CCW: (16, 4) -> (4, 28)  -> (28, 28)
    let render_single = |cull_mode: u32, ccw: bool| -> [u8; 4] {
        let mut pvr = setup_small_pvr2(32, 32);
        pvr.mmio_write_u32(reg::TA_LIST_INIT, 0x8000_0000);
        let isp = ISP_GEQ | ((cull_mode & 3) << 27);
        pvr.ta_submit_words(&ta_cmd_polygon_global(
            0,
            ListType::Opaque,
            isp,
            TSP_ALPHA_NOFOG,
            0,
        ));
        pvr.ta_submit_words(&ta_vtx_type0(16.0, 4.0, 0.5, 0xFFFF_0000, false));
        if ccw {
            pvr.ta_submit_words(&ta_vtx_type0(4.0, 28.0, 0.5, 0xFFFF_0000, false));
            pvr.ta_submit_words(&ta_vtx_type0(28.0, 28.0, 0.5, 0xFFFF_0000, true));
        } else {
            pvr.ta_submit_words(&ta_vtx_type0(28.0, 28.0, 0.5, 0xFFFF_0000, false));
            pvr.ta_submit_words(&ta_vtx_type0(4.0, 28.0, 0.5, 0xFFFF_0000, true));
        }
        pvr.ta_submit_words(&ta_cmd_end_of_list());
        pvr.mmio_write_u32(reg::STARTRENDER, 1);
        px_at(&pvr, 16, 20)
    };

    let red = [255, 0, 0, 255];
    let bg = [0, 0, 0, 255];

    // cull_mode = 0 (Disabled): keeps both CW and CCW
    assert_eq!(render_single(0, false), red);
    assert_eq!(render_single(0, true), red);

    // cull_mode = 2 (CULL_CCW): keeps CW, culls CCW
    assert_eq!(render_single(2, false), red);
    assert_eq!(render_single(2, true), bg);

    // cull_mode = 3 (CULL_CW): culls CW, keeps CCW
    assert_eq!(render_single(3, false), bg);
    assert_eq!(render_single(3, true), red);
}

#[test]
fn double_buffer_primary_rt0_and_multi_startrender_rtt_snapshot() {
    let mut pvr = Pvr2::new();
    // Standard 640×480 display, front buffer at 0x0000_0000, back buffer at 0x0020_0000.
    pvr.mmio_write_u32(reg::FB_R_SOF1, 0x0000_0000);
    pvr.mmio_write_u32(reg::FB_W_SOF1, 0x0020_0000);

    // 1. Double-buffered primary frame (`fb_w_sof1 != fb_r_sof1`, display-sized 640×480) -> rt = 0!
    pvr.mmio_write_u32(reg::TA_LIST_INIT, 0x8000_0000);
    pvr.ta_submit_words(&ta_cmd_polygon_global(
        0x02,
        ListType::Opaque,
        ISP_GEQ,
        TSP_ALPHA_NOFOG,
        0,
    ));
    pvr.ta_submit_words(&ta_vtx_type0(0.0, 0.0, 0.5, 0xFFFF_0000, false));
    pvr.ta_submit_words(&ta_vtx_type0(640.0, 0.0, 0.5, 0xFFFF_0000, false));
    pvr.ta_submit_words(&ta_vtx_type0(0.0, 480.0, 0.5, 0xFFFF_0000, true));
    pvr.ta_submit_words(&ta_cmd_end_of_list());
    pvr.start_render(false);

    // Guest immediately calls TA_LIST_INIT and starts next frame with 1 partial tri BEFORE VBlank!
    pvr.mmio_write_u32(reg::TA_LIST_INIT, 0x8000_0000);
    pvr.ta_submit_words(&ta_cmd_polygon_global(
        0x02,
        ListType::Opaque,
        ISP_GEQ,
        TSP_ALPHA_NOFOG,
        0,
    ));
    pvr.ta_submit_words(&ta_vtx_type0(0.0, 0.0, 0.5, 0xFF00_FF00, false));
    assert!(pvr.ta.opaque.is_empty(), "TA was wiped before VBlank");

    // VBlank emit_gpu_commands must return the STARTRENDER snapshot (NOT empty wiped TA!) with rt=0.
    let mut cmd = GpuCommandBuffer::with_capacity(4096);
    pvr.emit_gpu_commands(&mut cmd, ShaderPipelineId::DcPvr2);
    let mut pass_rts = Vec::new();
    let mut draw_count = 0u32;
    for c in cmd.iter() {
        match c.opcode {
            GpuCommandOpcode::BeginPass => {
                pass_rts.push(u32::from_le_bytes([
                    c.payload[0],
                    c.payload[1],
                    c.payload[2],
                    c.payload[3],
                ]));
            }
            GpuCommandOpcode::DrawIndexed => draw_count += 1,
            _ => {}
        }
    }
    assert_eq!(pass_rts, [0], "double-buffered primary frame must map to rt=0");
    assert_eq!(draw_count, 1, "STARTRENDER snapshot must survive TA_LIST_INIT");

    // Frame with NO STARTRENDER preserves the last completed frame bit-for-bit!
    let mut cmd_repeat = GpuCommandBuffer::with_capacity(4096);
    pvr.emit_gpu_commands(&mut cmd_repeat, ShaderPipelineId::DcPvr2);
    assert_eq!(cmd.as_bytes(), cmd_repeat.as_bytes());

    // 2. Multi-STARTRENDER frame (kos-test GPU P13): 256×256 RTT pass (rt=1) + 640×480 primary (rt=0)
    // Pass 1: 256×256 RTT at 0x0030_0000
    pvr.mmio_write_u32(reg::FB_X_CLIP, 255 << 16);
    pvr.mmio_write_u32(reg::FB_Y_CLIP, 255 << 16);
    pvr.mmio_write_u32(reg::FB_W_LINESTRIDE, (256 * 2) / 8);
    pvr.mmio_write_u32(reg::FB_W_SOF1, 0x0030_0000);
    pvr.mmio_write_u32(reg::TA_LIST_INIT, 0x8000_0000);
    pvr.ta_submit_words(&ta_cmd_polygon_global(
        0x02,
        ListType::Opaque,
        ISP_GEQ,
        TSP_ALPHA_NOFOG,
        0,
    ));
    pvr.ta_submit_words(&ta_vtx_type0(0.0, 0.0, 0.5, 0xFF00_FF00, false));
    pvr.ta_submit_words(&ta_vtx_type0(256.0, 0.0, 0.5, 0xFF00_FF00, false));
    pvr.ta_submit_words(&ta_vtx_type0(0.0, 256.0, 0.5, 0xFF00_FF00, false));
    pvr.ta_submit_words(&ta_vtx_type0(256.0, 256.0, 0.5, 0xFF00_FF00, true));
    pvr.ta_submit_words(&ta_cmd_end_of_list());
    pvr.start_render(true);

    // Pass 2: 640×480 double-buffered primary back buffer at 0x0010_0000 sampling RTT at 0x0030_0000
    pvr.mmio_write_u32(reg::FB_X_CLIP, 639 << 16);
    pvr.mmio_write_u32(reg::FB_Y_CLIP, 479 << 16);
    pvr.mmio_write_u32(reg::FB_W_LINESTRIDE, (640 * 2) / 8);
    pvr.mmio_write_u32(reg::FB_W_SOF1, 0x0010_0000);
    pvr.mmio_write_u32(reg::TA_LIST_INIT, 0x8000_0000);
    // 256×256 non-twiddled RGB565 texture at 0x0030_0000 (u_shift=5, v_shift=5)
    let tsp_rtt = (4 << 29) | (5 << 26) | (2 << 22) | (1 << 20) | (5 << 3) | 5;
    let tcw_rtt = (1 << 27) | (1 << 26) | (0x0030_0000 >> 3);
    pvr.ta_submit_words(&ta_cmd_polygon_global(
        (1 << 3) | 0x02,
        ListType::Opaque,
        ISP_GEQ,
        tsp_rtt,
        tcw_rtt,
    ));
    pvr.ta_submit_words(&ta_vtx_type3(0.0, 0.0, 0.6, 0.0, 0.0, 0xFFFF_FFFF, 0, false));
    pvr.ta_submit_words(&ta_vtx_type3(640.0, 0.0, 0.6, 1.0, 0.0, 0xFFFF_FFFF, 0, false));
    pvr.ta_submit_words(&ta_vtx_type3(0.0, 480.0, 0.6, 0.0, 1.0, 0xFFFF_FFFF, 0, false));
    pvr.ta_submit_words(&ta_vtx_type3(640.0, 480.0, 0.6, 1.0, 1.0, 0xFFFF_FFFF, 0, true));
    pvr.ta_submit_words(&ta_cmd_end_of_list());
    pvr.start_render(true);

    // Wipe TA again before VBlank!
    pvr.mmio_write_u32(reg::TA_LIST_INIT, 0x8000_0000);

    // Both RTT pass (rt=1 + CaptureVirtualRtt) and Primary pass (rt=0 + BindVirtualRtt) accumulated!
    let mut multi_cmd = GpuCommandBuffer::with_capacity(4096);
    pvr.emit_gpu_commands(&mut multi_cmd, ShaderPipelineId::DcPvr2);
    let mut rts = Vec::new();
    let mut captured_rtt = None;
    let mut bound_rtt = None;
    for c in multi_cmd.iter() {
        match c.opcode {
            GpuCommandOpcode::BeginPass => {
                rts.push(u32::from_le_bytes([
                    c.payload[0],
                    c.payload[1],
                    c.payload[2],
                    c.payload[3],
                ]));
            }
            GpuCommandOpcode::CaptureVirtualRtt => {
                captured_rtt = Some(u32::from_le_bytes([
                    c.payload[0],
                    c.payload[1],
                    c.payload[2],
                    c.payload[3],
                ]));
            }
            GpuCommandOpcode::BindVirtualRtt => {
                bound_rtt = Some(u32::from_le_bytes([
                    c.payload[4],
                    c.payload[5],
                    c.payload[6],
                    c.payload[7],
                ]));
            }
            _ => {}
        }
    }
    assert_eq!(rts, [1, 0], "RTT pass 1 + primary pass 2 must both be emitted");
    assert_eq!(captured_rtt, Some(1));
    assert_eq!(bound_rtt, Some(1));

    // SwRasterizer wrote RTT to 64-bit VRAM and sampled green cleanly onto Pass 2 primary display!
    assert_eq!(px_at(&pvr, 320, 240), [0, 255, 0, 255]);

    // 3. Unpresented frame texture rollback: if frame 1 with a texture is overwritten without
    //    emit_gpu_commands, frame 2 MUST still re-emit UploadTexture so host GPU gets the texture!
    let mut pvr_tex = setup_small_pvr2(32, 32);
    for y in 0..8u32 {
        for x in 0..8u32 {
            let tw = twiddle_index(x, y, 8, 8);
            pvr_tex.vram.write64_u16(0x4000 + tw * 2, 0xF800);
        }
    }
    let tcw_t = (1 << 27) | (0x4000 >> 3);
    for _ in 0..2 {
        pvr_tex.mmio_write_u32(reg::TA_LIST_INIT, 0x8000_0000);
        pvr_tex.ta_submit_words(&ta_cmd_polygon_global(
            (1 << 3) | 0x02,
            ListType::Opaque,
            ISP_GEQ,
            TSP_ALPHA_NOFOG,
            tcw_t,
        ));
        pvr_tex.ta_submit_words(&ta_vtx_type3(0.0, 0.0, 0.5, 0.0, 0.0, 0xFFFF_FFFF, 0, false));
        pvr_tex.ta_submit_words(&ta_vtx_type3(32.0, 0.0, 0.5, 1.0, 0.0, 0xFFFF_FFFF, 0, false));
        pvr_tex.ta_submit_words(&ta_vtx_type3(0.0, 32.0, 0.5, 0.0, 1.0, 0xFFFF_FFFF, 0, true));
        pvr_tex.ta_submit_words(&ta_cmd_end_of_list());
        pvr_tex.start_render(false); // Frame 0 unpresented, Frame 1 overwrites!
    }
    let mut tex_cmd = GpuCommandBuffer::with_capacity(4096);
    pvr_tex.emit_gpu_commands(&mut tex_cmd, ShaderPipelineId::DcPvr2);
    assert!(
        tex_cmd
            .iter()
            .any(|c| c.opcode == GpuCommandOpcode::UploadTexture),
        "texture upload must be re-emitted when earlier unpresented snapshot was overwritten"
    );
}

#[test]
fn display_vram_32bit_linear_writeback_and_scanout_all_formats() {
    // 1. Direct KOS `vram_s` (`0x0500_0000` 32-bit VRAM) writes across consecutive pixels
    //    (crossing Bank 0/1 dword boundaries where 64-bit reads used to produce 2px black stripes!)
    let mut pvr = setup_small_pvr2(16, 16);
    pvr.mmio_write_u32(reg::FB_R_SOF1, 0x0000_0000);

    // RGB565: write 8 distinct pixels across x=0..8 via 32-bit VRAM area
    let rgb565_cols = [
        [255, 0, 0, 255],
        [0, 255, 0, 255],
        [0, 0, 255, 255],
        [255, 255, 0, 255],
        [0, 255, 255, 255],
        [255, 0, 255, 255],
        [255, 255, 255, 255],
        [248, 124, 56, 255],
    ];
    for (x, &col) in rgb565_cols.iter().enumerate() {
        pvr.vram.write32_area_u16((x * 2) as u32, encode_rgb565(col));
    }
    let (dw, dh, disp) = pvr.read_display_rgba8888();
    assert_eq!((dw, dh), (16, 16));
    for (x, &col) in rgb565_cols.iter().enumerate() {
        let expected = decode_rgb565(encode_rgb565(col));
        assert_eq!(
            &disp[x * 4..x * 4 + 4],
            &expected,
            "32-bit VRAM RGB565 scanout mismatch at x={x}"
        );
    }

    // RGB0555 (16-bit 555 format): 4 pixels at row 0
    pvr.mmio_write_u32(reg::FB_R_CTRL, 0x0000_0001); // Rgb0555 (fmt = 0)
    for (x, &col) in rgb565_cols[..4].iter().enumerate() {
        pvr.vram.write32_area_u16((x * 2) as u32, encode_argb1555(col));
    }
    let (_, _, disp555) = pvr.read_display_rgba8888();
    for (x, &col) in rgb565_cols[..4].iter().enumerate() {
        let mut expected = decode_argb1555(encode_argb1555(col));
        expected[3] = 0xFF;
        assert_eq!(
            &disp555[x * 4..x * 4 + 4],
            &expected,
            "32-bit VRAM Rgb0555 scanout mismatch at x={x}"
        );
    }

    // RGB888 (24-bit packed BGR): 16 pixels per row = 48 bytes = 12 dwords
    pvr.mmio_write_u32(reg::FB_R_CTRL, 0x0000_0001 | (2 << 2)); // Rgb888
    pvr.mmio_write_u32(reg::FB_R_SIZE, (1 << 20) | (15 << 10) | 11);
    for x in 0..8u32 {
        let p = x * 3;
        pvr.vram.write32_area_u8(p, (0x08 * x) as u8); // B
        pvr.vram.write32_area_u8(p + 1, (0x18 * x) as u8); // G
        pvr.vram.write32_area_u8(p + 2, (0x20 * x) as u8); // R
    }
    let (_, _, disp24) = pvr.read_display_rgba8888();
    for x in 0..8usize {
        assert_eq!(
            &disp24[x * 4..x * 4 + 4],
            &[(0x20 * x) as u8, (0x18 * x) as u8, (0x08 * x) as u8, 0xFF],
            "32-bit VRAM Rgb888 scanout mismatch at x={x}"
        );
    }

    // ARGB0888 (32-bit display format): 8 pixels at row 0
    pvr.mmio_write_u32(reg::FB_R_CTRL, 0x0000_0001 | (3 << 2)); // Rgb0888
    pvr.mmio_write_u32(reg::FB_R_SIZE, (1 << 20) | (15 << 10) | 15); // 16 dwords = 16 px
    for x in 0..8u32 {
        let word = ((0x10 * x) << 16) | ((0x20 * x) << 8) | (0x08 * x);
        pvr.vram32_write_u32(x * 4, word);
    }
    let (_, _, disp32) = pvr.read_display_rgba8888();
    for x in 0..8usize {
        assert_eq!(
            &disp32[x * 4..x * 4 + 4],
            &[(0x10 * x) as u8, (0x20 * x) as u8, (0x08 * x) as u8, 0xFF],
            "32-bit VRAM Rgb0888 scanout mismatch at x={x}"
        );
    }

    // 2. STARTRENDER primary writeback writes to 32-bit VRAM (no 2px black stripes at x=2,3!)
    let mut pvr2 = setup_small_pvr2(16, 16);
    pvr2.mmio_write_u32(reg::TA_LIST_INIT, 0x8000_0000);
    pvr2.ta_submit_words(&ta_cmd_polygon_global(
        0x02,
        ListType::Opaque,
        ISP_GEQ,
        TSP_ALPHA_NOFOG,
        0,
    ));
    pvr2.ta_submit_words(&ta_vtx_type0(0.0, 0.0, 0.5, 0xFF00_FF00, false));
    pvr2.ta_submit_words(&ta_vtx_type0(16.0, 0.0, 0.5, 0xFF00_FF00, false));
    pvr2.ta_submit_words(&ta_vtx_type0(0.0, 16.0, 0.5, 0xFF00_FF00, false));
    pvr2.ta_submit_words(&ta_vtx_type0(16.0, 16.0, 0.5, 0xFF00_FF00, true));
    pvr2.ta_submit_words(&ta_cmd_end_of_list());
    pvr2.mmio_write_u32(reg::STARTRENDER, 1);

    let green565 = encode_rgb565([0, 255, 0, 255]);
    for x in 0..16u32 {
        assert_eq!(
            pvr2.vram.read32_area_u16(x * 2),
            green565,
            "32-bit VRAM writeback mismatch at x={x}"
        );
    }
    let (_, _, disp_back) = pvr2.read_display_rgba8888();
    assert_eq!(disp_back, pvr2.rasterizer.framebuffer);
}

#[test]
fn unbounded_inv_w_depth_and_z_norm_bijection() {
    // 1. Verify encode_inv_w_depth strict monotonicity and exact inverse across (0, +inf)
    let samples = [1e-5f32, 0.1, 0.5, 1.0, 1.8, 2.0, 5.0, 8.0, 50.0, 250.0];
    let mut prev_z = 0.0f32;
    for &w in &samples {
        let z = encode_inv_w_depth(w);
        assert!(z > prev_z && z < 1.0, "non-monotonic z={z} for inv_w={w}");
        let recovered = z / (1.0 - z).max(1e-6);
        let rel_err = (recovered - w).abs() / w;
        assert!(
            rel_err < 1e-4,
            "z_norm inversion error too large for inv_w={w}: recovered={recovered}"
        );
        prev_z = z;
    }

    // 2. Verify DcPvr2Vertex::from_ta_vertex & from_mv_pos encode pos.z = inv_w/(inv_w+1) & pos.w = inv_w
    let v_far = TaVertex {
        x: 10.0,
        y: 10.0,
        inv_w: 1.8,
        ..TaVertex::default()
    };
    let v_near = TaVertex {
        x: 10.0,
        y: 10.0,
        inv_w: 2.0,
        ..TaVertex::default()
    };
    let dv_far = DcPvr2Vertex::from_ta_vertex(&v_far, 640.0, 480.0, 0, 0.5);
    let dv_near = DcPvr2Vertex::from_ta_vertex(&v_near, 640.0, 480.0, 0, 0.5);
    assert!((dv_far.pos[2] - 1.8 / 2.8).abs() < 1e-6);
    assert!((dv_near.pos[2] - 2.0 / 3.0).abs() < 1e-6);
    assert!(dv_near.pos[2] > dv_far.pos[2]);
    assert_eq!(dv_near.pos[3], 2.0);
    let mv_vtx = DcPvr2Vertex::from_mv_pos([10.0, 10.0, 5.0], 640.0, 480.0, 1.0);
    assert!((mv_vtx.pos[2] - 5.0 / 6.0).abs() < 1e-6);
    assert_eq!(mv_vtx.pos[3], 5.0);

    // 3. SwRasterizer GREATER depth tests with inv_w > 1.0 (chroma-circuit HUD 2.0 > 1.8,
    //    kos-test GPU P8 Depth 8.0 > 2.0, and Punch-Through 5.0 > 2.0!)
    let mut pvr = setup_small_pvr2(32, 32);
    let isp_greater = 4u32 << 29; // Strict GREATER
    pvr.mmio_write_u32(reg::PT_ALPHA_REF, 128);
    pvr.mmio_write_u32(reg::TA_LIST_INIT, 0x8000_0000);

    // Opaque box at inv_w = 1.8 (Red), then HUD text at inv_w = 2.0 (Green) using strict GREATER
    pvr.ta_submit_words(&ta_cmd_polygon_global(
        0x02,
        ListType::Opaque,
        isp_greater,
        TSP_ALPHA_NOFOG,
        0,
    ));
    pvr.ta_submit_words(&ta_vtx_type0(0.0, 0.0, 1.8, 0xFFFF_0000, false));
    pvr.ta_submit_words(&ta_vtx_type0(32.0, 0.0, 1.8, 0xFFFF_0000, false));
    pvr.ta_submit_words(&ta_vtx_type0(0.0, 32.0, 1.8, 0xFFFF_0000, false));
    pvr.ta_submit_words(&ta_vtx_type0(32.0, 32.0, 1.8, 0xFFFF_0000, true));
    // Nearer HUD at inv_w = 2.0 (x=0..16)
    pvr.ta_submit_words(&ta_vtx_type0(0.0, 0.0, 2.0, 0xFF00_FF00, false));
    pvr.ta_submit_words(&ta_vtx_type0(16.0, 0.0, 2.0, 0xFF00_FF00, false));
    pvr.ta_submit_words(&ta_vtx_type0(0.0, 32.0, 2.0, 0xFF00_FF00, false));
    pvr.ta_submit_words(&ta_vtx_type0(16.0, 32.0, 2.0, 0xFF00_FF00, true));
    // Even nearer Depth quad at inv_w = 8.0 (x=0..8)
    pvr.ta_submit_words(&ta_vtx_type0(0.0, 0.0, 8.0, 0xFF00_00FF, false));
    pvr.ta_submit_words(&ta_vtx_type0(8.0, 0.0, 8.0, 0xFF00_00FF, false));
    pvr.ta_submit_words(&ta_vtx_type0(0.0, 32.0, 8.0, 0xFF00_00FF, false));
    pvr.ta_submit_words(&ta_vtx_type0(8.0, 32.0, 8.0, 0xFF00_00FF, true));
    pvr.ta_submit_words(&ta_cmd_end_of_list());

    // Punch-through at inv_w = 5.0 (Yellow) over inv_w = 2.0 (x=10..14) and behind inv_w = 8.0 (x=2..6)
    pvr.ta_submit_words(&ta_cmd_polygon_global(
        0x02,
        ListType::PunchThrough,
        isp_greater,
        TSP_ALPHA_NOFOG,
        0,
    ));
    pvr.ta_submit_words(&ta_vtx_type0(2.0, 0.0, 5.0, 0xFFFF_FF00, false));
    pvr.ta_submit_words(&ta_vtx_type0(14.0, 0.0, 5.0, 0xFFFF_FF00, false));
    pvr.ta_submit_words(&ta_vtx_type0(2.0, 32.0, 5.0, 0xFFFF_FF00, false));
    pvr.ta_submit_words(&ta_vtx_type0(14.0, 32.0, 5.0, 0xFFFF_FF00, true));
    pvr.ta_submit_words(&ta_cmd_end_of_list());

    pvr.mmio_write_u32(reg::STARTRENDER, 1);

    assert_eq!(px_at(&pvr, 24, 16), [255, 0, 0, 255]); // 1.8 Red
    assert_eq!(px_at(&pvr, 15, 16), [0, 255, 0, 255]); // 2.0 > 1.8 Green
    assert_eq!(px_at(&pvr, 12, 16), [255, 255, 0, 255]); // PT 5.0 > 2.0 Yellow
    assert_eq!(px_at(&pvr, 4, 16), [0, 0, 255, 255]); // 8.0 beats PT 5.0 Blue
}

#[test]
fn ta_group_en_strip_len_does_not_truncate_strip_before_eos() {
    let mut pvr = Pvr2::new();
    pvr.mmio_write_u32(reg::TA_LIST_INIT, 0x8000_0000);
    // group_en = 1 (bit 23), strip_len = 2 (bits 19..18 = 1), gouraud = 1 (chroma-circuit header)
    let para_low = (1 << 23) | (1 << 18) | (1 << 1);
    pvr.ta_submit_words(&ta_cmd_polygon_global(
        para_low,
        ListType::Opaque,
        ISP_GEQ,
        TSP_ALPHA_NOFOG,
        0,
    ));
    // Submit a 6-vertex continuous ribbon (2 quads = 4 triangles) with EOS only on vertex 5
    for i in 0..6u32 {
        let x = (i / 2) as f32 * 10.0;
        let y = (i % 2) as f32 * 10.0;
        pvr.ta_submit_words(&ta_vtx_type0(x, y, 0.5, 0xFFFF_FFFF, i == 5));
    }
    pvr.ta_submit_words(&ta_cmd_end_of_list());

    assert_eq!(
        pvr.ta.opaque.len(),
        4,
        "6-vertex strip with group_en+strip_len=2 must emit all 4 triangles until EndOfStrip"
    );
}

#[test]
fn sw_rasterizer_flat_shading_top_left_seam_opaque_alpha_mv_or_oit_toggle_and_mipmaps() {
    // 1. Flat shading (`!g.gouraud`) uses provoking vertex (v2 = Blue), while Gouraud interpolates
    let render_shade = |gouraud: bool| -> ([u8; 4], DcPvr2Vertex) {
        let mut pvr = setup_small_pvr2(32, 32);
        pvr.mmio_write_u32(reg::TA_LIST_INIT, 0x8000_0000);
        let para_low = if gouraud { 1 << 1 } else { 0 };
        pvr.ta_submit_words(&ta_cmd_polygon_global(
            para_low,
            ListType::Opaque,
            ISP_GEQ,
            TSP_ALPHA_NOFOG,
            0,
        ));
        pvr.ta_submit_words(&ta_vtx_type0(0.0, 0.0, 0.5, 0xFFFF_0000, false)); // Red
        pvr.ta_submit_words(&ta_vtx_type0(32.0, 0.0, 0.5, 0xFF00_FF00, false)); // Green
        pvr.ta_submit_words(&ta_vtx_type0(0.0, 32.0, 0.5, 0xFF00_00FF, true)); // Blue (provoking)
        pvr.ta_submit_words(&ta_cmd_end_of_list());
        pvr.mmio_write_u32(reg::STARTRENDER, 1);

        let mut cmd = GpuCommandBuffer::with_capacity(1024);
        pvr.emit_gpu_commands(&mut cmd, ShaderPipelineId::DcPvr2);
        let v0 = cmd
            .iter()
            .find_map(|c| {
                if c.opcode == GpuCommandOpcode::UploadVertices {
                    DcPvr2Vertex::from_le_bytes(&c.payload[8..72])
                } else {
                    None
                }
            })
            .unwrap();
        (px_at(&pvr, 4, 4), v0)
    };
    let (flat_px, flat_v0) = render_shade(false);
    let (gouraud_px, _) = render_shade(true);
    assert_eq!(flat_px, [0, 0, 255, 255], "flat shading must use provoking vertex color");
    assert_eq!(flat_v0.base_color, [0.0, 0.0, 1.0, 1.0]);
    assert!(gouraud_px[0] > 150, "gouraud shading near red vertex must interpolate red");

    // 2. Top-left fill rule: translucent quad split along diagonal has ZERO double-blended seams
    let mut pvr_seam = setup_small_pvr2(16, 16);
    pvr_seam.mmio_write_u32(reg::TA_LIST_INIT, 0x8000_0000);
    pvr_seam.ta_submit_words(&ta_cmd_polygon_global(
        0x02,
        ListType::Translucent,
        ISP_GEQ,
        TSP_ALPHA_NOFOG,
        0,
    ));
    // Two triangles sharing diagonal (0,0) -- (16,16)
    pvr_seam.ta_submit_words(&ta_vtx_type0(0.0, 0.0, 0.5, 0x80FF_0000, false));
    pvr_seam.ta_submit_words(&ta_vtx_type0(16.0, 0.0, 0.5, 0x80FF_0000, false));
    pvr_seam.ta_submit_words(&ta_vtx_type0(16.0, 16.0, 0.5, 0x80FF_0000, true));
    pvr_seam.ta_submit_words(&ta_vtx_type0(0.0, 0.0, 0.5, 0x80FF_0000, false));
    pvr_seam.ta_submit_words(&ta_vtx_type0(16.0, 16.0, 0.5, 0x80FF_0000, false));
    pvr_seam.ta_submit_words(&ta_vtx_type0(0.0, 16.0, 0.5, 0x80FF_0000, true));
    pvr_seam.ta_submit_words(&ta_cmd_end_of_list());
    pvr_seam.mmio_write_u32(reg::STARTRENDER, 1);
    for y in 0..16u16 {
        for x in 0..16u16 {
            let p = px_at(&pvr_seam, x, y);
            assert!(
                (p[0] as i32 - 128).abs() <= 2 && p[3] == 0xFF,
                "seam or crack detected at ({x},{y}): {p:?}"
            );
        }
    }

    // 3. Opaque output alpha = 0xFF even for (Zero, Zero) and (InvDstAlpha, Zero) blend modes
    let mut pvr_alpha = setup_small_pvr2(16, 16);
    pvr_alpha.mmio_write_u32(reg::TA_LIST_INIT, 0x8000_0000);
    // src_blend = 0 (Zero), dst_blend = 0 (Zero), fog = Off (2), use_alpha = 1
    let tsp_zero_zero = (2 << 22) | (1 << 20);
    pvr_alpha.ta_submit_words(&ta_cmd_polygon_global(
        0x02,
        ListType::Translucent,
        ISP_GEQ,
        tsp_zero_zero,
        0,
    ));
    pvr_alpha.ta_submit_words(&ta_vtx_type0(0.0, 0.0, 0.5, 0xFFFF_FFFF, false));
    pvr_alpha.ta_submit_words(&ta_vtx_type0(16.0, 0.0, 0.5, 0xFFFF_FFFF, false));
    pvr_alpha.ta_submit_words(&ta_vtx_type0(0.0, 16.0, 0.5, 0xFFFF_FFFF, false));
    pvr_alpha.ta_submit_words(&ta_vtx_type0(16.0, 16.0, 0.5, 0xFFFF_FFFF, true));
    pvr_alpha.ta_submit_words(&ta_cmd_end_of_list());
    pvr_alpha.mmio_write_u32(reg::STARTRENDER, 1);
    assert_eq!(
        px_at(&pvr_alpha, 8, 8),
        [0, 0, 0, 0xFF],
        "(Zero, Zero) blend must output opaque black alpha=0xFF"
    );

    // 4. Modifier Volume FirstPolygonInclude uses OR (overlapping tris stay shadowed) &
    //    behind-surface LastPolygonExclude does not cancel front shadow (matches WGP1 smoke ROM)
    let mut pvr_mv = setup_small_pvr2(32, 32);
    pvr_mv.mmio_write_u32(reg::FPU_SHAD_SCALE, 0x0000_0180); // 0.5 shadow
    pvr_mv.mmio_write_u32(reg::TA_LIST_INIT, 0x8000_0000);
    pvr_mv.ta_submit_words(&ta_cmd_polygon_global(
        (1 << 7) | 0x02,
        ListType::Opaque,
        ISP_GEQ,
        TSP_ALPHA_NOFOG,
        0,
    ));
    pvr_mv.ta_submit_words(&ta_vtx_type0(0.0, 0.0, 0.5, 0xFFC8_C8C8, false));
    pvr_mv.ta_submit_words(&ta_vtx_type0(32.0, 0.0, 0.5, 0xFFC8_C8C8, false));
    pvr_mv.ta_submit_words(&ta_vtx_type0(0.0, 32.0, 0.5, 0xFFC8_C8C8, false));
    pvr_mv.ta_submit_words(&ta_vtx_type0(32.0, 32.0, 0.5, 0xFFC8_C8C8, true));
    pvr_mv.ta_submit_words(&ta_cmd_end_of_list());

    // Two identical overlapping FirstPolygonInclude tris at z=0.85 + Exclude behind at z=0.15
    pvr_mv.ta_submit_words(&ta_cmd_polygon_global(
        0,
        ListType::OpaqueModifierVolume,
        1 << 29,
        0,
        0,
    ));
    let (m0, m1) = ta_vtx_type17_mv([0.0, 0.0, 0.85], [32.0, 0.0, 0.85], [0.0, 32.0, 0.85], true);
    pvr_mv.ta_submit_words(&m0);
    pvr_mv.ta_submit_words(&m1);
    pvr_mv.ta_submit_words(&m0); // Second overlapping FirstPolygonInclude tri!
    pvr_mv.ta_submit_words(&m1);
    pvr_mv.ta_submit_words(&ta_cmd_polygon_global(
        0,
        ListType::OpaqueModifierVolume,
        2 << 29, // LastPolygonExclude behind opaque z=0.5
        0,
        0,
    ));
    let (e0, e1) = ta_vtx_type17_mv([0.0, 0.0, 0.15], [32.0, 0.0, 0.15], [0.0, 32.0, 0.15], true);
    pvr_mv.ta_submit_words(&e0);
    pvr_mv.ta_submit_words(&e1);
    pvr_mv.ta_submit_words(&ta_cmd_end_of_list());
    pvr_mv.mmio_write_u32(reg::STARTRENDER, 1);
    let mv_px = px_at(&pvr_mv, 8, 8);
    assert!(
        (mv_px[0] as i32 - 100).abs() <= 2,
        "overlapping FirstPolygonInclude must OR (not XOR) and stay shadowed: {mv_px:?}"
    );

    // 5. SwRasterizer honors `video_cfg.oit_enabled = false` (`--no-dc-oit`)
    let run_oit_mode = |oit: bool| -> [u8; 4] {
        let mut pvr = setup_small_pvr2(16, 16);
        let mut cfg = pvr.video_cfg;
        cfg.oit_enabled = oit;
        pvr.set_video_config(cfg);
        pvr.mmio_write_u32(reg::TA_LIST_INIT, 0x8000_0000);
        // Submit Near Red (0.8) BEFORE Far Blue (0.4) over black
        pvr.ta_submit_words(&ta_cmd_polygon_global(
            0x02,
            ListType::Translucent,
            ISP_GEQ,
            TSP_ALPHA_NOFOG,
            0,
        ));
        pvr.ta_submit_words(&ta_vtx_type0(0.0, 0.0, 0.8, 0x80FF_0000, false));
        pvr.ta_submit_words(&ta_vtx_type0(16.0, 0.0, 0.8, 0x80FF_0000, false));
        pvr.ta_submit_words(&ta_vtx_type0(0.0, 16.0, 0.8, 0x80FF_0000, false));
        pvr.ta_submit_words(&ta_vtx_type0(16.0, 16.0, 0.8, 0x80FF_0000, true));
        pvr.ta_submit_words(&ta_vtx_type0(0.0, 0.0, 0.4, 0x8000_00FF, false));
        pvr.ta_submit_words(&ta_vtx_type0(16.0, 0.0, 0.4, 0x8000_00FF, false));
        pvr.ta_submit_words(&ta_vtx_type0(0.0, 16.0, 0.4, 0x8000_00FF, false));
        pvr.ta_submit_words(&ta_vtx_type0(16.0, 16.0, 0.4, 0x8000_00FF, true));
        pvr.ta_submit_words(&ta_cmd_end_of_list());
        pvr.mmio_write_u32(reg::STARTRENDER, 1);
        px_at(&pvr, 8, 8)
    };
    let with_oit = run_oit_mode(true);
    let without_oit = run_oit_mode(false);
    assert!(with_oit[0] > with_oit[2], "OIT puts Near Red on top: {with_oit:?}");
    assert!(
        without_oit[2] > without_oit[0],
        "--no-dc-oit blends Far Blue last in submission order: {without_oit:?}"
    );

    // 6. Mipmap LOD selection: 32×32 mipmapped RGB565 (LOD0=Red, LOD1=Green, LOD2=Blue)
    let mut pvr_mip = setup_small_pvr2(64, 64);
    let mip_base = 0x1_0000u32;
    let fill_mip = |vram: &mut Pvr2Vram, dim: u32, log2_idx: usize, col565: u16| {
        let base = mip_base + MIP_OFFSET_16BPP[log2_idx];
        for y in 0..dim {
            for x in 0..dim {
                let tw = twiddle_index(x, y, dim, dim);
                vram.write64_u16(base + tw * 2, col565);
            }
        }
    };
    fill_mip(&mut pvr_mip.vram, 32, 5, 0xF800); // LOD 0 (32×32): Red
    fill_mip(&mut pvr_mip.vram, 16, 4, 0x07E0); // LOD 1 (16×16): Green
    fill_mip(&mut pvr_mip.vram, 8, 3, 0x001F); // LOD 2 (8×8): Blue
    fill_mip(&mut pvr_mip.vram, 4, 2, 0xFFFF); // LOD 3 (4×4): White

    // 32×32 texture (u_shift=2, v_shift=2), mip_d_adjust=4 (normal 1.0x), Decal, fog Off
    let tsp_mip = (4 << 29) | (5 << 26) | (2 << 22) | (1 << 20) | (4 << 8) | (2 << 3) | 2;
    let tcw_mip = (1 << 31) | (1 << 27) | (mip_base >> 3); // mipmapped RGB565 twiddled

    let sample_quad_size = |pvr: &mut Pvr2, sz: f32| -> [u8; 4] {
        pvr.mmio_write_u32(reg::TA_LIST_INIT, 0x8000_0000);
        pvr.ta_submit_words(&ta_cmd_polygon_global(
            (1 << 3) | 0x02,
            ListType::Opaque,
            ISP_GEQ,
            tsp_mip,
            tcw_mip,
        ));
        pvr.ta_submit_words(&ta_vtx_type3(0.0, 0.0, 0.5, 0.0, 0.0, 0xFFFF_FFFF, 0, false));
        pvr.ta_submit_words(&ta_vtx_type3(sz, 0.0, 0.5, 1.0, 0.0, 0xFFFF_FFFF, 0, false));
        pvr.ta_submit_words(&ta_vtx_type3(0.0, sz, 0.5, 0.0, 1.0, 0xFFFF_FFFF, 0, false));
        pvr.ta_submit_words(&ta_vtx_type3(sz, sz, 0.5, 1.0, 1.0, 0xFFFF_FFFF, 0, true));
        pvr.ta_submit_words(&ta_cmd_end_of_list());
        pvr.mmio_write_u32(reg::STARTRENDER, 1);
        px_at(pvr, (sz * 0.5) as u16, (sz * 0.5) as u16)
    };
    assert_eq!(sample_quad_size(&mut pvr_mip, 32.0), [255, 0, 0, 255]); // LOD 0 Red
    assert_eq!(sample_quad_size(&mut pvr_mip, 16.0), [0, 255, 0, 255]); // LOD 1 Green
    assert_eq!(sample_quad_size(&mut pvr_mip, 8.0), [0, 0, 255, 255]); // LOD 2 Blue
}
