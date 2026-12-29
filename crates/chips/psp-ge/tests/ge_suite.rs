// SPDX-License-Identifier: MIT
//! Exhaustive verification suite for `wasmulator-psp-ge`:
//! - GE register file, 24-bit floats, matrix uploads, lighting, fog, blend/stencil/test states
//! - Display-list control flow (BASE/OFFSET/ORIGIN/JUMP/BJUMP/CALL/RET/SIGNAL/FINISH/END/stall/TRXKICK)
//! - Full `VTYPE` vertex pipeline (morphing, 8-bone skinning, 4-light lighting, Through mode, all 7 primitives)
//! - Bicubic Bezier & Cubic B-Spline surface tessellation
//! - Texture decoding (16×8 unswizzle, 5650/5551/4444/8888, T4/T8/T16/T32 CLUT, DXT1/3/5, xxhash64 dedup)
//! - Locked `SHADER_PSP_GU` (`ShaderPipelineId::PspGu = 2`) 64B vertex / 128B Uniform Slot 0 wire verification
//! - Virtual EDRAM RTT tracking (`1..=8`, `BindVirtualRtt`, `CaptureVirtualRtt` + `0x0100` async readback)
//! - Software 3D reference rasterizer (`render_frame` == `render_wgp1` bit-exact parity)
//! - Guest-only `serde` snapshot round-trip (`postcard` + `serde_json`).

use wasmulator_core_api::{
    GpuCommandBuffer, GpuCommandOpcode, ShaderPipelineId, GPU_COMMAND_STREAM_MAGIC,
    GPU_COMMAND_STREAM_VERSION,
};
use wasmulator_psp_ge::{
    attr_bits, bspline_cubic_basis, cmd, encode_ge_float24, encode_uniform_slot0, ge_float24,
    gu_flags, pack_ge_cmd, pack_psp_gu_attr0, swizzle_16x8, tex_upload_flags, unpack_4444,
    unpack_5551, unpack_5650, unpack_8888, unpack_psp_gu_attr0, unswizzle_16x8,
    DecodedUniformSlot0, FlatGeMemory, GeCallback, GeEvent, GeListStatus, GeMemory, GeState, PspGe,
    PspGuVertex, SwRasterizer, TextureCache, TexturePixelFormat, VertexFormat,
    CAPTURE_RTT_FLAG_ASYNC_CPU_READBACK, DEFAULT_MAX_DL_STEPS, MAX_FRAME_BATCHES, PSP_EDRAM_BASE,
    PSP_SCREEN_HEIGHT, PSP_SCREEN_WIDTH, SHADER_PSP_GU_UNIFORM_SLOT0_BYTES,
    SHADER_PSP_GU_VERTEX_STRIDE, TEX_FORMAT_RGBA8888, TOPOLOGY_TRIANGLE_LIST,
};
use wasmulator_runtime_common::xxhash64;

const RAM_BASE: u32 = 0x0800_0000;

fn push_mat4x3(list: &mut Vec<u32>, start_cmd: u8, upload_cmd: u8, m: &[f32; 12]) {
    list.push(pack_ge_cmd(start_cmd, 0));
    for &f in m {
        list.push(pack_ge_cmd(upload_cmd, encode_ge_float24(f)));
    }
}

fn push_mat4x4(list: &mut Vec<u32>, m: &[f32; 16]) {
    list.push(pack_ge_cmd(cmd::PMS, 0));
    for &f in m {
        list.push(pack_ge_cmd(cmd::PROJ, encode_ge_float24(f)));
    }
}

fn push_vaddr(list: &mut Vec<u32>, addr: u32) {
    list.push(pack_ge_cmd(cmd::BASE, (addr >> 8) & 0x00FF_0000));
    list.push(pack_ge_cmd(cmd::VADDR, addr & 0x00FF_FFFF));
}

fn push_iaddr(list: &mut Vec<u32>, addr: u32) {
    list.push(pack_ge_cmd(cmd::BASE, (addr >> 8) & 0x00FF_0000));
    list.push(pack_ge_cmd(cmd::IADDR, addr & 0x00FF_FFFF));
}

fn push_fbp(list: &mut Vec<u32>, fbp: u32, stride: u16) {
    list.push(pack_ge_cmd(cmd::FBP, fbp & 0x00FF_FFFF));
    list.push(pack_ge_cmd(
        cmd::FBW,
        ((fbp >> 8) & 0x00FF_0000) | (stride as u32),
    ));
}

fn push_tbp0(list: &mut Vec<u32>, tbp: u32, stride: u16) {
    list.push(pack_ge_cmd(cmd::TBP0, tbp & 0x00FF_FFFF));
    list.push(pack_ge_cmd(
        cmd::TBW0,
        ((tbp >> 8) & 0x00FF_0000) | (stride as u32),
    ));
}

fn push_full_viewport_scissor(list: &mut Vec<u32>, w: u16, h: u16) {
    list.push(pack_ge_cmd(cmd::OFFSETX, ((2048 - w / 2) as u32) << 4));
    list.push(pack_ge_cmd(cmd::OFFSETY, ((2048 - h / 2) as u32) << 4));
    list.push(pack_ge_cmd(cmd::XPOS, encode_ge_float24(2048.0)));
    list.push(pack_ge_cmd(cmd::YPOS, encode_ge_float24(2048.0)));
    list.push(pack_ge_cmd(cmd::ZPOS, encode_ge_float24(32767.5)));
    list.push(pack_ge_cmd(cmd::XSCALE, encode_ge_float24(w as f32 * 0.5)));
    list.push(pack_ge_cmd(
        cmd::YSCALE,
        encode_ge_float24(-(h as f32 * 0.5)),
    ));
    list.push(pack_ge_cmd(cmd::ZSCALE, encode_ge_float24(32767.5)));
    list.push(pack_ge_cmd(cmd::REGION1, 0));
    list.push(pack_ge_cmd(
        cmd::REGION2,
        ((w - 1) as u32) | (((h - 1) as u32) << 10),
    ));
    list.push(pack_ge_cmd(cmd::SCISSOR1, 0));
    list.push(pack_ge_cmd(
        cmd::SCISSOR2,
        ((w - 1) as u32) | (((h - 1) as u32) << 10),
    ));
}

// ================================================================================================
// 1. GE Register File, 24-bit Floats, Matrices & All 256 Command Opcodes
// ================================================================================================

#[test]
fn registers_float24_and_all_256_commands() {
    for &v in &[0.0f32, 1.0, -1.0, 240.0, -136.0, 32767.5, 0.25, 123.5] {
        let enc = encode_ge_float24(v);
        let dec = ge_float24(enc);
        assert!((dec - v).abs() < 1e-4, "float24 mismatch for {v}: {dec}");
    }

    let mut state = GeState::new();
    for op in 0u8..=255 {
        let arg = ((op as u32) * 0x0101) & 0x00FF_FFFF;
        state.apply_register_cmd(op, arg, 0x0800_1000);
        assert_eq!(state.cmd_reg(op), arg);
    }
}

#[test]
fn matrix_uploads_world_view_proj_tex_and_8_bones() {
    let mut mem = FlatGeMemory::new(64 * 1024);
    let mut ge = PspGe::new();
    let mut dl = Vec::new();

    let world = [
        2.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 4.0, 10.0, 20.0, 30.0,
    ];
    let view = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -5.0];
    let proj = [
        1.5, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, -1.0, -1.0, 0.0, 0.0, -0.5, 0.0,
    ];
    let tex = [0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 1.0, 0.25, 0.75, 0.0];

    push_mat4x3(&mut dl, cmd::WMS, cmd::WORLD, &world);
    push_mat4x3(&mut dl, cmd::VMS, cmd::VIEW, &view);
    push_mat4x4(&mut dl, &proj);
    push_mat4x3(&mut dl, cmd::TMS, cmd::TGEN, &tex);

    // Upload all 8 bone matrices (96 floats) sequentially from BOFS = 0
    dl.push(pack_ge_cmd(cmd::BOFS, 0));
    for b in 0..8 {
        for elem in 0..12 {
            let val = (b * 12 + elem) as f32;
            dl.push(pack_ge_cmd(cmd::BONE, encode_ge_float24(val)));
        }
    }
    // All 8 morph weights
    for m in 0..8u8 {
        dl.push(pack_ge_cmd(
            cmd::MW0 + m,
            encode_ge_float24((m as f32 + 1.0) * 0.125),
        ));
    }
    dl.push(pack_ge_cmd(cmd::END, 0));

    mem.write_cmd_list(RAM_BASE, &dl);
    assert_eq!(
        ge.execute_list(&mut mem, RAM_BASE, 0),
        GeListStatus::Finished
    );

    assert_eq!(ge.state.world_mtx, world);
    assert_eq!(ge.state.view_mtx, view);
    assert_eq!(ge.state.proj_mtx, proj);
    assert_eq!(ge.state.tex_mtx, tex);
    for b in 0..8 {
        for elem in 0..12 {
            assert_eq!(ge.state.bone_mtx[b][elem], (b * 12 + elem) as f32);
        }
    }
    for m in 0..8 {
        assert!((ge.state.morph_weights[m] - (m as f32 + 1.0) * 0.125).abs() < 1e-5);
    }
}

// ================================================================================================
// 2. Display-List Control Flow: Stall, CALL/RET, JUMP, BBOX/BJUMP, SIGNAL/FINISH, TRXKICK
// ================================================================================================

#[derive(Default)]
struct RecordingCallback {
    signals: Vec<(u8, u16, u16, u32)>,
    finishes: Vec<(u16, u32)>,
}

impl GeCallback for RecordingCallback {
    fn on_signal(&mut self, behavior: u8, arg: u16, end_arg: u16, pc: u32) {
        self.signals.push((behavior, arg, end_arg, pc));
    }
    fn on_finish(&mut self, arg: u16, pc: u32) {
        self.finishes.push((arg, pc));
    }
}

#[test]
fn display_list_call_ret_jump_stall_signal_finish() {
    let mut mem = FlatGeMemory::new(64 * 1024);
    let mut ge = PspGe::new();
    let mut cb = RecordingCallback::default();

    let main_addr = RAM_BASE + 0x1000;
    let sub_addr = RAM_BASE + 0x2000;
    let jump_addr = RAM_BASE + 0x3000;

    // Subroutine at 0x0800_2000 sets FOG_COLOR = 0x00112233 and RETs
    let sub_dl = [
        pack_ge_cmd(cmd::FCOL, 0x0011_2233),
        pack_ge_cmd(cmd::RET, 0),
    ];
    mem.write_cmd_list(sub_addr, &sub_dl);

    // Jump target at 0x0800_3000 signals continue (0x02), signals suspend (0x01), then FINISH + END
    let jump_dl = [
        pack_ge_cmd(cmd::SIGNAL, (0x02 << 16) | 0x00AB),
        pack_ge_cmd(cmd::END, 0x00CD),
        pack_ge_cmd(cmd::TEC, 0x00AA_BBCC),
        pack_ge_cmd(cmd::SIGNAL, (0x01 << 16) | 0x0042),
        pack_ge_cmd(cmd::END, 0x0099),
        pack_ge_cmd(cmd::FINISH, 0x1234),
        pack_ge_cmd(cmd::END, 0),
    ];
    mem.write_cmd_list(jump_addr, &jump_dl);

    // Main list: BASE=0x08, CALL sub, [STALL HERE], JUMP jump_addr
    let main_dl = [
        pack_ge_cmd(cmd::BASE, 0x0008_0000),
        pack_ge_cmd(cmd::CALL, sub_addr & 0x00FF_FFFF),
        // Stall address points here (main_addr + 8):
        pack_ge_cmd(cmd::JUMP, jump_addr & 0x00FF_FFFF),
    ];
    mem.write_cmd_list(main_addr, &main_dl);

    // Run until stall at main_addr + 8
    let stall1 = main_addr + 8;
    let st =
        ge.execute_list_with_callback(&mut mem, main_addr, stall1, &mut cb, DEFAULT_MAX_DL_STEPS);
    assert_eq!(st, GeListStatus::Stalled);
    assert_eq!(ge.state.cmd_reg(cmd::FCOL), 0x0011_2233);
    assert_eq!(ge.state.cmd_reg(cmd::TEC), 0);

    // Release stall -> executes JUMP -> SIGNAL(0x02 continue) -> TEC -> SIGNAL(0x01 suspend)
    let st2 = ge.update_stall_and_step(&mut mem, 0, &mut cb, DEFAULT_MAX_DL_STEPS);
    assert_eq!(st2, GeListStatus::SignalPaused);
    assert_eq!(ge.state.cmd_reg(cmd::TEC), 0x00AA_BBCC);
    assert_eq!(cb.signals.len(), 2);
    assert_eq!(cb.signals[0].0, 0x02);
    assert_eq!(cb.signals[0].1, 0x00AB);
    assert_eq!(cb.signals[0].2, 0x00CD);
    assert_eq!(cb.signals[1].0, 0x01);
    assert_eq!(cb.signals[1].1, 0x0042);
    assert_eq!(cb.signals[1].2, 0x0099);

    // Resume from signal pause -> FINISH + END
    ge.dl.resume();
    let st3 = ge.dl.step_list(
        &mut mem,
        &mut ge.state,
        &mut ge.frame,
        &mut ge.tex_cache,
        &mut ge.rtt_tracker,
        &mut cb,
        ge.internal_scale,
        DEFAULT_MAX_DL_STEPS,
    );
    assert_eq!(st3, GeListStatus::Finished);
    assert_eq!(cb.finishes.len(), 1);
    assert_eq!(cb.finishes[0].0, 0x1234);
    assert!(ge
        .dl
        .events()
        .iter()
        .any(|e| matches!(e, GeEvent::Finish { arg: 0x1234, .. })));
}

#[test]
fn display_list_bbox_and_bjump_culling() {
    let mut mem = FlatGeMemory::new(64 * 1024);
    let mut ge = PspGe::new();

    // 2 vertices completely outside +X clip plane (x > w=1) -> BBOX fails -> BJUMP taken
    let vtx_out = RAM_BASE + 0x400;
    mem.write_f32_slice(vtx_out, &[5.0, 0.0, 0.0, 6.0, 0.5, 0.0]);
    // 2 vertices inside frustum -> BBOX succeeds -> BJUMP NOT taken
    let vtx_in = RAM_BASE + 0x500;
    mem.write_f32_slice(vtx_in, &[-0.5, -0.5, 0.0, 0.5, 0.5, 0.0]);

    let dl_addr = RAM_BASE + 0x1000;
    let skip_target = dl_addr + 28; // after skipped TEC write
    let mut dl = Vec::new();
    // VTYPE = VERTEX_32BITF (bits 7..8 = 3 -> 0x180)
    dl.push(pack_ge_cmd(cmd::VTYPE, 3 << 7));
    push_vaddr(&mut dl, vtx_out);
    dl.push(pack_ge_cmd(cmd::BBOX, 2));
    dl.push(pack_ge_cmd(cmd::BJUMP, skip_target & 0x00FF_FFFF)); // pc idx 4 -> 5
    dl.push(pack_ge_cmd(cmd::TEC, 0x00FF_0000)); // SHOULD BE SKIPPED (idx 5)
    dl.push(pack_ge_cmd(cmd::NOP, 0)); // idx 6
                                       // skip_target = dl_addr + 7*4 = dl_addr + 28:
    dl.push(pack_ge_cmd(cmd::FCOL, 0x0000_FF00)); // idx 7 -> executed
    push_vaddr(&mut dl, vtx_in);
    dl.push(pack_ge_cmd(cmd::BBOX, 2));
    dl.push(pack_ge_cmd(cmd::END, 0));

    mem.write_cmd_list(dl_addr, &dl);
    assert_eq!(
        ge.execute_list(&mut mem, dl_addr, 0),
        GeListStatus::Finished
    );
    assert_eq!(
        ge.state.cmd_reg(cmd::TEC),
        0,
        "BJUMP should have skipped TEC"
    );
    assert_eq!(ge.state.cmd_reg(cmd::FCOL), 0x0000_FF00);
    assert!(
        ge.state.bbox_result,
        "second BBOX inside frustum must succeed"
    );
}

#[test]
fn display_list_trxkick_block_dma_16bit_and_32bit() {
    let mut mem = FlatGeMemory::new(256 * 1024);
    let mut ge = PspGe::new();

    let src_ram = RAM_BASE + 0x4000;
    let dst_edram = PSP_EDRAM_BASE + 0x10000;
    // Write a 4×2 32-bit block at source stride 8, source offset (2, 1)
    for y in 0..2u32 {
        for x in 0..4u32 {
            let val = 0xAA00_0000 | ((y + 1) << 8) | (x + 1);
            let off = ((1 + y) * 8 + (2 + x)) * 4;
            mem.write_u32(src_ram + off, val);
        }
    }

    let dl = [
        pack_ge_cmd(cmd::TRXSBP, src_ram & 0x00FF_FFFF),
        pack_ge_cmd(cmd::TRXSBW, ((src_ram >> 8) & 0x00FF_0000) | 8),
        pack_ge_cmd(cmd::TRXDBP, dst_edram & 0x00FF_FFFF),
        pack_ge_cmd(cmd::TRXDBW, ((dst_edram >> 8) & 0x00FF_0000) | 16),
        pack_ge_cmd(cmd::TRXSPOS, 2 | (1 << 10)),
        pack_ge_cmd(cmd::TRXDPOS, 5 | (3 << 10)),
        pack_ge_cmd(cmd::TRXSIZE, (4 - 1) | ((2 - 1) << 10)),
        pack_ge_cmd(cmd::TRXKICK, 1), // 32-bit
        pack_ge_cmd(cmd::END, 0),
    ];
    mem.write_cmd_list(RAM_BASE, &dl);
    assert_eq!(
        ge.execute_list(&mut mem, RAM_BASE, 0),
        GeListStatus::Finished
    );

    for y in 0..2u32 {
        for x in 0..4u32 {
            let expected = 0xAA00_0000 | ((y + 1) << 8) | (x + 1);
            let dst_off = ((3 + y) * 16 + (5 + x)) * 4;
            assert_eq!(mem.read_u32(dst_edram + dst_off), expected);
        }
    }
    assert!(ge.dl.events().iter().any(|e| matches!(
        e,
        GeEvent::TrxKick {
            width: 4,
            height: 2,
            bpp: 4,
            ..
        }
    )));
}

#[test]
fn display_list_step_limit_prevents_infinite_loop() {
    let mut mem = FlatGeMemory::new(16 * 1024);
    let mut ge = PspGe::new();
    let mut cb = RecordingCallback::default();

    let dl = [
        pack_ge_cmd(cmd::BASE, 0x0008_0000),
        pack_ge_cmd(cmd::JUMP, 0), // infinite loop back to RAM_BASE
    ];
    mem.write_cmd_list(RAM_BASE, &dl);
    let st = ge.execute_list_with_callback(&mut mem, RAM_BASE, 0, &mut cb, 50);
    assert_eq!(st, GeListStatus::StepLimitReached);
    assert_eq!(ge.dl.commands_executed, 50);
}

// ================================================================================================
// 3. Vertex Pipeline: VTYPE, Morphing, 8-Bone Skinning, 4-Light Lighting, Primitives
// ================================================================================================

#[test]
fn vtype_alignment_and_stride_decoding() {
    // GU_TEXTURE_32BITF | GU_COLOR_8888 | GU_VERTEX_32BITF
    let fmt1 = VertexFormat::decode(3 | (7 << 2) | (3 << 7));
    assert_eq!(fmt1.uv_offset, 0);
    assert_eq!(fmt1.color_offset, 8);
    assert_eq!(fmt1.pos_offset, 12);
    assert_eq!(fmt1.one_vertex_size, 24);
    assert_eq!(fmt1.stride, 24);

    // GU_TEXTURE_16BIT | GU_COLOR_5650 | GU_NORMAL_8BIT | GU_VERTEX_16BIT
    let fmt2 = VertexFormat::decode(2 | (4 << 2) | (1 << 5) | (2 << 7));
    assert_eq!(fmt2.uv_offset, 0);
    assert_eq!(fmt2.color_offset, 4);
    assert_eq!(fmt2.normal_offset, 6);
    assert_eq!(fmt2.pos_offset, 10); // aligned from 9 -> 10
    assert_eq!(fmt2.one_vertex_size, 16);

    // 3 u8 weights + 2 morph targets + f32 position
    let fmt3 = VertexFormat::decode((1 << 9) | (2 << 14) | (1 << 18) | (3 << 7));
    assert_eq!(fmt3.weight_count, 3);
    assert_eq!(fmt3.morph_count, 2);
    assert_eq!(fmt3.pos_offset, 4); // 3 bytes aligned to 4
    assert_eq!(fmt3.one_vertex_size, 16);
    assert_eq!(fmt3.stride, 32); // 16 * 2 morph targets
}

#[test]
fn vertex_morphing_and_8_bone_skinning() {
    let mut mem = FlatGeMemory::new(64 * 1024);
    let mut ge = PspGe::new();

    // 2 morph targets, 2 f32 weights, f32 position
    // One morph target = [w0: f32, w1: f32, x: f32, y: f32, z: f32] = 20 bytes
    let vtype = (3 << 9) | (1 << 14) | (1 << 18) | (3 << 7); // WT=f32, WC=2, MC=2, VT=f32
    let vaddr = RAM_BASE + 0x1000;
    // Morph 0: weights (0.25, 0.75), pos (0, 0, 0)
    // Morph 1: weights (0.25, 0.75), pos (2, 4, 0)
    // With MW0=0.5, MW1=0.5 -> morphed pos = (1, 2, 0), weights = (0.25, 0.75)
    mem.write_f32_slice(
        vaddr,
        &[
            0.25, 0.75, 0.0, 0.0, 0.0, // v0 morph 0
            0.25, 0.75, 2.0, 4.0, 0.0, // v0 morph 1
            0.25, 0.75, 0.0, 0.0, 0.0, // v1 morph 0
            0.25, 0.75, 2.0, 4.0, 0.0, // v1 morph 1
            0.25, 0.75, 0.0, 0.0, 0.0, // v2 morph 0
            0.25, 0.75, 2.0, 4.0, 0.0, // v2 morph 1
        ],
    );

    // Bone 0 translates by (+4, 0, 0); Bone 1 translates by (0, +8, 0)
    // Expected skinned pos = 0.25*(1+4, 2, 0) + 0.75*(1, 2+8, 0) = (2.0, 8.0, 0.0)
    let bone0 = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 4.0, 0.0, 0.0];
    let bone1 = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 8.0, 0.0];

    let mut dl = Vec::new();
    dl.push(pack_ge_cmd(cmd::BOFS, 0));
    for &f in &bone0 {
        dl.push(pack_ge_cmd(cmd::BONE, encode_ge_float24(f)));
    }
    for &f in &bone1 {
        dl.push(pack_ge_cmd(cmd::BONE, encode_ge_float24(f)));
    }
    dl.push(pack_ge_cmd(cmd::MW0, encode_ge_float24(0.5)));
    dl.push(pack_ge_cmd(cmd::MW1, encode_ge_float24(0.5)));
    dl.push(pack_ge_cmd(cmd::VTYPE, vtype));
    push_vaddr(&mut dl, vaddr);
    dl.push(pack_ge_cmd(cmd::PRIM, (3 << 16) | 3)); // TRIANGLES, 3 verts
    dl.push(pack_ge_cmd(cmd::END, 0));

    mem.write_cmd_list(RAM_BASE, &dl);
    assert_eq!(
        ge.execute_list(&mut mem, RAM_BASE, 0),
        GeListStatus::Finished
    );
    assert_eq!(ge.frame.vertices.len(), 3);
    let p = ge.frame.vertices[0].clip_pos;
    assert!((p[0] - 2.0).abs() < 1e-4, "expected x=2.0, got {}", p[0]);
    assert!((p[1] - 8.0).abs() < 1e-4, "expected y=8.0, got {}", p[1]);
    assert!((p[2] - 0.0).abs() < 1e-4);
    assert!((p[3] - 1.0).abs() < 1e-4);
}

#[test]
fn lighting_4_lights_diffuse_and_separate_specular() {
    let mut mem = FlatGeMemory::new(64 * 1024);
    let mut ge = PspGe::new();

    // f32 normal + f32 position = 24 bytes/vtx
    let vaddr = RAM_BASE + 0x1000;
    mem.write_f32_slice(
        vaddr,
        &[
            0.0, 0.0, 1.0, -0.5, -0.5, 0.0, // v0
            0.0, 0.0, 1.0, 0.5, -0.5, 0.0, // v1
            0.0, 0.0, 1.0, 0.0, 0.5, 0.0, // v2
        ],
    );

    let mut dl = vec![
        pack_ge_cmd(cmd::LTE, 1),
        pack_ge_cmd(cmd::LTE0, 1),
        pack_ge_cmd(cmd::LMODE, 1),         // SEPARATE_SPECULAR
        pack_ge_cmd(cmd::ALC, 0x0000_0000), // zero global ambient
        pack_ge_cmd(cmd::ALA, 0xFF),
        pack_ge_cmd(cmd::EMC, 0x0000_0000),
        pack_ge_cmd(cmd::AMC, 0x0000_0000),
        pack_ge_cmd(cmd::AMA, 0xFF),
        pack_ge_cmd(cmd::DMC, 0x0000_00FF), // pure red diffuse material
        pack_ge_cmd(cmd::SMC, 0x00FF_0000), // pure blue specular material
        pack_ge_cmd(cmd::SPOW, encode_ge_float24(4.0)),
        // Light 0: Directional (type 0), Diffuse+Specular (kind 1), dir=(0,0,1)
        pack_ge_cmd(cmd::LT0, 1),
        pack_ge_cmd(cmd::LXP0, encode_ge_float24(0.0)),
        pack_ge_cmd(cmd::LYP0, encode_ge_float24(0.0)),
        pack_ge_cmd(cmd::LZP0, encode_ge_float24(1.0)),
        pack_ge_cmd(cmd::DLC0, 0x00FF_FFFF), // white diffuse light
        pack_ge_cmd(cmd::SLC0, 0x00FF_FFFF), // white specular light
        pack_ge_cmd(cmd::VTYPE, (3 << 5) | (3 << 7)),
    ];
    push_vaddr(&mut dl, vaddr);
    dl.push(pack_ge_cmd(cmd::PRIM, (3 << 16) | 3));
    dl.push(pack_ge_cmd(cmd::END, 0));

    mem.write_cmd_list(RAM_BASE, &dl);
    assert_eq!(
        ge.execute_list(&mut mem, RAM_BASE, 0),
        GeListStatus::Finished
    );

    let v = ge.frame.vertices[0];
    // Diffuse primary should be pure red, separate specular pure blue
    assert!((v.color[0] - 1.0).abs() < 1e-3);
    assert!(v.color[1] < 1e-3);
    assert!(v.color[2] < 1e-3);
    assert!(v.specular[0] < 1e-3);
    assert!(v.specular[1] < 1e-3);
    assert!((v.specular[2] - 1.0).abs() < 1e-3);
    let flags = unpack_psp_gu_attr0(v.attr[0]);
    assert_ne!(flags & attr_bits::SEPARATE_SPECULAR, 0);
}

#[test]
fn indexed_u16_primitives_strip_fan_sprite_line_point() {
    let mut mem = FlatGeMemory::new(64 * 1024);
    let mut ge = PspGe::new();

    // 4 Through-mode f32 vertices
    let vaddr = RAM_BASE + 0x1000;
    mem.write_f32_slice(
        vaddr,
        &[
            10.0, 10.0, 0.0, // 0
            50.0, 10.0, 0.0, // 1
            10.0, 50.0, 0.0, // 2
            50.0, 50.0, 0.0, // 3
        ],
    );
    let iaddr = RAM_BASE + 0x2000;
    for (i, &idx) in [0u16, 1, 2, 3].iter().enumerate() {
        mem.write_u16(iaddr + (i * 2) as u32, idx);
    }

    // VTYPE = THROUGH | INDEX_16BIT | VERTEX_32BITF
    let vtype = (1 << 23) | (2 << 11) | (3 << 7);
    let mut dl = Vec::new();
    push_full_viewport_scissor(&mut dl, PSP_SCREEN_WIDTH, PSP_SCREEN_HEIGHT);
    dl.push(pack_ge_cmd(cmd::VTYPE, vtype));

    // TriangleStrip (4 verts -> 2 tris = 6 indices)
    push_vaddr(&mut dl, vaddr);
    push_iaddr(&mut dl, iaddr);
    dl.push(pack_ge_cmd(cmd::PRIM, (4 << 16) | 4));

    // TriangleFan (4 verts -> 2 tris = 6 indices)
    push_iaddr(&mut dl, iaddr);
    dl.push(pack_ge_cmd(cmd::PRIM, (5 << 16) | 4));

    // Sprites (2 verts -> 2 tris = 6 indices)
    push_iaddr(&mut dl, iaddr);
    dl.push(pack_ge_cmd(cmd::PRIM, (6 << 16) | 2));

    // Lines (2 verts -> 2 tris = 6 indices)
    push_iaddr(&mut dl, iaddr);
    dl.push(pack_ge_cmd(cmd::PRIM, (1 << 16) | 2));

    // Points (2 verts -> 4 tris = 12 indices)
    push_iaddr(&mut dl, iaddr);
    dl.push(pack_ge_cmd(cmd::PRIM, 2));

    dl.push(pack_ge_cmd(cmd::END, 0));

    mem.write_cmd_list(RAM_BASE, &dl);
    assert_eq!(
        ge.execute_list(&mut mem, RAM_BASE, 0),
        GeListStatus::Finished
    );
    assert_eq!(ge.frame.batches.len(), 5);
    assert_eq!(ge.frame.batches[0].index_count, 6); // strip
    assert_eq!(ge.frame.batches[1].index_count, 6); // fan
    assert_eq!(ge.frame.batches[2].index_count, 6); // sprite
    assert_eq!(ge.frame.batches[3].index_count, 6); // line quad
    assert_eq!(ge.frame.batches[4].index_count, 12); // 2 point quads
    assert_eq!(ge.frame.triangle_count(), 12);
}

// ================================================================================================
// 4. Bezier & B-Spline Surface Tessellation
// ================================================================================================

#[test]
fn bezier_and_clamped_spline_surface_tessellation_parity() {
    let mut mem = FlatGeMemory::new(64 * 1024);

    // 4×4 bilinear control grid in [-1, 1] × [-1, 1] with raised center dome
    let mut ctrl = Vec::new();
    for v in 0..4 {
        let y = -1.0 + (v as f32) * (2.0 / 3.0);
        for u in 0..4 {
            let x = -1.0 + (u as f32) * (2.0 / 3.0);
            let z = if (u == 1 || u == 2) && (v == 1 || v == 2) {
                0.5
            } else {
                0.0
            };
            ctrl.extend_from_slice(&[x, y, z]);
        }
    }
    let vaddr = RAM_BASE + 0x1000;
    mem.write_f32_slice(vaddr, &ctrl);

    // Test Bezier (4×4, PSUB = 4×4 -> 4*4*2 = 32 triangles, 25 vertices)
    let mut ge_bez = PspGe::new();
    let mut dl_bez = Vec::new();
    dl_bez.push(pack_ge_cmd(cmd::PSUB, 4 | (4 << 8)));
    dl_bez.push(pack_ge_cmd(cmd::PPRIM, 0)); // TRIANGLES
    dl_bez.push(pack_ge_cmd(cmd::VTYPE, 3 << 7));
    push_vaddr(&mut dl_bez, vaddr);
    dl_bez.push(pack_ge_cmd(cmd::BEZIER, 4 | (4 << 8)));
    dl_bez.push(pack_ge_cmd(cmd::END, 0));
    mem.write_cmd_list(RAM_BASE, &dl_bez);
    assert_eq!(
        ge_bez.execute_list(&mut mem, RAM_BASE, 0),
        GeListStatus::Finished
    );
    assert_eq!(ge_bez.frame.vertices.len(), 25);
    assert_eq!(ge_bez.frame.triangle_count(), 32);

    // Test 4×4 Cubic B-Spline with clamped edges (uedge=3, vedge=3) — mathematically identical to Bezier!
    let mut ge_spl = PspGe::new();
    let mut dl_spl = Vec::new();
    dl_spl.push(pack_ge_cmd(cmd::PSUB, 4 | (4 << 8)));
    dl_spl.push(pack_ge_cmd(cmd::PPRIM, 0));
    dl_spl.push(pack_ge_cmd(cmd::VTYPE, 3 << 7));
    push_vaddr(&mut dl_spl, vaddr);
    dl_spl.push(pack_ge_cmd(
        cmd::SPLINE,
        4 | (4 << 8) | (3 << 16) | (3 << 18),
    ));
    dl_spl.push(pack_ge_cmd(cmd::END, 0));
    mem.write_cmd_list(RAM_BASE + 0x2000, &dl_spl);
    assert_eq!(
        ge_spl.execute_list(&mut mem, RAM_BASE + 0x2000, 0),
        GeListStatus::Finished
    );
    assert_eq!(ge_spl.frame.vertices.len(), 25);
    assert_eq!(ge_spl.frame.triangle_count(), 32);

    for (vb, vs) in ge_bez
        .frame
        .vertices
        .iter()
        .zip(ge_spl.frame.vertices.iter())
    {
        for k in 0..4 {
            assert!(
                (vb.clip_pos[k] - vs.clip_pos[k]).abs() < 1e-4,
                "4×4 clamped spline must match bezier: bez={:?} vs spl={:?}",
                vb.clip_pos,
                vs.clip_pos
            );
        }
    }

    // Verify partition of unity for open B-spline basis
    let (b, _db) = bspline_cubic_basis(6, 0, 1, 0.37);
    let sum: f32 = b.iter().sum();
    assert!((sum - 1.0).abs() < 1e-5, "B-spline basis sum={sum}");
}

// ================================================================================================
// 5. Texture Unswizzle, Pixel Decoders, CLUT, DXT1/3/5 & xxhash64 Dedup Cache
// ================================================================================================

#[test]
fn texture_16x8_swizzle_unswizzle_round_trip() {
    for &(row_bytes, height) in &[(16usize, 8usize), (32, 16), (64, 32), (32, 12)] {
        let linear: Vec<u8> = (0..(row_bytes * height))
            .map(|i| ((i * 73 + 19) & 0xFF) as u8)
            .collect();
        let swizzled = swizzle_16x8(&linear, row_bytes, height);
        let mut recovered = Vec::new();
        unswizzle_16x8(&swizzled, row_bytes, height, &mut recovered);
        assert_eq!(
            recovered, linear,
            "swizzle roundtrip failed for {row_bytes}x{height}"
        );
    }
}

#[test]
fn texture_direct_and_clut_t4_t8_t16_t32_and_swizzled() {
    // Direct color unpackers
    assert_eq!(unpack_5650(0x001F), [255, 0, 0, 255]); // R=31
    assert_eq!(unpack_5650(0x07E0), [0, 255, 0, 255]); // G=63
    assert_eq!(unpack_5650(0xF800), [0, 0, 255, 255]); // B=31
    assert_eq!(unpack_5551(0x801F), [255, 0, 0, 255]);
    assert_eq!(unpack_5551(0x001F), [255, 0, 0, 0]);
    assert_eq!(unpack_4444(0xA35F), [0xFF, 0x55, 0x33, 0xAA]);
    assert_eq!(unpack_8888(0x8033_2211), [0x11, 0x22, 0x33, 0x80]);

    let mut mem = FlatGeMemory::new(128 * 1024);
    let mut ge = PspGe::new();

    // Build 16-entry RGBA8888 CLUT in RAM
    let clut_addr = RAM_BASE + 0x1000;
    for i in 0..16u32 {
        let color = 0xFF00_0000 | ((i * 17) << 16) | (((15 - i) * 17) << 8) | (i * 16);
        mem.write_u32(clut_addr + i * 4, color);
    }

    // Swizzled 16×8 T8 texture (row_bytes = 16, 1 single 16×8 block)
    let mut lin_t8 = vec![0u8; 16 * 8];
    for y in 0..8 {
        for x in 0..16 {
            lin_t8[y * 16 + x] = ((x + y) & 0x0F) as u8;
        }
    }
    let swiz_t8 = swizzle_16x8(&lin_t8, 16, 8);
    let tex_addr = RAM_BASE + 0x2000;
    mem.write_slice(tex_addr, &swiz_t8);

    // Load CLUT via display list & configure T8 swizzled texture
    let mut dl = vec![
        pack_ge_cmd(cmd::CBP, clut_addr & 0x00FF_FFFF),
        pack_ge_cmd(cmd::CBPH, (clut_addr >> 8) & 0x00FF_0000),
        pack_ge_cmd(cmd::CMODE, 3 | (0x0F << 8)), // PSM8888, shift=0, mask=0x0F, start=0
        pack_ge_cmd(cmd::CLOAD, 2),               // 2 blocks = 64 bytes = 16 RGBA8888 entries
    ];
    push_tbp0(&mut dl, tex_addr, 16);
    dl.push(pack_ge_cmd(cmd::TSIZE0, 4 | (3 << 8))); // 16×8
    dl.push(pack_ge_cmd(cmd::TMODE, 1)); // swizzle enabled
    dl.push(pack_ge_cmd(cmd::TPSM, TexturePixelFormat::T8 as u32));
    dl.push(pack_ge_cmd(cmd::END, 0));

    mem.write_cmd_list(RAM_BASE, &dl);
    assert_eq!(
        ge.execute_list(&mut mem, RAM_BASE, 0),
        GeListStatus::Finished
    );

    let hash = ge.tex_cache.decode_and_cache(&mem, &ge.state);
    let tex = ge.tex_cache.get(hash).expect("decoded T8 texture");
    assert_eq!((tex.width, tex.height), (16, 8));
    // Verify pixel (3, 2) -> index 5
    let off = (2 * 16 + 3) * 4;
    let expected = unpack_8888(0xFF00_0000 | ((5 * 17) << 16) | (((15 - 5) * 17) << 8) | (5 * 16));
    assert_eq!(&tex.rgba[off..off + 4], &expected);

    // Verify T4 decoding with 4-bit nibbles (linear 8×8)
    let t4_addr = RAM_BASE + 0x3000;
    let mut t4_bytes = vec![0u8; 4 * 8];
    t4_bytes[0] = 0x52; // x=0 -> idx 2, x=1 -> idx 5
    mem.write_slice(t4_addr, &t4_bytes);
    ge.state.tex_swizzle = false;
    ge.state.tex_psm = TexturePixelFormat::T4;
    ge.state.tbp[0] = t4_addr;
    ge.state.tbw[0] = 8;
    ge.state.tex_width_exp[0] = 3;
    ge.state.tex_height_exp[0] = 3;
    let h4 = ge.tex_cache.decode_and_cache(&mem, &ge.state);
    let t4 = ge.tex_cache.get(h4).expect("decoded T4 texture");
    let exp2 = unpack_8888(0xFF00_0000 | ((2 * 17) << 16) | (((15 - 2) * 17) << 8) | (2 * 16));
    let exp5 = unpack_8888(0xFF00_0000 | ((5 * 17) << 16) | (((15 - 5) * 17) << 8) | (5 * 16));
    assert_eq!(&t4.rgba[0..4], &exp2);
    assert_eq!(&t4.rgba[4..8], &exp5);
}

#[test]
fn texture_dxt1_dxt3_dxt5_psp_layout_decoding() {
    let mut mem = FlatGeMemory::new(64 * 1024);
    let mut ge = PspGe::new();
    let tex_addr = RAM_BASE + 0x1000;

    // 4×4 DXT1 block in PSP layout: [indices: u32, c0: u16, c1: u16]
    // c0 = 0xF800 (S3TC pure red), c1 = 0x001F (S3TC pure blue), c0 > c1 -> 4-color opaque
    // pixel 0 -> code 0 (red), pixel 1 -> code 1 (blue), pixel 2 -> code 2 (2/3 red + 1/3 blue), pixel 3 -> code 3
    let indices: u32 = (1 << 2) | (2 << 4) | (3 << 6);
    mem.write_u32(tex_addr, indices);
    mem.write_u16(tex_addr + 4, 0xF800);
    mem.write_u16(tex_addr + 6, 0x001F);

    ge.state.tbp[0] = tex_addr;
    ge.state.tbw[0] = 4;
    ge.state.tex_width_exp[0] = 2;
    ge.state.tex_height_exp[0] = 2;
    ge.state.tex_psm = TexturePixelFormat::Dxt1;

    let h1 = ge.tex_cache.decode_and_cache(&mem, &ge.state);
    let t1 = ge.tex_cache.get(h1).expect("dxt1");
    assert_eq!(&t1.rgba[0..4], &[255, 0, 0, 255]);
    assert_eq!(&t1.rgba[4..8], &[0, 0, 255, 255]);
    assert_eq!(&t1.rgba[8..12], &[170, 0, 85, 255]);
    assert_eq!(&t1.rgba[12..16], &[85, 0, 170, 255]);

    // DXT1 3-color + transparent mode (c0 <= c1): code 3 -> [0, 0, 0, 0]
    mem.write_u16(tex_addr + 4, 0x001F);
    mem.write_u16(tex_addr + 6, 0xF800);
    let h1t = ge.tex_cache.decode_and_cache(&mem, &ge.state);
    let t1t = ge.tex_cache.get(h1t).expect("dxt1 transparent");
    assert_eq!(&t1t.rgba[12..16], &[0, 0, 0, 0]);

    // DXT3: PSP layout [color_indices(0..4), c0(4..6), c1(6..8), alpha_rows(8..16)]
    let dxt3_addr = RAM_BASE + 0x2000;
    mem.write_u32(dxt3_addr, 0); // all pixels use c0 = white (0xFFFF)
    mem.write_u16(dxt3_addr + 4, 0xFFFF);
    mem.write_u16(dxt3_addr + 6, 0x0000);
    mem.write_u16(dxt3_addr + 8, 0xF840); // row 0 alphas: px0=0x0, px1=0x4, px2=0x8, px3=0xF
    ge.state.tbp[0] = dxt3_addr;
    ge.state.tex_psm = TexturePixelFormat::Dxt3;
    let h3 = ge.tex_cache.decode_and_cache(&mem, &ge.state);
    let t3 = ge.tex_cache.get(h3).expect("dxt3");
    assert_eq!(t3.rgba[3], 0x00);
    assert_eq!(t3.rgba[7], 0x44);
    assert_eq!(t3.rgba[11], 0x88);
    assert_eq!(t3.rgba[15], 0xFF);

    // DXT5: PSP layout [color_indices(0..4), c0(4..6), c1(6..8), alpha_idx(8..14), a0(14), a1(15)]
    let dxt5_addr = RAM_BASE + 0x3000;
    mem.write_u32(dxt5_addr, 0);
    mem.write_u16(dxt5_addr + 4, 0xFFFF);
    mem.write_u16(dxt5_addr + 6, 0x0000);
    // alpha codes: px0=0 (a0=210), px1=1 (a1=70), px2=2 ((6*210+70+3)/7 = 190)
    let a_bits: u64 = (1 << 3) | (2 << 6);
    for b in 0..6 {
        mem.write_u8(dxt5_addr + 8 + b, ((a_bits >> (b * 8)) & 0xFF) as u8);
    }
    mem.write_u8(dxt5_addr + 14, 210);
    mem.write_u8(dxt5_addr + 15, 70);
    ge.state.tbp[0] = dxt5_addr;
    ge.state.tex_psm = TexturePixelFormat::Dxt5;
    let h5 = ge.tex_cache.decode_and_cache(&mem, &ge.state);
    let t5 = ge.tex_cache.get(h5).expect("dxt5");
    assert_eq!(t5.rgba[3], 210);
    assert_eq!(t5.rgba[7], 70);
    assert_eq!(t5.rgba[11], 190);
}

// ================================================================================================
// 6. Locked SHADER_PSP_GU (ShaderPipelineId::PspGu = 2) WGP1 Wire Contract Verification
// ================================================================================================

#[test]
fn locked_shader_psp_gu_wire_layout_vertex_and_uniform_slot0() {
    // Verify attr[0] bit packing for every single bit 0..=18
    let attr0 = pack_psp_gu_attr0(
        true, // bit 0: TEXTURED
        4,    // bits 1..=3: TEX_FUNC = ADD (4)
        true, // bit 4: TEX_ALPHA
        true, // bit 5: TEX_COLOR_DOUBLE
        true, // bit 6: FOG_ENABLE
        true, // bit 7: ALPHA_TEST_ENABLE
        6,    // bits 8..=10: ALPHA_FUNC = GREATER (6)
        true, // bit 11: COLOR_TEST_ENABLE
        3,    // bits 12..=13: COLOR_FUNC = NOTEQUAL (3)
        true, // bit 14: THROUGH_MODE
        true, // bit 15: SEPARATE_SPECULAR
        true, // bit 16: CLAMP_U
        true, // bit 17: CLAMP_V
        true, // bit 18: NEAREST_FILTER
    );
    assert!(attr0 <= (1u32 << 22) as f32);
    let expected_bits: u32 = (1 << 0)
        | (4 << 1)
        | (1 << 4)
        | (1 << 5)
        | (1 << 6)
        | (1 << 7)
        | (6 << 8)
        | (1 << 11)
        | (3 << 12)
        | (1 << 14)
        | (1 << 15)
        | (1 << 16)
        | (1 << 17)
        | (1 << 18);
    assert_eq!(unpack_psp_gu_attr0(attr0), expected_bits);

    // Verify 64-byte vertex layout byte-for-byte
    let v = PspGuVertex {
        clip_pos: [0.25, -0.5, 0.125, 2.0],
        color: [0.1, 0.2, 0.3, 0.9],
        specular: [0.4, 0.5, 0.6, 12.5],
        uv: [0.75, 0.25],
        attr: [attr0, 0.0],
    };
    let mut vbytes = Vec::new();
    v.write_le_bytes(&mut vbytes);
    assert_eq!(vbytes.len(), SHADER_PSP_GU_VERTEX_STRIDE as usize);
    assert_eq!(vbytes.len(), 64);
    assert_eq!(PspGuVertex::from_le_bytes(&vbytes), Some(v));

    // Verify 128-byte Uniform Slot 0 layout byte-for-byte
    let mut st = GeState::new();
    st.texture_enable = true;
    st.lighting_enable = true;
    st.fog_enable = true;
    st.alpha_test_enable = true;
    st.alpha_blend_enable = true;
    st.depth_test_enable = true;
    st.color_test_enable = true;
    st.stencil_test_enable = true;
    st.clear_mode = true;
    st.alpha_test_ref = 0x42;
    st.alpha_test_mask = 0xF0;
    st.alpha_test_func = wasmulator_psp_ge::CompareFunc::Greater;
    st.color_test_ref = 0x0011_2233;
    st.color_test_mask = 0x00FF_00FF;
    st.tex_env_color = [0.25, 0.5, 0.75];
    st.fog_color = [0.1, 0.2, 0.3];
    st.fog_end = 100.0;
    st.fog_dist = 0.02;
    st.ambient_light = [0.4, 0.5, 0.6, 0.8];
    st.last_clear_color = [0.05, 0.15, 0.25, 1.0];
    st.blend_fix_a = [0.3, 0.4, 0.5];
    st.blend_fix_b = [0.6, 0.7, 0.8];
    st.blend_src_factor = 10;
    st.blend_dst_factor = 3;
    st.blend_op = wasmulator_psp_ge::BlendOp::Subtract;
    st.stencil_test_ref = 0x77;
    st.stencil_test_mask = 0xFE;
    st.stencil_test_func = wasmulator_psp_ge::CompareFunc::Equal;

    let raw = encode_uniform_slot0(&st, 3);
    assert_eq!(raw.len(), SHADER_PSP_GU_UNIFORM_SLOT0_BYTES);
    assert_eq!(raw.len(), 128);

    // Check raw LE offsets directly
    let read_u32 = |o: usize| u32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]]);
    let read_f32 = |o: usize| f32::from_bits(read_u32(o));

    assert_eq!(
        read_u32(0),
        gu_flags::TEX
            | gu_flags::LIGHT
            | gu_flags::FOG
            | gu_flags::ALPHA_TEST
            | gu_flags::ALPHA_BLEND
            | gu_flags::DEPTH_TEST
            | gu_flags::COLOR_TEST
            | gu_flags::STENCIL_TEST
            | gu_flags::CLEAR_MODE
    );
    assert_eq!(read_u32(4), 0x42 | (0xF0 << 8) | (6 << 16) | (3 << 24));
    assert_eq!(read_u32(8), 0x0011_2233);
    assert_eq!(read_u32(12), 0x00FF_00FF);
    assert_eq!(read_f32(16), 0.25);
    assert_eq!(read_f32(32), 0.1);
    assert_eq!(read_f32(48), 100.0);
    assert_eq!(read_f32(52), 0.02);
    assert_eq!(read_f32(56), 1.0);
    assert_eq!(read_f32(60), 0.0);
    assert_eq!(read_f32(64), 0.4);
    assert_eq!(read_f32(80), 0.05);
    assert_eq!(read_f32(108), (10u32 | (3 << 4) | (1 << 8)) as f32);
    assert_eq!(read_f32(124), (0x77u32 | (0xFE << 8) | (2 << 16)) as f32);

    let decoded = DecodedUniformSlot0::from_le_bytes(&raw).expect("decode slot 0");
    assert_eq!(decoded.internal_scale, 3);
    assert_eq!(decoded.alpha_ref, 0x42);
    assert_eq!(decoded.alpha_mask, 0xF0);
}

#[test]
fn wgp1_texture_upload_deduplication_and_determinism() {
    let mut mem = FlatGeMemory::new(128 * 1024);
    let mut ge = PspGe::new();
    ge.set_internal_scale(2);

    // 4×4 RGBA8888 texture in RAM
    let tex_addr = RAM_BASE + 0x1000;
    let mut tex_rgba = vec![0u8; 4 * 4 * 4];
    for px in tex_rgba.chunks_exact_mut(4) {
        px.copy_from_slice(&[0x20, 0x80, 0xE0, 0xFF]);
    }
    mem.write_slice(tex_addr, &tex_rgba);

    // Through-mode textured quad (2 vertices sprite)
    // VTYPE = THROUGH | TEXTURE_32BITF | VERTEX_32BITF (uv: 2xf32, pos: 3xf32 = 20B)
    let vaddr = RAM_BASE + 0x2000;
    mem.write_f32_slice(
        vaddr,
        &[
            0.0, 0.0, 0.0, 0.0, 0.0, // v0
            4.0, 4.0, 100.0, 100.0, 0.0, // v1
        ],
    );

    let mut dl = Vec::new();
    push_full_viewport_scissor(&mut dl, PSP_SCREEN_WIDTH, PSP_SCREEN_HEIGHT);
    dl.push(pack_ge_cmd(cmd::TME, 1));
    push_tbp0(&mut dl, tex_addr, 4);
    dl.push(pack_ge_cmd(cmd::TSIZE0, 2 | (2 << 8))); // 4×4
    dl.push(pack_ge_cmd(cmd::TPSM, TexturePixelFormat::Psm8888 as u32));
    dl.push(pack_ge_cmd(cmd::TWRAP, 1 | (1 << 8))); // clamp U & V
    dl.push(pack_ge_cmd(cmd::TFLT, 0)); // nearest
    dl.push(pack_ge_cmd(cmd::VTYPE, (1 << 23) | 3 | (3 << 7)));
    push_vaddr(&mut dl, vaddr);
    dl.push(pack_ge_cmd(cmd::PRIM, (6 << 16) | 2));
    dl.push(pack_ge_cmd(cmd::END, 0));
    mem.write_cmd_list(RAM_BASE, &dl);

    // Frame 1: emits UploadTexture once
    let mut buf1 = GpuCommandBuffer::with_capacity(2048);
    ge.begin_frame();
    assert_eq!(
        ge.execute_list(&mut mem, RAM_BASE, 0),
        GeListStatus::Finished
    );
    ge.emit_gpu_commands(&mut buf1);

    let bytes1 = buf1.as_bytes();
    assert_eq!(&bytes1[0..4], &GPU_COMMAND_STREAM_MAGIC);
    assert_eq!(
        u16::from_le_bytes([bytes1[4], bytes1[5]]),
        GPU_COMMAND_STREAM_VERSION
    );
    assert_eq!(bytes1.len() % 4, 0);

    let uploads1: Vec<_> = buf1
        .iter()
        .filter(|c| c.opcode == GpuCommandOpcode::UploadTexture)
        .collect();
    assert_eq!(uploads1.len(), 1);
    let up = uploads1[0];
    let expected_flags =
        tex_upload_flags::CLAMP_U | tex_upload_flags::CLAMP_V | tex_upload_flags::NEAREST;
    let expected_seed = (4u64 << 32) | (4u64 << 16) | (expected_flags as u64);
    let expected_hash = xxhash64(&tex_rgba, expected_seed);
    assert_eq!(
        u64::from_le_bytes(up.payload[0..8].try_into().unwrap()),
        expected_hash
    );
    assert_eq!(
        u16::from_le_bytes([up.payload[12], up.payload[13]]),
        TEX_FORMAT_RGBA8888
    );
    assert_eq!(
        u16::from_le_bytes([up.payload[14], up.payload[15]]),
        expected_flags
    );

    // Verify BindPipeline carries ShaderPipelineId::PspGu (2)
    let bind_pl = buf1
        .iter()
        .find(|c| c.opcode == GpuCommandOpcode::BindPipeline)
        .expect("BindPipeline");
    assert_eq!(
        u16::from_le_bytes([bind_pl.payload[0], bind_pl.payload[1]]),
        ShaderPipelineId::PspGu as u16
    );
    assert_eq!(ShaderPipelineId::PspGu as u16, 2);

    // Frame 2 (same texture): deduplicated -> ZERO UploadTexture, still binds texture!
    let mut buf2 = GpuCommandBuffer::with_capacity(2048);
    ge.begin_frame();
    assert_eq!(
        ge.execute_list(&mut mem, RAM_BASE, 0),
        GeListStatus::Finished
    );
    ge.emit_gpu_commands(&mut buf2);
    assert_eq!(
        buf2.iter()
            .filter(|c| c.opcode == GpuCommandOpcode::UploadTexture)
            .count(),
        0
    );
    assert_eq!(
        buf2.iter()
            .filter(|c| c.opcode == GpuCommandOpcode::BindTexture)
            .count(),
        1
    );

    // Clear texture cache -> Frame 3 re-emits byte-for-byte identical stream to Frame 1!
    ge.clear_texture_cache();
    let mut buf3 = GpuCommandBuffer::with_capacity(2048);
    ge.begin_frame();
    assert_eq!(
        ge.execute_list(&mut mem, RAM_BASE, 0),
        GeListStatus::Finished
    );
    ge.emit_gpu_commands(&mut buf3);
    assert_eq!(
        buf1.as_bytes(),
        buf3.as_bytes(),
        "WGP1 output must be bit-exact deterministic"
    );
}

// ================================================================================================
// 7. Virtual EDRAM RTT Tracking (Slots 1..=8, BindVirtualRtt, CaptureVirtualRtt + 0x0100)
// ================================================================================================

#[test]
fn virtual_edram_rtt_render_bind_capture_and_async_readback() {
    let mut mem = FlatGeMemory::new(128 * 1024);
    let mut ge = PspGe::new();
    let primary_fbp = PSP_EDRAM_BASE;
    let rtt_fbp = PSP_EDRAM_BASE + 0x0010_0000;
    ge.set_primary_fbp(primary_fbp);

    // Through-mode color8888 + f32 pos sprite to fill RTT (128×128) with solid green (0, 220, 40, 255)
    let rtt_vaddr = RAM_BASE + 0x1000;
    // color: u32 (0..4), pos: 3×f32 (4..16) = 16 bytes
    mem.write_u32(rtt_vaddr, 0xFF28_DC00);
    mem.write_f32_slice(rtt_vaddr + 4, &[0.0, 0.0, 0.0]);
    mem.write_u32(rtt_vaddr + 16, 0xFF28_DC00);
    mem.write_f32_slice(rtt_vaddr + 20, &[128.0, 128.0, 0.0]);

    // Through-mode textured sprite on primary display sampling RTT over (50..150, 50..150)
    // uv: 2×f32 (0..8), color: u32 (8..12), pos: 3×f32 (12..24) = 24 bytes
    let disp_vaddr = RAM_BASE + 0x2000;
    mem.write_f32_slice(disp_vaddr, &[0.0, 0.0]);
    mem.write_u32(disp_vaddr + 8, 0xFFFF_FFFF);
    mem.write_f32_slice(disp_vaddr + 12, &[50.0, 50.0, 0.0]);
    mem.write_f32_slice(disp_vaddr + 24, &[128.0, 128.0]);
    mem.write_u32(disp_vaddr + 32, 0xFFFF_FFFF);
    mem.write_f32_slice(disp_vaddr + 36, &[150.0, 150.0, 0.0]);

    let mut dl = Vec::new();
    // Pass 1: Render green quad into Virtual EDRAM RTT at rtt_fbp (128×128)
    push_fbp(&mut dl, rtt_fbp, 128);
    push_full_viewport_scissor(&mut dl, 128, 128);
    dl.push(pack_ge_cmd(cmd::TME, 0));
    dl.push(pack_ge_cmd(cmd::VTYPE, (1 << 23) | (7 << 2) | (3 << 7)));
    push_vaddr(&mut dl, rtt_vaddr);
    dl.push(pack_ge_cmd(cmd::PRIM, (6 << 16) | 2));

    // Pass 2: Switch back to primary display (480×272), bind TBP0 = rtt_fbp, draw textured sprite
    push_fbp(&mut dl, primary_fbp, 512);
    push_full_viewport_scissor(&mut dl, PSP_SCREEN_WIDTH, PSP_SCREEN_HEIGHT);
    dl.push(pack_ge_cmd(cmd::TME, 1));
    dl.push(pack_ge_cmd(cmd::TFUNC, 3 | (1 << 8))); // REPLACE + TEX_ALPHA
    push_tbp0(&mut dl, rtt_fbp, 128);
    dl.push(pack_ge_cmd(cmd::TSIZE0, 7 | (7 << 8))); // 128×128
    dl.push(pack_ge_cmd(cmd::TFLT, 0)); // nearest
    dl.push(pack_ge_cmd(cmd::VTYPE, (1 << 23) | 3 | (7 << 2) | (3 << 7)));
    push_vaddr(&mut dl, disp_vaddr);
    dl.push(pack_ge_cmd(cmd::PRIM, (6 << 16) | 2));
    dl.push(pack_ge_cmd(cmd::END, 0));

    mem.write_cmd_list(RAM_BASE, &dl);
    assert_eq!(
        ge.execute_list(&mut mem, RAM_BASE, 0),
        GeListStatus::Finished
    );

    // Request guest CPU readback on the RTT address before emitting WGP1
    assert_eq!(ge.request_edram_cpu_readback(rtt_fbp + 64), Some(1));

    let mut cmd_buf = GpuCommandBuffer::with_capacity(4096);
    ge.emit_gpu_commands(&mut cmd_buf);

    let mut saw_pass_rtt = false;
    let mut saw_pass_primary = false;
    let mut saw_capture_readback = false;
    let mut saw_bind_rtt = false;
    for c in cmd_buf.iter() {
        match c.opcode {
            GpuCommandOpcode::BeginPass => {
                let rt = u32::from_le_bytes(c.payload[0..4].try_into().unwrap());
                if rt == 1 {
                    saw_pass_rtt = true;
                } else if rt == 0 {
                    saw_pass_primary = true;
                }
            }
            GpuCommandOpcode::CaptureVirtualRtt => {
                let rtt_id = u32::from_le_bytes(c.payload[0..4].try_into().unwrap());
                let flags = u16::from_le_bytes([c.payload[6], c.payload[7]]);
                let w = u16::from_le_bytes([c.payload[8], c.payload[9]]);
                let h = u16::from_le_bytes([c.payload[10], c.payload[11]]);
                assert_eq!(rtt_id, 1);
                assert_ne!(flags & CAPTURE_RTT_FLAG_ASYNC_CPU_READBACK, 0);
                assert_eq!((w, h), (128, 128));
                saw_capture_readback = true;
            }
            GpuCommandOpcode::BindVirtualRtt => {
                let rtt_id = u32::from_le_bytes(c.payload[4..8].try_into().unwrap());
                assert_eq!(rtt_id, 1);
                saw_bind_rtt = true;
            }
            _ => {}
        }
    }
    assert!(saw_pass_rtt && saw_pass_primary && saw_capture_readback && saw_bind_rtt);

    // Verify SW3D renders the exact RTT green color into primary display at (100, 100),
    // and that `render_wgp1` matches `render_frame` bit-for-bit!
    ge.sw_raster.clear_primary([0, 0, 0, 255], 1.0, 0);
    ge.render_software_3d();
    assert_eq!(ge.sw_raster.pixel(100, 100), [0, 220, 40, 255]);
    assert_eq!(ge.sw_raster.pixel(10, 10), [0, 0, 0, 255]);

    let mut wgp1_sw = SwRasterizer::new();
    wgp1_sw.clear_primary([0, 0, 0, 255], 1.0, 0);
    wgp1_sw.render_wgp1(&cmd_buf);
    assert_eq!(
        wgp1_sw.color_rgba8888(),
        ge.sw_raster.color_rgba8888(),
        "SW3D direct render_frame and WGP1 wire replay must be bit-identical"
    );

    // Verify all 8 Virtual RTT slots + deterministic LRU wraparound on 9th target
    ge.rtt_tracker.reset(PSP_EDRAM_BASE);
    for i in 1..=8u32 {
        let id = ge.rtt_tracker.resolve_render_target(
            PSP_EDRAM_BASE + i * 0x10000,
            128,
            128,
            128,
            wasmulator_psp_ge::FrameBufferPixelFormat::Psm8888,
        );
        assert_eq!(id, i);
    }
    let recycled = ge.rtt_tracker.resolve_render_target(
        PSP_EDRAM_BASE + 9 * 0x10000,
        128,
        128,
        128,
        wasmulator_psp_ge::FrameBufferPixelFormat::Psm8888,
    );
    assert_eq!(
        recycled, 1,
        "9th RTT target should deterministically evict LRU slot 1"
    );
}

// ================================================================================================
// 8. SW3D Reference Rasterizer: Z-Buffer, Fog, TFX, Alpha/Color/Stencil Tests, Blend, Scissor
// ================================================================================================

#[test]
fn sw_raster_clear_depth_fog_scissor_alpha_color_test_and_wgp1_parity() {
    let mut mem = FlatGeMemory::new(128 * 1024);
    let mut ge = PspGe::new();

    // Clear sprite (full 480×272 to dark navy [10, 20, 40, 255], depth=65535)
    let clear_vaddr = RAM_BASE + 0x1000;
    mem.write_u32(clear_vaddr, 0xFF28_140A);
    mem.write_f32_slice(clear_vaddr + 4, &[0.0, 0.0, 65535.0]);
    mem.write_u32(clear_vaddr + 16, 0xFF28_140A);
    mem.write_f32_slice(clear_vaddr + 20, &[480.0, 272.0, 65535.0]);

    // Near red triangle (z = -0.5 -> z01 = 0.25) and Far green triangle (z = +0.5 -> z01 = 0.75)
    // Both centered around screen center (240, 136); with ZTE+LEQUAL, red must stay in front even
    // though green is drawn AFTER red!
    let vtx_red = RAM_BASE + 0x2000;
    let write_c_pos = |m: &mut FlatGeMemory, base: u32, col: u32, pts: &[[f32; 3]; 3]| {
        for (i, p) in pts.iter().enumerate() {
            let off = base + (i * 16) as u32;
            m.write_u32(off, col);
            m.write_f32_slice(off + 4, p);
        }
    };
    write_c_pos(
        &mut mem,
        vtx_red,
        0xFF00_00FF, // pure red
        &[[-0.4, -0.4, -0.5], [0.4, -0.4, -0.5], [0.0, 0.4, -0.5]],
    );
    let vtx_green = RAM_BASE + 0x2100;
    write_c_pos(
        &mut mem,
        vtx_green,
        0xFF00_FF00, // pure green (drawn second, farther away)
        &[[-0.6, -0.6, 0.5], [0.6, -0.6, 0.5], [0.0, 0.6, 0.5]],
    );
    // Transparent alpha-tested triangle (alpha = 0x20, fails GREATER 0x80)
    let vtx_discard = RAM_BASE + 0x2200;
    write_c_pos(
        &mut mem,
        vtx_discard,
        0x20FF_FFFF,
        &[[-0.2, -0.2, -0.9], [0.2, -0.2, -0.9], [0.0, 0.2, -0.9]],
    );

    let mut dl = Vec::new();
    push_fbp(&mut dl, PSP_EDRAM_BASE, 512);
    push_full_viewport_scissor(&mut dl, PSP_SCREEN_WIDTH, PSP_SCREEN_HEIGHT);

    // 1. Hardware CLEAR mode (color + alpha + depth)
    dl.push(pack_ge_cmd(cmd::CLEAR, 1 | (1 << 8) | (1 << 9) | (1 << 10)));
    dl.push(pack_ge_cmd(cmd::VTYPE, (1 << 23) | (7 << 2) | (3 << 7)));
    push_vaddr(&mut dl, clear_vaddr);
    dl.push(pack_ge_cmd(cmd::PRIM, (6 << 16) | 2));
    dl.push(pack_ge_cmd(cmd::CLEAR, 0));

    // 2. Enable Z-test (LEQUAL) and draw near red then far green
    dl.push(pack_ge_cmd(cmd::ZTE, 1));
    dl.push(pack_ge_cmd(cmd::ZTEST, 5)); // LEQUAL
    dl.push(pack_ge_cmd(cmd::VTYPE, (7 << 2) | (3 << 7))); // 3D color8888 + f32 pos
    push_vaddr(&mut dl, vtx_red);
    dl.push(pack_ge_cmd(cmd::PRIM, (3 << 16) | 3));
    push_vaddr(&mut dl, vtx_green);
    dl.push(pack_ge_cmd(cmd::PRIM, (3 << 16) | 3));

    // 3. Draw closer white triangle with alpha=0x20 rejected by alpha test (GREATER 0x80)
    dl.push(pack_ge_cmd(cmd::ATE, 1));
    dl.push(pack_ge_cmd(cmd::ATEST, 6 | (0x80 << 8) | (0xFF << 16)));
    push_vaddr(&mut dl, vtx_discard);
    dl.push(pack_ge_cmd(cmd::PRIM, (3 << 16) | 3));
    dl.push(pack_ge_cmd(cmd::END, 0));

    mem.write_cmd_list(RAM_BASE, &dl);
    assert_eq!(
        ge.execute_list(&mut mem, RAM_BASE, 0),
        GeListStatus::Finished
    );

    let mut cmd_buf = GpuCommandBuffer::with_capacity(4096);
    ge.emit_gpu_commands(&mut cmd_buf);
    ge.render_software_3d();

    // Background corner = clear navy
    assert_eq!(ge.sw_raster.pixel(5, 5), [10, 20, 40, 255]);
    // Screen center (240, 136) = near RED (not overwritten by far green or discarded white!)
    assert_eq!(ge.sw_raster.pixel(240, 136), [255, 0, 0, 255]);
    // Slightly outside red triangle but inside larger green triangle -> GREEN!
    assert_eq!(ge.sw_raster.pixel(240, 200), [0, 255, 0, 255]);

    // Verify wire-level WGP1 replay produces bit-exact identical 480×272 framebuffer!
    let mut replay = SwRasterizer::new();
    replay.render_wgp1(&cmd_buf);
    assert_eq!(replay.color_rgba8888(), ge.sw_raster.color_rgba8888());
}

#[test]
fn sw_raster_tfx_modes_fog_color_test_and_alpha_blend() {
    let mut mem = FlatGeMemory::new(128 * 1024);
    let mut ge = PspGe::new();

    // 2×2 solid cyan texture [0, 200, 100, 128]
    let tex_addr = RAM_BASE + 0x1000;
    for i in 0..4u32 {
        mem.write_u32(tex_addr + i * 4, 0x8064_C800);
    }

    // Full-quad 3D triangle covering center at view z = -30.0 (fog_z = 30.0)
    // uv: 2×f32 (0..8), color: u32 (8..12), pos: 3×f32 (12..24)
    let vaddr = RAM_BASE + 0x2000;
    let pts = [[-1.0f32, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0]];
    for (i, p) in pts.iter().enumerate() {
        let o = vaddr + (i * 24) as u32;
        mem.write_f32_slice(o, &[0.5, 0.5]);
        mem.write_u32(o + 8, 0xFFFF_FFFF); // white vertex color
        mem.write_f32_slice(o + 12, p);
    }

    // View matrix translates by z = -30.0 -> fog_z = -view_z = 30.0
    // With FFAR=50.0, FDIST=1/(50-10)=0.025 -> clarity = (50-30)*0.025 = 0.5 (50% fog blend!)
    let view_z30 = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -30.0];
    // Orthographic projection mapping z=-30 to ndc_z=0 (m[10]=0, m[14]=0)
    let ortho = [
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ];

    let mut dl = Vec::new();
    push_fbp(&mut dl, PSP_EDRAM_BASE, 512);
    push_full_viewport_scissor(&mut dl, PSP_SCREEN_WIDTH, PSP_SCREEN_HEIGHT);
    push_mat4x3(&mut dl, cmd::VMS, cmd::VIEW, &view_z30);
    push_mat4x4(&mut dl, &ortho);
    dl.push(pack_ge_cmd(cmd::TME, 1));
    push_tbp0(&mut dl, tex_addr, 2);
    dl.push(pack_ge_cmd(cmd::TSIZE0, 1 | (1 << 8))); // 2×2
    dl.push(pack_ge_cmd(cmd::TPSM, TexturePixelFormat::Psm8888 as u32));
    dl.push(pack_ge_cmd(cmd::TFUNC, 1 << 8)); // MODULATE (0) + TEX_ALPHA
    dl.push(pack_ge_cmd(cmd::FGE, 1));
    dl.push(pack_ge_cmd(cmd::FFAR, encode_ge_float24(50.0)));
    dl.push(pack_ge_cmd(cmd::FDIST, encode_ge_float24(0.025)));
    dl.push(pack_ge_cmd(cmd::FCOL, 0x00C8_64C8)); // fog RGB = (200, 100, 200)
    dl.push(pack_ge_cmd(cmd::VTYPE, 3 | (7 << 2) | (3 << 7)));
    push_vaddr(&mut dl, vaddr);
    dl.push(pack_ge_cmd(cmd::PRIM, (3 << 16) | 3));
    dl.push(pack_ge_cmd(cmd::END, 0));

    mem.write_cmd_list(RAM_BASE, &dl);
    assert_eq!(
        ge.execute_list(&mut mem, RAM_BASE, 0),
        GeListStatus::Finished
    );

    let mut cmd_buf = GpuCommandBuffer::with_capacity(4096);
    ge.emit_gpu_commands(&mut cmd_buf);
    ge.render_software_3d();

    // Expected 50% mix between tex (0, 200, 100) and fog (200, 100, 200) -> (100, 150, 150, 128)
    let px = ge.sw_raster.pixel(240, 136);
    assert!((px[0] as i32 - 100).abs() <= 1, "fog R={}", px[0]);
    assert!((px[1] as i32 - 150).abs() <= 1, "fog G={}", px[1]);
    assert!((px[2] as i32 - 150).abs() <= 1, "fog B={}", px[2]);
    assert!((px[3] as i32 - 128).abs() <= 1, "alpha={}", px[3]);

    // Verify WGP1 replay matches bit-for-bit
    let mut replay = SwRasterizer::new();
    replay.render_wgp1(&cmd_buf);
    assert_eq!(replay.color_rgba8888(), ge.sw_raster.color_rgba8888());

    // Verify Color Test rejects matching color when CTEST = NOTEQUAL
    ge.begin_frame();
    ge.sw_raster.clear_primary([0, 0, 0, 255], 1.0, 0);
    let mut dl2 = vec![
        pack_ge_cmd(cmd::CTE, 1),
        pack_ge_cmd(cmd::CTEST, 3), // NOTEQUAL
        pack_ge_cmd(
            cmd::CREF,
            (px[0] as u32) | ((px[1] as u32) << 8) | ((px[2] as u32) << 16),
        ),
        pack_ge_cmd(cmd::CMSK, 0x00FF_FFFF),
    ];
    push_vaddr(&mut dl2, vaddr);
    dl2.push(pack_ge_cmd(cmd::PRIM, (3 << 16) | 3));
    dl2.push(pack_ge_cmd(cmd::END, 0));
    mem.write_cmd_list(RAM_BASE + 0x4000, &dl2);
    assert_eq!(
        ge.execute_list(&mut mem, RAM_BASE + 0x4000, 0),
        GeListStatus::Finished
    );
    ge.render_software_3d();
    assert_eq!(
        ge.sw_raster.pixel(240, 136),
        [0, 0, 0, 255],
        "Color test NOTEQUAL must discard matching pixel"
    );
}

// ================================================================================================
// 9. Guest-Only Serde Snapshot Round-Trip (Skips Transient Texture Caches & Scratch)
// ================================================================================================

#[test]
fn guest_only_serde_snapshot_round_trip_postcard_and_json() {
    let mut mem = FlatGeMemory::new(64 * 1024);
    let mut ge = PspGe::new();
    ge.set_internal_scale(3);

    // Populate guest state (matrices, lights, CLUT, RTT slot, display-list state)
    ge.state.apply_register_cmd(cmd::FCOL, 0x00AA_5511, 0);
    ge.state
        .apply_register_cmd(cmd::FFAR, encode_ge_float24(80.0), 0);
    ge.state.bone_mtx[7][11] = 42.5;
    ge.state.lights[3].enabled = true;
    ge.state.lights[3].spot_exp = 16.0;
    ge.state.clut_ram[0] = 0xDE;
    ge.state.clut_ram[1023] = 0xAD;
    ge.rtt_tracker.resolve_render_target(
        PSP_EDRAM_BASE + 0x40000,
        256,
        256,
        256,
        wasmulator_psp_ge::FrameBufferPixelFormat::Psm5650,
    );

    // Populate transient TextureCache to prove it is skipped in snapshots
    ge.state.tbp[0] = RAM_BASE;
    ge.state.tbw[0] = 4;
    ge.state.tex_width_exp[0] = 2;
    ge.state.tex_height_exp[0] = 2;
    ge.state.tex_psm = TexturePixelFormat::Psm8888;
    mem.write_u32(RAM_BASE, 0xFF11_2233);
    let _ = ge.tex_cache.decode_and_cache(&mem, &ge.state);
    assert_eq!(ge.tex_cache.decoded_len(), 1);

    // Postcard binary round-trip
    let bin = postcard::to_allocvec(&ge).expect("postcard serialize");
    let mut restored: PspGe = postcard::from_bytes(&bin).expect("postcard deserialize");
    restored.post_load_restore();

    assert_eq!(restored.state, ge.state);
    assert_eq!(restored.dl, ge.dl);
    assert_eq!(restored.rtt_tracker, ge.rtt_tracker);
    assert_eq!(restored.internal_scale, 3);
    assert_eq!(
        restored.tex_cache.decoded_len(),
        0,
        "transient TextureCache must not be serialized"
    );

    // JSON round-trip
    let json = serde_json::to_string(&ge).expect("json serialize");
    let restored_json: PspGe = serde_json::from_str(&json).expect("json deserialize");
    assert_eq!(restored_json.state.clut_ram[0], 0xDE);
    assert_eq!(restored_json.state.clut_ram[1023], 0xAD);
    assert_eq!(restored_json.state.bone_mtx[7][11], 42.5);
    assert_eq!(restored_json.tex_cache.decoded_len(), 0);
}

#[test]
fn wgp1_all_draw_calls_use_triangle_list_and_64b_stride() {
    let mut mem = FlatGeMemory::new(64 * 1024);
    let mut ge = PspGe::new();
    let vaddr = RAM_BASE + 0x1000;
    mem.write_f32_slice(vaddr, &[-0.5, -0.5, 0.0, 0.5, -0.5, 0.0, 0.0, 0.5, 0.0]);

    let mut dl = Vec::new();
    dl.push(pack_ge_cmd(cmd::VTYPE, 3 << 7));
    push_vaddr(&mut dl, vaddr);
    dl.push(pack_ge_cmd(cmd::PRIM, (3 << 16) | 3));
    dl.push(pack_ge_cmd(cmd::END, 0));
    mem.write_cmd_list(RAM_BASE, &dl);
    assert_eq!(
        ge.execute_list(&mut mem, RAM_BASE, 0),
        GeListStatus::Finished
    );

    let mut out = GpuCommandBuffer::with_capacity(1024);
    ge.emit_gpu_commands(&mut out);

    let up_v = out
        .iter()
        .find(|c| c.opcode == GpuCommandOpcode::UploadVertices)
        .expect("UploadVertices");
    assert_eq!(
        u16::from_le_bytes([up_v.payload[0], up_v.payload[1]]),
        SHADER_PSP_GU_VERTEX_STRIDE
    );
    assert_eq!(
        u32::from_le_bytes(up_v.payload[4..8].try_into().unwrap()),
        3
    );

    let draw = out
        .iter()
        .find(|c| c.opcode == GpuCommandOpcode::DrawIndexed)
        .expect("DrawIndexed");
    assert_eq!(
        u32::from_le_bytes(draw.payload[0..4].try_into().unwrap()),
        TOPOLOGY_TRIANGLE_LIST
    );
    assert_eq!(
        u32::from_le_bytes(draw.payload[4..8].try_into().unwrap()),
        3
    );
}

// ================================================================================================
// 10. Extended Coverage: Culling, Reversed-Z, Stencil/Blend/LogicOp/Masks, Point/Spot Lights,
//     T16/T32 CLUT shift/mask/start, TMAP Matrix/EnvMap, ORIGIN/OFFSETADDR & SIGNAL CALL/RET
// ================================================================================================

#[test]
fn backface_culling_cw_and_ccw_modes() {
    let mut mem = FlatGeMemory::new(64 * 1024);
    let vaddr = RAM_BASE + 0x1000;
    // Counter-clockwise triangle in NDC (+Y up): (-0.5,-0.5) -> (0.5,-0.5) -> (0.0,0.5)
    mem.write_f32_slice(vaddr, &[-0.5, -0.5, 0.0, 0.5, -0.5, 0.0, 0.0, 0.5, 0.0]);

    // FFACE = 0 (GU_CW): culls CW, keeps CCW -> 1 triangle kept
    let mut ge_keep = PspGe::new();
    let mut dl = vec![
        pack_ge_cmd(cmd::BCE, 1),
        pack_ge_cmd(cmd::FFACE, 0),
        pack_ge_cmd(cmd::VTYPE, 3 << 7),
    ];
    push_vaddr(&mut dl, vaddr);
    dl.push(pack_ge_cmd(cmd::PRIM, (3 << 16) | 3));
    dl.push(pack_ge_cmd(cmd::END, 0));
    mem.write_cmd_list(RAM_BASE, &dl);
    assert_eq!(
        ge_keep.execute_list(&mut mem, RAM_BASE, 0),
        GeListStatus::Finished
    );
    assert_eq!(ge_keep.frame.triangle_count(), 1);

    // FFACE = 1 (GU_CCW): culls CCW -> 0 triangles kept
    let mut ge_cull = PspGe::new();
    let mut dl2 = vec![
        pack_ge_cmd(cmd::BCE, 1),
        pack_ge_cmd(cmd::FFACE, 1),
        pack_ge_cmd(cmd::VTYPE, 3 << 7),
    ];
    push_vaddr(&mut dl2, vaddr);
    dl2.push(pack_ge_cmd(cmd::PRIM, (3 << 16) | 3));
    dl2.push(pack_ge_cmd(cmd::END, 0));
    mem.write_cmd_list(RAM_BASE + 0x400, &dl2);
    assert_eq!(
        ge_cull.execute_list(&mut mem, RAM_BASE + 0x400, 0),
        GeListStatus::Finished
    );
    assert_eq!(ge_cull.frame.triangle_count(), 0);
}

#[test]
fn sw_raster_reversed_z_stencil_blend_logic_op_and_pixel_mask() {
    let mut mem = FlatGeMemory::new(128 * 1024);
    let mut ge = PspGe::new();

    // Full-screen red quad (near, z = -0.6) and blue quad (far, z = +0.6)
    let v_near = RAM_BASE + 0x1000;
    let v_far = RAM_BASE + 0x1100;
    let write_tri = |m: &mut FlatGeMemory, base: u32, col: u32, z: f32| {
        let pts = [[-0.8f32, -0.8, z], [0.8, -0.8, z], [0.0, 0.8, z]];
        for (i, p) in pts.iter().enumerate() {
            m.write_u32(base + (i * 16) as u32, col);
            m.write_f32_slice(base + (i * 16 + 4) as u32, p);
        }
    };
    write_tri(&mut mem, v_near, 0x8000_00C8, -0.6); // red=200, alpha=128
    write_tri(&mut mem, v_far, 0xFF00_C800, 0.6); // green=200

    let mut dl = Vec::new();
    push_fbp(&mut dl, PSP_EDRAM_BASE, 512);
    push_full_viewport_scissor(&mut dl, PSP_SCREEN_WIDTH, PSP_SCREEN_HEIGHT);
    // Reversed depth range: ZSCALE < 0 + ZTEST = GEQUAL (7)
    dl.push(pack_ge_cmd(cmd::ZSCALE, encode_ge_float24(-32767.5)));
    dl.push(pack_ge_cmd(cmd::ZTE, 1));
    dl.push(pack_ge_cmd(cmd::ZTEST, 7)); // GEQUAL -> mapped to LEQUAL for OpenGL NDC
                                         // Stencil test: ALWAYS pass, REPLACE stencil with 0x5A on zpass
    dl.push(pack_ge_cmd(cmd::STE, 1));
    dl.push(pack_ge_cmd(cmd::STEST, 1 | (0x5A << 8) | (0xFF << 16)));
    dl.push(pack_ge_cmd(cmd::SOP, 2 << 16)); // zpass = REPLACE
                                             // Alpha blend: ADD with SRC_ALPHA (2) & ONE_MINUS_SRC_ALPHA (3) over initial [0, 0, 200, 255]
    dl.push(pack_ge_cmd(cmd::ABE, 1));
    dl.push(pack_ge_cmd(cmd::ALPHA, 2 | (3 << 4)));
    // Mask out blue channel bit 0xFF (protect blue=200 from writes!)
    dl.push(pack_ge_cmd(cmd::PMSKC, 0x00FF_0000));
    dl.push(pack_ge_cmd(cmd::VTYPE, (7 << 2) | (3 << 7)));
    push_vaddr(&mut dl, v_near);
    dl.push(pack_ge_cmd(cmd::PRIM, (3 << 16) | 3));
    // Draw farther green triangle -> must be rejected by reversed-Z depth test!
    push_vaddr(&mut dl, v_far);
    dl.push(pack_ge_cmd(cmd::PRIM, (3 << 16) | 3));
    dl.push(pack_ge_cmd(cmd::END, 0));

    mem.write_cmd_list(RAM_BASE, &dl);
    assert_eq!(
        ge.execute_list(&mut mem, RAM_BASE, 0),
        GeListStatus::Finished
    );

    ge.sw_raster.clear_primary([0, 0, 200, 255], 1.0, 0);
    ge.render_software_3d();

    let px = ge.sw_raster.pixel(240, 136);
    // Red blended 50% (200 * 128/255 ≈ 100), green 0 (far triangle rejected!), blue protected = 200
    assert!((px[0] as i32 - 100).abs() <= 2, "blended R={}", px[0]);
    assert_eq!(px[1], 0, "far green triangle should be depth-rejected");
    assert_eq!(px[2], 200, "PMSKC blue mask must preserve dst blue=200");
    assert_eq!(ge.sw_raster.stencil_buffer()[136 * 480 + 240], 0x5A);

    // Logic op XOR test on a small scissor box (10..20, 10..20)
    ge.begin_frame();
    let v_xor = RAM_BASE + 0x1400;
    mem.write_u32(v_xor, 0xFF0F_0F0F);
    mem.write_f32_slice(v_xor + 4, &[0.0, 0.0, 0.0]);
    mem.write_u32(v_xor + 16, 0xFF0F_0F0F);
    mem.write_f32_slice(v_xor + 20, &[40.0, 40.0, 0.0]);

    let mut dl2 = vec![
        pack_ge_cmd(cmd::ZTE, 0),
        pack_ge_cmd(cmd::STE, 0),
        pack_ge_cmd(cmd::ABE, 0),
        pack_ge_cmd(cmd::PMSKC, 0),
        pack_ge_cmd(cmd::LOE, 1),
        pack_ge_cmd(cmd::LOP, 6), // XOR
        pack_ge_cmd(cmd::SCISSOR1, 10 | (10 << 10)),
        pack_ge_cmd(cmd::SCISSOR2, 19 | (19 << 10)),
        pack_ge_cmd(cmd::VTYPE, (1 << 23) | (7 << 2) | (3 << 7)),
    ];
    push_vaddr(&mut dl2, v_xor);
    dl2.push(pack_ge_cmd(cmd::PRIM, (6 << 16) | 2));
    dl2.push(pack_ge_cmd(cmd::END, 0));
    mem.write_cmd_list(RAM_BASE + 0x2000, &dl2);
    assert_eq!(
        ge.execute_list(&mut mem, RAM_BASE + 0x2000, 0),
        GeListStatus::Finished
    );
    ge.sw_raster.clear_primary([0xF0, 0x50, 0xA0, 0xFF], 1.0, 0);
    ge.render_software_3d();
    // Inside scissor (15, 15): XOR with 0x0F -> [0xFF, 0x5F, 0xAF, 0xFF]
    assert_eq!(ge.sw_raster.pixel(15, 15), [0xFF, 0x5F, 0xAF, 0xFF]);
    // Outside scissor (5, 5): untouched!
    assert_eq!(ge.sw_raster.pixel(5, 5), [0xF0, 0x50, 0xA0, 0xFF]);
}

#[test]
fn point_and_spot_lights_cmat_rnorm_and_tmap_modes() {
    let mut mem = FlatGeMemory::new(64 * 1024);
    let mut ge = PspGe::new();

    // Vertex: color8888 + f32 normal (0, 0, -1) + f32 pos (0, 0, 0)
    // With RNORM=1, normal flips to (0, 0, +1); with CMAT=2 (diffuse from vertex color = green),
    // Point Light 1 at (0, 0, 2) with attenuation (1, 0.5, 0) -> dist=2 -> atten=1/(1+1)=0.5
    let vaddr = RAM_BASE + 0x1000;
    for i in 0..3u32 {
        let o = vaddr + i * 28;
        mem.write_u32(o, 0xFF00_FF00); // green vertex color
        mem.write_f32_slice(o + 4, &[0.0, 0.0, -1.0]); // reversed normal
        mem.write_f32_slice(o + 16, &[0.0, 0.0, 0.0]); // origin
    }

    let mut dl = vec![
        pack_ge_cmd(cmd::LTE, 1),
        pack_ge_cmd(cmd::LTE1, 1),
        pack_ge_cmd(cmd::RNORM, 1),
        pack_ge_cmd(cmd::CMAT, 2), // diffuse comes from vertex color
        pack_ge_cmd(cmd::ALC, 0),
        pack_ge_cmd(cmd::AMC, 0),
        pack_ge_cmd(cmd::EMC, 0),
        // Light 1: Point (type=1 << 8), Diffuse (kind=0)
        pack_ge_cmd(cmd::LT1, 1 << 8),
        pack_ge_cmd(cmd::LXP1, encode_ge_float24(0.0)),
        pack_ge_cmd(cmd::LYP1, encode_ge_float24(0.0)),
        pack_ge_cmd(cmd::LZP1, encode_ge_float24(2.0)),
        pack_ge_cmd(cmd::LCA1, encode_ge_float24(1.0)),
        pack_ge_cmd(cmd::LLA1, encode_ge_float24(0.5)),
        pack_ge_cmd(cmd::LQA1, encode_ge_float24(0.0)),
        pack_ge_cmd(cmd::DLC1, 0x00FF_FFFF),
        // EnvMap texture coord generation using light 1 & light 0 directions
        pack_ge_cmd(cmd::TMAP, 2),   // ENV_MAP
        pack_ge_cmd(cmd::TSHADE, 1), // col0 = light 1 (0,0,1), col1 = light 0 (0,0,1)
        pack_ge_cmd(cmd::VTYPE, (7 << 2) | (3 << 5) | (3 << 7)),
    ];
    push_vaddr(&mut dl, vaddr);
    dl.push(pack_ge_cmd(cmd::PRIM, (3 << 16) | 3));
    dl.push(pack_ge_cmd(cmd::END, 0));

    mem.write_cmd_list(RAM_BASE, &dl);
    assert_eq!(
        ge.execute_list(&mut mem, RAM_BASE, 0),
        GeListStatus::Finished
    );
    let v = ge.frame.vertices[0];
    assert!(v.color[0] < 1e-3);
    assert!(
        (v.color[1] - 0.5).abs() < 1e-3,
        "expected 0.5 attenuated green, got {}",
        v.color[1]
    );
    assert!(v.color[2] < 1e-3);
    // EnvMap with N=(0,0,1) and L=(0,0,1) -> u = 0.5*(1+1) = 1.0
    assert!((v.uv[0] - 1.0).abs() < 1e-3);
}

#[test]
fn texture_clut_t16_t32_shift_mask_start_and_origin_signal_call() {
    let mut mem = FlatGeMemory::new(64 * 1024);
    let mut ge = PspGe::new();

    // Populate CLUT entry 18 (start=16 + index 2) with PSM_5650 pure green (0x07E0)
    let clut_addr = RAM_BASE + 0x1000;
    mem.write_u16(clut_addr + 18 * 2, 0x07E0);

    // 2×2 T16 texture where each 16-bit texel is (2 << 4) | 0xF00F -> with shift=4, mask=0x0F -> index 2!
    let t16_addr = RAM_BASE + 0x2000;
    for i in 0..4u32 {
        mem.write_u16(t16_addr + i * 2, 0xF02F);
    }

    // 2×2 T32 texture where each 32-bit texel is (2 << 8) -> with shift=8, mask=0x0F -> index 2!
    let t32_addr = RAM_BASE + 0x2100;
    for i in 0..4u32 {
        mem.write_u32(t32_addr + i * 4, 0xDEAD_0200);
    }

    // Also test ORIGIN + SIGNAL CALL (0x11) / SIGNAL RET (0x13)
    let main_dl_addr = RAM_BASE + 0x3000;
    let sig_fn_addr = RAM_BASE + 0x3400;
    let sig_fn = [
        pack_ge_cmd(cmd::CBP, clut_addr & 0x00FF_FFFF),
        pack_ge_cmd(cmd::CBPH, (clut_addr >> 8) & 0x00FF_0000),
        pack_ge_cmd(cmd::CLOAD, 4), // 128 bytes = 64 16-bit entries
        pack_ge_cmd(cmd::SIGNAL, 0x13 << 16), // SIGNAL RET
        pack_ge_cmd(cmd::END, 0),
    ];
    mem.write_cmd_list(sig_fn_addr, &sig_fn);

    let main_dl = [
        pack_ge_cmd(cmd::ORIGIN, 0), // sets offset = main_dl_addr
        pack_ge_cmd(cmd::SIGNAL, (0x11 << 16) | ((sig_fn_addr >> 16) & 0xFFFF)),
        pack_ge_cmd(cmd::END, sig_fn_addr & 0xFFFF),
        // CMODE: PSM_5650 (0), shift=4 (4<<2), mask=0x0F (0x0F<<8), start=1 (1<<16 -> +16 entries)
        pack_ge_cmd(cmd::CMODE, (4 << 2) | (0x0F << 8) | (1 << 16)),
        pack_ge_cmd(cmd::END, 0),
    ];
    mem.write_cmd_list(main_dl_addr, &main_dl);
    assert_eq!(
        ge.execute_list(&mut mem, main_dl_addr, 0),
        GeListStatus::Finished
    );
    assert_eq!(ge.state.offset, main_dl_addr);

    ge.state.tbp[0] = t16_addr;
    ge.state.tbw[0] = 2;
    ge.state.tex_width_exp[0] = 1;
    ge.state.tex_height_exp[0] = 1;
    ge.state.tex_psm = TexturePixelFormat::T16;
    let h16 = ge.tex_cache.decode_and_cache(&mem, &ge.state);
    assert_eq!(
        &ge.tex_cache.get(h16).unwrap().rgba[0..4],
        &[0, 255, 0, 255]
    );

    // Now test T32 with shift=8
    ge.state
        .apply_register_cmd(cmd::CMODE, (8 << 2) | (0x0F << 8) | (1 << 16), 0);
    ge.state.tbp[0] = t32_addr;
    ge.state.tex_psm = TexturePixelFormat::T32;
    let h32 = ge.tex_cache.decode_and_cache(&mem, &ge.state);
    assert_eq!(
        &ge.tex_cache.get(h32).unwrap().rgba[0..4],
        &[0, 255, 0, 255]
    );
}

#[test]
fn virtual_rtt_deferred_readback_empty_trailing_and_rerender_unbind() {
    let mut mem = FlatGeMemory::new(128 * 1024);
    let mut ge = PspGe::new();
    let primary_fbp = PSP_EDRAM_BASE;
    let rtt_fbp = PSP_EDRAM_BASE + 0x0010_0000;
    ge.set_primary_fbp(primary_fbp);

    // Untextured quad vertex pair (color8888 + f32 pos)
    let v_untex = RAM_BASE + 0x1000;
    mem.write_u32(v_untex, 0xFF00_00FF); // red
    mem.write_f32_slice(v_untex + 4, &[0.0, 0.0, 0.0]);
    mem.write_u32(v_untex + 16, 0xFF00_00FF);
    mem.write_f32_slice(v_untex + 20, &[64.0, 64.0, 0.0]);

    // Textured quad vertex pair sampling RTT onto primary display
    let v_tex = RAM_BASE + 0x1200;
    mem.write_f32_slice(v_tex, &[0.0, 0.0]);
    mem.write_u32(v_tex + 8, 0xFFFF_FFFF);
    mem.write_f32_slice(v_tex + 12, &[0.0, 0.0, 0.0]);
    mem.write_f32_slice(v_tex + 24, &[64.0, 64.0]);
    mem.write_u32(v_tex + 32, 0xFFFF_FFFF);
    mem.write_f32_slice(v_tex + 36, &[64.0, 64.0, 0.0]);

    // Frame 1: Pass 1 renders RTT 1 -> Pass 2 binds RTT 1 on Display 0 -> Pass 3 re-renders untextured RTT 1!
    let mut dl1 = Vec::new();
    push_fbp(&mut dl1, rtt_fbp, 64);
    push_full_viewport_scissor(&mut dl1, 64, 64);
    dl1.push(pack_ge_cmd(cmd::TME, 0));
    dl1.push(pack_ge_cmd(cmd::VTYPE, (1 << 23) | (7 << 2) | (3 << 7)));
    push_vaddr(&mut dl1, v_untex);
    dl1.push(pack_ge_cmd(cmd::PRIM, (6 << 16) | 2));

    // Pass 2: Display 0 binds Virtual RTT 1 as texture
    push_fbp(&mut dl1, primary_fbp, 512);
    push_full_viewport_scissor(&mut dl1, PSP_SCREEN_WIDTH, PSP_SCREEN_HEIGHT);
    dl1.push(pack_ge_cmd(cmd::TME, 1));
    push_tbp0(&mut dl1, rtt_fbp, 64);
    dl1.push(pack_ge_cmd(cmd::TSIZE0, 6 | (6 << 8))); // 64×64
    dl1.push(pack_ge_cmd(cmd::VTYPE, (1 << 23) | 3 | (7 << 2) | (3 << 7)));
    push_vaddr(&mut dl1, v_tex);
    dl1.push(pack_ge_cmd(cmd::PRIM, (6 << 16) | 2));

    // Pass 3: Re-render untextured geometry directly back into RTT 1
    push_fbp(&mut dl1, rtt_fbp, 64);
    push_full_viewport_scissor(&mut dl1, 64, 64);
    dl1.push(pack_ge_cmd(cmd::TME, 0));
    dl1.push(pack_ge_cmd(cmd::VTYPE, (1 << 23) | (7 << 2) | (3 << 7)));
    push_vaddr(&mut dl1, v_untex);
    dl1.push(pack_ge_cmd(cmd::PRIM, (6 << 16) | 2));
    dl1.push(pack_ge_cmd(cmd::END, 0));

    mem.write_cmd_list(RAM_BASE, &dl1);
    assert_eq!(
        ge.execute_list(&mut mem, RAM_BASE, 0),
        GeListStatus::Finished
    );

    let mut buf1 = GpuCommandBuffer::with_capacity(4096);
    ge.emit_gpu_commands(&mut buf1);

    // Verify Pass 2 (which called BindVirtualRtt) emits BindTexture(0, 0) BEFORE EndPass
    // so Pass 3 opening BeginPass(1, ...) has zero WebGPU sample+attachment binding hazard!
    let cmds1: Vec<_> = buf1.iter().collect();
    let bind_rtt_pos = cmds1
        .iter()
        .position(|c| c.opcode == GpuCommandOpcode::BindVirtualRtt)
        .expect("BindVirtualRtt in Pass 2");
    let end_pass2_pos = cmds1[bind_rtt_pos..]
        .iter()
        .position(|c| c.opcode == GpuCommandOpcode::EndPass)
        .map(|off| bind_rtt_pos + off)
        .expect("EndPass after BindVirtualRtt");
    let unbind_cmd = cmds1[end_pass2_pos - 1];
    assert_eq!(unbind_cmd.opcode, GpuCommandOpcode::BindTexture);
    assert_eq!(
        u32::from_le_bytes(unbind_cmd.payload[0..4].try_into().unwrap()),
        0
    );
    assert_eq!(
        u64::from_le_bytes(unbind_cmd.payload[4..12].try_into().unwrap()),
        0,
        "must reset slot 0 texture binding to hash 0 before EndPass after BindVirtualRtt"
    );

    // Frame 2 (EMPTY frame): request deferred CPU readback on existing active RTT 1.
    // Must emit load-only BeginPass(1, clear_flags=0) -> BindPipeline(PspGu) -> EndPass -> CaptureVirtualRtt(1, 0x0100)!
    ge.begin_frame();
    assert_eq!(ge.request_edram_cpu_readback(rtt_fbp), Some(1));
    let mut buf_empty = GpuCommandBuffer::with_capacity(1024);
    ge.emit_gpu_commands(&mut buf_empty);

    let cmds_empty: Vec<_> = buf_empty.iter().collect();
    assert_eq!(cmds_empty.len(), 4);
    assert_eq!(cmds_empty[0].opcode, GpuCommandOpcode::BeginPass);
    assert_eq!(
        u32::from_le_bytes(cmds_empty[0].payload[0..4].try_into().unwrap()),
        1
    );
    assert_eq!(
        u32::from_le_bytes(cmds_empty[0].payload[4..8].try_into().unwrap()),
        0,
        "deferred readback pass must be load-only (clear_flags == 0)"
    );
    assert_eq!(cmds_empty[1].opcode, GpuCommandOpcode::BindPipeline);
    assert_eq!(
        u16::from_le_bytes([cmds_empty[1].payload[0], cmds_empty[1].payload[1]]),
        ShaderPipelineId::PspGu as u16
    );
    assert_eq!(cmds_empty[2].opcode, GpuCommandOpcode::EndPass);
    assert_eq!(cmds_empty[3].opcode, GpuCommandOpcode::CaptureVirtualRtt);
    assert_eq!(
        u32::from_le_bytes(cmds_empty[3].payload[0..4].try_into().unwrap()),
        1
    );
    assert_eq!(
        u16::from_le_bytes([cmds_empty[3].payload[6], cmds_empty[3].payload[7]])
            & CAPTURE_RTT_FLAG_ASYNC_CPU_READBACK,
        CAPTURE_RTT_FLAG_ASYNC_CPU_READBACK
    );

    // Frame 3 (NON-EMPTY primary display pass + trailing deferred readback on untouched RTT 1):
    // Trailing flush must also wrap CaptureVirtualRtt(1) in load-only BeginPass(1, 0) + BindPipeline(PspGu) + EndPass!
    ge.begin_frame();
    let mut dl3 = Vec::new();
    push_fbp(&mut dl3, primary_fbp, 512);
    push_full_viewport_scissor(&mut dl3, PSP_SCREEN_WIDTH, PSP_SCREEN_HEIGHT);
    dl3.push(pack_ge_cmd(cmd::TME, 0));
    dl3.push(pack_ge_cmd(cmd::VTYPE, (1 << 23) | (7 << 2) | (3 << 7)));
    push_vaddr(&mut dl3, v_untex);
    dl3.push(pack_ge_cmd(cmd::PRIM, (6 << 16) | 2));
    dl3.push(pack_ge_cmd(cmd::END, 0));
    mem.write_cmd_list(RAM_BASE + 0x2000, &dl3);
    assert_eq!(
        ge.execute_list(&mut mem, RAM_BASE + 0x2000, 0),
        GeListStatus::Finished
    );
    assert_eq!(ge.request_edram_cpu_readback(rtt_fbp), Some(1));

    let mut buf_trailing = GpuCommandBuffer::with_capacity(2048);
    ge.emit_gpu_commands(&mut buf_trailing);
    let cmds_tr: Vec<_> = buf_trailing.iter().collect();
    let tail = &cmds_tr[cmds_tr.len() - 4..];
    assert_eq!(tail[0].opcode, GpuCommandOpcode::BeginPass);
    assert_eq!(
        u32::from_le_bytes(tail[0].payload[0..4].try_into().unwrap()),
        1
    );
    assert_eq!(
        u32::from_le_bytes(tail[0].payload[4..8].try_into().unwrap()),
        0
    );
    assert_eq!(tail[1].opcode, GpuCommandOpcode::BindPipeline);
    assert_eq!(
        u16::from_le_bytes([tail[1].payload[0], tail[1].payload[1]]),
        ShaderPipelineId::PspGu as u16
    );
    assert_eq!(tail[2].opcode, GpuCommandOpcode::EndPass);
    assert_eq!(tail[3].opcode, GpuCommandOpcode::CaptureVirtualRtt);
    assert_eq!(
        u32::from_le_bytes(tail[3].payload[0..4].try_into().unwrap()),
        1
    );
    assert_eq!(
        u16::from_le_bytes([tail[3].payload[6], tail[3].payload[7]])
            & CAPTURE_RTT_FLAG_ASYNC_CPU_READBACK,
        CAPTURE_RTT_FLAG_ASYNC_CPU_READBACK
    );
}

#[test]
fn double_buffer_backbuffer_swap_and_waitvblank_promote_to_primary() {
    let mut mem = FlatGeMemory::new(128 * 1024);
    let mut ge = PspGe::new();
    let front_fbp = PSP_EDRAM_BASE;
    let back_fbp = PSP_EDRAM_BASE + 0x0008_8000;
    ge.set_primary_fbp(front_fbp);

    // Clear sprite covering 480x272 (color8888 + f32 pos, Through mode)
    let clear_blue_vaddr = RAM_BASE + 0x1000;
    mem.write_u32(clear_blue_vaddr, 0xFF80_4020); // R=0x20, G=0x40, B=0x80, A=0xFF
    mem.write_f32_slice(clear_blue_vaddr + 4, &[0.0, 0.0, 0.0]);
    mem.write_u32(clear_blue_vaddr + 16, 0xFF80_4020);
    mem.write_f32_slice(clear_blue_vaddr + 20, &[480.0, 272.0, 1.0]);

    // Bright green triangle in the middle of the screen
    let tri_green_vaddr = RAM_BASE + 0x1200;
    for (i, &(x, y)) in [(240.0f32, 60.0f32), (340.0, 210.0), (140.0, 210.0)]
        .iter()
        .enumerate()
    {
        let off = tri_green_vaddr + (i as u32) * 16;
        mem.write_u32(off, 0xFF10_F020); // R=0x20, G=0xF0, B=0x10, A=0xFF
        mem.write_f32_slice(off + 4, &[x, y, 0.5]);
    }

    // Bright red quad for front-buffer displacement test
    let quad_red_vaddr = RAM_BASE + 0x1400;
    mem.write_u32(quad_red_vaddr, 0xFF00_00EE); // R=0xEE, G=0x00, B=0x00, A=0xFF
    mem.write_f32_slice(quad_red_vaddr + 4, &[0.0, 0.0, 0.0]);
    mem.write_u32(quad_red_vaddr + 16, 0xFF00_00EE);
    mem.write_f32_slice(quad_red_vaddr + 20, &[480.0, 272.0, 0.0]);

    // 1. Pattern 1: Draw clear + triangle to back_fbp (!= primary_fbp), then call set_primary_fbp(back_fbp)
    let mut dl1 = Vec::new();
    push_fbp(&mut dl1, back_fbp, 512);
    push_full_viewport_scissor(&mut dl1, PSP_SCREEN_WIDTH, PSP_SCREEN_HEIGHT);
    dl1.push(pack_ge_cmd(cmd::TME, 0));
    dl1.push(pack_ge_cmd(cmd::VTYPE, (1 << 23) | (7 << 2) | (3 << 7)));
    // Full-screen clear
    dl1.push(pack_ge_cmd(cmd::CLEAR, 1 | (1 << 8) | (1 << 10)));
    push_vaddr(&mut dl1, clear_blue_vaddr);
    dl1.push(pack_ge_cmd(cmd::PRIM, (6 << 16) | 2));
    dl1.push(pack_ge_cmd(cmd::CLEAR, 0));
    // Draw green triangle
    push_vaddr(&mut dl1, tri_green_vaddr);
    dl1.push(pack_ge_cmd(cmd::PRIM, (3 << 16) | 3));
    dl1.push(pack_ge_cmd(cmd::END, 0));
    mem.write_cmd_list(RAM_BASE, &dl1);

    ge.begin_frame();
    assert_eq!(
        ge.execute_list(&mut mem, RAM_BASE, 0),
        GeListStatus::Finished
    );
    // Before swap, recorded clears/batches targeted Virtual RTT slot 1
    assert!(!ge.frame.has_primary_pass());

    // Swap back_fbp to primary (0) -> must remap clears & batches 1 -> 0!
    ge.set_primary_fbp(back_fbp);
    assert!(ge.frame.has_primary_pass());

    let mut wgp1 = GpuCommandBuffer::with_capacity(4096);
    ge.emit_gpu_commands(&mut wgp1);
    let begin_passes: Vec<u32> = wgp1
        .iter()
        .filter(|c| c.opcode == GpuCommandOpcode::BeginPass)
        .map(|c| u32::from_le_bytes(c.payload[0..4].try_into().unwrap()))
        .collect();
    assert_eq!(
        begin_passes,
        vec![0],
        "swapped backbuffer must emit BeginPass(0, ...)"
    );
    assert!(
        !wgp1
            .iter()
            .any(|c| c.opcode == GpuCommandOpcode::CaptureVirtualRtt),
        "swapped primary buffer must not emit redundant CaptureVirtualRtt"
    );

    ge.sw_raster.clear_primary([0, 0, 0, 255], 1.0, 0);
    ge.render_software_3d();
    assert_eq!(ge.sw_raster.pixel(10, 10), [0x20, 0x40, 0x80, 255]);
    assert_eq!(ge.sw_raster.pixel(240, 150), [0x20, 0xF0, 0x10, 255]);

    let mut wgp1_sw = SwRasterizer::new();
    wgp1_sw.clear_primary([0, 0, 0, 255], 1.0, 0);
    wgp1_sw.render_wgp1(&wgp1);
    assert_eq!(wgp1_sw.color_rgba8888(), ge.sw_raster.color_rgba8888());

    // 2. Collision avoidance: draw to old primary (back_fbp -> rt 0), THEN draw to front_fbp (-> rt 1),
    //    THEN swap front_fbp to primary (0). Earlier rt 0 draws must be displaced so primary 0 has ONLY front_fbp!
    let mut dl2 = Vec::new();
    push_fbp(&mut dl2, back_fbp, 512);
    push_full_viewport_scissor(&mut dl2, PSP_SCREEN_WIDTH, PSP_SCREEN_HEIGHT);
    dl2.push(pack_ge_cmd(cmd::TME, 0));
    dl2.push(pack_ge_cmd(cmd::VTYPE, (1 << 23) | (7 << 2) | (3 << 7)));
    push_vaddr(&mut dl2, quad_red_vaddr);
    dl2.push(pack_ge_cmd(cmd::PRIM, (6 << 16) | 2));
    // Now draw blue clear + green triangle to front_fbp
    push_fbp(&mut dl2, front_fbp, 512);
    dl2.push(pack_ge_cmd(cmd::CLEAR, 1 | (1 << 8) | (1 << 10)));
    push_vaddr(&mut dl2, clear_blue_vaddr);
    dl2.push(pack_ge_cmd(cmd::PRIM, (6 << 16) | 2));
    dl2.push(pack_ge_cmd(cmd::CLEAR, 0));
    push_vaddr(&mut dl2, tri_green_vaddr);
    dl2.push(pack_ge_cmd(cmd::PRIM, (3 << 16) | 3));
    dl2.push(pack_ge_cmd(cmd::END, 0));
    mem.write_cmd_list(RAM_BASE + 0x2000, &dl2);

    ge.begin_frame();
    assert_eq!(
        ge.execute_list(&mut mem, RAM_BASE + 0x2000, 0),
        GeListStatus::Finished
    );
    ge.set_primary_fbp(front_fbp);
    ge.sw_raster.clear_primary([0, 0, 0, 255], 1.0, 0);
    ge.render_software_3d();
    assert_eq!(
        ge.sw_raster.pixel(10, 10),
        [0x20, 0x40, 0x80, 255],
        "displaced old front buffer red draw must not overwrite swapped primary 0"
    );
    assert_eq!(ge.sw_raster.pixel(240, 150), [0x20, 0xF0, 0x10, 255]);

    // 3. Pattern 2 (PSPSDK WaitVblankStart before sceGuSwapBuffers):
    //    Now primary is front_fbp and back_fbp is a known swapchain display buffer.
    //    Draw to back_fbp and finalize frame WITHOUT calling set_primary_fbp first!
    ge.begin_frame();
    assert_eq!(
        ge.execute_list(&mut mem, RAM_BASE, 0),
        GeListStatus::Finished
    );
    let mut wgp2 = GpuCommandBuffer::with_capacity(4096);
    ge.emit_gpu_commands(&mut wgp2);
    let passes2: Vec<u32> = wgp2
        .iter()
        .filter(|c| c.opcode == GpuCommandOpcode::BeginPass)
        .map(|c| u32::from_le_bytes(c.payload[0..4].try_into().unwrap()))
        .collect();
    assert_eq!(
        passes2,
        vec![0],
        "WaitVblank-before-SwapBuffers must promote known swapchain backbuffer to BeginPass(0)"
    );
    ge.sw_raster.clear_primary([0, 0, 0, 255], 1.0, 0);
    ge.render_software_3d();
    assert_eq!(ge.sw_raster.pixel(10, 10), [0x20, 0x40, 0x80, 255]);
    assert_eq!(ge.sw_raster.pixel(240, 150), [0x20, 0xF0, 0x10, 255]);
}

#[test]
fn texture_cache_default_and_post_load_restore_never_panic_on_textured_3d() {
    // Default TextureCache must have non-zero capacities and never panic on mark_uploaded.
    let mut default_cache = TextureCache::default();
    default_cache.mark_uploaded(0x1122_3344_5566_7788);
    assert!(default_cache.is_uploaded(0x1122_3344_5566_7788));

    let mut mem = FlatGeMemory::new(64 * 1024);
    let mut ge = PspGe::new();

    // 4×4 PSM8888 texture in Main RAM
    let tex_addr = RAM_BASE + 0x4000;
    for i in 0..16u32 {
        mem.write_u32(tex_addr + i * 4, 0xFF33_88CC);
    }

    // Textured Through-mode sprite (u16 uv + f32 pos)
    let vaddr = RAM_BASE + 0x5000;
    mem.write_u16(vaddr, 0);
    mem.write_u16(vaddr + 2, 0);
    mem.write_f32_slice(vaddr + 4, &[10.0, 10.0, 0.0]);
    mem.write_u16(vaddr + 16, 4);
    mem.write_u16(vaddr + 18, 4);
    mem.write_f32_slice(vaddr + 20, &[50.0, 50.0, 0.0]);

    let mut dl = Vec::new();
    push_fbp(&mut dl, PSP_EDRAM_BASE, 512);
    push_full_viewport_scissor(&mut dl, PSP_SCREEN_WIDTH, PSP_SCREEN_HEIGHT);
    dl.push(pack_ge_cmd(cmd::TME, 1));
    dl.push(pack_ge_cmd(cmd::TPSM, TexturePixelFormat::Psm8888 as u32));
    dl.push(pack_ge_cmd(cmd::TBP0, tex_addr & 0x00FF_FFFF));
    dl.push(pack_ge_cmd(cmd::TBW0, ((tex_addr >> 8) & 0x00FF_0000) | 4));
    dl.push(pack_ge_cmd(cmd::TSIZE0, 2 | (2 << 8))); // 4×4
    dl.push(pack_ge_cmd(cmd::TFUNC, 3 | (1 << 8))); // Replace + tex alpha
    dl.push(pack_ge_cmd(cmd::VTYPE, (1 << 23) | 2 | (3 << 7)));
    push_vaddr(&mut dl, vaddr);
    dl.push(pack_ge_cmd(cmd::PRIM, (6 << 16) | 2));
    dl.push(pack_ge_cmd(cmd::END, 0));
    mem.write_cmd_list(RAM_BASE, &dl);

    ge.begin_frame();
    assert_eq!(
        ge.execute_list(&mut mem, RAM_BASE, 0),
        GeListStatus::Finished
    );
    let mut buf1 = GpuCommandBuffer::with_capacity(4096);
    ge.emit_gpu_commands(&mut buf1);
    assert!(buf1
        .iter()
        .any(|c| c.opcode == GpuCommandOpcode::UploadTexture));

    // Round-trip via postcard (triggers #[serde(skip)] Default on tex_cache) + post_load_restore
    let bytes = postcard::to_allocvec(&ge).unwrap();
    let mut restored: PspGe = postcard::from_bytes(&bytes).unwrap();
    restored.post_load_restore();

    restored.begin_frame();
    assert_eq!(
        restored.execute_list(&mut mem, RAM_BASE, 0),
        GeListStatus::Finished
    );
    let mut buf2 = GpuCommandBuffer::with_capacity(4096);
    restored.emit_gpu_commands(&mut buf2);
    assert!(buf2
        .iter()
        .any(|c| c.opcode == GpuCommandOpcode::UploadTexture));
    assert_eq!(buf1.as_bytes(), buf2.as_bytes());
}

#[test]
fn spotlight_cone_uses_psp_target_to_light_sign_convention() {
    let mut mem = FlatGeMemory::new(64 * 1024);
    let mut ge = PspGe::new();

    // Two vertices: v0 at origin (inside spotlight cone), v1 at (5,0,0) (outside cone).
    // Light 0 at (0, 0, 4) with PSP `sceGuLightSpot` direction (0, 0, +1) pointing from target
    // toward light, cutoff = 0.85, exponent = 2.0.
    let vaddr = RAM_BASE + 0x1000;
    // v0: normal (0,0,1), pos (0,0,0)
    mem.write_f32_slice(vaddr, &[0.0, 0.0, 1.0, 0.0, 0.0, 0.0]);
    // v1: normal (0,0,1), pos (5,0,0) -> dir = (-0.78, 0, 0.62) -> dot = 0.62 < 0.85
    mem.write_f32_slice(vaddr + 24, &[0.0, 0.0, 1.0, 5.0, 0.0, 0.0]);
    // v2: duplicate of v0 to complete triangle
    mem.write_f32_slice(vaddr + 48, &[0.0, 0.0, 1.0, 0.0, 0.5, 0.0]);

    let mut dl = vec![
        pack_ge_cmd(cmd::LTE, 1),
        pack_ge_cmd(cmd::LTE0, 1),
        pack_ge_cmd(cmd::ALC, 0),
        pack_ge_cmd(cmd::AMC, 0),
        pack_ge_cmd(cmd::EMC, 0),
        pack_ge_cmd(cmd::DMC, 0x00FF_FFFF),
        // Spot light (type=2 << 8), Diffuse (kind=0)
        pack_ge_cmd(cmd::LT0, 2 << 8),
        pack_ge_cmd(cmd::LXP0, encode_ge_float24(0.0)),
        pack_ge_cmd(cmd::LYP0, encode_ge_float24(0.0)),
        pack_ge_cmd(cmd::LZP0, encode_ge_float24(4.0)),
        pack_ge_cmd(cmd::LXD0, encode_ge_float24(0.0)),
        pack_ge_cmd(cmd::LYD0, encode_ge_float24(0.0)),
        pack_ge_cmd(cmd::LZD0, encode_ge_float24(1.0)),
        pack_ge_cmd(cmd::LCA0, encode_ge_float24(1.0)),
        pack_ge_cmd(cmd::LLA0, encode_ge_float24(0.0)),
        pack_ge_cmd(cmd::LQA0, encode_ge_float24(0.0)),
        pack_ge_cmd(cmd::SPOTCUT0, encode_ge_float24(0.85)),
        pack_ge_cmd(cmd::SPOTEXP0, encode_ge_float24(2.0)),
        pack_ge_cmd(cmd::DLC0, 0x00FF_8040), // R=0x40, G=0x80, B=0xFF
        pack_ge_cmd(cmd::VTYPE, (3 << 5) | (3 << 7)),
    ];
    push_vaddr(&mut dl, vaddr);
    dl.push(pack_ge_cmd(cmd::PRIM, (3 << 16) | 3));
    dl.push(pack_ge_cmd(cmd::END, 0));

    mem.write_cmd_list(RAM_BASE, &dl);
    assert_eq!(
        ge.execute_list(&mut mem, RAM_BASE, 0),
        GeListStatus::Finished
    );

    let v_in = ge.frame.vertices[0];
    let v_out = ge.frame.vertices[1];
    assert!(
        v_in.color[2] > 0.95,
        "target vertex inside spotlight cone must be brightly illuminated, got {:?}",
        v_in.color
    );
    assert!(
        v_out.color[0] < 1e-3 && v_out.color[1] < 1e-3 && v_out.color[2] < 1e-3,
        "vertex outside spotlight cone must have zero spotlight diffuse, got {:?}",
        v_out.color
    );
}

#[test]
fn ge_frame_prunes_superseded_clears_and_caps_unbounded_stress_loops() {
    let mut mem = FlatGeMemory::new(64 * 1024);
    let mut ge = PspGe::new();

    // Clear sprite + single triangle
    let clear_vaddr = RAM_BASE + 0x1000;
    mem.write_u32(clear_vaddr, 0xFF10_2030);
    mem.write_f32_slice(clear_vaddr + 4, &[0.0, 0.0, 65535.0]);
    mem.write_u32(clear_vaddr + 16, 0xFF10_2030);
    mem.write_f32_slice(clear_vaddr + 20, &[480.0, 272.0, 65535.0]);

    let tri_vaddr = RAM_BASE + 0x1100;
    mem.write_u32(tri_vaddr, 0xFF00_FF00);
    mem.write_f32_slice(tri_vaddr + 4, &[10.0, 10.0, 0.0]);
    mem.write_u32(tri_vaddr + 16, 0xFF00_FF00);
    mem.write_f32_slice(tri_vaddr + 20, &[100.0, 10.0, 0.0]);
    mem.write_u32(tri_vaddr + 32, 0xFF00_FF00);
    mem.write_f32_slice(tri_vaddr + 36, &[50.0, 100.0, 0.0]);

    let mut dl_clear = Vec::new();
    push_fbp(&mut dl_clear, PSP_EDRAM_BASE, 512);
    push_full_viewport_scissor(&mut dl_clear, PSP_SCREEN_WIDTH, PSP_SCREEN_HEIGHT);
    dl_clear.push(pack_ge_cmd(cmd::VTYPE, (1 << 23) | (7 << 2) | (3 << 7)));
    dl_clear.push(pack_ge_cmd(cmd::CLEAR, 1 | (1 << 8) | (1 << 9) | (1 << 10)));
    push_vaddr(&mut dl_clear, clear_vaddr);
    dl_clear.push(pack_ge_cmd(cmd::PRIM, (6 << 16) | 2));
    dl_clear.push(pack_ge_cmd(cmd::CLEAR, 0));
    push_vaddr(&mut dl_clear, tri_vaddr);
    dl_clear.push(pack_ge_cmd(cmd::PRIM, (3 << 16) | 3));
    dl_clear.push(pack_ge_cmd(cmd::END, 0));
    mem.write_cmd_list(RAM_BASE, &dl_clear);

    // Executing 200 clear+draw lists in one frame without presenting must prune superseded draws.
    ge.begin_frame();
    for _ in 0..200 {
        assert_eq!(
            ge.execute_list(&mut mem, RAM_BASE, 0),
            GeListStatus::Finished
        );
    }
    assert_eq!(ge.frame.batches.len(), 1);
    assert_eq!(ge.frame.pass_clears.len(), 1);
    assert!(ge.last_step_metrics().est_pixels >= (480 * 272) as u64);

    // Executing > MAX_FRAME_BATCHES draws WITHOUT clearing must cap cleanly without OOM/panic.
    let mut dl_noclear = vec![pack_ge_cmd(cmd::VTYPE, (1 << 23) | (7 << 2) | (3 << 7))];
    push_vaddr(&mut dl_noclear, tri_vaddr);
    dl_noclear.push(pack_ge_cmd(cmd::PRIM, (3 << 16) | 3));
    dl_noclear.push(pack_ge_cmd(cmd::END, 0));
    mem.write_cmd_list(RAM_BASE + 0x2000, &dl_noclear);

    ge.begin_frame();
    for _ in 0..(MAX_FRAME_BATCHES + 64) {
        assert_eq!(
            ge.execute_list(&mut mem, RAM_BASE + 0x2000, 0),
            GeListStatus::Finished
        );
    }
    assert_eq!(ge.frame.batches.len(), MAX_FRAME_BATCHES);
}

#[test]
fn edram_color_depth_writeback_and_through_sprite_2to1_high_byte_sampling() {
    let mut mem = FlatGeMemory::new(64 * 1024);
    let mut ge = PspGe::new();

    let fbp = PSP_EDRAM_BASE;
    let zbp = PSP_EDRAM_BASE + 0x0011_0000;
    // Seed CPU sentinel in EDRAM outside triangle so flush_sw_to_edram preserves it.
    mem.write_u32(fbp + (5 * 512 + 5) * 4, 0xFFAA_BBCC);

    // Build 256-entry CLUT mapping high byte `idx` -> RGB(idx, idx, idx)
    let clut_addr = RAM_BASE + 0x3000;
    for i in 0..256u32 {
        let rgba = 0xFF00_0000 | (i << 16) | (i << 8) | i;
        mem.write_u32(clut_addr + i * 4, rgba);
    }

    // Draw a depth-tested triangle at Z = 0x4005 (high byte = 0x40 = 64, low byte = 0x05 = 5)
    // in normal (non-reversed) depth mode covering x=[0..64], y=[0..64].
    let tri_vaddr = RAM_BASE + 0x1000;
    let z_val = 0x4005 as f32;
    mem.write_u32(tri_vaddr, 0xFF20_80E0);
    mem.write_f32_slice(tri_vaddr + 4, &[0.0, 0.0, z_val]);
    mem.write_u32(tri_vaddr + 16, 0xFF20_80E0);
    mem.write_f32_slice(tri_vaddr + 20, &[64.0, 0.0, z_val]);
    mem.write_u32(tri_vaddr + 32, 0xFF20_80E0);
    mem.write_f32_slice(tri_vaddr + 36, &[0.0, 64.0, z_val]);

    // 2:1 Through-mode nearest sprite sampling odd texels (u=1..129 over x=0..64),
    // matching PSPSDK `zbufferfog` high-byte depth read!
    let spr_vaddr = RAM_BASE + 0x1100;
    mem.write_u16(spr_vaddr, 1);
    mem.write_u16(spr_vaddr + 2, 0);
    mem.write_f32_slice(spr_vaddr + 4, &[0.0, 0.0, 0.0]);
    mem.write_u16(spr_vaddr + 16, 129);
    mem.write_u16(spr_vaddr + 18, 64);
    mem.write_f32_slice(spr_vaddr + 20, &[64.0, 64.0, 0.0]);

    let mut dl = Vec::new();
    push_fbp(&mut dl, fbp, 512);
    dl.push(pack_ge_cmd(cmd::ZBP, zbp & 0x00FF_FFFF));
    dl.push(pack_ge_cmd(cmd::ZBW, ((zbp >> 8) & 0x00FF_0000) | 512));
    push_full_viewport_scissor(&mut dl, PSP_SCREEN_WIDTH, PSP_SCREEN_HEIGHT);
    dl.push(pack_ge_cmd(cmd::ZTE, 1));
    dl.push(pack_ge_cmd(cmd::ZTEST, 1)); // Always
    dl.push(pack_ge_cmd(cmd::ZMSK, 0));
    dl.push(pack_ge_cmd(cmd::TME, 0));
    dl.push(pack_ge_cmd(cmd::VTYPE, (1 << 23) | (7 << 2) | (3 << 7)));
    push_vaddr(&mut dl, tri_vaddr);
    dl.push(pack_ge_cmd(cmd::PRIM, (3 << 16) | 3));
    dl.push(pack_ge_cmd(cmd::END, 0));
    mem.write_cmd_list(RAM_BASE, &dl);

    ge.begin_frame();
    assert_eq!(
        ge.execute_list(&mut mem, RAM_BASE, 0),
        GeListStatus::Finished
    );
    assert!(ge.edram_sync_dirty);
    ge.flush_sw_to_edram(&mut mem);
    assert!(!ge.edram_sync_dirty);

    // Inside triangle (10, 10): color & 16-bit depth written back to EDRAM!
    assert_eq!(mem.read_u32(fbp + (10 * 512 + 10) * 4), 0xFF20_80E0);
    let z16 = mem.read_u16(zbp + (10 * 512 + 10) * 2);
    assert!(
        (z16 as i32 - 0x4005).abs() <= 2,
        "expected EDRAM ZBP ~0x4005, got {z16:#06x}"
    );
    // Outside triangle (5, 5 -> actually inside x+y<=64; check (200, 200) or write sentinel at (200, 200))
    // Now run Pass 2 sampling ZBP as T8 texture with 2:1 Through-mode nearest sprite!
    let mut dl2 = vec![
        pack_ge_cmd(cmd::ZTE, 0),
        pack_ge_cmd(cmd::CBP, clut_addr & 0x00FF_FFFF),
        pack_ge_cmd(cmd::CBPH, (clut_addr >> 8) & 0x00FF_0000),
        pack_ge_cmd(cmd::CMODE, 3 | (0xFF << 8)), // PSM8888 CLUT
        pack_ge_cmd(cmd::CLOAD, 32),              // 256 entries
        pack_ge_cmd(cmd::TME, 1),
        pack_ge_cmd(cmd::TPSM, TexturePixelFormat::T8 as u32),
        pack_ge_cmd(cmd::TBP0, zbp & 0x00FF_FFFF),
        pack_ge_cmd(cmd::TBW0, ((zbp >> 8) & 0x00FF_0000) | 1024),
        pack_ge_cmd(cmd::TSIZE0, 9 | (9 << 8)), // 512×512
        pack_ge_cmd(cmd::TFLT, 0),              // Nearest
        pack_ge_cmd(cmd::TFUNC, 3),             // Replace
        pack_ge_cmd(cmd::VTYPE, (1 << 23) | 2 | (3 << 7)),
    ];
    push_vaddr(&mut dl2, spr_vaddr);
    dl2.push(pack_ge_cmd(cmd::PRIM, (6 << 16) | 2));
    dl2.push(pack_ge_cmd(cmd::END, 0));
    mem.write_cmd_list(RAM_BASE + 0x2000, &dl2);

    assert_eq!(
        ge.execute_list(&mut mem, RAM_BASE + 0x2000, 0),
        GeListStatus::Finished
    );
    ge.render_software_3d();
    // Pixel (10, 10) must read the HIGH byte (0x40 = 64), NOT the low byte (0x05 = 5)!
    let px = ge.sw_raster.pixel(10, 10);
    assert_eq!(
        (px[0], px[1], px[2]),
        (0x40, 0x40, 0x40),
        "2:1 nearest Through sprite must sample odd high byte 0x40, got {px:?}"
    );
}
