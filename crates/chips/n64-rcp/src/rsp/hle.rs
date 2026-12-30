// SPDX-License-Identifier: MIT
//! Clean-room Nintendo 64 HLE RSP Fast Path (`RspMode::Hle`):
//! - `OSTask` header parser (DMEM `0x0FC0..0x0FFF`) and microcode family detector
//! - Clean-room graphics HLE decoders for `Fast3D`, `F3DEX`, `F3DEX2`, and `S2DEX`
//!   (transforming 3D vertices/lighting/fog/sprites into `RdpFrame` HLE vertices AND
//!   forwarding RDP commands into `Rdp`)
//! - Clean-room `ASP` Audio ABI decoder synthesizing stereo 16-bit big-endian PCM into RDRAM.

use alloc::vec::Vec;
#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::emitter::{N64RdpVertex, RdpFrame};
use crate::memory::{RcpMemory, RDRAM_ADDR_MASK};
use crate::rdp::{rdp_cmd, Rdp};
use crate::rsp::{sp_status, Rsp};

/// Offset of the standard `OSTask` structure inside RSP DMEM (`0x0FC0`).
pub const OSTASK_DMEM_OFFSET: usize = 0x0FC0;

/// Standard `OSTask.task_type` values.
pub mod task_type {
    pub const GFX: u32 = 1;
    pub const AUDIO: u32 = 2;
    pub const VIDEO: u32 = 3;
    pub const JPEG: u32 = 4;
}

/// Detected RSP microcode family for clean-room HLE dispatch.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum MicrocodeFamily {
    Fast3D,
    F3dex,
    F3dex2,
    S2dex,
    AspAudio,
    #[default]
    Unknown,
}

/// Decoded 64-byte `OSTask` descriptor from RSP DMEM `0x0FC0..0x0FFF`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct OsTask {
    pub task_type: u32,
    pub flags: u32,
    pub ucode_boot: u32,
    pub ucode_boot_size: u32,
    pub ucode: u32,
    pub ucode_size: u32,
    pub ucode_data: u32,
    pub ucode_data_size: u32,
    pub dram_stack: u32,
    pub dram_stack_size: u32,
    pub output_buff: u32,
    pub output_buff_size: u32,
    pub data_ptr: u32,
    pub data_size: u32,
    pub yield_data_ptr: u32,
    pub yield_data_size: u32,
}

impl OsTask {
    /// Parses the 64-byte big-endian `OSTask` header from DMEM `0x0FC0..0x0FFF`.
    pub fn from_dmem(dmem: &[u8; 4096]) -> Self {
        let rd = |off: usize| -> u32 {
            let a = OSTASK_DMEM_OFFSET + off;
            u32::from_be_bytes([dmem[a], dmem[a + 1], dmem[a + 2], dmem[a + 3]])
        };
        Self {
            task_type: rd(0x00),
            flags: rd(0x04),
            ucode_boot: rd(0x08),
            ucode_boot_size: rd(0x0C),
            ucode: rd(0x10),
            ucode_size: rd(0x14),
            ucode_data: rd(0x18),
            ucode_data_size: rd(0x1C),
            dram_stack: rd(0x20),
            dram_stack_size: rd(0x24),
            output_buff: rd(0x28),
            output_buff_size: rd(0x2C),
            data_ptr: rd(0x30),
            data_size: rd(0x34),
            yield_data_ptr: rd(0x38),
            yield_data_size: rd(0x3C),
        }
    }

    /// Writes this `OSTask` header into DMEM `0x0FC0..0x0FFF` (useful for tests & HLE harnesses).
    pub fn write_to_dmem(&self, dmem: &mut [u8; 4096]) {
        let fields = [
            self.task_type,
            self.flags,
            self.ucode_boot,
            self.ucode_boot_size,
            self.ucode,
            self.ucode_size,
            self.ucode_data,
            self.ucode_data_size,
            self.dram_stack,
            self.dram_stack_size,
            self.output_buff,
            self.output_buff_size,
            self.data_ptr,
            self.data_size,
            self.yield_data_ptr,
            self.yield_data_size,
        ];
        for (i, &w) in fields.iter().enumerate() {
            let a = OSTASK_DMEM_OFFSET + i * 4;
            dmem[a..a + 4].copy_from_slice(&w.to_be_bytes());
        }
    }
}

/// Summary returned by clean-room HLE RSP task execution.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct HleResult {
    pub handled: bool,
    pub family: MicrocodeFamily,
    pub commands_processed: u32,
    pub triangles_emitted: u32,
    pub audio_bytes_written: u32,
}

/// Searches `haystack` for ASCII byte pattern `needle` in `no_std`.
fn contains_ascii(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() || needle.len() > haystack.len() {
        return false;
    }
    haystack.windows(needle.len()).any(|w| w == needle)
}

/// Detects the microcode family of an `OSTask` by task type and standard ASCII ABI signature
/// inside `ucode_data` (zero proprietary ROMs or game hashes).
pub fn detect_microcode_family<M: RcpMemory>(task: &OsTask, mem: &M) -> MicrocodeFamily {
    if task.task_type == task_type::AUDIO {
        return MicrocodeFamily::AspAudio;
    }
    if task.task_type != task_type::GFX {
        return MicrocodeFamily::Unknown;
    }
    let scan_len = (task.ucode_data_size as usize).clamp(64, 2048);
    let mut buf = alloc::vec![0u8; scan_len];
    mem.read_slice(task.ucode_data & RDRAM_ADDR_MASK, &mut buf);

    if contains_ascii(&buf, b"S2DEX") {
        MicrocodeFamily::S2dex
    } else if contains_ascii(&buf, b"F3DEX2")
        || contains_ascii(&buf, b"F3DZEX")
        || contains_ascii(&buf, b"F3DLX2")
        || contains_ascii(&buf, b"L3DEX2")
    {
        MicrocodeFamily::F3dex2
    } else if contains_ascii(&buf, b"F3DEX")
        || contains_ascii(&buf, b"F3DLX")
        || contains_ascii(&buf, b"F3DLP")
    {
        MicrocodeFamily::F3dex
    } else if contains_ascii(&buf, b"Fast3D") || contains_ascii(&buf, b"F3D") {
        MicrocodeFamily::Fast3D
    } else {
        MicrocodeFamily::Unknown
    }
}

/// Executes an HLE RSP task when `rsp.mode == RspMode::Hle`.
///
/// If the task microcode is recognized (`Fast3D`, `F3DEX`, `F3DEX2`, `S2DEX`, `AspAudio`),
/// executes the task cleanly, halts the RSP (`HALT | BROKE`), and raises SP IRQ if enabled.
/// Returns `HleResult { handled: false, .. }` for unknown/custom microcodes so the caller
/// falls back seamlessly to cycle-accurate LLE RSP execution.
pub fn try_execute_hle_task<M: RcpMemory>(
    rsp: &mut Rsp,
    rdp: &mut Rdp,
    mem: &mut M,
    frame: &mut RdpFrame,
    override_family: Option<MicrocodeFamily>,
) -> HleResult {
    let task = OsTask::from_dmem(&rsp.dmem);
    let family = override_family.unwrap_or_else(|| detect_microcode_family(&task, mem));

    let res = match family {
        MicrocodeFamily::Fast3D
        | MicrocodeFamily::F3dex
        | MicrocodeFamily::F3dex2
        | MicrocodeFamily::S2dex => execute_gfx_hle(&task, family, rdp, mem, frame),
        MicrocodeFamily::AspAudio => execute_asp_audio(&task, rsp, mem),
        MicrocodeFamily::Unknown => {
            return HleResult {
                handled: false,
                family: MicrocodeFamily::Unknown,
                ..HleResult::default()
            };
        }
    };

    // Standard HLE task completion mirrors RSP `BREAK` + `SIG2` (task done).
    rsp.status |= sp_status::HALT | sp_status::BROKE | sp_status::SIG2;
    if (rsp.status & sp_status::INTR_ON_BREAK) != 0 {
        rsp.sp_irq_pending = true;
    }
    res
}

// ============================================================================
// Graphics HLE (Fast3D / F3DEX / F3DEX2 / S2DEX)
// ============================================================================

/// 4×4 identity matrix (row-major).
const MAT4_IDENT: [[f32; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

/// Cached transformed HLE vertex.
#[derive(Copy, Clone, Debug, Default)]
struct HleVertex {
    clip: [f32; 4],
    color: [f32; 4],
    uv: [f32; 2],
    fog: f32,
}

/// Directional/ambient light entry for HLE vertex lighting.
#[derive(Copy, Clone, Debug)]
struct HleLight {
    color: [f32; 3],
    dir: [f32; 3],
}

impl Default for HleLight {
    fn default() -> Self {
        Self {
            color: [1.0, 1.0, 1.0],
            dir: [0.0, 0.0, 1.0],
        }
    }
}

/// S2DEX 2D affine matrix (`uObjMtx`).
#[derive(Copy, Clone, Debug)]
struct S2dexMatrix {
    a: f32,
    b: f32,
    c: f32,
    d: f32,
    x: f32,
    y: f32,
    base_scale_x: f32,
    base_scale_y: f32,
}

impl Default for S2dexMatrix {
    fn default() -> Self {
        Self {
            a: 1.0,
            b: 0.0,
            c: 0.0,
            d: 1.0,
            x: 0.0,
            y: 0.0,
            base_scale_x: 1.0,
            base_scale_y: 1.0,
        }
    }
}

/// Active HLE graphics execution context for one display-list task.
struct GfxHleState {
    family: MicrocodeFamily,
    segments: [u32; 16],
    mv_stack: Vec<[[f32; 4]; 4]>,
    proj: [[f32; 4]; 4],
    mvp: [[f32; 4]; 4],
    vtx_cache: [HleVertex; 64],
    geom_mode: u32,
    tex_enable: bool,
    tex_tile: u8,
    tex_scale_s: f32,
    tex_scale_t: f32,
    fog_mult: f32,
    fog_offset: f32,
    num_lights: usize,
    lights: [HleLight; 8],
    ambient: [f32; 3],
    rdp_half1: u32,
    rdp_half2: u32,
    s2dex_mtx: S2dexMatrix,
    vp_scale: [f32; 3],
    vp_trans: [f32; 3],
    commands_processed: u32,
    triangles_emitted: u32,
}

impl GfxHleState {
    fn new(family: MicrocodeFamily) -> Self {
        let mut mv_stack = Vec::with_capacity(16);
        mv_stack.push(MAT4_IDENT);
        Self {
            family,
            segments: [0u32; 16],
            mv_stack,
            proj: MAT4_IDENT,
            mvp: MAT4_IDENT,
            vtx_cache: [HleVertex::default(); 64],
            geom_mode: 0x0000_0004, // G_SHADE default
            tex_enable: false,
            tex_tile: 0,
            tex_scale_s: 1.0,
            tex_scale_t: 1.0,
            fog_mult: 0.0,
            fog_offset: 0.0,
            num_lights: 0,
            lights: [HleLight::default(); 8],
            ambient: [0.25, 0.25, 0.25],
            rdp_half1: 0,
            rdp_half2: 0,
            s2dex_mtx: S2dexMatrix::default(),
            vp_scale: [160.0, 120.0, 511.0],
            vp_trans: [160.0, 120.0, 511.0],
            commands_processed: 0,
            triangles_emitted: 0,
        }
    }

    #[inline]
    fn resolve_seg(&self, addr: u32) -> u32 {
        let seg = ((addr >> 24) & 0xF) as usize;
        self.segments[seg].wrapping_add(addr & 0x00FF_FFFF) & RDRAM_ADDR_MASK
    }

    fn recompute_mvp(&mut self) {
        let mv = *self.mv_stack.last().unwrap_or(&MAT4_IDENT);
        self.mvp = mat4_mul(&mv, &self.proj);
    }

    fn read_n64_matrix<M: RcpMemory>(&self, mem: &M, seg_addr: u32) -> [[f32; 4]; 4] {
        let base = self.resolve_seg(seg_addr);
        let mut m = [[0.0f32; 4]; 4];
        for (r, row) in m.iter_mut().enumerate() {
            for (c, cell) in row.iter_mut().enumerate() {
                let idx = (r * 4 + c) * 2;
                let int_part = mem.read_u16_be(base.wrapping_add(idx as u32)) as i16 as i32;
                let frac_part = mem.read_u16_be(base.wrapping_add((32 + idx) as u32)) as i32;
                let fixed = (int_part << 16) | frac_part;
                *cell = (fixed as f32) / 65536.0;
            }
        }
        m
    }

    fn handle_mtx<M: RcpMemory>(&mut self, mem: &M, flags: u8, seg_addr: u32, is_f3dex2: bool) {
        let mat = self.read_n64_matrix(mem, seg_addr);
        let (is_proj, is_load, is_push) = if is_f3dex2 {
            (
                (flags & 0x04) != 0,
                (flags & 0x02) != 0,
                (flags & 0x01) == 0,
            )
        } else {
            (
                (flags & 0x01) != 0,
                (flags & 0x02) != 0,
                (flags & 0x04) != 0,
            )
        };
        if is_proj {
            self.proj = if is_load {
                mat
            } else {
                mat4_mul(&mat, &self.proj)
            };
        } else {
            let cur = *self.mv_stack.last().unwrap_or(&MAT4_IDENT);
            let next = if is_load { mat } else { mat4_mul(&mat, &cur) };
            if is_push && self.mv_stack.len() < 18 {
                self.mv_stack.push(next);
            } else if let Some(top) = self.mv_stack.last_mut() {
                *top = next;
            } else {
                self.mv_stack.push(next);
            }
        }
        self.recompute_mvp();
    }

    fn handle_pop_mtx(&mut self, count: usize) {
        for _ in 0..count {
            if self.mv_stack.len() > 1 {
                self.mv_stack.pop();
            }
        }
        self.recompute_mvp();
    }

    fn handle_vtx<M: RcpMemory>(&mut self, mem: &M, seg_addr: u32, count: usize, v0: usize, rdp: &Rdp) {
        let base = self.resolve_seg(seg_addr);
        let lighting = (self.geom_mode & 0x0002_0000) != 0;
        let fog_en = (self.geom_mode & 0x0001_0000) != 0;
        let tile = &rdp.tiles[(self.tex_tile & 7) as usize];
        let tw = (tile.width_texels() as f32).max(1.0);
        let th = (tile.height_texels() as f32).max(1.0);
        let mv = *self.mv_stack.last().unwrap_or(&MAT4_IDENT);

        for i in 0..count {
            let dst = (v0 + i) & 63;
            let a = base.wrapping_add((i * 16) as u32);
            let x = mem.read_u16_be(a) as i16 as f32;
            let y = mem.read_u16_be(a.wrapping_add(2)) as i16 as f32;
            let z = mem.read_u16_be(a.wrapping_add(4)) as i16 as f32;
            let s_raw = mem.read_u16_be(a.wrapping_add(8)) as i16 as f32;
            let t_raw = mem.read_u16_be(a.wrapping_add(10)) as i16 as f32;
            let c0 = mem.read_u8(a.wrapping_add(12));
            let c1 = mem.read_u8(a.wrapping_add(13));
            let c2 = mem.read_u8(a.wrapping_add(14));
            let c3 = mem.read_u8(a.wrapping_add(15));

            // Row-vector multiply [x, y, z, 1] * MVP (N64 convention).
            let cx = x * self.mvp[0][0] + y * self.mvp[1][0] + z * self.mvp[2][0] + self.mvp[3][0];
            let cy = x * self.mvp[0][1] + y * self.mvp[1][1] + z * self.mvp[2][1] + self.mvp[3][1];
            let cz = x * self.mvp[0][2] + y * self.mvp[1][2] + z * self.mvp[2][2] + self.mvp[3][2];
            let cw = x * self.mvp[0][3] + y * self.mvp[1][3] + z * self.mvp[2][3] + self.mvp[3][3];

            let color = if lighting {
                let nx = (c0 as i8 as f32) / 127.0;
                let ny = (c1 as i8 as f32) / 127.0;
                let nz = (c2 as i8 as f32) / 127.0;
                // Transform normal by upper 3×3 of modelview.
                let tnx = nx * mv[0][0] + ny * mv[1][0] + nz * mv[2][0];
                let tny = nx * mv[0][1] + ny * mv[1][1] + nz * mv[2][1];
                let tnz = nx * mv[0][2] + ny * mv[1][2] + nz * mv[2][2];
                let mut r = self.ambient[0];
                let mut g = self.ambient[1];
                let mut b = self.ambient[2];
                for li in 0..self.num_lights.min(7) {
                    let l = &self.lights[li];
                    let dot = (tnx * l.dir[0] + tny * l.dir[1] + tnz * l.dir[2]).max(0.0);
                    r += l.color[0] * dot;
                    g += l.color[1] * dot;
                    b += l.color[2] * dot;
                }
                [
                    r.clamp(0.0, 1.0),
                    g.clamp(0.0, 1.0),
                    b.clamp(0.0, 1.0),
                    c3 as f32 / 255.0,
                ]
            } else {
                [
                    c0 as f32 / 255.0,
                    c1 as f32 / 255.0,
                    c2 as f32 / 255.0,
                    c3 as f32 / 255.0,
                ]
            };

            let u = (s_raw * self.tex_scale_s / 32.0) / tw;
            let v = (t_raw * self.tex_scale_t / 32.0) / th;
            let fog = if fog_en && cw.abs() > 1e-6 {
                (((cz / cw) * self.fog_mult + self.fog_offset) / 255.0).clamp(0.0, 1.0)
            } else {
                0.0
            };

            self.vtx_cache[dst] = HleVertex {
                clip: [cx, cy, cz, if cw == 0.0 { 1.0 } else { cw }],
                color,
                uv: [u, v],
                fog,
            };
        }
    }

    fn emit_triangle(
        &mut self,
        i0: usize,
        i1: usize,
        i2: usize,
        rdp: &mut Rdp,
        mem: &mut impl RcpMemory,
        frame: &mut RdpFrame,
    ) {
        let v0 = self.vtx_cache[i0 & 63];
        let v1 = self.vtx_cache[i1 & 63];
        let v2 = self.vtx_cache[i2 & 63];

        // Optional face culling in NDC space (`G_CULL_FRONT` / `G_CULL_BACK`).
        let cull_front = (self.geom_mode & 0x0000_0200) != 0
            || (self.family != MicrocodeFamily::F3dex2 && (self.geom_mode & 0x0000_1000) != 0);
        let cull_back = (self.geom_mode & 0x0000_0400) != 0
            || (self.family != MicrocodeFamily::F3dex2 && (self.geom_mode & 0x0000_2000) != 0);
        if cull_front || cull_back {
            let x0 = v0.clip[0] / v0.clip[3];
            let y0 = v0.clip[1] / v0.clip[3];
            let x1 = v1.clip[0] / v1.clip[3];
            let y1 = v1.clip[1] / v1.clip[3];
            let x2 = v2.clip[0] / v2.clip[3];
            let y2 = v2.clip[1] / v2.clip[3];
            let cross = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
            if (cull_back && cross < 0.0) || (cull_front && cross > 0.0) {
                return;
            }
        }

        let lod = rdp.colors.prim_lod_frac as f32 / 255.0;
        let fog_en = (self.geom_mode & 0x0001_0000) != 0;
        let hle_verts = [
            N64RdpVertex {
                pos: v0.clip,
                color: v0.color,
                uv: v0.uv,
                fog_z: [v0.fog, lod],
            },
            N64RdpVertex {
                pos: v1.clip,
                color: v1.color,
                uv: v1.uv,
                fog_z: [v1.fog, lod],
            },
            N64RdpVertex {
                pos: v2.clip,
                color: v2.color,
                uv: v2.uv,
                fog_z: [v2.fog, lod],
            },
        ];

        frame.push_prim_indexed(
            rdp,
            self.tex_enable,
            self.tex_tile,
            fog_en,
            &hle_verts,
            &[0, 1, 2],
        );
        self.triangles_emitted = self.triangles_emitted.wrapping_add(1);

        // Also synthesize an authentic RDP ShadeTriangle command so Compute LLE & SW reference
        // rasterizer remain synchronized even under HLE RSP mode.
        let rdp_tri = self.build_rdp_shade_triangle(v0, v1, v2, rdp);
        rdp.execute_command(&rdp_tri, mem, None);
    }

    /// Converts 3 clip-space HLE vertices into a 12-word RDP `ShadeTriangle` (`0x0C`) command.
    fn build_rdp_shade_triangle(
        &self,
        a: HleVertex,
        b: HleVertex,
        c: HleVertex,
        rdp: &Rdp,
    ) -> [u64; 12] {
        let fb_w = (rdp.color_image.width as f32).max(1.0);
        let fb_h = (rdp.scissor.max_y() as f32).max(240.0);
        let to_scr = |v: HleVertex| -> (f32, f32, [f32; 4]) {
            let inv_w = 1.0 / v.clip[3];
            let sx = (v.clip[0] * inv_w * 0.5 + 0.5) * fb_w;
            let sy = (0.5 - v.clip[1] * inv_w * 0.5) * fb_h;
            (sx, sy, v.color)
        };
        let mut pts = [to_scr(a), to_scr(b), to_scr(c)];
        // Sort by ascending Y (`pts[0].1 <= pts[1].1 <= pts[2].1`).
        if pts[0].1 > pts[1].1 {
            pts.swap(0, 1);
        }
        if pts[1].1 > pts[2].1 {
            pts.swap(1, 2);
        }
        if pts[0].1 > pts[1].1 {
            pts.swap(0, 1);
        }

        let (x0, y0, c0) = pts[0];
        let (x1, y1, _c1) = pts[1];
        let (x2, y2, _c2) = pts[2];

        let dy_hl = (y2 - y0).max(0.25);
        let dy_hm = (y1 - y0).max(0.25);
        let dy_ml = (y2 - y1).max(0.25);

        let dxhdy = (x2 - x0) / dy_hl;
        let dxmdy = (x1 - x0) / dy_hm;
        let dxldy = (x2 - x1) / dy_ml;

        // Major edge is left if midpoint on major edge is left of x1.
        let x_mid_major = x0 + dxhdy * (y1 - y0);
        let lft: u64 = if x_mid_major <= x1 { 1 } else { 0 };

        let to_11_2 = |v: f32| -> u64 { ((v * 4.0) as i32 as u64) & 0x3FFF };
        let to_16_16 = |v: f32| -> u32 { (v * 65536.0) as i32 as u32 };

        let w0 = ((rdp_cmd::SHADE_TRIANGLE as u64) << 56)
            | (lft << 55)
            | ((self.tex_tile as u64 & 7) << 48)
            | (to_11_2(y2) << 32)
            | (to_11_2(y1) << 16)
            | to_11_2(y0);
        let w1 = ((to_16_16(x1) as u64) << 32) | (to_16_16(dxldy) as u64);
        let w2 = ((to_16_16(x0) as u64) << 32) | (to_16_16(dxhdy) as u64);
        let w3 = ((to_16_16(x0) as u64) << 32) | (to_16_16(dxmdy) as u64);

        let r0 = (c0[0] * 255.0).clamp(0.0, 255.0) as u64;
        let g0 = (c0[1] * 255.0).clamp(0.0, 255.0) as u64;
        let b0 = (c0[2] * 255.0).clamp(0.0, 255.0) as u64;
        let a0 = (c0[3] * 255.0).clamp(0.0, 255.0) as u64;
        let w4 = (r0 << 48) | (g0 << 32) | (b0 << 16) | a0;

        [w0, w1, w2, w3, w4, 0, 0, 0, 0, 0, 0, 0]
    }

    fn handle_moveword(&mut self, index: u8, offset: u16, data: u32) {
        match index {
            // G_MW_NUMLIGHT
            0x02 => {
                if self.family == MicrocodeFamily::F3dex2 {
                    self.num_lights = ((data / 24) as usize).min(7);
                } else {
                    self.num_lights = (((data.saturating_sub(0x8000_0000)) / 32) as usize).min(7);
                }
            }
            // G_MW_SEGMENT
            0x06 => {
                let seg = ((offset >> 2) & 0xF) as usize;
                self.segments[seg] = data & RDRAM_ADDR_MASK;
            }
            // G_MW_FOG
            0x08 => {
                self.fog_mult = ((data >> 16) as i16) as f32;
                self.fog_offset = ((data & 0xFFFF) as i16) as f32;
            }
            _ => {}
        }
    }

    fn handle_movemem<M: RcpMemory>(&mut self, mem: &M, index: u8, offset: u8, seg_addr: u32) {
        let base = self.resolve_seg(seg_addr);
        if self.family == MicrocodeFamily::F3dex2 {
            match index {
                // G_MV_VIEWPORT (8)
                8 => {
                    self.vp_scale = [
                        (mem.read_u16_be(base) as i16 as f32) * 0.25,
                        (mem.read_u16_be(base.wrapping_add(2)) as i16 as f32) * 0.25,
                        (mem.read_u16_be(base.wrapping_add(4)) as i16 as f32) * 0.25,
                    ];
                    self.vp_trans = [
                        (mem.read_u16_be(base.wrapping_add(8)) as i16 as f32) * 0.25,
                        (mem.read_u16_be(base.wrapping_add(10)) as i16 as f32) * 0.25,
                        (mem.read_u16_be(base.wrapping_add(12)) as i16 as f32) * 0.25,
                    ];
                }
                // G_MV_LIGHT (10)
                10 => {
                    let light_slot = ((offset as usize).saturating_sub(6)) / 3;
                    let col = [
                        mem.read_u8(base) as f32 / 255.0,
                        mem.read_u8(base.wrapping_add(1)) as f32 / 255.0,
                        mem.read_u8(base.wrapping_add(2)) as f32 / 255.0,
                    ];
                    let dir = [
                        mem.read_u8(base.wrapping_add(8)) as i8 as f32 / 127.0,
                        mem.read_u8(base.wrapping_add(9)) as i8 as f32 / 127.0,
                        mem.read_u8(base.wrapping_add(10)) as i8 as f32 / 127.0,
                    ];
                    if light_slot >= self.num_lights {
                        self.ambient = col;
                    } else if light_slot < 8 {
                        self.lights[light_slot] = HleLight { color: col, dir };
                    }
                }
                _ => {}
            }
        } else {
            match index {
                0x80 => {
                    self.vp_scale = [
                        (mem.read_u16_be(base) as i16 as f32) * 0.25,
                        (mem.read_u16_be(base.wrapping_add(2)) as i16 as f32) * 0.25,
                        (mem.read_u16_be(base.wrapping_add(4)) as i16 as f32) * 0.25,
                    ];
                    self.vp_trans = [
                        (mem.read_u16_be(base.wrapping_add(8)) as i16 as f32) * 0.25,
                        (mem.read_u16_be(base.wrapping_add(10)) as i16 as f32) * 0.25,
                        (mem.read_u16_be(base.wrapping_add(12)) as i16 as f32) * 0.25,
                    ];
                }
                0x86..=0x96 => {
                    let slot = ((index - 0x86) / 2) as usize;
                    let col = [
                        mem.read_u8(base) as f32 / 255.0,
                        mem.read_u8(base.wrapping_add(1)) as f32 / 255.0,
                        mem.read_u8(base.wrapping_add(2)) as f32 / 255.0,
                    ];
                    let dir = [
                        mem.read_u8(base.wrapping_add(8)) as i8 as f32 / 127.0,
                        mem.read_u8(base.wrapping_add(9)) as i8 as f32 / 127.0,
                        mem.read_u8(base.wrapping_add(10)) as i8 as f32 / 127.0,
                    ];
                    if slot >= self.num_lights {
                        self.ambient = col;
                    } else if slot < 8 {
                        self.lights[slot] = HleLight { color: col, dir };
                    }
                }
                _ => {}
            }
        }
    }

    fn handle_s2dex_sprite<M: RcpMemory>(
        &mut self,
        mem: &mut M,
        seg_addr: u32,
        rotated: bool,
        rdp: &mut Rdp,
        frame: &mut RdpFrame,
    ) {
        let base = self.resolve_seg(seg_addr);
        // uObjSprite layout (24 bytes):
        // 0..2 objX (s10.2), 2..4 scaleW (u5.10), 4..6 imageW (u10.5), 6..8 pad
        // 8..10 objY (s10.2), 10..12 scaleH (u5.10), 12..14 imageH (u10.5), 14..16 pad
        let obj_x = (mem.read_u16_be(base) as i16 as f32) * 0.25;
        let scale_w_raw = mem.read_u16_be(base.wrapping_add(2));
        let scale_w = if scale_w_raw == 0 {
            1.0
        } else {
            1024.0 / (scale_w_raw as f32)
        };
        let img_w = (mem.read_u16_be(base.wrapping_add(4)) as f32) / 32.0;
        let obj_y = (mem.read_u16_be(base.wrapping_add(8)) as i16 as f32) * 0.25;
        let scale_h_raw = mem.read_u16_be(base.wrapping_add(10));
        let scale_h = if scale_h_raw == 0 {
            1.0
        } else {
            1024.0 / (scale_h_raw as f32)
        };
        let img_h = (mem.read_u16_be(base.wrapping_add(12)) as f32) / 32.0;

        let w = (img_w * scale_w).max(1.0);
        let h = (img_h * scale_h).max(1.0);
        let fb_w = (rdp.color_image.width as f32).max(1.0);
        let fb_h = (rdp.scissor.max_y() as f32).max(240.0);

        let corners_local = [
            (obj_x, obj_y, 0.0f32, 0.0f32),
            (obj_x + w, obj_y, 1.0, 0.0),
            (obj_x + w, obj_y + h, 1.0, 1.0),
            (obj_x, obj_y + h, 0.0, 1.0),
        ];

        let mut verts = [N64RdpVertex::default(); 4];
        for (i, &(lx, ly, u, v)) in corners_local.iter().enumerate() {
            let (sx, sy) = if rotated {
                let m = &self.s2dex_mtx;
                let rx = lx * m.base_scale_x;
                let ry = ly * m.base_scale_y;
                (m.a * rx + m.b * ry + m.x, m.c * rx + m.d * ry + m.y)
            } else {
                (lx, ly)
            };
            let nx = (sx / fb_w) * 2.0 - 1.0;
            let ny = 1.0 - (sy / fb_h) * 2.0;
            verts[i] = N64RdpVertex {
                pos: [nx, ny, 0.0, 1.0],
                color: [1.0, 1.0, 1.0, 1.0],
                uv: [u, v],
                fog_z: [0.0, rdp.colors.prim_lod_frac as f32 / 255.0],
            };
        }

        frame.push_quad(rdp, true, self.tex_tile, verts);
        self.triangles_emitted = self.triangles_emitted.wrapping_add(2);

        // Emit corresponding RDP TextureRectangle for software reference rasterizer parity.
        let xl = (((obj_x + w) * 4.0).clamp(0.0, 4095.0) as u64) & 0xFFF;
        let yl = (((obj_y + h) * 4.0).clamp(0.0, 4095.0) as u64) & 0xFFF;
        let xh = ((obj_x * 4.0).clamp(0.0, 4095.0) as u64) & 0xFFF;
        let yh = ((obj_y * 4.0).clamp(0.0, 4095.0) as u64) & 0xFFF;
        let dsdx = (scale_w_raw as u64) & 0xFFFF;
        let dtdy = (scale_h_raw as u64) & 0xFFFF;
        let rw0 = ((rdp_cmd::TEXTURE_RECTANGLE as u64) << 56)
            | (xl << 44)
            | (yl << 32)
            | ((self.tex_tile as u64 & 7) << 24)
            | (xh << 12)
            | yh;
        let rw1 = (dsdx << 16) | dtdy;
        rdp.execute_command(&[rw0, rw1], mem, None);
    }

    fn handle_s2dex_bg<M: RcpMemory>(
        &mut self,
        mem: &mut M,
        seg_addr: u32,
        rdp: &mut Rdp,
        frame: &mut RdpFrame,
    ) {
        let base = self.resolve_seg(seg_addr);
        // uObjBg header: frameX (s10.2 @ 0x0C), frameW (u10.2 @ 0x0E), frameY (@ 0x10), frameH (@ 0x12)
        let fx = (mem.read_u16_be(base.wrapping_add(0x0C)) as i16 as f32) * 0.25;
        let fw = ((mem.read_u16_be(base.wrapping_add(0x0E)) as f32) * 0.25).max(1.0);
        let fy = (mem.read_u16_be(base.wrapping_add(0x10)) as i16 as f32) * 0.25;
        let fh = ((mem.read_u16_be(base.wrapping_add(0x12)) as f32) * 0.25).max(1.0);
        let fb_w = (rdp.color_image.width as f32).max(1.0);
        let fb_h = (rdp.scissor.max_y() as f32).max(240.0);

        let nx0 = (fx / fb_w) * 2.0 - 1.0;
        let ny0 = 1.0 - (fy / fb_h) * 2.0;
        let nx1 = ((fx + fw) / fb_w) * 2.0 - 1.0;
        let ny1 = 1.0 - ((fy + fh) / fb_h) * 2.0;
        let lod = rdp.colors.prim_lod_frac as f32 / 255.0;
        let verts = [
            N64RdpVertex {
                pos: [nx0, ny0, 0.0, 1.0],
                color: [1.0, 1.0, 1.0, 1.0],
                uv: [0.0, 0.0],
                fog_z: [0.0, lod],
            },
            N64RdpVertex {
                pos: [nx1, ny0, 0.0, 1.0],
                color: [1.0, 1.0, 1.0, 1.0],
                uv: [1.0, 0.0],
                fog_z: [0.0, lod],
            },
            N64RdpVertex {
                pos: [nx1, ny1, 0.0, 1.0],
                color: [1.0, 1.0, 1.0, 1.0],
                uv: [1.0, 1.0],
                fog_z: [0.0, lod],
            },
            N64RdpVertex {
                pos: [nx0, ny1, 0.0, 1.0],
                color: [1.0, 1.0, 1.0, 1.0],
                uv: [0.0, 1.0],
                fog_z: [0.0, lod],
            },
        ];
        frame.push_quad(rdp, true, self.tex_tile, verts);
        self.triangles_emitted = self.triangles_emitted.wrapping_add(2);
        let _ = mem;
    }

    fn handle_s2dex_load_txtr<M: RcpMemory>(&mut self, mem: &mut M, seg_addr: u32, rdp: &mut Rdp) {
        let base = self.resolve_seg(seg_addr);
        let tx_type = mem.read_u32_be(base);
        let img_addr = self.resolve_seg(mem.read_u32_be(base.wrapping_add(4)));
        let tmem = mem.read_u16_be(base.wrapping_add(8)) & 0x1FF;
        let tsize = mem.read_u16_be(base.wrapping_add(10)) & 0xFFF;
        let tline = mem.read_u16_be(base.wrapping_add(12)) & 0xFFF;

        // Forward SetTextureImage + SetTile + LoadBlock/LoadTlut into RDP.
        let set_timg = ((rdp_cmd::SET_TEXTURE_IMAGE as u64) << 56)
            | (2u64 << 51) // 16-bit default
            | (img_addr as u64);
        rdp.execute_command(&[set_timg], mem, None);

        let set_tile = ((rdp_cmd::SET_TILE as u64) << 56)
            | (2u64 << 51)
            | ((tline as u64 & 0x1FF) << 41)
            | ((tmem as u64) << 32);
        rdp.execute_command(&[set_tile], mem, None);

        if tx_type == 0x0000_0030 {
            // G_OBJLT_TLUT
            let load_tlut = ((rdp_cmd::LOAD_TLUT as u64) << 56) | ((tsize as u64) << 12);
            rdp.execute_command(&[load_tlut], mem, None);
        } else {
            let load_blk = ((rdp_cmd::LOAD_BLOCK as u64) << 56)
                | ((tsize as u64) << 12)
                | (tline as u64);
            rdp.execute_command(&[load_blk], mem, None);
        }
    }
}

/// 4×4 matrix multiplication (`a * b`).
fn mat4_mul(a: &[[f32; 4]; 4], b: &[[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let mut out = [[0.0f32; 4]; 4];
    for r in 0..4 {
        for c in 0..4 {
            out[r][c] = a[r][0] * b[0][c]
                + a[r][1] * b[1][c]
                + a[r][2] * b[2][c]
                + a[r][3] * b[3][c];
        }
    }
    out
}

/// Executes a `Fast3D`, `F3DEX`, `F3DEX2`, or `S2DEX` graphics display list.
fn execute_gfx_hle<M: RcpMemory>(
    task: &OsTask,
    family: MicrocodeFamily,
    rdp: &mut Rdp,
    mem: &mut M,
    frame: &mut RdpFrame,
) -> HleResult {
    let mut st = GfxHleState::new(family);
    let mut dl_stack: Vec<u32> = Vec::with_capacity(18);
    let mut pc = task.data_ptr & RDRAM_ADDR_MASK;
    let is_f3dex2 = family == MicrocodeFamily::F3dex2;

    const MAX_DL_CMDS: u32 = 32_768;
    while st.commands_processed < MAX_DL_CMDS {
        let w0 = mem.read_u32_be(pc);
        let w1 = mem.read_u32_be(pc.wrapping_add(4));
        pc = pc.wrapping_add(8) & RDRAM_ADDR_MASK;
        st.commands_processed += 1;

        let op = (w0 >> 24) as u8;

        // Shared RDP pass-through commands (`0xE4..=0xFF`).
        if op >= 0xE4 {
            match op {
                0xE4 | 0xE5 => {
                    // G_TEXRECT / G_TEXRECTFLIP: followed by two RDPHALF words in Fast3D/F3DEX/F3DEX2.
                    let w2 = mem.read_u32_be(pc);
                    let w3 = mem.read_u32_be(pc.wrapping_add(4));
                    let w4 = mem.read_u32_be(pc.wrapping_add(8));
                    let w5 = mem.read_u32_be(pc.wrapping_add(12));
                    let (s_t, ds_dt) = if (w2 >> 24) as u8 == 0xE1
                        || (w2 >> 24) as u8 == 0xB4
                        || (w2 >> 24) as u8 == 0xB3
                    {
                        pc = pc.wrapping_add(16) & RDRAM_ADDR_MASK;
                        (w3, w5)
                    } else {
                        (st.rdp_half1, st.rdp_half2)
                    };
                    let cmd0 = ((op as u64) << 56)
                        | (((w0 & 0x00FF_FFFF) as u64) << 32)
                        | (w1 as u64);
                    let cmd1 = ((s_t as u64) << 32) | (ds_dt as u64);
                    rdp.execute_command(&[cmd0, cmd1], mem, Some(frame));
                    let _ = w4;
                }
                // Segment-addressed RDP image pointers (`SetTextureImage`, `SetZImage`, `SetColorImage`)
                0xFD..=0xFF => {
                    let phys = st.resolve_seg(w1);
                    let cmd = (((op & 0x3F) as u64) << 56)
                        | (((w0 & 0x00FF_FFFF) as u64) << 32)
                        | (phys as u64);
                    rdp.execute_command(&[cmd], mem, Some(frame));
                }
                // All other direct 64-bit RDP commands (`0xE6..=0xFC`)
                _ => {
                    let cmd = (((op & 0x3F) as u64) << 56)
                        | (((w0 & 0x00FF_FFFF) as u64) << 32)
                        | (w1 as u64);
                    rdp.execute_command(&[cmd], mem, Some(frame));
                }
            }
            continue;
        }

        // Family-specific RSP geometry / sprite opcodes.
        if family == MicrocodeFamily::S2dex {
            match op {
                0x01 | 0x02 => st.handle_s2dex_bg(mem, w1, rdp, frame),
                0x03 | 0xDA => st.handle_s2dex_sprite(mem, w1, false, rdp, frame),
                0x04 => st.handle_s2dex_sprite(mem, w1, true, rdp, frame),
                0x05 => {
                    let b = st.resolve_seg(w1);
                    st.s2dex_mtx = S2dexMatrix {
                        a: (mem.read_u32_be(b) as i32 as f32) / 65536.0,
                        b: (mem.read_u32_be(b.wrapping_add(4)) as i32 as f32) / 65536.0,
                        c: (mem.read_u32_be(b.wrapping_add(8)) as i32 as f32) / 65536.0,
                        d: (mem.read_u32_be(b.wrapping_add(12)) as i32 as f32) / 65536.0,
                        x: (mem.read_u16_be(b.wrapping_add(16)) as i16 as f32) * 0.25,
                        y: (mem.read_u16_be(b.wrapping_add(18)) as i16 as f32) * 0.25,
                        base_scale_x: (mem.read_u16_be(b.wrapping_add(20)) as f32) / 1024.0,
                        base_scale_y: (mem.read_u16_be(b.wrapping_add(22)) as f32) / 1024.0,
                    };
                }
                0xC1 => st.handle_s2dex_load_txtr(mem, w1, rdp),
                0xC2 => {
                    st.handle_s2dex_load_txtr(mem, w1, rdp);
                    st.handle_s2dex_sprite(mem, w1.wrapping_add(24), true, rdp, frame);
                }
                0xC3 | 0xC4 => {
                    st.handle_s2dex_load_txtr(mem, w1, rdp);
                    st.handle_s2dex_sprite(mem, w1.wrapping_add(24), false, rdp, frame);
                }
                0x06 | 0xDE => {
                    let push = ((w0 >> 16) & 0xFF) == 0;
                    if push && dl_stack.len() < 18 {
                        dl_stack.push(pc);
                    }
                    pc = st.resolve_seg(w1);
                }
                0xB8 | 0xDF => {
                    if let Some(ret) = dl_stack.pop() {
                        pc = ret;
                    } else {
                        break;
                    }
                }
                0xBC | 0xDB => {
                    let (idx, off) = if op == 0xDB {
                        (((w0 >> 16) & 0xFF) as u8, (w0 & 0xFFFF) as u16)
                    } else {
                        ((w0 & 0xFF) as u8, ((w0 >> 8) & 0xFFFF) as u16)
                    };
                    st.handle_moveword(idx, off, w1);
                }
                0xB9 | 0xE2 => {
                    let shift = if op == 0xE2 {
                        32u32.saturating_sub(((w0 >> 8) & 0xFF) + ((w0 & 0xFF) + 1))
                    } else {
                        (w0 >> 8) & 0xFF
                    };
                    let len = if op == 0xE2 { (w0 & 0xFF) + 1 } else { w0 & 0xFF };
                    let mask = ((1u64 << len.min(32)) - 1) << shift.min(31);
                    rdp.other_modes.lo = (rdp.other_modes.lo & !(mask as u32)) | w1;
                }
                0xBA | 0xE3 => {
                    let shift = if op == 0xE3 {
                        32u32.saturating_sub(((w0 >> 8) & 0xFF) + ((w0 & 0xFF) + 1))
                    } else {
                        (w0 >> 8) & 0xFF
                    };
                    let len = if op == 0xE3 { (w0 & 0xFF) + 1 } else { w0 & 0xFF };
                    let mask = ((1u64 << len.min(32)) - 1) << shift.min(31);
                    rdp.other_modes.hi = (rdp.other_modes.hi & !(mask as u32)) | (w1 & 0x00FF_FFFF);
                }
                _ => {}
            }
            continue;
        }

        if is_f3dex2 {
            match op {
                // G_VTX
                0x01 => {
                    let n = ((w0 >> 12) & 0xFF) as usize;
                    let v0_end = ((w0 >> 1) & 0x7F) as usize;
                    let v0 = v0_end.saturating_sub(n);
                    st.handle_vtx(mem, w1, n.min(64), v0, rdp);
                }
                // G_TRI1
                0x05 => {
                    let v0 = (((w0 >> 16) & 0xFF) >> 1) as usize;
                    let v1 = (((w0 >> 8) & 0xFF) >> 1) as usize;
                    let v2 = ((w0 & 0xFF) >> 1) as usize;
                    st.emit_triangle(v0, v1, v2, rdp, mem, frame);
                }
                // G_TRI2 / G_QUAD
                0x06 | 0x07 => {
                    let a0 = (((w0 >> 16) & 0xFF) >> 1) as usize;
                    let a1 = (((w0 >> 8) & 0xFF) >> 1) as usize;
                    let a2 = ((w0 & 0xFF) >> 1) as usize;
                    let b0 = (((w1 >> 16) & 0xFF) >> 1) as usize;
                    let b1 = (((w1 >> 8) & 0xFF) >> 1) as usize;
                    let b2 = ((w1 & 0xFF) >> 1) as usize;
                    st.emit_triangle(a0, a1, a2, rdp, mem, frame);
                    st.emit_triangle(b0, b1, b2, rdp, mem, frame);
                }
                // G_TEXTURE
                0xD7 => {
                    st.tex_tile = ((w0 >> 8) & 7) as u8;
                    st.tex_enable = (w0 & 0xFF) != 0;
                    let ss = (w1 >> 16) as u16;
                    let st_v = (w1 & 0xFFFF) as u16;
                    st.tex_scale_s = if ss == 0xFFFF { 1.0 } else { (ss as f32) / 65536.0 };
                    st.tex_scale_t = if st_v == 0xFFFF { 1.0 } else { (st_v as f32) / 65536.0 };
                }
                // G_POPMTX
                0xD8 => {
                    let count = (w1 / 64).max(1) as usize;
                    st.handle_pop_mtx(count);
                }
                // G_GEOMETRYMODE
                0xD9 => {
                    st.geom_mode = (st.geom_mode & (w0 & 0x00FF_FFFF)) | w1;
                }
                // G_MTX
                0xDA => {
                    let flags = (w0 & 0xFF) as u8;
                    st.handle_mtx(mem, flags, w1, true);
                }
                // G_MOVEWORD
                0xDB => {
                    let index = ((w0 >> 16) & 0xFF) as u8;
                    let offset = (w0 & 0xFFFF) as u16;
                    st.handle_moveword(index, offset, w1);
                }
                // G_MOVEMEM
                0xDC => {
                    let index = (w0 & 0xFF) as u8;
                    let offset = ((w0 >> 8) & 0xFF) as u8;
                    st.handle_movemem(mem, index, offset, w1);
                }
                // G_DL
                0xDE => {
                    let push = ((w0 >> 16) & 0xFF) == 0;
                    if push && dl_stack.len() < 18 {
                        dl_stack.push(pc);
                    }
                    pc = st.resolve_seg(w1);
                }
                // G_ENDDL
                0xDF => {
                    if let Some(ret) = dl_stack.pop() {
                        pc = ret;
                    } else {
                        break;
                    }
                }
                // G_RDPHALF_1 / G_RDPHALF_2
                0xE1 => st.rdp_half1 = w1,
                0xF1 => st.rdp_half2 = w1,
                // G_SETOTHERMODE_L
                0xE2 => {
                    let len = (w0 & 0xFF) + 1;
                    let shift = 32u32.saturating_sub(((w0 >> 8) & 0xFF) + len);
                    let mask = (((1u64 << len.min(32)) - 1) << shift.min(31)) as u32;
                    rdp.other_modes.lo = (rdp.other_modes.lo & !mask) | w1;
                }
                // G_SETOTHERMODE_H
                0xE3 => {
                    let len = (w0 & 0xFF) + 1;
                    let shift = 32u32.saturating_sub(((w0 >> 8) & 0xFF) + len);
                    let mask = (((1u64 << len.min(32)) - 1) << shift.min(31)) as u32;
                    rdp.other_modes.hi = (rdp.other_modes.hi & !mask) | (w1 & 0x00FF_FFFF);
                }
                _ => {}
            }
        } else {
            // Fast3D & F3DEX (ABI 1)
            match op {
                // G_MTX
                0x01 => {
                    let flags = ((w0 >> 16) & 0xFF) as u8;
                    st.handle_mtx(mem, flags, w1, false);
                }
                // G_MOVEMEM
                0x03 => {
                    let index = ((w0 >> 16) & 0xFF) as u8;
                    st.handle_movemem(mem, index, 0, w1);
                }
                // G_VTX
                0x04 => {
                    let (v0, n) = if family == MicrocodeFamily::Fast3D {
                        ((((w0 >> 16) & 0xF) as usize), ((((w0 >> 20) & 0xF) + 1) as usize))
                    } else {
                        ((((w0 >> 17) & 0x7F) as usize), (((w0 >> 10) & 0x3F) as usize))
                    };
                    st.handle_vtx(mem, w1, n.min(64), v0, rdp);
                }
                // G_DL
                0x06 => {
                    let push = ((w0 >> 16) & 0xFF) == 0;
                    if push && dl_stack.len() < 18 {
                        dl_stack.push(pc);
                    }
                    pc = st.resolve_seg(w1);
                }
                // G_TRI2 (F3DEX)
                0xB1 => {
                    let a0 = (((w0 >> 16) & 0xFF) >> 1) as usize;
                    let a1 = (((w0 >> 8) & 0xFF) >> 1) as usize;
                    let a2 = ((w0 & 0xFF) >> 1) as usize;
                    let b0 = (((w1 >> 16) & 0xFF) >> 1) as usize;
                    let b1 = (((w1 >> 8) & 0xFF) >> 1) as usize;
                    let b2 = ((w1 & 0xFF) >> 1) as usize;
                    st.emit_triangle(a0, a1, a2, rdp, mem, frame);
                    st.emit_triangle(b0, b1, b2, rdp, mem, frame);
                }
                // G_RDPHALF_2 / G_RDPHALF_1
                0xB3 => st.rdp_half2 = w1,
                0xB4 => st.rdp_half1 = w1,
                // G_QUAD (F3DEX)
                0xB5 => {
                    let v0 = (((w1 >> 24) & 0xFF) >> 1) as usize;
                    let v1 = (((w1 >> 16) & 0xFF) >> 1) as usize;
                    let v2 = (((w1 >> 8) & 0xFF) >> 1) as usize;
                    let v3 = ((w1 & 0xFF) >> 1) as usize;
                    st.emit_triangle(v0, v1, v2, rdp, mem, frame);
                    st.emit_triangle(v0, v2, v3, rdp, mem, frame);
                }
                // G_CLEARGEOMETRYMODE
                0xB6 => st.geom_mode &= !w1,
                // G_SETGEOMETRYMODE
                0xB7 => st.geom_mode |= w1,
                // G_ENDDL
                0xB8 => {
                    if let Some(ret) = dl_stack.pop() {
                        pc = ret;
                    } else {
                        break;
                    }
                }
                // G_SETOTHERMODE_L
                0xB9 => {
                    let shift = (w0 >> 8) & 0xFF;
                    let len = w0 & 0xFF;
                    let mask = (((1u64 << len.min(32)) - 1) << shift.min(31)) as u32;
                    rdp.other_modes.lo = (rdp.other_modes.lo & !mask) | w1;
                }
                // G_SETOTHERMODE_H
                0xBA => {
                    let shift = (w0 >> 8) & 0xFF;
                    let len = w0 & 0xFF;
                    let mask = (((1u64 << len.min(32)) - 1) << shift.min(31)) as u32;
                    rdp.other_modes.hi = (rdp.other_modes.hi & !mask) | (w1 & 0x00FF_FFFF);
                }
                // G_TEXTURE
                0xBB => {
                    st.tex_tile = ((w0 >> 8) & 7) as u8;
                    st.tex_enable = (w0 & 0xFF) != 0;
                    let ss = (w1 >> 16) as u16;
                    let st_v = (w1 & 0xFFFF) as u16;
                    st.tex_scale_s = if ss == 0xFFFF { 1.0 } else { (ss as f32) / 65536.0 };
                    st.tex_scale_t = if st_v == 0xFFFF { 1.0 } else { (st_v as f32) / 65536.0 };
                }
                // G_MOVEWORD
                0xBC => {
                    let index = (w0 & 0xFF) as u8;
                    let offset = ((w0 >> 8) & 0xFFFF) as u16;
                    st.handle_moveword(index, offset, w1);
                }
                // G_POPMTX
                0xBD => st.handle_pop_mtx(1),
                // G_TRI1
                0xBF => {
                    let (v0, v1, v2) = if family == MicrocodeFamily::Fast3D {
                        (
                            (((w1 >> 16) & 0xFF) / 10) as usize,
                            (((w1 >> 8) & 0xFF) / 10) as usize,
                            ((w1 & 0xFF) / 10) as usize,
                        )
                    } else {
                        (
                            (((w1 >> 16) & 0xFF) >> 1) as usize,
                            (((w1 >> 8) & 0xFF) >> 1) as usize,
                            ((w1 & 0xFF) >> 1) as usize,
                        )
                    };
                    st.emit_triangle(v0, v1, v2, rdp, mem, frame);
                }
                _ => {}
            }
        }
    }

    HleResult {
        handled: true,
        family,
        commands_processed: st.commands_processed,
        triangles_emitted: st.triangles_emitted,
        audio_bytes_written: 0,
    }
}

// ============================================================================
// Audio HLE (ASP Audio ABI)
// ============================================================================

/// Persistent ASP audio ABI state (codebook, buffer pointers, envelope volumes).
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct AspAudioState {
    pub segments: [u32; 16],
    pub in_buf: u16,
    pub out_buf: u16,
    pub count: u16,
    pub dry_l: u16,
    pub dry_r: u16,
    pub wet_l: u16,
    pub wet_r: u16,
    pub vol_l: i16,
    pub vol_r: i16,
    pub vol_tgt_l: i16,
    pub vol_tgt_r: i16,
    pub vol_rate_l: i32,
    pub vol_rate_r: i32,
    pub dry_gain: i16,
    pub wet_gain: i16,
    pub loop_addr: u32,
    /// ADPCM predictor codebook (up to 16 predictors × 16 `i16` coefficients = 256 `i16`s).
    pub adpcm_table: Vec<i16>,
}

impl Default for AspAudioState {
    fn default() -> Self {
        Self::new()
    }
}

impl AspAudioState {
    pub fn new() -> Self {
        Self {
            segments: [0u32; 16],
            in_buf: 0,
            out_buf: 0,
            count: 0,
            dry_l: 0,
            dry_r: 0,
            wet_l: 0,
            wet_r: 0,
            vol_l: 0x7FFF,
            vol_r: 0x7FFF,
            vol_tgt_l: 0x7FFF,
            vol_tgt_r: 0x7FFF,
            vol_rate_l: 0,
            vol_rate_r: 0,
            dry_gain: 0x7FFF,
            wet_gain: 0,
            loop_addr: 0,
            adpcm_table: alloc::vec![0i16; 256],
        }
    }

    #[inline]
    fn resolve_seg(&self, addr: u32) -> u32 {
        let seg = ((addr >> 24) & 0xF) as usize;
        self.segments[seg].wrapping_add(addr & 0x00FF_FFFF) & RDRAM_ADDR_MASK
    }
}

/// Executes an `ASP` Audio ABI command list, synthesizing 16-bit big-endian stereo PCM into RDRAM.
fn execute_asp_audio<M: RcpMemory>(task: &OsTask, rsp: &mut Rsp, mem: &mut M) -> HleResult {
    let base = task.data_ptr & RDRAM_ADDR_MASK;
    let num_cmds = (task.data_size / 8).min(4096);
    let mut audio_bytes_written = 0u32;

    for idx in 0..num_cmds {
        let a = base.wrapping_add(idx * 8);
        let w0 = mem.read_u32_be(a);
        let w1 = mem.read_u32_be(a.wrapping_add(4));
        let op = (w0 >> 24) as u8;

        match op {
            // 0x00: A_SPNOOP
            0x00 => {}
            // 0x01: A_ADPCM (VADPCM 4-bit -> 16-bit PCM into DMEM out_buf)
            0x01 => {
                let flags = ((w0 >> 16) & 0xFF) as u8;
                let state_addr = rsp.asp.resolve_seg(w1);
                let mut out_pos = rsp.asp.out_buf as usize & 0xFFF;
                let mut in_pos = rsp.asp.in_buf as usize & 0xFFF;
                let mut rem = rsp.asp.count as i32;

                let mut prev = [0i16; 16];
                if (flags & 0x01) == 0 {
                    // Load previous 16 samples from state_addr (or loop_addr if flags & 2).
                    let src_state = if (flags & 0x02) != 0 {
                        rsp.asp.loop_addr
                    } else {
                        state_addr
                    };
                    for (i, slot) in prev.iter_mut().enumerate() {
                        *slot = mem.read_u16_be(src_state.wrapping_add((i * 2) as u32)) as i16;
                    }
                }

                let mut last1 = prev[14] as i32;
                let mut last2 = prev[15] as i32;

                while rem > 0 {
                    let header = rsp.dmem[in_pos & 0xFFF];
                    in_pos = (in_pos + 1) & 0xFFF;
                    let scale = 1i32 << ((header >> 4) & 0xF).min(12);
                    let pred = ((header & 0xF) as usize) * 16;

                    let mut nibs = [0i32; 16];
                    for b in 0..8 {
                        let byte = rsp.dmem[in_pos & 0xFFF];
                        in_pos = (in_pos + 1) & 0xFFF;
                        let hi = ((byte as i8) >> 4) as i32;
                        let lo = (((byte << 4) as i8) >> 4) as i32;
                        nibs[b * 2] = hi * scale;
                        nibs[b * 2 + 1] = lo * scale;
                    }

                    // Two 8-sample sub-frames using N64 VADPCM order-2 predictor basis.
                    for sub in 0..2 {
                        let base_s = sub * 8;
                        let mut sub_out = [0i32; 8];
                        for i in 0..8 {
                            let c1 = rsp
                                .asp
                                .adpcm_table
                                .get(pred + i)
                                .copied()
                                .unwrap_or(0) as i32;
                            let c2 = rsp
                                .asp
                                .adpcm_table
                                .get(pred + 8 + i)
                                .copied()
                                .unwrap_or(0) as i32;
                            let mut acc = (c1 * last1 + c2 * last2) + (nibs[base_s + i] << 11);
                            for j in 0..i {
                                let cj = rsp
                                    .asp
                                    .adpcm_table
                                    .get(pred + 8 + (i - 1 - j))
                                    .copied()
                                    .unwrap_or(0) as i32;
                                acc += cj * nibs[base_s + j];
                            }
                            let s = (acc >> 11).clamp(-32768, 32767);
                            sub_out[i] = s;
                            rsp.write_dmem_u16(out_pos, s as i16 as u16);
                            out_pos = (out_pos + 2) & 0xFFF;
                        }
                        last1 = sub_out[6];
                        last2 = sub_out[7];
                        for k in 0..8 {
                            prev[base_s + k] = sub_out[k] as i16;
                        }
                    }
                    rem -= 32;
                }

                // Persist last 16 samples back to state_addr in RDRAM.
                for (i, &s) in prev.iter().enumerate() {
                    mem.write_u16_be(state_addr.wrapping_add((i * 2) as u32), s as u16);
                }
            }
            // 0x02: A_CLEARBUFF
            0x02 => {
                let dst = (w0 & 0xFFFF) as usize & 0xFFF;
                let len = (w1 & 0xFFFF) as usize;
                for i in 0..len.min(4096) {
                    rsp.dmem[(dst + i) & 0xFFF] = 0;
                }
            }
            // 0x03: A_ENVMIXER (envelope-ramped stereo dry+wet mix)
            0x03 => {
                let flags = ((w0 >> 16) & 0xFF) as u8;
                let in_pos = rsp.asp.in_buf as usize & 0xFFF;
                let dl = rsp.asp.dry_l as usize & 0xFFF;
                let dr = rsp.asp.dry_r as usize & 0xFFF;
                let wl = rsp.asp.wet_l as usize & 0xFFF;
                let wr = rsp.asp.wet_r as usize & 0xFFF;
                let samples = ((rsp.asp.count as usize) / 2).min(2048);
                let mut vl = rsp.asp.vol_l as i32;
                let mut vr = rsp.asp.vol_r as i32;
                let dry_g = rsp.asp.dry_gain as i32;
                let wet_g = rsp.asp.wet_gain as i32;
                let aux_en = (flags & 0x08) != 0;

                for i in 0..samples {
                    let s = rsp.read_dmem_u16(in_pos + i * 2) as i16 as i32;
                    let left_in = (s * vl) >> 15;
                    let right_in = (s * vr) >> 15;

                    let d_l = (rsp.read_dmem_u16(dl + i * 2) as i16 as i32)
                        + ((left_in * dry_g) >> 15);
                    let d_r = (rsp.read_dmem_u16(dr + i * 2) as i16 as i32)
                        + ((right_in * dry_g) >> 15);
                    rsp.write_dmem_u16(dl + i * 2, d_l.clamp(-32768, 32767) as i16 as u16);
                    rsp.write_dmem_u16(dr + i * 2, d_r.clamp(-32768, 32767) as i16 as u16);

                    if aux_en {
                        let w_l = (rsp.read_dmem_u16(wl + i * 2) as i16 as i32)
                            + ((left_in * wet_g) >> 15);
                        let w_r = (rsp.read_dmem_u16(wr + i * 2) as i16 as i32)
                            + ((right_in * wet_g) >> 15);
                        rsp.write_dmem_u16(wl + i * 2, w_l.clamp(-32768, 32767) as i16 as u16);
                        rsp.write_dmem_u16(wr + i * 2, w_r.clamp(-32768, 32767) as i16 as u16);
                    }

                    // Step volume envelope toward target.
                    if rsp.asp.vol_rate_l != 0 {
                        vl = (vl + (rsp.asp.vol_rate_l >> 16)).clamp(0, 0x7FFF);
                    }
                    if rsp.asp.vol_rate_r != 0 {
                        vr = (vr + (rsp.asp.vol_rate_r >> 16)).clamp(0, 0x7FFF);
                    }
                }
                rsp.asp.vol_l = vl as i16;
                rsp.asp.vol_r = vr as i16;
            }
            // 0x04: A_LOADBUFF (RDRAM -> DMEM in_buf)
            0x04 => {
                let src = rsp.asp.resolve_seg(w1);
                let dst = rsp.asp.in_buf as usize & 0xFFF;
                let len = (rsp.asp.count as usize).min(4096);
                for i in 0..len {
                    rsp.dmem[(dst + i) & 0xFFF] = mem.read_u8(src.wrapping_add(i as u32));
                }
            }
            // 0x05: A_RESAMPLE (linear pitch resampling in DMEM)
            0x05 => {
                let flags = ((w0 >> 16) & 0xFF) as u8;
                let pitch = w0 & 0xFFFF; // 1.15 fixed point (0x8000 = 1.0×)
                let state_addr = rsp.asp.resolve_seg(w1);
                let in_pos = rsp.asp.in_buf as usize & 0xFFF;
                let out_pos = rsp.asp.out_buf as usize & 0xFFF;
                let out_samples = ((rsp.asp.count as usize) / 2).min(2048);

                let mut phase: u32 = if (flags & 0x01) != 0 {
                    0
                } else {
                    mem.read_u16_be(state_addr.wrapping_add(8)) as u32
                };
                // Pitch 0x8000 = 1 sample per output sample (15-bit fractional precision).
                let step = pitch << 1;
                for i in 0..out_samples {
                    let idx0 = (phase >> 16) as usize;
                    let frac = (phase & 0xFFFF) as i32;
                    let s0 = rsp.read_dmem_u16(in_pos + idx0 * 2) as i16 as i32;
                    let s1 = rsp.read_dmem_u16(in_pos + (idx0 + 1) * 2) as i16 as i32;
                    let interp = s0 + (((s1 - s0) * frac) >> 16);
                    rsp.write_dmem_u16(out_pos + i * 2, interp.clamp(-32768, 32767) as i16 as u16);
                    phase = phase.wrapping_add(step);
                }
                mem.write_u16_be(state_addr.wrapping_add(8), (phase & 0xFFFF) as u16);
            }
            // 0x06: A_SAVEBUFF (DMEM out_buf -> RDRAM)
            0x06 => {
                let dst = rsp.asp.resolve_seg(w1);
                let src = rsp.asp.out_buf as usize & 0xFFF;
                let len = (rsp.asp.count as usize).min(4096);
                for i in 0..len {
                    mem.write_u8(dst.wrapping_add(i as u32), rsp.dmem[(src + i) & 0xFFF]);
                }
                audio_bytes_written = audio_bytes_written.wrapping_add(len as u32);
            }
            // 0x07: A_SEGMENT
            0x07 => {
                let seg = ((w1 >> 24) & 0xF) as usize;
                rsp.asp.segments[seg] = w1 & RDRAM_ADDR_MASK;
            }
            // 0x08: A_SETBUFF
            0x08 => {
                let flags = ((w0 >> 16) & 0xFF) as u8;
                if (flags & 0x08) != 0 {
                    // Aux buffer pointers (dry_r, wet_l, wet_r)
                    rsp.asp.dry_r = (w0 & 0xFFFF) as u16;
                    rsp.asp.wet_l = ((w1 >> 16) & 0xFFFF) as u16;
                    rsp.asp.wet_r = (w1 & 0xFFFF) as u16;
                } else {
                    rsp.asp.in_buf = (w0 & 0xFFFF) as u16;
                    rsp.asp.out_buf = ((w1 >> 16) & 0xFFFF) as u16;
                    rsp.asp.dry_l = rsp.asp.out_buf;
                    rsp.asp.count = (w1 & 0xFFFF) as u16;
                }
            }
            // 0x09: A_SETVOL
            0x09 => {
                let flags = ((w0 >> 16) & 0xFF) as u8;
                let vol = (w0 & 0xFFFF) as i16;
                let tgt = ((w1 >> 16) & 0xFFFF) as i16;
                let rate = (w1 & 0xFFFF) as i16 as i32;
                if (flags & 0x04) != 0 {
                    // A_AUX: dry/wet gain
                    rsp.asp.dry_gain = vol;
                    rsp.asp.wet_gain = tgt;
                } else if (flags & 0x02) != 0 {
                    // Left channel
                    rsp.asp.vol_l = vol;
                    rsp.asp.vol_tgt_l = tgt;
                    rsp.asp.vol_rate_l = rate << 16;
                } else {
                    // Right channel
                    rsp.asp.vol_r = vol;
                    rsp.asp.vol_tgt_r = tgt;
                    rsp.asp.vol_rate_r = rate << 16;
                }
            }
            // 0x0A: A_DMEMMOVE
            0x0A => {
                let src = (w0 & 0xFFFF) as usize & 0xFFF;
                let dst = ((w1 >> 16) & 0xFFFF) as usize & 0xFFF;
                let len = (w1 & 0xFFFF) as usize;
                let mut tmp = alloc::vec![0u8; len.min(4096)];
                for (i, slot) in tmp.iter_mut().enumerate() {
                    *slot = rsp.dmem[(src + i) & 0xFFF];
                }
                for (i, &b) in tmp.iter().enumerate() {
                    rsp.dmem[(dst + i) & 0xFFF] = b;
                }
            }
            // 0x0B: A_LOADADPCM
            0x0B => {
                let count_bytes = ((w0 & 0xFFFF) as usize).min(512);
                let src = rsp.asp.resolve_seg(w1);
                let entries = count_bytes / 2;
                if rsp.asp.adpcm_table.len() < entries {
                    rsp.asp.adpcm_table.resize(entries, 0);
                }
                for i in 0..entries {
                    rsp.asp.adpcm_table[i] = mem.read_u16_be(src.wrapping_add((i * 2) as u32)) as i16;
                }
            }
            // 0x0C: A_MIXER (scaled add: out[i] += (in[i] * gain) >> 15)
            0x0C => {
                let gain = (w0 & 0xFFFF) as i16 as i32;
                let src = ((w1 >> 16) & 0xFFFF) as usize & 0xFFF;
                let dst = (w1 & 0xFFFF) as usize & 0xFFF;
                let samples = ((rsp.asp.count as usize) / 2).min(2048);
                for i in 0..samples {
                    let s_in = rsp.read_dmem_u16(src + i * 2) as i16 as i32;
                    let s_out = rsp.read_dmem_u16(dst + i * 2) as i16 as i32;
                    let mixed = s_out + ((s_in * gain) >> 15);
                    rsp.write_dmem_u16(dst + i * 2, mixed.clamp(-32768, 32767) as i16 as u16);
                }
            }
            // 0x0D: A_INTERL (interleave mono L/R DMEM buffers -> stereo [L, R] out_buf)
            0x0D => {
                let count_samples = ((w0 & 0xFFFF) as usize / 2).min(1024);
                let left = ((w1 >> 16) & 0xFFFF) as usize & 0xFFF;
                let right = (w1 & 0xFFFF) as usize & 0xFFF;
                let out = rsp.asp.out_buf as usize & 0xFFF;
                let mut tmp = alloc::vec![0u16; count_samples * 2];
                for i in 0..count_samples {
                    tmp[i * 2] = rsp.read_dmem_u16(left + i * 2);
                    tmp[i * 2 + 1] = rsp.read_dmem_u16(right + i * 2);
                }
                for (i, &s) in tmp.iter().enumerate() {
                    rsp.write_dmem_u16(out + i * 2, s);
                }
            }
            // 0x0E: A_POLEF (1-pole IIR filter)
            0x0E => {
                let gain = (w0 & 0xFFFF) as i16 as i32;
                let in_pos = rsp.asp.in_buf as usize & 0xFFF;
                let out_pos = rsp.asp.out_buf as usize & 0xFFF;
                let samples = ((rsp.asp.count as usize) / 2).min(2048);
                let mut prev = 0i32;
                for i in 0..samples {
                    let s = rsp.read_dmem_u16(in_pos + i * 2) as i16 as i32;
                    let y = ((s * gain + prev * (0x7FFF - gain)) >> 15).clamp(-32768, 32767);
                    prev = y;
                    rsp.write_dmem_u16(out_pos + i * 2, y as i16 as u16);
                }
            }
            // 0x0F: A_SETLOOP
            0x0F => {
                rsp.asp.loop_addr = rsp.asp.resolve_seg(w1);
            }
            _ => {}
        }
    }

    HleResult {
        handled: true,
        family: MicrocodeFamily::AspAudio,
        commands_processed: num_cmds,
        triangles_emitted: 0,
        audio_bytes_written,
    }
}
