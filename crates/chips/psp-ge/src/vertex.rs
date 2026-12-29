// SPDX-License-Identifier: MIT
//! Clean-room PSP GE vertex pipeline:
//! - Full `VTYPE` decoder (u8/u16/f32 UV/pos/normal/weights, 5650/5551/4444/8888 colors,
//!   1..=8 skinning weights, 1..=8 morph targets, indexed u8/u16, 2D Through mode)
//! - 8-bone matrix skinning, World/View/Proj transforms, 4-light diffuse+specular lighting,
//!   texture coordinate generation (`UV`, `MATRIX`, `ENV`)
//! - Primitive assembly (`POINTS`, `LINES`, `LINE_STRIP`, `TRIANGLES`, `TRIANGLE_STRIP`,
//!   `TRIANGLE_FAN`, `SPRITES` → 2 triangles), backface culling, and bounding-box frustum test
//! - Bicubic Bezier & Cubic B-Spline surface tessellation (`BEZIER` / `SPLINE`).

use crate::dl::GeMemory;
use crate::emitter::{
    encode_uniform_slot0, pack_attr0_from_state, pack_rgba_u32, BatchTexture, DrawBatch, GeFrame,
    PassClearState, PspGuVertex, VirtualRttTracker, MAX_FRAME_PASS_CLEARS,
};
use crate::regs::{
    GeState, LightKind, LightType, PatchPrimType, PrimType, TexMapMode, TexProjMode,
    PSP_SCREEN_HEIGHT, PSP_SCREEN_WIDTH,
};
use crate::texture::{unpack_4444, unpack_5551, unpack_5650, unpack_8888, TextureCache};

/// Lightweight work counters returned by `execute_prim` / `execute_bezier` / `execute_spline`
/// so the HLE scheduler can charge realistic simulated GE cycles.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct GeDrawMetrics {
    pub vertices: u64,
    pub triangles: u64,
    pub est_pixels: u64,
}

/// Decoded `VTYPE` (`0x12`) vertex layout descriptor with precomputed natural alignments.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct VertexFormat {
    /// Texture coordinate format (`0=none, 1=u8, 2=u16, 3=f32`).
    pub uv_fmt: u8,
    /// Color format (`0=none, 4=5650, 5=5551, 6=4444, 7=8888`).
    pub color_fmt: u8,
    /// Normal format (`0=none, 1=i8, 2=i16, 3=f32`).
    pub normal_fmt: u8,
    /// Position format (`0=none, 1=i8, 2=i16, 3=f32`).
    pub pos_fmt: u8,
    /// Skinning weight format (`0=none, 1=u8, 2=u16, 3=f32`).
    pub weight_fmt: u8,
    /// Index format (`0=none, 1=u8, 2=u16`).
    pub index_fmt: u8,
    /// Skinning weight count (`1..=8`, active when `weight_fmt != 0`).
    pub weight_count: u8,
    /// Morph target count (`1..=8`).
    pub morph_count: u8,
    /// 2D Through mode (bypasses transform/lighting/clip/fog).
    pub through: bool,
    // Precomputed byte offsets within one morph target:
    pub uv_offset: usize,
    pub color_offset: usize,
    pub normal_offset: usize,
    pub pos_offset: usize,
    pub one_vertex_size: usize,
    pub stride: usize,
}

#[inline]
const fn align_up(offset: usize, align: usize) -> usize {
    if align <= 1 {
        offset
    } else {
        (offset + align - 1) & !(align - 1)
    }
}

#[inline]
const fn elem_bytes(fmt: u8) -> usize {
    match fmt & 3 {
        1 => 1,
        2 => 2,
        3 => 4,
        _ => 0,
    }
}

impl VertexFormat {
    /// Decodes a 24-bit PSP GE `VTYPE` command argument.
    pub const fn decode(vtype: u32) -> Self {
        let uv_fmt = (vtype & 0x3) as u8;
        let color_fmt = ((vtype >> 2) & 0x7) as u8;
        let normal_fmt = ((vtype >> 5) & 0x3) as u8;
        let pos_fmt = ((vtype >> 7) & 0x3) as u8;
        let weight_fmt = ((vtype >> 9) & 0x3) as u8;
        let index_fmt = ((vtype >> 11) & 0x3) as u8;
        let weight_count = (((vtype >> 14) & 0x7) as u8) + 1;
        let morph_count = (((vtype >> 18) & 0x7) as u8) + 1;
        let through = ((vtype >> 23) & 1) != 0;

        let mut off = 0usize;
        let mut max_align = 1usize;

        // 1. Skinning weights
        let w_align = elem_bytes(weight_fmt);
        if w_align > 0 {
            if w_align > max_align {
                max_align = w_align;
            }
            off += w_align * (weight_count as usize);
        }

        // 2. Texture coordinates (u, v)
        let uv_align = elem_bytes(uv_fmt);
        let uv_offset = if uv_align > 0 {
            if uv_align > max_align {
                max_align = uv_align;
            }
            let a = align_up(off, uv_align);
            off = a + uv_align * 2;
            a
        } else {
            off
        };

        // 3. Vertex color
        let col_size = match color_fmt {
            4..=6 => 2usize,
            7 => 4usize,
            _ => 0usize,
        };
        let color_offset = if col_size > 0 {
            if col_size > max_align {
                max_align = col_size;
            }
            let a = align_up(off, col_size);
            off = a + col_size;
            a
        } else {
            off
        };

        // 4. Normal (nx, ny, nz)
        let n_align = elem_bytes(normal_fmt);
        let normal_offset = if n_align > 0 {
            if n_align > max_align {
                max_align = n_align;
            }
            let a = align_up(off, n_align);
            off = a + n_align * 3;
            a
        } else {
            off
        };

        // 5. Position (x, y, z)
        let p_align = elem_bytes(pos_fmt);
        let pos_offset = if p_align > 0 {
            if p_align > max_align {
                max_align = p_align;
            }
            let a = align_up(off, p_align);
            off = a + p_align * 3;
            a
        } else {
            off
        };

        let one_vertex_size = align_up(off, max_align);
        let stride = if through {
            one_vertex_size
        } else {
            one_vertex_size * (morph_count as usize)
        };

        Self {
            uv_fmt,
            color_fmt,
            normal_fmt,
            pos_fmt,
            weight_fmt,
            index_fmt,
            weight_count,
            morph_count,
            through,
            uv_offset,
            color_offset,
            normal_offset,
            pos_offset,
            one_vertex_size,
            stride,
        }
    }

    #[inline]
    pub const fn has_color(&self) -> bool {
        self.color_fmt >= 4 && self.color_fmt <= 7
    }

    #[inline]
    pub const fn has_normal(&self) -> bool {
        self.normal_fmt != 0
    }

    #[inline]
    pub const fn has_uv(&self) -> bool {
        self.uv_fmt != 0
    }

    #[inline]
    pub const fn has_weights(&self) -> bool {
        self.weight_fmt != 0
    }
}

/// Decoded raw model-space (or screen-space in Through mode) vertex before T&L.
#[derive(Copy, Clone, Debug, Default)]
pub struct DecodedRawVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub color: [f32; 4],
    pub uv: [f32; 2],
    pub weights: [f32; 8],
    pub has_color: bool,
    pub has_normal: bool,
    pub has_uv: bool,
}

#[inline]
fn read_single_morph_vertex<M: GeMemory>(
    mem: &M,
    addr: u32,
    fmt: &VertexFormat,
) -> DecodedRawVertex {
    let mut v = DecodedRawVertex {
        color: [1.0, 1.0, 1.0, 1.0],
        has_color: fmt.has_color(),
        has_normal: fmt.has_normal(),
        has_uv: fmt.has_uv(),
        ..DecodedRawVertex::default()
    };

    // 1. Skinning weights
    if fmt.weight_fmt != 0 {
        let wc = (fmt.weight_count as usize).min(8);
        for i in 0..wc {
            v.weights[i] = match fmt.weight_fmt {
                1 => mem.read_u8(addr.wrapping_add(i as u32)) as f32 / 128.0,
                2 => mem.read_u16(addr.wrapping_add((i * 2) as u32)) as f32 / 32768.0,
                3 => mem.read_f32(addr.wrapping_add((i * 4) as u32)),
                _ => 0.0,
            };
        }
    }

    // 2. Texture coordinates
    if fmt.uv_fmt != 0 {
        let a = addr.wrapping_add(fmt.uv_offset as u32);
        v.uv = match fmt.uv_fmt {
            1 => {
                let u = mem.read_u8(a) as f32;
                let vv = mem.read_u8(a.wrapping_add(1)) as f32;
                if fmt.through {
                    [u, vv]
                } else {
                    [u / 128.0, vv / 128.0]
                }
            }
            2 => {
                let u = mem.read_u16(a) as f32;
                let vv = mem.read_u16(a.wrapping_add(2)) as f32;
                if fmt.through {
                    [u, vv]
                } else {
                    [u / 32768.0, vv / 32768.0]
                }
            }
            3 => [mem.read_f32(a), mem.read_f32(a.wrapping_add(4))],
            _ => [0.0, 0.0],
        };
    }

    // 3. Color
    if fmt.has_color() {
        let a = addr.wrapping_add(fmt.color_offset as u32);
        let rgba8 = match fmt.color_fmt {
            4 => unpack_5650(mem.read_u16(a)),
            5 => unpack_5551(mem.read_u16(a)),
            6 => unpack_4444(mem.read_u16(a)),
            7 => unpack_8888(mem.read_u32(a)),
            _ => [255, 255, 255, 255],
        };
        v.color = [
            rgba8[0] as f32 / 255.0,
            rgba8[1] as f32 / 255.0,
            rgba8[2] as f32 / 255.0,
            rgba8[3] as f32 / 255.0,
        ];
    }

    // 4. Normal
    if fmt.normal_fmt != 0 {
        let a = addr.wrapping_add(fmt.normal_offset as u32);
        v.normal = match fmt.normal_fmt {
            1 => [
                (mem.read_u8(a) as i8) as f32 / 128.0,
                (mem.read_u8(a.wrapping_add(1)) as i8) as f32 / 128.0,
                (mem.read_u8(a.wrapping_add(2)) as i8) as f32 / 128.0,
            ],
            2 => [
                (mem.read_u16(a) as i16) as f32 / 32768.0,
                (mem.read_u16(a.wrapping_add(2)) as i16) as f32 / 32768.0,
                (mem.read_u16(a.wrapping_add(4)) as i16) as f32 / 32768.0,
            ],
            3 => [
                mem.read_f32(a),
                mem.read_f32(a.wrapping_add(4)),
                mem.read_f32(a.wrapping_add(8)),
            ],
            _ => [0.0, 0.0, 1.0],
        };
    }

    // 5. Position
    if fmt.pos_fmt != 0 {
        let a = addr.wrapping_add(fmt.pos_offset as u32);
        v.pos = match fmt.pos_fmt {
            1 => {
                let x = (mem.read_u8(a) as i8) as f32;
                let y = (mem.read_u8(a.wrapping_add(1)) as i8) as f32;
                let z = if fmt.through {
                    mem.read_u8(a.wrapping_add(2)) as f32
                } else {
                    (mem.read_u8(a.wrapping_add(2)) as i8) as f32
                };
                if fmt.through {
                    [x, y, z]
                } else {
                    [x / 128.0, y / 128.0, z / 128.0]
                }
            }
            2 => {
                let x = (mem.read_u16(a) as i16) as f32;
                let y = (mem.read_u16(a.wrapping_add(2)) as i16) as f32;
                let z = if fmt.through {
                    mem.read_u16(a.wrapping_add(4)) as f32
                } else {
                    (mem.read_u16(a.wrapping_add(4)) as i16) as f32
                };
                if fmt.through {
                    [x, y, z]
                } else {
                    [x / 32768.0, y / 32768.0, z / 32768.0]
                }
            }
            3 => [
                mem.read_f32(a),
                mem.read_f32(a.wrapping_add(4)),
                mem.read_f32(a.wrapping_add(8)),
            ],
            _ => [0.0, 0.0, 0.0],
        };
    }

    v
}

/// Fetches vertex `slot_idx` (resolving optional `u8`/`u16` index buffer and blending morph targets).
pub fn fetch_raw_vertex<M: GeMemory>(
    mem: &M,
    state: &GeState,
    fmt: &VertexFormat,
    slot_idx: usize,
) -> DecodedRawVertex {
    let v_idx: usize = match fmt.index_fmt {
        1 => mem.read_u8(state.iaddr.wrapping_add(slot_idx as u32)) as usize,
        2 => mem.read_u16(state.iaddr.wrapping_add((slot_idx * 2) as u32)) as usize,
        _ => slot_idx,
    };

    let base_addr = state.vaddr.wrapping_add((v_idx * fmt.stride) as u32);
    if fmt.through || fmt.morph_count <= 1 {
        return read_single_morph_vertex(mem, base_addr, fmt);
    }

    let mut acc = DecodedRawVertex {
        has_color: fmt.has_color(),
        has_normal: fmt.has_normal(),
        has_uv: fmt.has_uv(),
        ..DecodedRawVertex::default()
    };
    let mc = (fmt.morph_count as usize).min(8);
    for m in 0..mc {
        let mw = state.morph_weights[m];
        if mw == 0.0 {
            continue;
        }
        let target_addr = base_addr.wrapping_add((m * fmt.one_vertex_size) as u32);
        let mv = read_single_morph_vertex(mem, target_addr, fmt);
        for k in 0..3 {
            acc.pos[k] += mv.pos[k] * mw;
            acc.normal[k] += mv.normal[k] * mw;
        }
        for k in 0..4 {
            acc.color[k] += mv.color[k] * mw;
        }
        acc.uv[0] += mv.uv[0] * mw;
        acc.uv[1] += mv.uv[1] * mw;
        for b in 0..8 {
            acc.weights[b] += mv.weights[b] * mw;
        }
    }
    if !fmt.has_color() {
        acc.color = [1.0, 1.0, 1.0, 1.0];
    }
    acc
}

/// Multiplies a 4×3 column-major affine matrix by a 3D point `(x, y, z, 1)`.
#[inline]
pub fn mul_mat4x3_point(m: &[f32; 12], p: [f32; 3]) -> [f32; 3] {
    [
        m[0] * p[0] + m[3] * p[1] + m[6] * p[2] + m[9],
        m[1] * p[0] + m[4] * p[1] + m[7] * p[2] + m[10],
        m[2] * p[0] + m[5] * p[1] + m[8] * p[2] + m[11],
    ]
}

/// Multiplies the upper 3×3 linear part of a 4×3 column-major matrix by a direction vector.
#[inline]
pub fn mul_mat4x3_vec(m: &[f32; 12], v: [f32; 3]) -> [f32; 3] {
    [
        m[0] * v[0] + m[3] * v[1] + m[6] * v[2],
        m[1] * v[0] + m[4] * v[1] + m[7] * v[2],
        m[2] * v[0] + m[5] * v[1] + m[8] * v[2],
    ]
}

/// Multiplies a 4×4 column-major projection matrix by a 3D view-space point `(x, y, z, 1)`.
#[inline]
pub fn mul_mat4x4_point(m: &[f32; 16], p: [f32; 3]) -> [f32; 4] {
    [
        m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12],
        m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13],
        m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14],
        m[3] * p[0] + m[7] * p[1] + m[11] * p[2] + m[15],
    ]
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let len_sq = dot3(v, v);
    if len_sq <= 1e-12 {
        [0.0, 0.0, 1.0]
    } else {
        let inv = 1.0 / len_sq.sqrt();
        [v[0] * inv, v[1] * inv, v[2] * inv]
    }
}

/// Transforms and lights one decoded vertex into the locked 64-byte [`PspGuVertex`] format.
pub fn transform_and_light_vertex(
    state: &GeState,
    fmt: &VertexFormat,
    raw: &DecodedRawVertex,
) -> PspGuVertex {
    let attr0 = pack_attr0_from_state(state, fmt.through);

    // 2D Through mode: bypass skinning, World/View/Proj, lighting, and fog.
    if fmt.through {
        let vp = state.screen_viewport();
        let vp_w = vp[2].max(1.0);
        let vp_h = vp[3].max(1.0);
        let ndc_x = ((raw.pos[0] - vp[0]) / vp_w) * 2.0 - 1.0;
        let ndc_y = 1.0 - ((raw.pos[1] - vp[1]) / vp_h) * 2.0;
        let z_norm = (raw.pos[2] / 65535.0).clamp(0.0, 1.0);
        let ndc_z = if state.is_reversed_depth() {
            1.0 - z_norm * 2.0
        } else {
            z_norm * 2.0 - 1.0
        };
        let (tw, th) = state.tex_size(0);
        let u = raw.uv[0] / (tw.max(1) as f32);
        let v = raw.uv[1] / (th.max(1) as f32);
        let col = if raw.has_color {
            raw.color
        } else {
            state.mat_ambient
        };

        return PspGuVertex {
            clip_pos: [ndc_x, ndc_y, ndc_z, 1.0],
            color: [
                col[0].clamp(0.0, 1.0),
                col[1].clamp(0.0, 1.0),
                col[2].clamp(0.0, 1.0),
                col[3].clamp(0.0, 1.0),
            ],
            specular: [0.0, 0.0, 0.0, 0.0],
            uv: [u, v],
            attr: [attr0, 0.0],
        };
    }

    // 1. 8-Bone Matrix Skinning
    let (model_pos, model_normal) = if fmt.has_weights() {
        let wc = (fmt.weight_count as usize).min(8);
        let mut p = [0.0f32; 3];
        let mut n = [0.0f32; 3];
        for b in 0..wc {
            let w = raw.weights[b];
            if w == 0.0 {
                continue;
            }
            let bp = mul_mat4x3_point(&state.bone_mtx[b], raw.pos);
            p[0] += bp[0] * w;
            p[1] += bp[1] * w;
            p[2] += bp[2] * w;
            if raw.has_normal {
                let bn = mul_mat4x3_vec(&state.bone_mtx[b], raw.normal);
                n[0] += bn[0] * w;
                n[1] += bn[1] * w;
                n[2] += bn[2] * w;
            }
        }
        (p, n)
    } else {
        (raw.pos, raw.normal)
    };

    // 2. World -> View -> Projection transforms
    let world_pos = mul_mat4x3_point(&state.world_mtx, model_pos);
    let view_pos = mul_mat4x3_point(&state.view_mtx, world_pos);
    let mut clip_pos = mul_mat4x4_point(&state.proj_mtx, view_pos);

    // Honor negative XSCALE / positive YSCALE viewport flips while keeping positive SetViewport dims.
    if state.viewport_scale[0] < 0.0 {
        clip_pos[0] = -clip_pos[0];
    }
    if state.viewport_scale[1] > 0.0 {
        clip_pos[1] = -clip_pos[1];
    }

    let mut world_normal = if raw.has_normal {
        normalize3(mul_mat4x3_vec(&state.world_mtx, model_normal))
    } else {
        [0.0, 0.0, 1.0]
    };
    if state.reverse_normals {
        world_normal = [-world_normal[0], -world_normal[1], -world_normal[2]];
    }

    // 3. Hardware 4-Light Diffuse + Specular Lighting
    let (out_color, out_spec_rgb) = if state.lighting_enable && !state.clear_mode {
        let mat_amb_rgb = if raw.has_color && (state.color_material & 1) != 0 {
            [raw.color[0], raw.color[1], raw.color[2]]
        } else {
            [
                state.mat_ambient[0],
                state.mat_ambient[1],
                state.mat_ambient[2],
            ]
        };
        let mat_amb_a = if raw.has_color && (state.color_material & 1) != 0 {
            raw.color[3]
        } else {
            state.mat_ambient[3]
        };
        let mat_dif_rgb = if raw.has_color && (state.color_material & 2) != 0 {
            [raw.color[0], raw.color[1], raw.color[2]]
        } else {
            state.mat_diffuse
        };
        let mat_spc_rgb = if raw.has_color && (state.color_material & 4) != 0 {
            [raw.color[0], raw.color[1], raw.color[2]]
        } else {
            state.mat_specular
        };

        let mut prim_rgb = [
            state.mat_emissive[0] + mat_amb_rgb[0] * state.ambient_light[0],
            state.mat_emissive[1] + mat_amb_rgb[1] * state.ambient_light[1],
            state.mat_emissive[2] + mat_amb_rgb[2] * state.ambient_light[2],
        ];
        let prim_a = (mat_amb_a * state.ambient_light[3]).clamp(0.0, 1.0);
        let mut spec_rgb = [0.0f32; 3];

        // Camera eye direction in world space (row 2 of upper 3×3 VIEW matrix).
        let eye_dir = normalize3([state.view_mtx[2], state.view_mtx[5], state.view_mtx[8]]);
        let spow = state.specular_power.max(0.0);

        for light in &state.lights {
            if !light.enabled {
                continue;
            }
            let (l_dir, atten) = match light.light_type {
                LightType::Directional => (normalize3(light.pos), 1.0f32),
                LightType::Point | LightType::Spot => {
                    let dv = [
                        light.pos[0] - world_pos[0],
                        light.pos[1] - world_pos[1],
                        light.pos[2] - world_pos[2],
                    ];
                    let dist = dot3(dv, dv).sqrt();
                    let dir = if dist > 1e-6 {
                        [dv[0] / dist, dv[1] / dist, dv[2] / dist]
                    } else {
                        [0.0, 0.0, 1.0]
                    };
                    let denom = light.attenuation[0]
                        + light.attenuation[1] * dist
                        + light.attenuation[2] * dist * dist;
                    let mut a = if denom.abs() > 1e-6 {
                        (1.0 / denom).clamp(0.0, 1.0)
                    } else {
                        1.0
                    };
                    if light.light_type == LightType::Spot {
                        // PSP `sceGuLightSpot` passes direction pointing from target toward light
                        // (same orientation as `dir = normalize(light.pos - world_pos)`).
                        let sdir = normalize3(light.dir);
                        let cos_theta = dot3(dir, sdir);
                        if cos_theta < light.spot_cutoff || cos_theta <= 0.0 {
                            a = 0.0;
                        } else {
                            a *= cos_theta.powf(light.spot_exp.max(0.0));
                        }
                    }
                    (dir, a)
                }
            };

            if atten <= 0.0 {
                continue;
            }

            // Light ambient term
            for c in 0..3 {
                prim_rgb[c] += mat_amb_rgb[c] * light.ambient[c] * atten;
            }

            let ndotl = dot3(world_normal, l_dir).max(0.0);
            if ndotl > 0.0 {
                let diff_factor = if light.kind == LightKind::PoweredDiffuseSpecular {
                    ndotl.powf(spow)
                } else {
                    ndotl
                };
                for c in 0..3 {
                    prim_rgb[c] += mat_dif_rgb[c] * light.diffuse[c] * diff_factor * atten;
                }

                if light.kind != LightKind::Diffuse {
                    let half_vec = normalize3([
                        l_dir[0] + eye_dir[0],
                        l_dir[1] + eye_dir[1],
                        l_dir[2] + eye_dir[2],
                    ]);
                    let ndoth = dot3(world_normal, half_vec).max(0.0);
                    if ndoth > 0.0 {
                        let spec_factor = ndoth.powf(spow);
                        for c in 0..3 {
                            spec_rgb[c] += mat_spc_rgb[c] * light.specular[c] * spec_factor * atten;
                        }
                    }
                }
            }
        }

        if state.separate_specular {
            (
                [
                    prim_rgb[0].clamp(0.0, 1.0),
                    prim_rgb[1].clamp(0.0, 1.0),
                    prim_rgb[2].clamp(0.0, 1.0),
                    prim_a,
                ],
                [
                    spec_rgb[0].clamp(0.0, 1.0),
                    spec_rgb[1].clamp(0.0, 1.0),
                    spec_rgb[2].clamp(0.0, 1.0),
                ],
            )
        } else {
            (
                [
                    (prim_rgb[0] + spec_rgb[0]).clamp(0.0, 1.0),
                    (prim_rgb[1] + spec_rgb[1]).clamp(0.0, 1.0),
                    (prim_rgb[2] + spec_rgb[2]).clamp(0.0, 1.0),
                    prim_a,
                ],
                [0.0, 0.0, 0.0],
            )
        }
    } else {
        let base_col = if raw.has_color {
            raw.color
        } else {
            state.mat_ambient
        };
        (
            [
                base_col[0].clamp(0.0, 1.0),
                base_col[1].clamp(0.0, 1.0),
                base_col[2].clamp(0.0, 1.0),
                base_col[3].clamp(0.0, 1.0),
            ],
            [0.0, 0.0, 0.0],
        )
    };

    // 4. Texture Coordinate Generation (`UV`, `MATRIX`, `ENV`)
    let uv = match state.tex_map_mode {
        TexMapMode::Uv => [
            raw.uv[0] * state.uv_scale[0] + state.uv_offset[0],
            raw.uv[1] * state.uv_scale[1] + state.uv_offset[1],
        ],
        TexMapMode::Matrix => {
            let src = match state.tex_proj_mode {
                TexProjMode::Position => model_pos,
                TexProjMode::Uv => [raw.uv[0], raw.uv[1], 1.0],
                TexProjMode::NormalizedNormal => normalize3(model_normal),
                TexProjMode::Normal => model_normal,
            };
            let t = mul_mat4x3_point(&state.tex_mtx, src);
            if t[2].abs() > 1e-6 && state.tex_proj_mode != TexProjMode::Uv {
                [t[0] / t[2], t[1] / t[2]]
            } else {
                [t[0], t[1]]
            }
        }
        TexMapMode::EnvMap => {
            let c0 = (state.tex_shade_cols[0] as usize) & 3;
            let c1 = (state.tex_shade_cols[1] as usize) & 3;
            let lu = normalize3(state.lights[c0].pos);
            let lv = normalize3(state.lights[c1].pos);
            [
                0.5 * (1.0 + dot3(world_normal, lu)),
                0.5 * (1.0 + dot3(world_normal, lv)),
            ]
        }
    };

    // Eye-space fog depth (`-view_pos.z` for standard right-handed -Z camera).
    let fog_z = -view_pos[2];

    PspGuVertex {
        clip_pos,
        color: out_color,
        specular: [out_spec_rgb[0], out_spec_rgb[1], out_spec_rgb[2], fog_z],
        uv,
        attr: [attr0, 0.0],
    }
}

/// Evaluates the PSP GE `BBOX` (`0x07`) bounding-box frustum visibility test.
/// Returns `true` if the bounding box is potentially visible (not wholly outside any clip plane).
pub fn evaluate_bbox<M: GeMemory>(mem: &M, state: &GeState, count: usize) -> bool {
    if count == 0 {
        return true;
    }
    let fmt = VertexFormat::decode(state.vtype);
    if fmt.pos_fmt == 0 || fmt.stride == 0 {
        return true;
    }
    let mut all_out_mask = 0x3Fu8; // 6 clip planes: -x, +x, -y, +y, -z, +z
    for i in 0..count {
        let raw = fetch_raw_vertex(mem, state, &fmt, i);
        let v = transform_and_light_vertex(state, &fmt, &raw);
        let [x, y, z, w] = v.clip_pos;
        let mut out = 0u8;
        if x < -w {
            out |= 1 << 0;
        }
        if x > w {
            out |= 1 << 1;
        }
        if y < -w {
            out |= 1 << 2;
        }
        if y > w {
            out |= 1 << 3;
        }
        if z < -w {
            out |= 1 << 4;
        }
        if z > w {
            out |= 1 << 5;
        }
        all_out_mask &= out;
        if all_out_mask == 0 {
            return true;
        }
    }
    all_out_mask == 0
}

#[inline]
fn should_cull_triangle(
    state: &GeState,
    fmt: &VertexFormat,
    v0: &PspGuVertex,
    v1: &PspGuVertex,
    v2: &PspGuVertex,
) -> bool {
    if !state.cull_enable || fmt.through || state.clear_mode {
        return false;
    }
    if v0.clip_pos[3] <= 0.0 || v1.clip_pos[3] <= 0.0 || v2.clip_pos[3] <= 0.0 {
        return false;
    }
    let x0 = v0.clip_pos[0] / v0.clip_pos[3];
    let y0 = v0.clip_pos[1] / v0.clip_pos[3];
    let x1 = v1.clip_pos[0] / v1.clip_pos[3];
    let y1 = v1.clip_pos[1] / v1.clip_pos[3];
    let x2 = v2.clip_pos[0] / v2.clip_pos[3];
    let y2 = v2.clip_pos[1] / v2.clip_pos[3];
    let cross = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
    // In NDC (+Y up): cross > 0 is CCW, cross < 0 is CW.
    // PSP `FFACE=0` (`GU_CW`) culls CW (keeps CCW); `FFACE=1` (`GU_CCW`) culls CCW (keeps CW).
    if state.front_face_ccw {
        cross > 0.0
    } else {
        cross < 0.0
    }
}

/// Pushes one triangulated point (1×1 px quad) into `frame`.
fn emit_point_quad(frame: &mut GeFrame, v: PspGuVertex, vp_w: f32, vp_h: f32) {
    let w = if v.clip_pos[3].abs() > 1e-6 {
        v.clip_pos[3]
    } else {
        1.0
    };
    let dx = (1.0 / vp_w.max(1.0)) * w;
    let dy = (1.0 / vp_h.max(1.0)) * w;
    let base = frame.vertices.len() as u32;
    let mut tl = v;
    tl.clip_pos[0] -= dx;
    tl.clip_pos[1] += dy;
    let mut tr = v;
    tr.clip_pos[0] += dx;
    tr.clip_pos[1] += dy;
    let mut br = v;
    br.clip_pos[0] += dx;
    br.clip_pos[1] -= dy;
    let mut bl = v;
    bl.clip_pos[0] -= dx;
    bl.clip_pos[1] -= dy;
    frame.vertices.extend_from_slice(&[tl, tr, br, bl]);
    frame
        .indices
        .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
}

/// Pushes one 1-pixel-wide oriented line quad (2 triangles) into `frame`.
fn emit_line_quad(frame: &mut GeFrame, a: PspGuVertex, b: PspGuVertex, vp_w: f32, vp_h: f32) {
    let wa = if a.clip_pos[3].abs() > 1e-6 {
        a.clip_pos[3]
    } else {
        1.0
    };
    let wb = if b.clip_pos[3].abs() > 1e-6 {
        b.clip_pos[3]
    } else {
        1.0
    };
    let sx0 = (a.clip_pos[0] / wa) * vp_w * 0.5;
    let sy0 = (a.clip_pos[1] / wa) * vp_h * 0.5;
    let sx1 = (b.clip_pos[0] / wb) * vp_w * 0.5;
    let sy1 = (b.clip_pos[1] / wb) * vp_h * 0.5;
    let mut dx = sx1 - sx0;
    let mut dy = sy1 - sy0;
    let len = (dx * dx + dy * dy).sqrt();
    if len < 1e-5 {
        emit_point_quad(frame, a, vp_w, vp_h);
        return;
    }
    dx /= len;
    dy /= len;
    // Perpendicular half-width = 0.5 px in NDC.
    let nx_ndc = -dy / vp_w.max(1.0);
    let ny_ndc = dx / vp_h.max(1.0);

    let mut a0 = a;
    a0.clip_pos[0] += nx_ndc * wa;
    a0.clip_pos[1] += ny_ndc * wa;
    let mut a1 = a;
    a1.clip_pos[0] -= nx_ndc * wa;
    a1.clip_pos[1] -= ny_ndc * wa;
    let mut b0 = b;
    b0.clip_pos[0] += nx_ndc * wb;
    b0.clip_pos[1] += ny_ndc * wb;
    let mut b1 = b;
    b1.clip_pos[0] -= nx_ndc * wb;
    b1.clip_pos[1] -= ny_ndc * wb;

    let base = frame.vertices.len() as u32;
    frame.vertices.extend_from_slice(&[a0, b0, b1, a1]);
    frame
        .indices
        .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
}

/// Expands one PSP `SPRITES` pair `(v0, v1)` into 2 axis-aligned triangles `(tl, tr, br, bl)`.
///
/// Matches PSP GE hardware behavior: color, specular, and depth Z come from `v1`, while
/// `(x0, y0, u0, v0)` and `(x1, y1, u1, v1)` define the opposite rectangle corners.
///
/// For 2D Through-mode nearest-sampled sprites with `|du/dx| > 1` or `|dv/dy| > 1` (e.g. PSP
/// `zbufferfog` reading the high byte of 16-bit EDRAM depth via `T8` with `u0=1, du/dx=2`),
/// PSP GE samples at top-left pixel corners `px` rather than GPU pixel centers `px + 0.5`;
/// shifting UV by `0.5 * (1 - du/dx)` texels aligns pixel-center sampling (`SwRasterizer` and
/// WebGPU/WebGL2) to the exact same texel centers as real PSP hardware.
fn emit_sprite_quad(
    frame: &mut GeFrame,
    v0: PspGuVertex,
    v1: PspGuVertex,
    through_nearest: bool,
    vp_dims: (f32, f32),
    tex_dims: (f32, f32),
) {
    let (vp_w, vp_h) = vp_dims;
    let (tex_w, tex_h) = tex_dims;
    let w1 = if v1.clip_pos[3].abs() > 1e-6 {
        v1.clip_pos[3]
    } else {
        1.0
    };
    let w0 = if v0.clip_pos[3].abs() > 1e-6 {
        v0.clip_pos[3]
    } else {
        1.0
    };
    // Project v0.xy onto v1's homogeneous w so depth and interpolation remain uniform.
    let x0 = (v0.clip_pos[0] / w0) * w1;
    let y0 = (v0.clip_pos[1] / w0) * w1;
    let x1 = v1.clip_pos[0];
    let y1 = v1.clip_pos[1];
    let z = v1.clip_pos[2];

    let mut u0 = v0.uv[0];
    let mut u1 = v1.uv[0];
    let mut tv0 = v0.uv[1];
    let mut tv1 = v1.uv[1];

    if through_nearest && tex_w > 0.0 && tex_h > 0.0 {
        let dx_px = ((x1 - x0) / w1) * (vp_w * 0.5);
        if dx_px.abs() > 1e-3 {
            let du_per_px = ((u1 - u0) * tex_w) / dx_px.abs();
            if du_per_px.abs() > 1.0 + 1e-3 {
                let shift_u = (0.5 * (du_per_px.signum() - du_per_px)) / tex_w;
                u0 += shift_u;
                u1 += shift_u;
            }
        }
        let dy_px = ((y0 - y1) / w1) * (vp_h * 0.5);
        if dy_px.abs() > 1e-3 {
            let dv_per_px = ((tv1 - tv0) * tex_h) / dy_px.abs();
            if dv_per_px.abs() > 1.0 + 1e-3 {
                let shift_v = (0.5 * (dv_per_px.signum() - dv_per_px)) / tex_h;
                tv0 += shift_v;
                tv1 += shift_v;
            }
        }
    }

    let tl = PspGuVertex {
        clip_pos: [x0, y0, z, w1],
        color: v1.color,
        specular: v1.specular,
        uv: [u0, tv0],
        attr: v1.attr,
    };
    let tr = PspGuVertex {
        clip_pos: [x1, y0, z, w1],
        color: v1.color,
        specular: v1.specular,
        uv: [u1, tv0],
        attr: v1.attr,
    };
    let br = PspGuVertex {
        clip_pos: [x1, y1, z, w1],
        color: v1.color,
        specular: v1.specular,
        uv: [u1, tv1],
        attr: v1.attr,
    };
    let bl = PspGuVertex {
        clip_pos: [x0, y1, z, w1],
        color: v1.color,
        specular: v1.specular,
        uv: [u0, tv1],
        attr: v1.attr,
    };

    let base = frame.vertices.len() as u32;
    frame.vertices.extend_from_slice(&[tl, tr, br, bl]);
    frame
        .indices
        .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
}

/// Resolves the active texture binding (Virtual EDRAM RTT or decoded `xxhash64` texture).
fn resolve_batch_texture<M: GeMemory>(
    mem: &M,
    state: &GeState,
    tex_cache: &mut TextureCache,
    rtt_tracker: &VirtualRttTracker,
) -> BatchTexture {
    if !state.texture_enable || state.clear_mode {
        return BatchTexture::None;
    }
    if let Some(rtt_id) = rtt_tracker.find_rtt_for_texture(state.tbp[0]) {
        return BatchTexture::VirtualRtt(rtt_id);
    }
    let hash = tex_cache.decode_and_cache(mem, state);
    BatchTexture::TextureHash(hash)
}

/// Records a finalized [`DrawBatch`] from indices `[first_index..frame.indices.len()]`.
#[allow(clippy::too_many_arguments)]
fn finalize_draw_batch<M: GeMemory>(
    mem: &M,
    state: &GeState,
    frame: &mut GeFrame,
    tex_cache: &mut TextureCache,
    rtt_tracker: &mut VirtualRttTracker,
    internal_scale: u8,
    first_index: u32,
) {
    let index_count = frame.indices.len() as u32 - first_index;
    if index_count == 0 {
        return;
    }
    let scissor = state.screen_scissor();
    let rt_w = (state.region[2].saturating_sub(state.region[0]) + 1).clamp(1, PSP_SCREEN_WIDTH);
    let rt_h = (state.region[3].saturating_sub(state.region[1]) + 1).clamp(1, PSP_SCREEN_HEIGHT);
    let render_target_id =
        rtt_tracker.resolve_render_target(state.fbp, state.fbw, rt_w, rt_h, state.fb_psm);
    let texture = resolve_batch_texture(mem, state, tex_cache, rtt_tracker);
    let effective_depth_func = if state.is_reversed_depth() {
        state.depth_test_func.reverse_depth()
    } else {
        state.depth_test_func
    };

    frame.batches.push(DrawBatch {
        render_target_id,
        first_index,
        index_count,
        viewport: state.screen_viewport(),
        depth_bounds: state.depth_bounds_norm(),
        scissor,
        texture,
        uniform_slot0: encode_uniform_slot0(state, internal_scale),
        clear_mode: state.clear_mode,
        clear_color_enable: state.clear_color_enable,
        clear_alpha_enable: state.clear_alpha_enable,
        clear_depth_enable: state.clear_depth_enable,
        depth_test_enable: state.depth_test_enable,
        depth_test_func: effective_depth_func,
        depth_write_mask: state.depth_write_mask,
        stencil_test_enable: state.stencil_test_enable,
        stencil_test_func: state.stencil_test_func,
        stencil_test_ref: state.stencil_test_ref,
        stencil_test_mask: state.stencil_test_mask,
        stencil_sfail: state.stencil_sfail,
        stencil_zfail: state.stencil_zfail,
        stencil_zpass: state.stencil_zpass,
        alpha_blend_enable: state.alpha_blend_enable,
        blend_op: state.blend_op,
        blend_src_factor: state.blend_src_factor,
        blend_dst_factor: state.blend_dst_factor,
        blend_fix_a: state.blend_fix_a,
        blend_fix_b: state.blend_fix_b,
        color_test_enable: state.color_test_enable,
        color_test_func: state.color_test_func,
        color_test_ref: state.color_test_ref,
        color_test_mask: state.color_test_mask,
        logic_op_enable: state.logic_op_enable,
        logic_op: state.logic_op,
        pixel_mask_rgb: state.pixel_mask_rgb,
        pixel_mask_alpha: state.pixel_mask_alpha,
    });
}

#[inline]
fn estimate_tri_pixels(
    v0: &PspGuVertex,
    v1: &PspGuVertex,
    v2: &PspGuVertex,
    vp_w: f32,
    vp_h: f32,
) -> u64 {
    if v0.clip_pos[3] <= 1e-6 || v1.clip_pos[3] <= 1e-6 || v2.clip_pos[3] <= 1e-6 {
        return 0;
    }
    let x0 = v0.clip_pos[0] / v0.clip_pos[3];
    let y0 = v0.clip_pos[1] / v0.clip_pos[3];
    let x1 = v1.clip_pos[0] / v1.clip_pos[3];
    let y1 = v1.clip_pos[1] / v1.clip_pos[3];
    let x2 = v2.clip_pos[0] / v2.clip_pos[3];
    let y2 = v2.clip_pos[1] / v2.clip_pos[3];
    let cross = ((x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)).abs();
    let max_area = (vp_w * vp_h).max(1.0);
    (cross * max_area * 0.125).min(max_area) as u64
}

#[inline]
fn estimate_sprite_pixels(v0: &PspGuVertex, v1: &PspGuVertex, vp_w: f32, vp_h: f32) -> u64 {
    let w0 = if v0.clip_pos[3].abs() > 1e-6 {
        v0.clip_pos[3]
    } else {
        1.0
    };
    let w1 = if v1.clip_pos[3].abs() > 1e-6 {
        v1.clip_pos[3]
    } else {
        1.0
    };
    let dx = ((v1.clip_pos[0] / w1) - (v0.clip_pos[0] / w0)).abs() * (vp_w * 0.5);
    let dy = ((v1.clip_pos[1] / w1) - (v0.clip_pos[1] / w0)).abs() * (vp_h * 0.5);
    let max_area = (vp_w * vp_h).max(1.0);
    (dx * dy).min(max_area) as u64
}

/// Executes a PSP GE `PRIM` (`0x04`) command, assembling geometry into `frame`.
#[allow(clippy::too_many_arguments)]
pub fn execute_prim<M: GeMemory>(
    mem: &M,
    state: &mut GeState,
    prim: PrimType,
    count: usize,
    frame: &mut GeFrame,
    tex_cache: &mut TextureCache,
    rtt_tracker: &mut VirtualRttTracker,
    internal_scale: u8,
) -> GeDrawMetrics {
    if count == 0 {
        return GeDrawMetrics::default();
    }
    let fmt = VertexFormat::decode(state.vtype);
    if fmt.stride == 0 {
        return GeDrawMetrics::default();
    }

    let (need_verts, need_indices) = match prim {
        PrimType::Points => (count.saturating_mul(4), count.saturating_mul(6)),
        PrimType::Lines | PrimType::Sprites => ((count / 2) * 4, (count / 2) * 6),
        PrimType::LineStrip => (
            count.saturating_sub(1).saturating_mul(4),
            count.saturating_sub(1).saturating_mul(6),
        ),
        PrimType::Triangles => (count, (count / 3) * 3),
        PrimType::TriangleStrip | PrimType::TriangleFan => {
            (count, count.saturating_sub(2).saturating_mul(3))
        }
    };

    // Fast path when frame geometry caps are already saturated (non-clear draws):
    // still advance guest vertex/index pointers and report metrics so timing advances cleanly.
    if !state.clear_mode && !frame.can_append(need_verts, need_indices) {
        match fmt.index_fmt {
            1 => state.iaddr = state.iaddr.wrapping_add(count as u32),
            2 => state.iaddr = state.iaddr.wrapping_add((count * 2) as u32),
            _ => state.vaddr = state.vaddr.wrapping_add((count * fmt.stride) as u32),
        }
        return GeDrawMetrics {
            vertices: count as u64,
            triangles: (need_indices / 3) as u64,
            est_pixels: 0,
        };
    }

    let mut verts = Vec::with_capacity(count);
    for i in 0..count {
        let raw = fetch_raw_vertex(mem, state, &fmt, i);
        verts.push(transform_and_light_vertex(state, &fmt, &raw));
    }

    // Advance VADDR/IADDR for non-indexed/indexed sequential draws (matches PSP hardware).
    match fmt.index_fmt {
        1 => state.iaddr = state.iaddr.wrapping_add(count as u32),
        2 => state.iaddr = state.iaddr.wrapping_add((count * 2) as u32),
        _ => state.vaddr = state.vaddr.wrapping_add((count * fmt.stride) as u32),
    }

    // Track `CLEAR` mode metadata so full-screen clears also populate `BeginPass` clear values.
    if state.clear_mode && !verts.is_empty() {
        let sample = if prim == PrimType::Sprites && verts.len() >= 2 {
            verts[1]
        } else {
            verts[0]
        };
        if state.clear_color_enable {
            state.last_clear_color[0] = sample.color[0];
            state.last_clear_color[1] = sample.color[1];
            state.last_clear_color[2] = sample.color[2];
        }
        if state.clear_alpha_enable {
            state.last_clear_color[3] = sample.color[3];
        }
        if state.clear_depth_enable {
            let z01 =
                ((sample.clip_pos[2] / sample.clip_pos[3].max(1e-6)) * 0.5 + 0.5).clamp(0.0, 1.0);
            state.last_clear_depth = z01;
        }
        // Record full-target pass clear cleanly so `BeginPass` carries hardware clear flags.
        let rt_w = (state.region[2].saturating_sub(state.region[0]) + 1).clamp(1, PSP_SCREEN_WIDTH);
        let rt_h =
            (state.region[3].saturating_sub(state.region[1]) + 1).clamp(1, PSP_SCREEN_HEIGHT);
        let rt_id =
            rtt_tracker.resolve_render_target(state.fbp, state.fbw, rt_w, rt_h, state.fb_psm);
        let scissor = state.screen_scissor();
        let covers_full =
            scissor[0] == 0 && scissor[1] == 0 && scissor[2] >= rt_w && scissor[3] >= rt_h;
        if covers_full {
            let mut cflags = 0u32;
            if state.clear_color_enable || state.clear_alpha_enable {
                cflags |= 1;
            }
            if state.clear_depth_enable {
                cflags |= 2;
            }
            if state.clear_alpha_enable {
                cflags |= 4;
            }
            frame.prune_superseded_before_full_clear(rt_id, cflags);
            if frame.pass_clears.len() < MAX_FRAME_PASS_CLEARS {
                frame.pass_clears.push(PassClearState {
                    render_target_id: rt_id,
                    before_batch: frame.batches.len(),
                    clear_flags: cflags,
                    clear_rgba: pack_rgba_u32(state.last_clear_color),
                    clear_depth: state.last_clear_depth,
                });
            }
            return GeDrawMetrics {
                vertices: count as u64,
                triangles: 2,
                est_pixels: (rt_w as u64) * (rt_h as u64),
            };
        }
        if !frame.can_append(need_verts, need_indices) {
            return GeDrawMetrics {
                vertices: count as u64,
                triangles: (need_indices / 3) as u64,
                est_pixels: (rt_w as u64) * (rt_h as u64),
            };
        }
    }

    let vp = state.screen_viewport();
    let first_index = frame.indices.len() as u32;
    let mut est_pixels = 0u64;

    match prim {
        PrimType::Points => {
            for &v in &verts {
                emit_point_quad(frame, v, vp[2], vp[3]);
                est_pixels = est_pixels.saturating_add(1);
            }
        }
        PrimType::Lines => {
            for pair in verts.chunks_exact(2) {
                emit_line_quad(frame, pair[0], pair[1], vp[2], vp[3]);
                est_pixels = est_pixels.saturating_add(16);
            }
        }
        PrimType::LineStrip => {
            for w in verts.windows(2) {
                emit_line_quad(frame, w[0], w[1], vp[2], vp[3]);
                est_pixels = est_pixels.saturating_add(16);
            }
        }
        PrimType::Triangles => {
            for tri in verts.chunks_exact(3) {
                if !should_cull_triangle(state, &fmt, &tri[0], &tri[1], &tri[2]) {
                    let base = frame.vertices.len() as u32;
                    frame.vertices.extend_from_slice(tri);
                    frame.indices.extend_from_slice(&[base, base + 1, base + 2]);
                    est_pixels = est_pixels.saturating_add(estimate_tri_pixels(
                        &tri[0], &tri[1], &tri[2], vp[2], vp[3],
                    ));
                }
            }
        }
        PrimType::TriangleStrip => {
            if verts.len() >= 3 {
                let base = frame.vertices.len() as u32;
                frame.vertices.extend_from_slice(&verts);
                for i in 0..(verts.len() - 2) {
                    let (i0, i1, i2) = if (i & 1) == 0 {
                        (i, i + 1, i + 2)
                    } else {
                        (i + 1, i, i + 2)
                    };
                    if !should_cull_triangle(state, &fmt, &verts[i0], &verts[i1], &verts[i2]) {
                        frame.indices.extend_from_slice(&[
                            base + i0 as u32,
                            base + i1 as u32,
                            base + i2 as u32,
                        ]);
                        est_pixels = est_pixels.saturating_add(estimate_tri_pixels(
                            &verts[i0], &verts[i1], &verts[i2], vp[2], vp[3],
                        ));
                    }
                }
            }
        }
        PrimType::TriangleFan => {
            if verts.len() >= 3 {
                let base = frame.vertices.len() as u32;
                frame.vertices.extend_from_slice(&verts);
                for i in 1..(verts.len() - 1) {
                    if !should_cull_triangle(state, &fmt, &verts[0], &verts[i], &verts[i + 1]) {
                        frame.indices.extend_from_slice(&[
                            base,
                            base + i as u32,
                            base + (i + 1) as u32,
                        ]);
                        est_pixels = est_pixels.saturating_add(estimate_tri_pixels(
                            &verts[0],
                            &verts[i],
                            &verts[i + 1],
                            vp[2],
                            vp[3],
                        ));
                    }
                }
            }
        }
        PrimType::Sprites => {
            let (tw, th) = state.tex_size(0);
            let through_nearest = fmt.through && state.is_nearest_filter();
            for pair in verts.chunks_exact(2) {
                emit_sprite_quad(
                    frame,
                    pair[0],
                    pair[1],
                    through_nearest,
                    (vp[2], vp[3]),
                    (tw as f32, th as f32),
                );
                est_pixels = est_pixels
                    .saturating_add(estimate_sprite_pixels(&pair[0], &pair[1], vp[2], vp[3]));
            }
        }
    }

    let emitted_tris = ((frame.indices.len() as u32).saturating_sub(first_index) / 3) as u64;
    finalize_draw_batch(
        mem,
        state,
        frame,
        tex_cache,
        rtt_tracker,
        internal_scale,
        first_index,
    );

    GeDrawMetrics {
        vertices: count as u64,
        triangles: emitted_tris,
        est_pixels,
    }
}

#[inline]
fn bernstein3(t: f32) -> ([f32; 4], [f32; 4]) {
    let u = 1.0 - t;
    let b = [u * u * u, 3.0 * t * u * u, 3.0 * t * t * u, t * t * t];
    let db = [
        -3.0 * u * u,
        3.0 * u * u - 6.0 * t * u,
        6.0 * t * u - 3.0 * t * t,
        3.0 * t * t,
    ];
    (b, db)
}

/// Evaluates cubic B-spline basis functions and first derivatives via Cox–de Boor recursion
/// for segment `seg` (`0..(n - 3)`) at local parameter `local_t ∈ [0.0, 1.0]`.
pub fn bspline_cubic_basis(n: usize, edge: u8, seg: usize, local_t: f32) -> ([f32; 4], [f32; 4]) {
    // Construct knot vector of length n + 4 on stack (or small vec for arbitrary n).
    let mut knots = vec![0.0f32; n + 4];
    for (i, k) in knots.iter_mut().enumerate() {
        *k = i as f32;
    }
    if (edge & 1) != 0 {
        // Clamped start: first 4 knots equal 3.0
        for k in knots.iter_mut().take(4) {
            *k = 3.0;
        }
    }
    if (edge & 2) != 0 {
        // Clamped end: last 4 knots equal n as f32
        for k in knots.iter_mut().skip(n) {
            *k = n as f32;
        }
    }

    let u_start = 3.0 + seg as f32;
    let u = u_start + local_t.clamp(0.0, 1.0);
    // Avoid exact right-endpoint degeneracy in half-open interval checks by nudging slightly inward.
    let u_eval = if local_t >= 1.0 {
        (u_start + 1.0) - 1e-6
    } else {
        u
    };

    // Active 4 control points for span `span = seg + 3` are `seg..seg+4`.
    let span = seg + 3;
    let mut n0 = [0.0f32; 4];
    n0[3] = 1.0; // N_{span, 0}(u) = 1

    // Degree 1 -> 2 -> 3
    let mut n1 = [0.0f32; 4];
    for j in 2..=3usize {
        let i = seg + j;
        let left_den = knots[i + 1] - knots[i];
        let right_den = knots[i + 2] - knots[i + 1];
        let a = if left_den > 0.0 && j > 0 {
            ((u_eval - knots[i]) / left_den) * n0[j]
        } else {
            0.0
        };
        let b = if right_den > 0.0 && j + 1 < 4 {
            ((knots[i + 2] - u_eval) / right_den) * n0[j + 1]
        } else {
            0.0
        };
        n1[j] = a + b;
    }

    let mut n2 = [0.0f32; 4];
    for j in 1..=3usize {
        let i = seg + j;
        let left_den = knots[i + 2] - knots[i];
        let right_den = knots[i + 3] - knots[i + 1];
        let a = if left_den > 0.0 {
            ((u_eval - knots[i]) / left_den) * n1[j]
        } else {
            0.0
        };
        let b = if right_den > 0.0 && j + 1 < 4 {
            ((knots[i + 3] - u_eval) / right_den) * n1[j + 1]
        } else {
            0.0
        };
        n2[j] = a + b;
    }

    let mut n3 = [0.0f32; 4];
    let mut dn3 = [0.0f32; 4];
    for j in 0..4usize {
        let i = seg + j;
        let left_den = knots[i + 3] - knots[i];
        let right_den = knots[i + 4] - knots[i + 1];
        let a = if left_den > 0.0 {
            ((u_eval - knots[i]) / left_den) * n2[j]
        } else {
            0.0
        };
        let b = if right_den > 0.0 && j + 1 < 4 {
            ((knots[i + 4] - u_eval) / right_den) * n2[j + 1]
        } else {
            0.0
        };
        n3[j] = a + b;

        let da = if left_den > 0.0 {
            (3.0 / left_den) * n2[j]
        } else {
            0.0
        };
        let db = if right_den > 0.0 && j + 1 < 4 {
            (3.0 / right_den) * n2[j + 1]
        } else {
            0.0
        };
        dn3[j] = da - db;
    }

    let _ = span;
    (n3, dn3)
}

#[allow(clippy::too_many_arguments)]
fn evaluate_surface_grid(
    state: &GeState,
    fmt: &VertexFormat,
    ctrl: &[DecodedRawVertex],
    ucount: usize,
    base_u: usize,
    base_v: usize,
    su: usize,
    sv: usize,
    u_basis_fn: impl Fn(f32) -> ([f32; 4], [f32; 4]),
    v_basis_fn: impl Fn(f32) -> ([f32; 4], [f32; 4]),
    u_tex_range: (f32, f32),
    v_tex_range: (f32, f32),
    frame: &mut GeFrame,
) {
    let cols = su + 1;
    let rows = sv + 1;
    let mut grid = Vec::with_capacity(cols * rows);

    for iv in 0..rows {
        let tv = iv as f32 / sv as f32;
        let (bv, dbv) = v_basis_fn(tv);
        for iu in 0..cols {
            let tu = iu as f32 / su as f32;
            let (bu, dbu) = u_basis_fn(tu);

            let mut pos = [0.0f32; 3];
            let mut du = [0.0f32; 3];
            let mut dv = [0.0f32; 3];
            let mut norm = [0.0f32; 3];
            let mut col = [0.0f32; 4];
            let mut uv = [0.0f32; 2];

            for j in 0..4usize {
                for i in 0..4usize {
                    let cp = &ctrl[(base_v + j) * ucount + (base_u + i)];
                    let w = bu[i] * bv[j];
                    let wu = dbu[i] * bv[j];
                    let wv = bu[i] * dbv[j];
                    for k in 0..3 {
                        pos[k] += cp.pos[k] * w;
                        du[k] += cp.pos[k] * wu;
                        dv[k] += cp.pos[k] * wv;
                        norm[k] += cp.normal[k] * w;
                    }
                    for (dst_c, &src_c) in col.iter_mut().zip(cp.color.iter()) {
                        *dst_c += src_c * w;
                    }
                    uv[0] += cp.uv[0] * w;
                    uv[1] += cp.uv[1] * w;
                }
            }

            let mut analytic_normal = normalize3(cross3(du, dv));
            if state.patch_cull_face {
                analytic_normal = [
                    -analytic_normal[0],
                    -analytic_normal[1],
                    -analytic_normal[2],
                ];
            }

            let sample = DecodedRawVertex {
                pos,
                normal: if fmt.has_normal() {
                    normalize3(norm)
                } else {
                    analytic_normal
                },
                color: if fmt.has_color() {
                    col
                } else {
                    [1.0, 1.0, 1.0, 1.0]
                },
                uv: if fmt.has_uv() {
                    uv
                } else {
                    [
                        u_tex_range.0 + (u_tex_range.1 - u_tex_range.0) * tu,
                        v_tex_range.0 + (v_tex_range.1 - v_tex_range.0) * tv,
                    ]
                },
                weights: [0.0; 8],
                has_color: fmt.has_color(),
                has_normal: true,
                has_uv: true,
            };

            let mut patch_fmt = *fmt;
            patch_fmt.weight_fmt = 0; // control points already evaluated in model space
            grid.push(transform_and_light_vertex(state, &patch_fmt, &sample));
        }
    }

    let vp = state.screen_viewport();
    match state.patch_prim {
        PatchPrimType::Points => {
            for &v in &grid {
                emit_point_quad(frame, v, vp[2], vp[3]);
            }
        }
        PatchPrimType::Lines => {
            for iv in 0..rows {
                for iu in 0..cols {
                    let cur = grid[iv * cols + iu];
                    if iu + 1 < cols {
                        emit_line_quad(frame, cur, grid[iv * cols + iu + 1], vp[2], vp[3]);
                    }
                    if iv + 1 < rows {
                        emit_line_quad(frame, cur, grid[(iv + 1) * cols + iu], vp[2], vp[3]);
                    }
                }
            }
        }
        PatchPrimType::Triangles => {
            let base = frame.vertices.len() as u32;
            frame.vertices.extend_from_slice(&grid);
            for iv in 0..sv {
                for iu in 0..su {
                    let i00 = iv * cols + iu;
                    let i10 = iv * cols + iu + 1;
                    let i01 = (iv + 1) * cols + iu;
                    let i11 = (iv + 1) * cols + iu + 1;
                    let (t0, t1) = if state.patch_cull_face {
                        ((i00, i01, i10), (i10, i01, i11))
                    } else {
                        ((i00, i10, i01), (i10, i11, i01))
                    };
                    if !should_cull_triangle(state, fmt, &grid[t0.0], &grid[t0.1], &grid[t0.2]) {
                        frame.indices.extend_from_slice(&[
                            base + t0.0 as u32,
                            base + t0.1 as u32,
                            base + t0.2 as u32,
                        ]);
                    }
                    if !should_cull_triangle(state, fmt, &grid[t1.0], &grid[t1.1], &grid[t1.2]) {
                        frame.indices.extend_from_slice(&[
                            base + t1.0 as u32,
                            base + t1.1 as u32,
                            base + t1.2 as u32,
                        ]);
                    }
                }
            }
        }
    }
}

/// Tessellates a PSP GE bicubic Bezier surface (`0x05 BEZIER`) into `frame`.
#[allow(clippy::too_many_arguments)]
pub fn execute_bezier<M: GeMemory>(
    mem: &M,
    state: &GeState,
    ucount: usize,
    vcount: usize,
    frame: &mut GeFrame,
    tex_cache: &mut TextureCache,
    rtt_tracker: &mut VirtualRttTracker,
    internal_scale: u8,
) -> GeDrawMetrics {
    if ucount < 4 || vcount < 4 {
        return GeDrawMetrics::default();
    }
    let fmt = VertexFormat::decode(state.vtype);
    if fmt.stride == 0 {
        return GeDrawMetrics::default();
    }
    let patches_u = (ucount - 1) / 3;
    let patches_v = (vcount - 1) / 3;
    let su = (state.patch_div_u as usize).max(1);
    let sv = (state.patch_div_v as usize).max(1);
    let est_verts = patches_u
        .saturating_mul(patches_v)
        .saturating_mul((su + 1).saturating_mul(sv + 1));
    let est_indices = patches_u
        .saturating_mul(patches_v)
        .saturating_mul(su.saturating_mul(sv))
        .saturating_mul(6);
    if !frame.can_append(est_verts, est_indices) {
        return GeDrawMetrics {
            vertices: est_verts as u64,
            triangles: (est_indices / 3) as u64,
            est_pixels: 0,
        };
    }

    let total_ctrl = ucount * vcount;
    let mut ctrl = Vec::with_capacity(total_ctrl);
    for i in 0..total_ctrl {
        ctrl.push(fetch_raw_vertex(mem, state, &fmt, i));
    }

    let first_index = frame.indices.len() as u32;

    for pv in 0..patches_v {
        for pu in 0..patches_u {
            evaluate_surface_grid(
                state,
                &fmt,
                &ctrl,
                ucount,
                pu * 3,
                pv * 3,
                su,
                sv,
                bernstein3,
                bernstein3,
                (
                    pu as f32 / patches_u as f32,
                    (pu + 1) as f32 / patches_u as f32,
                ),
                (
                    pv as f32 / patches_v as f32,
                    (pv + 1) as f32 / patches_v as f32,
                ),
                frame,
            );
        }
    }

    let emitted_tris = ((frame.indices.len() as u32).saturating_sub(first_index) / 3) as u64;
    finalize_draw_batch(
        mem,
        state,
        frame,
        tex_cache,
        rtt_tracker,
        internal_scale,
        first_index,
    );
    GeDrawMetrics {
        vertices: est_verts as u64,
        triangles: emitted_tris,
        est_pixels: 0,
    }
}

/// Tessellates a PSP GE cubic B-Spline surface (`0x06 SPLINE`) into `frame`.
#[allow(clippy::too_many_arguments)]
pub fn execute_spline<M: GeMemory>(
    mem: &M,
    state: &GeState,
    ucount: usize,
    vcount: usize,
    uedge: u8,
    vedge: u8,
    frame: &mut GeFrame,
    tex_cache: &mut TextureCache,
    rtt_tracker: &mut VirtualRttTracker,
    internal_scale: u8,
) -> GeDrawMetrics {
    if ucount < 4 || vcount < 4 {
        return GeDrawMetrics::default();
    }
    let fmt = VertexFormat::decode(state.vtype);
    if fmt.stride == 0 {
        return GeDrawMetrics::default();
    }
    let patches_u = ucount - 3;
    let patches_v = vcount - 3;
    let su = (state.patch_div_u as usize).max(1);
    let sv = (state.patch_div_v as usize).max(1);
    let est_verts = patches_u
        .saturating_mul(patches_v)
        .saturating_mul((su + 1).saturating_mul(sv + 1));
    let est_indices = patches_u
        .saturating_mul(patches_v)
        .saturating_mul(su.saturating_mul(sv))
        .saturating_mul(6);
    if !frame.can_append(est_verts, est_indices) {
        return GeDrawMetrics {
            vertices: est_verts as u64,
            triangles: (est_indices / 3) as u64,
            est_pixels: 0,
        };
    }

    let total_ctrl = ucount * vcount;
    let mut ctrl = Vec::with_capacity(total_ctrl);
    for i in 0..total_ctrl {
        ctrl.push(fetch_raw_vertex(mem, state, &fmt, i));
    }

    let first_index = frame.indices.len() as u32;

    for pv in 0..patches_v {
        for pu in 0..patches_u {
            evaluate_surface_grid(
                state,
                &fmt,
                &ctrl,
                ucount,
                pu,
                pv,
                su,
                sv,
                |tu| bspline_cubic_basis(ucount, uedge, pu, tu),
                |tv| bspline_cubic_basis(vcount, vedge, pv, tv),
                (
                    pu as f32 / patches_u as f32,
                    (pu + 1) as f32 / patches_u as f32,
                ),
                (
                    pv as f32 / patches_v as f32,
                    (pv + 1) as f32 / patches_v as f32,
                ),
                frame,
            );
        }
    }

    let emitted_tris = ((frame.indices.len() as u32).saturating_sub(first_index) / 3) as u64;
    finalize_draw_batch(
        mem,
        state,
        frame,
        tex_cache,
        rtt_tracker,
        internal_scale,
        first_index,
    );
    GeDrawMetrics {
        vertices: est_verts as u64,
        triangles: emitted_tris,
        est_pixels: 0,
    }
}
