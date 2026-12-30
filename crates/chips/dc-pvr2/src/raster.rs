// SPDX-License-Identifier: MIT
//! Deterministic Software Reference PowerVR2 CLX2 Tile/Deferred Rasterizer:
//! - Rasterizes all 5 TA polygon lists (`Opaque`, `PunchThrough`, `OpaqueModifierVolume`,
//!   `TranslucentModifierVolume`, `Translucent`) into RGBA8888 AND packs back into `8 MiB` VRAM.
//! - Per-pixel Order-Independent Transparency (OIT) back-to-front depth sorting by `1/w`.
//! - 2-volume shadow / modifier volume stencil masks (`Include`/`Exclude`, cheap shadow scaling
//!   via `FPU_SHAD_SCALE` AND two-volume alternate colors).
//! - Punch-through alpha testing against `PT_ALPHA_REF`.
//! - 128-entry hardware `FOG_TABLE` + per-vertex fog (`FOG_COL_RAM` / `FOG_COL_VERT`).
//! - Offset / specular RGB addition, point & bilinear texture filtering (`CLAMP`/`FLIP`/`REPEAT`).

use alloc::vec;
use alloc::vec::Vec;

use crate::regs::{
    decode_argb1555, decode_rgb565, encode_argb1555, encode_argb4444, encode_rgb565, FbReadFormat,
    FbWriteFormat, Pvr2Regs,
};
use crate::ta::{ModifierMode, PolygonGlobal, TaModifierTri, TaTriangle, TileAccelerator};
use crate::texture::{dc_tex_flag, CachedDcTexture, DcTextureCache, TextureDescriptor};
use crate::vram::{floor_f32, fract_f32, norm_to_u8, Pvr2Vram, PVR2_VRAM_MASK};

/// Maximum per-pixel translucent OIT layers stored in the software reference rasterizer.
pub const MAX_OIT_LAYERS_PER_PIXEL: usize = 16;

/// One translucent fragment stored per pixel for PowerVR2 Order-Independent Transparency sorting.
#[derive(Copy, Clone, Debug)]
struct OitFragment {
    inv_w: f32,
    color: [f32; 4],
    vol1_color: [f32; 4],
    two_volume: bool,
    shadow: bool,
    src_blend: u8,
    dst_blend: u8,
    submit_order: u32,
    next: u32,
}

const OIT_NULL: u32 = u32::MAX;

/// Deterministic Software Reference PowerVR2 CLX2 Rasterizer.
#[derive(Clone, Debug, Default)]
pub struct SwRasterizer {
    pub width: u16,
    pub height: u16,
    /// Rendered RGBA8888 output (`width * height * 4` bytes).
    pub framebuffer: Vec<u8>,
    /// Linear float color accumulation buffer (`[r, g, b, a]` per pixel).
    color_buf: Vec<[f32; 4]>,
    /// Inside-volume secondary color buffer for two-volume polygons.
    vol1_buf: Vec<[f32; 4]>,
    /// Per-pixel `1/w` depth buffer (`0.0` = farthest, larger = nearer).
    depth_buf: Vec<f32>,
    /// Per-pixel flags (`bit 0 = shadow_affected`, `bit 1 = has_two_volume`).
    px_flags: Vec<u8>,
    /// Global opaque modifier volume mask (`0` = outside, `1` = inside).
    mv_global_mask: Vec<u8>,
    /// Per-volume scratch parity mask.
    mv_local_mask: Vec<u8>,
    /// Head pointer into `oit_pool` per pixel (`OIT_NULL` if empty).
    oit_heads: Vec<u32>,
    /// Fragment count per pixel (capped at `MAX_OIT_LAYERS_PER_PIXEL`).
    oit_counts: Vec<u8>,
    /// Linked-list fragment arena for OIT translucency.
    oit_pool: Vec<OitFragment>,
}

impl SwRasterizer {
    pub fn new() -> Self {
        Self::default()
    }

    fn ensure_size(&mut self, width: u16, height: u16) {
        let pixels = (width as usize) * (height as usize);
        self.width = width;
        self.height = height;
        if self.color_buf.len() != pixels {
            self.framebuffer.resize(pixels * 4, 0);
            self.color_buf.resize(pixels, [0.0; 4]);
            self.vol1_buf.resize(pixels, [0.0; 4]);
            self.depth_buf.resize(pixels, 0.0);
            self.px_flags.resize(pixels, 0);
            self.mv_global_mask.resize(pixels, 0);
            self.mv_local_mask.resize(pixels, 0);
            self.oit_heads.resize(pixels, OIT_NULL);
            self.oit_counts.resize(pixels, 0);
        }
    }

    /// Rasterizes all 5 TA polygon lists into `self.framebuffer` (RGBA8888) and writes the
    /// packed result back into `vram` at `regs.fb_w_sof1`.
    pub fn render_scene(
        &mut self,
        ta: &TileAccelerator,
        regs: &Pvr2Regs,
        vram: &mut Pvr2Vram,
        tex_cache: &mut DcTextureCache,
        modifier_volumes_enabled: bool,
    ) {
        let (width, height) = regs.render_dimensions();
        self.ensure_size(width, height);

        let clear_rgba = regs.border_rgba8888();
        let clear_f = [
            clear_rgba[0] as f32 / 255.0,
            clear_rgba[1] as f32 / 255.0,
            clear_rgba[2] as f32 / 255.0,
            1.0,
        ];
        let clear_depth = regs.backgnd_depth();

        self.color_buf.fill(clear_f);
        self.vol1_buf.fill(clear_f);
        self.depth_buf.fill(clear_depth);
        self.px_flags.fill(0);
        self.mv_global_mask.fill(0);
        self.oit_heads.fill(OIT_NULL);
        self.oit_counts.fill(0);
        self.oit_pool.clear();

        // Pre-decode all referenced textures from VRAM before mutable VRAM writeback.
        let mut op_tex_hashes: Vec<Option<u64>> = Vec::with_capacity(ta.opaque.len());
        for tri in &ta.opaque {
            op_tex_hashes.push(resolve_tri_texture(tri, vram, regs, tex_cache));
        }
        let mut pt_tex_hashes: Vec<Option<u64>> = Vec::with_capacity(ta.punch_through.len());
        for tri in &ta.punch_through {
            pt_tex_hashes.push(resolve_tri_texture(tri, vram, regs, tex_cache));
        }
        let mut tr_tex_hashes: Vec<Option<u64>> = Vec::with_capacity(ta.translucent.len());
        for tri in &ta.translucent {
            tr_tex_hashes.push(resolve_tri_texture(tri, vram, regs, tex_cache));
        }

        // Pass 1: Opaque List (list_type = 0)
        for (tri, &tex_hash) in ta.opaque.iter().zip(op_tex_hashes.iter()) {
            let tex = tex_hash.and_then(|h| tex_cache.get(h));
            self.rasterize_opaque_or_pt(tri, regs, tex, false);
        }

        // Pass 2: Punch-Through List (list_type = 4)
        for (tri, &tex_hash) in ta.punch_through.iter().zip(pt_tex_hashes.iter()) {
            let tex = tex_hash.and_then(|h| tex_cache.get(h));
            self.rasterize_opaque_or_pt(tri, regs, tex, true);
        }

        // Pass 3: Opaque Modifier Volumes (list_type = 1)
        if modifier_volumes_enabled && !ta.opaque_mv.is_empty() {
            self.evaluate_opaque_modifier_volumes(&ta.opaque_mv, regs);
        }

        // Pass 4 & 5: Translucent List (list_type = 2) with Per-Pixel OIT & Translucent MV (3)
        if !ta.translucent.is_empty() {
            for (tri, &tex_hash) in ta.translucent.iter().zip(tr_tex_hashes.iter()) {
                let tex = tex_hash.and_then(|h| tex_cache.get(h));
                self.rasterize_translucent_oit(tri, regs, tex);
            }
            let trans_mvs = if modifier_volumes_enabled {
                ta.translucent_mv.as_slice()
            } else {
                &[]
            };
            self.resolve_oit(regs, trans_mvs);
        }

        // Convert linear color buffer to RGBA8888 output and write back to VRAM.
        for (i, c) in self.color_buf.iter().enumerate() {
            let off = i * 4;
            self.framebuffer[off] = norm_to_u8(c[0]);
            self.framebuffer[off + 1] = norm_to_u8(c[1]);
            self.framebuffer[off + 2] = norm_to_u8(c[2]);
            self.framebuffer[off + 3] = norm_to_u8(c[3]);
        }

        self.write_framebuffer_to_vram(regs, vram);
    }

    fn rasterize_opaque_or_pt(
        &mut self,
        tri: &TaTriangle,
        regs: &Pvr2Regs,
        tex: Option<&CachedDcTexture>,
        is_punch_through: bool,
    ) {
        let g = &tri.global;
        let v0 = &tri.verts[0];
        let v1 = &tri.verts[1];
        let v2 = &tri.verts[2];

        let area = edge_fn(v0.x, v0.y, v1.x, v1.y, v2.x, v2.y);
        if should_cull(area, g.cull_mode()) {
            return;
        }
        let inv_area = 1.0 / area;

        let (min_x, max_x, min_y, max_y) = compute_tri_bounds(
            v0.x,
            v0.y,
            v1.x,
            v1.y,
            v2.x,
            v2.y,
            self.width,
            self.height,
            regs,
            g.user_clip_mode,
            tri.user_clip,
        );
        if min_x >= max_x || min_y >= max_y {
            return;
        }

        let w0_p = v0.inv_w.max(1e-6);
        let w1_p = v1.inv_w.max(1e-6);
        let w2_p = v2.inv_w.max(1e-6);
        let depth_func = g.depth_func();
        let depth_write = g.depth_write();
        let pt_ref = (regs.pt_alpha_ref & 0xFF) as u8;
        let width_usize = self.width as usize;

        for py in min_y..max_y {
            let fy = py as f32 + 0.5;
            for px in min_x..max_x {
                let fx = px as f32 + 0.5;
                if g.user_clip_mode == 3
                    && px >= tri.user_clip.min_x
                    && px < tri.user_clip.max_x
                    && py >= tri.user_clip.min_y
                    && py < tri.user_clip.max_y
                {
                    continue;
                }

                let b0 = edge_fn(v1.x, v1.y, v2.x, v2.y, fx, fy) * inv_area;
                let b1 = edge_fn(v2.x, v2.y, v0.x, v0.y, fx, fy) * inv_area;
                let b2 = 1.0 - b0 - b1;
                if b0 < -1e-5 || b1 < -1e-5 || b2 < -1e-5 {
                    continue;
                }

                let inv_w = (b0 * w0_p + b1 * w1_p + b2 * w2_p).clamp(0.0, 1.0);
                let idx = (py as usize) * width_usize + (px as usize);
                if !depth_compare(depth_func, inv_w, self.depth_buf[idx]) {
                    continue;
                }

                // Perspective-correct interpolation weights
                let p0 = b0 * w0_p;
                let p1 = b1 * w1_p;
                let p2 = b2 * w2_p;
                let inv_p = 1.0 / (p0 + p1 + p2).max(1e-12);
                let k0 = p0 * inv_p;
                let k1 = p1 * inv_p;
                let k2 = p2 * inv_p;

                let shaded = shade_fragment(
                    g,
                    regs,
                    tex,
                    inv_w,
                    interp4(v0.base_color, v1.base_color, v2.base_color, k0, k1, k2),
                    interp4(
                        v0.offset_color,
                        v1.offset_color,
                        v2.offset_color,
                        k0,
                        k1,
                        k2,
                    ),
                    v0.u * k0 + v1.u * k1 + v2.u * k2,
                    v0.v * k0 + v1.v * k1 + v2.v * k2,
                );

                if is_punch_through && norm_to_u8(shaded[3]) < pt_ref {
                    continue;
                }

                self.color_buf[idx] = [shaded[0], shaded[1], shaded[2], 1.0];
                if depth_write {
                    self.depth_buf[idx] = inv_w;
                }
                let mut flags = 0u8;
                if g.shadow {
                    flags |= 1;
                }
                if g.two_volume {
                    flags |= 2;
                    let shaded1 = shade_fragment(
                        g,
                        regs,
                        tex,
                        inv_w,
                        interp4(
                            v0.base_color_1,
                            v1.base_color_1,
                            v2.base_color_1,
                            k0,
                            k1,
                            k2,
                        ),
                        interp4(
                            v0.offset_color_1,
                            v1.offset_color_1,
                            v2.offset_color_1,
                            k0,
                            k1,
                            k2,
                        ),
                        v0.u1 * k0 + v1.u1 * k1 + v2.u1 * k2,
                        v0.v1 * k0 + v1.v1 * k1 + v2.v1 * k2,
                    );
                    self.vol1_buf[idx] = [shaded1[0], shaded1[1], shaded1[2], 1.0];
                }
                self.px_flags[idx] = flags;
            }
        }
    }

    fn evaluate_opaque_modifier_volumes(&mut self, mvs: &[TaModifierTri], regs: &Pvr2Regs) {
        self.mv_global_mask.fill(0);

        let mut i = 0usize;
        while i < mvs.len() {
            let vol_id = mvs[i].volume_id;
            let mut end = i + 1;
            let mut is_exclude = mvs[i].mode == ModifierMode::LastPolygonExclude;
            while end < mvs.len() && mvs[end].volume_id == vol_id {
                if mvs[end].mode == ModifierMode::LastPolygonExclude {
                    is_exclude = true;
                }
                end += 1;
            }

            self.mv_local_mask.fill(0);
            for mv in &mvs[i..end] {
                self.rasterize_mv_parity(mv, regs);
            }

            if is_exclude {
                for (g, &l) in self
                    .mv_global_mask
                    .iter_mut()
                    .zip(self.mv_local_mask.iter())
                {
                    if l != 0 {
                        *g = 0;
                    }
                }
            } else {
                for (g, &l) in self
                    .mv_global_mask
                    .iter_mut()
                    .zip(self.mv_local_mask.iter())
                {
                    if l != 0 {
                        *g = 1;
                    }
                }
            }
            i = end;
        }

        let simple_shadow = regs.simple_shadow_enabled();
        let scale = regs.shadow_scale_f32();
        for idx in 0..self.color_buf.len() {
            if self.mv_global_mask[idx] == 0 {
                continue;
            }
            let flags = self.px_flags[idx];
            if (flags & 1) == 0 {
                continue;
            }
            if (flags & 2) != 0 {
                self.color_buf[idx] = self.vol1_buf[idx];
            } else if simple_shadow {
                let c = &mut self.color_buf[idx];
                c[0] *= scale;
                c[1] *= scale;
                c[2] *= scale;
            }
        }
    }

    fn rasterize_mv_parity(&mut self, mv: &TaModifierTri, regs: &Pvr2Regs) {
        let a = mv.verts[0];
        let b = mv.verts[1];
        let c = mv.verts[2];
        let area = edge_fn(a[0], a[1], b[0], b[1], c[0], c[1]);
        if area.abs() < 1e-6 {
            return;
        }
        let inv_area = 1.0 / area;

        let (min_x, max_x, min_y, max_y) = compute_tri_bounds(
            a[0],
            a[1],
            b[0],
            b[1],
            c[0],
            c[1],
            self.width,
            self.height,
            regs,
            0,
            mv.user_clip,
        );
        if min_x >= max_x || min_y >= max_y {
            return;
        }

        let width_usize = self.width as usize;
        for py in min_y..max_y {
            let fy = py as f32 + 0.5;
            for px in min_x..max_x {
                let fx = px as f32 + 0.5;
                let b0 = edge_fn(b[0], b[1], c[0], c[1], fx, fy) * inv_area;
                let b1 = edge_fn(c[0], c[1], a[0], a[1], fx, fy) * inv_area;
                let b2 = 1.0 - b0 - b1;
                if b0 < -1e-5 || b1 < -1e-5 || b2 < -1e-5 {
                    continue;
                }
                let mv_inv_w = (b0 * a[2] + b1 * b[2] + b2 * c[2]).clamp(0.0, 1.0);
                let idx = (py as usize) * width_usize + (px as usize);
                // Z-pass parity toggle against opaque depth buffer: odd crossings in front
                // of the opaque surface mean the pixel lies inside the modifier volume.
                if mv_inv_w >= self.depth_buf[idx] {
                    self.mv_local_mask[idx] ^= 1;
                }
            }
        }
    }

    fn rasterize_translucent_oit(
        &mut self,
        tri: &TaTriangle,
        regs: &Pvr2Regs,
        tex: Option<&CachedDcTexture>,
    ) {
        let g = &tri.global;
        let v0 = &tri.verts[0];
        let v1 = &tri.verts[1];
        let v2 = &tri.verts[2];

        let area = edge_fn(v0.x, v0.y, v1.x, v1.y, v2.x, v2.y);
        if should_cull(area, g.cull_mode()) {
            return;
        }
        let inv_area = 1.0 / area;

        let (min_x, max_x, min_y, max_y) = compute_tri_bounds(
            v0.x,
            v0.y,
            v1.x,
            v1.y,
            v2.x,
            v2.y,
            self.width,
            self.height,
            regs,
            g.user_clip_mode,
            tri.user_clip,
        );
        if min_x >= max_x || min_y >= max_y {
            return;
        }

        let w0_p = v0.inv_w.max(1e-6);
        let w1_p = v1.inv_w.max(1e-6);
        let w2_p = v2.inv_w.max(1e-6);
        let depth_func = g.depth_func();
        let src_blend = g.src_blend();
        let dst_blend = g.dst_blend();
        let width_usize = self.width as usize;

        for py in min_y..max_y {
            let fy = py as f32 + 0.5;
            for px in min_x..max_x {
                let fx = px as f32 + 0.5;
                if g.user_clip_mode == 3
                    && px >= tri.user_clip.min_x
                    && px < tri.user_clip.max_x
                    && py >= tri.user_clip.min_y
                    && py < tri.user_clip.max_y
                {
                    continue;
                }

                let b0 = edge_fn(v1.x, v1.y, v2.x, v2.y, fx, fy) * inv_area;
                let b1 = edge_fn(v2.x, v2.y, v0.x, v0.y, fx, fy) * inv_area;
                let b2 = 1.0 - b0 - b1;
                if b0 < -1e-5 || b1 < -1e-5 || b2 < -1e-5 {
                    continue;
                }

                let inv_w = (b0 * w0_p + b1 * w1_p + b2 * w2_p).clamp(0.0, 1.0);
                let idx = (py as usize) * width_usize + (px as usize);
                if !depth_compare(depth_func, inv_w, self.depth_buf[idx]) {
                    continue;
                }

                if (self.oit_counts[idx] as usize) >= MAX_OIT_LAYERS_PER_PIXEL {
                    continue;
                }

                let p0 = b0 * w0_p;
                let p1 = b1 * w1_p;
                let p2 = b2 * w2_p;
                let inv_p = 1.0 / (p0 + p1 + p2).max(1e-12);
                let k0 = p0 * inv_p;
                let k1 = p1 * inv_p;
                let k2 = p2 * inv_p;

                let shaded = shade_fragment(
                    g,
                    regs,
                    tex,
                    inv_w,
                    interp4(v0.base_color, v1.base_color, v2.base_color, k0, k1, k2),
                    interp4(
                        v0.offset_color,
                        v1.offset_color,
                        v2.offset_color,
                        k0,
                        k1,
                        k2,
                    ),
                    v0.u * k0 + v1.u * k1 + v2.u * k2,
                    v0.v * k0 + v1.v * k1 + v2.v * k2,
                );

                let vol1_color = if g.two_volume {
                    shade_fragment(
                        g,
                        regs,
                        tex,
                        inv_w,
                        interp4(
                            v0.base_color_1,
                            v1.base_color_1,
                            v2.base_color_1,
                            k0,
                            k1,
                            k2,
                        ),
                        interp4(
                            v0.offset_color_1,
                            v1.offset_color_1,
                            v2.offset_color_1,
                            k0,
                            k1,
                            k2,
                        ),
                        v0.u1 * k0 + v1.u1 * k1 + v2.u1 * k2,
                        v0.v1 * k0 + v1.v1 * k1 + v2.v1 * k2,
                    )
                } else {
                    shaded
                };

                let node_idx = self.oit_pool.len() as u32;
                let prev_head = self.oit_heads[idx];
                self.oit_pool.push(OitFragment {
                    inv_w,
                    color: shaded,
                    vol1_color,
                    two_volume: g.two_volume,
                    shadow: g.shadow,
                    src_blend,
                    dst_blend,
                    submit_order: tri.submit_order,
                    next: prev_head,
                });
                self.oit_heads[idx] = node_idx;
                self.oit_counts[idx] += 1;
            }
        }
    }

    fn resolve_oit(&mut self, regs: &Pvr2Regs, trans_mvs: &[TaModifierTri]) {
        let mut stack: [OitFragment; MAX_OIT_LAYERS_PER_PIXEL] = [OitFragment {
            inv_w: 0.0,
            color: [0.0; 4],
            vol1_color: [0.0; 4],
            two_volume: false,
            shadow: false,
            src_blend: 4,
            dst_blend: 5,
            submit_order: 0,
            next: OIT_NULL,
        }; MAX_OIT_LAYERS_PER_PIXEL];

        let simple_shadow = regs.simple_shadow_enabled();
        let shadow_scale = regs.shadow_scale_f32();
        let w_usize = self.width as usize;

        for idx in 0..self.oit_heads.len() {
            let mut cur = self.oit_heads[idx];
            if cur == OIT_NULL {
                continue;
            }
            let mut count = 0usize;
            while cur != OIT_NULL && count < MAX_OIT_LAYERS_PER_PIXEL {
                let frag = self.oit_pool[cur as usize];
                stack[count] = frag;
                count += 1;
                cur = frag.next;
            }

            // Insertion sort back-to-front by `inv_w` ascending (smaller `1/w` = farther drawn first).
            for i in 1..count {
                let key = stack[i];
                let mut j = i;
                while j > 0
                    && (stack[j - 1].inv_w > key.inv_w
                        || (stack[j - 1].inv_w == key.inv_w
                            && stack[j - 1].submit_order > key.submit_order))
                {
                    stack[j] = stack[j - 1];
                    j -= 1;
                }
                stack[j] = key;
            }

            let px = (idx % w_usize) as f32 + 0.5;
            let py = (idx / w_usize) as f32 + 0.5;
            let mut dst = self.color_buf[idx];

            for frag in &stack[..count] {
                let mut src = frag.color;
                if frag.shadow && !trans_mvs.is_empty() && point_in_trans_mv(px, py, frag.inv_w, trans_mvs) {
                    if frag.two_volume {
                        src = frag.vol1_color;
                    } else if simple_shadow {
                        src[0] *= shadow_scale;
                        src[1] *= shadow_scale;
                        src[2] *= shadow_scale;
                    }
                }
                dst = blend_pvr2(src, dst, frag.src_blend, frag.dst_blend);
            }
            self.color_buf[idx] = dst;
        }
    }

    fn write_framebuffer_to_vram(&self, regs: &Pvr2Regs, vram: &mut Pvr2Vram) {
        let base = regs.fb_w_sof1 & PVR2_VRAM_MASK;
        let stride = regs.fb_write_stride_bytes(self.width);
        let fmt = regs.fb_write_format();
        let kval = regs.fb_write_kval();
        let w = self.width as usize;
        let h = self.height as usize;

        for y in 0..h {
            let row_base = base.wrapping_add((y * stride) as u32);
            for x in 0..w {
                let off = (y * w + x) * 4;
                let px = [
                    self.framebuffer[off],
                    self.framebuffer[off + 1],
                    self.framebuffer[off + 2],
                    self.framebuffer[off + 3],
                ];
                match fmt {
                    FbWriteFormat::Krgb0555 => {
                        let v = (if kval >= 0x80 { 0x8000 } else { 0 })
                            | (((px[0] as u16) & 0xF8) << 7)
                            | (((px[1] as u16) & 0xF8) << 2)
                            | ((px[2] as u16) >> 3);
                        vram.write64_u16(row_base.wrapping_add((x * 2) as u32), v);
                    }
                    FbWriteFormat::Rgb565 => {
                        vram.write64_u16(row_base.wrapping_add((x * 2) as u32), encode_rgb565(px));
                    }
                    FbWriteFormat::Argb4444 => {
                        vram.write64_u16(
                            row_base.wrapping_add((x * 2) as u32),
                            encode_argb4444(px),
                        );
                    }
                    FbWriteFormat::Argb1555 => {
                        vram.write64_u16(
                            row_base.wrapping_add((x * 2) as u32),
                            encode_argb1555(px),
                        );
                    }
                    FbWriteFormat::Rgb888 => {
                        let p = row_base.wrapping_add((x * 3) as u32);
                        vram.write64_u8(p, px[2]);
                        vram.write64_u8(p.wrapping_add(1), px[1]);
                        vram.write64_u8(p.wrapping_add(2), px[0]);
                    }
                    FbWriteFormat::Krgb0888 => {
                        let word = ((kval as u32) << 24)
                            | ((px[0] as u32) << 16)
                            | ((px[1] as u32) << 8)
                            | (px[2] as u32);
                        vram.write64_u32(row_base.wrapping_add((x * 4) as u32), word);
                    }
                    FbWriteFormat::Argb8888 => {
                        let word = ((px[3] as u32) << 24)
                            | ((px[0] as u32) << 16)
                            | ((px[1] as u32) << 8)
                            | (px[2] as u32);
                        vram.write64_u32(row_base.wrapping_add((x * 4) as u32), word);
                    }
                }
            }
        }
    }
}

/// Reads the display framebuffer from `8 MiB` VRAM (`FB_R_SOF1`, `FB_R_CTRL`, `FB_R_SIZE`)
/// into a linear RGBA8888 buffer `(width, height, pixels)`.
pub fn read_display_vram_rgba8888(regs: &Pvr2Regs, vram: &Pvr2Vram) -> (u16, u16, Vec<u8>) {
    let (w, h) = regs.display_dimensions();
    let fmt = regs.fb_read_format();
    let base = regs.fb_r_sof1 & PVR2_VRAM_MASK;
    let bpp = fmt.bytes_per_pixel();
    let row_bytes = (w as usize) * bpp;
    let mut out = vec![0u8; (w as usize) * (h as usize) * 4];

    if !regs.fb_read_enabled() {
        let border = regs.border_rgba8888();
        for px in out.chunks_exact_mut(4) {
            px.copy_from_slice(&border);
        }
        return (w, h, out);
    }

    for y in 0..h as usize {
        let row_addr = base.wrapping_add((y * row_bytes) as u32);
        for x in 0..w as usize {
            let rgba = match fmt {
                FbReadFormat::Rgb0555 => {
                    let mut c = decode_argb1555(vram.read64_u16(row_addr.wrapping_add((x * 2) as u32)));
                    c[3] = 0xFF;
                    c
                }
                FbReadFormat::Rgb565 => {
                    decode_rgb565(vram.read64_u16(row_addr.wrapping_add((x * 2) as u32)))
                }
                FbReadFormat::Rgb888 => {
                    let p = row_addr.wrapping_add((x * 3) as u32);
                    [
                        vram.read64_u8(p.wrapping_add(2)),
                        vram.read64_u8(p.wrapping_add(1)),
                        vram.read64_u8(p),
                        0xFF,
                    ]
                }
                FbReadFormat::Rgb0888 => {
                    let word = vram.read64_u32(row_addr.wrapping_add((x * 4) as u32));
                    [
                        ((word >> 16) & 0xFF) as u8,
                        ((word >> 8) & 0xFF) as u8,
                        (word & 0xFF) as u8,
                        0xFF,
                    ]
                }
            };
            let off = (y * w as usize + x) * 4;
            out[off..off + 4].copy_from_slice(&rgba);
        }
    }

    (w, h, out)
}

fn resolve_tri_texture(
    tri: &TaTriangle,
    vram: &Pvr2Vram,
    regs: &Pvr2Regs,
    tex_cache: &mut DcTextureCache,
) -> Option<u64> {
    if !tri.global.textured {
        return None;
    }
    let desc = TextureDescriptor::from_tsp_tcw(tri.global.tsp, tri.global.tcw);
    Some(tex_cache.get_or_decode(desc, vram, regs))
}

#[inline]
fn edge_fn(ax: f32, ay: f32, bx: f32, by: f32, px: f32, py: f32) -> f32 {
    (px - ax) * (by - ay) - (py - ay) * (bx - ax)
}

#[inline]
fn should_cull(area: f32, cull_mode: u8) -> bool {
    if area.abs() < 1e-6 {
        return true;
    }
    // `edge_fn(v0, v1, v2) = -((v1 - v0) x (v2 - v0))`:
    // in Y-down screen space, CW triangles have `area < 0` and CCW triangles have `area > 0`.
    match cull_mode & 3 {
        0 => false,
        1 => area.abs() < 0.25,
        2 => area > 0.0, // Cull CCW (keep CW)
        _ => area < 0.0, // Cull CW (keep CCW)
    }
}

#[inline]
fn depth_compare(func: u8, incoming: f32, current: f32) -> bool {
    match func & 7 {
        0 => false,              // Never
        1 => incoming < current, // Less
        2 => (incoming - current).abs() < 1e-6,
        3 => incoming <= current, // LessOrEqual
        4 => incoming > current,  // Greater
        5 => (incoming - current).abs() >= 1e-6,
        6 => incoming >= current, // GreaterOrEqual (PowerVR2 default)
        _ => true,                // Always
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_tri_bounds(
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
    fb_w: u16,
    fb_h: u16,
    regs: &Pvr2Regs,
    user_clip_mode: u8,
    user_clip: crate::ta::TileClipRect,
) -> (u16, u16, u16, u16) {
    let (mut min_x, mut max_x, mut min_y, mut max_y) = regs.fb_clip_rect();
    max_x = max_x.min(fb_w);
    max_y = max_y.min(fb_h);
    if user_clip_mode == 2 {
        min_x = min_x.max(user_clip.min_x);
        min_y = min_y.max(user_clip.min_y);
        max_x = max_x.min(user_clip.max_x);
        max_y = max_y.min(user_clip.max_y);
    }

    let tri_min_x = floor_f32(x0.min(x1).min(x2)).max(0.0) as u16;
    let tri_max_x = (floor_f32(x0.max(x1).max(x2)) + 1.0).clamp(0.0, fb_w as f32) as u16;
    let tri_min_y = floor_f32(y0.min(y1).min(y2)).max(0.0) as u16;
    let tri_max_y = (floor_f32(y0.max(y1).max(y2)) + 1.0).clamp(0.0, fb_h as f32) as u16;

    (
        min_x.max(tri_min_x),
        max_x.min(tri_max_x),
        min_y.max(tri_min_y),
        max_y.min(tri_max_y),
    )
}

#[inline]
fn interp4(a: [f32; 4], b: [f32; 4], c: [f32; 4], k0: f32, k1: f32, k2: f32) -> [f32; 4] {
    [
        a[0] * k0 + b[0] * k1 + c[0] * k2,
        a[1] * k0 + b[1] * k1 + c[1] * k2,
        a[2] * k0 + b[2] * k1 + c[2] * k2,
        a[3] * k0 + b[3] * k1 + c[3] * k2,
    ]
}

#[allow(clippy::too_many_arguments)]
fn shade_fragment(
    g: &PolygonGlobal,
    regs: &Pvr2Regs,
    tex: Option<&CachedDcTexture>,
    inv_w: f32,
    base: [f32; 4],
    offset: [f32; 4],
    u: f32,
    v: f32,
) -> [f32; 4] {
    let mut base_c = base;
    if !g.use_alpha() {
        base_c[3] = 1.0;
    }

    let mut color = if let Some(t) = tex {
        let mut tc = sample_texture(t, u, v);
        if (t.upload_flags & dc_tex_flag::IGNORE_TEX_ALPHA) != 0 {
            tc[3] = 1.0;
        }
        match g.tex_env_mode() {
            // 0 = Decal
            0 => [tc[0], tc[1], tc[2], tc[3]],
            // 1 = Modulate
            1 => [
                base_c[0] * tc[0],
                base_c[1] * tc[1],
                base_c[2] * tc[2],
                tc[3],
            ],
            // 2 = DecalAlpha
            2 => {
                let a = tc[3];
                [
                    tc[0] * a + base_c[0] * (1.0 - a),
                    tc[1] * a + base_c[1] * (1.0 - a),
                    tc[2] * a + base_c[2] * (1.0 - a),
                    base_c[3],
                ]
            }
            // 3 = ModulateAlpha
            _ => [
                base_c[0] * tc[0],
                base_c[1] * tc[1],
                base_c[2] * tc[2],
                base_c[3] * tc[3],
            ],
        }
    } else {
        base_c
    };

    // Specular / offset RGB addition
    if g.offset_color {
        color[0] = (color[0] + offset[0]).clamp(0.0, 1.0);
        color[1] = (color[1] + offset[1]).clamp(0.0, 1.0);
        color[2] = (color[2] + offset[2]).clamp(0.0, 1.0);
    }

    // Hardware fog evaluation (`0=Table`, `1=Vert`, `2=Off`, `3=Table2`)
    match g.fog_mode() {
        0 => {
            let f = regs.sample_fog_table(inv_w);
            let fc = regs.fog_color_ram_f32();
            color[0] = color[0] * (1.0 - f) + fc[0] * f;
            color[1] = color[1] * (1.0 - f) + fc[1] * f;
            color[2] = color[2] * (1.0 - f) + fc[2] * f;
        }
        1 => {
            let (cmin, cmax) = regs.fog_clamp_range_f32();
            let f = if cmax >= cmin {
                offset[3].clamp(cmin, cmax)
            } else {
                offset[3].clamp(0.0, 1.0)
            };
            let fc = regs.fog_color_vert_f32();
            color[0] = color[0] * (1.0 - f) + fc[0] * f;
            color[1] = color[1] * (1.0 - f) + fc[1] * f;
            color[2] = color[2] * (1.0 - f) + fc[2] * f;
        }
        3 => {
            // Look-Up Table Mode 2: replaces alpha with fog table value, blends fog RGB
            let f = regs.sample_fog_table(inv_w);
            let fc = regs.fog_color_ram_f32();
            color[0] = color[0] * (1.0 - f) + fc[0] * f;
            color[1] = color[1] * (1.0 - f) + fc[1] * f;
            color[2] = color[2] * (1.0 - f) + fc[2] * f;
            color[3] = f;
        }
        _ => {}
    }

    color
}

fn wrap_uv(coord: f32, clamp: bool, flip: bool) -> f32 {
    if clamp {
        coord.clamp(0.0, 1.0)
    } else if flip {
        let tile = floor_f32(coord) as i64;
        let f = fract_f32(coord);
        if (tile & 1) != 0 {
            1.0 - f
        } else {
            f
        }
    } else {
        fract_f32(coord)
    }
}

fn fetch_texel(tex: &CachedDcTexture, x: usize, y: usize) -> [f32; 4] {
    let cx = x.min(tex.width as usize - 1);
    let cy = y.min(tex.height as usize - 1);
    let off = (cy * tex.width as usize + cx) * 4;
    [
        tex.rgba[off] as f32 / 255.0,
        tex.rgba[off + 1] as f32 / 255.0,
        tex.rgba[off + 2] as f32 / 255.0,
        tex.rgba[off + 3] as f32 / 255.0,
    ]
}

fn sample_texture(tex: &CachedDcTexture, u: f32, v: f32) -> [f32; 4] {
    let clamp_u = (tex.upload_flags & dc_tex_flag::CLAMP_U) != 0;
    let clamp_v = (tex.upload_flags & dc_tex_flag::CLAMP_V) != 0;
    let flip_u = (tex.upload_flags & dc_tex_flag::FLIP_U) != 0;
    let flip_v = (tex.upload_flags & dc_tex_flag::FLIP_V) != 0;
    let bilinear = (tex.upload_flags & dc_tex_flag::BILINEAR) != 0;

    let wu = wrap_uv(u, clamp_u, flip_u);
    let wv = wrap_uv(v, clamp_v, flip_v);
    let w = tex.width as f32;
    let h = tex.height as f32;

    if !bilinear {
        let tx = (floor_f32(wu * w) as isize).clamp(0, tex.width as isize - 1) as usize;
        let ty = (floor_f32(wv * h) as isize).clamp(0, tex.height as isize - 1) as usize;
        return fetch_texel(tex, tx, ty);
    }

    let fx = wu * w - 0.5;
    let fy = wv * h - 0.5;
    let x0_i = floor_f32(fx) as isize;
    let y0_i = floor_f32(fy) as isize;
    let tx = fx - x0_i as f32;
    let ty = fy - y0_i as f32;

    let resolve_axis = |i: isize, dim: usize, clamp: bool| -> usize {
        if clamp {
            i.clamp(0, dim as isize - 1) as usize
        } else {
            i.rem_euclid(dim as isize) as usize
        }
    };

    let x0 = resolve_axis(x0_i, tex.width as usize, clamp_u);
    let x1 = resolve_axis(x0_i + 1, tex.width as usize, clamp_u);
    let y0 = resolve_axis(y0_i, tex.height as usize, clamp_v);
    let y1 = resolve_axis(y0_i + 1, tex.height as usize, clamp_v);

    let c00 = fetch_texel(tex, x0, y0);
    let c10 = fetch_texel(tex, x1, y0);
    let c01 = fetch_texel(tex, x0, y1);
    let c11 = fetch_texel(tex, x1, y1);

    let mut out = [0.0f32; 4];
    for ch in 0..4 {
        let top = c00[ch] + (c10[ch] - c00[ch]) * tx;
        let bot = c01[ch] + (c11[ch] - c01[ch]) * tx;
        out[ch] = top + (bot - top) * ty;
    }
    out
}

/// Evaluates exact PowerVR2 TSP blend equation (`0..=7` source & destination factors).
pub fn blend_pvr2(src: [f32; 4], dst: [f32; 4], src_mode: u8, dst_mode: u8) -> [f32; 4] {
    let factor = |mode: u8, other: [f32; 4]| -> [f32; 4] {
        match mode & 7 {
            0 => [0.0, 0.0, 0.0, 0.0],                             // Zero
            1 => [1.0, 1.0, 1.0, 1.0],                             // One
            2 => other,                                            // OtherColor
            3 => [1.0 - other[0], 1.0 - other[1], 1.0 - other[2], 1.0 - other[3]], // InvOtherColor
            4 => [src[3], src[3], src[3], src[3]],                 // SrcAlpha
            5 => [1.0 - src[3], 1.0 - src[3], 1.0 - src[3], 1.0 - src[3]], // InvSrcAlpha
            6 => [dst[3], dst[3], dst[3], dst[3]],                 // DstAlpha
            _ => [1.0 - dst[3], 1.0 - dst[3], 1.0 - dst[3], 1.0 - dst[3]], // InvDstAlpha
        }
    };

    let sf = factor(src_mode, dst);
    let df = factor(dst_mode, src);
    [
        (src[0] * sf[0] + dst[0] * df[0]).clamp(0.0, 1.0),
        (src[1] * sf[1] + dst[1] * df[1]).clamp(0.0, 1.0),
        (src[2] * sf[2] + dst[2] * df[2]).clamp(0.0, 1.0),
        (src[3] * sf[3] + dst[3] * df[3]).clamp(0.0, 1.0),
    ]
}

fn point_in_trans_mv(px: f32, py: f32, frag_inv_w: f32, mvs: &[TaModifierTri]) -> bool {
    let mut inside_global = false;
    let mut i = 0usize;
    while i < mvs.len() {
        let vol_id = mvs[i].volume_id;
        let mut end = i + 1;
        let mut is_exclude = mvs[i].mode == ModifierMode::LastPolygonExclude;
        while end < mvs.len() && mvs[end].volume_id == vol_id {
            if mvs[end].mode == ModifierMode::LastPolygonExclude {
                is_exclude = true;
            }
            end += 1;
        }

        let mut parity = false;
        for mv in &mvs[i..end] {
            let a = mv.verts[0];
            let b = mv.verts[1];
            let c = mv.verts[2];
            let area = edge_fn(a[0], a[1], b[0], b[1], c[0], c[1]);
            if area.abs() < 1e-6 {
                continue;
            }
            let inv_area = 1.0 / area;
            let b0 = edge_fn(b[0], b[1], c[0], c[1], px, py) * inv_area;
            let b1 = edge_fn(c[0], c[1], a[0], a[1], px, py) * inv_area;
            let b2 = 1.0 - b0 - b1;
            if b0 >= -1e-5 && b1 >= -1e-5 && b2 >= -1e-5 {
                let mv_inv_w = (b0 * a[2] + b1 * b[2] + b2 * c[2]).clamp(0.0, 1.0);
                if mv_inv_w >= frag_inv_w {
                    parity = !parity;
                }
            }
        }

        if parity {
            inside_global = !is_exclude;
        }
        i = end;
    }
    inside_global
}
