// SPDX-License-Identifier: MIT
//! Deterministic Software VDP1 Command-Table Executor & Quad/Polygon/Line Rasterizer.
//!
//! Executes VDP1 command tables in `512 KiB` VRAM, rasterizing exact pixels into the active
//! `256 KiB` draw framebuffer while simultaneously recording [`Vdp1CapturedFrame`] snapshots
//! (including decoded sprite texels, Gouraud tables, clipping windows, and projective
//! `q_persp` weights for distorted quads) for the locked `WGP1` `SHADER_SATURN_VDP1` emitter.

use alloc::vec;

use crate::util::{
    clamp_i32, decode_gouraud_5bit, rgb555_apply_gouraud, rgb555_half_blend, rgb555_half_lum,
    XxHash64,
};
use crate::vdp1::{
    Vdp1, Vdp1CapturedPrimitive, Vdp1CapturedTexture, Vdp1ClipMode, Vdp1Command, Vdp1PrimKind,
    VDP1_FB_BYTES, VDP1_MAX_COMMANDS, VDP1_VRAM_BYTES, VDP1_VRAM_MASK,
};

/// Computes exact projective homography weights `[q_a, q_b, q_c, q_d]` for a distorted quad
/// `(A, B, C, D)` so linear interpolation of `(u * q, v * q)` divided by linear interpolation of
/// `q` recovers perspective-correct quad UVs across the diagonal `A-C`.
///
/// For convex quads whose diagonals `A-C` and `B-D` intersect strictly inside at
/// `P = A + s*(C - A) = B + t*(D - B)`, `q = [0.5/(1-s), 0.5/(1-t), 0.5/s, 0.5/t]` yields
/// exact homography (and equals `[1.0; 4]` for all rectangles and parallelograms).
/// Degenerate or concave quads safely fall back to `[1.0, 1.0, 1.0, 1.0]`.
pub fn compute_distorted_quad_q(verts: [[f32; 2]; 4]) -> [f32; 4] {
    let [a, b, c, d] = verts;
    let acx = c[0] - a[0];
    let acy = c[1] - a[1];
    let bdx = d[0] - b[0];
    let bdy = d[1] - b[1];

    // Solve A + s*(C-A) = B + t*(D-B) => s*(C-A) - t*(D-B) = B - A
    let det = -acx * bdy + acy * bdx;
    if !det.is_finite() || det.abs() < 1e-5 {
        return [1.0, 1.0, 1.0, 1.0];
    }
    let abx = b[0] - a[0];
    let aby = b[1] - a[1];
    let s = (-abx * bdy + aby * bdx) / det;
    let t = (acx * aby - acy * abx) / det;

    if !s.is_finite() || !t.is_finite() || s <= 1e-4 || s >= 1.0 - 1e-4 || t <= 1e-4 || t >= 1.0 - 1e-4
    {
        return [1.0, 1.0, 1.0, 1.0];
    }

    let q0 = (0.5 / (1.0 - s)).clamp(0.05, 64.0);
    let q1 = (0.5 / (1.0 - t)).clamp(0.05, 64.0);
    let q2 = (0.5 / s).clamp(0.05, 64.0);
    let q3 = (0.5 / t).clamp(0.05, 64.0);
    [q0, q1, q2, q3]
}

/// Decodes a VDP1 sprite's character pattern from VRAM into raw 16-bit VDP1 pixels (`w * h`),
/// applying all 6 `CMDPMOD` color modes (`0..=5`), End Code (`ECD`) two-code horizontal
/// scanline termination, and Transparent Pixel Disable (`SPD`).
pub fn decode_vdp1_sprite_raw(vram: &[u8], cmd: &Vdp1Command) -> Option<Vdp1CapturedTexture> {
    let w = cmd.char_width() as usize;
    let h = cmd.char_height() as usize;
    if w == 0 || h == 0 {
        return None;
    }

    let base = cmd.char_addr() as usize;
    let cm = cmd.color_mode();
    let ecd = cmd.end_code_disable();
    let spd = cmd.transparent_pixel_disable();
    let cmdcolr = cmd.cmdcolr;

    // Pre-read 16-entry CLUT from VDP1 VRAM when CM == 1.
    let mut lut = [0u16; 16];
    if cm == 1 {
        let lut_base = ((cmdcolr as usize) << 3) & (VDP1_VRAM_BYTES - 1);
        for (i, entry) in lut.iter_mut().enumerate() {
            let p = (lut_base + i * 2) & (VDP1_VRAM_BYTES - 1);
            let p1 = (p + 1) & (VDP1_VRAM_BYTES - 1);
            *entry = u16::from_be_bytes([vram[p], vram[p1]]);
        }
    }

    let mut raw_pixels = vec![0u16; w * h];
    let vram_mask = VDP1_VRAM_BYTES - 1;
    match cm {
        0 | 1 => {
            let is_clut = cm == 1;
            let color_bank = cmdcolr & 0xFFF0;
            for row in 0..h {
                let mut end_codes_seen = 0u8;
                let row_px = row * w;
                for col in 0..w {
                    let px_idx = row_px + col;
                    let byte = vram[(base + (px_idx >> 1)) & vram_mask];
                    let nib = if (col & 1) == 0 {
                        (byte >> 4) & 0xF
                    } else {
                        byte & 0xF
                    };
                    if !ecd && nib == 0xF {
                        end_codes_seen += 1;
                        if end_codes_seen >= 2 {
                            break;
                        }
                        continue;
                    }
                    if !spd && nib == 0 {
                        continue;
                    }
                    raw_pixels[px_idx] = if is_clut {
                        lut[nib as usize]
                    } else {
                        color_bank | (nib as u16)
                    };
                }
            }
        }
        2..=4 => {
            let mask: u16 = match cm {
                2 => 0x003F,
                3 => 0x007F,
                _ => 0x00FF,
            };
            let color_bank = cmdcolr & !mask;
            for row in 0..h {
                let mut end_codes_seen = 0u8;
                let row_px = row * w;
                for col in 0..w {
                    let px_idx = row_px + col;
                    let px = vram[(base + px_idx) & vram_mask];
                    if !ecd && px == 0xFF {
                        end_codes_seen += 1;
                        if end_codes_seen >= 2 {
                            break;
                        }
                        continue;
                    }
                    if !spd && px == 0 {
                        continue;
                    }
                    raw_pixels[px_idx] = color_bank | ((px as u16) & mask);
                }
            }
        }
        5 => {
            for row in 0..h {
                let mut end_codes_seen = 0u8;
                let row_px = row * w;
                for col in 0..w {
                    let px_idx = row_px + col;
                    let byte_addr = (base + px_idx * 2) & vram_mask;
                    let p1 = (byte_addr + 1) & vram_mask;
                    let px = u16::from_be_bytes([vram[byte_addr], vram[p1]]);
                    if !ecd && px == 0x7FFF {
                        end_codes_seen += 1;
                        if end_codes_seen >= 2 {
                            break;
                        }
                        continue;
                    }
                    if !spd && px == 0x0000 {
                        continue;
                    }
                    raw_pixels[px_idx] = px;
                }
            }
        }
        _ => {}
    }

    // Compute deterministic 64-bit hash over texture dimensions + SPD + raw pixel words
    // using zero-allocation streaming xxhash64 (100% bit-identical to buffered xxhash64).
    let mut hasher = XxHash64::new(0x5341_5456_4450_3101);
    let mut hdr = [0u8; 8];
    hdr[0..2].copy_from_slice(&(w as u16).to_le_bytes());
    hdr[2..4].copy_from_slice(&(h as u16).to_le_bytes());
    hdr[4] = u8::from(spd);
    hdr[5] = cm;
    hdr[6..8].copy_from_slice(&cmdcolr.to_le_bytes());
    hasher.write(&hdr);
    for &p in &raw_pixels {
        hasher.write(&p.to_le_bytes());
    }
    let raw_hash = hasher.finish();

    Some(Vdp1CapturedTexture {
        width: w as u16,
        height: h as u16,
        raw_pixels,
        transparent_pixel_disable: spd,
        raw_hash,
    })
}

impl Vdp1 {
    /// Executes the VDP1 command table starting at VRAM `0x00000`, rasterizing pixels into
    /// `draw_fb` and capturing the complete [`Vdp1CapturedFrame`] for `WGP1` emission.
    pub fn execute_command_table(&mut self, mesh_smooth_alpha: bool) {
        self.captured_draw.clear();
        self.captured_draw.ewdr = self.regs.ewdr;
        self.captured_draw.tvmr = self.regs.tvmr;

        let mut addr: u32 = 0;
        let mut return_stack: [u32; 16] = [0; 16];
        let mut sp: usize = 0;
        let mut executed = 0usize;

        while executed < VDP1_MAX_COMMANDS {
            let cmd = Vdp1Command::read_from_vram(&self.vram, addr);
            self.regs.lopr = self.regs.copr;
            self.regs.copr = ((addr & VDP1_VRAM_MASK) >> 3) as u16;

            if cmd.is_end() {
                self.regs.edsr |= 0x0002; // CEF = 1 (Current frame draw end)
                self.draw_end_irq = true;
                break;
            }

            if !cmd.is_skip() {
                self.dispatch_command(&cmd, mesh_smooth_alpha);
            }

            executed += 1;
            match cmd.jump_mode() & 0x3 {
                0 => {
                    // Next
                    addr = (addr.wrapping_add(0x20)) & VDP1_VRAM_MASK;
                }
                1 => {
                    // Assign
                    addr = cmd.link_addr();
                }
                2 => {
                    // Call subroutine
                    if sp < return_stack.len() {
                        return_stack[sp] = (addr.wrapping_add(0x20)) & VDP1_VRAM_MASK;
                        sp += 1;
                    }
                    addr = cmd.link_addr();
                }
                3 => {
                    // Return from subroutine
                    if sp > 0 {
                        sp -= 1;
                        addr = return_stack[sp];
                    } else {
                        addr = (addr.wrapping_add(0x20)) & VDP1_VRAM_MASK;
                    }
                }
                _ => unreachable!(),
            }
        }

        self.frames_drawn = self.frames_drawn.wrapping_add(1);
        self.captured_draw.draw_count = self.frames_drawn;
    }

    fn dispatch_command(&mut self, cmd: &Vdp1Command, mesh_smooth_alpha: bool) {
        match cmd.comm() {
            0x0 => self.draw_normal_sprite(cmd, mesh_smooth_alpha),
            0x1 => self.draw_scaled_sprite(cmd, mesh_smooth_alpha),
            0x2 | 0x3 => self.draw_distorted_sprite(cmd, mesh_smooth_alpha),
            0x4 => self.draw_polygon(cmd, mesh_smooth_alpha),
            0x5 | 0x7 => self.draw_polyline(cmd, mesh_smooth_alpha),
            0x6 => self.draw_line(cmd, mesh_smooth_alpha),
            0x8 | 0xB => {
                // User Clipping Coordinate Set
                let x0 = (cmd.raw_xa & 0x3FF) as i32;
                let y0 = (cmd.raw_ya & 0x1FF) as i32;
                let x1 = (cmd.raw_xc & 0x3FF) as i32;
                let y1 = (cmd.raw_yc & 0x1FF) as i32;
                self.user_clip = [x0.min(x1), y0.min(y1), x0.max(x1), y0.max(y1)];
            }
            0x9 => {
                // System Clipping Coordinate Set (origin always (0, 0))
                let x2 = (cmd.raw_xc & 0x3FF) as i32;
                let y2 = (cmd.raw_yc & 0x1FF) as i32;
                self.sys_clip = [x2, y2];
            }
            0xA => {
                // Local Coordinate Set
                self.local_coord = [cmd.cmdxa, cmd.cmdya];
            }
            _ => {}
        }
    }

    fn read_gouraud_table(&self, cmd: &Vdp1Command) -> Option<[u16; 4]> {
        if !cmd.gouraud_enable() {
            return None;
        }
        let base = cmd.gouraud_addr();
        Some([
            self.vram_read_u16(base),
            self.vram_read_u16(base.wrapping_add(2)),
            self.vram_read_u16(base.wrapping_add(4)),
            self.vram_read_u16(base.wrapping_add(6)),
        ])
    }

    fn clip_mode_for(&self, cmd: &Vdp1Command) -> Vdp1ClipMode {
        if !cmd.user_clip_enable() {
            Vdp1ClipMode::SystemOnly
        } else if cmd.user_clip_outside() {
            Vdp1ClipMode::UserOutside
        } else {
            Vdp1ClipMode::UserInside
        }
    }

    #[inline]
    fn pixel_clipped(&self, x: i32, y: i32, mode: Vdp1ClipMode) -> bool {
        if x < 0 || y < 0 || x > self.sys_clip[0] || y > self.sys_clip[1] {
            return true;
        }
        let stride = self.regs.fb_stride_pixels() as i32;
        let max_h = self.regs.fb_max_height() as i32;
        if x >= stride || y >= max_h {
            return true;
        }
        match mode {
            Vdp1ClipMode::SystemOnly => false,
            Vdp1ClipMode::UserInside => {
                x < self.user_clip[0]
                    || x > self.user_clip[2]
                    || y < self.user_clip[1]
                    || y > self.user_clip[3]
            }
            Vdp1ClipMode::UserOutside => {
                x >= self.user_clip[0]
                    && x <= self.user_clip[2]
                    && y >= self.user_clip[1]
                    && y <= self.user_clip[3]
            }
        }
    }

    /// Writes one shaded/blended VDP1 pixel into `draw_fb` honoring clipping, mesh
    /// checkerboard/smooth-alpha, Gouraud shading, half-luminance, half-transparent, shadow,
    /// and `MON` MSB-on shadow flags.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn plot_pixel(
        &mut self,
        x: i32,
        y: i32,
        mut src: u16,
        cmd: &Vdp1Command,
        gouraud_rgb: Option<[i32; 3]>,
        clip_mode: Vdp1ClipMode,
        mesh_smooth_alpha: bool,
    ) {
        if self.pixel_clipped(x, y, clip_mode) {
            return;
        }

        let mesh = cmd.mesh_enable();
        if mesh && !mesh_smooth_alpha && (((x + y) & 1) != 0) {
            return;
        }

        let ux = x as usize;
        let uy = y as usize;
        let is_8bpp = self.regs.is_8bpp();
        let stride = self.regs.fb_stride_pixels();
        let fb = &mut self.fb[self.draw_fb_idx];

        if is_8bpp {
            let off = uy * stride + ux;
            if off < VDP1_FB_BYTES {
                fb[off] = (src & 0xFF) as u8;
            }
            return;
        }

        let off = (uy * stride + ux) * 2;
        if off + 1 >= VDP1_FB_BYTES {
            return;
        }

        let cc = cmd.color_calc_mode();
        let cc_mode = cc & 3;
        let msb_on = cmd.msb_on();
        let smooth_mesh = mesh && mesh_smooth_alpha;

        // Fast path for opaque / half-lum pixels (skips reading existing destination pixel!).
        if !msb_on && !smooth_mesh && (cc_mode == 0 || cc_mode == 2) {
            let is_rgb = (src & 0x8000) != 0;
            if is_rgb {
                if let Some([gr, gg, gb]) = gouraud_rgb {
                    src = rgb555_apply_gouraud(src, gr, gg, gb);
                }
                if cc_mode == 2 {
                    src = rgb555_half_lum(src);
                }
            }
            let b = src.to_be_bytes();
            fb[off] = b[0];
            fb[off + 1] = b[1];
            return;
        }

        let dst = u16::from_be_bytes([fb[off], fb[off + 1]]);

        // MON (MSB-on): forces bit 15 of existing pixel to 1 without modifying RGB/palette bits.
        if msb_on {
            if dst != 0 {
                let out = dst | 0x8000;
                let b = out.to_be_bytes();
                fb[off] = b[0];
                fb[off + 1] = b[1];
            }
            return;
        }

        let is_rgb = (src & 0x8000) != 0;

        // Apply Gouraud shading on RGB pixels when CC bit 2 is set.
        if is_rgb {
            if let Some([gr, gg, gb]) = gouraud_rgb {
                src = rgb555_apply_gouraud(src, gr, gg, gb);
            }
        }

        let out = match cc_mode {
            1 => {
                // Shadow: halve existing RGB framebuffer pixel, or ignore non-RGB destination.
                if (dst & 0x8000) != 0 {
                    rgb555_half_lum(dst)
                } else {
                    return;
                }
            }
            2 => {
                // Half-luminance
                if is_rgb {
                    rgb555_half_lum(src)
                } else {
                    src
                }
            }
            3 => {
                // Half-transparent (50/50 blend with existing RGB pixel)
                if is_rgb && (dst & 0x8000) != 0 {
                    rgb555_half_blend(src, dst)
                } else {
                    src
                }
            }
            _ => src,
        };

        // Smooth mesh alpha toggle blends 50/50 with RGB destination instead of checkerboard discard.
        let final_px = if smooth_mesh && (out & 0x8000) != 0 && (dst & 0x8000) != 0 {
            rgb555_half_blend(out, dst)
        } else {
            out
        };

        let b = final_px.to_be_bytes();
        fb[off] = b[0];
        fb[off + 1] = b[1];
    }

    fn intern_captured_texture(&mut self, tex: Vdp1CapturedTexture) -> usize {
        for (i, existing) in self.captured_draw.textures.iter().enumerate() {
            if existing.raw_hash == tex.raw_hash
                && existing.width == tex.width
                && existing.height == tex.height
                && existing.raw_pixels == tex.raw_pixels
            {
                return i;
            }
        }
        let idx = self.captured_draw.textures.len();
        self.captured_draw.textures.push(tex);
        idx
    }

    fn flip_uvs(flip_x: bool, flip_y: bool) -> [[f32; 2]; 4] {
        let (u0, u1) = if flip_x { (1.0, 0.0) } else { (0.0, 1.0) };
        let (v0, v1) = if flip_y { (1.0, 0.0) } else { (0.0, 1.0) };
        [[u0, v0], [u1, v0], [u1, v1], [u0, v1]]
    }

    fn draw_normal_sprite(&mut self, cmd: &Vdp1Command, mesh_smooth_alpha: bool) {
        let Some(tex) = decode_vdp1_sprite_raw(&self.vram, cmd) else {
            return;
        };
        let w = tex.width as i32;
        let h = tex.height as i32;
        let x0 = cmd.cmdxa + self.local_coord[0];
        let y0 = cmd.cmdya + self.local_coord[1];
        let gouraud = self.read_gouraud_table(cmd);
        let clip_mode = self.clip_mode_for(cmd);

        let flip_x = cmd.flip_x();
        let flip_y = cmd.flip_y();
        let spd = cmd.transparent_pixel_disable();

        let g_corners = gouraud.map(|g| {
            [
                decode_gouraud_5bit(g[0]),
                decode_gouraud_5bit(g[1]),
                decode_gouraud_5bit(g[2]),
                decode_gouraud_5bit(g[3]),
            ]
        });

        for dy in 0..h {
            let ty = if flip_y { (h - 1 - dy) as usize } else { dy as usize };
            for dx in 0..w {
                let tx = if flip_x { (w - 1 - dx) as usize } else { dx as usize };
                let px = tex.raw_pixels[ty * (w as usize) + tx];
                if !spd && px == 0 {
                    continue;
                }
                let g_interp = g_corners.map(|gc| {
                    let u = if w > 1 { dx as f32 / (w - 1) as f32 } else { 0.0 };
                    let v = if h > 1 { dy as f32 / (h - 1) as f32 } else { 0.0 };
                    bilerp_gouraud(&gc, u, v)
                });
                self.plot_pixel(
                    x0 + dx,
                    y0 + dy,
                    px,
                    cmd,
                    g_interp,
                    clip_mode,
                    mesh_smooth_alpha,
                );
            }
        }

        let tex_idx = self.intern_captured_texture(tex);
        let fx0 = x0 as f32;
        let fy0 = y0 as f32;
        let fx1 = (x0 + w - 1) as f32;
        let fy1 = (y0 + h - 1) as f32;
        self.captured_draw.primitives.push(Vdp1CapturedPrimitive {
            kind: Vdp1PrimKind::TexturedQuad,
            verts: [[fx0, fy0], [fx1, fy0], [fx1, fy1], [fx0, fy1]],
            uvs: Self::flip_uvs(flip_x, flip_y),
            q_persp: [1.0, 1.0, 1.0, 1.0],
            cmdpmod: cmd.cmdpmod,
            cmdcolr: cmd.cmdcolr,
            texture_idx: Some(tex_idx),
            gouraud,
            sys_clip: [0, 0, self.sys_clip[0], self.sys_clip[1]],
            user_clip: self.user_clip,
            clip_mode,
        });
    }

    fn draw_scaled_sprite(&mut self, cmd: &Vdp1Command, mesh_smooth_alpha: bool) {
        let Some(tex) = decode_vdp1_sprite_raw(&self.vram, cmd) else {
            return;
        };
        let lx = self.local_coord[0];
        let ly = self.local_coord[1];
        let zp = cmd.zoom_point();

        let (x0, y0, x1_incl, y1_incl) = if zp == 0 {
            // 2-point mode: (XA, YA) and (XC, YC) inclusive corners
            (cmd.cmdxa + lx, cmd.cmdya + ly, cmd.cmdxc + lx, cmd.cmdyc + ly)
        } else {
            let dw = cmd.cmdxb;
            let dh = cmd.cmdyb;
            let ax = cmd.cmdxa + lx;
            let ay = cmd.cmdya + ly;
            let sx = match zp & 3 {
                2 => ax - dw / 2,
                3 => ax - dw,
                _ => ax,
            };
            let sy = match (zp >> 2) & 3 {
                2 => ay - dh / 2,
                3 => ay - dh,
                _ => ay,
            };
            let ex = if dw > 0 {
                sx + dw - 1
            } else if dw < 0 {
                sx + dw + 1
            } else {
                sx
            };
            let ey = if dh > 0 {
                sy + dh - 1
            } else if dh < 0 {
                sy + dh + 1
            } else {
                sy
            };
            (sx, sy, ex, ey)
        };

        let flip_h_geom = x1_incl < x0;
        let flip_v_geom = y1_incl < y0;
        let min_x = x0.min(x1_incl);
        let max_x = x0.max(x1_incl);
        let min_y = y0.min(y1_incl);
        let max_y = y0.max(y1_incl);

        let span_w = (max_x - min_x + 1).max(1);
        let span_h = (max_y - min_y + 1).max(1);
        let tw = tex.width as i32;
        let th = tex.height as i32;
        let flip_x = cmd.flip_x() ^ flip_h_geom;
        let flip_y = cmd.flip_y() ^ flip_v_geom;
        let spd = cmd.transparent_pixel_disable();
        let gouraud = self.read_gouraud_table(cmd);
        let clip_mode = self.clip_mode_for(cmd);

        let g_corners = gouraud.map(|g| {
            [
                decode_gouraud_5bit(g[0]),
                decode_gouraud_5bit(g[1]),
                decode_gouraud_5bit(g[2]),
                decode_gouraud_5bit(g[3]),
            ]
        });

        for dy in 0..span_h {
            let sy = min_y + dy;
            let raw_ty = ((dy * th) / span_h).clamp(0, th - 1);
            let ty = if flip_y { th - 1 - raw_ty } else { raw_ty } as usize;
            let v_frac = if span_h > 1 {
                dy as f32 / (span_h - 1) as f32
            } else {
                0.0
            };
            for dx in 0..span_w {
                let sx = min_x + dx;
                let raw_tx = ((dx * tw) / span_w).clamp(0, tw - 1);
                let tx = if flip_x { tw - 1 - raw_tx } else { raw_tx } as usize;
                let px = tex.raw_pixels[ty * (tw as usize) + tx];
                if !spd && px == 0 {
                    continue;
                }
                let g_interp = g_corners.map(|gc| {
                    let u_frac = if span_w > 1 {
                        dx as f32 / (span_w - 1) as f32
                    } else {
                        0.0
                    };
                    bilerp_gouraud(&gc, u_frac, v_frac)
                });
                self.plot_pixel(sx, sy, px, cmd, g_interp, clip_mode, mesh_smooth_alpha);
            }
        }

        let tex_idx = self.intern_captured_texture(tex);
        let fx0 = min_x as f32;
        let fy0 = min_y as f32;
        let fx1 = max_x as f32;
        let fy1 = max_y as f32;
        self.captured_draw.primitives.push(Vdp1CapturedPrimitive {
            kind: Vdp1PrimKind::TexturedQuad,
            verts: [[fx0, fy0], [fx1, fy0], [fx1, fy1], [fx0, fy1]],
            uvs: Self::flip_uvs(flip_x, flip_y),
            q_persp: [1.0, 1.0, 1.0, 1.0],
            cmdpmod: cmd.cmdpmod,
            cmdcolr: cmd.cmdcolr,
            texture_idx: Some(tex_idx),
            gouraud,
            sys_clip: [0, 0, self.sys_clip[0], self.sys_clip[1]],
            user_clip: self.user_clip,
            clip_mode,
        });
    }

    fn draw_distorted_sprite(&mut self, cmd: &Vdp1Command, mesh_smooth_alpha: bool) {
        let Some(tex) = decode_vdp1_sprite_raw(&self.vram, cmd) else {
            return;
        };
        let lx = self.local_coord[0];
        let ly = self.local_coord[1];
        let pts = [
            [cmd.cmdxa + lx, cmd.cmdya + ly],
            [cmd.cmdxb + lx, cmd.cmdyb + ly],
            [cmd.cmdxc + lx, cmd.cmdyc + ly],
            [cmd.cmdxd + lx, cmd.cmdyd + ly],
        ];
        let gouraud = self.read_gouraud_table(cmd);
        let clip_mode = self.clip_mode_for(cmd);
        let flip_x = cmd.flip_x();
        let flip_y = cmd.flip_y();

        self.rasterize_quad_sw(
            pts,
            Some(&tex),
            0,
            cmd,
            gouraud,
            clip_mode,
            flip_x,
            flip_y,
            mesh_smooth_alpha,
        );

        let fverts = [
            [pts[0][0] as f32, pts[0][1] as f32],
            [pts[1][0] as f32, pts[1][1] as f32],
            [pts[2][0] as f32, pts[2][1] as f32],
            [pts[3][0] as f32, pts[3][1] as f32],
        ];
        let q_persp = compute_distorted_quad_q(fverts);
        let tex_idx = self.intern_captured_texture(tex);
        self.captured_draw.primitives.push(Vdp1CapturedPrimitive {
            kind: Vdp1PrimKind::TexturedQuad,
            verts: fverts,
            uvs: Self::flip_uvs(flip_x, flip_y),
            q_persp,
            cmdpmod: cmd.cmdpmod,
            cmdcolr: cmd.cmdcolr,
            texture_idx: Some(tex_idx),
            gouraud,
            sys_clip: [0, 0, self.sys_clip[0], self.sys_clip[1]],
            user_clip: self.user_clip,
            clip_mode,
        });
    }

    fn draw_polygon(&mut self, cmd: &Vdp1Command, mesh_smooth_alpha: bool) {
        let lx = self.local_coord[0];
        let ly = self.local_coord[1];
        let pts = [
            [cmd.cmdxa + lx, cmd.cmdya + ly],
            [cmd.cmdxb + lx, cmd.cmdyb + ly],
            [cmd.cmdxc + lx, cmd.cmdyc + ly],
            [cmd.cmdxd + lx, cmd.cmdyd + ly],
        ];
        let gouraud = self.read_gouraud_table(cmd);
        let clip_mode = self.clip_mode_for(cmd);

        self.rasterize_quad_sw(
            pts,
            None,
            cmd.cmdcolr,
            cmd,
            gouraud,
            clip_mode,
            false,
            false,
            mesh_smooth_alpha,
        );

        let fverts = [
            [pts[0][0] as f32, pts[0][1] as f32],
            [pts[1][0] as f32, pts[1][1] as f32],
            [pts[2][0] as f32, pts[2][1] as f32],
            [pts[3][0] as f32, pts[3][1] as f32],
        ];
        self.captured_draw.primitives.push(Vdp1CapturedPrimitive {
            kind: Vdp1PrimKind::UntexturedQuad,
            verts: fverts,
            uvs: [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
            q_persp: [1.0, 1.0, 1.0, 1.0],
            cmdpmod: cmd.cmdpmod,
            cmdcolr: cmd.cmdcolr,
            texture_idx: None,
            gouraud,
            sys_clip: [0, 0, self.sys_clip[0], self.sys_clip[1]],
            user_clip: self.user_clip,
            clip_mode,
        });
    }

    fn draw_polyline(&mut self, cmd: &Vdp1Command, mesh_smooth_alpha: bool) {
        let lx = self.local_coord[0];
        let ly = self.local_coord[1];
        let pts = [
            [cmd.cmdxa + lx, cmd.cmdya + ly],
            [cmd.cmdxb + lx, cmd.cmdyb + ly],
            [cmd.cmdxc + lx, cmd.cmdyc + ly],
            [cmd.cmdxd + lx, cmd.cmdyd + ly],
        ];
        let gouraud = self.read_gouraud_table(cmd);
        let clip_mode = self.clip_mode_for(cmd);
        let gc = gouraud.map(|g| {
            [
                decode_gouraud_5bit(g[0]),
                decode_gouraud_5bit(g[1]),
                decode_gouraud_5bit(g[2]),
                decode_gouraud_5bit(g[3]),
            ]
        });

        let edges = [(0, 1), (1, 2), (2, 3), (3, 0)];
        for (i0, i1) in edges {
            let gpair = gc.map(|g| (g[i0], g[i1]));
            self.rasterize_line_sw(
                pts[i0][0],
                pts[i0][1],
                pts[i1][0],
                pts[i1][1],
                cmd.cmdcolr,
                cmd,
                gpair,
                clip_mode,
                mesh_smooth_alpha,
            );
        }

        let fverts = [
            [pts[0][0] as f32, pts[0][1] as f32],
            [pts[1][0] as f32, pts[1][1] as f32],
            [pts[2][0] as f32, pts[2][1] as f32],
            [pts[3][0] as f32, pts[3][1] as f32],
        ];
        self.captured_draw.primitives.push(Vdp1CapturedPrimitive {
            kind: Vdp1PrimKind::Polyline,
            verts: fverts,
            uvs: [[0.0, 0.0]; 4],
            q_persp: [1.0; 4],
            cmdpmod: cmd.cmdpmod,
            cmdcolr: cmd.cmdcolr,
            texture_idx: None,
            gouraud,
            sys_clip: [0, 0, self.sys_clip[0], self.sys_clip[1]],
            user_clip: self.user_clip,
            clip_mode,
        });
    }

    fn draw_line(&mut self, cmd: &Vdp1Command, mesh_smooth_alpha: bool) {
        let lx = self.local_coord[0];
        let ly = self.local_coord[1];
        let ax = cmd.cmdxa + lx;
        let ay = cmd.cmdya + ly;
        let bx = cmd.cmdxb + lx;
        let by = cmd.cmdyb + ly;
        let gouraud = self.read_gouraud_table(cmd);
        let clip_mode = self.clip_mode_for(cmd);
        let gpair = gouraud.map(|g| (decode_gouraud_5bit(g[0]), decode_gouraud_5bit(g[1])));

        self.rasterize_line_sw(
            ax,
            ay,
            bx,
            by,
            cmd.cmdcolr,
            cmd,
            gpair,
            clip_mode,
            mesh_smooth_alpha,
        );

        let fverts = [
            [ax as f32, ay as f32],
            [bx as f32, by as f32],
            [bx as f32, by as f32],
            [ax as f32, ay as f32],
        ];
        self.captured_draw.primitives.push(Vdp1CapturedPrimitive {
            kind: Vdp1PrimKind::Line,
            verts: fverts,
            uvs: [[0.0, 0.0]; 4],
            q_persp: [1.0; 4],
            cmdpmod: cmd.cmdpmod,
            cmdcolr: cmd.cmdcolr,
            texture_idx: None,
            gouraud,
            sys_clip: [0, 0, self.sys_clip[0], self.sys_clip[1]],
            user_clip: self.user_clip,
            clip_mode,
        });
    }

    /// Gap-free Saturn VDP1 quad rasterizer:
    /// - Fast direct scanline path for axis-aligned rectangles (`[min_x..=max_x] × [min_y..=max_y]`).
    /// - Exact integer edge-equation scanline 2-triangle rasterization (with projective homography
    ///   UV interpolation `q_persp` and interior-diagonal selection for concave quads) plus
    ///   Bresenham perimeter reinforcement for 1px slivers/degenerate quads, backed by a reusable
    ///   visited-pixel bitset so half-transparent, shadow, and smooth-mesh pixels are never
    ///   double-blended and distorted perspective quads have zero 1px diagonal holes.
    #[allow(clippy::too_many_arguments)]
    fn rasterize_quad_sw(
        &mut self,
        pts: [[i32; 2]; 4],
        tex: Option<&Vdp1CapturedTexture>,
        solid_color: u16,
        cmd: &Vdp1Command,
        gouraud: Option<[u16; 4]>,
        clip_mode: Vdp1ClipMode,
        flip_x: bool,
        flip_y: bool,
        mesh_smooth_alpha: bool,
    ) {
        let max_x_fb = self.sys_clip[0].min(self.regs.fb_stride_pixels() as i32 - 1);
        let max_y_fb = self.sys_clip[1].min(self.regs.fb_max_height() as i32 - 1);
        if max_x_fb < 0 || max_y_fb < 0 {
            return;
        }
        let raw_min_x = pts[0][0].min(pts[1][0]).min(pts[2][0]).min(pts[3][0]);
        let raw_max_x = pts[0][0].max(pts[1][0]).max(pts[2][0]).max(pts[3][0]);
        let raw_min_y = pts[0][1].min(pts[1][1]).min(pts[2][1]).min(pts[3][1]);
        let raw_max_y = pts[0][1].max(pts[1][1]).max(pts[2][1]).max(pts[3][1]);
        if raw_max_x < 0 || raw_min_x > max_x_fb || raw_max_y < 0 || raw_min_y > max_y_fb {
            return;
        }
        let bb_min_x = raw_min_x.max(0);
        let bb_max_x = raw_max_x.min(max_x_fb);
        let bb_min_y = raw_min_y.max(0);
        let bb_max_y = raw_max_y.min(max_y_fb);

        let g_corners = gouraud.map(|g| {
            [
                decode_gouraud_5bit(g[0]),
                decode_gouraud_5bit(g[1]),
                decode_gouraud_5bit(g[2]),
                decode_gouraud_5bit(g[3]),
            ]
        });
        let spd = cmd.transparent_pixel_disable();

        // Fast path: axis-aligned rectangle (`A-B` and `D-C` horizontal, `A-D` and `B-C` vertical).
        let [a, b, c, d] = pts;
        if a[1] == b[1] && d[1] == c[1] && a[0] == d[0] && b[0] == c[0] {
            if tex.is_none() && g_corners.is_none() {
                for py in bb_min_y..=bb_max_y {
                    for px in bb_min_x..=bb_max_x {
                        self.plot_pixel(px, py, solid_color, cmd, None, clip_mode, mesh_smooth_alpha);
                    }
                }
                return;
            }
            let dx = b[0] - a[0];
            let dy = d[1] - a[1];
            let inv_dx = if dx != 0 { 1.0 / dx as f32 } else { 0.0 };
            let inv_dy = if dy != 0 { 1.0 / dy as f32 } else { 0.0 };
            for py in bb_min_y..=bb_max_y {
                let v_frac = if dy != 0 {
                    (py - a[1]) as f32 * inv_dy
                } else {
                    0.0
                };
                for px in bb_min_x..=bb_max_x {
                    let u_frac = if dx != 0 {
                        (px - a[0]) as f32 * inv_dx
                    } else {
                        0.0
                    };
                    let px_val = match tex {
                        Some(t) => {
                            let s = sample_tex(t, u_frac, v_frac, flip_x, flip_y);
                            if !spd && s == 0 {
                                continue;
                            }
                            s
                        }
                        None => solid_color,
                    };
                    let g_val = g_corners.map(|gc| bilerp_gouraud(&gc, u_frac, v_frac));
                    self.plot_pixel(px, py, px_val, cmd, g_val, clip_mode, mesh_smooth_alpha);
                }
            }
            return;
        }

        // Reusable visited-pixel bitset across the clipped bounding box prevents any double-blending
        // along the shared triangle diagonal or perimeter reinforcement edges.
        let bb_w = (bb_max_x - bb_min_x + 1) as usize;
        let bb_h = (bb_max_y - bb_min_y + 1) as usize;
        let vis_bytes = (bb_w * bb_h).div_ceil(8);
        let mut visited = core::mem::take(&mut self.raster_visited);
        visited.clear();
        visited.resize(vis_bytes, 0);

        let fverts = [
            [a[0] as f32, a[1] as f32],
            [b[0] as f32, b[1] as f32],
            [c[0] as f32, c[1] as f32],
            [d[0] as f32, d[1] as f32],
        ];
        let q_persp = if tex.is_some() {
            compute_distorted_quad_q(fverts)
        } else {
            [1.0; 4]
        };
        let uvs = [[0.0f32, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        let g_arr = g_corners.unwrap_or([[16, 16, 16]; 4]);
        let has_gouraud = g_corners.is_some();

        let verts = [
            QuadRasterVert::new(a, uvs[0], q_persp[0], g_arr[0]),
            QuadRasterVert::new(b, uvs[1], q_persp[1], g_arr[1]),
            QuadRasterVert::new(c, uvs[2], q_persp[2], g_arr[2]),
            QuadRasterVert::new(d, uvs[3], q_persp[3], g_arr[3]),
        ];

        // Choose interior diagonal: split along B-D when concave specifically at B or D, else A-C.
        let cross = |p: [i32; 2], q_pt: [i32; 2], r: [i32; 2]| -> i64 {
            (q_pt[0] - p[0]) as i64 * (r[1] - q_pt[1]) as i64
                - (q_pt[1] - p[1]) as i64 * (r[0] - q_pt[0]) as i64
        };
        let c0 = cross(d, a, b);
        let c1 = cross(a, b, c);
        let c2 = cross(b, c, d);
        let c3 = cross(c, d, a);
        let split_bd = (c0 > 0 && c2 > 0 && ((c1 < 0 && c3 >= 0) || (c3 < 0 && c1 >= 0)))
            || (c0 < 0 && c2 < 0 && ((c1 > 0 && c3 <= 0) || (c3 > 0 && c1 <= 0)));
        let tris: [(usize, usize, usize); 2] = if split_bd {
            [(0, 1, 3), (1, 2, 3)]
        } else {
            [(0, 1, 2), (0, 2, 3)]
        };

        for (i0, i1, i2) in tris {
            self.rasterize_quad_triangle_sw(
                verts[i0],
                verts[i1],
                verts[i2],
                bb_min_x,
                bb_max_x,
                bb_min_y,
                bb_max_y,
                bb_w,
                &mut visited,
                tex,
                solid_color,
                cmd,
                has_gouraud,
                clip_mode,
                flip_x,
                flip_y,
                mesh_smooth_alpha,
            );
        }

        // Reinforce the 4 inclusive perimeter edges via Bresenham so thin 1px slivers, acute tips,
        // and degenerate zero-area polygons remain continuous with zero double-blending.
        for (i0, i1) in [(0usize, 1usize), (1, 2), (2, 3), (3, 0)] {
            self.rasterize_quad_edge_sw(
                verts[i0],
                verts[i1],
                bb_min_x,
                bb_max_x,
                bb_min_y,
                bb_max_y,
                bb_w,
                &mut visited,
                tex,
                solid_color,
                cmd,
                has_gouraud,
                clip_mode,
                flip_x,
                flip_y,
                mesh_smooth_alpha,
            );
        }

        self.raster_visited = visited;
    }

    #[allow(clippy::too_many_arguments)]
    fn rasterize_quad_triangle_sw(
        &mut self,
        v0: QuadRasterVert,
        mut v1: QuadRasterVert,
        mut v2: QuadRasterVert,
        bb_min_x: i32,
        bb_max_x: i32,
        bb_min_y: i32,
        bb_max_y: i32,
        bb_w: usize,
        visited: &mut [u8],
        tex: Option<&Vdp1CapturedTexture>,
        solid_color: u16,
        cmd: &Vdp1Command,
        has_gouraud: bool,
        clip_mode: Vdp1ClipMode,
        flip_x: bool,
        flip_y: bool,
        mesh_smooth_alpha: bool,
    ) {
        let mut area2 = (v1.x - v0.x) as i64 * (v2.y - v0.y) as i64
            - (v1.y - v0.y) as i64 * (v2.x - v0.x) as i64;
        if area2 == 0 {
            return;
        }
        if area2 < 0 {
            core::mem::swap(&mut v1, &mut v2);
            area2 = -area2;
        }

        let ty_min = v0.y.min(v1.y).min(v2.y).max(bb_min_y);
        let ty_max = v0.y.max(v1.y).max(v2.y).min(bb_max_y);
        let tx_min = v0.x.min(v1.x).min(v2.x).max(bb_min_x) as i64;
        let tx_max = v0.x.max(v1.x).max(v2.x).min(bb_max_x) as i64;
        if ty_min > ty_max || tx_min > tx_max {
            return;
        }

        // Exact integer edge equations: `e_k(px, py) = a_k * px + b_k * py + c_k >= 0`.
        let a0 = (v1.y - v2.y) as i64;
        let b0 = (v2.x - v1.x) as i64;
        let c0 = v1.x as i64 * v2.y as i64 - v1.y as i64 * v2.x as i64;

        let a1 = (v2.y - v0.y) as i64;
        let b1 = (v0.x - v2.x) as i64;
        let c1 = v2.x as i64 * v0.y as i64 - v2.y as i64 * v0.x as i64;

        let a2 = (v0.y - v1.y) as i64;
        let b2 = (v1.x - v0.x) as i64;
        let c2 = v0.x as i64 * v1.y as i64 - v0.y as i64 * v1.x as i64;

        let inv_area2 = 1.0 / area2 as f32;
        let spd = cmd.transparent_pixel_disable();

        for py in ty_min..=ty_max {
            let py64 = py as i64;
            let r0 = b0 * py64 + c0;
            let r1 = b1 * py64 + c1;
            let r2 = b2 * py64 + c2;

            let mut sx_min = tx_min;
            let mut sx_max = tx_max;
            for (a, r) in [(a0, r0), (a1, r1), (a2, r2)] {
                if a == 0 {
                    if r < 0 {
                        sx_min = 1;
                        sx_max = 0;
                        break;
                    }
                } else if a > 0 {
                    let lo = -r.div_euclid(a);
                    if lo > sx_min {
                        sx_min = lo;
                    }
                } else {
                    let hi = r.div_euclid(-a);
                    if hi < sx_max {
                        sx_max = hi;
                    }
                }
            }
            if sx_min > sx_max {
                continue;
            }

            let mut e0 = a0 * sx_min + r0;
            let mut e1 = a1 * sx_min + r1;
            let mut e2 = a2 * sx_min + r2;
            let row_vis_base = (py - bb_min_y) as usize * bb_w;

            for px in (sx_min as i32)..=(sx_max as i32) {
                let bit_idx = row_vis_base + (px - bb_min_x) as usize;
                let byte = &mut visited[bit_idx >> 3];
                let mask = 1u8 << (bit_idx & 7);
                if (*byte & mask) == 0 {
                    *byte |= mask;
                    let px_val = if let Some(t) = tex {
                        let f0 = e0 as f32;
                        let f1 = e1 as f32;
                        let f2 = e2 as f32;
                        let q_sum = f0 * v0.q + f1 * v1.q + f2 * v2.q;
                        let inv_q = if q_sum > 1e-6 { 1.0 / q_sum } else { 0.0 };
                        let u = (f0 * v0.uq + f1 * v1.uq + f2 * v2.uq) * inv_q;
                        let v = (f0 * v0.vq + f1 * v1.vq + f2 * v2.vq) * inv_q;
                        let s = sample_tex(t, u, v, flip_x, flip_y);
                        if !spd && s == 0 {
                            e0 += a0;
                            e1 += a1;
                            e2 += a2;
                            continue;
                        }
                        s
                    } else {
                        solid_color
                    };

                    let g_val = if has_gouraud {
                        let w0 = e0 as f32 * inv_area2;
                        let w1 = e1 as f32 * inv_area2;
                        let w2 = e2 as f32 * inv_area2;
                        Some([
                            clamp_i32(
                                (w0 * v0.g[0] as f32
                                    + w1 * v1.g[0] as f32
                                    + w2 * v2.g[0] as f32
                                    + 0.5) as i32,
                                0,
                                31,
                            ),
                            clamp_i32(
                                (w0 * v0.g[1] as f32
                                    + w1 * v1.g[1] as f32
                                    + w2 * v2.g[1] as f32
                                    + 0.5) as i32,
                                0,
                                31,
                            ),
                            clamp_i32(
                                (w0 * v0.g[2] as f32
                                    + w1 * v1.g[2] as f32
                                    + w2 * v2.g[2] as f32
                                    + 0.5) as i32,
                                0,
                                31,
                            ),
                        ])
                    } else {
                        None
                    };
                    self.plot_pixel(px, py, px_val, cmd, g_val, clip_mode, mesh_smooth_alpha);
                }
                e0 += a0;
                e1 += a1;
                e2 += a2;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn rasterize_quad_edge_sw(
        &mut self,
        v0: QuadRasterVert,
        v1: QuadRasterVert,
        bb_min_x: i32,
        bb_max_x: i32,
        bb_min_y: i32,
        bb_max_y: i32,
        bb_w: usize,
        visited: &mut [u8],
        tex: Option<&Vdp1CapturedTexture>,
        solid_color: u16,
        cmd: &Vdp1Command,
        has_gouraud: bool,
        clip_mode: Vdp1ClipMode,
        flip_x: bool,
        flip_y: bool,
        mesh_smooth_alpha: bool,
    ) {
        let dx = (v1.x - v0.x).abs();
        let dy = (v1.y - v0.y).abs();
        let sx = if v0.x < v1.x { 1 } else { -1 };
        let sy = if v0.y < v1.y { 1 } else { -1 };
        let steps = dx.max(dy).clamp(0, 4096);
        let spd = cmd.transparent_pixel_disable();

        let mut x = v0.x;
        let mut y = v0.y;
        let mut err = dx - dy;

        for i in 0..=steps {
            if x >= bb_min_x && x <= bb_max_x && y >= bb_min_y && y <= bb_max_y {
                let bit_idx = (y - bb_min_y) as usize * bb_w + (x - bb_min_x) as usize;
                let byte = &mut visited[bit_idx >> 3];
                let mask = 1u8 << (bit_idx & 7);
                if (*byte & mask) == 0 {
                    *byte |= mask;
                    let t = if steps > 0 {
                        i as f32 / steps as f32
                    } else {
                        0.0
                    };
                    let t0 = 1.0 - t;
                    let px_val = if let Some(tex_ref) = tex {
                        let q_sum = t0 * v0.q + t * v1.q;
                        let inv_q = if q_sum > 1e-6 { 1.0 / q_sum } else { 0.0 };
                        let u = (t0 * v0.uq + t * v1.uq) * inv_q;
                        let v = (t0 * v0.vq + t * v1.vq) * inv_q;
                        let s = sample_tex(tex_ref, u, v, flip_x, flip_y);
                        if !spd && s == 0 {
                            if x == v1.x && y == v1.y {
                                break;
                            }
                            let e2 = err * 2;
                            if e2 > -dy {
                                err -= dy;
                                x += sx;
                            }
                            if e2 < dx {
                                err += dx;
                                y += sy;
                            }
                            continue;
                        }
                        s
                    } else {
                        solid_color
                    };

                    let g_val = if has_gouraud {
                        Some([
                            clamp_i32((t0 * v0.g[0] as f32 + t * v1.g[0] as f32 + 0.5) as i32, 0, 31),
                            clamp_i32((t0 * v0.g[1] as f32 + t * v1.g[1] as f32 + 0.5) as i32, 0, 31),
                            clamp_i32((t0 * v0.g[2] as f32 + t * v1.g[2] as f32 + 0.5) as i32, 0, 31),
                        ])
                    } else {
                        None
                    };
                    self.plot_pixel(x, y, px_val, cmd, g_val, clip_mode, mesh_smooth_alpha);
                }
            }
            if x == v1.x && y == v1.y {
                break;
            }
            let e2 = err * 2;
            if e2 > -dy {
                err -= dy;
                x += sx;
            }
            if e2 < dx {
                err += dx;
                y += sy;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn rasterize_line_sw(
        &mut self,
        x0: i32,
        y0: i32,
        x1: i32,
        y1: i32,
        color: u16,
        cmd: &Vdp1Command,
        gpair: Option<([i32; 3], [i32; 3])>,
        clip_mode: Vdp1ClipMode,
        mesh_smooth_alpha: bool,
    ) {
        let dx = (x1 - x0).abs();
        let dy = (y1 - y0).abs();
        let sx = if x0 < x1 { 1 } else { -1 };
        let sy = if y0 < y1 { 1 } else { -1 };
        let steps = dx.max(dy).clamp(0, 2048);

        let mut x = x0;
        let mut y = y0;
        let mut err = dx - dy;

        for i in 0..=steps {
            let g_val = gpair.map(|(ga, gb)| {
                let t = if steps > 0 {
                    i as f32 / steps as f32
                } else {
                    0.0
                };
                [
                    clamp_i32((ga[0] as f32 + (gb[0] - ga[0]) as f32 * t + 0.5) as i32, 0, 31),
                    clamp_i32((ga[1] as f32 + (gb[1] - ga[1]) as f32 * t + 0.5) as i32, 0, 31),
                    clamp_i32((ga[2] as f32 + (gb[2] - ga[2]) as f32 * t + 0.5) as i32, 0, 31),
                ]
            });
            self.plot_pixel(x, y, color, cmd, g_val, clip_mode, mesh_smooth_alpha);
            if x == x1 && y == y1 {
                break;
            }
            let e2 = err * 2;
            if e2 > -dy {
                err -= dy;
                x += sx;
            }
            if e2 < dx {
                err += dx;
                y += sy;
            }
        }
    }
}

#[derive(Copy, Clone)]
struct QuadRasterVert {
    x: i32,
    y: i32,
    uq: f32,
    vq: f32,
    q: f32,
    g: [i32; 3],
}

impl QuadRasterVert {
    #[inline]
    fn new(pt: [i32; 2], uv: [f32; 2], q: f32, g: [i32; 3]) -> Self {
        Self {
            x: pt[0],
            y: pt[1],
            uq: uv[0] * q,
            vq: uv[1] * q,
            q,
            g,
        }
    }
}

#[inline]
fn sample_tex(tex: &Vdp1CapturedTexture, u: f32, v: f32, flip_x: bool, flip_y: bool) -> u16 {
    let w = tex.width as i32;
    let h = tex.height as i32;
    if w <= 0 || h <= 0 {
        return 0;
    }
    let su = if flip_x { 1.0 - u } else { u }.clamp(0.0, 1.0);
    let sv = if flip_y { 1.0 - v } else { v }.clamp(0.0, 1.0);
    let tx = clamp_i32((su * (w as f32 - 1e-4)) as i32, 0, w - 1) as usize;
    let ty = clamp_i32((sv * (h as f32 - 1e-4)) as i32, 0, h - 1) as usize;
    tex.raw_pixels[ty * (w as usize) + tx]
}

#[inline]
fn bilerp_gouraud(gc: &[[i32; 3]; 4], u: f32, v: f32) -> [i32; 3] {
    let mut out = [16i32; 3];
    for ch in 0..3 {
        let top = gc[0][ch] as f32 + (gc[1][ch] - gc[0][ch]) as f32 * u;
        let bot = gc[3][ch] as f32 + (gc[2][ch] - gc[3][ch]) as f32 * u;
        let val = top + (bot - top) * v;
        out[ch] = clamp_i32((val + 0.5) as i32, 0, 31);
    }
    out
}
