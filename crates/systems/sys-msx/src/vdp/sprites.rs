// SPDX-License-Identifier: MIT
//! TMS9918A Sprite Mode 1 (4/line) & V9938/V9958 Sprite Mode 2 (8/line, color-per-line, CC/IC/EC)
//! scanline evaluator and renderer. Zero heap allocations per scanline.

use super::palette::{G7_SPRITE_GRB332, GRB332_LUT};
use super::{ScreenMode, Vdp, VdpChip};

/// Evaluated sprite entry latched on the stack for a single scanline (max 8 in Mode 2).
#[derive(Copy, Clone, Default)]
struct ActiveSprite {
    x: i16,
    pattern_bits: u16,
    color: u8,
    cc: bool,
    ic: bool,
    magnified: bool,
    width_px: u8,
}

impl Vdp {
    /// Renders sprites onto a single active scanline `y` (`0..active_lines`), writing RGBA8888
    /// pixels into `row_rgba` (`width * 4` bytes, `width = 256` or `512`).
    pub(crate) fn render_sprites_line(&mut self, y: u16, width: usize, row_rgba: &mut [u8]) {
        let mode = self.screen_mode();
        // Text modes have no sprites; V9938/V9958 R#8 bit 1 (SPD) disables sprites.
        if matches!(mode, ScreenMode::Text1 | ScreenMode::Text2) {
            return;
        }
        if self.chip != VdpChip::Tms9918a && (self.regs[8] & 0x02) != 0 {
            return;
        }

        if mode.uses_sprite_mode_2() && self.chip != VdpChip::Tms9918a {
            self.render_sprite_mode_2(y, mode, width, row_rgba);
        } else {
            self.render_sprite_mode_1(y, width, row_rgba);
        }
    }

    /// Sprite Mode 1 (TMS9918A & V9938/V9958 Screens 1, 2, 3): 4 sprites/line, `Y=208` terminator.
    fn render_sprite_mode_1(&mut self, y: u16, width: usize, row_rgba: &mut [u8]) {
        let sat_base = self.sprite_attr_base_mode1();
        let sgt_base = self.sprite_gen_base();
        let size_16 = (self.regs[1] & 0x02) != 0;
        let magnified = (self.regs[1] & 0x01) != 0;
        let sprite_h: u16 = match (size_16, magnified) {
            (false, false) => 8,
            (false, true) | (true, false) => 16,
            (true, true) => 32,
        };
        let vscroll = if self.chip == VdpChip::Tms9918a {
            0u8
        } else {
            self.regs[23]
        };
        let eff_y = ((y as u8).wrapping_add(vscroll)) as u16;
        let tp_opaque = self.chip != VdpChip::Tms9918a && (self.regs[8] & 0x20) != 0;

        let mut active = [ActiveSprite::default(); 4];
        let mut count = 0usize;
        let mut last_checked = 31u8;

        for idx in 0..32u32 {
            let entry_addr = (sat_base + idx * 4) & self.vram_mask;
            let raw_y = self.vram_read_logical(entry_addr);
            if raw_y == 208 {
                last_checked = idx as u8;
                break;
            }
            let top = raw_y.wrapping_add(1);
            let dy = (eff_y as u8).wrapping_sub(top);
            if u16::from(dy) >= sprite_h {
                continue;
            }

            if count >= 4 {
                if !self.status_5th_sprite {
                    self.status_5th_sprite = true;
                    self.status_5th_sprite_num = idx as u8;
                }
                break;
            }

            let raw_x = self.vram_read_logical((entry_addr + 1) & self.vram_mask);
            let mut pat = self.vram_read_logical((entry_addr + 2) & self.vram_mask);
            let attr = self.vram_read_logical((entry_addr + 3) & self.vram_mask);

            let row_in_sprite = if magnified { dy >> 1 } else { dy };
            if size_16 {
                pat &= 0xFC;
            }
            let pat_addr =
                (sgt_base + u32::from(pat) * 8 + u32::from(row_in_sprite)) & self.vram_mask;
            let hi = self.vram_read_logical(pat_addr);
            let lo = if size_16 {
                self.vram_read_logical((pat_addr + 16) & self.vram_mask)
            } else {
                0
            };
            let bits = (u16::from(hi) << 8) | u16::from(lo);
            let x = i16::from(raw_x) - if (attr & 0x80) != 0 { 32 } else { 0 };

            active[count] = ActiveSprite {
                x,
                pattern_bits: bits,
                color: attr & 0x0F,
                cc: false,
                ic: false,
                magnified,
                width_px: if size_16 { 16 } else { 8 },
            };
            count += 1;
            last_checked = idx as u8;
        }

        if !self.status_5th_sprite {
            self.status_5th_sprite_num = last_checked;
        }

        // Track pixel occupancy (256 logical dots) for priority & collision detection.
        let mut occupied = [false; 256];
        let mut drawn = [false; 256];
        let scale = if width == 512 { 2usize } else { 1usize };

        for sp in active.iter().take(count) {
            let total_px = if sp.magnified {
                i16::from(sp.width_px) * 2
            } else {
                i16::from(sp.width_px)
            };
            for px in 0..total_px {
                let sx = sp.x + px;
                if !(0..256).contains(&sx) {
                    continue;
                }
                let bit_idx = if sp.magnified { px >> 1 } else { px } as u32;
                let set = (sp.pattern_bits & (0x8000u16 >> bit_idx)) != 0;
                if !set {
                    continue;
                }
                let ux = sx as usize;
                if occupied[ux] {
                    if !self.status_collision {
                        self.status_collision = true;
                        self.collision_x = (sx as u16) + 12;
                        self.collision_y = y + 8;
                    }
                } else {
                    occupied[ux] = true;
                }

                if !drawn[ux] && (sp.color != 0 || tp_opaque) {
                    drawn[ux] = true;
                    let rgba = self.palette_rgba[sp.color as usize];
                    let base = ux * scale * 4;
                    row_rgba[base..base + 4].copy_from_slice(&rgba);
                    if scale == 2 {
                        row_rgba[base + 4..base + 8].copy_from_slice(&rgba);
                    }
                }
            }
        }
    }

    /// Sprite Mode 2 (V9938/V9958 Screens 4..12): 8 sprites/line, `Y=216` terminator, per-line
    /// color table at `SAT - 0x200`, `CC` (color combine OR), `IC` (ignore collision), `EC`.
    fn render_sprite_mode_2(
        &mut self,
        y: u16,
        mode: ScreenMode,
        width: usize,
        row_rgba: &mut [u8],
    ) {
        let sat_base = self.sprite_attr_base_mode2();
        let sct_base = sat_base.wrapping_sub(0x200) & self.vram_mask;
        let sgt_base = self.sprite_gen_base();
        let size_16 = (self.regs[1] & 0x02) != 0;
        let magnified = (self.regs[1] & 0x01) != 0;
        let sprite_h: u16 = match (size_16, magnified) {
            (false, false) => 8,
            (false, true) | (true, false) => 16,
            (true, true) => 32,
        };
        let eff_y = ((y as u8).wrapping_add(self.regs[23])) as u16;
        let tp_opaque = (self.regs[8] & 0x20) != 0;

        let mut active = [ActiveSprite::default(); 8];
        let mut count = 0usize;
        let mut last_checked = 31u8;

        for idx in 0..32u32 {
            let entry_addr = (sat_base + idx * 4) & self.vram_mask;
            let raw_y = self.vram_read_logical(entry_addr);
            if raw_y == 216 {
                last_checked = idx as u8;
                break;
            }
            let top = raw_y.wrapping_add(1);
            let dy = (eff_y as u8).wrapping_sub(top);
            if u16::from(dy) >= sprite_h {
                continue;
            }

            if count >= 8 {
                if !self.status_5th_sprite {
                    self.status_5th_sprite = true;
                    self.status_5th_sprite_num = idx as u8;
                }
                break;
            }

            let raw_x = self.vram_read_logical((entry_addr + 1) & self.vram_mask);
            let mut pat = self.vram_read_logical((entry_addr + 2) & self.vram_mask);
            let row_in_sprite = if magnified { dy >> 1 } else { dy };
            // Per-line color attribute from Sprite Color Table (16 bytes per sprite).
            let color_byte = self.vram_read_logical(
                (sct_base + idx * 16 + u32::from(row_in_sprite)) & self.vram_mask,
            );

            if size_16 {
                pat &= 0xFC;
            }
            let pat_addr =
                (sgt_base + u32::from(pat) * 8 + u32::from(row_in_sprite)) & self.vram_mask;
            let hi = self.vram_read_logical(pat_addr);
            let lo = if size_16 {
                self.vram_read_logical((pat_addr + 16) & self.vram_mask)
            } else {
                0
            };
            let bits = (u16::from(hi) << 8) | u16::from(lo);
            let ec = (color_byte & 0x80) != 0;
            let cc = (color_byte & 0x40) != 0;
            let ic = (color_byte & 0x20) != 0;
            let x = i16::from(raw_x) - if ec { 32 } else { 0 };

            active[count] = ActiveSprite {
                x,
                pattern_bits: bits,
                color: color_byte & 0x0F,
                cc,
                ic,
                magnified,
                width_px: if size_16 { 16 } else { 8 },
            };
            count += 1;
            last_checked = idx as u8;
        }

        if !self.status_5th_sprite {
            self.status_5th_sprite_num = last_checked;
        }

        // Per-pixel Sprite Mode 2 compositing:
        // - First non-CC sprite sets base color and claims priority; subsequent CC=1 sprites
        //   attached to that non-CC sprite OR their color into it until the next non-CC sprite.
        // - Non-CC, non-IC sprites colliding on the same X pixel trigger `C` + `S#3..S#6`.
        let mut final_color = [0u8; 256];
        let mut has_pixel = [false; 256];
        let mut can_combine = [false; 256];
        let mut collision_owner = [false; 256];

        for sp in active.iter().take(count) {
            let total_px = if sp.magnified {
                i16::from(sp.width_px) * 2
            } else {
                i16::from(sp.width_px)
            };
            for px in 0..total_px {
                let sx = sp.x + px;
                if !(0..256).contains(&sx) {
                    continue;
                }
                let bit_idx = if sp.magnified { px >> 1 } else { px } as u32;
                let set = (sp.pattern_bits & (0x8000u16 >> bit_idx)) != 0;
                if !set {
                    continue;
                }
                let ux = sx as usize;

                if sp.cc {
                    // Color Combine: OR color only onto a preceding non-CC sprite that is still
                    // accepting CC layers.
                    if can_combine[ux] {
                        final_color[ux] |= sp.color;
                    }
                } else if sp.color != 0 || tp_opaque {
                    // Standard opaque (non-CC) sprite: check collision unless IC=1.
                    if !sp.ic {
                        if collision_owner[ux] {
                            if !self.status_collision {
                                self.status_collision = true;
                                self.collision_x = (sx as u16) + 12;
                                self.collision_y = y + 8;
                            }
                        } else {
                            collision_owner[ux] = true;
                        }
                    }

                    if !has_pixel[ux] {
                        has_pixel[ux] = true;
                        can_combine[ux] = true;
                        final_color[ux] = sp.color;
                    } else {
                        // A lower-priority non-CC sprite closes CC combining for this pixel.
                        can_combine[ux] = false;
                    }
                }
            }
        }

        let mask_left_8 = self.chip == VdpChip::V9958 && (self.regs[25] & 0x02) != 0;
        let x_start = if mask_left_8 { 8usize } else { 0usize };
        let scale = if width == 512 { 2usize } else { 1usize };

        for ux in x_start..256 {
            if !has_pixel[ux] {
                continue;
            }
            let c = final_color[ux] & 0x0F;
            if c == 0 && !tp_opaque {
                continue;
            }
            let rgba = match mode {
                ScreenMode::Graphics7 | ScreenMode::Yae | ScreenMode::Yjk => {
                    GRB332_LUT[G7_SPRITE_GRB332[c as usize] as usize]
                }
                ScreenMode::Graphics5 => {
                    // Screen 6 (512px 2bpp): even pixel uses bits 3..2, odd uses bits 1..0!
                    let base = ux * 2 * 4;
                    let c_even = ((c >> 2) & 0x03) as usize;
                    let c_odd = (c & 0x03) as usize;
                    row_rgba[base..base + 4].copy_from_slice(&self.palette_rgba[c_even]);
                    row_rgba[base + 4..base + 8].copy_from_slice(&self.palette_rgba[c_odd]);
                    continue;
                }
                _ => self.palette_rgba[c as usize],
            };
            let base = ux * scale * 4;
            row_rgba[base..base + 4].copy_from_slice(&rgba);
            if scale == 2 {
                row_rgba[base + 4..base + 8].copy_from_slice(&rgba);
            }
        }
    }
}
