// SPDX-License-Identifier: MIT
//! Zero-allocation scanline renderers for all MSX1/MSX2/MSX2+ display modes (Screens 0..=12),
//! vertical scroll (`R#23`), V9958 2-page horizontal smooth scroll (`R#25..=R#27`), and
//! interlaced double-height output (`256×424` / `512×424`).

use super::palette::{decode_yae_scanline, decode_yjk_scanline, GRB332_LUT};
use super::{ScreenMode, Vdp, VdpChip};

impl Vdp {
    /// Renders active display scanline `y` (`0..active_lines`) into the internal RGBA8888
    /// framebuffer. Performs zero heap allocations.
    pub(crate) fn render_scanline(&mut self, y: u16) {
        let mode = self.screen_mode();
        let width = mode.pixel_width() as usize;
        let interlaced = self.is_interlaced();
        let dst_row = if interlaced {
            (usize::from(y) * 2) + usize::from(self.odd_field)
        } else {
            usize::from(y)
        };
        let row_bytes = width * 4;
        let row_offset = dst_row * row_bytes;
        if row_offset + row_bytes > self.framebuffer.len() {
            return;
        }

        // Stack scratch row keeps borrow checker clean without touching heap memory.
        let mut line_rgba = [0u8; 512 * 4];
        let row_slice = &mut line_rgba[..row_bytes];

        // Blanked display (`R#1` bit 6 = 0): fill entire scanline with backdrop color.
        if (self.regs[1] & 0x40) == 0 {
            let bg = self.backdrop_rgba(mode);
            fill_rgba(row_slice, bg);
            self.framebuffer[row_offset..row_offset + row_bytes].copy_from_slice(row_slice);
            return;
        }

        match mode {
            ScreenMode::Text1 => self.render_text1(y, row_slice),
            ScreenMode::Text2 => self.render_text2(y, row_slice),
            ScreenMode::Graphics1 => self.render_graphics1(y, row_slice),
            ScreenMode::Graphics2 => self.render_graphics2_or_3(y, false, row_slice),
            ScreenMode::Multicolor => self.render_multicolor(y, row_slice),
            ScreenMode::Graphics3 => self.render_graphics2_or_3(y, true, row_slice),
            ScreenMode::Graphics4 => self.render_graphics4(y, row_slice),
            ScreenMode::Graphics5 => self.render_graphics5(y, row_slice),
            ScreenMode::Graphics6 => self.render_graphics6(y, row_slice),
            ScreenMode::Graphics7 => self.render_graphics7(y, row_slice),
            ScreenMode::Yae => self.render_yjk_or_yae(y, true, row_slice),
            ScreenMode::Yjk => self.render_yjk_or_yae(y, false, row_slice),
        }

        // Overlay sprites on top of background (Screens 1..12).
        self.render_sprites_line(y, width, row_slice);

        // V9958 R#25 bit 1 (MSK): mask leftmost 8 (or 16 in 512px mode) pixels with backdrop.
        if self.chip == VdpChip::V9958
            && (self.regs[25] & 0x02) != 0
            && !matches!(mode, ScreenMode::Text1 | ScreenMode::Text2)
        {
            let mask_px = if width == 512 { 16 } else { 8 };
            let bg = self.backdrop_rgba(mode);
            fill_rgba(&mut row_slice[..mask_px * 4], bg);
        }

        self.framebuffer[row_offset..row_offset + row_bytes].copy_from_slice(row_slice);
    }

    #[inline]
    fn backdrop_rgba(&self, mode: ScreenMode) -> [u8; 4] {
        match mode {
            ScreenMode::Graphics7 | ScreenMode::Yae | ScreenMode::Yjk => {
                GRB332_LUT[self.regs[7] as usize]
            }
            ScreenMode::Graphics5 => self.palette_rgba[(self.regs[7] & 0x03) as usize],
            _ => self.palette_rgba[(self.regs[7] & 0x0F) as usize],
        }
    }

    #[inline]
    fn effective_bitmap_page(&self, page_mask: u8) -> u32 {
        let mut page = (self.regs[2] >> 5) & page_mask;
        // V9938/V9958 interlaced Even/Odd page alternation (`R#9` bits 3 & 2: IL=1, EO=1).
        if self.chip != VdpChip::Tms9918a && (self.regs[9] & 0x0C) == 0x0C {
            page = (page & !1) | u8::from(self.odd_field);
        }
        u32::from(page & page_mask)
    }

    /// Screen 0 (40-column Text 1): 40 × 6 = 240 active pixels centered in 256px (8px side borders).
    fn render_text1(&self, y: u16, row: &mut [u8]) {
        let fg = self.palette_rgba[((self.regs[7] >> 4) & 0x0F) as usize];
        let bg = self.palette_rgba[(self.regs[7] & 0x0F) as usize];
        fill_rgba(row, bg);

        let pnt = self.name_table_base();
        let pgt = self.pattern_gen_base();
        let tile_row = u32::from(y >> 3);
        let fine_y = u32::from(y & 7);

        for col in 0..40u32 {
            let ch = self.vram_read_logical((pnt + tile_row * 40 + col) & self.vram_mask);
            let pat = self.vram_read_logical((pgt + u32::from(ch) * 8 + fine_y) & self.vram_mask);
            let base_x = 8 + (col as usize) * 6;
            for bit in 0..6usize {
                if (pat & (0x80 >> bit)) != 0 {
                    let off = (base_x + bit) * 4;
                    row[off..off + 4].copy_from_slice(&fg);
                }
            }
        }
    }

    /// Screen 0 (80-column Text 2 with blink attribute table): 80 × 6 = 480 active pixels in 512px.
    fn render_text2(&self, y: u16, row: &mut [u8]) {
        let fg_norm = self.palette_rgba[((self.regs[7] >> 4) & 0x0F) as usize];
        let bg_norm = self.palette_rgba[(self.regs[7] & 0x0F) as usize];
        let fg_alt = self.palette_rgba[((self.regs[12] >> 4) & 0x0F) as usize];
        let bg_alt = self.palette_rgba[(self.regs[12] & 0x0F) as usize];
        fill_rgba(row, bg_norm);

        let pnt = (u32::from(self.regs[2] & 0x7C) << 10) & self.vram_mask;
        let pgt = self.pattern_gen_base();
        let ct = ((u32::from(self.regs[10] & 0x07) << 14) | (u32::from(self.regs[3] & 0xF8) << 6))
            & self.vram_mask;
        let tile_row = u32::from(y >> 3);
        let fine_y = u32::from(y & 7);
        let blink_active = self.blink_phase_alt;

        for col in 0..80u32 {
            let cell = tile_row * 80 + col;
            let ch = self.vram_read_logical((pnt + cell) & self.vram_mask);
            let pat = self.vram_read_logical((pgt + u32::from(ch) * 8 + fine_y) & self.vram_mask);
            let blink_byte = self.vram_read_logical((ct + (cell >> 3)) & self.vram_mask);
            let char_blink = (blink_byte & (0x80 >> (cell & 7))) != 0;

            let (fg, bg) = if char_blink && blink_active {
                (fg_alt, bg_alt)
            } else {
                (fg_norm, bg_norm)
            };

            let base_x = 16 + (col as usize) * 6;
            for bit in 0..6usize {
                let off = (base_x + bit) * 4;
                let color = if (pat & (0x80 >> bit)) != 0 { fg } else { bg };
                row[off..off + 4].copy_from_slice(&color);
            }
        }
    }

    /// Screen 1 (Graphics 1): 32×24 tiles, 32-byte group color table.
    fn render_graphics1(&self, y: u16, row: &mut [u8]) {
        let vscroll = if self.chip == VdpChip::Tms9918a {
            0u8
        } else {
            self.regs[23]
        };
        let eff_y = (y as u8).wrapping_add(vscroll);
        let pnt = self.name_table_base();
        let pgt = self.pattern_gen_base();
        let ct = self.color_table_base();
        let bg_default = self.palette_rgba[(self.regs[7] & 0x0F) as usize];
        let tp_opaque = self.chip != VdpChip::Tms9918a && (self.regs[8] & 0x20) != 0;

        let tile_row = u32::from(eff_y >> 3) % 24;
        let fine_y = u32::from(eff_y & 7);

        for col in 0..32u32 {
            let ch = self.vram_read_logical((pnt + tile_row * 32 + col) & self.vram_mask);
            let pat = self.vram_read_logical((pgt + u32::from(ch) * 8 + fine_y) & self.vram_mask);
            let cbyte = self.vram_read_logical((ct + u32::from(ch >> 3)) & self.vram_mask);
            let fg_idx = (cbyte >> 4) & 0x0F;
            let bg_idx = cbyte & 0x0F;
            let fg = if fg_idx == 0 && !tp_opaque {
                bg_default
            } else {
                self.palette_rgba[fg_idx as usize]
            };
            let bg = if bg_idx == 0 && !tp_opaque {
                bg_default
            } else {
                self.palette_rgba[bg_idx as usize]
            };

            let base_x = (col as usize) * 8;
            for bit in 0..8usize {
                let off = (base_x + bit) * 4;
                let px = if (pat & (0x80 >> bit)) != 0 { fg } else { bg };
                row[off..off + 4].copy_from_slice(&px);
            }
        }
    }

    /// Screen 2 (Graphics 2) and Screen 4 (Graphics 3): 3-bank pattern & color tables
    /// with V9938/V9958 vertical scroll (`R#23`) and V9958 smooth horizontal scroll
    /// (`R#25` SP2, `R#26` coarse, `R#27` fine).
    fn render_graphics2_or_3(&self, y: u16, is_g3: bool, row: &mut [u8]) {
        let vscroll = if self.chip == VdpChip::Tms9918a {
            0u8
        } else {
            self.regs[23]
        };
        let eff_y = (y as u8).wrapping_add(vscroll);
        let pnt = self.name_table_base();
        let pgt_base = if self.chip == VdpChip::Tms9918a {
            u32::from(self.regs[4] & 0x04) << 11
        } else {
            (u32::from(self.regs[4] & 0x3C) << 11) & self.vram_mask
        };
        let ct_base = if self.chip == VdpChip::Tms9918a {
            u32::from(self.regs[3] & 0x80) << 6
        } else {
            ((u32::from(self.regs[10] & 0x07) << 14) | (u32::from(self.regs[3] & 0x80) << 6))
                & self.vram_mask
        };

        let (pgt_mask, ct_mask) = if is_g3 {
            (0x3FFu32, 0x3FFu32)
        } else {
            (
                (u32::from(self.regs[4] & 0x03) << 8) | 0xFF,
                (u32::from(self.regs[3] & 0x7F) << 3) | 0x07,
            )
        };

        let bg_default = self.palette_rgba[(self.regs[7] & 0x0F) as usize];
        let tp_opaque = self.chip != VdpChip::Tms9918a && (self.regs[8] & 0x20) != 0;

        let tile_row = u32::from(eff_y >> 3);
        let third = (tile_row >> 3) & 0x03;
        let fine_y = u32::from(eff_y & 7);
        let row_in_pnt = (tile_row % 32) * 32;

        let (sp2, hscroll_coarse, hscroll_fine) = self.hscroll_params();

        if !sp2 && hscroll_coarse == 0 && hscroll_fine == 0 {
            for col in 0..32u32 {
                let ch = self.vram_read_logical((pnt + row_in_pnt + col) & self.vram_mask);
                let full_idx = (third << 8) | u32::from(ch);
                let pat = self.vram_read_logical(
                    (pgt_base + (full_idx & pgt_mask) * 8 + fine_y) & self.vram_mask,
                );
                let cbyte = self.vram_read_logical(
                    (ct_base + (full_idx & ct_mask) * 8 + fine_y) & self.vram_mask,
                );

                let fg_idx = (cbyte >> 4) & 0x0F;
                let bg_idx = cbyte & 0x0F;
                let fg = if fg_idx == 0 && !tp_opaque {
                    bg_default
                } else {
                    self.palette_rgba[fg_idx as usize]
                };
                let bg = if bg_idx == 0 && !tp_opaque {
                    bg_default
                } else {
                    self.palette_rgba[bg_idx as usize]
                };

                let base_x = (col as usize) * 8;
                for bit in 0..8usize {
                    let off = (base_x + bit) * 4;
                    let px = if (pat & (0x80 >> bit)) != 0 { fg } else { bg };
                    row[off..off + 4].copy_from_slice(&px);
                }
            }
            return;
        }

        // V9958 smooth horizontal scroll across 1 or 2 adjacent 1 KiB Pattern Name Tables.
        // Cache tile pattern/colors across adjacent pixels in the same 8px tile (<= 33 fetches/line).
        let mut cached_key = u32::MAX;
        let mut pat = 0u8;
        let mut fg = bg_default;
        let mut bg = bg_default;

        for screen_x in 0..256i32 {
            let total_x = hscroll_coarse * 8 + screen_x - hscroll_fine;
            let x_in_page = total_x.rem_euclid(256) as u32;
            let col = x_in_page >> 3;
            let bit = (x_in_page & 7) as usize;
            let page_toggle = if sp2 {
                (total_x.div_euclid(256) & 1) as u32
            } else {
                0
            };
            let tile_key = (page_toggle << 5) | col;
            if tile_key != cached_key {
                cached_key = tile_key;
                let pnt_page = if sp2 { pnt ^ (page_toggle << 10) } else { pnt };
                let ch = self.vram_read_logical((pnt_page + row_in_pnt + col) & self.vram_mask);
                let full_idx = (third << 8) | u32::from(ch);
                pat = self.vram_read_logical(
                    (pgt_base + (full_idx & pgt_mask) * 8 + fine_y) & self.vram_mask,
                );
                let cbyte = self.vram_read_logical(
                    (ct_base + (full_idx & ct_mask) * 8 + fine_y) & self.vram_mask,
                );
                let fg_idx = (cbyte >> 4) & 0x0F;
                let bg_idx = cbyte & 0x0F;
                fg = if fg_idx == 0 && !tp_opaque {
                    bg_default
                } else {
                    self.palette_rgba[fg_idx as usize]
                };
                bg = if bg_idx == 0 && !tp_opaque {
                    bg_default
                } else {
                    self.palette_rgba[bg_idx as usize]
                };
            }

            let off = (screen_x as usize) * 4;
            let px = if (pat & (0x80 >> bit)) != 0 { fg } else { bg };
            row[off..off + 4].copy_from_slice(&px);
        }
    }

    /// Screen 3 (Multicolor): 64×48 blocks of 4×4 pixels.
    fn render_multicolor(&self, y: u16, row: &mut [u8]) {
        let pnt = self.name_table_base();
        let pgt = self.pattern_gen_base();
        let bg_default = self.palette_rgba[(self.regs[7] & 0x0F) as usize];
        let tp_opaque = self.chip != VdpChip::Tms9918a && (self.regs[8] & 0x20) != 0;

        let tile_row = u32::from(y >> 3);
        let pat_row = ((tile_row & 3) * 2) + u32::from((y >> 2) & 1);

        for col in 0..32u32 {
            let ch = self.vram_read_logical((pnt + tile_row * 32 + col) & self.vram_mask);
            let byte = self.vram_read_logical((pgt + u32::from(ch) * 8 + pat_row) & self.vram_mask);
            let left_idx = (byte >> 4) & 0x0F;
            let right_idx = byte & 0x0F;
            let left = if left_idx == 0 && !tp_opaque {
                bg_default
            } else {
                self.palette_rgba[left_idx as usize]
            };
            let right = if right_idx == 0 && !tp_opaque {
                bg_default
            } else {
                self.palette_rgba[right_idx as usize]
            };
            let base = (col as usize) * 8 * 4;
            for p in 0..4 {
                row[base + p * 4..base + p * 4 + 4].copy_from_slice(&left);
            }
            for p in 4..8 {
                row[base + p * 4..base + p * 4 + 4].copy_from_slice(&right);
            }
        }
    }

    /// Screen 5 (Graphics 4): 256×212 4bpp 16-color bitmap with V-scroll + V9958 2-page H-scroll.
    fn render_graphics4(&self, y: u16, row: &mut [u8]) {
        let base_page = self.effective_bitmap_page(0x03);
        let src_y = u32::from((y as u8).wrapping_add(self.regs[23]));
        let bg_default = self.palette_rgba[(self.regs[7] & 0x0F) as usize];
        let tp_opaque = (self.regs[8] & 0x20) != 0;

        let (sp2, hscroll_coarse, hscroll_fine) = self.hscroll_params();

        for screen_x in 0..256i32 {
            let total_x = hscroll_coarse * 8 + screen_x - hscroll_fine;
            let x_in_page = total_x.rem_euclid(256) as u32;
            let page = if sp2 {
                let page_toggle = (total_x.div_euclid(256) & 1) as u32;
                base_page ^ page_toggle
            } else {
                base_page
            };
            let addr = (page * 0x8000 + src_y * 128 + (x_in_page >> 1)) & self.vram_mask;
            let byte = self.vram_read_logical(addr);
            let idx = if (x_in_page & 1) == 0 {
                (byte >> 4) & 0x0F
            } else {
                byte & 0x0F
            };
            let rgba = if idx == 0 && !tp_opaque {
                bg_default
            } else {
                self.palette_rgba[idx as usize]
            };
            let off = (screen_x as usize) * 4;
            row[off..off + 4].copy_from_slice(&rgba);
        }
    }

    /// Screen 6 (Graphics 5): 512×212 2bpp 4-color bitmap with V-scroll + V9958 2-page H-scroll.
    fn render_graphics5(&self, y: u16, row: &mut [u8]) {
        let base_page = self.effective_bitmap_page(0x03);
        let src_y = u32::from((y as u8).wrapping_add(self.regs[23]));
        let bg_default = self.palette_rgba[(self.regs[7] & 0x03) as usize];
        let tp_opaque = (self.regs[8] & 0x20) != 0;

        let (sp2, hscroll_coarse, hscroll_fine) = self.hscroll_params();

        for screen_x in 0..512i32 {
            let total_x = hscroll_coarse * 16 + screen_x - hscroll_fine * 2;
            let x_in_page = total_x.rem_euclid(512) as u32;
            let page = if sp2 {
                let page_toggle = (total_x.div_euclid(512) & 1) as u32;
                base_page ^ page_toggle
            } else {
                base_page
            };
            let addr = (page * 0x8000 + src_y * 128 + (x_in_page >> 2)) & self.vram_mask;
            let byte = self.vram_read_logical(addr);
            let shift = 6 - ((x_in_page & 3) * 2);
            let idx = (byte >> shift) & 0x03;
            let rgba = if idx == 0 && !tp_opaque {
                bg_default
            } else {
                self.palette_rgba[idx as usize]
            };
            let off = (screen_x as usize) * 4;
            row[off..off + 4].copy_from_slice(&rgba);
        }
    }

    /// Screen 7 (Graphics 6): 512×212 4bpp 16-color bitmap (interleaved VRAM) + H/V scroll.
    fn render_graphics6(&self, y: u16, row: &mut [u8]) {
        let base_page = self.effective_bitmap_page(0x01);
        let src_y = u32::from((y as u8).wrapping_add(self.regs[23]));
        let bg_default = self.palette_rgba[(self.regs[7] & 0x0F) as usize];
        let tp_opaque = (self.regs[8] & 0x20) != 0;

        let (sp2, hscroll_coarse, hscroll_fine) = self.hscroll_params();

        for screen_x in 0..512i32 {
            let total_x = hscroll_coarse * 16 + screen_x - hscroll_fine * 2;
            let x_in_page = total_x.rem_euclid(512) as u32;
            let page = if sp2 {
                let page_toggle = (total_x.div_euclid(512) & 1) as u32;
                base_page ^ page_toggle
            } else {
                base_page
            };
            let addr = (page * 0x10000 + src_y * 256 + (x_in_page >> 1)) & self.vram_mask;
            let byte = self.vram_read_logical(addr);
            let idx = if (x_in_page & 1) == 0 {
                (byte >> 4) & 0x0F
            } else {
                byte & 0x0F
            };
            let rgba = if idx == 0 && !tp_opaque {
                bg_default
            } else {
                self.palette_rgba[idx as usize]
            };
            let off = (screen_x as usize) * 4;
            row[off..off + 4].copy_from_slice(&rgba);
        }
    }

    /// Screen 8 (Graphics 7): 256×212 8bpp GRB332 bitmap (interleaved VRAM) + H/V scroll.
    fn render_graphics7(&self, y: u16, row: &mut [u8]) {
        let base_page = self.effective_bitmap_page(0x01);
        let src_y = u32::from((y as u8).wrapping_add(self.regs[23]));
        let (sp2, hscroll_coarse, hscroll_fine) = self.hscroll_params();

        for screen_x in 0..256i32 {
            let total_x = hscroll_coarse * 8 + screen_x - hscroll_fine;
            let x_in_page = total_x.rem_euclid(256) as u32;
            let page = if sp2 {
                let page_toggle = (total_x.div_euclid(256) & 1) as u32;
                base_page ^ page_toggle
            } else {
                base_page
            };
            let addr = (page * 0x10000 + src_y * 256 + x_in_page) & self.vram_mask;
            let byte = self.vram_read_logical(addr);
            let off = (screen_x as usize) * 4;
            row[off..off + 4].copy_from_slice(&GRB332_LUT[byte as usize]);
        }
    }

    /// Screen 10/11 (YAE) & Screen 12 (YJK): V9958 256×212 19,268-color modes with SIMD-accelerated
    /// 4-pixel block decoding and V9958 2-page smooth horizontal scroll (`R#25..=R#27`).
    fn render_yjk_or_yae(&self, y: u16, yae: bool, row: &mut [u8]) {
        let base_page = self.effective_bitmap_page(0x01);
        let src_y = u32::from((y as u8).wrapping_add(self.regs[23]));
        let (sp2, hscroll_coarse, hscroll_fine) = self.hscroll_params();

        // Gather 256 coarse-aligned VRAM bytes (always 4-pixel aligned because coarse step = 8px).
        let mut raw_line = [0u8; 256];
        for block in 0..32i32 {
            let block_x = (hscroll_coarse + block) * 8;
            let x_in_page = block_x.rem_euclid(256) as u32;
            let page = if sp2 {
                let page_toggle = (block_x.div_euclid(256) & 1) as u32;
                base_page ^ page_toggle
            } else {
                base_page
            };
            let base_addr = page * 0x10000 + src_y * 256 + x_in_page;
            let dst_base = (block as usize) * 8;
            for i in 0..8usize {
                raw_line[dst_base + i] =
                    self.vram_read_logical((base_addr + i as u32) & self.vram_mask);
            }
        }

        if hscroll_fine == 0 {
            if yae {
                decode_yae_scanline(&raw_line, &self.palette_rgba, row);
            } else {
                decode_yjk_scanline(&raw_line, row);
            }
        } else {
            // Decode aligned 4-pixel blocks into temporary stack RGBA buffer, then apply right
            // fine-scroll shift (0..7px) matching V9958 hardware shift register!
            let mut decoded = [0u8; 256 * 4];
            if yae {
                decode_yae_scanline(&raw_line, &self.palette_rgba, &mut decoded);
            } else {
                decode_yjk_scanline(&raw_line, &mut decoded);
            }
            // Fetch the previous 8-pixel block for pixels `0..hscroll_fine` wrapped smoothly.
            let prev_block_x = (hscroll_coarse - 1) * 8;
            let prev_x = prev_block_x.rem_euclid(256) as u32;
            let prev_page = if sp2 {
                let page_toggle = (prev_block_x.div_euclid(256) & 1) as u32;
                base_page ^ page_toggle
            } else {
                base_page
            };
            let prev_addr = prev_page * 0x10000 + src_y * 256 + prev_x;
            let mut prev_raw = [0u8; 8];
            for (i, slot) in prev_raw.iter_mut().enumerate() {
                *slot = self.vram_read_logical((prev_addr + i as u32) & self.vram_mask);
            }
            let mut prev_rgba = [0u8; 32];
            for g in 0..2 {
                let grp = [
                    prev_raw[g * 4],
                    prev_raw[g * 4 + 1],
                    prev_raw[g * 4 + 2],
                    prev_raw[g * 4 + 3],
                ];
                let dst16: &mut [u8; 16] =
                    (&mut prev_rgba[g * 16..g * 16 + 16]).try_into().unwrap();
                if yae {
                    super::palette::write_yae_4px_rgba(grp, &self.palette_rgba, dst16);
                } else {
                    super::palette::write_yjk_4px_rgba(grp, dst16);
                }
            }

            let fine = hscroll_fine as usize;
            let tail_bytes = fine * 4;
            row[..tail_bytes].copy_from_slice(&prev_rgba[32 - tail_bytes..32]);
            row[tail_bytes..256 * 4].copy_from_slice(&decoded[..256 * 4 - tail_bytes]);
        }
    }

    #[inline]
    fn hscroll_params(&self) -> (bool, i32, i32) {
        if self.chip != VdpChip::V9958 {
            return (false, 0, 0);
        }
        let sp2 = (self.regs[25] & 0x01) != 0;
        let coarse = i32::from(self.regs[26] & 0x3F);
        let fine = i32::from(self.regs[27] & 0x07);
        (sp2, coarse, fine)
    }
}

#[inline]
fn fill_rgba(dst: &mut [u8], rgba: [u8; 4]) {
    for px in dst.chunks_exact_mut(4) {
        px.copy_from_slice(&rgba);
    }
}
