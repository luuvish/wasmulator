// SPDX-License-Identifier: MIT
//! Nintendo 64 Video Interface (`VI`, `0x0440_0000..=0x0440_0037`):
//! - All 14 VI MMIO registers (`VI_CTRL`, `VI_ORIGIN`, `VI_WIDTH`, `VI_V_INTR`, `VI_V_CURRENT`,
//!   `VI_BURST`, `VI_V_SYNC`, `VI_H_SYNC`, `VI_H_SYNC_LEAP`, `VI_H_VIDEO`, `VI_V_VIDEO`,
//!   `VI_V_BURST`, `VI_X_SCALE`, `VI_Y_SCALE`).
//! - Dynamic NTSC (`59.94 Hz`, 262 scanlines) & PAL (`50.00 Hz`, 312 scanlines) scanline timing
//!   and `MI_INTR_VI` delivery.
//! - Dynamic `320×240`..`640×480` progressive/interlaced scanout from RDRAM (`RGBA5551` 16-bit
//!   and `RGBA8888` 32-bit big-endian) with optional VI AA/divot filter and VI gamma curve.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{InterlaceField, PixelFormat, VideoSink};

use crate::profile::{
    N64VideoOptions, N64_DISPLAY_BASE_HEIGHT, N64_DISPLAY_BASE_WIDTH, N64_DISPLAY_MAX_HEIGHT,
    N64_DISPLAY_MAX_WIDTH, N64_NTSC_SCANLINES, N64_PAL_SCANLINES,
};

/// `VI_CTRL` bit masks (`0x0440_0000`).
pub mod vi_ctrl {
    /// Pixel format type (`bits 1..0`: `0` = blank, `2` = 16-bit RGBA5551, `3` = 32-bit RGBA8888).
    pub const TYPE_MASK: u32 = 0x3;
    pub const TYPE_BLANK: u32 = 0;
    pub const TYPE_RGBA5551: u32 = 2;
    pub const TYPE_RGBA8888: u32 = 3;
    pub const GAMMA_DITHER: u32 = 1 << 2;
    pub const GAMMA: u32 = 1 << 3;
    pub const DIVOT: u32 = 1 << 4;
    pub const SERRATE_INTERLACE: u32 = 1 << 6;
    pub const AA_MODE_MASK: u32 = 0x3 << 8;
    pub const AA_MODE_DISABLED: u32 = 0x3 << 8;
}

/// Complete Nintendo 64 Video Interface (`VI`) state.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VideoInterface {
    pub ctrl: u32,
    pub origin: u32,
    pub width: u32,
    pub v_intr: u32,
    pub v_current: u32,
    pub burst: u32,
    pub v_sync: u32,
    pub h_sync: u32,
    pub h_sync_leap: u32,
    pub h_video: u32,
    pub v_video: u32,
    pub v_burst: u32,
    pub x_scale: u32,
    pub y_scale: u32,
    /// Interlace field toggle (`0` = even, `1` = odd).
    pub field: u8,
    /// Pending MI VI interrupt line (`MI_INTR` bit 3).
    pub vi_irq_pending: bool,
}

impl Default for VideoInterface {
    fn default() -> Self {
        Self::new()
    }
}

impl VideoInterface {
    pub const fn new() -> Self {
        Self {
            ctrl: 0,
            origin: 0,
            width: N64_DISPLAY_BASE_WIDTH as u32,
            v_intr: 0x03FF,
            v_current: 0,
            burst: 0x03E5_2239,
            v_sync: 0x020D,
            h_sync: 0x0000_0C15,
            h_sync_leap: 0x0C15_0C15,
            h_video: 0x006C_02EC,
            v_video: 0x0025_01FF,
            v_burst: 0x000E_0204,
            x_scale: 0x0000_0200,
            y_scale: 0x0000_0400,
            field: 0,
            vi_irq_pending: false,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Reads one 32-bit VI MMIO register (`0x0440_0000..=0x0440_0037`).
    #[inline]
    pub fn mmio_read(&self, phys_addr: u32) -> u32 {
        match phys_addr & 0x3C {
            0x00 => self.ctrl,
            0x04 => self.origin,
            0x08 => self.width,
            0x0C => self.v_intr,
            0x10 => self.v_current,
            0x14 => self.burst,
            0x18 => self.v_sync,
            0x1C => self.h_sync,
            0x20 => self.h_sync_leap,
            0x24 => self.h_video,
            0x28 => self.v_video,
            0x2C => self.v_burst,
            0x30 => self.x_scale,
            0x34 => self.y_scale,
            _ => 0,
        }
    }

    /// Writes one 32-bit VI MMIO register (`0x0440_0000..=0x0440_0037`).
    /// Writing `VI_V_CURRENT` (`0x10`) clears `vi_irq_pending` per N64 hardware.
    pub fn mmio_write(&mut self, phys_addr: u32, val: u32) {
        match phys_addr & 0x3C {
            0x00 => self.ctrl = val & 0x0001_FFFF,
            0x04 => self.origin = val & 0x00FF_FFFF,
            0x08 => self.width = val & 0x0FFF,
            0x0C => self.v_intr = val & 0x03FF,
            0x10 => {
                // Any write to VI_V_CURRENT acknowledges / clears MI_INTR_VI!
                self.vi_irq_pending = false;
            }
            0x14 => self.burst = val & 0x3FFF_FFFF,
            0x18 => self.v_sync = val & 0x03FF,
            0x1C => self.h_sync = val & 0x001F_0FFF,
            0x20 => self.h_sync_leap = val & 0x0FFF_0FFF,
            0x24 => self.h_video = val & 0x03FF_03FF,
            0x28 => self.v_video = val & 0x03FF_03FF,
            0x2C => self.v_burst = val & 0x03FF_03FF,
            0x30 => self.x_scale = val & 0x0FFF_0FFF,
            0x34 => self.y_scale = val & 0x0FFF_0FFF,
            _ => {}
        }
    }

    /// Advances `VI_V_CURRENT` to scanline `line` (`0..262` NTSC, `0..312` PAL).
    /// Returns `true` if `MI_INTR_VI` fired on this scanline.
    pub fn set_scanline(&mut self, line: u16, is_pal: bool) -> bool {
        let total = if is_pal {
            N64_PAL_SCANLINES
        } else {
            N64_NTSC_SCANLINES
        };
        let interlaced = (self.ctrl & vi_ctrl::SERRATE_INTERLACE) != 0;
        let field_bit = if interlaced { u32::from(self.field & 1) } else { 0 };
        let half_line = (u32::from(line % total) << 1) | field_bit;
        self.v_current = half_line & 0x03FF;

        if (self.v_current & !1) == (self.v_intr & !1) {
            self.vi_irq_pending = true;
            true
        } else {
            false
        }
    }

    /// Toggles interlace field parity at the end of a frame.
    #[inline]
    pub fn end_frame(&mut self) {
        self.field ^= 1;
    }

    /// Computes active output `(width, height)` in pixels clamped safely to `320×240..640×480`.
    pub fn active_dimensions(&self) -> (u16, u16) {
        let pixel_type = self.ctrl & vi_ctrl::TYPE_MASK;
        if pixel_type != vi_ctrl::TYPE_RGBA5551 && pixel_type != vi_ctrl::TYPE_RGBA8888 {
            return (N64_DISPLAY_BASE_WIDTH, N64_DISPLAY_BASE_HEIGHT);
        }

        let h_start = (self.h_video >> 16) & 0x03FF;
        let h_end = self.h_video & 0x03FF;
        let h_span = h_end.saturating_sub(h_start);
        let x_scale = self.x_scale & 0x0FFF;
        let derived_w = if h_span > 0 && x_scale > 0 {
            ((h_span * x_scale) >> 10) as u16
        } else {
            self.width as u16
        };

        let v_start = (self.v_video >> 16) & 0x03FF;
        let v_end = self.v_video & 0x03FF;
        let v_span = v_end.saturating_sub(v_start) >> 1;
        let y_scale = self.y_scale & 0x0FFF;
        let interlaced = (self.ctrl & vi_ctrl::SERRATE_INTERLACE) != 0;
        let raw_h = if v_span > 0 && y_scale > 0 {
            let h = ((v_span * y_scale) >> 10) as u16;
            if interlaced && h <= N64_DISPLAY_BASE_HEIGHT {
                h.saturating_mul(2)
            } else {
                h
            }
        } else if interlaced {
            N64_DISPLAY_MAX_HEIGHT
        } else {
            N64_DISPLAY_BASE_HEIGHT
        };

        let w = if derived_w >= 64 {
            derived_w.clamp(64, N64_DISPLAY_MAX_WIDTH)
        } else if self.width >= 64 {
            (self.width as u16).clamp(64, N64_DISPLAY_MAX_WIDTH)
        } else {
            N64_DISPLAY_BASE_WIDTH
        };
        let h = if raw_h >= 64 {
            raw_h.clamp(64, N64_DISPLAY_MAX_HEIGHT)
        } else {
            N64_DISPLAY_BASE_HEIGHT
        };
        (w, h)
    }

    /// Scans out the current RDRAM framebuffer into `sink` as `RGBA8888`, applying optional
    /// software VI AA/divot smoothing and VI gamma correction curve.
    pub fn present_frame(
        &self,
        rdram: &[u8],
        sink: &mut dyn VideoSink,
        video_opts: &N64VideoOptions,
    ) {
        let (width, height) = self.active_dimensions();
        let interlaced = (self.ctrl & vi_ctrl::SERRATE_INTERLACE) != 0;
        let field = if interlaced {
            if (self.field & 1) == 0 {
                InterlaceField::Even
            } else {
                InterlaceField::Odd
            }
        } else {
            InterlaceField::Progressive
        };

        let pixel_type = self.ctrl & vi_ctrl::TYPE_MASK;
        if let Some(mut surf) = sink.surface_mut(0, width, height, PixelFormat::Rgba8888) {
            if pixel_type != vi_ctrl::TYPE_RGBA5551 && pixel_type != vi_ctrl::TYPE_RGBA8888 {
                surf.clear_rgba8888([0, 0, 0, 0xFF]);
            } else {
                let fb_stride_px = (self.width as usize).max(width as usize);
                let origin = (self.origin & 0x00FF_FFFF) as usize;
                let apply_gamma = video_opts.vi_gamma && (self.ctrl & vi_ctrl::GAMMA) != 0;
                let apply_aa = video_opts.vi_aa_divot
                    && (self.ctrl & vi_ctrl::AA_MODE_MASK) != vi_ctrl::AA_MODE_DISABLED;

                let w_usize = width as usize;
                for y in 0..height {
                    let Some(row) = surf.row_mut(y) else {
                        break;
                    };
                    let row_px_base = y as usize * fb_stride_px;
                    match pixel_type {
                        vi_ctrl::TYPE_RGBA5551 => {
                            let row_byte_start = origin + row_px_base * 2;
                            let row_byte_end = row_byte_start + w_usize * 2;
                            if row_byte_end <= rdram.len() {
                                for (src, dst) in rdram[row_byte_start..row_byte_end]
                                    .chunks_exact(2)
                                    .zip(row.chunks_exact_mut(4))
                                {
                                    let raw = u16::from_be_bytes([src[0], src[1]]);
                                    let r5 = ((raw >> 11) & 0x1F) as u8;
                                    let g5 = ((raw >> 6) & 0x1F) as u8;
                                    let b5 = ((raw >> 1) & 0x1F) as u8;
                                    dst[0] = (r5 << 3) | (r5 >> 2);
                                    dst[1] = (g5 << 3) | (g5 >> 2);
                                    dst[2] = (b5 << 3) | (b5 >> 2);
                                    dst[3] = 0xFF;
                                }
                            } else {
                                for x in 0..w_usize {
                                    let addr = origin + (row_px_base + x) * 2;
                                    let (r, g, b) = if addr + 1 < rdram.len() {
                                        let raw = u16::from_be_bytes([rdram[addr], rdram[addr + 1]]);
                                        let r5 = ((raw >> 11) & 0x1F) as u8;
                                        let g5 = ((raw >> 6) & 0x1F) as u8;
                                        let b5 = ((raw >> 1) & 0x1F) as u8;
                                        ((r5 << 3) | (r5 >> 2), (g5 << 3) | (g5 >> 2), (b5 << 3) | (b5 >> 2))
                                    } else {
                                        (0, 0, 0)
                                    };
                                    let off = x * 4;
                                    row[off] = r;
                                    row[off + 1] = g;
                                    row[off + 2] = b;
                                    row[off + 3] = 0xFF;
                                }
                            }
                        }
                        vi_ctrl::TYPE_RGBA8888 => {
                            let row_byte_start = origin + row_px_base * 4;
                            let row_byte_end = row_byte_start + w_usize * 4;
                            if row_byte_end <= rdram.len() {
                                for (src, dst) in rdram[row_byte_start..row_byte_end]
                                    .chunks_exact(4)
                                    .zip(row.chunks_exact_mut(4))
                                {
                                    dst[0] = src[0];
                                    dst[1] = src[1];
                                    dst[2] = src[2];
                                    dst[3] = 0xFF;
                                }
                            } else {
                                for x in 0..w_usize {
                                    let addr = origin + (row_px_base + x) * 4;
                                    let (r, g, b) = if addr + 3 < rdram.len() {
                                        (rdram[addr], rdram[addr + 1], rdram[addr + 2])
                                    } else {
                                        (0, 0, 0)
                                    };
                                    let off = x * 4;
                                    row[off] = r;
                                    row[off + 1] = g;
                                    row[off + 2] = b;
                                    row[off + 3] = 0xFF;
                                }
                            }
                        }
                        _ => {}
                    }

                    // Optional lightweight 3-tap horizontal VI divot/de-ringing filter.
                    if apply_aa && width >= 3 {
                        let w = width as usize;
                        let mut prev_r = row[0];
                        let mut prev_g = row[1];
                        let mut prev_b = row[2];
                        for x in 1..(w - 1) {
                            let o = x * 4;
                            let cr = row[o];
                            let cg = row[o + 1];
                            let cb = row[o + 2];
                            let nr = row[o + 4];
                            let ng = row[o + 5];
                            let nb = row[o + 6];
                            // Only smooth single-pixel spikes (hardware divot median-blend)
                            if (cr > prev_r && cr > nr) || (cr < prev_r && cr < nr) {
                                row[o] = ((u16::from(prev_r) + u16::from(cr) * 2 + u16::from(nr)) >> 2) as u8;
                            }
                            if (cg > prev_g && cg > ng) || (cg < prev_g && cg < ng) {
                                row[o + 1] = ((u16::from(prev_g) + u16::from(cg) * 2 + u16::from(ng)) >> 2) as u8;
                            }
                            if (cb > prev_b && cb > nb) || (cb < prev_b && cb < nb) {
                                row[o + 2] = ((u16::from(prev_b) + u16::from(cb) * 2 + u16::from(nb)) >> 2) as u8;
                            }
                            prev_r = cr;
                            prev_g = cg;
                            prev_b = cb;
                        }
                    }

                    // Optional hardware VI gamma correction (`sqrt(c / 255) * 255` LUT).
                    if apply_gamma {
                        for px in row.chunks_exact_mut(4) {
                            px[0] = VI_GAMMA_LUT[px[0] as usize];
                            px[1] = VI_GAMMA_LUT[px[1] as usize];
                            px[2] = VI_GAMMA_LUT[px[2] as usize];
                        }
                    }
                }
            }
        }

        sink.present(0, width, height, PixelFormat::Rgba8888, field);
    }
}

/// Deterministic N64 VI hardware gamma curve (`round(sqrt(i / 255.0) * 255.0)`).
const VI_GAMMA_LUT: [u8; 256] = {
    let mut lut = [0u8; 256];
    let mut i = 0usize;
    while i < 256 {
        // Integer square root of `i * 255` gives exact `round(sqrt(i/255) * 255)` in const fn!
        let target = i * 255;
        let mut lo = 0usize;
        let mut hi = 256usize;
        while lo + 1 < hi {
            let mid = (lo + hi) / 2;
            if mid * mid <= target {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        lut[i] = if lo > 255 { 255 } else { lo as u8 };
        i += 1;
    }
    lut
};
