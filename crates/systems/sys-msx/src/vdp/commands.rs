// SPDX-License-Identifier: MIT
//! Complete V9938 / V9958 Hardware VDP Command Engine (`R#32..=R#46`).
//!
//! Supports all 12 VDP commands (`HMMC`, `YMMM`, `HMMM`, `HMMV`, `LMMC`, `LMCM`, `LMMM`, `LMMV`,
//! `LINE`, `SRCH`, `PSET`, `POINT`), `STOP`, and all 10 logical operations (`IMP`, `AND`, `OR`,
//! `XOR`, `NOT`, `TIMP`, `TAND`, `TOR`, `TXOR`, `TNOT`) across Screen 5 (G4), Screen 6 (G5),
//! Screen 7 (G6), Screen 8/10/11/12 (G7/YJK/YAE), and V9958 `R#25` bit 6 (`CMD`) mode.

use serde::{Deserialize, Serialize};

use super::{ScreenMode, Vdp, VdpChip};

/// Decoded V9938 / V9958 VDP command opcode (`R#46 >> 4`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VdpCommandOp {
    #[default]
    Stop = 0x0,
    Point = 0x4,
    Pset = 0x5,
    Srch = 0x6,
    Line = 0x7,
    Lmmv = 0x8,
    Lmmm = 0x9,
    Lmcm = 0xA,
    Lmmc = 0xB,
    Hmmv = 0xC,
    Hmmm = 0xD,
    Ymmm = 0xE,
    Hmmc = 0xF,
}

impl VdpCommandOp {
    #[inline]
    pub const fn from_nibble(nibble: u8) -> Option<Self> {
        match nibble & 0x0F {
            0x0 => Some(Self::Stop),
            0x4 => Some(Self::Point),
            0x5 => Some(Self::Pset),
            0x6 => Some(Self::Srch),
            0x7 => Some(Self::Line),
            0x8 => Some(Self::Lmmv),
            0x9 => Some(Self::Lmmm),
            0xA => Some(Self::Lmcm),
            0xB => Some(Self::Lmmc),
            0xC => Some(Self::Hmmv),
            0xD => Some(Self::Hmmm),
            0xE => Some(Self::Ymmm),
            0xF => Some(Self::Hmmc),
            _ => None,
        }
    }
}

/// V9938 / V9958 command logical operation (`R#46 & 0x0F`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LogicalOp {
    #[default]
    Imp = 0x0,
    And = 0x1,
    Or = 0x2,
    Xor = 0x3,
    Not = 0x4,
    Timp = 0x8,
    Tand = 0x9,
    Tor = 0xA,
    Txor = 0xB,
    Tnot = 0xC,
}

impl LogicalOp {
    #[inline]
    pub const fn from_nibble(nibble: u8) -> Self {
        match nibble & 0x0F {
            0x0 => Self::Imp,
            0x1 => Self::And,
            0x2 => Self::Or,
            0x3 => Self::Xor,
            0x4 => Self::Not,
            0x8 => Self::Timp,
            0x9 => Self::Tand,
            0xA => Self::Tor,
            0xB => Self::Txor,
            0xC => Self::Tnot,
            _ => Self::Imp,
        }
    }

    /// Applies this logical operation to destination pixel `dst` and source pixel `src` masked to
    /// `pixel_mask` (`0x03` for 2bpp, `0x0F` for 4bpp, `0xFF` for 8bpp).
    #[inline(always)]
    pub const fn apply(self, dst: u8, src: u8, pixel_mask: u8) -> u8 {
        let s = src & pixel_mask;
        let d = dst & pixel_mask;
        match self {
            Self::Imp => s,
            Self::And => d & s,
            Self::Or => d | s,
            Self::Xor => d ^ s,
            Self::Not => (!s) & pixel_mask,
            Self::Timp => {
                if s != 0 {
                    s
                } else {
                    d
                }
            }
            Self::Tand => {
                if s != 0 {
                    d & s
                } else {
                    d
                }
            }
            Self::Tor => {
                if s != 0 {
                    d | s
                } else {
                    d
                }
            }
            Self::Txor => {
                if s != 0 {
                    d ^ s
                } else {
                    d
                }
            }
            Self::Tnot => {
                if s != 0 {
                    (!s) & pixel_mask
                } else {
                    d
                }
            }
        }
    }
}

/// Mode pixel geometry used by the VDP command engine.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct CmdGeometry {
    width: u16,
    /// Pixels per byte (`1` = 8bpp, `2` = 4bpp, `4` = 2bpp).
    pixels_per_byte: u16,
    pixel_mask: u8,
    bytes_per_row: u32,
}

/// Active VDP command execution engine state (`serde` SaveState compatible).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VdpCommandEngine {
    pub executing: bool,
    pub transfer_ready: bool,
    pub border_detected: bool,
    pub op: VdpCommandOp,
    pub log_op: LogicalOp,
    pub sx: u16,
    pub sy: u16,
    pub dx: u16,
    pub dy: u16,
    pub nx: u16,
    pub ny: u16,
    pub cur_sx: u16,
    pub cur_dx: u16,
    pub rem_x: u16,
    pub rem_y: u16,
    /// Bresenham error accumulator and major/minor step state for `LINE`.
    pub line_err: i32,
    pub line_maj: u16,
    pub line_min: u16,
    pub line_step: u16,
    pub arg: u8,
    pub color: u8,
    /// `S#7` read color latch (`POINT` / `LMCM`).
    pub color_read: u8,
    /// `S#8` / `S#9` search match X coordinate (`SRCH`).
    pub search_x: u16,
    /// Remaining Z80 cycle debt for deterministic stepped execution.
    pub cycle_accum: u32,
}

impl VdpCommandEngine {
    pub fn reset(&mut self) {
        *self = Self::default();
    }
}

impl Vdp {
    /// Returns the pixel geometry for VDP commands in the active screen mode, or `None` if commands
    /// are unsupported (TMS9918A or non-bitmap modes without V9958 `R#25` bit 6 `CMD`).
    fn command_geometry(&self) -> Option<CmdGeometry> {
        if self.chip == VdpChip::Tms9918a {
            return None;
        }
        match self.screen_mode() {
            ScreenMode::Graphics4 => Some(CmdGeometry {
                width: 256,
                pixels_per_byte: 2,
                pixel_mask: 0x0F,
                bytes_per_row: 128,
            }),
            ScreenMode::Graphics5 => Some(CmdGeometry {
                width: 512,
                pixels_per_byte: 4,
                pixel_mask: 0x03,
                bytes_per_row: 128,
            }),
            ScreenMode::Graphics6 => Some(CmdGeometry {
                width: 512,
                pixels_per_byte: 2,
                pixel_mask: 0x0F,
                bytes_per_row: 256,
            }),
            ScreenMode::Graphics7 | ScreenMode::Yae | ScreenMode::Yjk => Some(CmdGeometry {
                width: 256,
                pixels_per_byte: 1,
                pixel_mask: 0xFF,
                bytes_per_row: 256,
            }),
            _ => {
                // V9958 R#25 bit 6 (CMD) enables commands in non-bitmap modes as 256px 8bpp.
                if self.chip == VdpChip::V9958 && (self.regs[25] & 0x40) != 0 {
                    Some(CmdGeometry {
                        width: 256,
                        pixels_per_byte: 1,
                        pixel_mask: 0xFF,
                        bytes_per_row: 256,
                    })
                } else {
                    None
                }
            }
        }
    }

    /// Reads one pixel at `(x, y)` in the current command geometry.
    fn cmd_read_pixel(&self, geo: CmdGeometry, x: u16, y: u16) -> u8 {
        let x = x % geo.width;
        let y = y & 0x03FF;
        let addr = (u32::from(y) * geo.bytes_per_row + u32::from(x / geo.pixels_per_byte))
            & self.vram_mask;
        let byte = self.vram_read_logical(addr);
        match geo.pixels_per_byte {
            1 => byte,
            2 => {
                if (x & 1) == 0 {
                    byte >> 4
                } else {
                    byte & 0x0F
                }
            }
            4 => {
                let shift = 6 - ((x & 3) * 2);
                (byte >> shift) & 0x03
            }
            _ => byte,
        }
    }

    /// Writes one pixel at `(x, y)` applying logical operation `log_op`.
    fn cmd_write_pixel(
        &mut self,
        geo: CmdGeometry,
        x: u16,
        y: u16,
        src_pixel: u8,
        log_op: LogicalOp,
    ) {
        let x = x % geo.width;
        let y = y & 0x03FF;
        let addr = (u32::from(y) * geo.bytes_per_row + u32::from(x / geo.pixels_per_byte))
            & self.vram_mask;
        let orig = self.vram_read_logical(addr);
        let new_byte = match geo.pixels_per_byte {
            1 => log_op.apply(orig, src_pixel, 0xFF),
            2 => {
                if (x & 1) == 0 {
                    let dst_p = orig >> 4;
                    let res = log_op.apply(dst_p, src_pixel, 0x0F);
                    (orig & 0x0F) | (res << 4)
                } else {
                    let dst_p = orig & 0x0F;
                    let res = log_op.apply(dst_p, src_pixel, 0x0F);
                    (orig & 0xF0) | res
                }
            }
            4 => {
                let shift = 6 - ((x & 3) * 2);
                let dst_p = (orig >> shift) & 0x03;
                let res = log_op.apply(dst_p, src_pixel, 0x03);
                (orig & !(0x03 << shift)) | (res << shift)
            }
            _ => src_pixel,
        };
        self.vram_write_logical(addr, new_byte);
    }

    /// Reads one raw VRAM byte at pixel coordinates `(x, y)` for high-speed commands.
    #[inline]
    fn cmd_read_byte(&self, geo: CmdGeometry, x: u16, y: u16) -> u8 {
        let x = x % geo.width;
        let y = y & 0x03FF;
        let addr = (u32::from(y) * geo.bytes_per_row + u32::from(x / geo.pixels_per_byte))
            & self.vram_mask;
        self.vram_read_logical(addr)
    }

    /// Writes one raw VRAM byte at pixel coordinates `(x, y)` for high-speed commands.
    #[inline]
    fn cmd_write_byte(&mut self, geo: CmdGeometry, x: u16, y: u16, byte: u8) {
        let x = x % geo.width;
        let y = y & 0x03FF;
        let addr = (u32::from(y) * geo.bytes_per_row + u32::from(x / geo.pixels_per_byte))
            & self.vram_mask;
        self.vram_write_logical(addr, byte);
    }

    /// Initiates or aborts a VDP command upon writing `R#46` (`CMR`).
    pub(crate) fn start_command(&mut self, cmr: u8) {
        let Some(op) = VdpCommandOp::from_nibble(cmr >> 4) else {
            return;
        };
        if op == VdpCommandOp::Stop {
            self.cmd.executing = false;
            self.cmd.transfer_ready = false;
            self.cmd.op = VdpCommandOp::Stop;
            return;
        }
        let Some(geo) = self.command_geometry() else {
            return;
        };

        let x_mask = geo.width - 1;
        let sx = (u16::from(self.regs[32]) | (u16::from(self.regs[33] & 0x01) << 8)) & x_mask;
        let sy = u16::from(self.regs[34]) | (u16::from(self.regs[35] & 0x03) << 8);
        let dx = (u16::from(self.regs[36]) | (u16::from(self.regs[37] & 0x01) << 8)) & x_mask;
        let dy = u16::from(self.regs[38]) | (u16::from(self.regs[39] & 0x03) << 8);
        let raw_nx = u16::from(self.regs[40]) | (u16::from(self.regs[41] & 0x01) << 8);
        let raw_ny = u16::from(self.regs[42]) | (u16::from(self.regs[43] & 0x03) << 8);
        let nx = if raw_nx == 0 {
            if geo.width == 512 {
                512
            } else {
                256
            }
        } else {
            raw_nx
        };
        let ny = if raw_ny == 0 { 1024 } else { raw_ny };
        let clr = self.regs[44];
        let arg = self.regs[45];
        let log_op = LogicalOp::from_nibble(cmr & 0x0F);

        self.cmd.op = op;
        self.cmd.log_op = log_op;
        self.cmd.sx = sx;
        self.cmd.sy = sy;
        self.cmd.dx = dx;
        self.cmd.dy = dy;
        self.cmd.nx = nx;
        self.cmd.ny = ny;
        self.cmd.cur_sx = sx;
        self.cmd.cur_dx = dx;
        self.cmd.rem_x = nx;
        self.cmd.rem_y = ny;
        self.cmd.arg = arg;
        self.cmd.color = clr;
        self.cmd.cycle_accum = 0;
        self.cmd.transfer_ready = false;

        match op {
            VdpCommandOp::Stop => {}
            VdpCommandOp::Point => {
                // POINT completes immediately so subsequent S#7 read sees the pixel cleanly.
                self.cmd.color_read = self.cmd_read_pixel(geo, sx, sy);
                self.cmd.executing = false;
            }
            VdpCommandOp::Pset => {
                self.cmd_write_pixel(geo, dx, dy, clr, log_op);
                self.cmd.executing = false;
            }
            VdpCommandOp::Srch => {
                self.cmd.border_detected = false;
                self.cmd.executing = true;
            }
            VdpCommandOp::Line => {
                // In LINE, NX (raw_nx) = major axis length, NY (raw_ny) = minor axis length.
                let maj = raw_nx;
                let min = raw_ny;
                self.cmd.line_maj = maj;
                self.cmd.line_min = min;
                self.cmd.line_err = i32::from(maj) / 2;
                self.cmd.line_step = 0;
                self.cmd.executing = true;
            }
            VdpCommandOp::Lmmv | VdpCommandOp::Lmmm => {
                self.cmd.executing = true;
            }
            VdpCommandOp::Hmmv | VdpCommandOp::Hmmm => {
                // High-speed transfers step by `pixels_per_byte` horizontally.
                let step_px = geo.pixels_per_byte;
                let aligned_nx = nx.div_ceil(step_px);
                self.cmd.nx = aligned_nx;
                self.cmd.rem_x = aligned_nx;
                self.cmd.executing = true;
            }
            VdpCommandOp::Ymmm => {
                // YMMM copies horizontally from DX to screen edge in DIX direction for NY lines.
                let step_px = geo.pixels_per_byte;
                let dix_left = (arg & 0x04) != 0;
                let dx_aligned = (dx % geo.width) & !(step_px - 1);
                let byte_count = if dix_left {
                    (dx_aligned / step_px) + 1
                } else {
                    (geo.width - dx_aligned) / step_px
                };
                self.cmd.dx = dx_aligned;
                self.cmd.cur_dx = dx_aligned;
                self.cmd.nx = byte_count.max(1);
                self.cmd.rem_x = self.cmd.nx;
                self.cmd.executing = true;
            }
            VdpCommandOp::Lmcm => {
                // Load first pixel into S#7 and raise TR for CPU read.
                self.cmd.color_read = self.cmd_read_pixel(geo, sx, sy);
                self.cmd.executing = true;
                self.cmd.transfer_ready = true;
            }
            VdpCommandOp::Lmmc => {
                // First pixel is already in R#44 (CLR) when command starts!
                self.cmd.executing = true;
                self.cmd.transfer_ready = true;
                self.execute_lmmc_pixel(geo, clr);
            }
            VdpCommandOp::Hmmc => {
                // First byte is already in R#44 (CLR) when command starts!
                let step_px = geo.pixels_per_byte;
                let aligned_nx = nx.div_ceil(step_px);
                self.cmd.nx = aligned_nx;
                self.cmd.rem_x = aligned_nx;
                self.cmd.executing = true;
                self.cmd.transfer_ready = true;
                self.execute_hmmc_byte(geo, clr);
            }
        }
    }

    /// Called when the CPU writes `R#44` (`CLR`) during an active `LMMC` or `HMMC` command.
    pub(crate) fn command_write_color(&mut self, value: u8) {
        self.cmd.color = value;
        if !self.cmd.executing {
            return;
        }
        let Some(geo) = self.command_geometry() else {
            return;
        };
        match self.cmd.op {
            VdpCommandOp::Lmmc => self.execute_lmmc_pixel(geo, value),
            VdpCommandOp::Hmmc => self.execute_hmmc_byte(geo, value),
            _ => {}
        }
    }

    /// Called when the CPU reads `S#7` during an active `LMCM` command.
    pub(crate) fn command_read_color(&mut self) -> u8 {
        let val = self.cmd.color_read;
        if !self.cmd.executing || self.cmd.op != VdpCommandOp::Lmcm {
            return val;
        }
        let Some(geo) = self.command_geometry() else {
            return val;
        };
        self.advance_lmcm(geo);
        val
    }

    fn execute_lmmc_pixel(&mut self, geo: CmdGeometry, value: u8) {
        let dix = if (self.cmd.arg & 0x04) != 0 {
            -1i32
        } else {
            1i32
        };
        let diy = if (self.cmd.arg & 0x08) != 0 {
            -1i32
        } else {
            1i32
        };
        self.cmd_write_pixel(geo, self.cmd.cur_dx, self.cmd.dy, value, self.cmd.log_op);

        self.cmd.rem_x = self.cmd.rem_x.saturating_sub(1);
        let next_dx = i32::from(self.cmd.cur_dx) + dix;
        if self.cmd.rem_x > 0 && next_dx >= 0 && next_dx < i32::from(geo.width) {
            self.cmd.cur_dx = next_dx as u16;
        } else {
            self.cmd.rem_y = self.cmd.rem_y.saturating_sub(1);
            self.cmd.dy = (i32::from(self.cmd.dy) + diy).rem_euclid(1024) as u16;
            self.sync_dy_regs();
            if self.cmd.rem_y == 0 {
                self.cmd.executing = false;
                self.cmd.transfer_ready = false;
                return;
            }
            self.cmd.cur_dx = self.cmd.dx;
            self.cmd.rem_x = self.cmd.nx;
        }
        self.cmd.transfer_ready = true;
    }

    fn execute_hmmc_byte(&mut self, geo: CmdGeometry, value: u8) {
        let step_px = i32::from(geo.pixels_per_byte);
        let dix = if (self.cmd.arg & 0x04) != 0 {
            -step_px
        } else {
            step_px
        };
        let diy = if (self.cmd.arg & 0x08) != 0 {
            -1i32
        } else {
            1i32
        };
        self.cmd_write_byte(geo, self.cmd.cur_dx, self.cmd.dy, value);

        self.cmd.rem_x = self.cmd.rem_x.saturating_sub(1);
        let next_dx = i32::from(self.cmd.cur_dx) + dix;
        if self.cmd.rem_x > 0 && next_dx >= 0 && next_dx < i32::from(geo.width) {
            self.cmd.cur_dx = next_dx as u16;
        } else {
            self.cmd.rem_y = self.cmd.rem_y.saturating_sub(1);
            self.cmd.dy = (i32::from(self.cmd.dy) + diy).rem_euclid(1024) as u16;
            self.sync_dy_regs();
            if self.cmd.rem_y == 0 {
                self.cmd.executing = false;
                self.cmd.transfer_ready = false;
                return;
            }
            self.cmd.cur_dx = self.cmd.dx;
            self.cmd.rem_x = self.cmd.nx;
        }
        self.cmd.transfer_ready = true;
    }

    fn advance_lmcm(&mut self, geo: CmdGeometry) {
        let dix = if (self.cmd.arg & 0x04) != 0 {
            -1i32
        } else {
            1i32
        };
        let diy = if (self.cmd.arg & 0x08) != 0 {
            -1i32
        } else {
            1i32
        };

        self.cmd.rem_x = self.cmd.rem_x.saturating_sub(1);
        let next_sx = i32::from(self.cmd.cur_sx) + dix;
        if self.cmd.rem_x > 0 && next_sx >= 0 && next_sx < i32::from(geo.width) {
            self.cmd.cur_sx = next_sx as u16;
        } else {
            self.cmd.rem_y = self.cmd.rem_y.saturating_sub(1);
            self.cmd.sy = (i32::from(self.cmd.sy) + diy).rem_euclid(1024) as u16;
            self.sync_sy_regs();
            if self.cmd.rem_y == 0 {
                self.cmd.executing = false;
                self.cmd.transfer_ready = false;
                return;
            }
            self.cmd.cur_sx = self.cmd.sx;
            self.cmd.rem_x = self.cmd.nx;
        }
        self.cmd.color_read = self.cmd_read_pixel(geo, self.cmd.cur_sx, self.cmd.sy);
        self.cmd.transfer_ready = true;
    }

    /// Advances any active autonomous VDP command by `z80_cycles` CPU cycles.
    pub fn step_command(&mut self, z80_cycles: u32) {
        if !self.cmd.executing {
            return;
        }
        // CPU-paced commands wait for R#44 writes or S#7 reads.
        if matches!(
            self.cmd.op,
            VdpCommandOp::Lmmc | VdpCommandOp::Hmmc | VdpCommandOp::Lmcm
        ) {
            return;
        }
        let Some(geo) = self.command_geometry() else {
            self.cmd.executing = false;
            return;
        };

        // Realistic V9938 command throughput (~8 Z80 cycles per high-speed byte, ~14 per logical px).
        let cycles_per_step: u32 = match self.cmd.op {
            VdpCommandOp::Hmmv | VdpCommandOp::Hmmm | VdpCommandOp::Ymmm => 8,
            _ => 14,
        };
        self.cmd.cycle_accum = self.cmd.cycle_accum.saturating_add(z80_cycles);
        let max_steps = self.cmd.cycle_accum / cycles_per_step;
        if max_steps == 0 {
            return;
        }
        self.cmd.cycle_accum -= max_steps * cycles_per_step;

        for _ in 0..max_steps {
            if !self.cmd.executing {
                break;
            }
            self.step_command_one_unit(geo);
        }
    }

    /// Executes any active autonomous VDP command immediately to completion (useful for tests &
    /// fast-forward helpers; does not bypass CPU-driven `LMMC`/`HMMC`/`LMCM`).
    pub fn finish_command(&mut self) {
        if !self.cmd.executing
            || matches!(
                self.cmd.op,
                VdpCommandOp::Lmmc | VdpCommandOp::Hmmc | VdpCommandOp::Lmcm
            )
        {
            return;
        }
        let Some(geo) = self.command_geometry() else {
            self.cmd.executing = false;
            return;
        };
        // Safety bound: largest possible 512 × 1024 transfer = 524,288 steps.
        let mut guard = 600_000u32;
        while self.cmd.executing && guard > 0 {
            self.step_command_one_unit(geo);
            guard -= 1;
        }
    }

    fn step_command_one_unit(&mut self, geo: CmdGeometry) {
        let dix = if (self.cmd.arg & 0x04) != 0 {
            -1i32
        } else {
            1i32
        };
        let diy = if (self.cmd.arg & 0x08) != 0 {
            -1i32
        } else {
            1i32
        };

        match self.cmd.op {
            VdpCommandOp::Srch => {
                let eq_ne = (self.cmd.arg & 0x02) != 0;
                let px = self.cmd_read_pixel(geo, self.cmd.cur_sx, self.cmd.sy);
                let target = self.cmd.color & geo.pixel_mask;
                let matched = if eq_ne { px != target } else { px == target };
                if matched {
                    self.cmd.border_detected = true;
                    self.cmd.search_x = self.cmd.cur_sx;
                    self.cmd.executing = false;
                    return;
                }
                let next_x = i32::from(self.cmd.cur_sx) + dix;
                if next_x < 0 || next_x >= i32::from(geo.width) {
                    self.cmd.border_detected = false;
                    self.cmd.search_x = self.cmd.cur_sx;
                    self.cmd.executing = false;
                } else {
                    self.cmd.cur_sx = next_x as u16;
                }
            }
            VdpCommandOp::Line => {
                let y_major = (self.cmd.arg & 0x01) != 0;
                self.cmd_write_pixel(
                    geo,
                    self.cmd.cur_dx,
                    self.cmd.dy,
                    self.cmd.color,
                    self.cmd.log_op,
                );
                if self.cmd.line_step >= self.cmd.line_maj {
                    self.cmd.executing = false;
                    self.sync_dy_regs();
                    return;
                }
                self.cmd.line_step += 1;
                if y_major {
                    self.cmd.dy = (i32::from(self.cmd.dy) + diy).rem_euclid(1024) as u16;
                } else {
                    self.cmd.cur_dx =
                        (i32::from(self.cmd.cur_dx) + dix).rem_euclid(i32::from(geo.width)) as u16;
                }
                self.cmd.line_err -= i32::from(self.cmd.line_min);
                if self.cmd.line_err < 0 {
                    self.cmd.line_err += i32::from(self.cmd.line_maj);
                    if y_major {
                        self.cmd.cur_dx = (i32::from(self.cmd.cur_dx) + dix)
                            .rem_euclid(i32::from(geo.width))
                            as u16;
                    } else {
                        self.cmd.dy = (i32::from(self.cmd.dy) + diy).rem_euclid(1024) as u16;
                    }
                }
            }
            VdpCommandOp::Lmmv => {
                self.cmd_write_pixel(
                    geo,
                    self.cmd.cur_dx,
                    self.cmd.dy,
                    self.cmd.color,
                    self.cmd.log_op,
                );
                self.cmd.rem_x = self.cmd.rem_x.saturating_sub(1);
                let next_dx = i32::from(self.cmd.cur_dx) + dix;
                if self.cmd.rem_x > 0 && next_dx >= 0 && next_dx < i32::from(geo.width) {
                    self.cmd.cur_dx = next_dx as u16;
                } else {
                    self.cmd.rem_y = self.cmd.rem_y.saturating_sub(1);
                    self.cmd.dy = (i32::from(self.cmd.dy) + diy).rem_euclid(1024) as u16;
                    self.sync_dy_regs();
                    if self.cmd.rem_y == 0 {
                        self.cmd.executing = false;
                        return;
                    }
                    self.cmd.cur_dx = self.cmd.dx;
                    self.cmd.rem_x = self.cmd.nx;
                }
            }
            VdpCommandOp::Lmmm => {
                let src = self.cmd_read_pixel(geo, self.cmd.cur_sx, self.cmd.sy);
                self.cmd_write_pixel(geo, self.cmd.cur_dx, self.cmd.dy, src, self.cmd.log_op);
                self.cmd.rem_x = self.cmd.rem_x.saturating_sub(1);
                let next_sx = i32::from(self.cmd.cur_sx) + dix;
                let next_dx = i32::from(self.cmd.cur_dx) + dix;
                if self.cmd.rem_x > 0
                    && next_sx >= 0
                    && next_sx < i32::from(geo.width)
                    && next_dx >= 0
                    && next_dx < i32::from(geo.width)
                {
                    self.cmd.cur_sx = next_sx as u16;
                    self.cmd.cur_dx = next_dx as u16;
                } else {
                    self.cmd.rem_y = self.cmd.rem_y.saturating_sub(1);
                    self.cmd.sy = (i32::from(self.cmd.sy) + diy).rem_euclid(1024) as u16;
                    self.cmd.dy = (i32::from(self.cmd.dy) + diy).rem_euclid(1024) as u16;
                    self.sync_sy_regs();
                    self.sync_dy_regs();
                    if self.cmd.rem_y == 0 {
                        self.cmd.executing = false;
                        return;
                    }
                    self.cmd.cur_sx = self.cmd.sx;
                    self.cmd.cur_dx = self.cmd.dx;
                    self.cmd.rem_x = self.cmd.nx;
                }
            }
            VdpCommandOp::Hmmv => {
                let step = i32::from(geo.pixels_per_byte) * dix;
                self.cmd_write_byte(geo, self.cmd.cur_dx, self.cmd.dy, self.cmd.color);
                self.cmd.rem_x = self.cmd.rem_x.saturating_sub(1);
                let next_dx = i32::from(self.cmd.cur_dx) + step;
                if self.cmd.rem_x > 0 && next_dx >= 0 && next_dx < i32::from(geo.width) {
                    self.cmd.cur_dx = next_dx as u16;
                } else {
                    self.cmd.rem_y = self.cmd.rem_y.saturating_sub(1);
                    self.cmd.dy = (i32::from(self.cmd.dy) + diy).rem_euclid(1024) as u16;
                    self.sync_dy_regs();
                    if self.cmd.rem_y == 0 {
                        self.cmd.executing = false;
                        return;
                    }
                    self.cmd.cur_dx = self.cmd.dx;
                    self.cmd.rem_x = self.cmd.nx;
                }
            }
            VdpCommandOp::Hmmm => {
                let step = i32::from(geo.pixels_per_byte) * dix;
                let byte = self.cmd_read_byte(geo, self.cmd.cur_sx, self.cmd.sy);
                self.cmd_write_byte(geo, self.cmd.cur_dx, self.cmd.dy, byte);
                self.cmd.rem_x = self.cmd.rem_x.saturating_sub(1);
                let next_sx = i32::from(self.cmd.cur_sx) + step;
                let next_dx = i32::from(self.cmd.cur_dx) + step;
                if self.cmd.rem_x > 0
                    && next_sx >= 0
                    && next_sx < i32::from(geo.width)
                    && next_dx >= 0
                    && next_dx < i32::from(geo.width)
                {
                    self.cmd.cur_sx = next_sx as u16;
                    self.cmd.cur_dx = next_dx as u16;
                } else {
                    self.cmd.rem_y = self.cmd.rem_y.saturating_sub(1);
                    self.cmd.sy = (i32::from(self.cmd.sy) + diy).rem_euclid(1024) as u16;
                    self.cmd.dy = (i32::from(self.cmd.dy) + diy).rem_euclid(1024) as u16;
                    self.sync_sy_regs();
                    self.sync_dy_regs();
                    if self.cmd.rem_y == 0 {
                        self.cmd.executing = false;
                        return;
                    }
                    self.cmd.cur_sx = self.cmd.sx;
                    self.cmd.cur_dx = self.cmd.dx;
                    self.cmd.rem_x = self.cmd.nx;
                }
            }
            VdpCommandOp::Ymmm => {
                let step = i32::from(geo.pixels_per_byte) * dix;
                let byte = self.cmd_read_byte(geo, self.cmd.cur_dx, self.cmd.sy);
                self.cmd_write_byte(geo, self.cmd.cur_dx, self.cmd.dy, byte);
                self.cmd.rem_x = self.cmd.rem_x.saturating_sub(1);
                if self.cmd.rem_x > 0 {
                    self.cmd.cur_dx =
                        (i32::from(self.cmd.cur_dx) + step).rem_euclid(i32::from(geo.width)) as u16;
                } else {
                    self.cmd.rem_y = self.cmd.rem_y.saturating_sub(1);
                    self.cmd.sy = (i32::from(self.cmd.sy) + diy).rem_euclid(1024) as u16;
                    self.cmd.dy = (i32::from(self.cmd.dy) + diy).rem_euclid(1024) as u16;
                    self.sync_sy_regs();
                    self.sync_dy_regs();
                    if self.cmd.rem_y == 0 {
                        self.cmd.executing = false;
                        return;
                    }
                    self.cmd.cur_dx = self.cmd.dx;
                    self.cmd.rem_x = self.cmd.nx;
                }
            }
            _ => {
                self.cmd.executing = false;
            }
        }
    }

    #[inline]
    fn sync_sy_regs(&mut self) {
        self.regs[34] = (self.cmd.sy & 0xFF) as u8;
        self.regs[35] = ((self.cmd.sy >> 8) & 0x03) as u8;
    }

    #[inline]
    fn sync_dy_regs(&mut self) {
        self.regs[38] = (self.cmd.dy & 0xFF) as u8;
        self.regs[39] = ((self.cmd.dy >> 8) & 0x03) as u8;
    }
}
