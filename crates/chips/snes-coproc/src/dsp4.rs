// SPDX-License-Identifier: MIT
//! Clean-room SNES DSP-4 3D track/horizon & OAM projection coprocessor HLE + optional BYO uPD77C25 LLE.
//!
//! Implements the documented 16-bit word-oriented DSP-4 command set (`0x00`, `0x01`, `0x03`,
//! `0x05`..=`0x0E`) along with persistent road curvature, horizon, viewport, and OAM
//! sprite projection state registers.

use crate::math::clamp_i16;
use crate::upd77c25::{FirmwareError, Upd77c25};
use alloc::boxed::Box;
use alloc::vec::Vec;
use serde::{Deserialize, Serialize};
use wasmulator_core_api::RegisterEntry;

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
enum Dsp4Phase {
    #[default]
    WaitingCommand,
    ReadingInputs,
    WritingOutputs,
}

/// Projected SNES OAM sprite entry accumulated by DSP-4 OAM commands.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Dsp4OamEntry {
    pub x: i16,
    pub y: i16,
    pub tile: u16,
    pub attr: u16,
    pub size: u8,
}

/// Clean-room SNES DSP-4 coprocessor.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Dsp4 {
    phase: Dsp4Phase,
    command: u16,
    high_byte: bool,
    low_latch: u8,
    in_expected: usize,
    in_words: Vec<i16>,
    out_words: Vec<i16>,
    out_pos: usize,

    // Persistent road / horizon / viewport projection state registers
    viewport_cx: i16,
    viewport_cy: i16,
    horizon_y: i16,
    focal_length: i16,
    world_x: i32,
    world_y: i32,
    world_dx: i32,
    world_dy: i32,
    world_ddx: i32,
    world_ddy: i32,
    view_x1: i32,
    view_x2: i32,
    view_y1: i32,
    view_y2: i32,
    view_dx1: i32,
    view_dx2: i32,
    view_dy: i32,
    road_half_width: i16,
    raster_lines: u16,

    // OAM projection state
    oam_entries: Vec<Dsp4OamEntry>,

    /// Optional Bring-Your-Own NEC uPD77C25 LLE core.
    lle: Option<Box<Upd77c25>>,
}

impl Default for Dsp4 {
    fn default() -> Self {
        Self::new()
    }
}

impl Dsp4 {
    /// Creates a new DSP-4 coprocessor in clean-room HLE mode.
    pub fn new() -> Self {
        Self {
            phase: Dsp4Phase::WaitingCommand,
            command: 0,
            high_byte: false,
            low_latch: 0,
            in_expected: 0,
            in_words: Vec::new(),
            out_words: Vec::new(),
            out_pos: 0,
            viewport_cx: 128,
            viewport_cy: 112,
            horizon_y: 80,
            focal_length: 256,
            world_x: 0,
            world_y: 0,
            world_dx: 0,
            world_dy: 0,
            world_ddx: 0,
            world_ddy: 0,
            view_x1: 0,
            view_x2: 0,
            view_y1: 0,
            view_y2: 0,
            view_dx1: 0,
            view_dx2: 0,
            view_dy: 0,
            road_half_width: 96,
            raster_lines: 64,
            oam_entries: Vec::new(),
            lle: None,
        }
    }

    /// Resets DSP-4 registers (and attached LLE core if present).
    pub fn reset(&mut self) {
        self.phase = Dsp4Phase::WaitingCommand;
        self.command = 0;
        self.high_byte = false;
        self.low_latch = 0;
        self.in_expected = 0;
        self.in_words.clear();
        self.out_words.clear();
        self.out_pos = 0;
        self.viewport_cx = 128;
        self.viewport_cy = 112;
        self.horizon_y = 80;
        self.focal_length = 256;
        self.world_x = 0;
        self.world_y = 0;
        self.world_dx = 0;
        self.world_dy = 0;
        self.world_ddx = 0;
        self.world_ddy = 0;
        self.view_x1 = 0;
        self.view_x2 = 0;
        self.view_y1 = 0;
        self.view_y2 = 0;
        self.view_dx1 = 0;
        self.view_dx2 = 0;
        self.view_dy = 0;
        self.road_half_width = 96;
        self.raster_lines = 64;
        self.oam_entries.clear();
        if let Some(lle) = &mut self.lle {
            lle.reset();
        }
    }

    /// Attaches a user-supplied 8 KiB uPD77C25 firmware blob for LLE execution.
    pub fn attach_firmware(&mut self, rom: &[u8]) -> Result<(), FirmwareError> {
        let cpu = Upd77c25::from_firmware_bytes(rom)?;
        self.lle = Some(Box::new(cpu));
        Ok(())
    }

    /// Detaches any BYO firmware and reverts to clean-room HLE mode.
    pub fn detach_firmware(&mut self) {
        self.lle = None;
    }

    /// Returns `true` when BYO LLE mode is active.
    #[inline]
    pub const fn is_lle_active(&self) -> bool {
        self.lle.is_some()
    }

    /// Advances attached LLE DSP (no-op in HLE mode).
    #[inline]
    pub fn step(&mut self, cycles: u32) {
        if let Some(lle) = &mut self.lle {
            lle.step(cycles);
        }
    }

    /// Reads the DSP-4 Status Register (`SR` high byte).
    pub fn read_sr(&self) -> u8 {
        if let Some(lle) = &self.lle {
            return lle.read_sr();
        }
        0x80 | if self.high_byte { 0x10 } else { 0x00 }
    }

    /// Reads a byte from `DR`.
    pub fn read_dr(&mut self) -> u8 {
        if let Some(lle) = &mut self.lle {
            return lle.read_dr();
        }
        if self.phase != Dsp4Phase::WritingOutputs || self.out_pos >= self.out_words.len() {
            return 0x00;
        }
        let word = self.out_words[self.out_pos] as u16;
        if !self.high_byte {
            self.high_byte = true;
            (word & 0x00FF) as u8
        } else {
            self.high_byte = false;
            self.out_pos += 1;
            if self.out_pos >= self.out_words.len() {
                self.out_words.clear();
                self.out_pos = 0;
                self.phase = Dsp4Phase::WaitingCommand;
            }
            (word >> 8) as u8
        }
    }

    /// Writes a byte to `DR`.
    pub fn write_dr(&mut self, value: u8) {
        if let Some(lle) = &mut self.lle {
            lle.write_dr(value);
            return;
        }
        if !self.high_byte {
            self.low_latch = value;
            self.high_byte = true;
            return;
        }
        self.high_byte = false;
        let word = i16::from_le_bytes([self.low_latch, value]);
        match self.phase {
            Dsp4Phase::WaitingCommand | Dsp4Phase::WritingOutputs => {
                self.begin_command(word as u16);
            }
            Dsp4Phase::ReadingInputs => {
                self.in_words.push(word);
                if self.in_words.len() >= self.in_expected {
                    self.execute_command();
                }
            }
        }
    }

    /// Writes a 16-bit LE word to `DR`.
    pub fn write_word(&mut self, word: i16) {
        let [lo, hi] = word.to_le_bytes();
        self.write_dr(lo);
        self.write_dr(hi);
    }

    /// Reads a 16-bit LE word from `DR`.
    pub fn read_word(&mut self) -> i16 {
        let lo = self.read_dr();
        let hi = self.read_dr();
        i16::from_le_bytes([lo, hi])
    }

    fn begin_command(&mut self, cmd: u16) {
        self.command = cmd;
        self.in_words.clear();
        self.out_words.clear();
        self.out_pos = 0;

        self.in_expected = match cmd {
            // 0x00: Track / Road projection: (num_lines, curve_dx, hill_dy, half_width, cam_x)
            0x0000 => 5,
            // 0x01: Horizon / Road polygon spans: (num_lines, x1, x2, dx1, dx2, dy)
            0x0001 => 6,
            // 0x03: OAM / Sprite 3D draw: (world_x, world_y, world_z, tile, attr)
            0x0003 => 5,
            // 0x05: Reset OAM projection buffer
            0x0005 => 0,
            // 0x06: Pack single OAM sprite entry directly: (x, y, tile, attr, size)
            0x0006 => 5,
            // 0x07: Road segment curvature interpolation: (ddx, ddy)
            0x0007 => 2,
            // 0x08: Perspective inverse-depth scale lookup: (z)
            0x0008 => 1,
            // 0x09: Road edge span at distance: (z, curve_offset, half_width)
            0x0009 => 3,
            // 0x0A: Background / sky scroll from curvature & hill: (yaw, pitch)
            0x000A => 2,
            // 0x0B: Flush / read back accumulated OAM buffer
            0x000B => 0,
            // 0x0C: Configure viewport & horizon: (viewport_cx, viewport_cy, horizon_y, focal_length)
            0x000C => 4,
            // 0x0D: Multi-segment state setup: (view_x1, view_x2, view_y1, view_y2, view_dx1, view_dx2, view_dy)
            0x000D => 7,
            // 0x0E: Diagnostic / status check
            0x000E => 0,
            _ => {
                self.phase = Dsp4Phase::WaitingCommand;
                return;
            }
        };

        if self.in_expected == 0 {
            self.execute_command();
        } else {
            self.phase = Dsp4Phase::ReadingInputs;
        }
    }

    fn execute_command(&mut self) {
        self.out_words.clear();
        self.out_pos = 0;

        match self.command {
            0x0000 => {
                // Road scanline projection: outputs `num_lines` pairs of (left_x, right_x)
                // from horizon downward using perspective narrowing + quadratic curve offset.
                let lines = (self.in_words[0].clamp(1, 128)) as usize;
                let curve_dx = self.in_words[1] as i32;
                let hill_dy = self.in_words[2] as i32;
                let half_width = self.in_words[3].max(1) as i32;
                let cam_x = self.in_words[4] as i32;

                self.raster_lines = lines as u16;
                self.road_half_width = half_width as i16;
                self.world_dx = curve_dx;
                self.world_dy = hill_dy;
                self.world_x = cam_x;

                let horizon = clamp_i16((self.horizon_y as i64) + ((hill_dy as i64) >> 4));
                self.out_words.push(horizon);

                for row in 0..lines {
                    // Depth proxy: row=0 near horizon (far), row=lines-1 at bottom (near).
                    let frac_q8 = (((row as i32) + 1) << 8) / (lines as i32);
                    let inv_frac = 256 - frac_q8;
                    let curve_shift = (curve_dx * inv_frac * inv_frac) >> 16;
                    let center = (self.viewport_cx as i32) - ((cam_x * frac_q8) >> 8) + curve_shift;
                    let span = (half_width * frac_q8) >> 8;
                    self.out_words.push(clamp_i16((center - span) as i64));
                    self.out_words.push(clamp_i16((center + span) as i64));
                }
            }
            0x0001 => {
                // Dual-edge polygon / horizon raster spans.
                let lines = (self.in_words[0].clamp(1, 128)) as usize;
                self.view_x1 = (self.in_words[1] as i32) << 8;
                self.view_x2 = (self.in_words[2] as i32) << 8;
                self.view_dx1 = self.in_words[3] as i32;
                self.view_dx2 = self.in_words[4] as i32;
                self.view_dy = self.in_words[5] as i32;

                let mut x1 = self.view_x1;
                let mut x2 = self.view_x2;
                for _ in 0..lines {
                    self.out_words.push(clamp_i16((x1 >> 8) as i64));
                    self.out_words.push(clamp_i16((x2 >> 8) as i64));
                    x1 += self.view_dx1;
                    x2 += self.view_dx2;
                }
                self.view_x1 = x1;
                self.view_x2 = x2;
            }
            0x0003 => {
                // Perspective 3D OAM sprite projection.
                let wx = self.in_words[0] as i64;
                let wy = self.in_words[1] as i64;
                let wz = (self.in_words[2] as i64).max(1);
                let tile = self.in_words[3] as u16;
                let attr = self.in_words[4] as u16;

                let focal = (self.focal_length as i64).max(1);
                let sx = clamp_i16((self.viewport_cx as i64) + (wx * focal) / wz);
                let sy = clamp_i16((self.horizon_y as i64) + (wy * focal) / wz);
                let scale = clamp_i16((focal << 8) / wz);
                let size = u8::from(scale >= 256);

                if self.oam_entries.len() < 128 {
                    self.oam_entries.push(Dsp4OamEntry {
                        x: sx,
                        y: sy,
                        tile,
                        attr,
                        size,
                    });
                }
                self.out_words.push(sx);
                self.out_words.push(sy);
                self.out_words.push(scale);
                self.out_words.push(size as i16);
            }
            0x0005 => {
                self.oam_entries.clear();
                self.out_words.push(0);
            }
            0x0006 => {
                let entry = Dsp4OamEntry {
                    x: self.in_words[0],
                    y: self.in_words[1],
                    tile: self.in_words[2] as u16,
                    attr: self.in_words[3] as u16,
                    size: (self.in_words[4] & 1) as u8,
                };
                if self.oam_entries.len() < 128 {
                    self.oam_entries.push(entry);
                }
                self.out_words.push(self.oam_entries.len() as i16);
            }
            0x0007 => {
                self.world_ddx = self.in_words[0] as i32;
                self.world_ddy = self.in_words[1] as i32;
                self.world_dx = self.world_dx.saturating_add(self.world_ddx);
                self.world_dy = self.world_dy.saturating_add(self.world_ddy);
                self.world_x = self.world_x.saturating_add(self.world_dx);
                self.world_y = self.world_y.saturating_add(self.world_dy);
                self.out_words.push(clamp_i16(self.world_dx as i64));
                self.out_words.push(clamp_i16(self.world_dy as i64));
            }
            0x0008 => {
                let z = (self.in_words[0] as i64).max(1);
                let scale = clamp_i16(((self.focal_length as i64) << 8) / z);
                let span = clamp_i16(((self.road_half_width as i64) * (scale as i64)) >> 8);
                self.out_words.push(scale);
                self.out_words.push(span);
            }
            0x0009 => {
                let z = (self.in_words[0] as i64).max(1);
                let curve = self.in_words[1] as i64;
                let half_w = self.in_words[2] as i64;
                let scale = ((self.focal_length as i64) << 8) / z;
                let center = (self.viewport_cx as i64) + ((curve * scale) >> 8);
                let span = (half_w * scale) >> 8;
                self.out_words.push(clamp_i16(center - span));
                self.out_words.push(clamp_i16(center + span));
            }
            0x000A => {
                let yaw = self.in_words[0] as i64;
                let pitch = self.in_words[1] as i64;
                let bg_hofs = clamp_i16(yaw + (self.world_dx as i64 >> 2));
                let bg_vofs = clamp_i16((self.horizon_y as i64) - pitch);
                self.out_words.push(bg_hofs);
                self.out_words.push(bg_vofs);
            }
            0x000B => {
                self.out_words.push(self.oam_entries.len() as i16);
                for e in &self.oam_entries {
                    self.out_words.push(e.x);
                    self.out_words.push(e.y);
                    self.out_words.push(e.tile as i16);
                    self.out_words
                        .push(((e.attr & 0xFF) | ((e.size as u16) << 8)) as i16);
                }
            }
            0x000C => {
                self.viewport_cx = self.in_words[0];
                self.viewport_cy = self.in_words[1];
                self.horizon_y = self.in_words[2];
                self.focal_length = self.in_words[3].max(1);
                self.out_words.push(0);
            }
            0x000D => {
                self.view_x1 = self.in_words[0] as i32;
                self.view_x2 = self.in_words[1] as i32;
                self.view_y1 = self.in_words[2] as i32;
                self.view_y2 = self.in_words[3] as i32;
                self.view_dx1 = self.in_words[4] as i32;
                self.view_dx2 = self.in_words[5] as i32;
                self.view_dy = self.in_words[6] as i32;
                self.out_words.push(0);
            }
            0x000E => {
                self.out_words.push(0x0000);
            }
            _ => {}
        }

        self.in_words.clear();
        self.phase = if self.out_words.is_empty() {
            Dsp4Phase::WaitingCommand
        } else {
            Dsp4Phase::WritingOutputs
        };
    }

    /// Returns currently accumulated projected OAM entries.
    #[inline]
    pub fn oam_entries(&self) -> &[Dsp4OamEntry] {
        &self.oam_entries
    }

    /// Produces a structured register snapshot for debug inspection.
    pub fn debug_registers(&self) -> Vec<RegisterEntry> {
        if let Some(lle) = &self.lle {
            return lle.debug_registers();
        }
        alloc::vec![
            RegisterEntry::new("CMD", self.command as u32, 16),
            RegisterEntry::new("SR", self.read_sr() as u32, 8),
            RegisterEntry::new("VPX", self.viewport_cx as u16 as u32, 16),
            RegisterEntry::new("VPY", self.viewport_cy as u16 as u32, 16),
            RegisterEntry::new("HORIZ", self.horizon_y as u16 as u32, 16),
            RegisterEntry::new("FOCAL", self.focal_length as u16 as u32, 16),
            RegisterEntry::new("WX", self.world_x as u32, 32),
            RegisterEntry::new("WY", self.world_y as u32, 32),
            RegisterEntry::new("OAMCNT", self.oam_entries.len() as u32, 8),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dsp4_road_and_horizon_projection() {
        let mut dsp = Dsp4::new();

        // Configure viewport: cx=128, cy=112, horizon=80, focal=256.
        dsp.write_word(0x000C);
        dsp.write_word(128);
        dsp.write_word(112);
        dsp.write_word(80);
        dsp.write_word(256);
        assert_eq!(dsp.read_word(), 0);

        // Road projection (0x0000): 4 scanlines, straight road (curve=0, hill=0), half_width=96, cam_x=0.
        dsp.write_word(0x0000);
        dsp.write_word(4);
        dsp.write_word(0);
        dsp.write_word(0);
        dsp.write_word(96);
        dsp.write_word(0);

        let horiz = dsp.read_word();
        assert_eq!(horiz, 80);
        let mut prev_width = 0i16;
        for _ in 0..4 {
            let left = dsp.read_word();
            let right = dsp.read_word();
            let width = right - left;
            // Road widens monotonically from horizon toward foreground.
            assert!(width > prev_width);
            prev_width = width;
        }
        assert_eq!(prev_width, 192);

        // Horizon / polygon span interpolation (0x0001): 3 lines, x1=100, x2=156, dx1=-256 (-1/line), dx2=+256 (+1/line)
        dsp.write_word(0x0001);
        dsp.write_word(3);
        dsp.write_word(100);
        dsp.write_word(156);
        dsp.write_word(-256);
        dsp.write_word(256);
        dsp.write_word(1);
        assert_eq!((dsp.read_word(), dsp.read_word()), (100, 156));
        assert_eq!((dsp.read_word(), dsp.read_word()), (99, 157));
        assert_eq!((dsp.read_word(), dsp.read_word()), (98, 158));
    }

    #[test]
    fn test_dsp4_oam_and_state_commands() {
        let mut dsp = Dsp4::new();

        // Reset OAM (0x0005)
        dsp.write_word(0x0005);
        assert_eq!(dsp.read_word(), 0);

        // Project 3D sprite (0x0003): world (32, 16, 128) with focal=256 => scale=512 (2.0x), sx=128+64=192, sy=80+32=112
        dsp.write_word(0x0003);
        dsp.write_word(32);
        dsp.write_word(16);
        dsp.write_word(128);
        dsp.write_word(0x0042);
        dsp.write_word(0x0030);
        assert_eq!(dsp.read_word(), 192);
        assert_eq!(dsp.read_word(), 112);
        assert_eq!(dsp.read_word(), 512);
        assert_eq!(dsp.read_word(), 1);

        // Flush OAM buffer (0x000B)
        dsp.write_word(0x000B);
        assert_eq!(dsp.read_word(), 1);
        assert_eq!(dsp.read_word(), 192);
        assert_eq!(dsp.read_word(), 112);
        assert_eq!(dsp.read_word(), 0x0042);
        assert_eq!(dsp.read_word(), 0x0130);

        // Diagnostic (0x000E)
        dsp.write_word(0x000E);
        assert_eq!(dsp.read_word(), 0);

        // Curvature interpolation (0x0007), scale lookup (0x0008), road edge span (0x0009),
        // sky scroll (0x000A), multi-segment setup (0x000D), direct OAM pack (0x0006)
        dsp.write_word(0x0007);
        dsp.write_word(12);
        dsp.write_word(-4);
        assert_eq!((dsp.read_word(), dsp.read_word()), (12, -4));

        dsp.write_word(0x0008);
        dsp.write_word(256); // scale = (256<<8)/256 = 256 (1.0x), span = 96
        assert_eq!((dsp.read_word(), dsp.read_word()), (256, 96));

        dsp.write_word(0x0009);
        dsp.write_word(256);
        dsp.write_word(10);
        dsp.write_word(50);
        assert_eq!(
            (dsp.read_word(), dsp.read_word()),
            (128 + 10 - 50, 128 + 10 + 50)
        );

        dsp.write_word(0x000A);
        dsp.write_word(20);
        dsp.write_word(5);
        assert_eq!((dsp.read_word(), dsp.read_word()), (23, 75));

        dsp.write_word(0x000D);
        for w in [10, 20, 30, 40, 1, 2, 3] {
            dsp.write_word(w);
        }
        assert_eq!(dsp.read_word(), 0);

        dsp.write_word(0x0006);
        for w in [50, 60, 0x10, 0x20, 1] {
            dsp.write_word(w);
        }
        assert_eq!(dsp.read_word(), 2);
    }

    #[test]
    fn test_dsp4_serde_roundtrip() {
        let mut dsp = Dsp4::new();
        dsp.write_word(0x000C);
        dsp.write_word(120);
        dsp.write_word(100);
        dsp.write_word(72);
        dsp.write_word(300);
        let _ = dsp.read_word();
        let bytes = postcard::to_allocvec(&dsp).unwrap();
        let restored: Dsp4 = postcard::from_bytes(&bytes).unwrap();
        assert_eq!(dsp, restored);
    }
}
