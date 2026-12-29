// SPDX-License-Identifier: MIT
//! Clean-room SNES DSP-1 / DSP-1B math coprocessor HLE + optional BYO uPD77C25 LLE.
//!
//! Implements the complete standard DSP-1/1B command set (3D projection, Mode 7 raster
//! matrix generation, 3×3 attitude matrices, trigonometry, polar/2D rotations, range,
//! radius, distance, gyrate, fractional multiply, floating-point inverse, and memory
//! test/version) using deterministic integer fixed-point math (`crate::math`).

use crate::math::{atan2_i16, clamp_i16, clamp_q15, cos_q15, cos_q30, mul_q15, sin_q15, sin_q30};
use crate::upd77c25::{FirmwareError, Upd77c25};
use alloc::boxed::Box;
use alloc::vec::Vec;
use serde::{Deserialize, Serialize};
use wasmulator_core_api::RegisterEntry;

/// Hardware revision flag distinguishing original DSP-1 / DSP-1A from DSP-1B.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Dsp1Variant {
    /// Original DSP-1 / DSP-1A silicon.
    Dsp1,
    /// Revised DSP-1B silicon (fixed projection sign/overflow & memory test behavior).
    #[default]
    Dsp1B,
}

/// Internal protocol phase for HLE host communication.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
enum Dsp1Phase {
    /// Waiting for an 8-bit command byte written to `DR` (`DRC = 1`).
    #[default]
    WaitingCommand,
    /// Receiving 16-bit LE input words for the active command (`DRC = 0`).
    ReadingInputs,
    /// Streaming 16-bit LE output words back to the SNES (`DRC = 0`).
    WritingOutputs,
}

/// Clean-room SNES DSP-1 / DSP-1B coprocessor.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Dsp1 {
    variant: Dsp1Variant,
    phase: Dsp1Phase,
    command: u8,
    in_expected: u8,
    in_count: u8,
    in_words: [i16; 8],
    out_count: u8,
    out_index: u8,
    out_words: [i16; 8],
    /// Byte latch for 16-bit LE word transfers (`false` = low byte, `true` = high byte).
    high_byte: bool,
    low_latch: u8,
    /// Continuous Raster command (`0x0A`/`0x1A`/`0x2A`/`0x3A`) active flag.
    raster_active: bool,

    // Persistent 3D Mode 7 projection state (`0x02` Parameter -> `0x06` Project / `0x0A` Raster / `0x0E` Target)
    cam_z: i32,
    l_fe: i32,
    l_es: i32,
    aas: u16,
    azs: u16,
    cam_x0: i32,
    cam_y0: i32,
    /// Orthonormal camera basis vectors in Q30 fixed-point: Forward (F), Right (R), Down (D).
    fwd_q30: [i32; 3],
    right_q30: [i32; 3],
    down_q30: [i32; 3],
    vof: i16,
    vva: i16,
    ground_cx: i16,
    ground_cy: i16,

    /// Three independent 3×3 attitude matrices in Q15 (`slot 0..3`, row-major `[row][col]`).
    att_matrices: [[[i32; 3]; 3]; 3],

    /// Optional Bring-Your-Own NEC uPD77C25 LLE firmware engine.
    lle: Option<Box<Upd77c25>>,
}

impl Default for Dsp1 {
    fn default() -> Self {
        Self::new(Dsp1Variant::Dsp1B)
    }
}

impl Dsp1 {
    /// Creates a new DSP-1 / DSP-1B instance in clean-room HLE mode.
    pub fn new(variant: Dsp1Variant) -> Self {
        let mut chip = Self {
            variant,
            phase: Dsp1Phase::WaitingCommand,
            command: 0,
            in_expected: 0,
            in_count: 0,
            in_words: [0; 8],
            out_count: 0,
            out_index: 0,
            out_words: [0; 8],
            high_byte: false,
            low_latch: 0,
            raster_active: false,
            cam_z: 0,
            l_fe: 256,
            l_es: 256,
            aas: 0,
            azs: 0,
            cam_x0: 0,
            cam_y0: 0,
            fwd_q30: [0, 0, -(1 << 30)],
            right_q30: [1 << 30, 0, 0],
            down_q30: [0, -(1 << 30), 0],
            vof: 0,
            vva: 0,
            ground_cx: 0,
            ground_cy: 0,
            att_matrices: [[[0; 3]; 3]; 3],
            lle: None,
        };
        chip.reset();
        chip
    }

    /// Returns the DSP-1 variant (`Dsp1` vs `Dsp1B`).
    #[inline]
    pub const fn variant(&self) -> Dsp1Variant {
        self.variant
    }

    /// Resets DSP-1 HLE state (and attached LLE core if present).
    pub fn reset(&mut self) {
        self.phase = Dsp1Phase::WaitingCommand;
        self.command = 0;
        self.in_expected = 0;
        self.in_count = 0;
        self.in_words = [0; 8];
        self.out_count = 0;
        self.out_index = 0;
        self.out_words = [0; 8];
        self.high_byte = false;
        self.low_latch = 0;
        self.raster_active = false;
        self.cam_z = 0;
        self.l_fe = 256;
        self.l_es = 256;
        self.aas = 0;
        self.azs = 0;
        self.cam_x0 = 0;
        self.cam_y0 = 0;
        self.fwd_q30 = [0, 0, -(1 << 30)];
        self.right_q30 = [1 << 30, 0, 0];
        self.down_q30 = [0, -(1 << 30), 0];
        self.vof = 0;
        self.vva = 0;
        self.ground_cx = 0;
        self.ground_cy = 0;
        // Initialize all 3 attitude matrices to Q15 identity.
        for slot in &mut self.att_matrices {
            *slot = [[32_767, 0, 0], [0, 32_767, 0], [0, 0, 32_767]];
        }
        if let Some(lle) = &mut self.lle {
            lle.reset();
        }
    }

    /// Attaches a user-supplied 8 KiB uPD77C25 firmware blob to switch into LLE mode.
    pub fn attach_firmware(&mut self, rom: &[u8]) -> Result<(), FirmwareError> {
        let cpu = Upd77c25::from_firmware_bytes(rom)?;
        self.lle = Some(Box::new(cpu));
        Ok(())
    }

    /// Attaches a pre-constructed [`Upd77c25`] LLE core.
    pub fn attach_lle(&mut self, cpu: Upd77c25) {
        self.lle = Some(Box::new(cpu));
    }

    /// Detaches any BYO firmware and reverts to clean-room HLE mode.
    pub fn detach_firmware(&mut self) {
        self.lle = None;
    }

    /// Returns `true` when BYO uPD77C25 LLE mode is active.
    #[inline]
    pub const fn is_lle_active(&self) -> bool {
        self.lle.is_some()
    }

    /// Advances attached LLE DSP by `cycles` (no-op in instant HLE mode).
    #[inline]
    pub fn step(&mut self, cycles: u32) {
        if let Some(lle) = &mut self.lle {
            lle.step(cycles);
        }
    }

    /// Reads the Status Register (`SR` high byte).
    pub fn read_sr(&self) -> u8 {
        if let Some(lle) = &self.lle {
            return lle.read_sr();
        }
        // RQM (bit 7) is always ready in HLE; DRC (bit 2) = 1 when waiting for 8-bit command.
        let mut sr = 0x80u8;
        if self.phase == Dsp1Phase::WaitingCommand {
            sr |= 0x04;
        }
        if self.high_byte {
            sr |= 0x10; // DRS
        }
        sr
    }

    /// Reads a byte from the Host Data Register (`DR`).
    pub fn read_dr(&mut self) -> u8 {
        if let Some(lle) = &mut self.lle {
            return lle.read_dr();
        }
        if self.phase != Dsp1Phase::WritingOutputs || self.out_index >= self.out_count {
            return 0x00;
        }
        let word = self.out_words[self.out_index as usize] as u16;
        if !self.high_byte {
            self.high_byte = true;
            (word & 0x00FF) as u8
        } else {
            self.high_byte = false;
            self.out_index += 1;
            if self.out_index >= self.out_count {
                if self.raster_active {
                    // Continuous Raster command stays ready for the next scanline word.
                    self.phase = Dsp1Phase::ReadingInputs;
                    self.in_expected = 1;
                    self.in_count = 0;
                } else {
                    self.phase = Dsp1Phase::WaitingCommand;
                }
            }
            (word >> 8) as u8
        }
    }

    /// Writes a byte to the Host Data Register (`DR`).
    pub fn write_dr(&mut self, value: u8) {
        if let Some(lle) = &mut self.lle {
            lle.write_dr(value);
            return;
        }
        match self.phase {
            Dsp1Phase::WaitingCommand => {
                self.begin_command(value);
            }
            Dsp1Phase::ReadingInputs => {
                if !self.high_byte {
                    self.low_latch = value;
                    self.high_byte = true;
                } else {
                    self.high_byte = false;
                    let word = i16::from_le_bytes([self.low_latch, value]);
                    if (self.in_count as usize) < self.in_words.len() {
                        self.in_words[self.in_count as usize] = word;
                        self.in_count += 1;
                    }
                    if self.in_count >= self.in_expected {
                        self.execute_command();
                    }
                }
            }
            Dsp1Phase::WritingOutputs => {
                // Unexpected host write while outputs remain: reset to command mode on next op.
                self.high_byte = false;
                self.raster_active = false;
                self.begin_command(value);
            }
        }
    }

    /// Convenience helper to write a 16-bit word in little-endian byte order.
    pub fn write_word(&mut self, word: i16) {
        let [lo, hi] = word.to_le_bytes();
        self.write_dr(lo);
        self.write_dr(hi);
    }

    /// Convenience helper to read a 16-bit word in little-endian byte order.
    pub fn read_word(&mut self) -> i16 {
        let lo = self.read_dr();
        let hi = self.read_dr();
        i16::from_le_bytes([lo, hi])
    }

    fn begin_command(&mut self, cmd: u8) {
        self.command = cmd;
        self.in_count = 0;
        self.out_count = 0;
        self.out_index = 0;
        self.high_byte = false;
        self.raster_active = false;

        self.in_expected = match cmd {
            0x00 => 2,        // Multiply
            0x10 => 2,        // Inverse
            0x04 => 2,        // Triangle (Sin/Cos)
            0x08 | 0x28 => 3, // Radius, Distance
            0x18 => 4,        // Range
            0x0C => 3,        // Rotate 2D
            0x1C => 6,        // Polar (3D Rotate)
            0x02 => 7,        // Parameter
            0x06 => 3,        // Project
            0x0A | 0x1A | 0x2A | 0x3A => {
                // Raster (continuous)
                self.raster_active = true;
                1
            }
            0x0E => 2,               // Target
            0x01 | 0x11 | 0x21 => 4, // Attitude (slots 0..2)
            0x0D | 0x1D | 0x2D => 3, // Objective (slots 0..2)
            0x03 | 0x13 | 0x23 => 3, // Subjective (slots 0..2)
            0x0B | 0x1B | 0x2B => 3, // Scalar (slots 0..2)
            0x14 => 6,               // Gyrate
            0x0F | 0x1F | 0x2F => 1, // Memory test / version
            _ => 0,
        };

        if self.in_expected == 0 {
            self.phase = Dsp1Phase::WaitingCommand;
        } else {
            self.phase = Dsp1Phase::ReadingInputs;
        }
    }

    fn set_outputs(&mut self, words: &[i16]) {
        self.out_count = words.len() as u8;
        self.out_index = 0;
        for (i, &w) in words.iter().enumerate() {
            self.out_words[i] = w;
        }
        self.high_byte = false;
        self.phase = if self.out_count > 0 {
            Dsp1Phase::WritingOutputs
        } else {
            Dsp1Phase::WaitingCommand
        };
    }

    fn execute_command(&mut self) {
        let p = self.in_words;
        match self.command {
            // 0x00: Signed fractional Q15 multiply
            0x00 => {
                let res = mul_q15(p[0], p[1]);
                self.set_outputs(&[res]);
            }
            // 0x10: Floating-point reciprocal (a * 2^b)^(-1) = c * 2^d
            0x10 => {
                let (c, d) = self.op_inverse(p[0], p[1]);
                self.set_outputs(&[c, d]);
            }
            // 0x04: Triangle (r * sin(theta), r * cos(theta))
            0x04 => {
                let theta = p[0] as u16;
                let r = p[1];
                let s = mul_q15(r, sin_q15(theta));
                let c = mul_q15(r, cos_q15(theta));
                self.set_outputs(&[s, c]);
            }
            // 0x08: Radius — 32-bit Q31 squared magnitude 2*(x^2 + y^2 + z^2)
            0x08 => {
                let sum = (p[0] as i64).pow(2) + (p[1] as i64).pow(2) + (p[2] as i64).pow(2);
                let q31 = sum.wrapping_shl(1) as u32;
                let lo = (q31 & 0xFFFF) as i16;
                let hi = (q31 >> 16) as i16;
                self.set_outputs(&[lo, hi]);
            }
            // 0x18: Range — ((x^2 + y^2 + z^2) >> 15) - r
            0x18 => {
                let sum = (p[0] as i64).pow(2) + (p[1] as i64).pow(2) + (p[2] as i64).pow(2);
                let dist_sq = (sum >> 15) as i32;
                let diff = dist_sq.wrapping_sub(p[3] as i32) as i16;
                self.set_outputs(&[diff]);
            }
            // 0x28: Distance — ((x^2 + y^2 + z^2) >> 15)
            0x28 => {
                let sum = (p[0] as i64).pow(2) + (p[1] as i64).pow(2) + (p[2] as i64).pow(2);
                let dist_sq = (sum >> 15) as i16;
                self.set_outputs(&[dist_sq]);
            }
            // 0x0C: Rotate 2D
            0x0C => {
                let a = p[0] as u16;
                let x1 = p[1] as i64;
                let y1 = p[2] as i64;
                let s = sin_q30(a) as i64;
                let c = cos_q30(a) as i64;
                let x2 = clamp_i16((y1 * s + x1 * c + (1 << 29)) >> 30);
                let y2 = clamp_i16((y1 * c - x1 * s + (1 << 29)) >> 30);
                self.set_outputs(&[x2, y2]);
            }
            // 0x1C: Polar 3D rotation (Za, Ya, Xa, X, Y, Z)
            0x1C => {
                let (xo, yo, zo) =
                    self.op_polar(p[0] as u16, p[1] as u16, p[2] as u16, p[3], p[4], p[5]);
                self.set_outputs(&[xo, yo, zo]);
            }
            // 0x02: Parameter — configure 3D ground projection camera
            0x02 => {
                let out = self.op_parameter(p[0], p[1], p[2], p[3] as u16, p[4] as u16, p[5], p[6]);
                self.set_outputs(&out);
            }
            // 0x06: Project — world (x, y, z) -> screen (h, v, m)
            0x06 => {
                let out = self.op_project(p[0], p[1], p[2]);
                self.set_outputs(&out);
            }
            // 0x0A/0x1A/0x2A/0x3A: Continuous Raster — Mode 7 matrix per scanline
            0x0A | 0x1A | 0x2A | 0x3A => {
                let vs = p[0];
                if vs == i16::MIN {
                    // 0x8000 terminates continuous Raster mode.
                    self.raster_active = false;
                    self.phase = Dsp1Phase::WaitingCommand;
                } else {
                    let out = self.op_raster(vs);
                    self.set_outputs(&out);
                }
            }
            // 0x0E: Target — screen (h, v) -> ground plane (x, y)
            0x0E => {
                let out = self.op_target(p[0], p[1]);
                self.set_outputs(&out);
            }
            // 0x01/0x11/0x21: Attitude matrix setup (slots 0..2)
            0x01 | 0x11 | 0x21 => {
                let slot = ((self.command >> 4) & 0x03) as usize;
                self.op_attitude(slot, p[0], p[1] as u16, p[2] as u16, p[3] as u16);
                self.set_outputs(&[]);
            }
            // 0x0D/0x1D/0x2D: Objective (Global -> Local via M)
            0x0D | 0x1D | 0x2D => {
                let slot = ((self.command >> 4) & 0x03) as usize;
                let out = self.op_objective(slot, p[0], p[1], p[2]);
                self.set_outputs(&out);
            }
            // 0x03/0x13/0x23: Subjective (Local -> Global via M^T)
            0x03 | 0x13 | 0x23 => {
                let slot = ((self.command >> 4) & 0x03) as usize;
                let out = self.op_subjective(slot, p[0], p[1], p[2]);
                self.set_outputs(&out);
            }
            // 0x0B/0x1B/0x2B: Scalar (inner product with forward row M[0])
            0x0B | 0x1B | 0x2B => {
                let slot = ((self.command >> 4) & 0x03) as usize;
                let out = self.op_scalar(slot, p[0], p[1], p[2]);
                self.set_outputs(&[out]);
            }
            // 0x14: Gyrate — 3D body-frame Euler integration
            0x14 => {
                let out = self.op_gyrate(
                    p[0] as u16,
                    p[1] as u16,
                    p[2] as u16,
                    p[3] as u16,
                    p[4] as u16,
                    p[5] as u16,
                );
                self.set_outputs(&out);
            }
            // 0x0F/0x1F/0x2F: Memory test / version identification
            0x0F => {
                let status = match self.variant {
                    Dsp1Variant::Dsp1 => 0x0000,
                    Dsp1Variant::Dsp1B => 0x0000,
                };
                self.set_outputs(&[status]);
            }
            0x1F | 0x2F => {
                let ver = match self.variant {
                    Dsp1Variant::Dsp1 => 0x0100,
                    Dsp1Variant::Dsp1B => 0x0101,
                };
                self.set_outputs(&[ver]);
            }
            _ => {
                self.phase = Dsp1Phase::WaitingCommand;
            }
        }
    }

    fn op_inverse(&self, a: i16, b: i16) -> (i16, i16) {
        if a == 0 {
            return (0x7FFF, 0x002F);
        }
        let mut norm = a as i32;
        let mut shift: i16 = 0;
        // Shift left until bit 14 differs from sign bit 15 (`|norm| >= 0x4000`).
        while ((norm ^ (norm << 1)) & 0x8000) == 0 && shift < 15 {
            norm <<= 1;
            shift += 1;
        }
        // Reciprocal in Q15: (2^29) / norm, so (a/2^15 * 2^b) * (c/2^15 * 2^d) == 1.
        let inv = (1i64 << 29) / (norm as i64);
        let c = clamp_q15(inv);
        let d = shift.wrapping_sub(b).wrapping_add(1);
        (c, d)
    }

    fn op_polar(&self, za: u16, ya: u16, xa: u16, x: i16, y: i16, z: i16) -> (i16, i16, i16) {
        let mut vx = x as i64;
        let mut vy = y as i64;
        let mut vz = z as i64;

        // Rotate around Z by za.
        let sz = sin_q30(za) as i64;
        let cz = cos_q30(za) as i64;
        let nx = (vx * cz - vy * sz) >> 30;
        let ny = (vx * sz + vy * cz) >> 30;
        vx = nx;
        vy = ny;

        // Rotate around Y by ya.
        let sy = sin_q30(ya) as i64;
        let cy = cos_q30(ya) as i64;
        let nx2 = (vx * cy + vz * sy) >> 30;
        let nz2 = (vz * cy - vx * sy) >> 30;
        vx = nx2;
        vz = nz2;

        // Rotate around X by xa.
        let sx = sin_q30(xa) as i64;
        let cx = cos_q30(xa) as i64;
        let ny3 = (vy * cx - vz * sx) >> 30;
        let nz3 = (vy * sx + vz * cx) >> 30;
        vy = ny3;
        vz = nz3;

        (clamp_i16(vx), clamp_i16(vy), clamp_i16(vz))
    }

    #[allow(clippy::too_many_arguments)]
    fn op_parameter(
        &mut self,
        z: i16,
        l_fe: i16,
        l_es: i16,
        aas: u16,
        azs: u16,
        x0: i16,
        y0: i16,
    ) -> [i16; 4] {
        self.cam_z = z as i32;
        self.l_fe = if l_fe == 0 { 1 } else { l_fe as i32 };
        self.l_es = l_es as i32;
        self.aas = aas;
        self.azs = azs;
        self.cam_x0 = x0 as i32;
        self.cam_y0 = y0 as i32;

        let sin_aa = sin_q30(aas) as i64;
        let cos_aa = cos_q30(aas) as i64;
        let sin_az = sin_q30(azs) as i64;
        let cos_az = cos_q30(azs) as i64;

        // Forward unit vector F = (sin(az)*cos(aa), sin(az)*sin(aa), -cos(az))
        let fx = ((sin_az * cos_aa) >> 30) as i32;
        let fy = ((sin_az * sin_aa) >> 30) as i32;
        let fz = -cos_az as i32;
        self.fwd_q30 = [fx, fy, fz];

        // Right unit vector R = (-sin(aa), cos(aa), 0)
        self.right_q30 = [-sin_aa as i32, cos_aa as i32, 0];

        // Down unit vector D = (-cos(az)*cos(aa), -cos(az)*sin(aa), -sin(az))
        let dx = -((cos_az * cos_aa) >> 30) as i32;
        let dy = -((cos_az * sin_aa) >> 30) as i32;
        let dz = -sin_az as i32;
        self.down_q30 = [dx, dy, dz];

        // Horizon vertical offset: where Ray_z = l_fe*Fz + v*Dz == 0.
        self.vof = if dz != 0 {
            clamp_i16(-((self.l_fe as i64) * (fz as i64)) / (dz as i64))
        } else {
            0
        };
        // Vertical view offset scaled by eye-to-screen ratio.
        self.vva = clamp_i16(((self.l_es as i64) * (cos_az)) >> 30);

        // Ground center intersection (h = 0, v = 0).
        let [cx, cy] = self.op_target(0, 0);
        self.ground_cx = cx;
        self.ground_cy = cy;

        [self.vof, self.vva, self.ground_cx, self.ground_cy]
    }

    fn op_project(&self, x: i16, y: i16, z: i16) -> [i16; 3] {
        let dpx = (x as i64) - (self.cam_x0 as i64);
        let dpy = (y as i64) - (self.cam_y0 as i64);
        let dpz = (z as i64) - (self.cam_z as i64);

        let cam_x = (dpx * (self.right_q30[0] as i64)
            + dpy * (self.right_q30[1] as i64)
            + dpz * (self.right_q30[2] as i64))
            >> 30;
        let cam_y = (dpx * (self.down_q30[0] as i64)
            + dpy * (self.down_q30[1] as i64)
            + dpz * (self.down_q30[2] as i64))
            >> 30;
        let cam_z = (dpx * (self.fwd_q30[0] as i64)
            + dpy * (self.fwd_q30[1] as i64)
            + dpz * (self.fwd_q30[2] as i64))
            >> 30;

        if cam_z == 0 {
            return [0, 0, 0x7FFF];
        }
        // Original DSP-1 had an unsigned overflow quirk for negative cam_z; DSP-1B handles signed cleanly.
        let eff_z = if self.variant == Dsp1Variant::Dsp1 && cam_z < 0 {
            -cam_z
        } else {
            cam_z
        };
        let h = clamp_i16((cam_x * (self.l_fe as i64)) / eff_z);
        let v = clamp_i16((cam_y * (self.l_fe as i64)) / eff_z);
        let m = clamp_i16(((self.l_fe as i64) << 8) / eff_z);
        [h, v, m]
    }

    fn op_raster(&self, vs: i16) -> [i16; 4] {
        // Compute ground-plane affine Jacobian (M7A, M7B, M7C, M7D) in 8.8 fixed-point at scanline vs.
        let ray_z_q30 =
            (self.l_fe as i64) * (self.fwd_q30[2] as i64) + (vs as i64) * (self.down_q30[2] as i64);
        if ray_z_q30 == 0 {
            return [0, 0, 0, 0];
        }
        // t = -cam_z / (ray_z_q30 / 2^30) => t_q8 = (-cam_z * 2^38) / ray_z_q30
        let t_q8 = (-(self.cam_z as i128) << 38) / (ray_z_q30 as i128);
        let a = clamp_i16(((t_q8 * (self.right_q30[0] as i128)) >> 30) as i64);
        let c = clamp_i16(((t_q8 * (self.right_q30[1] as i128)) >> 30) as i64);

        // Vertical derivative on the ground plane:
        // d/dv (x0 + t * ray_x) = t * (down_x - ray_x * down_z / ray_z)
        let ray_x_q30 = (self.l_fe as i128) * (self.fwd_q30[0] as i128)
            + (vs as i128) * (self.down_q30[0] as i128);
        let ray_y_q30 = (self.l_fe as i128) * (self.fwd_q30[1] as i128)
            + (vs as i128) * (self.down_q30[1] as i128);

        let b_num = (self.down_q30[0] as i128)
            - (ray_x_q30 * (self.down_q30[2] as i128)) / (ray_z_q30 as i128);
        let d_num = (self.down_q30[1] as i128)
            - (ray_y_q30 * (self.down_q30[2] as i128)) / (ray_z_q30 as i128);

        let b = clamp_i16(((t_q8 * b_num) >> 30) as i64);
        let d = clamp_i16(((t_q8 * d_num) >> 30) as i64);
        [a, b, c, d]
    }

    fn op_target(&self, h: i16, v: i16) -> [i16; 2] {
        let ray_x = (self.l_fe as i128) * (self.fwd_q30[0] as i128)
            + (h as i128) * (self.right_q30[0] as i128)
            + (v as i128) * (self.down_q30[0] as i128);
        let ray_y = (self.l_fe as i128) * (self.fwd_q30[1] as i128)
            + (h as i128) * (self.right_q30[1] as i128)
            + (v as i128) * (self.down_q30[1] as i128);
        let ray_z = (self.l_fe as i128) * (self.fwd_q30[2] as i128)
            + (h as i128) * (self.right_q30[2] as i128)
            + (v as i128) * (self.down_q30[2] as i128);

        if ray_z == 0 {
            return [clamp_i16(self.cam_x0 as i64), clamp_i16(self.cam_y0 as i64)];
        }
        let gx = (self.cam_x0 as i128) + (-(self.cam_z as i128) * ray_x) / ray_z;
        let gy = (self.cam_y0 as i128) + (-(self.cam_z as i128) * ray_y) / ray_z;
        [clamp_i16(gx as i64), clamp_i16(gy as i64)]
    }

    fn build_euler_matrix_q30(a: u16, b: u16, c: u16) -> [[i64; 3]; 3] {
        // R = Rz(a) * Ry(b) * Rx(c) in Q30.
        let sa = sin_q30(a) as i64;
        let ca = cos_q30(a) as i64;
        let sb = sin_q30(b) as i64;
        let cb = cos_q30(b) as i64;
        let sc = sin_q30(c) as i64;
        let cc = cos_q30(c) as i64;

        let ca_sb = (ca * sb) >> 30;
        let sa_sb = (sa * sb) >> 30;

        [
            [
                (ca * cb) >> 30,
                ((ca_sb * sc) >> 30) - ((sa * cc) >> 30),
                ((ca_sb * cc) >> 30) + ((sa * sc) >> 30),
            ],
            [
                (sa * cb) >> 30,
                ((sa_sb * sc) >> 30) + ((ca * cc) >> 30),
                ((sa_sb * cc) >> 30) - ((ca * sc) >> 30),
            ],
            [-sb, (cb * sc) >> 30, (cb * cc) >> 30],
        ]
    }

    fn op_attitude(&mut self, slot: usize, m: i16, a: u16, b: u16, c: u16) {
        let r = Self::build_euler_matrix_q30(a, b, c);
        let scale = m as i64;
        let mat = &mut self.att_matrices[slot % 3];
        for row in 0..3 {
            for col in 0..3 {
                mat[row][col] = ((r[row][col] * scale) >> 30) as i32;
            }
        }
    }

    fn op_objective(&self, slot: usize, x: i16, y: i16, z: i16) -> [i16; 3] {
        let m = &self.att_matrices[slot % 3];
        let (x, y, z) = (x as i64, y as i64, z as i64);
        let f = clamp_i16((m[0][0] as i64 * x + m[0][1] as i64 * y + m[0][2] as i64 * z) >> 15);
        let l = clamp_i16((m[1][0] as i64 * x + m[1][1] as i64 * y + m[1][2] as i64 * z) >> 15);
        let u = clamp_i16((m[2][0] as i64 * x + m[2][1] as i64 * y + m[2][2] as i64 * z) >> 15);
        [f, l, u]
    }

    fn op_subjective(&self, slot: usize, f: i16, l: i16, u: i16) -> [i16; 3] {
        let m = &self.att_matrices[slot % 3];
        let (f, l, u) = (f as i64, l as i64, u as i64);
        let x = clamp_i16((m[0][0] as i64 * f + m[1][0] as i64 * l + m[2][0] as i64 * u) >> 15);
        let y = clamp_i16((m[0][1] as i64 * f + m[1][1] as i64 * l + m[2][1] as i64 * u) >> 15);
        let z = clamp_i16((m[0][2] as i64 * f + m[1][2] as i64 * l + m[2][2] as i64 * u) >> 15);
        [x, y, z]
    }

    fn op_scalar(&self, slot: usize, x: i16, y: i16, z: i16) -> i16 {
        let m = &self.att_matrices[slot % 3];
        clamp_i16(
            (m[0][0] as i64 * x as i64 + m[0][1] as i64 * y as i64 + m[0][2] as i64 * z as i64)
                >> 15,
        )
    }

    fn op_gyrate(&self, a0: u16, b0: u16, c0: u16, u: u16, f: u16, l: u16) -> [i16; 3] {
        // Compose R_new = R(a0, b0, c0) * R(u, f, l) in Q30 and extract Z-Y-X Euler angles.
        let r0 = Self::build_euler_matrix_q30(a0, b0, c0);
        let rd = Self::build_euler_matrix_q30(u, f, l);
        let mut rn = [[0i64; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                rn[i][j] = (r0[i][0] * rd[0][j] + r0[i][1] * rd[1][j] + r0[i][2] * rd[2][j]) >> 30;
            }
        }
        // Extract Z-Y-X Euler angles from R_new:
        // R[2][0] = -sin(b1), R[2][1] = cos(b1)*sin(c1), R[2][2] = cos(b1)*cos(c1),
        // R[1][0] = sin(a1)*cos(b1), R[0][0] = cos(a1)*cos(b1).
        let cos_b = crate::math::isqrt_u64(
            ((rn[0][0] >> 15) * (rn[0][0] >> 15) + (rn[1][0] >> 15) * (rn[1][0] >> 15)) as u64,
        ) as i32;
        let b1 = atan2_i16((-(rn[2][0] >> 15)) as i32, cos_b);
        let a1 = atan2_i16((rn[1][0] >> 15) as i32, (rn[0][0] >> 15) as i32);
        let c1 = atan2_i16((rn[2][1] >> 15) as i32, (rn[2][2] >> 15) as i32);
        [a1, b1, c1]
    }

    /// Produces a structured register snapshot for debug inspection.
    pub fn debug_registers(&self) -> Vec<RegisterEntry> {
        if let Some(lle) = &self.lle {
            return lle.debug_registers();
        }
        alloc::vec![
            RegisterEntry::new("VAR", (self.variant == Dsp1Variant::Dsp1B) as u32, 8),
            RegisterEntry::new("CMD", self.command as u32, 8),
            RegisterEntry::new("SR", self.read_sr() as u32, 8),
            RegisterEntry::new("CAMZ", self.cam_z as u16 as u32, 16),
            RegisterEntry::new("LFE", self.l_fe as u16 as u32, 16),
            RegisterEntry::new("AAS", self.aas as u32, 16),
            RegisterEntry::new("AZS", self.azs as u32, 16),
            RegisterEntry::new("VOF", self.vof as u16 as u32, 16),
            RegisterEntry::new("CX", self.ground_cx as u16 as u32, 16),
            RegisterEntry::new("CY", self.ground_cy as u16 as u32, 16),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    fn run_cmd(dsp: &mut Dsp1, cmd: u8, inputs: &[i16], out_len: usize) -> Vec<i16> {
        assert_ne!(dsp.read_sr() & 0x80, 0);
        dsp.write_dr(cmd);
        for &w in inputs {
            dsp.write_word(w);
        }
        let mut out = Vec::with_capacity(out_len);
        for _ in 0..out_len {
            out.push(dsp.read_word());
        }
        out
    }

    #[test]
    fn test_dsp1_multiply_and_inverse() {
        let mut dsp = Dsp1::new(Dsp1Variant::Dsp1B);

        // 0.5 * 0.5 = 0.25 in Q15 (0x4000 * 0x4000 >> 15 = 0x2000)
        assert_eq!(run_cmd(&mut dsp, 0x00, &[0x4000, 0x4000], 1), vec![0x2000]);
        assert_eq!(
            run_cmd(&mut dsp, 0x00, &[-0x4000, 0x4000], 1),
            vec![-0x2000]
        );

        // Inverse of 0.5 * 2^0 => 2.0 = 1.0 * 2^1 (c = 0x7FFF, d = 1)
        let inv = run_cmd(&mut dsp, 0x10, &[0x4000, 0], 2);
        assert_eq!(inv[0], 0x7FFF);
        assert_eq!(inv[1], 1);

        // Inverse of 1.0 (0x7FFF, 0) => ~0.5 * 2^1
        let inv2 = run_cmd(&mut dsp, 0x10, &[0x7FFF, 0], 2);
        assert!((inv2[0] - 0x4000).abs() <= 2);
        assert_eq!(inv2[1], 1);
    }

    #[test]
    fn test_dsp1_trig_radius_range_distance_rotate() {
        let mut dsp = Dsp1::new(Dsp1Variant::Dsp1B);

        // Triangle: 90 degrees (0x4000), r = 1000 => (sin=1000, cos=0)
        let tri = run_cmd(&mut dsp, 0x04, &[0x4000, 1000], 2);
        assert!((tri[0] - 1000).abs() <= 1);
        assert_eq!(tri[1], 0);

        // Radius of (0x4000, 0, 0): 2 * (0x4000^2) = 0x2000_0000 => lo=0, hi=0x2000
        assert_eq!(
            run_cmd(&mut dsp, 0x08, &[0x4000, 0, 0], 2),
            vec![0x0000, 0x2000]
        );
        // Range with r=0x1000 => 0x2000 - 0x1000 = 0x1000
        assert_eq!(
            run_cmd(&mut dsp, 0x18, &[0x4000, 0, 0, 0x1000], 1),
            vec![0x1000]
        );
        // Distance => 0x2000
        assert_eq!(run_cmd(&mut dsp, 0x28, &[0x4000, 0, 0], 1), vec![0x2000]);

        // Rotate 2D by 90 degrees: (x=100, y=50) -> (50, -100)
        let rot = run_cmd(&mut dsp, 0x0C, &[0x4000, 100, 50], 2);
        assert!((rot[0] - 50).abs() <= 1);
        assert!((rot[1] + 100).abs() <= 1);
    }

    #[test]
    fn test_dsp1_3d_projection_target_and_raster() {
        let mut dsp = Dsp1::new(Dsp1Variant::Dsp1B);

        // Camera at (x0=100, y0=50, z=200), l_fe=256, l_es=256, aas=0, azs=0x2000 (45 deg down)
        let param = run_cmd(&mut dsp, 0x02, &[200, 256, 256, 0, 0x2000, 100, 50], 4);
        // At 45 deg, horizon is at vof = -l_fe = -256; center hits ground at x = 100 + 200 = 300, y = 50.
        assert!((param[0] + 256).abs() <= 2);
        assert!((param[2] - 300).abs() <= 2);
        assert!((param[3] - 50).abs() <= 2);

        // Target (h=40, v=20) -> ground (gx, gy), then Project (gx, gy, 0) -> recovers (40, 20)!
        let ground = run_cmd(&mut dsp, 0x0E, &[40, 20], 2);
        let proj = run_cmd(&mut dsp, 0x06, &[ground[0], ground[1], 0], 3);
        assert!((proj[0] - 40).abs() <= 2);
        assert!((proj[1] - 20).abs() <= 2);
        assert!(proj[2] > 0);

        // Continuous Raster (0x0A): request two scanlines, then terminate with 0x8000.
        dsp.write_dr(0x0A);
        dsp.write_word(0);
        let r0 = [
            dsp.read_word(),
            dsp.read_word(),
            dsp.read_word(),
            dsp.read_word(),
        ];
        dsp.write_word(40);
        let r1 = [
            dsp.read_word(),
            dsp.read_word(),
            dsp.read_word(),
            dsp.read_word(),
        ];
        // Closer scanline (v=40 > 0) has smaller world-step per pixel than v=0.
        assert!(r1[2].abs() < r0[2].abs());
        dsp.write_word(i16::MIN);
        // Back in command-ready mode (DRC=1 => bit 2 set).
        assert_eq!(dsp.read_sr() & 0x84, 0x84);
    }

    #[test]
    fn test_dsp1_attitude_objective_subjective_scalar_gyrate() {
        let mut dsp = Dsp1::new(Dsp1Variant::Dsp1B);

        // Slot 1 (0x11): scale = 0x7FFF (1.0), yaw = 90 deg (0x4000), pitch = 0, roll = 0.
        run_cmd(&mut dsp, 0x11, &[0x7FFF, 0x4000, 0, 0], 0);
        let local = run_cmd(&mut dsp, 0x1D, &[1000, 2000, 3000], 3);
        let back = run_cmd(&mut dsp, 0x13, &[local[0], local[1], local[2]], 3);
        assert!((back[0] - 1000).abs() <= 3);
        assert!((back[1] - 2000).abs() <= 3);
        assert!((back[2] - 3000).abs() <= 3);

        // Scalar (0x1B) equals the first component of Objective (0x1D).
        let scalar = run_cmd(&mut dsp, 0x1B, &[1000, 2000, 3000], 1);
        assert_eq!(scalar[0], local[0]);

        // Gyrate from (0,0,0) by (0x0400, 0x0200, 0x0100) recovers delta angles.
        let gyr = run_cmd(&mut dsp, 0x14, &[0, 0, 0, 0x0400, 0x0200, 0x0100], 3);
        assert!((gyr[0] - 0x0400).abs() <= 8);
        assert!((gyr[1] - 0x0200).abs() <= 8);
        assert!((gyr[2] - 0x0100).abs() <= 8);

        // Polar 3D rotation (0x1C): rotate (1000, 0, 0) by +90 deg around Z -> (0, 1000, 0)
        let pol = run_cmd(&mut dsp, 0x1C, &[0x4000, 0, 0, 1000, 0, 0], 3);
        assert!(pol[0].abs() <= 2);
        assert!((pol[1] - 1000).abs() <= 2);
        assert!(pol[2].abs() <= 2);

        // Memory test (0x0F) and DSP-1 vs DSP-1B variant version (0x2F)
        assert_eq!(run_cmd(&mut dsp, 0x0F, &[0], 1), vec![0x0000]);
        assert_eq!(run_cmd(&mut dsp, 0x2F, &[0], 1), vec![0x0101]);
        let mut dsp1a = Dsp1::new(Dsp1Variant::Dsp1);
        assert_eq!(run_cmd(&mut dsp1a, 0x2F, &[0], 1), vec![0x0100]);
    }

    #[test]
    fn test_dsp1_serde_and_byo_lle_attach() {
        let mut dsp = Dsp1::new(Dsp1Variant::Dsp1B);
        run_cmd(&mut dsp, 0x02, &[120, 200, 200, 0x1000, 0x1800, 10, 20], 4);
        let encoded = postcard::to_allocvec(&dsp).unwrap();
        let decoded: Dsp1 = postcard::from_bytes(&encoded).unwrap();
        assert_eq!(dsp, decoded);

        assert!(!dsp.is_lle_active());
        dsp.attach_firmware(&[0u8; 8192]).unwrap();
        assert!(dsp.is_lle_active());
        dsp.detach_firmware();
        assert!(!dsp.is_lle_active());
    }
}
