// SPDX-License-Identifier: MIT
//! Clean-room Agnus / Alice 4-Channel Blitter (`$DFF040..$DFF074`):
//! - Channels A, B, C, D with all 256 Boolean minterms (`LF` bits 7..0)
//! - Channel A & B barrel shifters (`ASH`, `BSH`), first/last-word masks (`BLTAFWM`, `BLTALWM`)
//! - Ascending & descending mode (`DESC`), inclusive (`IFE`) & exclusive (`EFE`) area fill (`FCI`)
//! - Hardware **Bresenham line draw** (`LINE` mode, all 8 octants, `SING` single-dot-per-line,
//!   16-bit texture pattern `BLTBDAT`, minterm support `0xCA`/`0x4A`)
//! - OCS `BLTSIZE` (`$058`) and ECS/AGA extended `BLTCON0L` (`$05B`), `BLTSIZV` (`$05C`), `BLTSIZH` (`$05E`)
//! - Cycle-paced execution with `BLTPRI` (Blitter-nasty) DMA priority, `BBUSY` / `BZERO` status flags,
//!   and Paula `BLIT` IRQ (`INTREQ bit 6`).

use serde::{Deserialize, Serialize};

/// Evaluates all 256 Amiga Blitter 3-input Boolean minterms (`lf`) bitwise over 16-bit words.
#[inline(always)]
pub const fn eval_minterm(lf: u8, a: u16, b: u16, c: u16) -> u16 {
    let mut d = 0u16;
    if (lf & 0x01) != 0 {
        d |= !a & !b & !c;
    }
    if (lf & 0x02) != 0 {
        d |= !a & !b & c;
    }
    if (lf & 0x04) != 0 {
        d |= !a & b & !c;
    }
    if (lf & 0x08) != 0 {
        d |= !a & b & c;
    }
    if (lf & 0x10) != 0 {
        d |= a & !b & !c;
    }
    if (lf & 0x20) != 0 {
        d |= a & !b & c;
    }
    if (lf & 0x40) != 0 {
        d |= a & b & !c;
    }
    if (lf & 0x80) != 0 {
        d |= a & b & c;
    }
    d
}

/// Applies Amiga Blitter descending-mode inclusive (`ife`) or exclusive (`efe`) area fill to one
/// 16-bit word, scanning right-to-left (LSB bit 0 -> MSB bit 15) and carrying `fill_carry`.
#[inline]
pub fn apply_area_fill(word: u16, inclusive: bool, fill_carry: &mut bool) -> u16 {
    let mut out = 0u16;
    let mut carry = *fill_carry;
    for bit_idx in 0..16u32 {
        let bit = ((word >> bit_idx) & 1) != 0;
        let out_bit = if inclusive { carry | bit } else { carry ^ bit };
        if out_bit {
            out |= 1u16 << bit_idx;
        }
        carry ^= bit;
    }
    *fill_carry = carry;
    out
}

/// Serializable state of the Agnus / Alice 4-channel Blitter.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AmigaBlitter {
    pub bltcon0: u16,
    pub bltcon1: u16,
    pub bltafwm: u16,
    pub bltalwm: u16,

    pub bltapt: u32,
    pub bltbpt: u32,
    pub bltcpt: u32,
    pub bltdpt: u32,

    pub bltamod: i16,
    pub bltbmod: i16,
    pub bltcmod: i16,
    pub bltdmod: i16,

    pub bltadat: u16,
    pub bltbdat: u16,
    /// Latched post-shifter Channel B hold register (`BLTBHOLD`), updated on CPU `$072` write
    /// and held constant across all words when `USEB == 0`.
    pub bltbhold: u16,
    pub bltcdat: u16,

    /// ECS/AGA extended vertical height latch (`BLTSIZV`).
    pub bltsizv: u16,
    /// Active blit dimensions in words (`width`) and rows/pixels (`height`).
    pub width: u16,
    pub height: u16,

    /// Active blit execution progress.
    pub busy: bool,
    /// `true` if every computed `D` word in the most recent blit was zero (`DMACONR bit 13`).
    pub bzero: bool,
    /// Current word column `0..width` and remaining rows `height_rem`.
    pub cur_x: u16,
    pub rows_rem: u16,
    /// Barrel shifter carry words (`a_old`, `b_old`) and area-fill carry.
    pub a_old: u16,
    pub b_old: u16,
    pub fill_carry: bool,

    /// Line-mode internal state: single-dot latch per horizontal row & first-dot flag.
    pub line_sing_written: bool,
    pub line_first_dot: bool,

    /// Color clock budget accumulator for cycle-paced Blitter stepping.
    pub cck_accum: u32,
    /// Total completed blits (telemetry / verification).
    pub blits_completed: u32,
}

impl Default for AmigaBlitter {
    fn default() -> Self {
        Self::new()
    }
}

impl AmigaBlitter {
    pub fn new() -> Self {
        Self {
            bltcon0: 0,
            bltcon1: 0,
            bltafwm: 0xFFFF,
            bltalwm: 0xFFFF,
            bltapt: 0,
            bltbpt: 0,
            bltcpt: 0,
            bltdpt: 0,
            bltamod: 0,
            bltbmod: 0,
            bltcmod: 0,
            bltdmod: 0,
            bltadat: 0,
            bltbdat: 0,
            bltbhold: 0,
            bltcdat: 0,
            bltsizv: 0,
            width: 0,
            height: 0,
            busy: false,
            bzero: true,
            cur_x: 0,
            rows_rem: 0,
            a_old: 0,
            b_old: 0,
            fill_carry: false,
            line_sing_written: false,
            line_first_dot: false,
            cck_accum: 0,
            blits_completed: 0,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Writes a Blitter custom register (`reg` in `0x040..=0x074`).
    /// Returns `true` if a new blit was started (`BLTSIZE` / `BLTSIZH`).
    pub fn write_reg(&mut self, reg: u16, val: u16, chip_mask: u32) -> bool {
        match reg {
            0x040 => self.bltcon0 = val,
            0x042 => self.bltcon1 = val,
            0x044 => self.bltafwm = val,
            0x046 => self.bltalwm = val,
            0x048 => {
                self.bltcpt =
                    ((self.bltcpt & 0x0000_FFFF) | ((u32::from(val) & 0x001F) << 16)) & chip_mask
            }
            0x04A => {
                self.bltcpt = ((self.bltcpt & 0x001F_0000) | u32::from(val & 0xFFFE)) & chip_mask
            }
            0x04C => {
                self.bltbpt =
                    ((self.bltbpt & 0x0000_FFFF) | ((u32::from(val) & 0x001F) << 16)) & chip_mask
            }
            0x04E => {
                self.bltbpt = ((self.bltbpt & 0x001F_0000) | u32::from(val & 0xFFFE)) & chip_mask
            }
            0x050 => {
                // Note: in LINE mode, BLTAPT low 16 bits hold signed Bresenham error accumulator,
                // so preserve full 32-bit sign/value on high word write without masking off sign!
                self.bltapt = (self.bltapt & 0x0000_FFFF) | ((u32::from(val) & 0x001F) << 16);
            }
            0x052 => self.bltapt = (self.bltapt & 0xFFFF_0000) | u32::from(val),
            0x054 => {
                self.bltdpt =
                    ((self.bltdpt & 0x0000_FFFF) | ((u32::from(val) & 0x001F) << 16)) & chip_mask
            }
            0x056 => {
                self.bltdpt = ((self.bltdpt & 0x001F_0000) | u32::from(val & 0xFFFE)) & chip_mask
            }
            0x058 => {
                // OCS BLTSIZE trigger: bits 15..6 = H (0 -> 1024), bits 5..0 = W (0 -> 64)
                let h_raw = (val >> 6) & 0x03FF;
                let w_raw = val & 0x003F;
                let height = if h_raw == 0 { 1024 } else { h_raw };
                let width = if w_raw == 0 { 64 } else { w_raw };
                self.start_blit(width, height);
                return true;
            }
            0x05A => {
                // ECS/AGA BLTCON0L: writes low byte (minterm LF) of BLTCON0
                self.bltcon0 = (self.bltcon0 & 0xFF00) | (val & 0x00FF);
            }
            0x05C => {
                // ECS/AGA BLTSIZV: 15-bit vertical height latch (0 -> 32768)
                self.bltsizv = val & 0x7FFF;
            }
            0x05E => {
                // ECS/AGA BLTSIZH: 11-bit horizontal width trigger (0 -> 2048)
                let w_raw = val & 0x07FF;
                let width = if w_raw == 0 { 2048 } else { w_raw };
                let height = if self.bltsizv == 0 {
                    32_768
                } else {
                    self.bltsizv
                };
                self.start_blit(width, height);
                return true;
            }
            0x060 => self.bltcmod = (val & 0xFFFE) as i16,
            0x062 => self.bltbmod = (val & 0xFFFE) as i16,
            0x064 => self.bltamod = (val & 0xFFFE) as i16,
            0x066 => self.bltdmod = (val & 0xFFFE) as i16,
            0x070 => self.bltcdat = val,
            0x072 => {
                // Real Agnus shifts CPU writes to BLTBDAT immediately into BLTBHOLD using current
                // BSH/DESC and holds BLTBHOLD constant across blits when USEB == 0.
                let bsh = ((self.bltcon1 >> 12) & 0x0F) as u32;
                let desc = (self.bltcon1 & 0x0002) != 0;
                self.bltbhold = if bsh == 0 {
                    val
                } else if desc {
                    (val << bsh) | (self.b_old >> (16 - bsh))
                } else {
                    (val >> bsh) | (self.b_old << (16 - bsh))
                };
                self.b_old = val;
                self.bltbdat = val;
            }
            0x074 => self.bltadat = val,
            _ => {}
        }
        false
    }

    fn start_blit(&mut self, width: u16, height: u16) {
        self.width = width;
        self.height = height;
        self.rows_rem = height;
        self.cur_x = 0;
        self.busy = true;
        self.bzero = true;
        self.a_old = 0;
        // Only clear b_old when Channel B DMA is enabled; when USEB == 0, BLTBHOLD stays latched!
        if (self.bltcon0 & 0x0400) != 0 {
            self.b_old = 0;
        }
        self.fill_carry = (self.bltcon1 & 0x0004) != 0; // FCI
        self.line_sing_written = false;
        self.line_first_dot = true;
        self.cck_accum = 0;
    }

    /// Number of color clocks required per Blitter word/dot based on enabled DMA channels.
    #[inline]
    fn cck_per_step(&self) -> u32 {
        if (self.bltcon1 & 0x0001) != 0 {
            return 8; // Hardware Bresenham line mode: ~8 CCK per pixel
        }
        let mut active = 0u32;
        if (self.bltcon0 & 0x0800) != 0 {
            active += 1;
        }
        if (self.bltcon0 & 0x0400) != 0 {
            active += 1;
        }
        if (self.bltcon0 & 0x0200) != 0 {
            active += 1;
        }
        if (self.bltcon0 & 0x0100) != 0 {
            active += 1;
        }
        active.max(2) * 2
    }

    /// Advances the active Blitter operation by up to `cck_budget` color clocks when
    /// `DMACON` `DMAEN` (bit 9) and `BLTEN` (bit 6) are enabled.
    ///
    /// Returns `(blit_finished_irq, cck_consumed)`.
    pub fn step_cck<F>(
        &mut self,
        cck_budget: u32,
        dmacon: u16,
        chip_ram: &mut [u8],
        mut mark_chip_dirty: F,
    ) -> (bool, u32)
    where
        F: FnMut(u32),
    {
        if !self.busy {
            return (false, 0);
        }
        // Blitter DMA requires DMAEN (bit 9) and BLTEN (bit 6)
        if (dmacon & 0x0240) != 0x0240 {
            return (false, 0);
        }

        let cost = self.cck_per_step();
        self.cck_accum = self.cck_accum.saturating_add(cck_budget);
        let mut consumed = 0u32;
        let line_mode = (self.bltcon1 & 0x0001) != 0;

        while self.busy && self.cck_accum >= cost {
            self.cck_accum -= cost;
            consumed = consumed.saturating_add(cost);
            if line_mode {
                self.step_line_pixel(chip_ram, &mut mark_chip_dirty);
            } else {
                self.step_area_word(chip_ram, &mut mark_chip_dirty);
            }
        }

        if !self.busy {
            self.blits_completed = self.blits_completed.wrapping_add(1);
            (true, consumed)
        } else {
            (false, consumed)
        }
    }

    #[inline]
    fn read_chip_word(chip_ram: &[u8], addr: u32) -> u16 {
        let mask = chip_ram.len().saturating_sub(1);
        let a = ((addr as usize) & !1) & mask;
        if a + 1 < chip_ram.len() {
            u16::from_be_bytes([chip_ram[a], chip_ram[a + 1]])
        } else {
            0
        }
    }

    #[inline]
    fn write_chip_word<F>(chip_ram: &mut [u8], addr: u32, val: u16, mark_dirty: &mut F)
    where
        F: FnMut(u32),
    {
        let mask = chip_ram.len().saturating_sub(1);
        let a = ((addr as usize) & !1) & mask;
        if a + 1 < chip_ram.len() {
            let [hi, lo] = val.to_be_bytes();
            chip_ram[a] = hi;
            chip_ram[a + 1] = lo;
            mark_dirty(a as u32);
        }
    }

    /// Executes one 16-bit word of Area Mode (ascending or descending, shifters, masks, minterms, fill).
    fn step_area_word<F>(&mut self, chip_ram: &mut [u8], mark_dirty: &mut F)
    where
        F: FnMut(u32),
    {
        if self.rows_rem == 0 || self.width == 0 {
            self.busy = false;
            return;
        }

        let chip_mask = (chip_ram.len().saturating_sub(1)) as u32 & !1;
        let use_a = (self.bltcon0 & 0x0800) != 0;
        let use_b = (self.bltcon0 & 0x0400) != 0;
        let use_c = (self.bltcon0 & 0x0200) != 0;
        let use_d = (self.bltcon0 & 0x0100) != 0;
        let lf = (self.bltcon0 & 0x00FF) as u8;
        let ash = ((self.bltcon0 >> 12) & 0x0F) as u32;
        let bsh = ((self.bltcon1 >> 12) & 0x0F) as u32;
        let desc = (self.bltcon1 & 0x0002) != 0;
        let ife = (self.bltcon1 & 0x0008) != 0;
        let efe = (self.bltcon1 & 0x0010) != 0;
        let step_bytes: i32 = if desc { -2 } else { 2 };

        // Channel A fetch + first/last word mask BEFORE barrel shifting.
        if use_a {
            self.bltadat = Self::read_chip_word(chip_ram, self.bltapt);
            self.bltapt = self.bltapt.wrapping_add_signed(step_bytes) & chip_mask;
        }
        let mut a_masked = self.bltadat;
        if self.cur_x == 0 {
            a_masked &= self.bltafwm;
        }
        if self.cur_x + 1 == self.width {
            a_masked &= self.bltalwm;
        }
        let a_shifted = if ash == 0 {
            a_masked
        } else if desc {
            (a_masked << ash) | (self.a_old >> (16 - ash))
        } else {
            (a_masked >> ash) | (self.a_old << (16 - ash))
        };
        self.a_old = a_masked;

        // Channel B fetch + barrel shift (when USEB == 0, hold latched BLTBHOLD constant!).
        let b_shifted = if use_b {
            self.bltbdat = Self::read_chip_word(chip_ram, self.bltbpt);
            self.bltbpt = self.bltbpt.wrapping_add_signed(step_bytes) & chip_mask;
            let b_raw = self.bltbdat;
            let shifted = if bsh == 0 {
                b_raw
            } else if desc {
                (b_raw << bsh) | (self.b_old >> (16 - bsh))
            } else {
                (b_raw >> bsh) | (self.b_old << (16 - bsh))
            };
            self.b_old = b_raw;
            self.bltbhold = shifted;
            shifted
        } else {
            self.bltbhold
        };

        // Channel C fetch.
        if use_c {
            self.bltcdat = Self::read_chip_word(chip_ram, self.bltcpt);
            self.bltcpt = self.bltcpt.wrapping_add_signed(step_bytes) & chip_mask;
        }

        // Evaluate 256-minterm Boolean function.
        let mut d_val = eval_minterm(lf, a_shifted, b_shifted, self.bltcdat);

        // Descending inclusive/exclusive area fill.
        if desc && (ife || efe) {
            d_val = apply_area_fill(d_val, ife, &mut self.fill_carry);
        }

        if d_val != 0 {
            self.bzero = false;
        }

        if use_d {
            Self::write_chip_word(chip_ram, self.bltdpt, d_val, mark_dirty);
            self.bltdpt = self.bltdpt.wrapping_add_signed(step_bytes) & chip_mask;
        }

        self.cur_x += 1;
        if self.cur_x >= self.width {
            self.cur_x = 0;
            self.rows_rem -= 1;
            // Apply signed modulos at end of row (negated in descending mode!).
            let mod_sign: i32 = if desc { -1 } else { 1 };
            if use_a {
                self.bltapt = self
                    .bltapt
                    .wrapping_add_signed(i32::from(self.bltamod) * mod_sign)
                    & chip_mask;
            }
            if use_b {
                self.bltbpt = self
                    .bltbpt
                    .wrapping_add_signed(i32::from(self.bltbmod) * mod_sign)
                    & chip_mask;
            }
            if use_c {
                self.bltcpt = self
                    .bltcpt
                    .wrapping_add_signed(i32::from(self.bltcmod) * mod_sign)
                    & chip_mask;
            }
            if use_d {
                self.bltdpt = self
                    .bltdpt
                    .wrapping_add_signed(i32::from(self.bltdmod) * mod_sign)
                    & chip_mask;
            }
            // Reload fill carry at start of next row (FCI bit 2 of BLTCON1).
            self.fill_carry = (self.bltcon1 & 0x0004) != 0;

            if self.rows_rem == 0 {
                self.busy = false;
            }
        }
    }

    /// Executes one pixel of hardware Bresenham Line Draw mode (`BLTCON1 bit 0 = 1`).
    fn step_line_pixel<F>(&mut self, chip_ram: &mut [u8], mark_dirty: &mut F)
    where
        F: FnMut(u32),
    {
        if self.rows_rem == 0 {
            self.busy = false;
            return;
        }

        let chip_mask = (chip_ram.len().saturating_sub(1)) as u32 & !1;
        let lf = (self.bltcon0 & 0x00FF) as u8;
        let use_c = (self.bltcon0 & 0x0200) != 0;
        let use_d = (self.bltcon0 & 0x0100) != 0;
        let mut ash = (self.bltcon0 >> 12) & 0x0F;
        let mut bsh = (self.bltcon1 >> 12) & 0x0F;
        let mut sign = (self.bltcon1 & 0x0040) != 0;
        let sud = (self.bltcon1 & 0x0010) != 0; // 1 = X major, 0 = Y major
        let sul = (self.bltcon1 & 0x0008) != 0; // 1 = negative minor ("sometimes") axis
        let aul = (self.bltcon1 & 0x0004) != 0; // 1 = negative major ("always") axis
        let sing = (self.bltcon1 & 0x0002) != 0; // single dot per horizontal scanline

        let c_val = if use_c {
            Self::read_chip_word(chip_ram, self.bltcpt)
        } else {
            self.bltcdat
        };
        self.bltcdat = c_val;

        let tex_bit = ((self.bltbdat >> bsh) & 1) != 0;
        let a_word = if sing && self.line_sing_written {
            0
        } else {
            (self.bltadat & self.bltafwm) >> ash
        };
        let b_word = if tex_bit { 0xFFFF } else { 0x0000 };
        let d_val = eval_minterm(lf, a_word, b_word, c_val);

        if d_val != 0 {
            self.bzero = false;
        }
        if use_d {
            let dst = if self.line_first_dot {
                self.bltdpt
            } else {
                self.bltcpt
            };
            Self::write_chip_word(chip_ram, dst, d_val, mark_dirty);
        }
        if sing {
            self.line_sing_written = true;
        }
        self.line_first_dot = false;

        // Rotate texture bit index down by 1 (mod 16).
        bsh = bsh.wrapping_sub(1) & 0x0F;

        // Advance Bresenham octant coordinates & error accumulator in `bltapt` (low 16 bits signed).
        let err = (self.bltapt & 0xFFFF) as u16 as i16;
        let mut step_x_pos = false;
        let mut step_x_neg = false;
        let mut step_y_pos = false;
        let mut step_y_neg = false;

        if sud {
            // Major axis = X (AUL), minor axis = Y (SUL)
            if aul {
                step_x_neg = true;
            } else {
                step_x_pos = true;
            }
            if !sign {
                if sul {
                    step_y_neg = true;
                } else {
                    step_y_pos = true;
                }
            }
        } else {
            // Major axis = Y (AUL), minor axis = X (SUL)
            if aul {
                step_y_neg = true;
            } else {
                step_y_pos = true;
            }
            if !sign {
                if sul {
                    step_x_neg = true;
                } else {
                    step_x_pos = true;
                }
            }
        }

        let new_err = if !sign {
            err.wrapping_add(self.bltamod)
        } else {
            err.wrapping_add(self.bltbmod)
        };
        sign = new_err < 0;
        self.bltapt = (self.bltapt & 0xFFFF_0000) | u32::from(new_err as u16);

        if step_x_pos {
            ash += 1;
            if ash >= 16 {
                ash = 0;
                self.bltcpt = self.bltcpt.wrapping_add(2) & chip_mask;
            }
        } else if step_x_neg {
            if ash == 0 {
                ash = 15;
                self.bltcpt = self.bltcpt.wrapping_sub(2) & chip_mask;
            } else {
                ash -= 1;
            }
        }

        if step_y_pos {
            self.bltcpt = self.bltcpt.wrapping_add_signed(i32::from(self.bltcmod)) & chip_mask;
            self.line_sing_written = false;
        } else if step_y_neg {
            self.bltcpt = self.bltcpt.wrapping_add_signed(-i32::from(self.bltcmod)) & chip_mask;
            self.line_sing_written = false;
        }

        self.bltdpt = self.bltcpt;
        self.bltcon0 = (self.bltcon0 & 0x0FFF) | (ash << 12);
        self.bltcon1 = (self.bltcon1 & 0x0FBF) | (bsh << 12) | if sign { 0x0040 } else { 0 };

        self.rows_rem -= 1;
        if self.rows_rem == 0 {
            self.busy = false;
        }
    }
}
