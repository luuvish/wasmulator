// SPDX-License-Identifier: MIT
//! Clean-room Sega Virtua Processor (SVP — Samsung SSP1601 16-bit DSP coprocessor).
//!
//! Engineered strictly from public SSP1601 ISA and Mega Drive cartridge bus documentation:
//! - 16-bit Harvard DSP with 2 KiB internal program RAM (`IRAM`, 1024 words), 128 KiB external
//!   `DRAM` (`0x300000..=0x31FFFF`), and dual 256-word internal data banks (`RAM0` / `RAM1`).
//! - 16 general/external registers:
//!   `0=-`, `1=X`, `2=Y`, `3=A` (high 16 bits of 32-bit accumulator), `4=ST`, `5=STACK`,
//!   `6=PC`, `7=P` (32-bit multiplier output), `8..=13=EXT0..EXT5` (`PM0..PM5`; `EXT0` =
//!   `XST_STATUS` and `EXT3` = `XST` when `(ST & 0x60) == 0`), `14=EXT6` (`PMC` 2-word
//!   external memory programmer), `15=EXT7` (`AL`, low 16 bits of 32-bit accumulator).
//! - 6-level hardware stack, modulo pointer registers (`r0..r7`), and programmable external
//!   memory channels (`PM0..PM5`) accessing ROM, DRAM, and IRAM.
//! - 68000 bus windows:
//!   - `0x300000..=0x31FFFF`: 128 KiB DRAM (big-endian word access)
//!   - `0x390000..=0x39FFFF`: Cell/tile read window #1 (linear DRAM -> 8×8 4bpp MD cells)
//!   - `0x3A0000..=0x3AFFFF`: Cell/tile read window #2 (alternate column stride view)
//!   - `0xA15000..=0xA1500F`: 68k ↔ SSP1601 command/data/status/halt registers.

use serde::{Deserialize, Serialize};

/// SVP internal program RAM capacity in 16-bit words (`2 KiB = 1024 words`).
pub const SVP_IRAM_WORDS: usize = 1024;
/// SVP external DRAM capacity in bytes (`128 KiB`).
pub const SVP_DRAM_BYTES: usize = 128 * 1024;
/// SVP external DRAM capacity in 16-bit words (`64K words`).
pub const SVP_DRAM_WORDS: usize = SVP_DRAM_BYTES / 2;

/// Status register (`ST`) flag bits matching Samsung SSP1601 hardware.
mod st_bits {
    pub const RPL_MASK: u16 = 0x0007;
    pub const GP0: u16 = 0x0008;
    pub const GP1: u16 = 0x0010;
    pub const ST5: u16 = 0x0020;
    pub const ST6: u16 = 0x0040;
    pub const OP: u16 = 0x0080;
    pub const IE: u16 = 0x0100;
    pub const L: u16 = 0x1000;
    pub const Z: u16 = 0x2000;
    pub const OV: u16 = 0x4000;
    pub const N: u16 = 0x8000;
}

/// PM auto-increment stride table indexed by `((mode >> 11) & 0x07)`.
const PM_STRIDE_TABLE: [i32; 8] = [0, 1, 2, 4, 8, 16, 32, 128];

/// Programmable external memory channel (`PM0..PM5`) descriptor.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PmChannel {
    /// Mode word (`pmc_h`) configured via `EXT6` (`PMC`) + dummy access to `EXTn`.
    mode: u16,
    /// Current 21-bit word address in ROM (`0x00..0x0F`), DRAM (`0x18..0x19`), or IRAM (`0x1C`).
    addr: u32,
}

/// Guest-only deterministic SaveState snapshot of [`SvpCore`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SvpSaveState {
    pub iram: Vec<u16>,
    pub dram: Vec<u8>,
    pub ram0: Vec<u16>,
    pub ram1: Vec<u16>,
    pub x: u16,
    pub y: u16,
    pub a: u32,
    pub st: u16,
    pub pc: u16,
    pub stack: [u16; 6],
    pub stack_ptr: u8,
    pub r: [u8; 8],
    pub xst: u16,
    pub pm0_status: u16,
    pub pmc_l: u16,
    pub pmc_h: u16,
    pub pmc_have_addr: bool,
    pub pmc_waiting_pm: bool,
    pub pm_read: [PmChannel; 6],
    pub pm_write: [PmChannel; 6],
    pub halted: bool,
    pub cycles: u64,
}

/// Clean-room Samsung SSP1601 DSP core + 128 KiB DRAM + 68k bus bridge.
#[derive(Clone, Debug)]
pub struct SvpCore {
    /// 2 KiB internal program RAM (`PC = 0x0000..=0x03FF`).
    pub iram: [u16; SVP_IRAM_WORDS],
    /// 128 KiB external DRAM (big-endian bytes matching 68k `0x300000..=0x31FFFF`).
    pub dram: Vec<u8>,
    /// 256-word internal data RAM bank 0 (pointers `r0..r3`).
    pub ram0: [u16; 256],
    /// 256-word internal data RAM bank 1 (pointers `r4..r7`).
    pub ram1: [u16; 256],
    /// Multiplier input X (`GR1`).
    pub x: u16,
    /// Multiplier input Y (`GR2`).
    pub y: u16,
    /// 32-bit accumulator (`GR3` = high 16 bits `A`, `GR15 / EXT7` = low 16 bits `AL`).
    pub a: u32,
    /// Status register (`GR4`).
    pub st: u16,
    /// 16-bit program counter (`GR6`, word address).
    pub pc: u16,
    /// 6-level hardware call stack (`GR5`).
    stack: [u16; 6],
    stack_ptr: u8,
    /// 8-bit indirect data RAM pointer registers (`r0..r3` -> `ram0`, `r4..r7` -> `ram1`).
    pub r: [u8; 8],
    /// Shared 68k ↔ SSP1601 16-bit exchange register (`EXT3` / `$A15000`/`$A15002`).
    pub xst: u16,
    /// Shared command/status flags (`EXT0` / `$A15004`):
    /// - bit 0 (`0x0001`): SSP wrote response to `XST` (cleared on 68k read of `$A15000`/`$A15004`)
    /// - bit 1 (`0x0002`): 68k wrote command to `XST` (cleared on SSP read of `EXT0`/`EXT3`).
    pub pm0_status: u16,
    /// `PMC` (`EXT6`) low 16-bit address word latch.
    pmc_l: u16,
    /// `PMC` (`EXT6`) high 16-bit mode/area word latch.
    pmc_h: u16,
    /// `true` after first `EXT6` write (`pmc_l`), expecting second `EXT6` write (`pmc_h`).
    pmc_have_addr: bool,
    /// `true` after second `EXT6` write (`pmc_h`), arming the next `EXT0..EXT5` access to program PM.
    pmc_waiting_pm: bool,
    /// Programmable external memory read/write channels (`PM0..PM5`).
    pm_read: [PmChannel; 6],
    pm_write: [PmChannel; 6],
    /// Halted flag (controlled by 68k `$A15006` or DSP wait).
    pub halted: bool,
    /// Total SSP1601 cycles executed.
    pub cycles: u64,
}

impl Default for SvpCore {
    fn default() -> Self {
        Self::new()
    }
}

impl SvpCore {
    /// Creates a reset SVP coprocessor with 128 KiB zeroed DRAM and 2 KiB IRAM.
    pub fn new() -> Self {
        Self {
            iram: [0; SVP_IRAM_WORDS],
            dram: vec![0u8; SVP_DRAM_BYTES],
            ram0: [0; 256],
            ram1: [0; 256],
            x: 0,
            y: 0,
            a: 0,
            st: 0,
            pc: 0x0400, // Cold boot starts at ROM word 0x0400 (byte 0x0800)
            stack: [0; 6],
            stack_ptr: 0,
            r: [0; 8],
            xst: 0,
            pm0_status: 0,
            pmc_l: 0,
            pmc_h: 0,
            pmc_have_addr: false,
            pmc_waiting_pm: false,
            pm_read: [PmChannel::default(); 6],
            pm_write: [PmChannel::default(); 6],
            halted: false,
            cycles: 0,
        }
    }

    pub fn reset(&mut self) {
        self.iram.fill(0);
        self.dram.fill(0);
        self.ram0.fill(0);
        self.ram1.fill(0);
        self.x = 0;
        self.y = 0;
        self.a = 0;
        self.st = 0;
        self.pc = 0x0400;
        self.stack = [0; 6];
        self.stack_ptr = 0;
        self.r = [0; 8];
        self.xst = 0;
        self.pm0_status = 0;
        self.pmc_l = 0;
        self.pmc_h = 0;
        self.pmc_have_addr = false;
        self.pmc_waiting_pm = false;
        self.pm_read = [PmChannel::default(); 6];
        self.pm_write = [PmChannel::default(); 6];
        self.halted = false;
        self.cycles = 0;
    }

    // ---- 68000 Bus Interface ----

    /// 68000 16-bit read from SVP DRAM (`0x300000..=0x31FFFF`).
    #[inline]
    pub fn read_dram16(&self, offset: u32) -> u16 {
        let off = (offset as usize) & (SVP_DRAM_BYTES - 2);
        u16::from_be_bytes([self.dram[off], self.dram[off + 1]])
    }

    /// 68000 8-bit read from SVP DRAM (`0x300000..=0x31FFFF`).
    #[inline]
    pub fn read_dram8(&self, offset: u32) -> u8 {
        self.dram[(offset as usize) & (SVP_DRAM_BYTES - 1)]
    }

    /// 68000 16-bit write to SVP DRAM (`0x300000..=0x31FFFF`).
    #[inline]
    pub fn write_dram16(&mut self, offset: u32, val: u16) {
        let off = (offset as usize) & (SVP_DRAM_BYTES - 2);
        let [hi, lo] = val.to_be_bytes();
        self.dram[off] = hi;
        self.dram[off + 1] = lo;
    }

    /// 68000 8-bit write to SVP DRAM (`0x300000..=0x31FFFF`).
    #[inline]
    pub fn write_dram8(&mut self, offset: u32, val: u8) {
        self.dram[(offset as usize) & (SVP_DRAM_BYTES - 1)] = val;
    }

    /// 68000 16-bit read from SVP Cell/Tile translation window #1 (`0x390000..=0x39FFFF`).
    ///
    /// Translates linear 32-cell-wide framebuffer rows in DRAM into Mega Drive 8×8 4bpp VDP
    /// tile order (each tile = 32 bytes = 8 rows × 4 bytes).
    #[inline]
    pub fn read_cell1_16(&self, offset: u32) -> u16 {
        let a = (offset >> 1) & 0x7FFF;
        let word_in_row = a & 0x0001;
        let row_in_cell = (a >> 1) & 0x0007;
        let cell_x = (a >> 4) & 0x001F;
        let cell_y = (a >> 9) & 0x003F;
        let dram_word = ((cell_y * 8 + row_in_cell) * 64) + (cell_x * 2 + word_in_row);
        self.read_dram16(dram_word << 1)
    }

    /// 68000 16-bit read from SVP Cell/Tile translation window #2 (`0x3A0000..=0x3AFFFF`).
    ///
    /// Alternate column-major 32-word stride cell mapping used for narrow HUD/overlay buffers.
    #[inline]
    pub fn read_cell2_16(&self, offset: u32) -> u16 {
        let a = (offset >> 1) & 0x7FFF;
        let word_in_row = a & 0x0001;
        let row_in_cell = (a >> 1) & 0x0007;
        let cell_x = (a >> 4) & 0x000F;
        let cell_y = (a >> 8) & 0x007F;
        let dram_word = ((cell_y * 8 + row_in_cell) * 32) + (cell_x * 2 + word_in_row);
        self.read_dram16(dram_word << 1)
    }

    /// Side-effect-free 16-bit peek of SVP communication registers (`0xA15000..=0xA1500F`).
    #[inline]
    pub const fn peek_comm16(&self, addr: u32) -> u16 {
        match addr & 0x0E {
            0x00 | 0x02 => self.xst,
            0x04 => self.pm0_status,
            0x06 => self.halted as u16,
            _ => 0x0000,
        }
    }

    /// 68000 16-bit read from SVP communication registers (`0xA15000..=0xA1500F`).
    ///
    /// Hardware handshake:
    /// - Reading `$A15000`/`$A15002` returns `XST` and clears bit 0 (SSP→68k ready).
    /// - Reading `$A15004`/`$A15005` returns `XST_STATUS` and clears bit 0 (SSP→68k ready).
    #[inline]
    pub fn read_comm16(&mut self, addr: u32) -> u16 {
        match addr & 0x0E {
            0x00 | 0x02 => {
                self.pm0_status &= !0x0001;
                self.xst
            }
            0x04 => {
                let st = self.pm0_status;
                self.pm0_status &= !0x0001;
                st
            }
            0x06 => u16::from(self.halted),
            _ => 0x0000,
        }
    }

    /// 68000 16-bit write to SVP communication registers (`0xA15000..=0xA1500F`).
    ///
    /// Hardware handshake:
    /// - Writing `$A15000`/`$A15002` stores `XST` and sets bit 1 (`0x0002`, 68k→SSP pending).
    #[inline]
    pub fn write_comm16(&mut self, addr: u32, val: u16) {
        match addr & 0x0E {
            0x00 | 0x02 => {
                self.xst = val;
                self.pm0_status |= 0x0002;
            }
            0x04 => {
                self.pm0_status = val;
            }
            0x06 => {
                self.halted = (val & 0x0001) != 0;
            }
            _ => {}
        }
    }

    // ---- Internal SSP1601 Execution Helpers ----

    #[inline]
    fn fetch_prog(&self, rom: &[u8], word_addr: u16) -> u16 {
        if usize::from(word_addr) < SVP_IRAM_WORDS {
            self.iram[usize::from(word_addr)]
        } else {
            let byte_off = usize::from(word_addr) * 2;
            if byte_off + 1 < rom.len() {
                u16::from_be_bytes([rom[byte_off], rom[byte_off + 1]])
            } else {
                0x0000
            }
        }
    }

    #[inline]
    fn fetch_pc(&mut self, rom: &[u8]) -> u16 {
        let w = self.fetch_prog(rom, self.pc);
        self.pc = self.pc.wrapping_add(1);
        w
    }

    #[inline]
    fn product_32(&self) -> u32 {
        let prod = (i32::from(self.x as i16) * i32::from(self.y as i16)) << 1;
        prod as u32
    }

    #[inline]
    fn update_zn(&mut self) {
        self.st &= !(st_bits::Z | st_bits::N);
        if self.a == 0 {
            self.st |= st_bits::Z;
        }
        if (self.a & 0x8000_0000) != 0 {
            self.st |= st_bits::N;
        }
    }

    #[inline]
    fn update_zn_val(&mut self, val: u32) {
        self.st &= !(st_bits::Z | st_bits::N);
        if val == 0 {
            self.st |= st_bits::Z;
        }
        if (val & 0x8000_0000) != 0 {
            self.st |= st_bits::N;
        }
    }

    #[inline]
    fn update_arith_flags_add(&mut self, lhs: u32, rhs: u32) -> u32 {
        let (res, carry) = lhs.overflowing_add(rhs);
        let (_, ov) = (lhs as i32).overflowing_add(rhs as i32);
        self.st &= !(st_bits::L | st_bits::OV | st_bits::Z | st_bits::N);
        if carry {
            self.st |= st_bits::L;
        }
        if ov {
            self.st |= st_bits::OV;
        }
        if res == 0 {
            self.st |= st_bits::Z;
        }
        if (res & 0x8000_0000) != 0 {
            self.st |= st_bits::N;
        }
        res
    }

    #[inline]
    fn update_arith_flags_sub(&mut self, lhs: u32, rhs: u32) -> u32 {
        let (res, borrow) = lhs.overflowing_sub(rhs);
        let (_, ov) = (lhs as i32).overflowing_sub(rhs as i32);
        self.st &= !(st_bits::L | st_bits::OV | st_bits::Z | st_bits::N);
        if borrow {
            self.st |= st_bits::L;
        }
        if ov {
            self.st |= st_bits::OV;
        }
        if res == 0 {
            self.st |= st_bits::Z;
        }
        if (res & 0x8000_0000) != 0 {
            self.st |= st_bits::N;
        }
        res
    }

    #[inline]
    fn modulo_mask(&self) -> u8 {
        let rpl = (self.st & st_bits::RPL_MASK) as u8;
        if rpl == 0 {
            0xFF
        } else {
            (1u8 << rpl).wrapping_sub(1)
        }
    }

    /// Resolves `(bank, index)` for pointer register `r[bank*4 + reg_idx]` and applies modifier:
    /// - `0`: no modification `(ri)`
    /// - `1`: post-increment with modulo wrap `(ri+!)`
    /// - `2`: post-decrement with modulo wrap `(ri-)`
    /// - `3`: post-increment without modulo wrap `(ri+)`
    ///
    /// For `r3`/`r7` (`reg_idx == 3`), `mode` directly selects fixed bank word `0..=3`.
    #[inline]
    fn ptr_addr_and_modify(&mut self, bank: usize, reg_idx: usize, mode: u16) -> (usize, usize) {
        let r_idx = bank * 4 + reg_idx;
        if reg_idx == 3 {
            return (bank, usize::from(mode & 0x03));
        }
        let cur = self.r[r_idx];
        let next = match mode & 0x03 {
            0 => cur,
            1 => {
                let m = self.modulo_mask();
                (cur & !m) | (cur.wrapping_add(1) & m)
            }
            2 => {
                let m = self.modulo_mask();
                (cur & !m) | (cur.wrapping_sub(1) & m)
            }
            _ => cur.wrapping_add(1),
        };
        self.r[r_idx] = next;
        (bank, usize::from(cur))
    }

    #[inline]
    fn read_ram(&self, bank: usize, idx: usize) -> u16 {
        if bank == 0 {
            self.ram0[idx & 0xFF]
        } else {
            self.ram1[idx & 0xFF]
        }
    }

    #[inline]
    fn write_ram(&mut self, bank: usize, idx: usize, val: u16) {
        if bank == 0 {
            self.ram0[idx & 0xFF] = val;
        } else {
            self.ram1[idx & 0xFF] = val;
        }
    }

    /// Reads double-indirect program memory `((ri))` and post-increments the 16-bit pointer in RAM.
    #[inline]
    fn read_double_indirect(&mut self, bank: usize, reg: usize, mode: u16, rom: &[u8]) -> u16 {
        let (b, idx) = self.ptr_addr_and_modify(bank, reg, mode);
        let ptr = self.read_ram(b, idx);
        self.write_ram(b, idx, ptr.wrapping_add(1));
        self.fetch_prog(rom, ptr)
    }

    #[inline]
    const fn pm_step(mode: u16) -> i32 {
        let step = PM_STRIDE_TABLE[((mode >> 11) & 0x07) as usize];
        if (mode & 0x8000) != 0 {
            -step
        } else {
            step
        }
    }

    #[inline]
    const fn pm_mode_active(&self) -> bool {
        (self.st & (st_bits::ST5 | st_bits::ST6)) != 0
    }

    #[inline]
    fn program_pm_channel(&mut self, ch: usize, is_write: bool) {
        let addr = (u32::from(self.pmc_h & 0x001F) << 16) | u32::from(self.pmc_l);
        let mode = self.pmc_h;
        let desc = PmChannel { mode, addr };
        if is_write {
            self.pm_write[ch] = desc;
        } else {
            self.pm_read[ch] = desc;
        }
        self.pmc_waiting_pm = false;
        self.pmc_have_addr = false;
    }

    fn read_pm(&mut self, ch: usize, rom: &[u8]) -> u16 {
        // When PMC has been loaded with a 2-word descriptor, the next PM access programs it.
        if self.pmc_waiting_pm && (self.pm_mode_active() || (ch != 0 && ch != 3)) {
            self.program_pm_channel(ch, false);
            return 0;
        }

        // In normal XST mode (`ST5 == 0 && ST6 == 0`), EXT0 = XST_STATUS and EXT3 = XST.
        if !self.pm_mode_active() {
            if ch == 0 {
                let st = self.pm0_status;
                self.pm0_status &= !0x0002;
                return st;
            }
            if ch == 3 {
                self.pm0_status &= !0x0002;
                return self.xst;
            }
        }

        let pm = &mut self.pm_read[ch];
        let addr = pm.addr;
        let step = Self::pm_step(pm.mode);
        pm.addr = (addr as i32).wrapping_add(step) as u32 & 0x001F_FFFF;

        let area = (addr >> 16) & 0x1F;
        match area {
            0x00..=0x0F => {
                let byte_off = (addr as usize) * 2;
                if byte_off + 1 < rom.len() {
                    u16::from_be_bytes([rom[byte_off], rom[byte_off + 1]])
                } else {
                    0x0000
                }
            }
            0x18 | 0x19 => {
                let byte_off = ((addr as usize) * 2) & (SVP_DRAM_BYTES - 2);
                u16::from_be_bytes([self.dram[byte_off], self.dram[byte_off + 1]])
            }
            0x1C => self.iram[(addr as usize) & (SVP_IRAM_WORDS - 1)],
            _ => 0x0000,
        }
    }

    fn write_pm(&mut self, ch: usize, val: u16) {
        // When PMC has been loaded with a 2-word descriptor, the next PM access programs it.
        if self.pmc_waiting_pm && (self.pm_mode_active() || (ch != 0 && ch != 3)) {
            self.program_pm_channel(ch, true);
            return;
        }

        // In normal XST mode (`ST5 == 0 && ST6 == 0`), EXT0 = XST_STATUS and EXT3 = XST.
        if !self.pm_mode_active() {
            if ch == 0 {
                self.pm0_status = val;
                return;
            }
            if ch == 3 {
                self.xst = val;
                self.pm0_status |= 0x0001; // SSP->68k data ready
                return;
            }
        }

        let pm = &mut self.pm_write[ch];
        let addr = pm.addr;
        let mode = pm.mode;
        let step = Self::pm_step(mode);
        pm.addr = (addr as i32).wrapping_add(step) as u32 & 0x001F_FFFF;

        let area = (addr >> 16) & 0x1F;
        match area {
            0x18 | 0x19 => {
                let byte_off = ((addr as usize) * 2) & (SVP_DRAM_BYTES - 2);
                if (mode & 0x4000) != 0 {
                    // Overwrite mode: write only non-zero 4-bit pixel nibbles.
                    let old = u16::from_be_bytes([self.dram[byte_off], self.dram[byte_off + 1]]);
                    let mut merged = old;
                    for shift in [0u16, 4, 8, 12] {
                        let nib = (val >> shift) & 0x000F;
                        if nib != 0 {
                            merged = (merged & !(0x000F << shift)) | (nib << shift);
                        }
                    }
                    let [hi, lo] = merged.to_be_bytes();
                    self.dram[byte_off] = hi;
                    self.dram[byte_off + 1] = lo;
                } else {
                    let [hi, lo] = val.to_be_bytes();
                    self.dram[byte_off] = hi;
                    self.dram[byte_off + 1] = lo;
                }
            }
            0x1C => {
                self.iram[(addr as usize) & (SVP_IRAM_WORDS - 1)] = val;
            }
            _ => {}
        }
    }

    fn read_gr(&mut self, idx: usize, rom: &[u8]) -> u16 {
        match idx & 0x0F {
            0 => 0xFFFF,
            1 => self.x,
            2 => self.y,
            3 => (self.a >> 16) as u16,
            4 => self.st,
            5 => {
                if self.stack_ptr > 0 {
                    self.stack_ptr -= 1;
                    self.stack[usize::from(self.stack_ptr)]
                } else {
                    0
                }
            }
            6 => self.pc,
            7 => (self.product_32() >> 16) as u16,
            8..=13 => self.read_pm(idx - 8, rom),
            14 => {
                // Reading EXT6 (PMC) clears the 2-step address latch and returns `pmc_l`.
                self.pmc_have_addr = false;
                self.pmc_waiting_pm = false;
                self.pmc_l
            }
            15 => self.a as u16,
            _ => 0,
        }
    }

    fn write_gr(&mut self, idx: usize, val: u16) {
        match idx & 0x0F {
            0 => {}
            1 => self.x = val,
            2 => self.y = val,
            3 => {
                self.a = (u32::from(val) << 16) | (self.a & 0x0000_FFFF);
            }
            4 => self.st = val,
            5 => {
                if usize::from(self.stack_ptr) < self.stack.len() {
                    self.stack[usize::from(self.stack_ptr)] = val;
                    self.stack_ptr += 1;
                }
            }
            6 => self.pc = val,
            7 => {} // P is read-only
            8..=13 => self.write_pm(idx - 8, val),
            14 => {
                // EXT6 (PMC): 2-write sequence (1st = low 16b address, 2nd = high mode/area).
                if !self.pmc_have_addr {
                    self.pmc_l = val;
                    self.pmc_have_addr = true;
                    self.pmc_waiting_pm = false;
                } else {
                    self.pmc_h = val;
                    self.pmc_have_addr = false;
                    self.pmc_waiting_pm = true;
                }
            }
            15 => {
                self.a = (self.a & 0xFFFF_0000) | u32::from(val);
            }
            _ => {}
        }
    }

    /// Evaluates SSP1601 branch/call/mod condition code encoded in `op`:
    /// - `(op >> 4) & 0x0F`: condition selector (`0=always, 2=GPI0, 3=GPI1, 4=L, 5=Z, 6=OV, 7=N`)
    /// - `(op & 0x0100) != 0`: expected flag value (`0` = flag clear, `1` = flag set).
    #[inline]
    fn check_cond(&self, op: u16) -> bool {
        let cond = (op >> 4) & 0x0F;
        if cond == 0 {
            return true;
        }
        let want = (op & 0x0100) != 0;
        let flag = match cond {
            0x2 => (self.st & st_bits::GP0) != 0,
            0x3 => (self.st & st_bits::GP1) != 0,
            0x4 => (self.st & st_bits::L) != 0,
            0x5 => (self.st & st_bits::Z) != 0,
            0x6 => (self.st & st_bits::OV) != 0,
            0x7 => (self.st & st_bits::N) != 0,
            _ => false,
        };
        flag == want
    }

    #[inline]
    fn apply_alu_op(&mut self, kind: u8, operand: u32, is_32bit: bool) {
        match kind {
            // SUB
            0x20 => {
                self.a = self.update_arith_flags_sub(self.a, operand);
            }
            // CMP
            0x60 => {
                let _ = self.update_arith_flags_sub(self.a, operand);
            }
            // ADD
            0x80 => {
                self.a = self.update_arith_flags_add(self.a, operand);
            }
            // AND
            0xA0 => {
                let mask = if is_32bit {
                    operand
                } else {
                    operand | 0x0000_FFFF
                };
                self.a &= mask;
                self.update_zn();
            }
            // OR
            0xC0 => {
                self.a |= operand;
                self.update_zn();
            }
            // EOR
            0xE0 => {
                self.a ^= operand;
                self.update_zn();
            }
            _ => {}
        }
    }

    /// Executes a single Samsung SSP1601 instruction, returning elapsed DSP cycles.
    pub fn step(&mut self, rom: &[u8]) -> u32 {
        if self.halted {
            self.cycles = self.cycles.wrapping_add(1);
            return 1;
        }

        let op = self.fetch_pc(rom);
        let hi = (op >> 8) as u8;
        let mut cyc = 1u32;

        match hi {
            // 0x00: LD d, s (0x0000 = NOP, 0x0065 = RET = LD PC, STACK)
            0x00 => {
                if op != 0 {
                    let dst = usize::from((op >> 4) & 0x0F);
                    let src = usize::from(op & 0x0F);
                    if dst == 3 && src == 7 {
                        // LD A, P transfers full 32-bit product into accumulator A
                        self.a = self.product_32();
                    } else {
                        let v = self.read_gr(src, rom);
                        self.write_gr(dst, v);
                    }
                }
            }
            // 0x02/0x03: LD d, (ri)
            0x02 | 0x03 => {
                let bank = usize::from(hi & 1);
                let dst = usize::from((op >> 4) & 0x0F);
                let reg = usize::from(op & 0x03);
                let mode = (op >> 2) & 0x03;
                let (b, idx) = self.ptr_addr_and_modify(bank, reg, mode);
                let v = self.read_ram(b, idx);
                self.write_gr(dst, v);
            }
            // 0x04/0x05: LD (ri), s
            0x04 | 0x05 => {
                let bank = usize::from(hi & 1);
                let src = usize::from((op >> 4) & 0x0F);
                let reg = usize::from(op & 0x03);
                let mode = (op >> 2) & 0x03;
                let (b, idx) = self.ptr_addr_and_modify(bank, reg, mode);
                let v = self.read_gr(src, rom);
                self.write_ram(b, idx, v);
            }
            // 0x06/0x07: LD A, RAM[bank][imm8]
            0x06 | 0x07 => {
                let bank = usize::from(hi & 1);
                let idx = usize::from(op & 0xFF);
                let v = self.read_ram(bank, idx);
                self.a = (u32::from(v) << 16) | (self.a & 0x0000_FFFF);
            }
            // 0x08: LDI d, imm16
            0x08 => {
                let dst = usize::from((op >> 4) & 0x0F);
                let imm = self.fetch_pc(rom);
                self.write_gr(dst, imm);
                cyc = 2;
            }
            // 0x0A/0x0B: LD d, ((ri)) — double-indirect program read + post-increment pointer
            0x0A | 0x0B => {
                let bank = usize::from(hi & 1);
                let dst = usize::from((op >> 4) & 0x0F);
                let reg = usize::from(op & 0x03);
                let mode = (op >> 2) & 0x03;
                let v = self.read_double_indirect(bank, reg, mode, rom);
                self.write_gr(dst, v);
                cyc = 3;
            }
            // 0x0C/0x0D: LDI (ri), imm16
            0x0C | 0x0D => {
                let bank = usize::from(hi & 1);
                let reg = usize::from(op & 0x03);
                let mode = (op >> 2) & 0x03;
                let (b, idx) = self.ptr_addr_and_modify(bank, reg, mode);
                let imm = self.fetch_pc(rom);
                self.write_ram(b, idx, imm);
                cyc = 2;
            }
            // 0x0E/0x0F: LD RAM[bank][imm8], A
            0x0E | 0x0F => {
                let bank = usize::from(hi & 1);
                let idx = usize::from(op & 0xFF);
                self.write_ram(bank, idx, (self.a >> 16) as u16);
            }
            // 0x12/0x13: LD d, ri (read 8-bit pointer register value)
            0x12 | 0x13 => {
                let bank = usize::from(hi & 1);
                let dst = usize::from((op >> 4) & 0x0F);
                let reg = usize::from(op & 0x03);
                let v = u16::from(self.r[bank * 4 + reg]);
                self.write_gr(dst, v);
            }
            // 0x14/0x15: LD ri, s (write 8-bit pointer register value)
            0x14 | 0x15 => {
                let bank = usize::from(hi & 1);
                let src = usize::from((op >> 4) & 0x0F);
                let reg = usize::from(op & 0x03);
                let v = self.read_gr(src, rom);
                self.r[bank * 4 + reg] = v as u8;
            }
            // 0x18..=0x1F: LDI ri, simm8
            0x18..=0x1F => {
                let r_idx = usize::from(hi & 0x07);
                self.r[r_idx] = (op & 0xFF) as u8;
            }
            // 0x48/0x49: CALL cond, addr16
            0x48 | 0x49 => {
                let target = self.fetch_pc(rom);
                if self.check_cond(op) {
                    if usize::from(self.stack_ptr) < self.stack.len() {
                        self.stack[usize::from(self.stack_ptr)] = self.pc;
                        self.stack_ptr += 1;
                    }
                    self.pc = target;
                }
                cyc = 2;
            }
            // 0x4A: LD d, (A) — indirect read from program memory using A_hi as word address
            0x4A => {
                let dst = usize::from((op >> 4) & 0x0F);
                let addr = (self.a >> 16) as u16;
                let v = self.fetch_prog(rom, addr);
                self.write_gr(dst, v);
                cyc = 3;
            }
            // 0x4C/0x4D: BRA cond, addr16
            0x4C | 0x4D => {
                let target = self.fetch_pc(rom);
                if self.check_cond(op) {
                    self.pc = target;
                }
                cyc = 2;
            }
            // 0x90/0x91: MOD cond, acc_op (ROR/ROL/SHR/SHL/INC/DEC/NEG/ABS)
            0x90 | 0x91 => {
                if self.check_cond(op) {
                    match op & 0x07 {
                        0 => self.a = self.a.rotate_right(1),
                        1 => self.a = self.a.rotate_left(1),
                        2 => self.a = ((self.a as i32) >> 1) as u32,
                        3 => self.a <<= 1,
                        4 => self.a = self.a.wrapping_add(1),
                        5 => self.a = self.a.wrapping_sub(1),
                        6 => self.a = (self.a as i32).wrapping_neg() as u32,
                        _ => self.a = (self.a as i32).wrapping_abs() as u32,
                    }
                    self.update_zn();
                }
            }
            // 0x94: MOD f, flag_op
            0x94 => match op & 0x0F {
                2 => self.st &= !st_bits::L,
                3 => self.st |= st_bits::L,
                4 => self.st &= !st_bits::IE,
                5 => self.st |= st_bits::IE,
                8 => self.st &= !st_bits::OP,
                9 => self.st |= st_bits::OP,
                14 => self.st &= !st_bits::RPL_MASK,
                15 => self.st |= st_bits::RPL_MASK,
                _ => {}
            },
            // 0x37: MPYS (rj), (ri) — A -= P; X = (ri); Y = (rj)
            0x37 => {
                let prod = self.product_32();
                self.a = self.update_arith_flags_sub(self.a, prod);
                let (b0, i0) = self.ptr_addr_and_modify(0, usize::from(op & 3), (op >> 2) & 3);
                let (b1, i1) =
                    self.ptr_addr_and_modify(1, usize::from((op >> 4) & 3), (op >> 6) & 3);
                self.x = self.read_ram(b0, i0);
                self.y = self.read_ram(b1, i1);
            }
            // 0x97: MPYA (rj), (ri) — A += P; X = (ri); Y = (rj)
            0x97 => {
                let prod = self.product_32();
                self.a = self.update_arith_flags_add(self.a, prod);
                let (b0, i0) = self.ptr_addr_and_modify(0, usize::from(op & 3), (op >> 2) & 3);
                let (b1, i1) =
                    self.ptr_addr_and_modify(1, usize::from((op >> 4) & 3), (op >> 6) & 3);
                self.x = self.read_ram(b0, i0);
                self.y = self.read_ram(b1, i1);
            }
            // 0xB7: MLD (rj), (ri) — A = 0; X = (ri); Y = (rj)
            0xB7 => {
                self.a = 0;
                self.update_zn_val(0);
                let (b0, i0) = self.ptr_addr_and_modify(0, usize::from(op & 3), (op >> 2) & 3);
                let (b1, i1) =
                    self.ptr_addr_and_modify(1, usize::from((op >> 4) & 3), (op >> 6) & 3);
                self.x = self.read_ram(b0, i0);
                self.y = self.read_ram(b1, i1);
            }
            // ALU Ops: SUB (0x20), CMP (0x60), ADD (0x80), AND (0xA0), OR (0xC0), EOR (0xE0)
            _ => {
                let kind = hi & 0xE0;
                if matches!(kind, 0x20 | 0x60 | 0x80 | 0xA0 | 0xC0 | 0xE0) {
                    let sub = hi & 0x1F;
                    match sub {
                        // OP A, s
                        0x00 => {
                            let src = usize::from(op & 0x0F);
                            let (val, is_32) = if src == 3 {
                                (self.a, true)
                            } else if src == 7 {
                                (self.product_32(), true)
                            } else {
                                (u32::from(self.read_gr(src, rom)) << 16, false)
                            };
                            self.apply_alu_op(kind, val, is_32);
                        }
                        // OP A, (ri)
                        0x02 | 0x03 => {
                            let bank = usize::from(sub & 1);
                            let reg = usize::from(op & 0x03);
                            let mode = (op >> 2) & 0x03;
                            let (b, idx) = self.ptr_addr_and_modify(bank, reg, mode);
                            let val = u32::from(self.read_ram(b, idx)) << 16;
                            self.apply_alu_op(kind, val, false);
                        }
                        // OP A, RAM[bank][addr8]
                        0x06 | 0x07 => {
                            let bank = usize::from(sub & 1);
                            let idx = usize::from(op & 0xFF);
                            let val = u32::from(self.read_ram(bank, idx)) << 16;
                            self.apply_alu_op(kind, val, false);
                        }
                        // OPi A, imm16
                        0x08 => {
                            let imm = self.fetch_pc(rom);
                            cyc = 2;
                            self.apply_alu_op(kind, u32::from(imm) << 16, false);
                        }
                        // OP A, ((ri))
                        0x0A | 0x0B => {
                            let bank = usize::from(sub & 1);
                            let reg = usize::from(op & 0x03);
                            let mode = (op >> 2) & 0x03;
                            let val =
                                u32::from(self.read_double_indirect(bank, reg, mode, rom)) << 16;
                            cyc = 3;
                            self.apply_alu_op(kind, val, false);
                        }
                        // OP A, ri
                        0x12 | 0x13 => {
                            let bank = usize::from(sub & 1);
                            let reg = usize::from(op & 0x03);
                            let val = u32::from(self.r[bank * 4 + reg]) << 16;
                            self.apply_alu_op(kind, val, false);
                        }
                        // OPi simm8
                        0x18 => {
                            let val = u32::from(op & 0xFF) << 16;
                            self.apply_alu_op(kind, val, false);
                        }
                        _ => {}
                    }
                }
            }
        }

        self.cycles = self.cycles.wrapping_add(u64::from(cyc));
        cyc
    }

    /// Runs at least `target_cycles` SSP1601 cycles.
    pub fn run_cycles(&mut self, rom: &[u8], target_cycles: u32) -> u32 {
        if self.halted {
            self.cycles = self.cycles.wrapping_add(u64::from(target_cycles));
            return target_cycles;
        }
        let mut ran = 0u32;
        while ran < target_cycles {
            ran = ran.saturating_add(self.step(rom));
            if self.halted {
                break;
            }
        }
        ran
    }

    pub fn save_state(&self) -> SvpSaveState {
        SvpSaveState {
            iram: self.iram.to_vec(),
            dram: self.dram.clone(),
            ram0: self.ram0.to_vec(),
            ram1: self.ram1.to_vec(),
            x: self.x,
            y: self.y,
            a: self.a,
            st: self.st,
            pc: self.pc,
            stack: self.stack,
            stack_ptr: self.stack_ptr,
            r: self.r,
            xst: self.xst,
            pm0_status: self.pm0_status,
            pmc_l: self.pmc_l,
            pmc_h: self.pmc_h,
            pmc_have_addr: self.pmc_have_addr,
            pmc_waiting_pm: self.pmc_waiting_pm,
            pm_read: self.pm_read,
            pm_write: self.pm_write,
            halted: self.halted,
            cycles: self.cycles,
        }
    }

    pub fn load_state(&mut self, st: &SvpSaveState) {
        self.iram.fill(0);
        let n_iram = st.iram.len().min(SVP_IRAM_WORDS);
        self.iram[..n_iram].copy_from_slice(&st.iram[..n_iram]);
        self.dram.fill(0);
        let n_dram = st.dram.len().min(SVP_DRAM_BYTES);
        self.dram[..n_dram].copy_from_slice(&st.dram[..n_dram]);
        self.ram0.fill(0);
        let n0 = st.ram0.len().min(256);
        self.ram0[..n0].copy_from_slice(&st.ram0[..n0]);
        self.ram1.fill(0);
        let n1 = st.ram1.len().min(256);
        self.ram1[..n1].copy_from_slice(&st.ram1[..n1]);
        self.x = st.x;
        self.y = st.y;
        self.a = st.a;
        self.st = st.st;
        self.pc = st.pc;
        self.stack = st.stack;
        self.stack_ptr = st.stack_ptr.min(6);
        self.r = st.r;
        self.xst = st.xst;
        self.pm0_status = st.pm0_status;
        self.pmc_l = st.pmc_l;
        self.pmc_h = st.pmc_h;
        self.pmc_have_addr = st.pmc_have_addr;
        self.pmc_waiting_pm = st.pmc_waiting_pm;
        self.pm_read = st.pm_read;
        self.pm_write = st.pm_write;
        self.halted = st.halted;
        self.cycles = st.cycles;
    }
}
