// SPDX-License-Identifier: MIT
//! Clean-room Sega Virtua Processor (SVP — Samsung SSP1601 16-bit DSP coprocessor).
//!
//! Engineered strictly from public SSP1601 ISA and Mega Drive cartridge bus documentation:
//! - 16-bit Harvard DSP with 2 KiB internal program RAM (`IRAM`, 1024 words), 128 KiB external
//!   `DRAM` (`0x300000..=0x31FFFF`), and dual 256-word internal data banks (`RAM0` / `RAM1`).
//! - 16 general/special registers (`-`, `X`, `Y`, `A`, `ST`, `STACK`, `PC`, `P`, `PM0..PM5`,
//!   `XST`, `AL`), 6-level hardware stack, modulo pointer registers (`r0..r7`), and
//!   programmable external memory channels (`PM0..PM5`).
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

/// Status register (`ST`) flag bits.
mod st_bits {
    pub const RPL_MASK: u16 = 0x0007;
    pub const Z: u16 = 0x2000;
    pub const N: u16 = 0x8000;
    pub const OP: u16 = 0x0080;
    pub const GP0: u16 = 0x0008;
    pub const GP1: u16 = 0x0010;
}

/// Programmable external memory channel (`PM0..PM5`) descriptor.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PmChannel {
    /// Mode word configured by writing to `PMn` while `ST.OP` (override/programming mode) is set.
    mode: u16,
    /// Current 20-bit word address in DRAM / ROM / IRAM.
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
    /// 32-bit accumulator (`GR3` = high 16 bits, `GR15 / AL` = low 16 bits).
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
    /// Shared 68k ↔ SSP1601 16-bit exchange register (`GR14` / `$A15000`/`$A15002`).
    pub xst: u16,
    /// Shared command/status flags (`GR8 / PM0` / `$A15004`):
    /// bit 0 = 68k wrote command to XST, bit 1 = SSP wrote response to XST.
    pub pm0_status: u16,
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
        // Cell coordinate decomposition: x_cell = bits 11..7, y_cell = bits 14..12?
        // Standard 128-byte-per-line (64-word stride) cell mapping:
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

    /// 68000 16-bit read from SVP communication registers (`0xA15000..=0xA1500F`).
    #[inline]
    pub fn read_comm16(&mut self, addr: u32) -> u16 {
        match addr & 0x0E {
            0x00 | 0x02 => {
                // Reading XST clears bit 1 (SSP->68k data ready)
                self.pm0_status &= !0x0002;
                self.xst
            }
            0x04 => self.pm0_status,
            0x06 => u16::from(self.halted),
            _ => 0x0000,
        }
    }

    /// 68000 16-bit write to SVP communication registers (`0xA15000..=0xA1500F`).
    #[inline]
    pub fn write_comm16(&mut self, addr: u32, val: u16) {
        match addr & 0x0E {
            0x00 | 0x02 => {
                self.xst = val;
                self.pm0_status |= 0x0001; // 68k->SSP command pending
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
    fn modulo_mask(&self) -> u8 {
        let rpl = (self.st & st_bits::RPL_MASK) as u8;
        if rpl == 0 {
            0xFF
        } else {
            (1u8 << rpl).wrapping_sub(1)
        }
    }

    #[inline]
    fn ptr_addr_and_modify(&mut self, bank: usize, reg_idx: usize, mode: u16) -> (usize, usize) {
        let r_idx = bank * 4 + reg_idx;
        if reg_idx == 3 {
            // r3 / r7 uses direct literal bank offset 0..3 from mode bits
            return (bank, usize::from(mode & 0x03));
        }
        let cur = self.r[r_idx];
        let next = match mode & 0x03 {
            0 => cur, // (ri)
            1 => cur.wrapping_add(1),
            2 => {
                // (ri)- with modulo wrap
                let m = self.modulo_mask();
                (cur & !m) | (cur.wrapping_sub(1) & m)
            }
            _ => {
                // (ri)+ with modulo wrap
                let m = self.modulo_mask();
                (cur & !m) | (cur.wrapping_add(1) & m)
            }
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

    fn read_pm(&mut self, ch: usize, rom: &[u8]) -> u16 {
        if ch == 0 {
            // PM0 reads command/status register directly
            return self.pm0_status;
        }
        let pm = &mut self.pm_read[ch];
        let addr = pm.addr;
        let mode = pm.mode;
        // Increment address based on mode auto-increment bits (bits 15..14 / 12)
        let inc = if (mode & 0x1000) != 0 {
            1u32
        } else if (mode & 0x2000) != 0 {
            0u32
        } else {
            1u32
        };
        pm.addr = pm.addr.wrapping_add(inc);

        let area = (mode >> 8) & 0x07;
        match area {
            0 | 1 => {
                // External DRAM word read
                let byte_off = ((addr as usize) * 2) & (SVP_DRAM_BYTES - 2);
                u16::from_be_bytes([self.dram[byte_off], self.dram[byte_off + 1]])
            }
            2 => {
                // Internal IRAM word read
                self.iram[(addr as usize) & (SVP_IRAM_WORDS - 1)]
            }
            _ => {
                // Cartridge ROM word read
                let byte_off = (addr as usize) * 2;
                if byte_off + 1 < rom.len() {
                    u16::from_be_bytes([rom[byte_off], rom[byte_off + 1]])
                } else {
                    0x0000
                }
            }
        }
    }

    fn write_pm(&mut self, ch: usize, val: u16) {
        if (self.st & st_bits::OP) != 0 {
            // Programming mode: latch channel mode/base address
            self.st &= !st_bits::OP;
            if (val & 0x8000) != 0 {
                self.pm_write[ch].mode = val;
                self.pm_write[ch].addr = u32::from(val & 0x00FF) << 8;
            } else {
                self.pm_read[ch].mode = val;
                self.pm_read[ch].addr = u32::from(val & 0x00FF) << 8;
            }
            return;
        }
        if ch == 0 {
            self.pm0_status = val;
            return;
        }
        let pm = &mut self.pm_write[ch];
        let addr = pm.addr;
        let mode = pm.mode;
        pm.addr = pm.addr.wrapping_add(1);

        let area = (mode >> 8) & 0x07;
        match area {
            0 | 1 => {
                // DRAM write (optional overwrite-zero skip if mode bit 11 set)
                if (mode & 0x0800) == 0 || val != 0 {
                    let byte_off = ((addr as usize) * 2) & (SVP_DRAM_BYTES - 2);
                    let [hi, lo] = val.to_be_bytes();
                    self.dram[byte_off] = hi;
                    self.dram[byte_off + 1] = lo;
                }
            }
            2 => {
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
                // Reading XST from SSP clears 68k->SSP pending bit 0
                self.pm0_status &= !0x0001;
                self.xst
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
                self.xst = val;
                self.pm0_status |= 0x0002; // SSP->68k data ready
            }
            15 => {
                self.a = (self.a & 0xFFFF_0000) | u32::from(val);
            }
            _ => {}
        }
    }

    #[inline]
    fn check_cond(&self, op: u16) -> bool {
        let cond = (op >> 4) & 0x0F;
        let invert = (op & 0x0100) != 0;
        let flag = match cond {
            0x0 => true,
            0x5 => (self.st & st_bits::Z) != 0,
            0x7 => (self.st & st_bits::N) != 0,
            0x8 => (self.st & st_bits::GP0) != 0,
            0x9 => (self.st & st_bits::GP1) != 0,
            _ => false,
        };
        if invert {
            !flag
        } else {
            flag
        }
    }

    /// Executes a single SSP1601 instruction, returning elapsed DSP cycles.
    pub fn step(&mut self, rom: &[u8]) -> u32 {
        if self.halted {
            self.cycles = self.cycles.wrapping_add(1);
            return 1;
        }

        let op = self.fetch_pc(rom);
        let top = (op >> 9) & 0x7F;
        let mut cyc = 1u32;

        match top {
            // 0x00: LD d, s (register-to-register move) or NOP (0x0000)
            0x00 => {
                if op != 0 {
                    let dst = usize::from((op >> 4) & 0x0F);
                    let src = usize::from(op & 0x0F);
                    let v = self.read_gr(src, rom);
                    self.write_gr(dst, v);
                }
            }
            // 0x01: LD d, (ri)
            0x01 => {
                let dst = usize::from((op >> 4) & 0x0F);
                let bank = usize::from((op >> 8) & 1);
                let reg = usize::from(op & 0x03);
                let mode = (op >> 2) & 0x03;
                let (b, idx) = self.ptr_addr_and_modify(bank, reg, mode);
                let v = self.read_ram(b, idx);
                self.write_gr(dst, v);
            }
            // 0x02: LD (ri), s
            0x02 => {
                let src = usize::from((op >> 4) & 0x0F);
                let bank = usize::from((op >> 8) & 1);
                let reg = usize::from(op & 0x03);
                let mode = (op >> 2) & 0x03;
                let (b, idx) = self.ptr_addr_and_modify(bank, reg, mode);
                let v = self.read_gr(src, rom);
                self.write_ram(b, idx, v);
            }
            // 0x04: LDI d, imm16
            0x04 => {
                let dst = usize::from((op >> 4) & 0x0F);
                let imm = self.fetch_pc(rom);
                self.write_gr(dst, imm);
                cyc = 2;
            }
            // 0x05: LD d, ((ri)) — double-indirect read from IRAM/ROM
            0x05 => {
                let dst = usize::from((op >> 4) & 0x0F);
                let bank = usize::from((op >> 8) & 1);
                let reg = usize::from(op & 0x03);
                let mode = (op >> 2) & 0x03;
                let (b, idx) = self.ptr_addr_and_modify(bank, reg, mode);
                let ptr = self.read_ram(b, idx);
                let v = self.fetch_prog(rom, ptr);
                self.write_gr(dst, v);
                cyc = 3;
            }
            // 0x06: LDI (ri), imm16
            0x06 => {
                let bank = usize::from((op >> 8) & 1);
                let reg = usize::from(op & 0x03);
                let mode = (op >> 2) & 0x03;
                let (b, idx) = self.ptr_addr_and_modify(bank, reg, mode);
                let imm = self.fetch_pc(rom);
                self.write_ram(b, idx, imm);
                cyc = 2;
            }
            // 0x09: LD A, (addr8)
            0x09 => {
                let bank = usize::from((op >> 8) & 1);
                let idx = usize::from(op & 0xFF);
                let v = self.read_ram(bank, idx);
                self.a = (u32::from(v) << 16) | (self.a & 0xFFFF);
            }
            // 0x0A: LD (addr8), A
            0x0A => {
                let bank = usize::from((op >> 8) & 1);
                let idx = usize::from(op & 0xFF);
                self.write_ram(bank, idx, (self.a >> 16) as u16);
            }
            // 0x0C: LDI ri, imm8
            0x0C => {
                let r_idx = usize::from((op >> 8) & 0x07);
                self.r[r_idx] = (op & 0xFF) as u8;
            }
            // 0x10..=0x13: SUB A, s / (ri) / imm16 / (addr8)
            0x10..=0x13 => {
                let v = self.read_alu_operand(op, top - 0x10, rom, &mut cyc);
                self.a = self.a.wrapping_sub(v);
                self.update_zn();
            }
            // 0x14..=0x17: CMP A, s / (ri) / imm16 / (addr8)
            0x14..=0x17 => {
                let v = self.read_alu_operand(op, top - 0x14, rom, &mut cyc);
                let res = self.a.wrapping_sub(v);
                self.st &= !(st_bits::Z | st_bits::N);
                if res == 0 {
                    self.st |= st_bits::Z;
                }
                if (res & 0x8000_0000) != 0 {
                    self.st |= st_bits::N;
                }
            }
            // 0x18..=0x1B: ADD A, s / (ri) / imm16 / (addr8)
            0x18..=0x1B => {
                let v = self.read_alu_operand(op, top - 0x18, rom, &mut cyc);
                self.a = self.a.wrapping_add(v);
                self.update_zn();
            }
            // 0x20..=0x23: AND A, ...
            0x20..=0x23 => {
                let v = self.read_alu_operand(op, top - 0x20, rom, &mut cyc);
                self.a &= v | 0x0000_FFFF;
                self.update_zn();
            }
            // 0x24..=0x27: OR A, ...
            0x24..=0x27 => {
                let v = self.read_alu_operand(op, top - 0x24, rom, &mut cyc);
                self.a |= v;
                self.update_zn();
            }
            // 0x28..=0x2B: EOR A, ...
            0x28..=0x2B => {
                let v = self.read_alu_operand(op, top - 0x28, rom, &mut cyc);
                self.a ^= v;
                self.update_zn();
            }
            // 0x24 / 0x48: CALL cond, addr16
            0x2C => {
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
            // 0x2D: BRA cond, addr16
            0x2D => {
                let target = self.fetch_pc(rom);
                if self.check_cond(op) {
                    self.pc = target;
                }
                cyc = 2;
            }
            // 0x2E: MOD cond, op (SHL / SHR / NEG / ABS on 32-bit accumulator A)
            0x2E => {
                if self.check_cond(op) {
                    match op & 0x07 {
                        2 => self.a = ((self.a as i32) >> 1) as u32, // SHR arithmetic
                        3 => self.a <<= 1,                           // SHL
                        6 => self.a = (self.a as i32).wrapping_neg() as u32, // NEG
                        7 => self.a = (self.a as i32).wrapping_abs() as u32, // ABS
                        _ => {}
                    }
                    self.update_zn();
                }
            }
            // 0x30: MPYA (ri), (rj) — A += P; X = (ri); Y = (rj)
            0x30 => {
                let prod = self.product_32();
                self.a = self.a.wrapping_add(prod);
                self.update_zn();
                let (b0, i0) = self.ptr_addr_and_modify(0, usize::from(op & 3), (op >> 2) & 3);
                let (b1, i1) =
                    self.ptr_addr_and_modify(1, usize::from((op >> 4) & 3), (op >> 6) & 3);
                self.x = self.read_ram(b0, i0);
                self.y = self.read_ram(b1, i1);
            }
            // 0x31: MLD (ri), (rj) — A = 0; X = (ri); Y = (rj)
            0x31 => {
                self.a = 0;
                self.update_zn();
                let (b0, i0) = self.ptr_addr_and_modify(0, usize::from(op & 3), (op >> 2) & 3);
                let (b1, i1) =
                    self.ptr_addr_and_modify(1, usize::from((op >> 4) & 3), (op >> 6) & 3);
                self.x = self.read_ram(b0, i0);
                self.y = self.read_ram(b1, i1);
            }
            // 0x32: MPYS (ri), (rj) — A -= P; X = (ri); Y = (rj)
            0x32 => {
                let prod = self.product_32();
                self.a = self.a.wrapping_sub(prod);
                self.update_zn();
                let (b0, i0) = self.ptr_addr_and_modify(0, usize::from(op & 3), (op >> 2) & 3);
                let (b1, i1) =
                    self.ptr_addr_and_modify(1, usize::from((op >> 4) & 3), (op >> 6) & 3);
                self.x = self.read_ram(b0, i0);
                self.y = self.read_ram(b1, i1);
            }
            // 0x38: RET (pop PC from stack)
            0x38 if self.check_cond(op) && self.stack_ptr > 0 => {
                self.stack_ptr -= 1;
                self.pc = self.stack[usize::from(self.stack_ptr)];
            }
            _ => {}
        }

        self.cycles = self.cycles.wrapping_add(u64::from(cyc));
        cyc
    }

    fn read_alu_operand(&mut self, op: u16, mode: u16, rom: &[u8], cyc: &mut u32) -> u32 {
        match mode {
            0 => {
                let src = usize::from(op & 0x0F);
                if src == 3 {
                    self.a
                } else if src == 7 {
                    self.product_32()
                } else {
                    u32::from(self.read_gr(src, rom)) << 16
                }
            }
            1 => {
                let bank = usize::from((op >> 8) & 1);
                let reg = usize::from(op & 0x03);
                let m = (op >> 2) & 0x03;
                let (b, idx) = self.ptr_addr_and_modify(bank, reg, m);
                u32::from(self.read_ram(b, idx)) << 16
            }
            2 => {
                *cyc = 2;
                u32::from(self.fetch_pc(rom)) << 16
            }
            _ => {
                let bank = usize::from((op >> 8) & 1);
                let idx = usize::from(op & 0xFF);
                u32::from(self.read_ram(bank, idx)) << 16
            }
        }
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
        self.pm_read = st.pm_read;
        self.pm_write = st.pm_write;
        self.halted = st.halted;
        self.cycles = st.cycles;
    }
}
