// SPDX-License-Identifier: MIT
//! Sega 32X MARS System Control Registers, `COMM0..COMM7` Lockstep Sync, Interrupt Routing
//! (`VRES`, `VINT`, `HINT`, `CMD`, `PWM`), and Dual-Bank `4 × 16-bit` 68k → SH-2 DREQ Hardware FIFO.

use serde::{Deserialize, Serialize};

/// Number of 16-bit communication registers (`COMM0..COMM7`).
pub const MARS_COMM_COUNT: usize = 8;

/// Hardware capacity of the Dual-Bank `4 × 16-bit` DREQ FIFO (`2 banks × 4 words = 8 words`).
pub const DREQ_FIFO_BANK_WORDS: usize = 4;
pub const DREQ_FIFO_TOTAL_WORDS: usize = DREQ_FIFO_BANK_WORDS * 2;

/// SH-2 external IRL levels for Sega 32X interrupts (autovectored via `64 + (level >> 1)`).
pub mod irq_level {
    /// `VRES` (Reset button) -> Vector `71` (`VBR + 0x11C`).
    pub const VRES: u8 = 14;
    /// `VINT` (VBlank) -> Vector `70` (`VBR + 0x118`).
    pub const VINT: u8 = 12;
    /// `HINT` (HBlank / H-Count) -> Vector `69` (`VBR + 0x114`).
    pub const HINT: u8 = 10;
    /// `CMD` (68k `INTM`/`INTS` command) -> Vector `68` (`VBR + 0x110`).
    pub const CMD: u8 = 8;
    /// `PWM` (PWM Timer) -> Vector `67` (`VBR + 0x10C`).
    pub const PWM: u8 = 6;
}

/// SH-2 interrupt mask / pending bit positions (`0x0000_4000` bits `3..=0`).
pub mod irq_bit {
    pub const PWM: u8 = 1 << 0;
    pub const CMD: u8 = 1 << 1;
    pub const HINT: u8 = 1 << 2;
    pub const VINT: u8 = 1 << 3;
    pub const VRES: u8 = 1 << 4;
}

/// Per-SH-2 interrupt mask and level-triggered pending latches (independent for Master & Slave).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Sh2IrqState {
    /// Enabled interrupts mask (`bits 3..0 = V, H, C, P`; `VRES` is always unmasked).
    pub mask: u8,
    /// Pending interrupt flags (`bits 4..0 = VRES, VINT, HINT, CMD, PWM`).
    pub pending: u8,
}

impl Sh2IrqState {
    #[inline]
    pub fn reset(&mut self) {
        self.mask = 0;
        self.pending = 0;
    }

    /// Returns the highest-priority enabled SH-2 external IRL level (`Some((level, None))`),
    /// or `None` when no enabled interrupt is pending.
    #[inline]
    pub const fn highest_irl(&self) -> Option<(u8, Option<u8>)> {
        if (self.pending & irq_bit::VRES) != 0 {
            return Some((irq_level::VRES, None));
        }
        let active = self.pending & self.mask;
        if (active & irq_bit::VINT) != 0 {
            Some((irq_level::VINT, None))
        } else if (active & irq_bit::HINT) != 0 {
            Some((irq_level::HINT, None))
        } else if (active & irq_bit::CMD) != 0 {
            Some((irq_level::CMD, None))
        } else if (active & irq_bit::PWM) != 0 {
            Some((irq_level::PWM, None))
        } else {
            None
        }
    }
}

/// Dual-bank `4 × 16-bit` (`8`-word total) 68k → SH-2 DREQ Hardware FIFO.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DreqFifo {
    buf: [u16; DREQ_FIFO_TOTAL_WORDS],
    head: u8,
    len: u8,
}

impl DreqFifo {
    pub const fn new() -> Self {
        Self {
            buf: [0; DREQ_FIFO_TOTAL_WORDS],
            head: 0,
            len: 0,
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.buf = [0; DREQ_FIFO_TOTAL_WORDS];
        self.head = 0;
        self.len = 0;
    }

    #[inline]
    pub const fn len(&self) -> usize {
        self.len as usize
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// `true` when both 4-word hardware FIFO banks are full (`8` words buffered).
    #[inline]
    pub const fn is_full(&self) -> bool {
        (self.len as usize) >= DREQ_FIFO_TOTAL_WORDS
    }

    /// Pushes one 16-bit word from the 68000 (`0xA15112`). Returns `false` if both banks are full.
    #[inline]
    pub fn push(&mut self, word: u16) -> bool {
        if self.is_full() {
            return false;
        }
        let tail = ((self.head as usize) + (self.len as usize)) % DREQ_FIFO_TOTAL_WORDS;
        self.buf[tail] = word;
        self.len += 1;
        true
    }

    /// Pops one 16-bit word for SH-2 (`0x0000_4012` or SH-2 DMAC `DREQ0`).
    #[inline]
    pub fn pop(&mut self) -> Option<u16> {
        if self.len == 0 {
            return None;
        }
        let val = self.buf[self.head as usize];
        self.head = ((self.head as usize + 1) % DREQ_FIFO_TOTAL_WORDS) as u8;
        self.len -= 1;
        Some(val)
    }

    #[inline]
    pub const fn peek_front(&self) -> u16 {
        if self.len == 0 {
            0
        } else {
            self.buf[self.head as usize]
        }
    }
}

/// Complete Sega 32X MARS System Control, Communication, Interrupt & DREQ FIFO state.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MarsRegs {
    /// `ADEN` (`0xA15100` bit 0): 32X Adapter Enable (`1` = 32X active, `0` = MD passthrough).
    pub aden: bool,
    /// `FM` (`0xA15100` / `0x4000` bit 15): SuperVDP ownership (`0` = 68k, `1` = SH-2).
    pub fm: bool,
    /// `RES` (`0xA15100` bit 1): SH-2 Reset control (`1` = normal execution, `0` = held in reset).
    pub res: bool,
    /// `REN` (`0xA15100` bit 7): SH-2 Reset Enable status (`1` = SH-2s running).
    pub ren: bool,
    /// Edge flag set when 68k transitions `RES` from `0` -> `1`, telling scheduler to reset SH-2s.
    pub sh2_reset_strobe: bool,
    /// `RV` (`0xA15106` bit 0): ROM-to-VRAM DMA remap (`1` = raw cart ROM at `0x000000..=0x3FFFFF`).
    pub rv: bool,
    /// `DMA` (`0xA15106` bit 1): DREQ mode (`1` = 68k→SH-2 FIFO DMA).
    pub dreq_dma_mode: bool,
    /// `68S` (`0xA15106` bit 2): 68k DREQ FIFO DMA Start/Active flag.
    pub dreq_68s: bool,
    /// `Bank Set` (`0xA15104` bits 1..0): selects 1 MiB ROM bank (`0..=3`) at 68k `0x900000..=0x9FFFFF`.
    pub rom_bank: u8,
    /// `SEGA TV` register (`0xA1511A` bit 0).
    pub sega_tv: u16,

    /// Writable 68k MARS HINT vector (`0x000070..=0x000073` when `RV == 0`).
    pub m68k_hint_vector: u32,
    /// Whether guest 68k code has explicitly written `m68k_hint_vector`.
    pub m68k_hint_vector_written: bool,

    /// `HEN` (`0x4000` bit 7): enable SH-2 H-Interrupt countdown during VBlank as well as active lines.
    pub hen: bool,
    /// `HCOUNT` reload value (`0x4004` low byte: `0` = every line, `N` = every `N+1` lines).
    pub hcount_reload: u8,
    /// Active H-Interrupt scanline countdown counter.
    pub hcount_cur: u8,

    /// Independent Master (`[0]`) and Slave (`[1]`) SH-2 interrupt mask/pending registers.
    pub sh2_irq: [Sh2IrqState; 2],

    /// 8× 16-bit shared lockstep communication registers (`COMM0..COMM7`).
    pub comm: [u16; MARS_COMM_COUNT],

    /// 68k → SH-2 DREQ Source Address (`0xA15108..0xA1510B` / `0x4008..0x400B`).
    pub dreq_src: u32,
    /// 68k → SH-2 DREQ Destination Address (`0xA1510C..0xA1510F` / `0x400C..0x400F`).
    pub dreq_dst: u32,
    /// 68k → SH-2 DREQ Remaining Transfer Length in 16-bit words (`0xA15110` / `0x4010`).
    pub dreq_len: u16,
    /// Dual-bank `4 × 16-bit` DREQ Hardware FIFO (`0xA15112` W / `0x4012` R).
    pub dreq_fifo: DreqFifo,
}

impl Default for MarsRegs {
    fn default() -> Self {
        Self::new()
    }
}

impl MarsRegs {
    pub const fn new() -> Self {
        Self {
            aden: false,
            fm: false,
            res: true,
            ren: true,
            sh2_reset_strobe: false,
            rv: false,
            dreq_dma_mode: false,
            dreq_68s: false,
            rom_bank: 0,
            sega_tv: 0,
            m68k_hint_vector: 0,
            m68k_hint_vector_written: false,
            hen: false,
            hcount_reload: 0,
            hcount_cur: 0,
            sh2_irq: [Sh2IrqState {
                mask: 0,
                pending: 0,
            }; 2],
            comm: [0; MARS_COMM_COUNT],
            dreq_src: 0,
            dreq_dst: 0,
            dreq_len: 0,
            dreq_fifo: DreqFifo::new(),
        }
    }

    pub fn reset(&mut self, hle_32x_active: bool) {
        self.reset_boot(hle_32x_active, true);
    }

    /// Resets MARS registers with explicit initial `ADEN` and `RES` states while keeping `REN = 1`
    /// (SH-2 reset-ready status) independent of `RES`.
    pub fn reset_boot(&mut self, aden: bool, res: bool) {
        *self = Self::new();
        self.aden = aden;
        self.res = res;
        self.ren = true;
    }

    /// True when both SH-2 CPUs are enabled and released from reset (`ADEN && RES && REN`).
    #[inline]
    pub const fn sh2_running(&self) -> bool {
        self.aden && self.res && self.ren
    }

    /// True when the 68k → SH-2 DREQ FIFO asserts `DREQ0` to SH-2 DMAC channel 0.
    ///
    /// Asserts whenever `68S == 1`, FIFO is non-empty, and either a complete 4-word bank is ready
    /// OR the buffered count already covers `dreq_len` (handles `< 4`-word transfers and tails!).
    #[inline]
    pub const fn dreq0_asserted(&self) -> bool {
        if !self.dreq_68s || self.dreq_fifo.is_empty() {
            return false;
        }
        let len = self.dreq_fifo.len();
        len >= DREQ_FIFO_BANK_WORDS || (self.dreq_len > 0 && len >= (self.dreq_len as usize))
    }

    /// Raises `VINT` on both Master and Slave SH-2s at start of VBlank.
    #[inline]
    pub fn raise_vint(&mut self) {
        self.sh2_irq[0].pending |= irq_bit::VINT;
        self.sh2_irq[1].pending |= irq_bit::VINT;
    }

    /// Raises `VRES` on both Master and Slave SH-2s (soft Reset button).
    #[inline]
    pub fn raise_vres(&mut self) {
        self.sh2_irq[0].pending |= irq_bit::VRES;
        self.sh2_irq[1].pending |= irq_bit::VRES;
    }

    /// Raises `PWM` Timer IRQ on both Master and Slave SH-2s.
    #[inline]
    pub fn raise_pwm_irq(&mut self) {
        self.sh2_irq[0].pending |= irq_bit::PWM;
        self.sh2_irq[1].pending |= irq_bit::PWM;
    }

    /// Steps the MARS H-Interrupt scanline counter at HBlank; raises `HINT` on both SH-2s on
    /// underflow (respecting `HEN` during VBlank!).
    #[inline]
    pub fn step_hcount(&mut self, in_vblank: bool) {
        if in_vblank && !self.hen {
            self.hcount_cur = self.hcount_reload;
            return;
        }
        if self.hcount_cur == 0 {
            self.hcount_cur = self.hcount_reload;
            self.sh2_irq[0].pending |= irq_bit::HINT;
            self.sh2_irq[1].pending |= irq_bit::HINT;
        } else {
            self.hcount_cur -= 1;
        }
    }

    /// Returns the highest-priority deliverable external IRL for Master (`is_slave = false`) or
    /// Slave (`is_slave = true`) SH-2.
    #[inline]
    pub const fn sh2_external_irq(&self, is_slave: bool) -> Option<(u8, Option<u8>)> {
        self.sh2_irq[is_slave as usize].highest_irl()
    }

    // ---- 68000 Register View (`0xA15100..=0xA1512F`) ----

    pub fn read_m68k16(&self, off: u32) -> u16 {
        match off & 0x3E {
            0x00 => {
                // Adapter Control Register (`FM`, `REN`, `RES`, `ADEN`)
                (u16::from(self.fm) << 15)
                    | (u16::from(self.ren) << 7)
                    | (u16::from(self.res) << 1)
                    | u16::from(self.aden)
            }
            0x02 => {
                // Interrupt Control (`INTS` = bit 1, `INTM` = bit 0)
                let intm = u16::from((self.sh2_irq[0].pending & irq_bit::CMD) != 0);
                let ints = u16::from((self.sh2_irq[1].pending & irq_bit::CMD) != 0);
                (ints << 1) | intm
            }
            0x04 => u16::from(self.rom_bank & 0x03),
            0x06 => {
                // DREQ Control (68k view: bit 7 = FULL, bit 2 = 68S, bit 1 = DMA, bit 0 = RV)
                (u16::from(self.dreq_fifo.is_full()) << 7)
                    | (u16::from(self.dreq_68s) << 2)
                    | (u16::from(self.dreq_dma_mode) << 1)
                    | u16::from(self.rv)
            }
            0x08 => ((self.dreq_src >> 16) & 0x00FF) as u16,
            0x0A => (self.dreq_src & 0xFFFF) as u16,
            0x0C => ((self.dreq_dst >> 16) & 0x00FF) as u16,
            0x0E => (self.dreq_dst & 0xFFFF) as u16,
            0x10 => self.dreq_len,
            0x12 => self.dreq_fifo.peek_front(),
            0x1A => self.sega_tv & 0x0001,
            0x20..=0x2E => {
                let idx = (((off & 0x3E) - 0x20) >> 1) as usize;
                self.comm[idx]
            }
            _ => 0x0000,
        }
    }

    pub fn write_m68k16(&mut self, off: u32, val: u16) {
        match off & 0x3E {
            0x00 => {
                self.fm = (val & 0x8000) != 0;
                let new_res = (val & 0x0002) != 0;
                if !self.res && new_res {
                    self.sh2_reset_strobe = true;
                }
                self.res = new_res;
                // REN (`0xA15101` bit 7) is hardware reset-ready status (`1`), independent of RES.
                // ADEN latches on once enabled (standard 32X adapter behavior, cleared on hard reset).
                if (val & 0x0001) != 0 {
                    self.aden = true;
                }
            }
            0x02 => {
                if (val & 0x0001) != 0 {
                    self.sh2_irq[0].pending |= irq_bit::CMD;
                } else {
                    self.sh2_irq[0].pending &= !irq_bit::CMD;
                }
                if (val & 0x0002) != 0 {
                    self.sh2_irq[1].pending |= irq_bit::CMD;
                } else {
                    self.sh2_irq[1].pending &= !irq_bit::CMD;
                }
            }
            0x04 => {
                self.rom_bank = (val & 0x0003) as u8;
            }
            0x06 => {
                self.rv = (val & 0x0001) != 0;
                self.dreq_dma_mode = (val & 0x0002) != 0;
                let new_68s = (val & 0x0004) != 0;
                if !new_68s {
                    self.dreq_fifo.clear();
                }
                self.dreq_68s = new_68s;
            }
            0x08 => {
                self.dreq_src = (self.dreq_src & 0x0000_FFFF) | (u32::from(val & 0x00FF) << 16);
            }
            0x0A => {
                self.dreq_src = (self.dreq_src & 0x00FF_0000) | u32::from(val);
            }
            0x0C => {
                self.dreq_dst = (self.dreq_dst & 0x0000_FFFF) | (u32::from(val & 0x00FF) << 16);
            }
            0x0E => {
                self.dreq_dst = (self.dreq_dst & 0x00FF_0000) | u32::from(val);
            }
            0x10 => {
                self.dreq_len = val;
            }
            0x12 => {
                if self.dreq_68s {
                    let _ = self.dreq_fifo.push(val);
                }
            }
            0x1A => {
                self.sega_tv = val & 0x0001;
            }
            0x20..=0x2E => {
                let idx = (((off & 0x3E) - 0x20) >> 1) as usize;
                self.comm[idx] = val;
            }
            _ => {}
        }
    }

    pub fn write_m68k8(&mut self, off: u32, val: u8) {
        let aligned = off & 0x3E;
        let is_low = (off & 1) != 0;
        match aligned {
            0x00 => {
                if !is_low {
                    // High byte (`0xA15100`): bit 7 = FM
                    self.fm = (val & 0x80) != 0;
                } else {
                    // Low byte (`0xA15101`): bit 1 = RES, bit 0 = ADEN (bit 7 REN stays 1)
                    let new_res = (val & 0x02) != 0;
                    if !self.res && new_res {
                        self.sh2_reset_strobe = true;
                    }
                    self.res = new_res;
                    if (val & 0x01) != 0 {
                        self.aden = true;
                    }
                }
            }
            0x02 => {
                if is_low {
                    self.write_m68k16(0x02, u16::from(val));
                }
            }
            0x04 => {
                if is_low {
                    self.rom_bank = val & 0x03;
                }
            }
            0x06 => {
                if is_low {
                    self.write_m68k16(0x06, u16::from(val));
                }
            }
            0x20..=0x2E => {
                let idx = ((aligned - 0x20) >> 1) as usize;
                if is_low {
                    self.comm[idx] = (self.comm[idx] & 0xFF00) | u16::from(val);
                } else {
                    self.comm[idx] = (self.comm[idx] & 0x00FF) | (u16::from(val) << 8);
                }
            }
            _ => {
                let cur = self.read_m68k16(aligned);
                let next = if is_low {
                    (cur & 0xFF00) | u16::from(val)
                } else {
                    (cur & 0x00FF) | (u16::from(val) << 8)
                };
                self.write_m68k16(aligned, next);
            }
        }
    }

    // ---- SH-2 Register View (`0x0000_4000..=0x0000_402F`) ----

    pub fn read_sh2_16(&mut self, off: u32, is_slave: bool, has_cart: bool) -> u16 {
        let cpu = is_slave as usize;
        match off & 0x3E {
            0x00 => {
                // SH-2 Interrupt Mask Register:
                // Bit 15 = FM, Bit 9 = ADEN, Bit 8 = CART (0 = inserted, 1 = none),
                // Bit 7 = HEN, Bits 3..0 = V/H/C/P mask
                (u16::from(self.fm) << 15)
                    | (u16::from(self.aden) << 9)
                    | (u16::from(!has_cart) << 8)
                    | (u16::from(self.hen) << 7)
                    | u16::from(self.sh2_irq[cpu].mask & 0x0F)
            }
            0x02 => 0x0000,
            0x04 => u16::from(self.hcount_reload),
            0x06 => {
                // DREQ Control (SH-2 view: bit 15 = FULL, bit 14 = EMPTY, bit 2 = 68S, bit 1 = DMA, bit 0 = RV)
                (u16::from(self.dreq_fifo.is_full()) << 15)
                    | (u16::from(self.dreq_fifo.is_empty()) << 14)
                    | (u16::from(self.dreq_68s) << 2)
                    | (u16::from(self.dreq_dma_mode) << 1)
                    | u16::from(self.rv)
            }
            0x08 => ((self.dreq_src >> 16) & 0x00FF) as u16,
            0x0A => (self.dreq_src & 0xFFFF) as u16,
            0x0C => ((self.dreq_dst >> 16) & 0x00FF) as u16,
            0x0E => (self.dreq_dst & 0xFFFF) as u16,
            0x10 => self.dreq_len,
            0x12 => {
                // Pop next 16-bit word from the 68k→SH-2 DREQ FIFO!
                let word = self.dreq_fifo.pop().unwrap_or(0);
                if self.dreq_len > 0 {
                    self.dreq_len -= 1;
                    if self.dreq_len == 0 && self.dreq_fifo.is_empty() {
                        self.dreq_68s = false;
                    }
                }
                word
            }
            0x20..=0x2E => {
                let idx = (((off & 0x3E) - 0x20) >> 1) as usize;
                self.comm[idx]
            }
            _ => 0x0000,
        }
    }

    /// Side-effect-free peek of SH-2 MARS registers (for debugger / disassembly).
    pub fn peek_sh2_16(&self, off: u32, is_slave: bool, has_cart: bool) -> u16 {
        let cpu = is_slave as usize;
        match off & 0x3E {
            0x00 => {
                (u16::from(self.fm) << 15)
                    | (u16::from(self.aden) << 9)
                    | (u16::from(!has_cart) << 8)
                    | (u16::from(self.hen) << 7)
                    | u16::from(self.sh2_irq[cpu].mask & 0x0F)
            }
            0x04 => u16::from(self.hcount_reload),
            0x06 => {
                (u16::from(self.dreq_fifo.is_full()) << 15)
                    | (u16::from(self.dreq_fifo.is_empty()) << 14)
                    | (u16::from(self.dreq_68s) << 2)
                    | (u16::from(self.dreq_dma_mode) << 1)
                    | u16::from(self.rv)
            }
            0x08 => ((self.dreq_src >> 16) & 0x00FF) as u16,
            0x0A => (self.dreq_src & 0xFFFF) as u16,
            0x0C => ((self.dreq_dst >> 16) & 0x00FF) as u16,
            0x0E => (self.dreq_dst & 0xFFFF) as u16,
            0x10 => self.dreq_len,
            0x12 => self.dreq_fifo.peek_front(),
            0x20..=0x2E => {
                let idx = (((off & 0x3E) - 0x20) >> 1) as usize;
                self.comm[idx]
            }
            _ => 0x0000,
        }
    }

    pub fn write_sh2_16(&mut self, off: u32, val: u16, is_slave: bool) {
        let cpu = is_slave as usize;
        match off & 0x3E {
            0x00 => {
                self.fm = (val & 0x8000) != 0;
                self.hen = (val & 0x0080) != 0;
                self.sh2_irq[cpu].mask = (val & 0x000F) as u8;
            }
            0x02 => {
                // Standby Change (acknowledged no-op)
            }
            0x04 => {
                self.hcount_reload = (val & 0x00FF) as u8;
            }
            0x14 => {
                self.sh2_irq[cpu].pending &= !irq_bit::VRES;
            }
            0x16 => {
                self.sh2_irq[cpu].pending &= !irq_bit::VINT;
            }
            0x18 => {
                self.sh2_irq[cpu].pending &= !irq_bit::HINT;
            }
            0x1A => {
                self.sh2_irq[cpu].pending &= !irq_bit::CMD;
            }
            0x1C => {
                self.sh2_irq[cpu].pending &= !irq_bit::PWM;
            }
            0x20..=0x2E => {
                let idx = (((off & 0x3E) - 0x20) >> 1) as usize;
                self.comm[idx] = val;
            }
            _ => {}
        }
    }

    pub fn write_sh2_8(&mut self, off: u32, val: u8, is_slave: bool) {
        let aligned = off & 0x3E;
        let is_low = (off & 1) != 0;
        let cpu = is_slave as usize;
        match aligned {
            0x00 => {
                if !is_low {
                    self.fm = (val & 0x80) != 0;
                } else {
                    self.hen = (val & 0x80) != 0;
                    self.sh2_irq[cpu].mask = val & 0x0F;
                }
            }
            0x04 => {
                if is_low {
                    self.hcount_reload = val;
                }
            }
            0x14 => self.sh2_irq[cpu].pending &= !irq_bit::VRES,
            0x16 => self.sh2_irq[cpu].pending &= !irq_bit::VINT,
            0x18 => self.sh2_irq[cpu].pending &= !irq_bit::HINT,
            0x1A => self.sh2_irq[cpu].pending &= !irq_bit::CMD,
            0x1C => self.sh2_irq[cpu].pending &= !irq_bit::PWM,
            0x20..=0x2E => {
                let idx = ((aligned - 0x20) >> 1) as usize;
                if is_low {
                    self.comm[idx] = (self.comm[idx] & 0xFF00) | u16::from(val);
                } else {
                    self.comm[idx] = (self.comm[idx] & 0x00FF) | (u16::from(val) << 8);
                }
            }
            _ => {}
        }
    }
}
