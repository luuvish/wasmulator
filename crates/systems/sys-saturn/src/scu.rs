// SPDX-License-Identifier: MIT
//! Clean-room Sega Saturn **SCU (System Control Unit)** & **`14.3 MHz` SCU DSP**:
//! - 3-level SCU Direct & Indirect DMA (`D0`/`D1`/`D2`) across A-Bus, B-Bus, and Work RAM,
//!   supporting all 8 starting factors (`VBlank-In`, `VBlank-Out`, `HBlank-In`, `Timer 0`,
//!   `Timer 1`, `Sound Request`, `Sprite Draw End`, and Immediate Enable-bit).
//! - Interrupt Controller (`IMS` active-low mask, `IST` write-0-to-clear status) dispatching
//!   prioritized SH-2 external IRL levels (`1..=15`) and explicit vectors (`0x40..=0x5F`).
//! - Timer 0 (scanline compare `T0C`) and Timer 1 (dot compare `T1S`, mode `T1MD`).
//! - Complete clean-room `14.3 MHz` Harvard VLIW SCU DSP (`256 × 32-bit` Program RAM,
//!   `4 × 64` Data RAM banks `MD0..MD3`, `PPAF`/`PPD`/`PDA`/`PDD`, ALU + `32×32 → 48`
//!   signed multiplier + parallel X/Y/D1 moves + Load Immediate + conditional/delayed Jump +
//!   `BTM`/`LPS` loops + `DMA D0` transfers + `END`/`ENDI` with `DSP_END` IRQ) and disassembler.

use serde::{Deserialize, Serialize};

/// SCU MMIO register byte offsets relative to `0x05FE_0000`.
pub mod scu_reg {
    // DMA Level 0
    pub const D0R: u32 = 0x00;
    pub const D0W: u32 = 0x04;
    pub const D0C: u32 = 0x08;
    pub const D0AD: u32 = 0x0C;
    pub const D0EN: u32 = 0x10;
    pub const D0MD: u32 = 0x14;
    // DMA Level 1
    pub const D1R: u32 = 0x20;
    pub const D1W: u32 = 0x24;
    pub const D1C: u32 = 0x28;
    pub const D1AD: u32 = 0x2C;
    pub const D1EN: u32 = 0x30;
    pub const D1MD: u32 = 0x34;
    // DMA Level 2
    pub const D2R: u32 = 0x40;
    pub const D2W: u32 = 0x44;
    pub const D2C: u32 = 0x48;
    pub const D2AD: u32 = 0x4C;
    pub const D2EN: u32 = 0x50;
    pub const D2MD: u32 = 0x54;
    // DMA Control/Status
    pub const DSTP: u32 = 0x60;
    pub const DSTA: u32 = 0x7C;
    // SCU DSP Ports
    pub const PPAF: u32 = 0x80;
    pub const PPD: u32 = 0x84;
    pub const PDA: u32 = 0x88;
    pub const PDD: u32 = 0x8C;
    // Timers
    pub const T0C: u32 = 0x90;
    pub const T1S: u32 = 0x94;
    pub const T1MD: u32 = 0x98;
    // Interrupt Controller
    pub const IMS: u32 = 0xA0;
    pub const IST: u32 = 0xA4;
    // A-Bus & System Control
    pub const AIACK: u32 = 0xA8;
    pub const ASR0: u32 = 0xB0;
    pub const ASR1: u32 = 0xB4;
    pub const AREF: u32 = 0xB8;
    pub const RSEL: u32 = 0xC4;
    pub const VER: u32 = 0xC8;
}

/// SCU Interrupt Status (`IST`) / Mask (`IMS`) bitmasks.
pub mod scu_irq {
    pub const VBLANK_IN: u32 = 1 << 0;
    pub const VBLANK_OUT: u32 = 1 << 1;
    pub const HBLANK_IN: u32 = 1 << 2;
    pub const TIMER_0: u32 = 1 << 3;
    pub const TIMER_1: u32 = 1 << 4;
    pub const DSP_END: u32 = 1 << 5;
    pub const SOUND_REQUEST: u32 = 1 << 6;
    pub const SMPC: u32 = 1 << 7;
    pub const PAD: u32 = 1 << 8;
    pub const DMA_LEVEL2: u32 = 1 << 9;
    pub const DMA_LEVEL1: u32 = 1 << 10;
    pub const DMA_LEVEL0: u32 = 1 << 11;
    pub const DMA_ILLEGAL: u32 = 1 << 12;
    pub const SPRITE_DRAW_END: u32 = 1 << 13;
    pub const ABUS_MASK: u32 = 0xFFFF_0000;
}

/// SCU DMA starting factors (`DnMD` bits `2..=0`).
pub mod dma_factor {
    pub const VBLANK_IN: u8 = 0;
    pub const VBLANK_OUT: u8 = 1;
    pub const HBLANK_IN: u8 = 2;
    pub const TIMER_0: u8 = 3;
    pub const TIMER_1: u8 = 4;
    pub const SOUND_REQ: u8 = 5;
    pub const SPRITE_DRAW_END: u8 = 6;
    pub const IMMEDIATE: u8 = 7;
}

/// Prioritized SCU interrupt descriptor table `(ist_bit, irl_level, vector_number)`.
const SCU_IRQ_TABLE: [(u32, u8, u8); 14] = [
    (scu_irq::VBLANK_IN, 15, 0x40),
    (scu_irq::VBLANK_OUT, 14, 0x41),
    (scu_irq::HBLANK_IN, 13, 0x42),
    (scu_irq::TIMER_0, 12, 0x43),
    (scu_irq::TIMER_1, 11, 0x44),
    (scu_irq::DSP_END, 10, 0x45),
    (scu_irq::SOUND_REQUEST, 9, 0x46),
    (scu_irq::SMPC, 8, 0x47),
    (scu_irq::PAD, 8, 0x48),
    (scu_irq::DMA_LEVEL2, 6, 0x49),
    (scu_irq::DMA_LEVEL1, 6, 0x4A),
    (scu_irq::DMA_LEVEL0, 5, 0x4B),
    (scu_irq::DMA_ILLEGAL, 3, 0x4C),
    (scu_irq::SPRITE_DRAW_END, 2, 0x4D),
];

/// Abstract external memory bus interface used by SCU Direct/Indirect DMA and SCU DSP `DMA D0`.
pub trait ScuDmaBus {
    fn dma_read_u8(&mut self, addr: u32) -> u8;
    fn dma_read_u16(&mut self, addr: u32) -> u16;
    fn dma_read_u32(&mut self, addr: u32) -> u32;
    fn dma_write_u8(&mut self, addr: u32, val: u8);
    fn dma_write_u16(&mut self, addr: u32, val: u16);
    fn dma_write_u32(&mut self, addr: u32, val: u32);
}

/// One SCU DMA channel (`D0`, `D1`, or `D2`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScuDmaChannel {
    /// Read address (`DnR`, 27-bit physical).
    pub read_addr: u32,
    /// Write address (or indirect table address in indirect mode, `DnW`, 27-bit physical).
    pub write_addr: u32,
    /// Transfer byte count (`DnC`: 20-bit for D0, 12-bit for D1/D2).
    pub count: u32,
    /// Address add values (`DnAD`: bit 8 read add, bits 2..0 write add).
    pub add_val: u32,
    /// Enable (`DnEN`: bit 8 enable, bit 0 start).
    pub enable: bool,
    /// Mode (`DnMD`: bit 24 indirect, bit 16 update read, bit 8 update write, bits 2..0 factor).
    pub mode: u32,
    /// Pending immediate execution flag triggered on `DnEN` write.
    pub pending_trigger: bool,
}

impl ScuDmaChannel {
    #[inline]
    pub const fn is_indirect(&self) -> bool {
        (self.mode & 0x0100_0000) != 0
    }

    #[inline]
    pub const fn update_read(&self) -> bool {
        (self.mode & 0x0001_0000) != 0
    }

    #[inline]
    pub const fn update_write(&self) -> bool {
        (self.mode & 0x0000_0100) != 0
    }

    #[inline]
    pub const fn factor(&self) -> u8 {
        (self.mode & 0x07) as u8
    }

    #[inline]
    pub const fn read_stride(&self) -> u32 {
        if (self.add_val & 0x100) != 0 {
            4
        } else {
            0
        }
    }

    #[inline]
    pub const fn write_stride(&self) -> u32 {
        match self.add_val & 0x7 {
            0 => 0,
            1 => 2,
            2 => 4,
            3 => 8,
            4 => 16,
            5 => 32,
            6 => 64,
            _ => 128,
        }
    }
}

/// Sign-extends a `bits`-wide unsigned integer to `i32`.
#[inline]
const fn sext_i32(val: u32, bits: u32) -> i32 {
    let shift = 32 - bits;
    ((val << shift) as i32) >> shift
}

/// Masks and sign-extends a 48-bit signed integer stored inside `i64`.
#[inline]
pub const fn sext_i48(val: i64) -> i64 {
    (val << 16) >> 16
}

/// Clean-room Sega Saturn `14.3 MHz` 32-bit Harvard VLIW **SCU DSP** coprocessor.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScuDsp {
    /// `256 × 32-bit` Program RAM.
    pub program_ram: Vec<u32>,
    /// `4 × 64 × 32-bit` Data RAM banks (`MD0..MD3`).
    pub data_ram: [Vec<u32>; 4],
    /// Program Counter (`0..=255`).
    pub pc: u8,
    /// Loop Top Address (`TOP`, `0..=255`).
    pub top: u8,
    /// 12-bit Loop Counter (`LOP`, `0..=4095`).
    pub lop: u16,
    /// Four 6-bit Data RAM bank address counters (`CT0..CT3`, `0..=63`).
    pub ct: [u8; 4],
    /// Host Data RAM Port Address (`PDA`: bits 7..6 bank, bits 5..0 word offset).
    pub pda: u8,
    /// 25-bit external DMA Read Address (`RA0`, dword address -> byte `ra0 << 2`).
    pub ra0: u32,
    /// 25-bit external DMA Write Address (`WA0`, dword address -> byte `wa0 << 2`).
    pub wa0: u32,
    /// 32-bit signed Multiplier X input (`RX`).
    pub rx: i32,
    /// 32-bit signed Multiplier Y input (`RY`).
    pub ry: i32,
    /// 48-bit signed Multiplier Product register (`P` = `PH[47:32] : PL[31:0]`).
    pub p: i64,
    /// 48-bit signed Accumulator register (`AC` = `ACH[47:32] : ACL[31:0]`).
    pub ac: i64,
    /// Status flags (`S` sign, `Z` zero, `C` carry, `V` overflow, `T0` DMA busy, `E` end).
    pub flag_s: bool,
    pub flag_z: bool,
    pub flag_c: bool,
    pub flag_v: bool,
    pub flag_t0: bool,
    pub flag_e: bool,
    /// Execution active (`PPAF.EX`, bit 16).
    pub ex: bool,
    /// Execution paused (`PPAF.EP`, bit 25).
    pub ep: bool,
    /// Pending delayed jump target (SCU DSP branches execute 1 delay slot).
    pub delayed_pc: Option<u8>,
    /// Single-instruction repeat active (`LPS`).
    pub lps_active: bool,
    /// Total executed SCU DSP instructions.
    pub cycles: u64,
}

impl Default for ScuDsp {
    fn default() -> Self {
        Self::new()
    }
}

impl ScuDsp {
    pub fn new() -> Self {
        Self {
            program_ram: vec![0u32; 256],
            data_ram: [
                vec![0u32; 64],
                vec![0u32; 64],
                vec![0u32; 64],
                vec![0u32; 64],
            ],
            pc: 0,
            top: 0,
            lop: 0,
            ct: [0; 4],
            pda: 0,
            ra0: 0,
            wa0: 0,
            rx: 0,
            ry: 0,
            p: 0,
            ac: 0,
            flag_s: false,
            flag_z: false,
            flag_c: false,
            flag_v: false,
            flag_t0: false,
            flag_e: false,
            ex: false,
            ep: false,
            delayed_pc: None,
            lps_active: false,
            cycles: 0,
        }
    }

    pub fn reset(&mut self) {
        self.program_ram.fill(0);
        for bank in &mut self.data_ram {
            bank.fill(0);
        }
        self.pc = 0;
        self.top = 0;
        self.lop = 0;
        self.ct = [0; 4];
        self.pda = 0;
        self.ra0 = 0;
        self.wa0 = 0;
        self.rx = 0;
        self.ry = 0;
        self.p = 0;
        self.ac = 0;
        self.flag_s = false;
        self.flag_z = false;
        self.flag_c = false;
        self.flag_v = false;
        self.flag_t0 = false;
        self.flag_e = false;
        self.ex = false;
        self.ep = false;
        self.delayed_pc = None;
        self.lps_active = false;
        self.cycles = 0;
    }

    pub fn post_load_restore(&mut self) {
        if self.program_ram.len() != 256 {
            self.program_ram.resize(256, 0);
        }
        for bank in &mut self.data_ram {
            if bank.len() != 64 {
                bank.resize(64, 0);
            }
        }
    }

    /// Reads `PPAF` (`0x05FE_0080`) without side-effects (for debugger inspection).
    pub fn peek_ppaf(&self) -> u32 {
        u32::from(self.pc)
            | (u32::from(self.ex) << 16)
            | (u32::from(self.flag_e) << 18)
            | (u32::from(self.flag_v) << 19)
            | (u32::from(self.flag_c) << 20)
            | (u32::from(self.flag_z) << 21)
            | (u32::from(self.flag_s) << 22)
            | (u32::from(self.flag_t0) << 23)
            | (u32::from(self.ep) << 25)
    }

    /// Reads `PPAF` (`0x05FE_0080`) — clears `E` (end) and `V` (overflow) flags on read.
    pub fn read_ppaf(&mut self) -> u32 {
        let val = self.peek_ppaf();
        self.flag_e = false;
        self.flag_v = false;
        val
    }

    /// Writes `PPAF` (`0x05FE_0080`). Returns `true` if single-step (`ES`, bit 17) was requested.
    pub fn write_ppaf(&mut self, val: u32) -> bool {
        if (val & (1 << 26)) != 0 {
            // PR: Pause Reset
            self.ep = false;
        } else if (val & (1 << 25)) != 0 {
            // EP: Pause Execution
            self.ep = true;
        }
        if (val & (1 << 15)) != 0 {
            // LE: Load Program Counter
            self.pc = (val & 0xFF) as u8;
            self.delayed_pc = None;
            self.lps_active = false;
        }
        self.ex = (val & (1 << 16)) != 0;
        if self.ex {
            self.flag_e = false;
            self.ep = false;
        }
        (val & (1 << 17)) != 0
    }

    /// Writes `PPD` (`0x05FE_0084`): writes instruction to `program_ram[pc]` and increments `pc`.
    pub fn write_ppd(&mut self, val: u32) {
        self.program_ram[usize::from(self.pc)] = val;
        self.pc = self.pc.wrapping_add(1);
    }

    /// Writes `PDA` (`0x05FE_0088`): sets Data RAM bank & word pointer (`bits 7..0`).
    pub fn write_pda(&mut self, val: u32) {
        self.pda = (val & 0xFF) as u8;
    }

    /// Reads `PDD` (`0x05FE_008C`): reads Data RAM word at `pda` and auto-increments offset mod 64.
    pub fn read_pdd(&mut self) -> u32 {
        let bank = ((self.pda >> 6) & 3) as usize;
        let idx = (self.pda & 0x3F) as usize;
        let val = self.data_ram[bank][idx];
        self.pda = (self.pda & 0xC0) | ((self.pda.wrapping_add(1)) & 0x3F);
        val
    }

    /// Writes `PDD` (`0x05FE_008C`): writes Data RAM word at `pda` and auto-increments offset mod 64.
    pub fn write_pdd(&mut self, val: u32) {
        let bank = ((self.pda >> 6) & 3) as usize;
        let idx = (self.pda & 0x3F) as usize;
        self.data_ram[bank][idx] = val;
        self.pda = (self.pda & 0xC0) | ((self.pda.wrapping_add(1)) & 0x3F);
    }

    fn read_ram_src(&mut self, code: u32) -> u32 {
        let bank = (code & 3) as usize;
        let idx = (self.ct[bank] & 0x3F) as usize;
        let val = self.data_ram[bank][idx];
        if (code & 4) != 0 {
            self.ct[bank] = self.ct[bank].wrapping_add(1) & 0x3F;
        }
        val
    }

    fn read_d1_src(&mut self, code: u32, alu_res: i64) -> u32 {
        match code & 0xF {
            0..=7 => self.read_ram_src(code),
            9 => (alu_res as u64 & 0xFFFF_FFFF) as u32, // ALL (ALU output [31:0])
            10 => ((alu_res >> 16) as u64 & 0xFFFF_FFFF) as u32, // ALH (ALU output [47:16])
            _ => 0,
        }
    }

    fn write_dest(&mut self, dest: u32, val: u32) {
        match dest & 0xF {
            0..=3 => {
                let bank = (dest & 3) as usize;
                let idx = (self.ct[bank] & 0x3F) as usize;
                self.data_ram[bank][idx] = val;
                self.ct[bank] = self.ct[bank].wrapping_add(1) & 0x3F;
            }
            4 => self.rx = val as i32,
            5 => self.p = i64::from(val as i32), // PL sign-extended to 48 bits
            6 => self.ra0 = val & 0x01FF_FFFF,
            7 => self.wa0 = val & 0x01FF_FFFF,
            10 => self.lop = (val & 0x0FFF) as u16,
            11 => self.top = (val & 0xFF) as u8,
            12..=15 => {
                let bank = (dest - 12) as usize;
                self.ct[bank] = (val & 0x3F) as u8;
            }
            _ => {}
        }
    }

    fn eval_cond(&self, cond: u32) -> bool {
        let polarity = (cond & 0x20) != 0;
        let test = match cond & 0x1F {
            0x01 => self.flag_z,
            0x02 => self.flag_s,
            0x03 => self.flag_z || self.flag_s,
            0x04 => self.flag_c,
            0x08 => self.flag_t0,
            _ => true,
        };
        if (cond & 0x1F) == 0 {
            true
        } else if polarity {
            test
        } else {
            !test
        }
    }

    /// Executes one 32-bit SCU DSP VLIW instruction. Returns `true` if `ENDI` raised `DSP_END` IRQ.
    pub fn step_one<B: ScuDmaBus>(&mut self, bus: &mut B) -> bool {
        let cur_pc = self.pc;
        let word = self.program_ram[usize::from(cur_pc)];
        self.cycles = self.cycles.wrapping_add(1);

        // Advance PC (handling LPS repeat or delayed jump target).
        let next_pc = if self.lps_active {
            if self.lop > 0 {
                self.lop -= 1;
                cur_pc
            } else {
                self.lps_active = false;
                cur_pc.wrapping_add(1)
            }
        } else if let Some(target) = self.delayed_pc.take() {
            target
        } else {
            cur_pc.wrapping_add(1)
        };
        self.pc = next_pc;

        let mut raised_irq = false;
        let top2 = word >> 30;
        match top2 {
            // Operation command (`00xx_xxxx`)
            0b00 => {
                // 1. Evaluate ALU using pre-cycle AC and P.
                //    Note: D1-Bus `ALL`/`ALH` read this cycle's ALU output (`alu_res`, which equals
                //    pre-cycle `self.ac` on ALU NOP) even when Y-Bus executes `CLR A` in parallel!
                let alu_op = (word >> 26) & 0xF;
                let al = (self.ac as u64 & 0xFFFF_FFFF) as u32;
                let pl = (self.p as u64 & 0xFFFF_FFFF) as u32;
                let mut alu_res: i64 = self.ac;
                match alu_op {
                    0 => {} // NOP
                    1 => {
                        let r = al & pl;
                        self.flag_z = r == 0;
                        self.flag_s = (r & 0x8000_0000) != 0;
                        self.flag_c = false;
                        alu_res = i64::from(r as i32);
                    }
                    2 => {
                        let r = al | pl;
                        self.flag_z = r == 0;
                        self.flag_s = (r & 0x8000_0000) != 0;
                        self.flag_c = false;
                        alu_res = i64::from(r as i32);
                    }
                    3 => {
                        let r = al ^ pl;
                        self.flag_z = r == 0;
                        self.flag_s = (r & 0x8000_0000) != 0;
                        self.flag_c = false;
                        alu_res = i64::from(r as i32);
                    }
                    4 => {
                        // ADD (32-bit AL + PL)
                        let sum = u64::from(al) + u64::from(pl);
                        let r = sum as u32;
                        let ovf = ((!(al ^ pl)) & (al ^ r) & 0x8000_0000) != 0;
                        self.flag_z = r == 0;
                        self.flag_s = (r & 0x8000_0000) != 0;
                        self.flag_c = (sum >> 32) != 0;
                        self.flag_v |= ovf;
                        alu_res = i64::from(r as i32);
                    }
                    5 => {
                        // SUB (32-bit AL - PL)
                        let (r, borrow) = al.overflowing_sub(pl);
                        let ovf = (((al ^ pl) & (al ^ r)) & 0x8000_0000) != 0;
                        self.flag_z = r == 0;
                        self.flag_s = (r & 0x8000_0000) != 0;
                        self.flag_c = borrow;
                        self.flag_v |= ovf;
                        alu_res = i64::from(r as i32);
                    }
                    6 => {
                        // AD2 (full 48-bit AC + P)
                        let sum = self.ac.wrapping_add(self.p);
                        let r48 = sext_i48(sum);
                        let carry = ((self.ac as u64 & 0xFFFF_FFFF_FFFF)
                            + (self.p as u64 & 0xFFFF_FFFF_FFFF))
                            >> 48;
                        let ovf = r48 != sum;
                        self.flag_z = r48 == 0;
                        self.flag_s = r48 < 0;
                        self.flag_c = carry != 0;
                        self.flag_v |= ovf;
                        alu_res = r48;
                    }
                    8 => {
                        // SR (arithmetic right shift 1)
                        self.flag_c = (al & 1) != 0;
                        let r = ((al as i32) >> 1) as u32;
                        self.flag_z = r == 0;
                        self.flag_s = (r & 0x8000_0000) != 0;
                        alu_res = i64::from(r as i32);
                    }
                    9 => {
                        // RR (rotate right 1)
                        self.flag_c = (al & 1) != 0;
                        let r = al.rotate_right(1);
                        self.flag_z = r == 0;
                        self.flag_s = (r & 0x8000_0000) != 0;
                        alu_res = i64::from(r as i32);
                    }
                    10 => {
                        // SL (shift left 1)
                        self.flag_c = (al & 0x8000_0000) != 0;
                        let r = al << 1;
                        self.flag_z = r == 0;
                        self.flag_s = (r & 0x8000_0000) != 0;
                        alu_res = i64::from(r as i32);
                    }
                    11 => {
                        // RL (rotate left 1)
                        self.flag_c = (al & 0x8000_0000) != 0;
                        let r = al.rotate_left(1);
                        self.flag_z = r == 0;
                        self.flag_s = (r & 0x8000_0000) != 0;
                        alu_res = i64::from(r as i32);
                    }
                    15 => {
                        // RL8 (rotate left 8)
                        self.flag_c = (al & 0x0100_0000) != 0;
                        let r = al.rotate_left(8);
                        self.flag_z = r == 0;
                        self.flag_s = (r & 0x8000_0000) != 0;
                        alu_res = i64::from(r as i32);
                    }
                    _ => {}
                }

                // Compute 32×32 -> 48-bit signed product from pre-cycle RX/RY before X/Y overwrite them.
                let mul_prod = sext_i48(i64::from(self.rx).wrapping_mul(i64::from(self.ry)));

                // 2. X-Bus (`bits 25..20`)
                let x_load = (word & (1 << 25)) != 0;
                let p_op = (word >> 23) & 3;
                let x_src = (word >> 20) & 7;
                let x_val = if x_load || p_op == 3 {
                    self.read_ram_src(x_src)
                } else {
                    0
                };
                if x_load {
                    self.rx = x_val as i32;
                }
                match p_op {
                    2 => self.p = mul_prod,
                    3 => self.p = i64::from(x_val as i32),
                    _ => {}
                }

                // 3. Y-Bus (`bits 19..14`)
                let y_load = (word & (1 << 19)) != 0;
                let a_op = (word >> 17) & 3;
                let y_src = (word >> 14) & 7;
                let y_val = if y_load || a_op == 3 {
                    self.read_ram_src(y_src)
                } else {
                    0
                };
                if y_load {
                    self.ry = y_val as i32;
                }
                match a_op {
                    1 => self.ac = 0,
                    2 => self.ac = alu_res,
                    3 => self.ac = i64::from(y_val as i32),
                    _ => {}
                }

                // 4. D1-Bus (`bits 13..0`)
                let d1_op = (word >> 12) & 3;
                let d1_dst = (word >> 8) & 0xF;
                match d1_op {
                    1 => {
                        let imm = sext_i32(word & 0xFF, 8) as u32;
                        self.write_dest(d1_dst, imm);
                    }
                    3 => {
                        let val = self.read_d1_src(word & 0xF, alu_res);
                        self.write_dest(d1_dst, val);
                    }
                    _ => {}
                }
            }

            // Load Immediate command (`10xx_xxxx`)
            0b10 => {
                let dst = (word >> 26) & 0xF;
                let is_cond = (word & (1 << 25)) != 0;
                let (take, imm) = if is_cond {
                    let cond = (word >> 19) & 0x3F;
                    (self.eval_cond(cond), sext_i32(word & 0x7_FFFF, 19) as u32)
                } else {
                    (true, sext_i32(word & 0x01FF_FFFF, 25) as u32)
                };
                if take {
                    if dst == 12 {
                        // Load PC (delayed jump!)
                        self.top = self.pc;
                        self.delayed_pc = Some((imm & 0xFF) as u8);
                    } else {
                        self.write_dest(dst, imm);
                    }
                }
            }

            // Control commands (`11xx_xxxx`)
            0b11 => {
                let sub = (word >> 28) & 3;
                match sub {
                    // DMA D0 command (`1100`)
                    0 => {
                        self.execute_dma(word, bus);
                    }
                    // Jump command (`1101`)
                    1 => {
                        let cond = (word >> 19) & 0x7F;
                        if cond == 0 || self.eval_cond(cond & 0x3F) {
                            self.top = self.pc;
                            self.delayed_pc = Some((word & 0xFF) as u8);
                        }
                    }
                    // Loop Bottom command (`1110`)
                    2 => {
                        if (word & (1 << 27)) != 0 {
                            // LPS: repeat next instruction LOP + 1 times
                            self.lps_active = true;
                        } else if self.lop != 0 {
                            // BTM: decrement LOP and branch back to TOP after 1 delay slot
                            self.lop -= 1;
                            self.delayed_pc = Some(self.top);
                        }
                    }
                    // End command (`1111`)
                    _ => {
                        self.ex = false;
                        self.flag_e = true;
                        self.delayed_pc = None;
                        self.lps_active = false;
                        if (word & (1 << 27)) != 0 {
                            // ENDI
                            raised_irq = true;
                        }
                    }
                }
            }
            _ => {}
        }

        raised_irq
    }

    /// Executes an SCU DSP `DMA D0` transfer between external Saturn memory (`RA0`/`WA0`) and
    /// DSP Data RAM (`MD0..MD3`) or Program RAM.
    fn execute_dma<B: ScuDmaBus>(&mut self, word: u32, bus: &mut B) {
        let hold = (word & (1 << 14)) != 0;
        let indirect_len = (word & (1 << 13)) != 0;
        let to_external = (word & (1 << 12)) != 0;
        let add_code = (word >> 15) & 7;
        // Official SCU DSP DMA `add` field (bits 17..15) in 32-bit dword units:
        //   0 -> +0 B (0 dwords), 1 -> +2 B (16-bit B-bus: 1 dword/pair),
        //   2 -> +4 B (1 dword),  3 -> +8 B (2 dwords), 4 -> +16 B (4 dwords),
        //   5 -> +32 B (8 dwords), 6 -> +64 B (16 dwords), 7 -> +128 B (32 dwords).
        let stride_dwords: u32 = match add_code {
            0 => 0,
            1 | 2 => 1,
            c => 1u32 << (c - 2),
        };
        let ram_sel = ((word >> 8) & 7) as usize;
        let count: u32 = if indirect_len {
            self.read_ram_src(word & 7) & 0xFF
        } else {
            let imm = word & 0xFF;
            if imm == 0 {
                256
            } else {
                imm
            }
        };

        self.flag_t0 = true;
        if to_external {
            // DSP Data RAM -> External D0 (`WA0`)
            let mut dst = self.wa0;
            let bank = ram_sel & 3;
            for _ in 0..count {
                let idx = (self.ct[bank] & 0x3F) as usize;
                let data = self.data_ram[bank][idx];
                self.ct[bank] = self.ct[bank].wrapping_add(1) & 0x3F;
                bus.dma_write_u32((dst << 2) & 0x07FF_FFFC, data);
                dst = dst.wrapping_add(stride_dwords) & 0x01FF_FFFF;
            }
            if !hold {
                self.wa0 = dst;
            }
        } else {
            // External D0 (`RA0`) -> DSP Data RAM or Program RAM (`ram_sel == 4`)
            let mut src = self.ra0;
            let step = if add_code == 0 { 0 } else { 1 };
            for i in 0..count {
                let data = bus.dma_read_u32((src << 2) & 0x07FF_FFFC);
                if ram_sel == 4 {
                    let p_idx = (self.pc.wrapping_add(i as u8)) as usize;
                    self.program_ram[p_idx] = data;
                } else {
                    let bank = ram_sel & 3;
                    let idx = (self.ct[bank] & 0x3F) as usize;
                    self.data_ram[bank][idx] = data;
                    self.ct[bank] = self.ct[bank].wrapping_add(1) & 0x3F;
                }
                src = src.wrapping_add(step) & 0x01FF_FFFF;
            }
            if !hold {
                self.ra0 = src;
            }
        }
        self.flag_t0 = false;
    }

    /// Runs up to `max_steps` SCU DSP instructions while `EX == 1 && !EP`.
    /// Returns `true` if `ENDI` triggered `SCU_IRQ::DSP_END`.
    pub fn run_steps<B: ScuDmaBus>(&mut self, bus: &mut B, max_steps: u32) -> bool {
        if !self.ex || self.ep {
            return false;
        }
        let mut irq = false;
        for _ in 0..max_steps {
            if !self.ex || self.ep {
                break;
            }
            if self.step_one(bus) {
                irq = true;
                break;
            }
        }
        irq
    }
}

/// Disassembles one 32-bit SCU DSP VLIW instruction for [`wasmulator_core_api::DebugInspector`].
pub fn disasm_scu_dsp(word: u32) -> String {
    match word >> 30 {
        0b00 => {
            if word == 0 {
                return String::from("NOP");
            }
            let alu = match (word >> 26) & 0xF {
                0 => "",
                1 => "AND",
                2 => "OR",
                3 => "XOR",
                4 => "ADD",
                5 => "SUB",
                6 => "AD2",
                8 => "SR",
                9 => "RR",
                10 => "SL",
                11 => "RL",
                15 => "RL8",
                _ => "ALU?",
            };
            let mut parts: Vec<String> = Vec::new();
            if !alu.is_empty() {
                parts.push(alu.to_string());
            }
            if (word & (1 << 25)) != 0 {
                parts.push(format!("MOV {}, X", dsp_ram_name((word >> 20) & 7)));
            }
            match (word >> 23) & 3 {
                2 => parts.push(String::from("MOV MUL, P")),
                3 => parts.push(format!("MOV {}, P", dsp_ram_name((word >> 20) & 7))),
                _ => {}
            }
            if (word & (1 << 19)) != 0 {
                parts.push(format!("MOV {}, Y", dsp_ram_name((word >> 14) & 7)));
            }
            match (word >> 17) & 3 {
                1 => parts.push(String::from("CLR A")),
                2 => parts.push(String::from("MOV ALU, A")),
                3 => parts.push(format!("MOV {}, A", dsp_ram_name((word >> 14) & 7))),
                _ => {}
            }
            let dst = dsp_dest_name((word >> 8) & 0xF);
            match (word >> 12) & 3 {
                1 => parts.push(format!("MOV #{}, {}", sext_i32(word & 0xFF, 8), dst)),
                3 => parts.push(format!("MOV {}, {}", dsp_d1_src_name(word & 0xF), dst)),
                _ => {}
            }
            if parts.is_empty() {
                String::from("NOP")
            } else {
                parts.join(" ; ")
            }
        }
        0b10 => {
            let dst = dsp_dest_name((word >> 26) & 0xF);
            if (word & (1 << 25)) != 0 {
                let cond = dsp_cond_name((word >> 19) & 0x3F);
                let imm = sext_i32(word & 0x7_FFFF, 19);
                format!("MVI #{imm:#X}, {dst}, {cond}")
            } else {
                let imm = sext_i32(word & 0x01FF_FFFF, 25);
                format!("MVI #{imm:#X}, {dst}")
            }
        }
        0b11 => match (word >> 28) & 3 {
            0 => {
                let dir = if (word & (1 << 12)) != 0 {
                    "RAM->D0"
                } else {
                    "D0->RAM"
                };
                let hold = if (word & (1 << 14)) != 0 { "H" } else { "" };
                let bank = (word >> 8) & 7;
                let cnt = word & 0xFF;
                format!("DMA{hold} {dir} MD{bank}, #{cnt}")
            }
            1 => {
                let target = word & 0xFF;
                let cond = (word >> 19) & 0x7F;
                if cond == 0 {
                    format!("JMP ${target:02X}")
                } else {
                    format!("JMP {}, ${target:02X}", dsp_cond_name(cond & 0x3F))
                }
            }
            2 => {
                if (word & (1 << 27)) != 0 {
                    String::from("LPS")
                } else {
                    String::from("BTM")
                }
            }
            _ => {
                if (word & (1 << 27)) != 0 {
                    String::from("ENDI")
                } else {
                    String::from("END")
                }
            }
        },
        _ => format!("DW {word:#010X}"),
    }
}

fn dsp_ram_name(code: u32) -> &'static str {
    match code & 7 {
        0 => "M0",
        1 => "M1",
        2 => "M2",
        3 => "M3",
        4 => "MC0",
        5 => "MC1",
        6 => "MC2",
        _ => "MC3",
    }
}

fn dsp_d1_src_name(code: u32) -> &'static str {
    match code & 0xF {
        0..=7 => dsp_ram_name(code),
        9 => "ALL",
        10 => "ALH",
        _ => "ZERO",
    }
}

fn dsp_dest_name(code: u32) -> &'static str {
    match code & 0xF {
        0 => "MC0",
        1 => "MC1",
        2 => "MC2",
        3 => "MC3",
        4 => "RX",
        5 => "PL",
        6 => "RA0",
        7 => "WA0",
        10 => "LOP",
        11 => "TOP",
        12 => "CT0",
        13 => "CT1",
        14 => "CT2",
        15 => "CT3",
        _ => "?",
    }
}

fn dsp_cond_name(cond: u32) -> &'static str {
    match cond {
        0x01 => "NZ",
        0x02 => "NS",
        0x03 => "NZS",
        0x04 => "NC",
        0x08 => "NT0",
        0x21 => "Z",
        0x22 => "S",
        0x23 => "ZS",
        0x24 => "C",
        0x28 => "T0",
        _ => "ALWAYS",
    }
}

/// Complete Sega Saturn System Control Unit (SCU): 3-level DMA, Timers 0/1, INTC, and SCU DSP.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Scu {
    pub dma: [ScuDmaChannel; 3],
    pub dsta: u32,
    pub dsp: ScuDsp,
    /// Timer 0 scanline compare value (`T0C`, 10-bit).
    pub t0c: u16,
    /// Timer 1 dot compare value (`T1S`, 9-bit).
    pub t1s: u16,
    /// Timer 1 mode (`T1MD`: bit 0 enable timers, bit 8 mode `0=every line, 1=T0 match line`).
    pub t1md: u16,
    /// Interrupt Mask Register (`IMS`, active-low: `0` = enabled, `1` = masked; reset `0xBFFF`).
    pub ims: u32,
    /// Interrupt Status Register (`IST`, `1` = pending, write-0-to-clear).
    pub ist: u32,
    /// A-Bus registers (`ASR0`, `ASR1`, `AREF`, `RSEL`).
    pub asr0: u32,
    pub asr1: u32,
    pub aref: u32,
    pub rsel: u32,
    /// Pending single-step request for SCU DSP triggered via `PPAF.ES`.
    #[serde(skip)]
    pub dsp_step_pending: bool,
    /// Total completed SCU DMA transfers (telemetry).
    pub dma_transfers: u64,
}

impl Default for Scu {
    fn default() -> Self {
        Self::new()
    }
}

impl Scu {
    pub fn new() -> Self {
        Self {
            dma: [ScuDmaChannel::default(); 3],
            dsta: 0,
            dsp: ScuDsp::new(),
            t0c: 0,
            t1s: 0,
            t1md: 0,
            ims: 0x0000_BFFF,
            ist: 0,
            asr0: 0,
            asr1: 0,
            aref: 0,
            rsel: 0,
            dsp_step_pending: false,
            dma_transfers: 0,
        }
    }

    pub fn reset(&mut self) {
        self.dma = [ScuDmaChannel::default(); 3];
        self.dsta = 0;
        self.dsp.reset();
        self.t0c = 0;
        self.t1s = 0;
        self.t1md = 0;
        self.ims = 0x0000_BFFF;
        self.ist = 0;
        self.asr0 = 0;
        self.asr1 = 0;
        self.aref = 0;
        self.rsel = 0;
        self.dsp_step_pending = false;
        self.dma_transfers = 0;
    }

    pub fn post_load_restore(&mut self) {
        self.dsp.post_load_restore();
        self.dsp_step_pending = false;
    }

    /// Raises one or more SCU interrupt bits in `IST`.
    #[inline]
    pub fn raise_irq(&mut self, mask: u32) {
        self.ist |= mask;
    }

    /// Returns the highest-priority unmasked SCU interrupt `(irl_level, Some(vector))` for Master SH-2.
    #[inline]
    pub fn highest_pending_irq(&self) -> Option<(u8, Option<u8>)> {
        let active = self.ist & !self.ims;
        if active == 0 {
            return None;
        }
        let lo = active & 0x3FFF;
        if lo != 0 {
            let idx = lo.trailing_zeros() as usize;
            let (_, level, vec) = SCU_IRQ_TABLE[idx];
            return Some((level, Some(vec)));
        }
        let abus = active >> 16;
        if abus != 0 {
            let idx = abus.trailing_zeros() as u8;
            let level = match idx {
                0..=3 => 7,
                4..=7 => 4,
                _ => 1,
            };
            return Some((level, Some(0x50 + idx)));
        }
        None
    }

    /// Acknowledges an accepted Master SH-2 SCU interrupt by clearing its `IST` bit.
    pub fn acknowledge_irq(&mut self, vector: u8) {
        for &(bit, _, vec) in &SCU_IRQ_TABLE {
            if vec == vector {
                self.ist &= !bit;
                return;
            }
        }
        if (0x50..=0x5F).contains(&vector) {
            let bit = 1u32 << (16 + (vector - 0x50));
            self.ist &= !bit;
        }
    }

    /// Evaluates Timer 0 & Timer 1 on scanline `vcnt`, raising `TIMER_0` / `TIMER_1` IRQs
    /// and returning which DMA trigger factors fired (`(t0_fired, t1_fired)`).
    pub fn on_scanline(&mut self, vcnt: u16) -> (bool, bool) {
        if (self.t1md & 0x0001) == 0 {
            return (false, false);
        }
        let t0_match = (vcnt & 0x3FF) == (self.t0c & 0x3FF);
        if t0_match {
            self.raise_irq(scu_irq::TIMER_0);
        }
        let t1_only_on_t0 = (self.t1md & 0x0100) != 0;
        let t1_fire = !t1_only_on_t0 || t0_match;
        if t1_fire {
            self.raise_irq(scu_irq::TIMER_1);
        }
        (t0_match, t1_fire)
    }

    /// Reads a 32-bit SCU register at `offset & 0xFF`.
    pub fn read_u32(&mut self, offset: u32) -> u32 {
        match offset & 0xFC {
            scu_reg::D0R => self.dma[0].read_addr,
            scu_reg::D0W => self.dma[0].write_addr,
            scu_reg::D0C => self.dma[0].count,
            scu_reg::D0AD => self.dma[0].add_val,
            scu_reg::D0EN => u32::from(self.dma[0].enable) << 8,
            scu_reg::D0MD => self.dma[0].mode,
            scu_reg::D1R => self.dma[1].read_addr,
            scu_reg::D1W => self.dma[1].write_addr,
            scu_reg::D1C => self.dma[1].count,
            scu_reg::D1AD => self.dma[1].add_val,
            scu_reg::D1EN => u32::from(self.dma[1].enable) << 8,
            scu_reg::D1MD => self.dma[1].mode,
            scu_reg::D2R => self.dma[2].read_addr,
            scu_reg::D2W => self.dma[2].write_addr,
            scu_reg::D2C => self.dma[2].count,
            scu_reg::D2AD => self.dma[2].add_val,
            scu_reg::D2EN => u32::from(self.dma[2].enable) << 8,
            scu_reg::D2MD => self.dma[2].mode,
            scu_reg::DSTA => self.dsta,
            scu_reg::PPAF => self.dsp.read_ppaf(),
            scu_reg::PDD => self.dsp.read_pdd(),
            scu_reg::IMS => self.ims,
            scu_reg::IST => self.ist,
            scu_reg::ASR0 => self.asr0,
            scu_reg::ASR1 => self.asr1,
            scu_reg::AREF => self.aref,
            scu_reg::RSEL => self.rsel,
            scu_reg::VER => 0x0000_0004,
            _ => 0,
        }
    }

    /// Writes a 32-bit SCU register at `offset & 0xFF`.
    /// Returns `true` if immediate DMA or DSP single-step requires bus servicing.
    pub fn write_u32(&mut self, offset: u32, val: u32) -> bool {
        let mut need_service = false;
        match offset & 0xFC {
            scu_reg::D0R => self.dma[0].read_addr = val & 0x07FF_FFFF,
            scu_reg::D0W => self.dma[0].write_addr = val & 0x07FF_FFFF,
            scu_reg::D0C => self.dma[0].count = val & 0x000F_FFFF,
            scu_reg::D0AD => self.dma[0].add_val = val & 0x0107,
            scu_reg::D0EN => {
                self.dma[0].enable = (val & 0x100) != 0;
                if self.dma[0].enable
                    && (val & 0x001) != 0
                    && self.dma[0].factor() == dma_factor::IMMEDIATE
                {
                    self.dma[0].pending_trigger = true;
                    need_service = true;
                }
            }
            scu_reg::D0MD => self.dma[0].mode = val & 0x0101_0107,

            scu_reg::D1R => self.dma[1].read_addr = val & 0x07FF_FFFF,
            scu_reg::D1W => self.dma[1].write_addr = val & 0x07FF_FFFF,
            scu_reg::D1C => self.dma[1].count = val & 0x0000_0FFF,
            scu_reg::D1AD => self.dma[1].add_val = val & 0x0107,
            scu_reg::D1EN => {
                self.dma[1].enable = (val & 0x100) != 0;
                if self.dma[1].enable
                    && (val & 0x001) != 0
                    && self.dma[1].factor() == dma_factor::IMMEDIATE
                {
                    self.dma[1].pending_trigger = true;
                    need_service = true;
                }
            }
            scu_reg::D1MD => self.dma[1].mode = val & 0x0101_0107,

            scu_reg::D2R => self.dma[2].read_addr = val & 0x07FF_FFFF,
            scu_reg::D2W => self.dma[2].write_addr = val & 0x07FF_FFFF,
            scu_reg::D2C => self.dma[2].count = val & 0x0000_0FFF,
            scu_reg::D2AD => self.dma[2].add_val = val & 0x0107,
            scu_reg::D2EN => {
                self.dma[2].enable = (val & 0x100) != 0;
                if self.dma[2].enable
                    && (val & 0x001) != 0
                    && self.dma[2].factor() == dma_factor::IMMEDIATE
                {
                    self.dma[2].pending_trigger = true;
                    need_service = true;
                }
            }
            scu_reg::D2MD => self.dma[2].mode = val & 0x0101_0107,

            scu_reg::DSTP => {
                if (val & 1) != 0 {
                    for ch in &mut self.dma {
                        ch.enable = false;
                        ch.pending_trigger = false;
                    }
                    self.dsta = 0;
                }
            }

            scu_reg::PPAF => {
                if self.dsp.write_ppaf(val) {
                    self.dsp_step_pending = true;
                    need_service = true;
                }
            }
            scu_reg::PPD => self.dsp.write_ppd(val),
            scu_reg::PDA => self.dsp.write_pda(val),
            scu_reg::PDD => self.dsp.write_pdd(val),

            scu_reg::T0C => self.t0c = (val & 0x3FF) as u16,
            scu_reg::T1S => self.t1s = (val & 0x1FF) as u16,
            scu_reg::T1MD => self.t1md = (val & 0x0101) as u16,

            scu_reg::IMS => self.ims = val & 0xFFFF_BFFF,
            scu_reg::IST => self.ist &= val,
            scu_reg::AIACK => {}
            scu_reg::ASR0 => self.asr0 = val,
            scu_reg::ASR1 => self.asr1 = val,
            scu_reg::AREF => self.aref = val & 0x1F,
            scu_reg::RSEL => self.rsel = val & 1,
            _ => {}
        }
        need_service
    }

    /// Services all armed SCU DMA channels matching `factor`, or pending immediate transfers
    /// (`factor == dma_factor::IMMEDIATE`), in priority order `D0 -> D1 -> D2`.
    pub fn service_dma<B: ScuDmaBus>(&mut self, factor: u8, bus: &mut B) {
        for level in 0..3usize {
            let should_run = if factor == dma_factor::IMMEDIATE {
                self.dma[level].pending_trigger
            } else {
                self.dma[level].enable && self.dma[level].factor() == factor
            };
            if should_run {
                self.dma[level].pending_trigger = false;
                self.execute_dma_channel(level, bus);
            }
        }
    }

    fn execute_dma_channel<B: ScuDmaBus>(&mut self, level: usize, bus: &mut B) {
        let ch = self.dma[level];
        let max_count: u32 = if level == 0 { 0x0010_0000 } else { 0x1000 };
        let read_step = ch.read_stride();
        let write_step = ch.write_stride();

        if ch.is_indirect() {
            // Indirect mode: table of 12-byte big-endian entries at `ch.write_addr`:
            // `[byte_count: u32, dst_addr: u32, src_addr: u32]` (bit 31 of src_addr terminates table).
            let mut tbl_addr = ch.write_addr & 0x07FF_FFFC;
            let mut entries_done = 0u32;
            while entries_done < 65_536 {
                entries_done += 1;
                let raw_cnt = bus.dma_read_u32(tbl_addr);
                let dst_addr = bus.dma_read_u32(tbl_addr.wrapping_add(4)) & 0x07FF_FFFF;
                let raw_src = bus.dma_read_u32(tbl_addr.wrapping_add(8));
                let is_last = (raw_src & 0x8000_0000) != 0;
                let src_addr = raw_src & 0x07FF_FFFF;
                tbl_addr = tbl_addr.wrapping_add(12);

                let cnt_mask = max_count - 1;
                let bytes = if (raw_cnt & cnt_mask) == 0 {
                    max_count
                } else {
                    raw_cnt & cnt_mask
                };
                Self::copy_dma_block(bus, src_addr, dst_addr, bytes, read_step, write_step);
                if is_last {
                    break;
                }
            }
            if ch.update_write() {
                self.dma[level].write_addr = tbl_addr & 0x07FF_FFFF;
            }
        } else {
            let bytes = if ch.count == 0 { max_count } else { ch.count };
            let (end_src, end_dst) = Self::copy_dma_block(
                bus,
                ch.read_addr,
                ch.write_addr,
                bytes,
                read_step,
                write_step,
            );
            if ch.update_read() {
                self.dma[level].read_addr = end_src & 0x07FF_FFFF;
            }
            if ch.update_write() {
                self.dma[level].write_addr = end_dst & 0x07FF_FFFF;
            }
        }

        self.dma_transfers = self.dma_transfers.wrapping_add(1);
        let irq_bit = match level {
            0 => scu_irq::DMA_LEVEL0,
            1 => scu_irq::DMA_LEVEL1,
            _ => scu_irq::DMA_LEVEL2,
        };
        self.raise_irq(irq_bit);
    }

    fn copy_dma_block<B: ScuDmaBus>(
        bus: &mut B,
        mut src: u32,
        mut dst: u32,
        bytes: u32,
        read_step: u32,
        write_step: u32,
    ) -> (u32, u32) {
        let mut rem = bytes;

        if write_step == 2 {
            // 16-bit write step (+2 bytes/transfer) for both B-Bus (VDP2/SCSP) and WRAM/A-Bus!
            while rem >= 2 {
                let w = bus.dma_read_u16(src & !1);
                bus.dma_write_u16(dst & !1, w);
                src = src.wrapping_add(if read_step == 0 { 0 } else { 2 });
                dst = dst.wrapping_add(2);
                rem -= 2;
            }
        } else {
            while rem >= 4 {
                let v = bus.dma_read_u32(src & !3);
                bus.dma_write_u32(dst & !3, v);
                src = src.wrapping_add(read_step);
                dst = dst.wrapping_add(write_step);
                rem -= 4;
            }
            while rem >= 2 {
                let w = bus.dma_read_u16(src & !1);
                bus.dma_write_u16(dst & !1, w);
                src = src.wrapping_add(if read_step == 0 { 0 } else { 2 });
                dst = dst.wrapping_add(if write_step == 0 { 0 } else { 2 });
                rem -= 2;
            }
        }
        while rem > 0 {
            let b = bus.dma_read_u8(src);
            bus.dma_write_u8(dst, b);
            src = src.wrapping_add(u32::from(read_step != 0));
            dst = dst.wrapping_add(u32::from(write_step != 0));
            rem -= 1;
        }
        (src, dst)
    }
}
