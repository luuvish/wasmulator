// SPDX-License-Identifier: MIT
//! Clean-room NEC uPD77C25 16-bit fixed-point DSP low-level interpreter (LLE).
//!
//! Used as the optional Bring-Your-Own (BYO) 8 KiB firmware backend for DSP-1/1B,
//! DSP-2, DSP-3, and DSP-4. Contains ZERO embedded proprietary firmware blobs.

use crate::serde_arrays;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;
use serde::{Deserialize, Serialize};
use wasmulator_core_api::RegisterEntry;

/// Exact size of a standard SNES uPD77C25 BYO firmware blob (6144 B Program ROM + 2048 B Data ROM).
pub const UPD77C25_FIRMWARE_BYTES: usize = 8192;
/// Program ROM capacity in 24-bit instruction words.
pub const PROGRAM_ROM_WORDS: usize = 2048;
/// Data ROM capacity in 16-bit words.
pub const DATA_ROM_WORDS: usize = 1024;
/// On-chip Data RAM capacity in 16-bit words.
pub const DATA_RAM_WORDS: usize = 256;

/// Status Register (`SR`) bit masks.
pub mod sr_bits {
    /// Request for Master: 1 = host may transfer via DR.
    pub const RQM: u16 = 0x8000;
    /// User Flag 0 (writable by DSP).
    pub const USF0: u16 = 0x4000;
    /// User Flag 1 (writable by DSP).
    pub const USF1: u16 = 0x2000;
    /// Data Register Status: 0 = low byte next, 1 = high byte next (in 16-bit mode).
    pub const DRS: u16 = 0x1000;
    /// DMA mode flag.
    pub const DMA: u16 = 0x0800;
    /// Data Register Control: 0 = 16-bit host transfers, 1 = 8-bit host transfers.
    pub const DRC: u16 = 0x0400;
    /// Serial Output Control.
    pub const SOC: u16 = 0x0200;
    /// Serial Input Control.
    pub const SIC: u16 = 0x0100;
    /// Enable Interrupt.
    pub const EI: u16 = 0x0080;
    /// Bits writable by the DSP when writing `SR`.
    pub const DSP_WRITABLE_MASK: u16 = USF0 | USF1 | DMA | DRC | SOC | SIC | EI;
}

/// Errors returned when validating a user-supplied BYO uPD77C25 firmware image.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum FirmwareError {
    /// Firmware blob byte length does not equal [`UPD77C25_FIRMWARE_BYTES`] (8192 bytes).
    InvalidSize { expected: usize, actual: usize },
    /// Program ROM word count does not equal [`PROGRAM_ROM_WORDS`] (2048).
    InvalidProgramRomLength(usize),
    /// Data ROM word count does not equal [`DATA_ROM_WORDS`] (1024).
    InvalidDataRomLength(usize),
}

impl fmt::Display for FirmwareError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSize { expected, actual } => {
                write!(
                    f,
                    "invalid uPD77C25 firmware size: expected {expected} bytes, got {actual}"
                )
            }
            Self::InvalidProgramRomLength(n) => {
                write!(
                    f,
                    "invalid uPD77C25 program ROM word count: expected {PROGRAM_ROM_WORDS}, got {n}"
                )
            }
            Self::InvalidDataRomLength(n) => {
                write!(
                    f,
                    "invalid uPD77C25 data ROM word count: expected {DATA_ROM_WORDS}, got {n}"
                )
            }
        }
    }
}

/// Per-accumulator status flags on the NEC uPD77C25.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpdFlags {
    /// Carry / borrow flag.
    pub c: bool,
    /// Zero flag.
    pub z: bool,
    /// Immediate two's-complement overflow.
    pub ov0: bool,
    /// Sticky extended overflow.
    pub ov1: bool,
    /// Sign bit (bit 15 of last ALU result).
    pub s0: bool,
    /// Saturated / effective sign bit (used by `SGN` source).
    pub s1: bool,
}

impl UpdFlags {
    /// Packs the 6 flags into a byte for debug inspection.
    #[inline]
    pub const fn to_u8(self) -> u8 {
        (self.c as u8)
            | ((self.z as u8) << 1)
            | ((self.ov0 as u8) << 2)
            | ((self.ov1 as u8) << 3)
            | ((self.s0 as u8) << 4)
            | ((self.s1 as u8) << 5)
    }
}

/// Clean-room NEC uPD77C25 16-bit DSP interpreter.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Upd77c25 {
    /// 2048 × 24-bit Program ROM (user-supplied BYO or synthetic test program).
    program_rom: Vec<u32>,
    /// 1024 × 16-bit Data ROM (user-supplied BYO or synthetic test data).
    data_rom: Vec<u16>,
    /// 256 × 16-bit on-chip Data RAM.
    #[serde(with = "serde_arrays")]
    data_ram: [u16; DATA_RAM_WORDS],
    /// 11-bit Program Counter (`0..2048`).
    pc: u16,
    /// 4-level hardware return stack.
    stack: [u16; 4],
    /// 2-bit stack pointer.
    sp: u8,
    /// 10-bit Data ROM Pointer (`0..1024`).
    rp: u16,
    /// 8-bit Data RAM Pointer (`0..256`).
    dp: u8,
    /// Accumulator A.
    a: u16,
    /// Accumulator B.
    b: u16,
    /// Accumulator A flags.
    flags_a: UpdFlags,
    /// Accumulator B flags.
    flags_b: UpdFlags,
    /// Signed 16-bit multiplier operand K.
    k: u16,
    /// Signed 16-bit multiplier operand L.
    l: u16,
    /// Upper 16 bits of 32-bit signed product `K * L`.
    m: u16,
    /// Lower 16 bits of 32-bit signed product `K * L`.
    n: u16,
    /// Temporary Register TR.
    tr: u16,
    /// Temporary Register TRB.
    trb: u16,
    /// 16-bit Host Data Register.
    dr: u16,
    /// 16-bit Status Register.
    sr: u16,
    /// Serial Input shift latch.
    si: u16,
    /// Serial Output shift latch.
    so: u16,
    /// Total DSP cycles executed (1 cycle = 1 instruction at 8 MHz).
    cycles: u64,
}

impl Default for Upd77c25 {
    fn default() -> Self {
        Self::new()
    }
}

impl Upd77c25 {
    /// Creates an empty uPD77C25 instance with zeroed ROMs and reset registers.
    pub fn new() -> Self {
        let mut cpu = Self {
            program_rom: vec![0u32; PROGRAM_ROM_WORDS],
            data_rom: vec![0u16; DATA_ROM_WORDS],
            data_ram: [0u16; DATA_RAM_WORDS],
            pc: 0,
            stack: [0; 4],
            sp: 0,
            rp: 0x03FF,
            dp: 0,
            a: 0,
            b: 0,
            flags_a: UpdFlags::default(),
            flags_b: UpdFlags::default(),
            k: 0,
            l: 0,
            m: 0,
            n: 0,
            tr: 0,
            trb: 0,
            dr: 0,
            sr: 0,
            si: 0,
            so: 0,
            cycles: 0,
        };
        cpu.reset();
        cpu
    }

    /// Constructs a uPD77C25 from a standard 8192-byte little-endian BYO firmware blob
    /// (6144 bytes of 24-bit Program ROM followed by 2048 bytes of 16-bit Data ROM).
    pub fn from_firmware_bytes(bytes: &[u8]) -> Result<Self, FirmwareError> {
        if bytes.len() != UPD77C25_FIRMWARE_BYTES {
            return Err(FirmwareError::InvalidSize {
                expected: UPD77C25_FIRMWARE_BYTES,
                actual: bytes.len(),
            });
        }
        let mut program_rom = Vec::with_capacity(PROGRAM_ROM_WORDS);
        for i in 0..PROGRAM_ROM_WORDS {
            let base = i * 3;
            let word = (bytes[base] as u32)
                | ((bytes[base + 1] as u32) << 8)
                | ((bytes[base + 2] as u32) << 16);
            program_rom.push(word & 0x00FF_FFFF);
        }
        let mut data_rom = Vec::with_capacity(DATA_ROM_WORDS);
        let data_offset = PROGRAM_ROM_WORDS * 3;
        for i in 0..DATA_ROM_WORDS {
            let base = data_offset + i * 2;
            let word = u16::from_le_bytes([bytes[base], bytes[base + 1]]);
            data_rom.push(word);
        }
        Self::from_roms(program_rom, data_rom)
    }

    /// Constructs a uPD77C25 from an 8192-byte big-endian BYO firmware blob.
    pub fn from_firmware_bytes_be(bytes: &[u8]) -> Result<Self, FirmwareError> {
        if bytes.len() != UPD77C25_FIRMWARE_BYTES {
            return Err(FirmwareError::InvalidSize {
                expected: UPD77C25_FIRMWARE_BYTES,
                actual: bytes.len(),
            });
        }
        let mut program_rom = Vec::with_capacity(PROGRAM_ROM_WORDS);
        for i in 0..PROGRAM_ROM_WORDS {
            let base = i * 3;
            let word = ((bytes[base] as u32) << 16)
                | ((bytes[base + 1] as u32) << 8)
                | (bytes[base + 2] as u32);
            program_rom.push(word & 0x00FF_FFFF);
        }
        let mut data_rom = Vec::with_capacity(DATA_ROM_WORDS);
        let data_offset = PROGRAM_ROM_WORDS * 3;
        for i in 0..DATA_ROM_WORDS {
            let base = data_offset + i * 2;
            let word = u16::from_be_bytes([bytes[base], bytes[base + 1]]);
            data_rom.push(word);
        }
        Self::from_roms(program_rom, data_rom)
    }

    /// Constructs a uPD77C25 directly from pre-unpacked Program and Data ROM vectors.
    pub fn from_roms(program_rom: Vec<u32>, data_rom: Vec<u16>) -> Result<Self, FirmwareError> {
        if program_rom.len() != PROGRAM_ROM_WORDS {
            return Err(FirmwareError::InvalidProgramRomLength(program_rom.len()));
        }
        if data_rom.len() != DATA_ROM_WORDS {
            return Err(FirmwareError::InvalidDataRomLength(data_rom.len()));
        }
        let mut cpu = Self::new();
        cpu.program_rom = program_rom;
        cpu.data_rom = data_rom;
        cpu.reset();
        Ok(cpu)
    }

    /// Resets CPU registers and Data RAM while keeping attached ROMs intact.
    pub fn reset(&mut self) {
        self.data_ram.fill(0);
        self.pc = 0;
        self.stack = [0; 4];
        self.sp = 0;
        self.rp = 0x03FF;
        self.dp = 0;
        self.a = 0;
        self.b = 0;
        self.flags_a = UpdFlags::default();
        self.flags_b = UpdFlags::default();
        self.k = 0;
        self.l = 0;
        self.m = 0;
        self.n = 0;
        self.tr = 0;
        self.trb = 0;
        self.dr = 0;
        self.sr = 0;
        self.si = 0;
        self.so = 0;
        self.cycles = 0;
    }

    /// Reads the upper 8 bits of `SR` as seen by the SNES host CPU.
    #[inline]
    pub fn read_sr(&self) -> u8 {
        (self.sr >> 8) as u8
    }

    /// Reads a byte from the Host Data Register (`DR`), updating `DRS` and `RQM`.
    pub fn read_dr(&mut self) -> u8 {
        if (self.sr & sr_bits::DRC) != 0 {
            // 8-bit host transfer mode.
            self.sr &= !sr_bits::RQM;
            (self.dr & 0x00FF) as u8
        } else if (self.sr & sr_bits::DRS) == 0 {
            // 16-bit mode: low byte first, then wait for high byte.
            self.sr |= sr_bits::DRS;
            (self.dr & 0x00FF) as u8
        } else {
            // 16-bit mode: high byte completes transfer and clears RQM.
            self.sr &= !(sr_bits::DRS | sr_bits::RQM);
            (self.dr >> 8) as u8
        }
    }

    /// Writes a byte to the Host Data Register (`DR`), updating `DRS` and `RQM`.
    pub fn write_dr(&mut self, value: u8) {
        if (self.sr & sr_bits::DRC) != 0 {
            // 8-bit host transfer mode.
            self.dr = (self.dr & 0xFF00) | (value as u16);
            self.sr &= !sr_bits::RQM;
        } else if (self.sr & sr_bits::DRS) == 0 {
            // 16-bit mode: low byte first.
            self.dr = (self.dr & 0xFF00) | (value as u16);
            self.sr |= sr_bits::DRS;
        } else {
            // 16-bit mode: high byte completes transfer and clears RQM.
            self.dr = (self.dr & 0x00FF) | ((value as u16) << 8);
            self.sr &= !(sr_bits::DRS | sr_bits::RQM);
        }
    }

    /// Executes a single 24-bit uPD77C25 instruction (1 DSP cycle).
    pub fn step_one(&mut self) {
        let opcode = self.program_rom[(self.pc as usize) & (PROGRAM_ROM_WORDS - 1)];
        self.pc = self.pc.wrapping_add(1) & 0x07FF;

        match (opcode >> 22) & 0x03 {
            0 => self.exec_op_rt(opcode, false),
            1 => self.exec_op_rt(opcode, true),
            2 => self.exec_jp(opcode),
            _ => self.exec_ld(opcode),
        }

        // Hardware 16x16 -> 32 signed multiplier updates M:N pipeline each cycle.
        let product = (self.k as i16 as i32) * (self.l as i16 as i32);
        self.m = (product >> 16) as u16;
        self.n = product as u16;
        self.cycles = self.cycles.wrapping_add(1);
    }

    /// Executes `cycles` DSP instructions.
    #[inline]
    pub fn step(&mut self, cycles: u32) {
        for _ in 0..cycles {
            self.step_one();
        }
    }

    /// Executes up to `max_cycles` until `SR.RQM` becomes set (useful for host sync).
    pub fn run_until_rqm(&mut self, max_cycles: u32) -> u32 {
        let mut ran = 0;
        while ran < max_cycles && (self.sr & sr_bits::RQM) == 0 {
            self.step_one();
            ran += 1;
        }
        ran
    }

    #[inline]
    fn read_src(&mut self, src: u8) -> u16 {
        match src & 0x0F {
            0x0 => self.trb,
            0x1 => self.a,
            0x2 => self.b,
            0x3 => self.tr,
            0x4 => self.dp as u16,
            0x5 => self.rp,
            0x6 => self.data_rom[(self.rp as usize) & (DATA_ROM_WORDS - 1)],
            0x7 => 0x8000u16.wrapping_sub(self.flags_a.s1 as u16),
            0x8 => {
                self.sr |= sr_bits::RQM;
                self.dr
            }
            0x9 => self.dr,
            0xA => self.sr,
            0xB | 0xC => self.si,
            0xD => self.k,
            0xE => self.l,
            _ => self.data_ram[self.dp as usize],
        }
    }

    #[inline]
    fn write_dst(&mut self, dst: u8, val: u16) {
        match dst & 0x0F {
            0x0 => {}
            0x1 => self.a = val,
            0x2 => self.b = val,
            0x3 => self.tr = val,
            0x4 => self.dp = val as u8,
            0x5 => self.rp = val & 0x03FF,
            0x6 => {
                self.dr = val;
                self.sr |= sr_bits::RQM;
            }
            0x7 => {
                self.sr =
                    (self.sr & !sr_bits::DSP_WRITABLE_MASK) | (val & sr_bits::DSP_WRITABLE_MASK);
            }
            0x8 | 0x9 => self.so = val,
            0xA => self.k = val,
            0xB => {
                self.k = val;
                self.l = self.data_rom[(self.rp as usize) & (DATA_ROM_WORDS - 1)];
            }
            0xC => {
                self.l = val;
                self.k = self.data_ram[(self.dp | 0x40) as usize];
            }
            0xD => self.l = val,
            0xE => self.trb = val,
            _ => self.data_ram[self.dp as usize] = val,
        }
    }

    fn exec_op_rt(&mut self, opcode: u32, is_ret: bool) {
        let psel = ((opcode >> 20) & 0x03) as u8;
        let alu = ((opcode >> 16) & 0x0F) as u8;
        let asl = ((opcode >> 15) & 0x01) != 0;
        let dpl = ((opcode >> 13) & 0x03) as u8;
        let dphm = ((opcode >> 9) & 0x0F) as u8;
        let rpdcr = ((opcode >> 8) & 0x01) != 0;
        let src = ((opcode >> 4) & 0x0F) as u8;
        let dst = (opcode & 0x0F) as u8;

        let idb = self.read_src(src);

        if alu != 0 {
            let p = match psel {
                0 => self.data_ram[self.dp as usize],
                1 => idb,
                2 => self.m,
                _ => self.n,
            };

            let (acc_val, other_c) = if asl {
                (self.b, self.flags_a.c as u16)
            } else {
                (self.a, self.flags_b.c as u16)
            };

            let mut flags = if asl { self.flags_b } else { self.flags_a };
            let res: u16;
            let mut is_arith = false;
            let mut ov0 = false;

            match alu {
                0x1 => {
                    res = acc_val | p;
                    flags.c = false;
                }
                0x2 => {
                    res = acc_val & p;
                    flags.c = false;
                }
                0x3 => {
                    res = acc_val ^ p;
                    flags.c = false;
                }
                0x4 => {
                    // SUB
                    is_arith = true;
                    res = acc_val.wrapping_sub(p);
                    flags.c = acc_val < p;
                    ov0 = (((acc_val ^ p) & (acc_val ^ res)) & 0x8000) != 0;
                }
                0x5 => {
                    // ADD
                    is_arith = true;
                    let sum = (acc_val as u32) + (p as u32);
                    res = sum as u16;
                    flags.c = sum > 0xFFFF;
                    ov0 = ((!(acc_val ^ p) & (acc_val ^ res)) & 0x8000) != 0;
                }
                0x6 => {
                    // SBB (borrow from other accumulator's carry)
                    is_arith = true;
                    let sub = (p as u32) + (other_c as u32);
                    res = (acc_val as u32).wrapping_sub(sub) as u16;
                    flags.c = (acc_val as u32) < sub;
                    ov0 = (((acc_val ^ p) & (acc_val ^ res)) & 0x8000) != 0;
                }
                0x7 => {
                    // ADC (carry from other accumulator's carry)
                    is_arith = true;
                    let sum = (acc_val as u32) + (p as u32) + (other_c as u32);
                    res = sum as u16;
                    flags.c = sum > 0xFFFF;
                    ov0 = ((!(acc_val ^ p) & (acc_val ^ res)) & 0x8000) != 0;
                }
                0x8 => {
                    // DEC
                    is_arith = true;
                    res = acc_val.wrapping_sub(1);
                    flags.c = acc_val == 0;
                    ov0 = acc_val == 0x8000;
                }
                0x9 => {
                    // INC
                    is_arith = true;
                    res = acc_val.wrapping_add(1);
                    flags.c = acc_val == 0xFFFF;
                    ov0 = acc_val == 0x7FFF;
                }
                0xA => {
                    // CMP (1's complement)
                    res = !acc_val;
                    flags.c = false;
                }
                0xB => {
                    // SHR1 (arithmetic shift right by 1)
                    flags.c = (acc_val & 0x0001) != 0;
                    res = ((acc_val as i16) >> 1) as u16;
                }
                0xC => {
                    // SHL1 (shift left by 1, shifting in other_c)
                    flags.c = (acc_val & 0x8000) != 0;
                    res = (acc_val << 1) | other_c;
                }
                0xD => {
                    // SHL2 (shift left by 2, filling LSBs with 1)
                    res = (acc_val << 2) | 0x0003;
                    flags.c = false;
                }
                0xE => {
                    // SHL4 (shift left by 4, filling LSBs with 1)
                    res = (acc_val << 4) | 0x000F;
                    flags.c = false;
                }
                _ => {
                    // 0xF: XCHG (byte swap)
                    res = acc_val.rotate_left(8);
                    flags.c = false;
                }
            }

            flags.z = res == 0;
            flags.s0 = (res & 0x8000) != 0;
            if is_arith {
                flags.ov0 = ov0;
                if ov0 {
                    if !flags.ov1 {
                        flags.ov1 = true;
                        flags.s1 = flags.s0;
                    } else if flags.s0 != flags.s1 {
                        flags.ov1 = false;
                        flags.s1 = flags.s0;
                    }
                } else if !flags.ov1 {
                    flags.s1 = flags.s0;
                }
            } else {
                flags.ov0 = false;
                flags.ov1 = false;
                flags.s1 = flags.s0;
            }

            if asl {
                self.b = res;
                self.flags_b = flags;
            } else {
                self.a = res;
                self.flags_a = flags;
            }
        }

        // Write destination after ALU (hardware priority: DST overrides accumulator if targeted).
        self.write_dst(dst, idb);

        // Update DP unless DP was directly targeted by DST.
        if dst != 0x4 {
            let low = match dpl {
                1 => self.dp.wrapping_add(1) & 0x0F,
                2 => self.dp.wrapping_sub(1) & 0x0F,
                3 => 0,
                _ => self.dp & 0x0F,
            };
            let high = (self.dp & 0xF0) ^ (dphm << 4);
            self.dp = high | low;
        }

        // Decrement RP unless RP was directly targeted by DST.
        if dst != 0x5 && rpdcr {
            self.rp = self.rp.wrapping_sub(1) & 0x03FF;
        }

        if is_ret {
            self.sp = self.sp.wrapping_sub(1) & 0x03;
            self.pc = self.stack[self.sp as usize] & 0x07FF;
        }
    }

    fn exec_jp(&mut self, opcode: u32) {
        let brch = ((opcode >> 13) & 0x01FF) as u16;
        let na = ((opcode >> 2) & 0x07FF) as u16;

        let taken = match brch {
            0x000 => {
                // JMPSO
                self.pc = na;
                return;
            }
            0x080 => !self.flags_a.c,
            0x082 => self.flags_a.c,
            0x084 => !self.flags_b.c,
            0x086 => self.flags_b.c,
            0x088 => !self.flags_a.z,
            0x08A => self.flags_a.z,
            0x08C => !self.flags_b.z,
            0x08E => self.flags_b.z,
            0x090 => !self.flags_a.ov0,
            0x092 => self.flags_a.ov0,
            0x094 => !self.flags_b.ov0,
            0x096 => self.flags_b.ov0,
            0x098 => !self.flags_a.ov1,
            0x09A => self.flags_a.ov1,
            0x09C => !self.flags_b.ov1,
            0x09E => self.flags_b.ov1,
            0x0A0 => !self.flags_a.s0,
            0x0A2 => self.flags_a.s0,
            0x0A4 => !self.flags_b.s0,
            0x0A6 => self.flags_b.s0,
            0x0A8 => !self.flags_a.s1,
            0x0AA => self.flags_a.s1,
            0x0AC => !self.flags_b.s1,
            0x0AE => self.flags_b.s1,
            0x0B0 => (self.dp & 0x0F) == 0x00,
            0x0B1 => (self.dp & 0x0F) != 0x00,
            0x0B2 => (self.dp & 0x0F) == 0x0F,
            0x0B3 => (self.dp & 0x0F) != 0x0F,
            0x0BC => (self.sr & sr_bits::RQM) == 0,
            0x0BE => (self.sr & sr_bits::RQM) != 0,
            0x100 => true,
            0x140 => {
                self.stack[self.sp as usize] = self.pc;
                self.sp = (self.sp + 1) & 0x03;
                true
            }
            _ => false,
        };

        if taken {
            self.pc = na;
        }
    }

    #[inline]
    fn exec_ld(&mut self, opcode: u32) {
        let imm = ((opcode >> 6) & 0xFFFF) as u16;
        let dst = (opcode & 0x0F) as u8;
        self.write_dst(dst, imm);
    }

    /// Returns the Program Counter.
    #[inline]
    pub const fn pc(&self) -> u16 {
        self.pc
    }

    /// Returns Accumulator A.
    #[inline]
    pub const fn a(&self) -> u16 {
        self.a
    }

    /// Returns Accumulator B.
    #[inline]
    pub const fn b(&self) -> u16 {
        self.b
    }

    /// Returns Multiplier result high word M.
    #[inline]
    pub const fn m(&self) -> u16 {
        self.m
    }

    /// Returns Multiplier result low word N.
    #[inline]
    pub const fn n(&self) -> u16 {
        self.n
    }

    /// Returns Data RAM Pointer DP.
    #[inline]
    pub const fn dp(&self) -> u8 {
        self.dp
    }

    /// Returns Data ROM Pointer RP.
    #[inline]
    pub const fn rp(&self) -> u16 {
        self.rp
    }

    /// Returns full 16-bit Status Register SR.
    #[inline]
    pub const fn sr(&self) -> u16 {
        self.sr
    }

    /// Returns full 16-bit Data Register DR.
    #[inline]
    pub const fn dr(&self) -> u16 {
        self.dr
    }

    /// Returns total cycles executed.
    #[inline]
    pub const fn cycles(&self) -> u64 {
        self.cycles
    }

    /// Reads an entry from on-chip Data RAM.
    #[inline]
    pub const fn data_ram(&self) -> &[u16; DATA_RAM_WORDS] {
        &self.data_ram
    }

    /// Produces a structured register snapshot for debug inspection.
    pub fn debug_registers(&self) -> Vec<RegisterEntry> {
        alloc::vec![
            RegisterEntry::new("PC", self.pc as u32, 11),
            RegisterEntry::new("SP", self.sp as u32, 2),
            RegisterEntry::new("RP", self.rp as u32, 10),
            RegisterEntry::new("DP", self.dp as u32, 8),
            RegisterEntry::new("A", self.a as u32, 16),
            RegisterEntry::new("B", self.b as u32, 16),
            RegisterEntry::new("FA", self.flags_a.to_u8() as u32, 6),
            RegisterEntry::new("FB", self.flags_b.to_u8() as u32, 6),
            RegisterEntry::new("K", self.k as u32, 16),
            RegisterEntry::new("L", self.l as u32, 16),
            RegisterEntry::new("M", self.m as u32, 16),
            RegisterEntry::new("N", self.n as u32, 16),
            RegisterEntry::new("TR", self.tr as u32, 16),
            RegisterEntry::new("TRB", self.trb as u32, 16),
            RegisterEntry::new("DR", self.dr as u32, 16),
            RegisterEntry::new("SR", self.sr as u32, 16),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Helper to assemble a `LD dst, imm` instruction.
    const fn asm_ld(dst: u8, imm: u16) -> u32 {
        (0b11u32 << 22) | ((imm as u32) << 6) | ((dst as u32) & 0x0F)
    }

    /// Helper to assemble an `OP` or `RT` instruction.
    #[allow(clippy::too_many_arguments)]
    const fn asm_op(
        is_ret: bool,
        psel: u8,
        alu: u8,
        asl: bool,
        dpl: u8,
        dphm: u8,
        rpdcr: bool,
        src: u8,
        dst: u8,
    ) -> u32 {
        ((is_ret as u32) << 22)
            | (((psel as u32) & 3) << 20)
            | (((alu as u32) & 0xF) << 16)
            | ((asl as u32) << 15)
            | (((dpl as u32) & 3) << 13)
            | (((dphm as u32) & 0xF) << 9)
            | ((rpdcr as u32) << 8)
            | (((src as u32) & 0xF) << 4)
            | ((dst as u32) & 0xF)
    }

    /// Helper to assemble a `JP`/`CALL` instruction.
    const fn asm_jp(brch: u16, target: u16) -> u32 {
        (0b10u32 << 22) | (((brch as u32) & 0x1FF) << 13) | (((target as u32) & 0x7FF) << 2)
    }

    #[test]
    fn test_firmware_size_validation() {
        assert_eq!(
            Upd77c25::from_firmware_bytes(&[0u8; 100]).unwrap_err(),
            FirmwareError::InvalidSize {
                expected: 8192,
                actual: 100
            }
        );
        let blob = vec![0u8; UPD77C25_FIRMWARE_BYTES];
        assert!(Upd77c25::from_firmware_bytes(&blob).is_ok());
        assert!(Upd77c25::from_firmware_bytes_be(&blob).is_ok());
    }

    #[test]
    fn test_synthetic_program_alu_mul_call_and_host_io() {
        let mut prog = vec![0u32; PROGRAM_ROM_WORDS];
        let mut data = vec![0u16; DATA_ROM_WORDS];
        data[0] = 300; // Constant loaded via RP=0

        // Synthetic program:
        // 0: LD SR, 0x0000 (16-bit host mode)
        // 1: LD DP, 0x0000
        // 2: LD RP, 0x0000
        // 3: LD DR, 0x1234 (sets RQM=1 for host to read, wait until host clears RQM)
        // 4: JQM 4 (wait while RQM == 1 for host to read 0x1234)
        // 5: OP src=DR (sets RQM=1, host writes operand X into DR)
        // 6: JQM 6 (wait for host to write X into DR)
        // 7: OP src=DRNF, dst=K (load K = X without setting RQM)
        // 8: OP src=ROM, dst=L (load L = data_rom[0] = 300)
        // 9: CALL 20 (subroutine adds M+N into A and stores to RAM[0])
        // 10: OP src=A, dst=DR (send result A to host, sets RQM=1)
        // 11: JMP 11 (halt loop)
        //
        // Subroutine at 20:
        // 20: LD A, 0x0000
        // 21: OP ADD A, N (psel=3 -> N, alu=5 -> ADD)
        // 22: OP ADD A, M (psel=2 -> M, alu=5 -> ADD)
        // 23: RT src=A, dst=RAM (store A to RAM[0] and return!)
        prog[0] = asm_ld(0x7, 0x0000);
        prog[1] = asm_ld(0x4, 0x0000);
        prog[2] = asm_ld(0x5, 0x0000);
        prog[3] = asm_ld(0x6, 0x1234);
        prog[4] = asm_jp(0x0BE, 4);
        prog[5] = asm_op(false, 0, 0, false, 0, 0, false, 0x8, 0x0);
        prog[6] = asm_jp(0x0BE, 6);
        prog[7] = asm_op(false, 0, 0, false, 0, 0, false, 0x9, 0xA);
        prog[8] = asm_op(false, 0, 0, false, 0, 0, false, 0x6, 0xD);
        prog[9] = asm_jp(0x140, 20);
        prog[10] = asm_op(false, 0, 0, false, 0, 0, false, 0x1, 0x6);
        prog[11] = asm_jp(0x100, 11);

        prog[20] = asm_ld(0x1, 0x0000);
        prog[21] = asm_op(false, 3, 5, false, 0, 0, false, 0, 0);
        prog[22] = asm_op(false, 2, 5, false, 0, 0, false, 0, 0);
        prog[23] = asm_op(true, 0, 0, false, 0, 0, false, 0x1, 0xF);

        let mut dsp = Upd77c25::from_roms(prog, data).unwrap();
        dsp.run_until_rqm(16);
        assert_ne!(dsp.read_sr() & 0x80, 0);

        // Read 16-bit LE 0x1234 from DR.
        let lo = dsp.read_dr();
        let hi = dsp.read_dr();
        assert_eq!(u16::from_le_bytes([lo, hi]), 0x1234);
        assert_eq!(dsp.read_sr() & 0x80, 0);

        // Step until DSP requests input operand.
        dsp.run_until_rqm(16);
        assert_ne!(dsp.read_sr() & 0x80, 0);

        // Write K = 2000 (so K * L = 2000 * 300 = 600_000 = 0x0009_27C0 -> M=9, N=0x27C0).
        let x: u16 = 2000;
        let bytes = x.to_le_bytes();
        dsp.write_dr(bytes[0]);
        dsp.write_dr(bytes[1]);

        // Run until DSP posts result back to DR.
        dsp.run_until_rqm(32);
        assert_ne!(dsp.read_sr() & 0x80, 0);

        let out_lo = dsp.read_dr();
        let out_hi = dsp.read_dr();
        let result = u16::from_le_bytes([out_lo, out_hi]);
        assert_eq!(dsp.m(), 0x0009);
        assert_eq!(dsp.n(), 0x27C0);
        assert_eq!(result, 0x27C9);
        assert_eq!(dsp.data_ram()[0], 0x27C9);
    }

    #[test]
    fn test_loop_with_dp_increment_and_dpl_branch() {
        let mut prog = vec![0u32; PROGRAM_ROM_WORDS];
        let data = vec![0u16; DATA_ROM_WORDS];

        // Sum 1..=15 into A while storing into RAM[0..15] using DP increment and JDPLF.
        // 0: LD DP, 0x0000
        // 1: LD A, 0x0000
        // 2: LD B, 0x0001
        // 3: OP ADD A, B (psel=1 IDB=B -> A += B; also dst=RAM, dpl=DPINC)
        // 4: OP INC B
        // 5: JDPLNF 3 (loop while (DP & 0x0F) != 0x0F, runs 15 iterations: DP 0..14 -> 15)
        // 6: JMP 6
        prog[0] = asm_ld(0x4, 0x0000);
        prog[1] = asm_ld(0x1, 0x0000);
        prog[2] = asm_ld(0x2, 0x0001);
        prog[3] = asm_op(false, 1, 5, false, 1, 0, false, 0x2, 0xF);
        prog[4] = asm_op(false, 0, 9, true, 0, 0, false, 0, 0);
        prog[5] = asm_jp(0x0B3, 3);
        prog[6] = asm_jp(0x100, 6);

        let mut dsp = Upd77c25::from_roms(prog, data).unwrap();
        dsp.step(100);
        // Sum of 1..=15 = 120.
        assert_eq!(dsp.a(), 120);
        assert_eq!(dsp.dp(), 15);
        assert_eq!(dsp.data_ram()[0], 1);
        assert_eq!(dsp.data_ram()[14], 15);
    }

    #[test]
    fn test_overflow_sgn_saturation_and_8bit_drc_mode() {
        let mut prog = vec![0u32; PROGRAM_ROM_WORDS];
        let data = vec![0u16; DATA_ROM_WORDS];

        // 0: LD SR, 0x0400 (DRC=1 => 8-bit host DR mode)
        // 1: LD A, 0x6000
        // 2: LD B, 0x6000
        // 3: OP ADD A, B (psel=1 IDB=B -> A = 0xC000, ov0=1, ov1=1, s1=1 -> SGN = 0x7FFF)
        // 4: OP src=SGN(7), dst=A (saturates A to 0x7FFF!)
        // 5: OP XCHG A (alu=0xF -> A = 0xFF7F)
        // 6: OP src=A, dst=DR (sets RQM=1; host reads 1 byte = 0x7F in 8-bit DRC mode)
        // 7: JMP 7
        prog[0] = asm_ld(0x7, sr_bits::DRC);
        prog[1] = asm_ld(0x1, 0x6000);
        prog[2] = asm_ld(0x2, 0x6000);
        prog[3] = asm_op(false, 1, 5, false, 0, 0, false, 0x2, 0x0);
        prog[4] = asm_op(false, 0, 0, false, 0, 0, false, 0x7, 0x1);
        prog[5] = asm_op(false, 0, 0xF, false, 0, 0, false, 0, 0);
        prog[6] = asm_op(false, 0, 0, false, 0, 0, false, 0x1, 0x6);
        prog[7] = asm_jp(0x100, 7);

        let mut dsp = Upd77c25::from_roms(prog, data).unwrap();
        dsp.run_until_rqm(16);
        assert_eq!(dsp.a(), 0xFF7F);
        assert_ne!(dsp.read_sr() & 0x80, 0);
        assert_eq!(dsp.read_dr(), 0x7F);
        // In 8-bit DRC mode, a single read clears RQM immediately.
        assert_eq!(dsp.read_sr() & 0x80, 0);
    }

    #[test]
    fn test_upd77c25_serde_roundtrip() {
        let mut dsp = Upd77c25::new();
        dsp.data_ram[42] = 0xBEEF;
        dsp.a = 0x1234;
        dsp.b = 0x5678;
        let bytes = postcard::to_allocvec(&dsp).unwrap();
        let restored: Upd77c25 = postcard::from_bytes(&bytes).unwrap();
        assert_eq!(dsp, restored);
    }
}
