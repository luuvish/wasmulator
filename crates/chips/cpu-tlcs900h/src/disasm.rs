// SPDX-License-Identifier: MIT
//! Side-effect-free Toshiba TLCS-900/H disassembler for `DebugInspector` and Dual-CPU TUI views.

use core::fmt;

#[cfg(feature = "alloc")]
use alloc::string::{String, ToString};

use crate::regs::{
    control_reg_name, reg_code_name, short_reg16_to_code, short_reg32_to_code, short_reg8_to_code,
    Width, SHORT_REG16_NAMES, SHORT_REG32_NAMES, SHORT_REG8_NAMES,
};
use crate::{Condition, Tlcs900hBus, ADDR_MASK};

/// Maximum encoded instruction length on TLCS-900/H (`12` bytes covers all extended modes + 32-bit imm).
pub const MAX_INSTRUCTION_LEN: usize = 12;

/// Decoded single TLCS-900/H instruction produced by [`disassemble_at`] or [`disassemble_bytes`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct DisassembledInstruction {
    /// 24-bit start address of the instruction.
    pub addr: u32,
    /// Raw encoded instruction bytes (indices `len..MAX_INSTRUCTION_LEN` are `0`).
    pub bytes: [u8; MAX_INSTRUCTION_LEN],
    /// Encoded instruction length in bytes (`1..=12`).
    pub len: u8,
}

impl DisassembledInstruction {
    /// Format the disassembled instruction as an owned `String`.
    #[cfg(feature = "alloc")]
    pub fn format_text(&self) -> String {
        self.to_string()
    }
}

/// Decoded memory addressing mode for formatting.
#[derive(Copy, Clone, Debug)]
enum MemAddr {
    Reg(u8),
    RegDisp8(u8, i8),
    RegDisp16(u8, i16),
    RegIdx8(u8, u8),
    RegIdx16(u8, u8),
    PreDec(u8),
    PostInc(u8),
    Abs8(u8),
    Abs16(u16),
    Abs24(u32),
}

impl fmt::Display for MemAddr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Reg(r) => write!(f, "({})", reg_code_name(Width::Long, r)),
            Self::RegDisp8(r, d) => {
                if d < 0 {
                    write!(
                        f,
                        "({}-${:02X})",
                        reg_code_name(Width::Long, r),
                        d.unsigned_abs()
                    )
                } else {
                    write!(f, "({}+${:02X})", reg_code_name(Width::Long, r), d)
                }
            }
            Self::RegDisp16(r, d) => {
                if d < 0 {
                    write!(
                        f,
                        "({}-${:04X})",
                        reg_code_name(Width::Long, r),
                        d.unsigned_abs()
                    )
                } else {
                    write!(f, "({}+${:04X})", reg_code_name(Width::Long, r), d)
                }
            }
            Self::RegIdx8(b, i) => write!(
                f,
                "({}+{})",
                reg_code_name(Width::Long, b),
                reg_code_name(Width::Byte, i)
            ),
            Self::RegIdx16(b, i) => write!(
                f,
                "({}+{})",
                reg_code_name(Width::Long, b),
                reg_code_name(Width::Word, i)
            ),
            Self::PreDec(r) => write!(f, "(-{})", reg_code_name(Width::Long, r)),
            Self::PostInc(r) => write!(f, "({}+)", reg_code_name(Width::Long, r)),
            Self::Abs8(a) => write!(f, "(${:02X})", a),
            Self::Abs16(a) => write!(f, "(${:04X})", a),
            Self::Abs24(a) => write!(f, "(${:06X})", a),
        }
    }
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    const fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn read8(&mut self) -> u8 {
        let v = self.data.get(self.pos).copied().unwrap_or(0);
        if self.pos < MAX_INSTRUCTION_LEN {
            self.pos += 1;
        }
        v
    }

    fn read16(&mut self) -> u16 {
        let lo = u16::from(self.read8());
        let hi = u16::from(self.read8());
        lo | (hi << 8)
    }

    fn read24(&mut self) -> u32 {
        let b0 = u32::from(self.read8());
        let b1 = u32::from(self.read8());
        let b2 = u32::from(self.read8());
        b0 | (b1 << 8) | (b2 << 16)
    }

    fn read32(&mut self) -> u32 {
        let lo = u32::from(self.read16());
        let hi = u32::from(self.read16());
        lo | (hi << 16)
    }

    fn read_imm(&mut self, width: Width) -> u32 {
        match width {
            Width::Byte => u32::from(self.read8()),
            Width::Word => u32::from(self.read16()),
            Width::Long => self.read32(),
        }
    }

    fn read_ext_mem(&mut self, nibble: u8) -> MemAddr {
        match nibble {
            0 => MemAddr::Abs8(self.read8()),
            1 => MemAddr::Abs16(self.read16()),
            2 => MemAddr::Abs24(self.read24()),
            3 => {
                let m = self.read8();
                match m & 0x03 {
                    0 => MemAddr::Reg(m & 0xFC),
                    1 => MemAddr::RegDisp16(m & 0xFC, self.read16() as i16),
                    3 => {
                        let base = self.read8();
                        let idx = self.read8();
                        if (m & 0x04) == 0 {
                            MemAddr::RegIdx8(base, idx)
                        } else {
                            MemAddr::RegIdx16(base, idx)
                        }
                    }
                    _ => MemAddr::Abs8(0),
                }
            }
            4 => MemAddr::PreDec(self.read8() & 0xFC),
            _ => MemAddr::PostInc(self.read8() & 0xFC),
        }
    }
}

const ALU_NAMES: [&str; 8] = ["ADD", "ADC", "SUB", "SBC", "AND", "XOR", "OR", "CP"];
const SHIFT_NAMES: [&str; 8] = ["RLC", "RRC", "RL", "RR", "SLA", "SRA", "SLL", "SRL"];
const CF_BIT_NAMES: [&str; 5] = ["ANDCF", "ORCF", "XORCF", "LDCF", "STCF"];

const fn short_reg_name(width: Width, r: u8) -> &'static str {
    let idx = (r & 0x07) as usize;
    match width {
        Width::Byte => SHORT_REG8_NAMES[idx],
        Width::Word => SHORT_REG16_NAMES[idx],
        Width::Long => SHORT_REG32_NAMES[idx],
    }
}

fn fmt_imm(f: &mut fmt::Formatter<'_>, width: Width, val: u32) -> fmt::Result {
    match width {
        Width::Byte => write!(f, "#${:02X}", val & 0xFF),
        Width::Word => write!(f, "#${:04X}", val & 0xFFFF),
        Width::Long => write!(f, "#${:08X}", val),
    }
}

/// Decode and optionally format a TLCS-900/H instruction, returning its encoded byte length.
fn decode_and_fmt(addr: u32, data: &[u8], mut out: Option<&mut fmt::Formatter<'_>>) -> u8 {
    let mut cur = Cursor::new(data);
    let op = cur.read8();

    macro_rules! emit {
        ($($arg:tt)*) => {
            if let Some(ref mut f) = out {
                let _ = write!(f, $($arg)*);
            }
        };
    }

    match op {
        0x00 => emit!("NOP"),
        0x01 => emit!("NORMAL"),
        0x02 => emit!("PUSH SR"),
        0x03 => emit!("POP SR"),
        0x04 => emit!("MAX"),
        0x05 => emit!("HALT"),
        0x06 => {
            let imm = cur.read8() & 0x07;
            if imm == 7 {
                emit!("DI");
            } else {
                emit!("EI {}", imm);
            }
        }
        0x07 => emit!("RETI"),
        0x08 => {
            let a = cur.read8();
            let v = cur.read8();
            emit!("LD (${:02X}), #${:02X}", a, v);
        }
        0x09 => {
            let v = cur.read8();
            emit!("PUSH #${:02X}", v);
        }
        0x0A => {
            let a = cur.read8();
            let v = cur.read16();
            emit!("LDW (${:02X}), #${:04X}", a, v);
        }
        0x0B => {
            let v = cur.read16();
            emit!("PUSHW #${:04X}", v);
        }
        0x0C => emit!("INCF"),
        0x0D => emit!("DECF"),
        0x0E => emit!("RET"),
        0x0F => {
            let d = cur.read16() as i16;
            emit!("RETD #${:04X}", d as u16);
        }
        0x10 => emit!("RCF"),
        0x11 => emit!("SCF"),
        0x12 => emit!("CCF"),
        0x13 => emit!("ZCF"),
        0x14 => emit!("PUSH A"),
        0x15 => emit!("POP A"),
        0x16 => emit!("EX F, F'"),
        0x17 => {
            let imm = cur.read8() & 0x03;
            emit!("LDF {}", imm);
        }
        0x18 => emit!("PUSH F"),
        0x19 => emit!("POP F"),
        0x1A => {
            let target = cur.read16();
            emit!("JP ${:04X}", target);
        }
        0x1B => {
            let target = cur.read24();
            emit!("JP ${:06X}", target);
        }
        0x1C => {
            let target = cur.read16();
            emit!("CALL ${:04X}", target);
        }
        0x1D => {
            let target = cur.read24();
            emit!("CALL ${:06X}", target);
        }
        0x1E => {
            let disp = (cur.read16() as i16) as i32 as u32;
            let target = addr.wrapping_add(cur.pos as u32).wrapping_add(disp) & ADDR_MASK;
            emit!("CALR ${:06X}", target);
        }
        0x1F | 0x50..=0x57 | 0xC6 | 0xD6 | 0xE6 | 0xF6 => emit!("DB ${:02X}", op),
        0x20..=0x27 => {
            let imm = cur.read8();
            emit!("LD {}, #${:02X}", SHORT_REG8_NAMES[(op & 7) as usize], imm);
        }
        0x28..=0x2F => emit!("PUSH {}", SHORT_REG16_NAMES[(op & 7) as usize]),
        0x30..=0x37 => {
            let imm = cur.read16();
            emit!("LD {}, #${:04X}", SHORT_REG16_NAMES[(op & 7) as usize], imm);
        }
        0x38..=0x3F => emit!("PUSH {}", SHORT_REG32_NAMES[(op & 7) as usize]),
        0x40..=0x47 => {
            let imm = cur.read32();
            emit!("LD {}, #${:08X}", SHORT_REG32_NAMES[(op & 7) as usize], imm);
        }
        0x48..=0x4F => emit!("POP {}", SHORT_REG16_NAMES[(op & 7) as usize]),
        0x58..=0x5F => emit!("POP {}", SHORT_REG32_NAMES[(op & 7) as usize]),
        0x60..=0x6F => {
            let disp = (cur.read8() as i8) as i32 as u32;
            let target = addr.wrapping_add(cur.pos as u32).wrapping_add(disp) & ADDR_MASK;
            let cc = Condition::from_nibble(op);
            if cc == Condition::T {
                emit!("JR ${:06X}", target);
            } else {
                emit!("JR {}, ${:06X}", cc.name(), target);
            }
        }
        0x70..=0x7F => {
            let disp = (cur.read16() as i16) as i32 as u32;
            let target = addr.wrapping_add(cur.pos as u32).wrapping_add(disp) & ADDR_MASK;
            let cc = Condition::from_nibble(op);
            if cc == Condition::T {
                emit!("JRL ${:06X}", target);
            } else {
                emit!("JRL {}, ${:06X}", cc.name(), target);
            }
        }
        0x80..=0x87 => {
            let mem = MemAddr::Reg(short_reg32_to_code(op & 7));
            decode_src_mem(Width::Byte, mem, &mut cur, out);
        }
        0x88..=0x8F => {
            let disp = cur.read8() as i8;
            let mem = MemAddr::RegDisp8(short_reg32_to_code(op & 7), disp);
            decode_src_mem(Width::Byte, mem, &mut cur, out);
        }
        0x90..=0x97 => {
            let mem = MemAddr::Reg(short_reg32_to_code(op & 7));
            decode_src_mem(Width::Word, mem, &mut cur, out);
        }
        0x98..=0x9F => {
            let disp = cur.read8() as i8;
            let mem = MemAddr::RegDisp8(short_reg32_to_code(op & 7), disp);
            decode_src_mem(Width::Word, mem, &mut cur, out);
        }
        0xA0..=0xA7 => {
            let mem = MemAddr::Reg(short_reg32_to_code(op & 7));
            decode_src_mem(Width::Long, mem, &mut cur, out);
        }
        0xA8..=0xAF => {
            let disp = cur.read8() as i8;
            let mem = MemAddr::RegDisp8(short_reg32_to_code(op & 7), disp);
            decode_src_mem(Width::Long, mem, &mut cur, out);
        }
        0xB0..=0xB7 => {
            let mem = MemAddr::Reg(short_reg32_to_code(op & 7));
            decode_dst_mem(mem, &mut cur, out);
        }
        0xB8..=0xBF => {
            let disp = cur.read8() as i8;
            let mem = MemAddr::RegDisp8(short_reg32_to_code(op & 7), disp);
            decode_dst_mem(mem, &mut cur, out);
        }
        0xC0..=0xC5 => {
            let mem = cur.read_ext_mem(op & 0x0F);
            decode_src_mem(Width::Byte, mem, &mut cur, out);
        }
        0xC7 => {
            let code = cur.read8();
            decode_reg_prefix(addr, Width::Byte, code, &mut cur, out);
        }
        0xC8..=0xCF => {
            let code = short_reg8_to_code(op & 7);
            decode_reg_prefix(addr, Width::Byte, code, &mut cur, out);
        }
        0xD0..=0xD5 => {
            let mem = cur.read_ext_mem(op & 0x0F);
            decode_src_mem(Width::Word, mem, &mut cur, out);
        }
        0xD7 => {
            let code = cur.read8();
            decode_reg_prefix(addr, Width::Word, code, &mut cur, out);
        }
        0xD8..=0xDF => {
            let code = short_reg16_to_code(op & 7);
            decode_reg_prefix(addr, Width::Word, code, &mut cur, out);
        }
        0xE0..=0xE5 => {
            let mem = cur.read_ext_mem(op & 0x0F);
            decode_src_mem(Width::Long, mem, &mut cur, out);
        }
        0xE7 => {
            let code = cur.read8();
            decode_reg_prefix(addr, Width::Long, code, &mut cur, out);
        }
        0xE8..=0xEF => {
            let code = short_reg32_to_code(op & 7);
            decode_reg_prefix(addr, Width::Long, code, &mut cur, out);
        }
        0xF0..=0xF5 => {
            let mem = cur.read_ext_mem(op & 0x0F);
            decode_dst_mem(mem, &mut cur, out);
        }
        0xF7 => {
            let _ = cur.read8();
            let a = cur.read8();
            let _ = cur.read8();
            let v = cur.read8();
            let _ = cur.read8();
            emit!("LDX (${:02X}), #${:02X}", a, v);
        }
        0xF8..=0xFF => emit!("SWI {}", op & 7),
    }

    cur.pos as u8
}

fn decode_reg_prefix(
    addr: u32,
    width: Width,
    reg: u8,
    cur: &mut Cursor<'_>,
    mut out: Option<&mut fmt::Formatter<'_>>,
) {
    let op2 = cur.read8();
    let rname = reg_code_name(width, reg);

    macro_rules! emit {
        ($($arg:tt)*) => {
            if let Some(ref mut f) = out {
                let _ = write!(f, $($arg)*);
            }
        };
    }

    match op2 {
        0x03 => {
            let imm = cur.read_imm(width);
            if let Some(f) = out {
                let _ = write!(f, "LD {}, ", rname);
                let _ = fmt_imm(f, width, imm);
            }
        }
        0x04 => emit!("PUSH {}", rname),
        0x05 => emit!("POP {}", rname),
        0x06 => emit!("CPL {}", rname),
        0x07 => emit!("NEG {}", rname),
        0x08..=0x0B => {
            let mnem = match op2 {
                0x08 => "MUL",
                0x09 => "MULS",
                0x0A => "DIV",
                _ => "DIVS",
            };
            match width {
                Width::Word => {
                    let imm = cur.read8();
                    emit!("{} {}, #${:02X}", mnem, rname, imm);
                }
                Width::Long => {
                    let imm = cur.read16();
                    emit!("{} {}, #${:04X}", mnem, rname, imm);
                }
                Width::Byte => emit!("{} {}, ?", mnem, rname),
            }
        }
        0x0C => {
            let d = cur.read16() as i16;
            emit!("LINK {}, #${:04X}", rname, d as u16);
        }
        0x0D => emit!("UNLK {}", rname),
        0x0E => emit!("BS1F A, {}", rname),
        0x0F => emit!("BS1B A, {}", rname),
        0x10 => emit!("DAA {}", rname),
        0x12 => emit!("EXTZ {}", rname),
        0x13 => emit!("EXTS {}", rname),
        0x14 => emit!("PAA {}", rname),
        0x16 => emit!("MIRR {}", rname),
        0x19 => emit!("MULA {}", rname),
        0x1C => {
            let disp = (cur.read8() as i8) as i32 as u32;
            let target = addr.wrapping_add(cur.pos as u32).wrapping_add(disp) & ADDR_MASK;
            emit!("DJNZ {}, ${:06X}", rname, target);
        }
        0x20..=0x24 => {
            let bit = cur.read8() & 0x0F;
            emit!(
                "{} #{}, {}",
                CF_BIT_NAMES[(op2 - 0x20) as usize],
                bit,
                rname
            );
        }
        0x28..=0x2C => {
            emit!("{} A, {}", CF_BIT_NAMES[(op2 - 0x28) as usize], rname);
        }
        0x2E => {
            let cr = cur.read8();
            emit!("LDC {}, {}", control_reg_name(cr), rname);
        }
        0x2F => {
            let cr = cur.read8();
            emit!("LDC {}, {}", rname, control_reg_name(cr));
        }
        0x30..=0x34 => {
            let mnem = match op2 {
                0x30 => "RES",
                0x31 => "SET",
                0x32 => "CHG",
                0x33 => "BIT",
                _ => "TSET",
            };
            let bit = cur.read8() & 0x0F;
            emit!("{} #{}, {}", mnem, bit, rname);
        }
        0x38..=0x3A => {
            let imm = cur.read16();
            let step = 1u16 << (op2 - 0x38);
            emit!("MINC{} #${:04X}, {}", step, imm, rname);
        }
        0x3C..=0x3E => {
            let imm = cur.read16();
            let step = 1u16 << (op2 - 0x3C);
            emit!("MDEC{} #${:04X}, {}", step, imm, rname);
        }
        0x40..=0x5F => {
            let mnem = match (op2 >> 3) & 3 {
                0 => "MUL",
                1 => "MULS",
                2 => "DIV",
                _ => "DIVS",
            };
            let dst_name = match width {
                Width::Byte => SHORT_REG16_NAMES[(op2 & 7) as usize],
                _ => SHORT_REG32_NAMES[(op2 & 7) as usize],
            };
            emit!("{} {}, {}", mnem, dst_name, rname);
        }
        0x60..=0x67 => {
            let n = if (op2 & 7) == 0 { 8 } else { op2 & 7 };
            emit!("INC #{}, {}", n, rname);
        }
        0x68..=0x6F => {
            let n = if (op2 & 7) == 0 { 8 } else { op2 & 7 };
            emit!("DEC #{}, {}", n, rname);
        }
        0x70..=0x7F => emit!("SCC {}, {}", Condition::from_nibble(op2).name(), rname),
        0x80..=0x87 => emit!("ADD {}, {}", short_reg_name(width, op2), rname),
        0x88..=0x8F => emit!("LD {}, {}", short_reg_name(width, op2), rname),
        0x90..=0x97 => emit!("ADC {}, {}", short_reg_name(width, op2), rname),
        0x98..=0x9F => emit!("LD {}, {}", rname, short_reg_name(width, op2)),
        0xA0..=0xA7 => emit!("SUB {}, {}", short_reg_name(width, op2), rname),
        0xA8..=0xAF => emit!("LD {}, #{}", rname, op2 & 7),
        0xB0..=0xB7 => emit!("SBC {}, {}", short_reg_name(width, op2), rname),
        0xB8..=0xBF => emit!("EX {}, {}", short_reg_name(width, op2), rname),
        0xC0..=0xC7 => emit!("AND {}, {}", short_reg_name(width, op2), rname),
        0xC8..=0xCF => {
            let imm = cur.read_imm(width);
            if let Some(f) = out {
                let _ = write!(f, "{} {}, ", ALU_NAMES[(op2 & 7) as usize], rname);
                let _ = fmt_imm(f, width, imm);
            }
        }
        0xD0..=0xD7 => emit!("XOR {}, {}", short_reg_name(width, op2), rname),
        0xD8..=0xDF => emit!("CP {}, #{}", rname, op2 & 7),
        0xE0..=0xE7 => emit!("OR {}, {}", short_reg_name(width, op2), rname),
        0xE8..=0xEF => {
            let cnt = cur.read8() & 0x0F;
            let n = if cnt == 0 { 16 } else { cnt };
            emit!("{} #{}, {}", SHIFT_NAMES[(op2 & 7) as usize], n, rname);
        }
        0xF0..=0xF7 => emit!("CP {}, {}", short_reg_name(width, op2), rname),
        0xF8..=0xFF => emit!("{} A, {}", SHIFT_NAMES[(op2 & 7) as usize], rname),
        _ => emit!("DB ${:02X}", op2),
    }
}

fn decode_src_mem(
    width: Width,
    mem: MemAddr,
    cur: &mut Cursor<'_>,
    mut out: Option<&mut fmt::Formatter<'_>>,
) {
    let op2 = cur.read8();
    let wsuf = match width {
        Width::Byte => "",
        Width::Word => "W",
        Width::Long => "L",
    };

    macro_rules! emit {
        ($($arg:tt)*) => {
            if let Some(ref mut f) = out {
                let _ = write!(f, $($arg)*);
            }
        };
    }

    match op2 {
        0x04 => emit!("PUSH{} {}", wsuf, mem),
        0x06 => emit!("RLD A, {}", mem),
        0x07 => emit!("RRD A, {}", mem),
        0x10 => emit!("LDI{}", wsuf),
        0x11 => emit!("LDIR{}", wsuf),
        0x12 => emit!("LDD{}", wsuf),
        0x13 => emit!("LDDR{}", wsuf),
        0x14 => emit!("CPI{}", wsuf),
        0x15 => emit!("CPIR{}", wsuf),
        0x16 => emit!("CPD{}", wsuf),
        0x17 => emit!("CPDR{}", wsuf),
        0x19 => {
            let dst = cur.read16();
            emit!("LD{} (${:04X}), {}", wsuf, dst, mem);
        }
        0x20..=0x27 => emit!("LD {}, {}", short_reg_name(width, op2), mem),
        0x30..=0x37 => emit!("EX {}, {}", mem, short_reg_name(width, op2)),
        0x38..=0x3F => {
            let imm = cur.read_imm(width);
            if let Some(f) = out {
                let _ = write!(f, "{}{} {}, ", ALU_NAMES[(op2 & 7) as usize], wsuf, mem);
                let _ = fmt_imm(f, width, imm);
            }
        }
        0x40..=0x5F => {
            let mnem = match (op2 >> 3) & 3 {
                0 => "MUL",
                1 => "MULS",
                2 => "DIV",
                _ => "DIVS",
            };
            let dst_name = match width {
                Width::Byte => SHORT_REG16_NAMES[(op2 & 7) as usize],
                _ => SHORT_REG32_NAMES[(op2 & 7) as usize],
            };
            emit!("{} {}, {}", mnem, dst_name, mem);
        }
        0x60..=0x67 => {
            let n = if (op2 & 7) == 0 { 8 } else { op2 & 7 };
            emit!("INC{} #{}, {}", wsuf, n, mem);
        }
        0x68..=0x6F => {
            let n = if (op2 & 7) == 0 { 8 } else { op2 & 7 };
            emit!("DEC{} #{}, {}", wsuf, n, mem);
        }
        0x78..=0x7F => emit!("{}{} {}", SHIFT_NAMES[(op2 & 7) as usize], wsuf, mem),
        0x80..=0xFF => {
            let alu = ALU_NAMES[((op2 >> 4) - 8) as usize];
            let rname = short_reg_name(width, op2);
            if (op2 & 0x08) != 0 {
                emit!("{} {}, {}", alu, mem, rname);
            } else {
                emit!("{} {}, {}", alu, rname, mem);
            }
        }
        _ => emit!("DB ${:02X}", op2),
    }
}

fn decode_dst_mem(mem: MemAddr, cur: &mut Cursor<'_>, mut out: Option<&mut fmt::Formatter<'_>>) {
    let op2 = cur.read8();

    macro_rules! emit {
        ($($arg:tt)*) => {
            if let Some(ref mut f) = out {
                let _ = write!(f, $($arg)*);
            }
        };
    }

    match op2 {
        0x00 => {
            let imm = cur.read8();
            emit!("LD {}, #${:02X}", mem, imm);
        }
        0x02 => {
            let imm = cur.read16();
            emit!("LDW {}, #${:04X}", mem, imm);
        }
        0x04 => emit!("POP {}", mem),
        0x06 => emit!("POPW {}", mem),
        0x14 => {
            let src = cur.read16();
            emit!("LD {}, (${:04X})", mem, src);
        }
        0x16 => {
            let src = cur.read16();
            emit!("LDW {}, (${:04X})", mem, src);
        }
        0x20..=0x27 => emit!("LDA {}, {}", SHORT_REG16_NAMES[(op2 & 7) as usize], mem),
        0x28..=0x2C => emit!("{} A, {}", CF_BIT_NAMES[(op2 - 0x28) as usize], mem),
        0x30..=0x37 => emit!("LDA {}, {}", SHORT_REG32_NAMES[(op2 & 7) as usize], mem),
        0x40..=0x47 => emit!("LD {}, {}", mem, SHORT_REG8_NAMES[(op2 & 7) as usize]),
        0x50..=0x57 => emit!("LD {}, {}", mem, SHORT_REG16_NAMES[(op2 & 7) as usize]),
        0x60..=0x67 => emit!("LD {}, {}", mem, SHORT_REG32_NAMES[(op2 & 7) as usize]),
        0x80..=0x87 => emit!("ANDCF #{}, {}", op2 & 7, mem),
        0x88..=0x8F => emit!("ORCF #{}, {}", op2 & 7, mem),
        0x90..=0x97 => emit!("XORCF #{}, {}", op2 & 7, mem),
        0x98..=0x9F => emit!("LDCF #{}, {}", op2 & 7, mem),
        0xA0..=0xA7 => emit!("STCF #{}, {}", op2 & 7, mem),
        0xA8..=0xAF => emit!("TSET #{}, {}", op2 & 7, mem),
        0xB0..=0xB7 => emit!("RES #{}, {}", op2 & 7, mem),
        0xB8..=0xBF => emit!("SET #{}, {}", op2 & 7, mem),
        0xC0..=0xC7 => emit!("CHG #{}, {}", op2 & 7, mem),
        0xC8..=0xCF => emit!("BIT #{}, {}", op2 & 7, mem),
        0xD0..=0xDF => {
            let cc = Condition::from_nibble(op2);
            if cc == Condition::T {
                emit!("JP {}", mem);
            } else {
                emit!("JP {}, {}", cc.name(), mem);
            }
        }
        0xE0..=0xEF => {
            let cc = Condition::from_nibble(op2);
            if cc == Condition::T {
                emit!("CALL {}", mem);
            } else {
                emit!("CALL {}, {}", cc.name(), mem);
            }
        }
        0xF0..=0xFF => {
            let cc = Condition::from_nibble(op2);
            if cc == Condition::T {
                emit!("RET");
            } else {
                emit!("RET {}", cc.name());
            }
        }
        _ => emit!("DB ${:02X}", op2),
    }
}

impl fmt::Display for DisassembledInstruction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        decode_and_fmt(self.addr, &self.bytes[..usize::from(self.len)], Some(f));
        Ok(())
    }
}

/// Disassemble one TLCS-900/H instruction directly from a raw byte slice starting at `addr`.
pub fn disassemble_bytes(addr: u32, data: &[u8]) -> DisassembledInstruction {
    let mut bytes = [0u8; MAX_INSTRUCTION_LEN];
    let copy = data.len().min(MAX_INSTRUCTION_LEN);
    bytes[..copy].copy_from_slice(&data[..copy]);
    let len = decode_and_fmt(addr & ADDR_MASK, &bytes, None);
    let mut trimmed = [0u8; MAX_INSTRUCTION_LEN];
    let used = usize::from(len).min(MAX_INSTRUCTION_LEN);
    trimmed[..used].copy_from_slice(&bytes[..used]);
    DisassembledInstruction {
        addr: addr & ADDR_MASK,
        bytes: trimmed,
        len,
    }
}

/// Disassemble one TLCS-900/H instruction at 24-bit `addr` via side-effect-free [`Tlcs900hBus::peek8`].
pub fn disassemble_at<B: Tlcs900hBus>(bus: &B, addr: u32) -> DisassembledInstruction {
    let mut buf = [0u8; MAX_INSTRUCTION_LEN];
    let base = addr & ADDR_MASK;
    for (i, slot) in buf.iter_mut().enumerate() {
        *slot = bus.peek8(base.wrapping_add(i as u32) & ADDR_MASK);
    }
    disassemble_bytes(base, &buf)
}
