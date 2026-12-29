// SPDX-License-Identifier: MIT
//! Complete side-effect-free Motorola 68000 disassembler for TUI and M68k GDB RSP.

use core::fmt::{self, Write};

#[cfg(feature = "alloc")]
use alloc::string::{String, ToString};

use crate::alu::ShiftKind;
use crate::cpu::CpuM68k;
use crate::decode::{Condition, OpKind, Size, OPCODE_TABLE};
use crate::{BusM68k, M68kArch};

/// Maximum encoded Motorola 68000 instruction length in 16-bit words (5 words = 10 bytes).
pub const MAX_INSTRUCTION_WORDS: usize = 5;

/// Decoded Motorola 68000 instruction produced by [`disassemble_at`] or [`disassemble`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct DisassembledInstruction {
    /// Start address of the instruction.
    pub addr: u32,
    /// Primary 16-bit opcode word.
    pub opcode: u16,
    /// Raw 16-bit instruction words (indices `word_len..5` are 0).
    pub words: [u16; MAX_INSTRUCTION_WORDS],
    /// Instruction length in bytes (`2`, `4`, `6`, `8`, or `10`).
    pub len: u8,
    /// Decoded opcode family.
    pub kind: OpKind,
}

impl DisassembledInstruction {
    /// Format the disassembled instruction as an owned `String` (e.g., `"MOVE.W (A0)+,-(A7)"`).
    #[cfg(feature = "alloc")]
    pub fn format_text(&self) -> String {
        self.to_string()
    }
}

/// Disassemble one Motorola 68000 instruction at `addr` using side-effect-free [`BusM68k::peek16`].
pub fn disassemble_at<B: BusM68k>(bus: &B, addr: u32) -> DisassembledInstruction {
    let mut words = [0u16; MAX_INSTRUCTION_WORDS];
    let opcode = bus.peek16(addr);
    words[0] = opcode;
    let kind = OPCODE_TABLE[usize::from(opcode)];

    let mut cursor = WordCursor {
        bus,
        addr,
        words: &mut words,
        count: 1,
    };
    measure_extension_words(&mut cursor, kind, opcode);

    let word_len = cursor.count;
    DisassembledInstruction {
        addr,
        opcode,
        words,
        len: (word_len * 2) as u8,
        kind,
    }
}

/// Disassemble the instruction at `cpu.pc` using side-effect-free [`BusM68k::peek16`].
pub fn disassemble<B: BusM68k, A: M68kArch>(cpu: &CpuM68k<A>, bus: &B) -> DisassembledInstruction {
    disassemble_at(bus, cpu.pc & A::ADDR_MASK)
}

struct WordCursor<'a, B: BusM68k> {
    bus: &'a B,
    addr: u32,
    words: &'a mut [u16; MAX_INSTRUCTION_WORDS],
    count: usize,
}

impl<B: BusM68k> WordCursor<'_, B> {
    fn next_word(&mut self) -> u16 {
        if self.count >= MAX_INSTRUCTION_WORDS {
            return 0;
        }
        let w = self
            .bus
            .peek16(self.addr.wrapping_add((self.count * 2) as u32));
        self.words[self.count] = w;
        self.count += 1;
        w
    }

    fn consume_ea(&mut self, mode: u16, reg: u16, size: Size) {
        match mode & 7 {
            5 | 6 => {
                let _ = self.next_word();
            }
            7 => match reg & 7 {
                0 | 2 | 3 => {
                    let _ = self.next_word();
                }
                1 => {
                    let _ = self.next_word();
                    let _ = self.next_word();
                }
                4 => {
                    let _ = self.next_word();
                    if size == Size::Long {
                        let _ = self.next_word();
                    }
                }
                _ => {}
            },
            _ => {}
        }
    }
}

fn measure_extension_words<B: BusM68k>(c: &mut WordCursor<'_, B>, kind: OpKind, op: u16) {
    let mode = (op >> 3) & 7;
    let reg = op & 7;

    match kind {
        OpKind::Illegal
        | OpKind::LineA
        | OpKind::LineF
        | OpKind::Swap
        | OpKind::Ext
        | OpKind::Trap
        | OpKind::Unlk
        | OpKind::MoveToUsp
        | OpKind::MoveFromUsp
        | OpKind::Reset
        | OpKind::Nop
        | OpKind::Rte
        | OpKind::Rts
        | OpKind::Trapv
        | OpKind::Rtr
        | OpKind::Moveq
        | OpKind::Abcd
        | OpKind::Sbcd
        | OpKind::Exg
        | OpKind::Addx
        | OpKind::Subx
        | OpKind::Cmpm
        | OpKind::ShiftReg => {}

        OpKind::OriCcr
        | OpKind::OriSr
        | OpKind::AndiCcr
        | OpKind::AndiSr
        | OpKind::EoriCcr
        | OpKind::EoriSr
        | OpKind::Movep
        | OpKind::Link
        | OpKind::Stop
        | OpKind::Dbcc => {
            let _ = c.next_word();
        }

        OpKind::Ori | OpKind::Andi | OpKind::Subi | OpKind::Addi | OpKind::Eori | OpKind::Cmpi => {
            let size = Size::from_bits(op >> 6).unwrap_or(Size::Word);
            let _ = c.next_word();
            if size == Size::Long {
                let _ = c.next_word();
            }
            c.consume_ea(mode, reg, size);
        }

        OpKind::BtstDyn | OpKind::BchgDyn | OpKind::BclrDyn | OpKind::BsetDyn => {
            c.consume_ea(mode, reg, Size::Byte);
        }
        OpKind::BtstStatic | OpKind::BchgStatic | OpKind::BclrStatic | OpKind::BsetStatic => {
            let _ = c.next_word();
            c.consume_ea(mode, reg, Size::Byte);
        }

        OpKind::Move | OpKind::Movea => {
            let size = match (op >> 12) & 0xF {
                1 => Size::Byte,
                3 => Size::Word,
                _ => Size::Long,
            };
            let dst_mode = (op >> 6) & 7;
            let dst_reg = (op >> 9) & 7;
            c.consume_ea(mode, reg, size);
            if kind == OpKind::Move {
                c.consume_ea(dst_mode, dst_reg, size);
            }
        }

        OpKind::Negx | OpKind::Clr | OpKind::Neg | OpKind::Not | OpKind::Tst => {
            let size = Size::from_bits(op >> 6).unwrap_or(Size::Word);
            c.consume_ea(mode, reg, size);
        }
        OpKind::MoveFromSr
        | OpKind::MoveToCcr
        | OpKind::MoveToSr
        | OpKind::Chk
        | OpKind::Mulu
        | OpKind::Muls
        | OpKind::Divu
        | OpKind::Divs
        | OpKind::ShiftMem => {
            c.consume_ea(mode, reg, Size::Word);
        }
        OpKind::Nbcd | OpKind::Tas | OpKind::Scc => {
            c.consume_ea(mode, reg, Size::Byte);
        }
        OpKind::Lea | OpKind::Pea | OpKind::Jsr | OpKind::Jmp => {
            c.consume_ea(mode, reg, Size::Long);
        }
        OpKind::MovemToMem | OpKind::MovemToReg => {
            let _ = c.next_word();
            c.consume_ea(mode, reg, Size::Long);
        }
        OpKind::Addq | OpKind::Subq => {
            let size = Size::from_bits(op >> 6).unwrap_or(Size::Word);
            c.consume_ea(mode, reg, size);
        }
        OpKind::Bra | OpKind::Bsr | OpKind::Bcc => {
            if (op & 0x00FF) == 0 {
                let _ = c.next_word();
            }
        }
        OpKind::Or | OpKind::And | OpKind::Add | OpKind::Sub | OpKind::Cmp | OpKind::Eor => {
            let size = Size::from_bits((op >> 6) & 3).unwrap_or(Size::Word);
            c.consume_ea(mode, reg, size);
        }
        OpKind::Adda | OpKind::Suba | OpKind::Cmpa => {
            let size = if (op & 0x0100) == 0 {
                Size::Word
            } else {
                Size::Long
            };
            c.consume_ea(mode, reg, size);
        }
    }
}

struct SliceCursor<'a> {
    addr: u32,
    words: &'a [u16; MAX_INSTRUCTION_WORDS],
    idx: usize,
}

impl<'a> SliceCursor<'a> {
    fn next_word(&mut self) -> u16 {
        let w = if self.idx < MAX_INSTRUCTION_WORDS {
            self.words[self.idx]
        } else {
            0
        };
        self.idx += 1;
        w
    }

    fn ext_pc(&self) -> u32 {
        self.addr.wrapping_add((self.idx * 2) as u32)
    }

    fn next_imm(&mut self, size: Size) -> u32 {
        match size {
            Size::Byte => u32::from(self.next_word() & 0x00FF),
            Size::Word => u32::from(self.next_word()),
            Size::Long => {
                let hi = self.next_word();
                let lo = self.next_word();
                (u32::from(hi) << 16) | u32::from(lo)
            }
        }
    }

    fn fmt_ea(
        &mut self,
        f: &mut fmt::Formatter<'_>,
        mode: u16,
        reg: u16,
        size: Size,
    ) -> fmt::Result {
        match mode & 7 {
            0 => write!(f, "D{}", reg),
            1 => write!(f, "A{}", reg),
            2 => write!(f, "(A{})", reg),
            3 => write!(f, "(A{})+", reg),
            4 => write!(f, "-(A{})", reg),
            5 => {
                let d = self.next_word() as i16;
                fmt_signed_disp16(f, d)?;
                write!(f, "(A{})", reg)
            }
            6 => {
                let ext = self.next_word();
                fmt_indexed(f, ext, false, reg)
            }
            _ => match reg & 7 {
                0 => {
                    let a = self.next_word();
                    write!(f, "(${:04X}).W", a)
                }
                1 => {
                    let hi = self.next_word();
                    let lo = self.next_word();
                    let a = (u32::from(hi) << 16) | u32::from(lo);
                    write!(f, "(${:08X}).L", a)
                }
                2 => {
                    let pc = self.ext_pc();
                    let d = self.next_word() as i16;
                    let target = pc.wrapping_add(i32::from(d) as u32);
                    write!(f, "${:06X}(PC)", target & 0x00FF_FFFF)
                }
                3 => {
                    let ext = self.next_word();
                    fmt_indexed(f, ext, true, 0)
                }
                4 => match size {
                    Size::Byte => write!(f, "#${:02X}", self.next_imm(Size::Byte)),
                    Size::Word => write!(f, "#${:04X}", self.next_imm(Size::Word)),
                    Size::Long => write!(f, "#${:08X}", self.next_imm(Size::Long)),
                },
                _ => write!(f, "?"),
            },
        }
    }
}

fn fmt_signed_disp16(f: &mut fmt::Formatter<'_>, d: i16) -> fmt::Result {
    if d < 0 {
        write!(f, "-${:X}", d.unsigned_abs())
    } else {
        write!(f, "${:X}", d)
    }
}

fn fmt_indexed(f: &mut fmt::Formatter<'_>, ext: u16, is_pc: bool, base_reg: u16) -> fmt::Result {
    let d = (ext & 0xFF) as i8;
    if d < 0 {
        write!(f, "-${:X}(", d.unsigned_abs())?;
    } else {
        write!(f, "${:X}(", d)?;
    }
    if is_pc {
        f.write_str("PC,")?;
    } else {
        write!(f, "A{},", base_reg)?;
    }
    let idx_prefix = if (ext & 0x8000) != 0 { 'A' } else { 'D' };
    let idx_reg = (ext >> 12) & 7;
    let idx_size = if (ext & 0x0800) != 0 { 'L' } else { 'W' };
    write!(f, "{}{}.{})", idx_prefix, idx_reg, idx_size)
}

fn fmt_reg_list(f: &mut fmt::Formatter<'_>, mask: u16, predec: bool) -> fmt::Result {
    // Normalize into standard bit order: bits 0..7 = D0..D7, bits 8..15 = A0..A7.
    let norm = if predec { mask.reverse_bits() } else { mask };
    let mut first = true;
    for bank in 0..2u16 {
        let prefix = if bank == 0 { 'D' } else { 'A' };
        let byte = ((norm >> (bank * 8)) & 0xFF) as u8;
        let mut i = 0u8;
        while i < 8 {
            if (byte & (1 << i)) != 0 {
                let start = i;
                while i + 1 < 8 && (byte & (1 << (i + 1))) != 0 {
                    i += 1;
                }
                if !first {
                    f.write_char('/')?;
                }
                first = false;
                if start == i {
                    write!(f, "{}{}", prefix, start)?;
                } else {
                    write!(f, "{}{}-{}{}", prefix, start, prefix, i)?;
                }
            }
            i += 1;
        }
    }
    if first {
        f.write_str("#0")?;
    }
    Ok(())
}

impl fmt::Display for DisassembledInstruction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let op = self.opcode;
        let mode = (op >> 3) & 7;
        let reg = op & 7;
        let rx = (op >> 9) & 7;
        let mut c = SliceCursor {
            addr: self.addr,
            words: &self.words,
            idx: 1,
        };

        match self.kind {
            OpKind::Illegal => {
                if op == 0x4AFC {
                    f.write_str("ILLEGAL")
                } else {
                    write!(f, "DC.W ${:04X}", op)
                }
            }
            OpKind::LineA => write!(f, "LINEA ${:04X}", op),
            OpKind::LineF => write!(f, "LINEF ${:04X}", op),

            OpKind::Ori
            | OpKind::Andi
            | OpKind::Subi
            | OpKind::Addi
            | OpKind::Eori
            | OpKind::Cmpi => {
                let mnem = match self.kind {
                    OpKind::Ori => "ORI",
                    OpKind::Andi => "ANDI",
                    OpKind::Subi => "SUBI",
                    OpKind::Addi => "ADDI",
                    OpKind::Eori => "EORI",
                    _ => "CMPI",
                };
                let size = Size::from_bits(op >> 6).unwrap_or(Size::Word);
                let imm = c.next_imm(size);
                match size {
                    Size::Byte => write!(f, "{}.B #${:02X},", mnem, imm)?,
                    Size::Word => write!(f, "{}.W #${:04X},", mnem, imm)?,
                    Size::Long => write!(f, "{}.L #${:08X},", mnem, imm)?,
                }
                c.fmt_ea(f, mode, reg, size)
            }
            OpKind::OriCcr => write!(f, "ORI.B #${:02X},CCR", c.next_word() & 0xFF),
            OpKind::OriSr => write!(f, "ORI.W #${:04X},SR", c.next_word()),
            OpKind::AndiCcr => write!(f, "ANDI.B #${:02X},CCR", c.next_word() & 0xFF),
            OpKind::AndiSr => write!(f, "ANDI.W #${:04X},SR", c.next_word()),
            OpKind::EoriCcr => write!(f, "EORI.B #${:02X},CCR", c.next_word() & 0xFF),
            OpKind::EoriSr => write!(f, "EORI.W #${:04X},SR", c.next_word()),

            OpKind::BtstDyn | OpKind::BchgDyn | OpKind::BclrDyn | OpKind::BsetDyn => {
                let mnem = match self.kind {
                    OpKind::BtstDyn => "BTST",
                    OpKind::BchgDyn => "BCHG",
                    OpKind::BclrDyn => "BCLR",
                    _ => "BSET",
                };
                write!(f, "{} D{},", mnem, rx)?;
                c.fmt_ea(f, mode, reg, Size::Byte)
            }
            OpKind::BtstStatic | OpKind::BchgStatic | OpKind::BclrStatic | OpKind::BsetStatic => {
                let mnem = match self.kind {
                    OpKind::BtstStatic => "BTST",
                    OpKind::BchgStatic => "BCHG",
                    OpKind::BclrStatic => "BCLR",
                    _ => "BSET",
                };
                let bit = c.next_word() & 0xFF;
                write!(f, "{} #${:02X},", mnem, bit)?;
                c.fmt_ea(f, mode, reg, Size::Byte)
            }
            OpKind::Movep => {
                let d = c.next_word() as i16;
                let size = if (op & 0x0040) != 0 { "L" } else { "W" };
                if (op & 0x0080) != 0 {
                    write!(f, "MOVEP.{} D{},", size, rx)?;
                    fmt_signed_disp16(f, d)?;
                    write!(f, "(A{})", reg)
                } else {
                    write!(f, "MOVEP.{} ", size)?;
                    fmt_signed_disp16(f, d)?;
                    write!(f, "(A{}),D{}", reg, rx)
                }
            }
            OpKind::Move | OpKind::Movea => {
                let size = match (op >> 12) & 0xF {
                    1 => Size::Byte,
                    3 => Size::Word,
                    _ => Size::Long,
                };
                let dst_mode = (op >> 6) & 7;
                let dst_reg = (op >> 9) & 7;
                let mnem = if self.kind == OpKind::Movea {
                    "MOVEA"
                } else {
                    "MOVE"
                };
                write!(f, "{}.{} ", mnem, size.suffix())?;
                c.fmt_ea(f, mode, reg, size)?;
                f.write_char(',')?;
                c.fmt_ea(f, dst_mode, dst_reg, size)
            }
            OpKind::Negx | OpKind::Clr | OpKind::Neg | OpKind::Not | OpKind::Tst => {
                let mnem = match self.kind {
                    OpKind::Negx => "NEGX",
                    OpKind::Clr => "CLR",
                    OpKind::Neg => "NEG",
                    OpKind::Not => "NOT",
                    _ => "TST",
                };
                let size = Size::from_bits(op >> 6).unwrap_or(Size::Word);
                write!(f, "{}.{} ", mnem, size.suffix())?;
                c.fmt_ea(f, mode, reg, size)
            }
            OpKind::MoveFromSr => {
                f.write_str("MOVE.W SR,")?;
                c.fmt_ea(f, mode, reg, Size::Word)
            }
            OpKind::MoveToCcr => {
                f.write_str("MOVE.W ")?;
                c.fmt_ea(f, mode, reg, Size::Word)?;
                f.write_str(",CCR")
            }
            OpKind::MoveToSr => {
                f.write_str("MOVE.W ")?;
                c.fmt_ea(f, mode, reg, Size::Word)?;
                f.write_str(",SR")
            }
            OpKind::Nbcd => {
                f.write_str("NBCD ")?;
                c.fmt_ea(f, mode, reg, Size::Byte)
            }
            OpKind::Swap => write!(f, "SWAP D{}", reg),
            OpKind::Pea => {
                f.write_str("PEA ")?;
                c.fmt_ea(f, mode, reg, Size::Long)
            }
            OpKind::Ext => {
                let suffix = if (op & 0x0040) == 0 { "W" } else { "L" };
                write!(f, "EXT.{} D{}", suffix, reg)
            }
            OpKind::MovemToMem => {
                let suffix = if (op & 0x0040) == 0 { "W" } else { "L" };
                let mask = c.next_word();
                write!(f, "MOVEM.{} ", suffix)?;
                fmt_reg_list(f, mask, mode == 4)?;
                f.write_char(',')?;
                c.fmt_ea(f, mode, reg, Size::Long)
            }
            OpKind::MovemToReg => {
                let suffix = if (op & 0x0040) == 0 { "W" } else { "L" };
                let mask = c.next_word();
                write!(f, "MOVEM.{} ", suffix)?;
                c.fmt_ea(f, mode, reg, Size::Long)?;
                f.write_char(',')?;
                fmt_reg_list(f, mask, false)
            }
            OpKind::Tas => {
                f.write_str("TAS ")?;
                c.fmt_ea(f, mode, reg, Size::Byte)
            }
            OpKind::Trap => write!(f, "TRAP #{}", op & 0xF),
            OpKind::Link => {
                let d = c.next_word() as i16;
                write!(f, "LINK A{},#", reg)?;
                fmt_signed_disp16(f, d)
            }
            OpKind::Unlk => write!(f, "UNLK A{}", reg),
            OpKind::MoveToUsp => write!(f, "MOVE.L A{},USP", reg),
            OpKind::MoveFromUsp => write!(f, "MOVE.L USP,A{}", reg),
            OpKind::Reset => f.write_str("RESET"),
            OpKind::Nop => f.write_str("NOP"),
            OpKind::Stop => write!(f, "STOP #${:04X}", c.next_word()),
            OpKind::Rte => f.write_str("RTE"),
            OpKind::Rts => f.write_str("RTS"),
            OpKind::Trapv => f.write_str("TRAPV"),
            OpKind::Rtr => f.write_str("RTR"),
            OpKind::Jsr => {
                f.write_str("JSR ")?;
                c.fmt_ea(f, mode, reg, Size::Long)
            }
            OpKind::Jmp => {
                f.write_str("JMP ")?;
                c.fmt_ea(f, mode, reg, Size::Long)
            }
            OpKind::Chk => {
                f.write_str("CHK.W ")?;
                c.fmt_ea(f, mode, reg, Size::Word)?;
                write!(f, ",D{}", rx)
            }
            OpKind::Lea => {
                f.write_str("LEA ")?;
                c.fmt_ea(f, mode, reg, Size::Long)?;
                write!(f, ",A{}", rx)
            }
            OpKind::Addq | OpKind::Subq => {
                let mnem = if self.kind == OpKind::Addq {
                    "ADDQ"
                } else {
                    "SUBQ"
                };
                let size = Size::from_bits(op >> 6).unwrap_or(Size::Word);
                let imm = if rx == 0 { 8 } else { rx };
                write!(f, "{}.{} #{},", mnem, size.suffix(), imm)?;
                c.fmt_ea(f, mode, reg, size)
            }
            OpKind::Scc => {
                let cond = Condition::from_bits(op >> 8);
                write!(f, "S{} ", cond.mnemonic())?;
                c.fmt_ea(f, mode, reg, Size::Byte)
            }
            OpKind::Dbcc => {
                let cond = Condition::from_bits(op >> 8);
                let d = c.next_word() as i16;
                let target = self.addr.wrapping_add(2).wrapping_add(i32::from(d) as u32);
                let suffix = if cond == Condition::F {
                    "RA"
                } else {
                    cond.mnemonic()
                };
                write!(f, "DB{} D{},${:06X}", suffix, reg, target & 0x00FF_FFFF)
            }
            OpKind::Bra | OpKind::Bsr | OpKind::Bcc => {
                let disp8 = (op & 0xFF) as i8;
                let (width, disp) = if disp8 == 0 {
                    ("W", i32::from(c.next_word() as i16))
                } else {
                    ("S", i32::from(disp8))
                };
                let target = self.addr.wrapping_add(2).wrapping_add(disp as u32);
                match self.kind {
                    OpKind::Bra => write!(f, "BRA.{} ${:06X}", width, target & 0x00FF_FFFF),
                    OpKind::Bsr => write!(f, "BSR.{} ${:06X}", width, target & 0x00FF_FFFF),
                    _ => {
                        let cond = Condition::from_bits(op >> 8);
                        write!(
                            f,
                            "B{}.{} ${:06X}",
                            cond.mnemonic(),
                            width,
                            target & 0x00FF_FFFF
                        )
                    }
                }
            }
            OpKind::Moveq => {
                let imm = (op & 0xFF) as i8;
                if imm < 0 {
                    write!(f, "MOVEQ #-${:02X},D{}", imm.unsigned_abs(), rx)
                } else {
                    write!(f, "MOVEQ #${:02X},D{}", imm, rx)
                }
            }
            OpKind::Mulu | OpKind::Muls | OpKind::Divu | OpKind::Divs => {
                let mnem = match self.kind {
                    OpKind::Mulu => "MULU.W",
                    OpKind::Muls => "MULS.W",
                    OpKind::Divu => "DIVU.W",
                    _ => "DIVS.W",
                };
                write!(f, "{} ", mnem)?;
                c.fmt_ea(f, mode, reg, Size::Word)?;
                write!(f, ",D{}", rx)
            }
            OpKind::Abcd | OpKind::Sbcd => {
                let mnem = if self.kind == OpKind::Abcd {
                    "ABCD"
                } else {
                    "SBCD"
                };
                if (op & 0x0008) != 0 {
                    write!(f, "{} -(A{}),-(A{})", mnem, reg, rx)
                } else {
                    write!(f, "{} D{},D{}", mnem, reg, rx)
                }
            }
            OpKind::Exg => match (op >> 3) & 0x1F {
                0x08 => write!(f, "EXG D{},D{}", rx, reg),
                0x09 => write!(f, "EXG A{},A{}", rx, reg),
                _ => write!(f, "EXG D{},A{}", rx, reg),
            },
            OpKind::Or | OpKind::And | OpKind::Add | OpKind::Sub => {
                let mnem = match self.kind {
                    OpKind::Or => "OR",
                    OpKind::And => "AND",
                    OpKind::Add => "ADD",
                    _ => "SUB",
                };
                let opmode = (op >> 6) & 7;
                let size = Size::from_bits(opmode & 3).unwrap_or(Size::Word);
                write!(f, "{}.{} ", mnem, size.suffix())?;
                if opmode >= 4 {
                    write!(f, "D{},", rx)?;
                    c.fmt_ea(f, mode, reg, size)
                } else {
                    c.fmt_ea(f, mode, reg, size)?;
                    write!(f, ",D{}", rx)
                }
            }
            OpKind::Eor => {
                let size = Size::from_bits((op >> 6) & 3).unwrap_or(Size::Word);
                write!(f, "EOR.{} D{},", size.suffix(), rx)?;
                c.fmt_ea(f, mode, reg, size)
            }
            OpKind::Cmp => {
                let size = Size::from_bits((op >> 6) & 3).unwrap_or(Size::Word);
                write!(f, "CMP.{} ", size.suffix())?;
                c.fmt_ea(f, mode, reg, size)?;
                write!(f, ",D{}", rx)
            }
            OpKind::Adda | OpKind::Suba | OpKind::Cmpa => {
                let mnem = match self.kind {
                    OpKind::Adda => "ADDA",
                    OpKind::Suba => "SUBA",
                    _ => "CMPA",
                };
                let size = if (op & 0x0100) == 0 {
                    Size::Word
                } else {
                    Size::Long
                };
                write!(f, "{}.{} ", mnem, size.suffix())?;
                c.fmt_ea(f, mode, reg, size)?;
                write!(f, ",A{}", rx)
            }
            OpKind::Addx | OpKind::Subx => {
                let mnem = if self.kind == OpKind::Addx {
                    "ADDX"
                } else {
                    "SUBX"
                };
                let size = Size::from_bits(op >> 6).unwrap_or(Size::Word);
                if (op & 0x0008) != 0 {
                    write!(f, "{}.{} -(A{}),-(A{})", mnem, size.suffix(), reg, rx)
                } else {
                    write!(f, "{}.{} D{},D{}", mnem, size.suffix(), reg, rx)
                }
            }
            OpKind::Cmpm => {
                let size = Size::from_bits(op >> 6).unwrap_or(Size::Word);
                write!(f, "CMPM.{} (A{})+,(A{})+", size.suffix(), reg, rx)
            }
            OpKind::ShiftReg => {
                let size = Size::from_bits(op >> 6).unwrap_or(Size::Word);
                let dir = if (op & 0x0100) != 0 { 'L' } else { 'R' };
                let base = shift_mnemonic(ShiftKind::from_bits(op >> 3));
                if (op & 0x0020) != 0 {
                    write!(f, "{}{}.{} D{},D{}", base, dir, size.suffix(), rx, reg)
                } else {
                    let count = if rx == 0 { 8 } else { rx };
                    write!(f, "{}{}.{} #{},D{}", base, dir, size.suffix(), count, reg)
                }
            }
            OpKind::ShiftMem => {
                let dir = if (op & 0x0100) != 0 { 'L' } else { 'R' };
                let base = shift_mnemonic(ShiftKind::from_bits(op >> 9));
                write!(f, "{}{}.W ", base, dir)?;
                c.fmt_ea(f, mode, reg, Size::Word)
            }
        }
    }
}

#[inline]
const fn shift_mnemonic(kind: ShiftKind) -> &'static str {
    match kind {
        ShiftKind::Arith => "AS",
        ShiftKind::Logic => "LS",
        ShiftKind::RotX => "ROX",
        ShiftKind::Rot => "RO",
    }
}
